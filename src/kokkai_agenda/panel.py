"""分析用の固定パネル（論点×週、論点×日、注目ショックの一覧）を作る。

    python -m kokkai_agenda.panel build --data-dir data --out-dir data/frozen
    python -m kokkai_agenda.panel check --data-dir data --out-dir data/frozen

国会側の指標の表（diet_index）、注目の表（attention）、閲覧数の表、会期の一覧、
きっかけの分類の表を、論点×週と論点×日に並べるだけで、値を作り直さない。日次の注目 A
だけはここで計算する（週と同じ規則を日に当てる）。定義は reports/analysis_plan.md
2・3・6節、docs/design.md 4章・5.5節・7章、表の形式は docs/data_format.md にある。

確認として出すのは、行数、欠測の数、ショックの数、会期の週の数、もとの表との一致だけで
ある。国会側と注目側の値を突き合わせる集計はしない。

版を固定する。出力先に同じ名前のファイルがあり中身が違うときは、上書きせずに止まる
（--force のときだけ上書きする）。同じ入力からは同じバイト列ができる。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from kokkai_agenda import attention as at
from kokkai_agenda import diet_index as di
from kokkai_agenda import preprocess_wiki as pw
from kokkai_agenda import shock_triggers as st
from kokkai_agenda import wikimedia

DEFAULT_DATA = Path(os.environ.get("KA_DATA_DIR", "data"))
DEFAULT_OUT = Path("data/frozen")
DEFAULT_TOPICS = Path("config/topics.yaml")
DEFAULT_SHOCKS = Path("config/shocks.yaml")
DEFAULT_SESSIONS = Path("config/diet_sessions.csv")
DEFAULT_TRIGGERS = Path("annotation/shock_triggers.csv")

WEEKLY_FILE = "panel_v1.parquet"
DAILY_FILE = "panel_v1_daily.parquet"
SHOCKS_FILE = "panel_v1_shocks.parquet"
MANIFEST_FILE = "panel_v1.json"

# Y は発言1,000件あたり（analysis_plan.md 3.1節）。
Y_SCALE = 1000.0

# 政治の外がきっかけのショックに入れない分類（analysis_plan.md 3.4節）。
NOT_OUTSIDE_POLITICS = frozenset({"国内の政策・政治の動き", "不明"})

INPUT_FILES = (
    di.WEEKLY_FILE,
    di.DAILY_FILE,
    at.WEEKLY_FILE,
    at.SHOCKS_FILE,
    pw.DAILY_FILE,
    pw.AGGREGATE_FILE,
)

WEEKLY_SCHEMA = pa.schema(
    [
        ("topic_id", pa.string()),
        ("week_start", pa.date32()),
        ("field", pa.string()),
        ("main_analysis", pa.bool_()),
        ("validation", pa.bool_()),
        # 国会側（diet_index_weekly.parquet）
        ("n_match", pa.int32()),
        ("n_speeches_all", pa.int32()),
        ("y_per_1000", pa.float64()),
        ("n_meeting_days", pa.int32()),
        ("n_meetings", pa.int32()),
        ("n_meetings_touched", pa.int32()),
        ("n_chars_match", pa.int64()),
        ("n_chars_substantive", pa.int64()),
        ("share_chars", pa.float64()),
        ("share_meetings", pa.float64()),
        # 注目側（attention_weekly.parquet の主仕様の log_offset の行）
        ("attention", pa.float64()),
        ("views", pa.int64()),
        ("total_views", pa.int64()),
        ("n_articles", pa.int32()),
        ("attention_missing_reason", pa.string()),
        # ショック（attention_shocks.parquet の主仕様、annotation/shock_triggers.csv）
        ("shock_main", pa.bool_()),
        ("shock_z", pa.float64()),
        ("trigger_rank", pa.int32()),
        ("trigger_category", pa.string()),
        ("trigger_outside_politics", pa.bool_()),
        # 会期（config/diet_sessions.csv）
        ("in_session", pa.bool_()),
        ("session", pa.int32()),
        ("session_kind", pa.string()),
        ("dissolution_gap", pa.bool_()),
    ]
)
DAILY_SCHEMA = pa.schema(
    [
        ("topic_id", pa.string()),
        ("date", pa.date32()),
        ("week_start", pa.date32()),
        ("n_match", pa.int32()),
        ("n_speeches_all", pa.int32()),
        ("n_meetings", pa.int32()),
        ("had_meeting", pa.bool_()),
        ("attention", pa.float64()),
        ("views", pa.int64()),
        ("total_views", pa.int64()),
        ("n_articles", pa.int32()),
        ("attention_missing_reason", pa.string()),
        ("in_session", pa.bool_()),
        ("session", pa.int32()),
    ]
)


# ---------------------------------------------------------------- 論点


@dataclass(frozen=True)
class TopicMeta:
    topic_id: str
    field: str
    main_analysis: bool
    validation: bool
    articles: tuple[str, ...]


def load_topic_meta(path: Path) -> list[TopicMeta]:
    """status が approved の論点を、設定ファイルの順に返す。

    main_analysis の記載がない論点は主分析に入る（false のときだけ外す）。
    """
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    out = []
    for t in raw:
        if t.get("status") != "approved":
            continue
        out.append(
            TopicMeta(
                t["id"],
                t["field"],
                t.get("main_analysis", True) is not False,
                bool(t.get("validation")),
                tuple(a.strip() for a in t["wiki_articles"]),
            )
        )
    ids = [t.topic_id for t in out]
    if len(set(ids)) != len(ids):
        raise ValueError("論点の id が重複している")
    return out


# ---------------------------------------------------------------- 会期


@dataclass(frozen=True)
class Session:
    session: int
    kind: str
    convened: dt.date
    ended: dt.date | None  # 空なら、まだ終わっていない
    dissolved: bool


def load_sessions(path: Path) -> list[Session]:
    """会期の一覧。召集日の順に並べ、重なりがないことを確かめる。"""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        ended = r["ended"].strip()
        dissolved = r["dissolved"].strip()
        if dissolved not in ("0", "1"):
            raise ValueError(f"第{r['session']}回: dissolved は 0 か 1")
        out.append(
            Session(
                int(r["session"]),
                r["kind"].strip(),
                dt.date.fromisoformat(r["convened"].strip()),
                dt.date.fromisoformat(ended) if ended else None,
                dissolved == "1",
            )
        )
    out.sort(key=lambda s: s.convened)
    for prev, cur in zip(out, out[1:], strict=False):
        if prev.ended is None:
            raise ValueError(f"第{prev.session}回の終了日が空なのに、後に会期がある")
        if prev.ended < prev.convened or cur.convened <= prev.ended:
            raise ValueError(f"第{prev.session}回と第{cur.session}回の日付が重なる")
    if out and out[-1].ended is not None and out[-1].ended < out[-1].convened:
        raise ValueError(f"第{out[-1].session}回の終了日が召集日より前")
    return out


@dataclass(frozen=True)
class SessionStatus:
    session: Session | None  # その日を含む会期。閉会中なら None
    dissolution_gap: bool


def session_status(d: dt.date, sessions: Sequence[Session]) -> SessionStatus:
    """日 d の会期の状態。

    会期中: 召集日 ≦ d ≦ 終了日。終了日が空の会期は、召集日以降をすべて会期中とする。
    解散の期間: 解散で終わった会期の終了日（解散の日）< d < 次の会期の召集日。
    解散の日は会期中、次の召集日も会期中なので、会期中の日とは重ならない。
    次の会期が一覧にないときは、解散の日より後をすべて解散の期間とする。
    """
    for i, s in enumerate(sessions):
        if s.convened <= d and (s.ended is None or d <= s.ended):
            return SessionStatus(s, False)
        if s.dissolved and s.ended is not None and s.ended < d:
            nxt = sessions[i + 1] if i + 1 < len(sessions) else None
            if nxt is None or d < nxt.convened:
                return SessionStatus(None, True)
    return SessionStatus(None, False)


# ---------------------------------------------------------------- きっかけの分類


@dataclass(frozen=True)
class Trigger:
    rank: int
    category: str
    outside_politics: bool


def load_triggers(path: Path, interim: Path) -> dict[tuple[str, dt.date], Trigger]:
    """きっかけの分類（上位30件）を (論点, 週) で引けるようにする。

    表の並びが、いまの注目ショックの表から選んだ上位の並びと一致しなければ止める。
    分類が空か6分類のどれでもなければ止める。
    """
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    expected = [(s["topic_id"], s["week"]) for s in st.top_shocks(interim, st.TOP_N)]
    got = [(r["topic_id"], dt.date.fromisoformat(r["week_start"])) for r in rows]
    if got != expected:
        raise ValueError(
            "きっかけの分類の表の並びが、注目ショックの表の z の上位と一致しない"
        )
    out = {}
    for r, key in zip(rows, got, strict=True):
        cat = r["category"].strip()
        if cat not in st.CATEGORIES:
            raise ValueError(f"{key}: 分類が6分類のどれでもない: {cat!r}")
        if int(r["rank"]) != len(out) + 1:
            raise ValueError(f"{key}: rank が通し番号でない")
        out[key] = Trigger(int(r["rank"]), cat, cat not in NOT_OUTSIDE_POLITICS)
    return out


# ---------------------------------------------------------------- 作る


def _period_weeks(cfg: at.Config) -> list[dt.date]:
    n = (cfg.last_week - cfg.first_week).days // 7 + 1
    return [cfg.first_week + dt.timedelta(weeks=i) for i in range(n)]


def _period_days(cfg: at.Config) -> list[dt.date]:
    n = (cfg.last_week - cfg.first_week).days + 7
    return [cfg.first_week + dt.timedelta(days=i) for i in range(n)]


def _index(table: pa.Table, keys: Sequence[str]) -> dict[tuple, dict[str, Any]]:
    out: dict[tuple, dict[str, Any]] = {}
    for r in table.to_pylist():
        k = tuple(r[c] for c in keys)
        if k in out:
            raise ValueError(f"キーが重複している: {k}")
        out[k] = r
    return out


def _need(index: dict[tuple, dict[str, Any]], key: tuple, name: str) -> dict:
    if key not in index:
        raise ValueError(f"{name} に行がない: {key}")
    return index[key]


def build_weekly(
    topics: Sequence[TopicMeta],
    weeks: Sequence[dt.date],
    diet: dict[tuple, dict[str, Any]],
    attn: dict[tuple, dict[str, Any]],
    main_shocks: dict[tuple, dict[str, Any]],
    triggers: dict[tuple[str, dt.date], Trigger],
    sessions: Sequence[Session],
) -> pa.Table:
    cols: dict[str, list[Any]] = {f.name: [] for f in WEEKLY_SCHEMA}
    status = {w: session_status(w, sessions) for w in weeks}
    for t in topics:
        for w in weeks:
            d = _need(diet, (t.topic_id, w), di.WEEKLY_FILE)
            a = _need(attn, (t.topic_id, w), at.WEEKLY_FILE)
            sh = main_shocks.get((t.topic_id, w))
            tr = triggers.get((t.topic_id, w))
            if tr is not None and sh is None:
                raise ValueError(
                    f"分類のある週が主仕様のショックでない: {t.topic_id} {w}"
                )
            s = status[w]
            # 会議が1日もない週と、分母が0の週は欠測。0で埋めない。
            if d["n_meeting_days"] > 0 and d["n_speeches_all"] > 0:
                y = Y_SCALE * d["n_match"] / d["n_speeches_all"]
            else:
                y = None
            row = {
                "topic_id": t.topic_id,
                "week_start": w,
                "field": t.field,
                "main_analysis": t.main_analysis,
                "validation": t.validation,
                "n_match": d["n_match"],
                "n_speeches_all": d["n_speeches_all"],
                "y_per_1000": y,
                "n_meeting_days": d["n_meeting_days"],
                "n_meetings": d["n_meetings"],
                "n_meetings_touched": d["n_meetings_touched"],
                "n_chars_match": d["n_chars_match"],
                "n_chars_substantive": d["n_chars_substantive"],
                "share_chars": d["share_chars"],
                "share_meetings": d["share_meetings"],
                "attention": a["attention"],
                "views": a["views"],
                "total_views": a["total_views"],
                "n_articles": a["n_articles"],
                "attention_missing_reason": a["missing_reason"],
                "shock_main": sh is not None,
                "shock_z": None if sh is None else sh["z"],
                "trigger_rank": None if tr is None else tr.rank,
                "trigger_category": None if tr is None else tr.category,
                "trigger_outside_politics": None if tr is None else tr.outside_politics,
                "in_session": s.session is not None,
                "session": None if s.session is None else s.session.session,
                "session_kind": None if s.session is None else s.session.kind,
                "dissolution_gap": s.dissolution_gap,
            }
            for k, v in row.items():
                cols[k].append(v)
    return pa.table(cols, WEEKLY_SCHEMA)


def daily_attention(
    articles: Sequence[str],
    article_daily: dict[str, dict[dt.date, int | None]],
    total_daily: dict[dt.date, int | None],
    day: dt.date,
    log_offset: int,
) -> tuple[float | None, int | None, int | None, int, str | None]:
    """日次の A、V、T、合計に入った記事名の数、欠測の理由。

    週と同じ規則を日に当てる。その日に値のある（初版の日以降の）記事名だけを合計に
    入れ、1つもなければ A は欠測（no_article）。
    """
    vals = [
        v
        for a in dict.fromkeys(articles)
        if (v := article_daily.get(a, {}).get(day)) is not None
    ]
    views = sum(vals) if vals else None
    total = total_daily.get(day)
    a, reason = at.attention_value(views, total, len(vals), False, log_offset)
    return a, views, total, len(vals), reason


def build_daily(
    topics: Sequence[TopicMeta],
    days: Sequence[dt.date],
    diet_daily: dict[tuple, dict[str, Any]],
    article_daily: dict[str, dict[dt.date, int | None]],
    total_daily: dict[dt.date, int | None],
    log_offset: int,
    sessions: Sequence[Session],
) -> pa.Table:
    cols: dict[str, list[Any]] = {f.name: [] for f in DAILY_SCHEMA}
    status = {d: session_status(d, sessions) for d in days}
    for t in topics:
        for d in days:
            r = _need(diet_daily, (t.topic_id, d), di.DAILY_FILE)
            a, v, tot, n, reason = daily_attention(
                t.articles, article_daily, total_daily, d, log_offset
            )
            s = status[d].session
            row = {
                "topic_id": t.topic_id,
                "date": d,
                "week_start": at.week_of(d),
                "n_match": r["n_match"],
                "n_speeches_all": r["n_speeches_all"],
                "n_meetings": r["n_meetings"],
                "had_meeting": r["n_meetings"] > 0,
                "attention": a,
                "views": v,
                "total_views": tot,
                "n_articles": n,
                "attention_missing_reason": reason,
                "in_session": s is not None,
                "session": None if s is None else s.session,
            }
            for k, val in row.items():
                cols[k].append(val)
    return pa.table(cols, DAILY_SCHEMA)


def build_shocks(shocks: pa.Table) -> pa.Table:
    """もとのショックの表から、分析期間の行だけを、並びを変えずに取り出す。"""
    mask = shocks.column("in_period")
    return shocks.filter(mask)


@dataclass
class Built:
    weekly: pa.Table
    daily: pa.Table
    shocks: pa.Table


def build_tables(
    interim: Path,
    topics_path: Path,
    shocks_path: Path,
    sessions_path: Path,
    triggers_path: Path,
) -> Built:
    interim = Path(interim)
    cfg = at.load_config(shocks_path)
    topics = load_topic_meta(topics_path)
    wt = {t.id: t.articles for t in wikimedia.load_topics(topics_path)}
    if [t.topic_id for t in topics] != list(wt):
        raise ValueError("論点の並びが読み込みの関数のあいだで違う")
    sessions = load_sessions(sessions_path)
    weeks = _period_weeks(cfg)
    days = _period_days(cfg)

    diet = _index(pq.read_table(interim / di.WEEKLY_FILE), ("topic_id", "week_start"))
    diet_daily = _index(pq.read_table(interim / di.DAILY_FILE), ("topic_id", "date"))
    aw = pq.read_table(interim / at.WEEKLY_FILE).to_pylist()
    attn = {
        (r["topic_id"], r["week"]): r
        for r in aw
        if r["log_offset"] == cfg.main.log_offset
    }
    shocks_all = pq.read_table(interim / at.SHOCKS_FILE)
    main_shocks: dict[tuple, dict[str, Any]] = {}
    for r in shocks_all.to_pylist():
        if r["is_main"] and r["in_period"]:
            main_shocks[(r["topic_id"], r["week"])] = r
    triggers = load_triggers(triggers_path, interim)

    article_daily, total_daily, (lo, hi) = at.load_daily(interim)
    if not (lo <= days[0] and days[-1] <= hi):
        raise ValueError("分析期間の日が閲覧数の取得期間の外にある")

    weekly = build_weekly(topics, weeks, diet, attn, main_shocks, triggers, sessions)
    daily = build_daily(
        topics,
        days,
        diet_daily,
        article_daily,
        total_daily,
        cfg.main.log_offset,
        sessions,
    )
    return Built(weekly, daily, build_shocks(shocks_all))


# ---------------------------------------------------------------- 確認


def _count_by_topic(rows: Sequence[dict[str, Any]], pred) -> dict[str, int]:
    c: Counter = Counter()
    for r in rows:
        c[r["topic_id"]] += 0
        if pred(r):
            c[r["topic_id"]] += 1
    return dict(c)


def _range(xs: Sequence[float]) -> dict[str, float | None]:
    return {"min": min(xs) if xs else None, "max": max(xs) if xs else None}


def checks(built: Built, interim: Path, cfg: at.Config) -> dict[str, Any]:
    """件数、欠測、値の範囲、もとの表との一致。国会側と注目側を突き合わせない。"""
    interim = Path(interim)
    w = built.weekly.to_pylist()
    d = built.daily.to_pylist()
    topics = list(dict.fromkeys(r["topic_id"] for r in w))
    weeks = sorted({r["week_start"] for r in w})
    main_ids = {r["topic_id"] for r in w if r["main_analysis"]}

    y_missing = _count_by_topic(w, lambda r: r["y_per_1000"] is None)
    a_missing = _count_by_topic(w, lambda r: r["attention"] is None)
    a_reasons = Counter(
        r["attention_missing_reason"] for r in w if r["attention"] is None
    )
    shocks = _count_by_topic(w, lambda r: r["shock_main"])
    per_topic = [
        {
            "topic_id": t,
            "y_missing_weeks": y_missing[t],
            "attention_missing_weeks": a_missing[t],
            "main_shocks": shocks[t],
        }
        for t in topics
    ]
    by_week = {r["week_start"]: r for r in w if r["topic_id"] == topics[0]}

    # もとの表との一致。パネルの列ごとに、値の違う行の数を数える。
    diet = _index(pq.read_table(interim / di.WEEKLY_FILE), ("topic_id", "week_start"))
    attn = {
        (r["topic_id"], r["week"]): r
        for r in pq.read_table(interim / at.WEEKLY_FILE).to_pylist()
        if r["log_offset"] == cfg.main.log_offset
    }
    diet_cols = [
        "n_match",
        "n_speeches_all",
        "n_meeting_days",
        "n_meetings",
        "n_meetings_touched",
        "n_chars_match",
        "n_chars_substantive",
        "share_chars",
        "share_meetings",
    ]
    attn_cols = {
        "attention": "attention",
        "views": "views",
        "total_views": "total_views",
        "n_articles": "n_articles",
        "attention_missing_reason": "missing_reason",
    }
    mism: Counter = Counter()
    y_vs_share = 0
    for r in w:
        k = (r["topic_id"], r["week_start"])
        o = diet[k]
        for c in diet_cols:
            mism[c] += r[c] != o[c]
        s = o["share_speeches_all"]
        y = r["y_per_1000"]
        if (s is None) != (y is None) or (
            s is not None and abs(y - Y_SCALE * s) > 1e-9 * max(1.0, abs(y))
        ):
            y_vs_share += 1
        oa = attn[k]
        for c, oc in attn_cols.items():
            mism[c] += r[c] != oa[oc]

    # 日次の合計が週次と合うか（国会側どうし、注目側の全体の閲覧数どうし）。
    sums: dict[tuple, list[int]] = {}
    for r in d:
        s = sums.setdefault((r["topic_id"], r["week_start"]), [0, 0, 0, 0])
        s[0] += r["n_match"]
        s[1] += r["n_speeches_all"]
        s[2] += r["n_meetings"]
        s[3] += r["total_views"]
    daily_vs_weekly = Counter()
    for r in w:
        s = sums[(r["topic_id"], r["week_start"])]
        daily_vs_weekly["n_match"] += s[0] != r["n_match"]
        daily_vs_weekly["n_speeches_all"] += s[1] != r["n_speeches_all"]
        daily_vs_weekly["n_meetings"] += s[2] != r["n_meetings"]
        daily_vs_weekly["total_views"] += s[3] != r["total_views"]

    shocks_tbl = built.shocks.to_pylist()
    main_rows = [r for r in shocks_tbl if r["is_main"]]
    ys = [r["y_per_1000"] for r in w if r["y_per_1000"] is not None]
    avals = [r["attention"] for r in w if r["attention"] is not None]
    da = [r["attention"] for r in d if r["attention"] is not None]
    return {
        "rows": {
            "weekly": len(w),
            "daily": len(d),
            "shocks": len(shocks_tbl),
            "shocks_main": len(main_rows),
        },
        "n_topics": len(topics),
        "n_topics_main_analysis": len(main_ids),
        "n_topics_validation": len({r["topic_id"] for r in w if r["validation"]}),
        "n_weeks": len(weeks),
        "n_days": len({r["date"] for r in d}),
        "y_missing_weeks_total": sum(y_missing.values()),
        "y_missing_weeks_per_topic": _range(list(y_missing.values())),
        "weeks_with_meetings_but_zero_denominator": sum(
            1 for r in w if r["n_meeting_days"] > 0 and r["n_speeches_all"] == 0
        ),
        "attention_missing_weeks_total": sum(a_missing.values()),
        "attention_missing_reasons": {
            str(k): v for k, v in sorted(a_reasons.items(), key=lambda x: str(x[0]))
        },
        "daily_attention_missing_days": sum(1 for r in d if r["attention"] is None),
        "daily_days_with_meeting": len({r["date"] for r in d if r["had_meeting"]}),
        "main_shocks_weekly": sum(shocks.values()),
        "main_shocks_main_analysis": sum(shocks[t] for t in main_ids),
        "main_shocks_in_shock_table": len(main_rows),
        "shocks_by_spec": dict(sorted(Counter(r["spec"] for r in shocks_tbl).items())),
        "trigger_ranked_rows": sum(1 for r in w if r["trigger_rank"] is not None),
        "trigger_outside_politics": sum(
            1 for r in w if r["trigger_outside_politics"] is True
        ),
        "trigger_outside_politics_main_analysis": sum(
            1 for r in w if r["trigger_outside_politics"] is True and r["main_analysis"]
        ),
        "in_session_weeks": sum(1 for r in by_week.values() if r["in_session"]),
        "dissolution_gap_weeks": sum(
            1 for r in by_week.values() if r["dissolution_gap"]
        ),
        "dissolution_gap_week_starts": [
            k.isoformat() for k, r in sorted(by_week.items()) if r["dissolution_gap"]
        ],
        "in_session_days": len({r["date"] for r in d if r["in_session"]}),
        "range": {
            "y_per_1000": _range(ys),
            "attention": _range(avals),
            "daily_attention": _range(da),
        },
        "mismatch_vs_source": {
            **{c: int(mism[c]) for c in [*diet_cols, *attn_cols]},
            "y_per_1000_vs_share_speeches_all": y_vs_share,
        },
        "mismatch_daily_sum_vs_weekly": dict(daily_vs_weekly),
        "per_topic": per_topic,
    }


# ---------------------------------------------------------------- 書き出しと版


def table_bytes(table: pa.Table) -> bytes:
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd")
    return buf.getvalue()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe_diff(old: pa.Table, new: pa.Table) -> list[str]:
    """2つの表の違いを、行数・列・列ごとの違う値の数で書く。"""
    out = []
    if old.schema != new.schema:
        out.append(f"列が違う: もと {old.schema.names} / 新 {new.schema.names}")
    if old.num_rows != new.num_rows:
        out.append(f"行数が違う: もと {old.num_rows} / 新 {new.num_rows}")
        return out
    for name in new.schema.names:
        if name not in old.schema.names:
            continue
        a = old.column(name).to_pylist()
        b = new.column(name).to_pylist()
        n = sum(x != y for x, y in zip(a, b, strict=True))
        if n:
            out.append(f"{name}: {n} 行で値が違う")
    if not out:
        out.append("値は同じで、ファイルのバイト列だけが違う")
    return out


class FrozenMismatch(RuntimeError):
    """固定した版と中身が違う。"""


def _rel(path: Path) -> str:
    """記録に書くパス。作業フォルダの中なら相対パス、外ならファイル名だけ。"""
    p = Path(path)
    try:
        return p.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return p.name


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip()


def _rows_csv(path: Path) -> int:
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return sum(1 for _ in csv.DictReader(f))


def manifest(
    outputs: dict[str, bytes],
    tables: dict[str, pa.Table],
    interim: Path,
    configs: dict[str, Path],
    cfg: at.Config,
    check: dict[str, Any],
    today: dt.date,
) -> dict[str, Any]:
    status = _git("status", "--porcelain", "--", "src", "config", "annotation")
    return {
        "version": "v1",
        "built_on": today.isoformat(),
        "code_commit": _git("rev-parse", "HEAD"),
        "code_dirty": None if status is None else bool(status),
        "period": {
            "first_week": cfg.first_week.isoformat(),
            "last_week": cfg.last_week.isoformat(),
            "first_day": cfg.first_week.isoformat(),
            "last_day": (cfg.last_week + dt.timedelta(days=6)).isoformat(),
            "n_weeks": check["n_weeks"],
            "n_days": check["n_days"],
        },
        "n_topics": check["n_topics"],
        "n_topics_main_analysis": check["n_topics_main_analysis"],
        "main_spec": cfg.main.name,
        "inputs": [
            {
                "file": f"interim/{name}",
                "sha256": sha256_file(interim / name),
                "rows": pq.ParquetFile(interim / name).metadata.num_rows,
            }
            for name in INPUT_FILES
        ],
        "configs": [
            {
                "file": _rel(p),
                "sha256": sha256_file(p),
                **({"rows": _rows_csv(p)} if p.suffix == ".csv" else {}),
            }
            for p in configs.values()
        ],
        "outputs": [
            {"file": name, "rows": tables[name].num_rows, "sha256": sha256_bytes(b)}
            for name, b in outputs.items()
        ],
        "checks": {k: v for k, v in check.items() if k != "per_topic"},
        "checks_per_topic": check["per_topic"],
    }


def write_frozen(
    out_dir: Path,
    tables: dict[str, pa.Table],
    make_manifest,
    force: bool = False,
) -> str:
    """出力を書く。返り値は "written"（書いた）か "unchanged"（同じなので触らない）。

    既存のファイルと中身が違えば、force でない限り FrozenMismatch を投げ、何も書かない。
    """
    out_dir = Path(out_dir)
    data = {name: table_bytes(t) for name, t in tables.items()}
    diffs: list[str] = []
    same = True
    for name, b in data.items():
        path = out_dir / name
        if not path.exists():
            same = False
            continue
        old = path.read_bytes()
        if old != b:
            same = False
            diffs += [
                f"{name}: {x}" for x in describe_diff(pq.read_table(path), tables[name])
            ]
    if diffs and not force:
        raise FrozenMismatch("\n".join(diffs))
    if same and (out_dir / MANIFEST_FILE).exists():
        return "unchanged"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, b in data.items():
        tmp = out_dir / (name + ".tmp")
        tmp.write_bytes(b)
        os.replace(tmp, out_dir / name)
    m = make_manifest(data)
    (out_dir / MANIFEST_FILE).write_text(
        json.dumps(m, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return "written"


def run_build(
    data_dir: Path,
    out_dir: Path,
    topics_path: Path = DEFAULT_TOPICS,
    shocks_path: Path = DEFAULT_SHOCKS,
    sessions_path: Path = DEFAULT_SESSIONS,
    triggers_path: Path = DEFAULT_TRIGGERS,
    force: bool = False,
    today: dt.date | None = None,
) -> tuple[str, dict[str, Any]]:
    interim = Path(data_dir) / "interim"
    cfg = at.load_config(shocks_path)
    built = build_tables(
        interim, topics_path, shocks_path, sessions_path, triggers_path
    )
    check = checks(built, interim, cfg)
    tables = {
        WEEKLY_FILE: built.weekly,
        DAILY_FILE: built.daily,
        SHOCKS_FILE: built.shocks,
    }
    configs = {
        "topics": Path(topics_path),
        "shocks": Path(shocks_path),
        "sessions": Path(sessions_path),
        "triggers": Path(triggers_path),
    }
    day = today or dt.date.today()
    result = write_frozen(
        out_dir,
        tables,
        lambda data: manifest(data, tables, interim, configs, cfg, check, day),
        force=force,
    )
    return result, check


def run_check(
    data_dir: Path, out_dir: Path, shocks_path: Path = DEFAULT_SHOCKS
) -> dict[str, Any]:
    """固定したパネルを読み、もとの表と照らして確認の値を出す。"""
    out_dir = Path(out_dir)
    built = Built(
        pq.read_table(out_dir / WEEKLY_FILE),
        pq.read_table(out_dir / DAILY_FILE),
        pq.read_table(out_dir / SHOCKS_FILE),
    )
    return checks(built, Path(data_dir) / "interim", at.load_config(shocks_path))


# ---------------------------------------------------------------- CLI


def _print_checks(c: dict[str, Any]) -> None:
    print(
        json.dumps(
            {k: v for k, v in c.items() if k != "per_topic"},
            ensure_ascii=False,
            indent=1,
            default=str,
        )
    )
    print("論点ごと（Y の欠測の週、A の欠測の週、主仕様のショック）")
    for r in c["per_topic"]:
        print(
            f"  {r['topic_id']:<24} {r['y_missing_weeks']:>4} "
            f"{r['attention_missing_weeks']:>4} {r['main_shocks']:>3}"
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m kokkai_agenda.panel")
    sub = p.add_subparsers(dest="command", required=True)
    for name, help_ in (
        ("build", "固定パネルを作る"),
        ("check", "固定したパネルを、もとの表と照らして確かめる"),
    ):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument(
            "--data-dir",
            type=Path,
            default=DEFAULT_DATA,
            help="interim/ を含むフォルダ。既定は環境変数 KA_DATA_DIR か data",
        )
        sp.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
        sp.add_argument("--shocks", type=Path, default=DEFAULT_SHOCKS)
        if name == "build":
            sp.add_argument("--topics", type=Path, default=DEFAULT_TOPICS)
            sp.add_argument("--sessions", type=Path, default=DEFAULT_SESSIONS)
            sp.add_argument("--triggers", type=Path, default=DEFAULT_TRIGGERS)
            sp.add_argument(
                "--force", action="store_true", help="中身が違っても上書きする"
            )
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    if args.command == "check":
        _print_checks(run_check(args.data_dir, args.out_dir, args.shocks))
        return 0
    try:
        result, check = run_build(
            args.data_dir,
            args.out_dir,
            topics_path=args.topics,
            shocks_path=args.shocks,
            sessions_path=args.sessions,
            triggers_path=args.triggers,
            force=args.force,
        )
    except FrozenMismatch as e:
        print(
            "固定した版と中身が違うので、上書きしない（--force で上書きする）。",
            file=sys.stderr,
        )
        print(str(e), file=sys.stderr)
        return 3
    _print_checks(check)
    if result == "unchanged":
        print(f"{args.out_dir} の版と同じ中身なので、書き換えない。")
    else:
        print(f"{args.out_dir} に書いた。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
