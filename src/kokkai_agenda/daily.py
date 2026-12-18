"""毎日の更新。

    python -m kokkai_agenda.daily

新しいデータを取り、前処理と指標を作り直し、ダッシュボード（site/）を書き直す。
段階は STAGES の順に進み、1つが失敗するか異常（error）を見つけたら、そこで止まる。
止まった日に同じコマンドをもう一度動かすと、終わった段階を飛ばして続きから進む。

取得は既存のクライアント（kokkai.KokkaiClient、wikimedia.Fetcher）を使い、間隔と
再試行はそのままにする。新しく取った生データは、まず日付ごとの仮置き場
（data/raw/kokkai_daily/、data/raw/wikimedia_daily/）に置き、異常がないことを
確かめてから data/raw/kokkai、data/raw/wikimedia へ移す。異常で止まったときは、
前処理が読む生データは前日のままである。

実行の記録は ops_dir/runs/ に1実行1ファイルで書く。設定は config/daily.yaml、
手順は docs/operations.md にある。固定パネル（data/frozen/）、reports/、config/ には
書き込まない。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import shutil
import statistics
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml

from kokkai_agenda import attention, kokkai, wikimedia
from kokkai_agenda import diet_index as di
from kokkai_agenda import preprocess_speech as ps
from kokkai_agenda import preprocess_wiki as pw
from kokkai_agenda import publish as publish_mod
from kokkai_agenda import site as site_mod

log = logging.getLogger("kokkai_agenda.daily")

DEFAULT_CONFIG = Path("config/daily.yaml")
STAGES = (
    "wikimedia",
    "kokkai",
    "speeches",
    "pageviews",
    "diet_index",
    "attention",
    "site",
    "publish",
)
FETCH_STAGES = ("wikimedia", "kokkai")
ERROR = "error"
WARNING = "warning"

# 例外で止まる条件。設定で warning にはできない。
EXCEPTION_CHECKS = ("api_unavailable", "request_rejected", "unexpected_response")
LEVEL_CHECKS = (
    *EXCEPTION_CHECKS,
    "article_missing",
    "article_renamed",
    "redirect_changed",
    "disambiguation",
    "article_zero_views",
    "meeting_speech_count",
    "kokkai_stale",
)
OTHER_CHECKS = (
    "aggregate_views",
    "kokkai_records_decreased",
    "wikimedia_stale",
    "articles_not_posted",
)

STATUS_CODES = {
    "missing": "article_missing",
    "renamed": "article_renamed",
    "redirect_target_not_listed": "redirect_changed",
    "disambiguation": "disambiguation",
}

EXIT_OK = 0
EXIT_STOPPED = 1
EXIT_NOT_STARTED = 2


# ---------------------------------------------------------------- 設定


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    ops_dir: Path
    site_dir: Path
    topics: Path
    preprocess: Path
    shocks: Path
    refetch_days: int
    wiki_first_day: dt.date
    checks: dict[str, dict[str, Any]]
    publish_enabled: bool = False
    publish_remote: str = publish_mod.DEFAULT_REMOTE
    publish_branch: str = publish_mod.DEFAULT_BRANCH

    @property
    def raw(self) -> Path:
        return self.data_dir / "raw"

    @property
    def interim(self) -> Path:
        return self.data_dir / "interim"


class ConfigError(ValueError):
    pass


def load_settings(path: Path = DEFAULT_CONFIG, **overrides: Path | None) -> Settings:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    paths = {k: Path(v) for k, v in (cfg.get("paths") or {}).items()}
    for k, v in overrides.items():
        if v is not None:
            paths[k] = Path(v)
    checks = cfg.get("checks") or {}
    for name in (*LEVEL_CHECKS, *OTHER_CHECKS):
        if name not in checks:
            raise ConfigError(f"checks に {name} がない")
    for name in LEVEL_CHECKS:
        if checks[name].get("level") not in (ERROR, WARNING):
            raise ConfigError(f"checks.{name}.level は error か warning にする")
    for name in EXCEPTION_CHECKS:
        if checks[name]["level"] != ERROR:
            raise ConfigError(f"checks.{name} は取れないデータの条件なので error のみ")
    first = (cfg.get("wikimedia") or {}).get("first_day", "2016-01-01")
    pub = cfg.get("publish") or {}
    if not isinstance(pub.get("enabled", False), bool):
        raise ConfigError("publish.enabled は true か false にする")
    try:
        return Settings(
            data_dir=paths["data_dir"],
            ops_dir=paths["ops_dir"],
            site_dir=paths["site_dir"],
            topics=paths["topics"],
            preprocess=paths["preprocess"],
            shocks=paths["shocks"],
            refetch_days=int(cfg["kokkai"]["refetch_days"]),
            wiki_first_day=first
            if isinstance(first, dt.date)
            else dt.date.fromisoformat(str(first)),
            checks=checks,
            publish_enabled=pub.get("enabled", False),
            publish_remote=str(pub.get("remote", publish_mod.DEFAULT_REMOTE)),
            publish_branch=str(pub.get("branch", publish_mod.DEFAULT_BRANCH)),
        )
    except KeyError as exc:
        raise ConfigError(f"設定に {exc} がない") from exc


# ---------------------------------------------------------------- 実行の記録


@dataclass
class Anomaly:
    code: str
    level: str
    stage: str
    message: str
    accepted: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "level": self.level,
            "stage": self.stage,
            "message": self.message,
            "accepted": self.accepted,
        }


class StopForAnomaly(Exception):
    """error の異常があったので、この段階で止めた。"""


class StageError(Exception):
    """段階の中で見つけた、条件名つきの失敗。"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _iso_now(now: Callable[[], dt.datetime]) -> str:
    return now().isoformat(timespec="seconds")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_json(path: Path, data: Any) -> None:
    _atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=1) + "\n")


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


class Run:
    """1回の実行。異常の判定と、記録のファイルへの書き出しを受け持つ。"""

    def __init__(
        self,
        settings: Settings,
        as_of: dt.date,
        accept: Iterable[str],
        now: Callable[[], dt.datetime],
    ):
        self.settings = settings
        self.as_of = as_of
        self.accept = set(accept)
        self.now = now
        started = now()
        base = started.strftime("%Y%m%dT%H%M%S_%f")
        self.run_id, i = base, 1
        while (settings.ops_dir / "runs" / f"{self.run_id}.json").exists():
            self.run_id = f"{base}_{i:02d}"  # 同じ時刻の記録を上書きしない
            i += 1
        self.path = settings.ops_dir / "runs" / f"{self.run_id}.json"
        self.anomalies: list[Anomaly] = []
        self.stage = "start"
        self.record: dict[str, Any] = {
            "run_id": self.run_id,
            "as_of": as_of.isoformat(),
            "started_at": started.isoformat(timespec="seconds"),
            "finished_at": None,
            "status": "running",
            "accepted": sorted(self.accept),
            "stages": {name: {"status": "pending"} for name in STAGES},
            "anomalies": [],
            "latest": {},
            "message": None,
        }

    @property
    def utc_today(self) -> dt.date:
        return self.now().astimezone(dt.UTC).date()

    def utc_now(self) -> dt.datetime:
        return self.now().astimezone(dt.UTC)

    def check(self, name: str) -> dict[str, Any]:
        return self.settings.checks[name]

    def flag(self, code: str, message: str, level: str | None = None) -> Anomaly:
        level = level or self.check(code)["level"]
        accepted = level == ERROR and code in self.accept
        a = Anomaly(code, WARNING if accepted else level, self.stage, message, accepted)
        self.anomalies.append(a)
        (log.error if a.level == ERROR else log.warning)(
            "[%s] %s%s", code, message, "（--accept で進める）" if accepted else ""
        )
        self.save()
        return a

    def stop_if_errors(self) -> None:
        errors = [
            a for a in self.anomalies if a.stage == self.stage and a.level == ERROR
        ]
        if errors:
            codes = sorted({a.code for a in errors})
            raise StopForAnomaly(f"異常 {len(errors)} 件（{', '.join(codes)}）")

    def save(self) -> None:
        self.record["anomalies"] = [a.as_dict() for a in self.anomalies]
        _write_json(self.path, self.record)


class State:
    """その日の段階の進み具合。再実行で続きから進むために使う。"""

    def __init__(self, path: Path):
        self.path = path
        data = _read_json(path) or {}
        self.completed: list[str] = data.get("completed", [])
        self.results: dict[str, Any] = data.get("results", {})

    def done(self, stage: str, result: dict[str, Any]) -> None:
        if stage not in self.completed:
            self.completed.append(stage)
        self.results[stage] = result
        _write_json(self.path, {"completed": self.completed, "results": self.results})


class Lock:
    """同時に2つ動かさないための印。会議録の間隔は1つのプロセスの中でしか守れない。"""

    def __init__(self, path: Path):
        self.path = path
        self.held = False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
        self.held = True

    def release(self) -> None:
        if self.held:
            self.path.unlink(missing_ok=True)
            self.held = False


# ---------------------------------------------------------------- 例外の分類


def classify(exc: BaseException, stage: str) -> str:
    """例外を異常の条件名にする。取得以外の段階の失敗は stage_failed とする。"""
    if isinstance(exc, StageError):
        return exc.code
    if isinstance(exc, kokkai.RetriesExhausted):
        return "api_unavailable"
    if isinstance(exc, kokkai.RequestRejected):
        return "request_rejected"
    if isinstance(exc, kokkai.UnexpectedResponse):
        return "unexpected_response"
    if isinstance(exc, wikimedia.FetchError):
        text = str(exc)
        if "は再試行しない" in text or "MediaWiki API" in text:
            return "request_rejected"
        return "api_unavailable"
    if stage in FETCH_STAGES and isinstance(
        exc, (pw.PageviewsDataError, KeyError, TypeError, ValueError)
    ):
        return "unexpected_response"
    return "stage_failed"


# ---------------------------------------------------------------- Wikimedia


def _check_pageviews_body(body: bytes) -> None:
    data = json.loads(body)
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise StageError("unexpected_response", "閲覧数の応答に items の配列がない")
    for item in items:
        ts, views = item.get("timestamp"), item.get("views")
        if not isinstance(ts, str) or len(ts) < 8 or not isinstance(views, int):
            raise StageError(
                "unexpected_response", f"閲覧数の応答の項目の形が違う: {item!r}"[:200]
            )


def _record_series(root: Path, rec: dict[str, Any]) -> pw.Series:
    body = (root / rec["path"]).read_bytes()
    if rec["status"] == 200:
        _check_pageviews_body(body)
    cond = rec["condition"]
    return pw.parse_series(
        body,
        rec["status"],
        dt.date.fromisoformat(cond["start"]),
        dt.date.fromisoformat(cond["end"]),
    )


def article_coverage(raw_wiki: Path) -> dict[str, pw.Series]:
    """記事名ごとに、保存済みの応答をつないだ系列。系列がない記事名は入らない。"""
    store = wikimedia.RawStore(raw_wiki)
    recs: dict[str, list[dict[str, Any]]] = {}
    for rec in store.records.values():
        if rec.get("kind") == "per-article":
            recs.setdefault(rec["condition"]["article"].strip(), []).append(rec)
    return {
        a: pw.merge_series([_record_series(raw_wiki, r) for r in rs])
        for a, rs in recs.items()
    }


def check_status(
    run: Run, status: dict[str, Any], previous: dict[str, Any] | None
) -> None:
    for w in status["warnings"]:
        code = STATUS_CODES.get(w["code"], "unexpected_response")
        run.flag(code, f"{w['article']}: [{w['code']}] {w['message']}")
    if not previous:
        return
    for name, info in status["articles"].items():
        before = (previous.get("articles") or {}).get(name)
        if before is None or "redirect_to" not in info:
            continue
        if before.get("redirect_to") != info.get("redirect_to"):
            run.flag(
                "redirect_changed",
                f"{name}: 転送先が {before.get('redirect_to')} から"
                f" {info.get('redirect_to')} に変わった",
            )


def _median_before(series: pw.Series, last: dt.date, days: int) -> float | None:
    first = last - dt.timedelta(days=days - 1)
    if first < series.start or last > series.end:
        return None
    return statistics.median(series.views.get(d, 0) for d in pw.calendar(first, last))


def check_aggregate(run: Run, before: pw.Series, new: pw.Series | None) -> list[dict]:
    if new is None or not new.views:
        return []
    c = run.check("aggregate_views")
    last = max(before.views)
    base = [
        before.views[d]
        for d in pw.calendar(last - dt.timedelta(days=c["baseline_days"] - 1), last)
        if d in before.views
    ]
    if len(base) < c["baseline_days"] // 2:
        return []
    med = statistics.median(base)
    out = []
    for d, v in sorted(new.views.items()):
        ratio = v / med
        out.append({"date": d.isoformat(), "views": v, "ratio": round(ratio, 4)})
        msg = (
            f"{d}: 日本語版全体の閲覧数 {v:,} は、直前{c['baseline_days']}日の"
            f"中央値 {med:,.0f} の {ratio:.3f} 倍"
        )
        if ratio < c["error_below"] or ratio > c["error_above"]:
            run.flag("aggregate_views", msg, ERROR)
        elif ratio < c["warning_below"] or ratio > c["warning_above"]:
            run.flag("aggregate_views", msg, WARNING)
    return out


def check_zero_views(
    run: Run, before: dict[str, pw.Series], new: dict[str, pw.Series]
) -> None:
    c = run.check("article_zero_views")
    for a, s in sorted(new.items()):
        old = before.get(a)
        if old is None or sum(s.views.values()) > 0:
            continue
        med = _median_before(old, old.end, c["baseline_days"])
        if med is not None and med >= c["min_median"]:
            run.flag(
                "article_zero_views",
                f"{a}: 直前{c['baseline_days']}日の中央値 {med:g} の記事で、"
                f"{s.start}〜{s.end} の閲覧数がすべて0（HTTP {s.status}）",
            )


def check_wikimedia_stale(run: Run, latest: dt.date) -> int:
    c = run.check("wikimedia_stale")
    lag = (run.utc_today - latest).days
    msg = f"閲覧数の最新日は {latest}（UTC の今日から {lag} 日前）"
    if lag >= c["error_days"]:
        run.flag("wikimedia_stale", msg, ERROR)
    elif lag >= c["warning_days"]:
        run.flag("wikimedia_stale", msg, WARNING)
    return lag


def _first_revision_dates(
    raw_wiki: Path, articles: list[str], overrides: dict[str, pw.Override]
) -> dict[str, dt.date | None]:
    """記事名ごとの初版の日。前処理と同じく、上書きがあれば参照先のページの日を使う。"""
    store = wikimedia.RawStore(raw_wiki / pw.FIRST_REVISION_DIR)
    out: dict[str, dt.date | None] = {}
    for a in articles:
        ov = overrides.get(a)
        out[a] = pw.load_first_revision(store, ov.history_page if ov else a).date
    return out


def unposted_from(
    run: Run,
    starts: dict[str, dt.date],
    new: dict[str, pw.Series],
    first_revs: dict[str, dt.date | None],
    check_from: dt.date,
    latest: dt.date,
) -> dt.date | None:
    """記事ごとの閲覧数がまだ載っていない最初の日。なければ None。

    check_from から latest までの各日について、その日に追跡している記事名
    （取得の範囲に入り、初版の日を過ぎているもの）の min_missing_share 以上が
    応答にない日を、まだ載っていない日とみなす。
    """
    share = run.check("articles_not_posted")["min_missing_share"]
    if check_from > latest:
        return None
    for d in pw.calendar(check_from, latest):
        tracked = [
            a
            for a, st in starts.items()
            if st <= d and first_revs.get(a) is not None and first_revs[a] <= d
        ]
        if not tracked:
            continue
        missing = [a for a in tracked if a not in new or d not in new[a].views]
        if len(missing) >= share * len(tracked):
            run.flag(
                "articles_not_posted",
                f"{d}: 追跡している記事名 {len(tracked)} 件のうち {len(missing)} 件が"
                f"応答にない。まだ載っていない日とみなし、{d} 以降は取り込まずに"
                "次の実行で取り直す",
                WARNING,
            )
            return d
    return None


def promote_wikimedia(
    staging_root: Path, raw_wiki: Path, keep_articles: set[str]
) -> int:
    """仮置き場の応答を本来の場所へ移す。

    記事ごとの応答は keep_articles に入っているものだけを移す（まだ載っていない日を
    含む応答は移さない）。全体の404は、データがないので移さない。
    """
    staging = wikimedia.RawStore(staging_root)
    main = wikimedia.RawStore(raw_wiki)
    n = 0
    for req_id, rec in staging.records.items():
        if rec.get("kind") == "aggregate" and rec.get("status") != 200:
            continue
        if rec.get("kind") == "per-article" and req_id not in keep_articles:
            continue
        body = (staging_root / rec["path"]).read_bytes()
        rest = {k: v for k, v in rec.items() if k not in ("id", "path")}
        main.save(req_id, rec["path"], body, rest)
        n += 1
    status = staging_root / "status" / "article_status.json"
    if status.is_file():
        _atomic_write_text(
            raw_wiki / "status" / "article_status.json",
            status.read_text(encoding="utf-8"),
        )
    shutil.rmtree(staging_root)
    return n


def stage_wikimedia(run: Run, fetcher: wikimedia.Fetcher) -> dict[str, Any]:
    s = run.settings
    raw_wiki = s.raw / "wikimedia"
    staging_root = s.raw / "wikimedia_daily" / run.as_of.isoformat()
    staging = wikimedia.RawStore(staging_root)
    topics = wikimedia.load_topics(s.topics)
    articles = wikimedia.unique_articles(topics)
    summary = wikimedia.Summary()

    # 記事の状態（存在・転送・曖昧さ回避）。前回の結果と比べる。
    previous = _read_json(raw_wiki / "status" / "article_status.json")
    status = wikimedia.run_check(fetcher, staging, topics, summary, now=run.utc_now)
    check_status(run, status, previous)

    # 初版の日。取得済みのページは取り直さない（論点に足された記事名だけを取る）。
    overrides = pw.load_overrides(ps.load_config(s.preprocess))
    pw.fetch_first_revisions(
        fetcher,
        wikimedia.RawStore(raw_wiki / pw.FIRST_REVISION_DIR),
        pw.titles_to_fetch(articles, overrides),
        summary,
        now=run.utc_now,
    )

    # 日本語版全体。前回の最新日の翌日から、UTC の昨日まで。
    # 応答の最後の日を最新日とする。
    try:
        before_agg = pw.load_aggregate_merged(raw_wiki)
    except pw.PageviewsDataError as exc:
        raise StageError(
            "stage_failed", f"{exc}。先に過去分の一括取得を終える"
        ) from exc
    if not before_agg.views:
        raise StageError("stage_failed", "日本語版全体の閲覧数が1日分もない")
    agg_last = max(before_agg.views)
    yesterday = run.utc_today - dt.timedelta(days=1)
    latest = agg_last
    new_agg: pw.Series | None = None
    if agg_last < yesterday:
        a0 = agg_last + dt.timedelta(days=1)
        wikimedia.fetch_aggregate(
            fetcher, staging, a0, yesterday, summary, now=run.utc_now
        )
        rec = staging.records[f"aggregate-{a0:%Y%m%d}_{yesterday:%Y%m%d}"]
        new_agg = _record_series(staging_root, rec)
        if new_agg.views:
            latest = max(new_agg.views)
    ratios = check_aggregate(run, before_agg, new_agg)

    # 記事ごと。記事名ごとに、前回の最後の日の翌日から最新日まで。
    before = article_coverage(raw_wiki)
    starts = {
        a: before[a].end + dt.timedelta(days=1) if a in before else s.wiki_first_day
        for a in articles
    }

    def fetch_until(end: dt.date) -> tuple[dict[str, pw.Series], set[str]]:
        groups: dict[dt.date, list[str]] = {}
        for a, start in starts.items():
            if start <= end:
                groups.setdefault(start, []).append(a)
        for start, names in sorted(groups.items()):
            wikimedia.fetch_articles(
                fetcher,
                staging,
                [wikimedia.Topic("daily", "daily", tuple(names))],
                start,
                end,
                summary,
                now=run.utc_now,
            )
        got: dict[str, pw.Series] = {}
        ids: set[str] = set()
        for req_id, rec in staging.records.items():
            if rec.get("kind") != "per-article":
                continue
            cond = rec["condition"]
            a = cond["article"].strip()
            if (
                starts.get(a) == dt.date.fromisoformat(cond["start"])
                and cond["end"] == end.isoformat()
            ):
                got[a] = _record_series(staging_root, rec)
                ids.add(req_id)
        return got, ids

    new, keep = fetch_until(latest)
    first_revs = _first_revision_dates(raw_wiki, articles, overrides)
    # 調べるのは、前回の全体の最新日より後の日（今回新しく取った日）だけである。
    cutoff = unposted_from(
        run, starts, new, first_revs, agg_last + dt.timedelta(days=1), latest
    )
    if cutoff is not None:
        # まだ載っていない日とそれ以降は取り込まない。前日までを取り直して使い、
        # 次の実行で cutoff から取り直す。
        latest = cutoff - dt.timedelta(days=1)
        new, keep = (
            fetch_until(latest)
            if any(st <= latest for st in starts.values())
            else ({}, set())
        )
    check_zero_views(run, before, new)
    lag = check_wikimedia_stale(run, latest)
    run.record["latest"]["wikimedia"] = latest.isoformat()

    run.stop_if_errors()
    promoted = promote_wikimedia(staging_root, raw_wiki, keep)
    return {
        "latest": latest.isoformat(),
        "articles_not_posted_from": cutoff.isoformat() if cutoff else None,
        "lag_days": lag,
        "new_days": (latest - agg_last).days,
        "articles_updated": len(new),
        "aggregate_ratio": ratios,
        "responses_fetched": summary.fetched,
        "responses_skipped": summary.skipped,
        "responses_404": summary.not_found,
        "responses_promoted": promoted,
        "requests": fetcher.requests,
        "retries_429": fetcher.retries_429,
        "retries_other": fetcher.retries_other,
        "fetch_warnings": summary.warnings[:50],
    }


# ---------------------------------------------------------------- 会議録


def _span(name: str) -> tuple[dt.date, dt.date] | None:
    a, _, b = name.partition("_")
    try:
        return dt.date.fromisoformat(a), dt.date.fromisoformat(b)
    except ValueError:
        return None


def _single_month(name: str) -> tuple[int, int] | None:
    sp = _span(name)
    if sp is None or (sp[0].year, sp[0].month) != (sp[1].year, sp[1].month):
        return None
    return sp[0].year, sp[0].month


def _month_end(d: dt.date) -> dt.date:
    nxt = dt.date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    return nxt - dt.timedelta(days=1)


def read_meetings(dirs: Iterable[Path]) -> dict[str, tuple[dt.date, int]]:
    """会議ID -> (開催日, 発言数)。発言数は会議録情報（発言番号0）を除く。"""
    out: dict[str, tuple[dt.date, int]] = {}
    for d in dirs:
        for path in sorted(d.glob("*.json")):
            data = json.loads(path.read_bytes())
            for m in data.get("meetingRecord") or []:
                try:
                    iid = m["issueID"]
                    day = dt.date.fromisoformat(m["date"])
                    speeches = m["speechRecord"]
                    n = sum(1 for sp in speeches if int(sp["speechOrder"]) != 0)
                except (KeyError, TypeError, ValueError) as exc:
                    raise StageError(
                        "unexpected_response",
                        f"{path.parent.name}/{path.name}: "
                        f"会議の項目が足りない（{exc!r}）",
                    ) from exc
                prev = out.get(iid)
                if prev is None or n > prev[1]:
                    out[iid] = (day, n)
    return out


class Progress:
    """仮置き場の中で、取り終えたディレクトリの一覧。

    取り終えていないディレクトリは、再実行のときに消して最初から取る。会議録は
    取得の途中で掲載が増えると総件数が変わり、続きのページと合わなくなるためである。
    """

    def __init__(self, root: Path):
        self.root = root
        self.path = root / "progress.json"
        self.done: list[str] = (_read_json(self.path) or {}).get("done", [])

    def fetch(self, rel: Path, fn: Callable[[], None]) -> bool:
        key = rel.as_posix()
        if key in self.done:
            return False
        target = self.root / rel
        if target.exists():
            shutil.rmtree(target)
        fn()
        self.done.append(key)
        _write_json(self.path, {"done": self.done})
        return True


def check_decrease(
    run: Run,
    month: str,
    old: dict[str, tuple[dt.date, int]],
    new: dict[str, tuple[dt.date, int]],
) -> dict[str, Any] | None:
    if not old:
        return None
    missing = sorted(set(old) - set(new))
    old_speeches = sum(n for _, n in old.values())
    lost = sum(old[i][1] for i in missing) + sum(
        max(0, old[i][1] - new[i][1]) for i in old if i in new
    )
    if not missing and lost == 0:
        return None
    share_m = len(missing) / len(old)
    share_s = lost / old_speeches if old_speeches else 0.0
    msg = (
        f"{month}: すでに取った一覧と比べて、会議 {len(missing)}/{len(old)} 件"
        f"（{share_m:.1%}）、発言 {lost}/{old_speeches} 件（{share_s:.1%}）が減った"
    )
    if missing:
        msg += f"。例: {', '.join(missing[:5])}"
    limit = run.check("kokkai_records_decreased")["error_share"]
    level = ERROR if max(share_m, share_s) > limit else WARNING
    run.flag("kokkai_records_decreased", msg, level)
    return {"month": month, "missing_meetings": len(missing), "lost_speeches": lost}


def promote_kokkai(stage_root: Path, main_root: Path, archive_root: Path) -> int:
    """仮置き場のディレクトリを data/raw/kokkai へ移す。

    置き換えるのは、同じ月の中に収まる古いディレクトリだけである。会議の一覧と検索の
    結果は、同じ月の古い取得を archive_root へ移してから入れる。全文は日ごとの
    ディレクトリで、同じ名前のものだけを置き換える。複数の月にまたがる過去分の
    ディレクトリ（検索の年ごとの結果など）は動かさない。
    """
    progress = Progress(stage_root)
    moved = 0
    for key in progress.done:
        rel = Path(key)
        src = stage_root / rel
        if not src.is_dir():
            continue  # 前の実行で移し終えた
        parent = main_root / rel.parent
        victims: list[Path] = []
        if parent.is_dir():
            if rel.parts[0] == "meeting":
                victims = [p for p in [parent / rel.name] if p.is_dir()]
            else:
                month = _single_month(rel.name)
                victims = [
                    p
                    for p in parent.iterdir()
                    if p.is_dir()
                    and month is not None
                    and _single_month(p.name) == month
                ]
        for v in victims:
            dest = archive_root / rel.parent / v.name
            i = 1
            while dest.exists():
                dest = archive_root / rel.parent / f"{v.name}.{i}"
                i += 1
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(v), str(dest))
        parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(main_root / rel))
        moved += 1
    manifest = stage_root / "manifest.jsonl"
    if manifest.is_file():
        main_root.mkdir(parents=True, exist_ok=True)
        with (main_root / "manifest.jsonl").open("a", encoding="utf-8") as f:
            f.write(manifest.read_text(encoding="utf-8"))
    shutil.rmtree(stage_root)
    return moved


def stage_kokkai(
    run: Run,
    get_client: Callable[[Callable[[dict], None]], kokkai.KokkaiClient],
) -> dict[str, Any]:
    s = run.settings
    main_root = s.raw / "kokkai"
    stage_root = s.raw / "kokkai_daily" / run.as_of.isoformat()
    staging = kokkai.Store(stage_root)
    # 拒否・再試行の記録は、仮置き場の manifest に書く。
    # 移すときに本来の manifest へ足す。
    client = get_client(staging.log)
    progress = Progress(stage_root)
    end = run.as_of - dt.timedelta(days=1)
    start = (end - dt.timedelta(days=s.refetch_days - 1)).replace(day=1)
    before_requests = client.stats.requests

    # 1. 会議の一覧を、月ごとに取り直す。
    months = list(kokkai.date_chunks(start, end, "month"))
    for lo, hi in months:
        progress.fetch(
            Path("meeting_list") / f"{lo}_{hi}",
            lambda lo=lo, hi=hi: kokkai.fetch_meeting_list(client, staging, lo, hi),
        )

    # 2. すでに取った一覧と比べる。
    snapshot: dict[str, tuple[dt.date, int]] = {}
    known: dict[str, tuple[dt.date, int]] = {}
    decreases = []
    new_ids: list[str] = []
    c = run.check("meeting_speech_count")
    for lo, hi in months:
        new = read_meetings([stage_root / "meeting_list" / f"{lo}_{hi}"])
        old_dirs = [
            p
            for p in (main_root / "meeting_list").glob("*")
            if p.is_dir() and _single_month(p.name) == (lo.year, lo.month)
        ]
        old = read_meetings(old_dirs)
        d = check_decrease(run, f"{lo:%Y-%m}", old, new)
        if d:
            decreases.append(d)
        for iid, (day, n) in sorted(new.items()):
            if iid in old:
                continue
            new_ids.append(iid)
            if n < c["min"] or n > c["max"]:
                run.flag(
                    "meeting_speech_count",
                    f"{iid}（{day}）: 新しく載った会議の発言数が {n} 件",
                )
        snapshot.update(new)
        known.update(old)

    # 3. 全文が足りない日を決める。一覧にあって全文にない会議か、発言数が違う会議の日。
    fulltext_dirs = []
    for p in (main_root / "meeting").glob("*"):
        sp = _span(p.name)
        if p.is_dir() and sp and sp[1] >= start and sp[0] <= end:
            fulltext_dirs.append(p)
    have = read_meetings(fulltext_dirs)
    dates = sorted(
        {day for iid, (day, n) in snapshot.items() if have.get(iid, (None, -1))[1] != n}
    )

    latest_dates = [d for d, _ in snapshot.values()] or [d for d, _ in known.values()]
    lag = None
    if latest_dates:
        latest = max(latest_dates)
        lag = (run.as_of - latest).days
        run.record["latest"]["kokkai_meeting"] = latest.isoformat()
        if lag > run.check("kokkai_stale")["warning_days"]:
            run.flag(
                "kokkai_stale", f"会議の一覧の最新の開催日は {latest}（{lag} 日前）"
            )

    run.stop_if_errors()

    # 4. 全文を日ごとに取る。
    for day in dates:
        progress.fetch(
            Path("meeting") / f"{day}_{day}",
            lambda day=day: kokkai.fetch_meetings(client, staging, day, day),
        )

    # 5. 全文を取った日のある月について、キーワード検索を取り直す。
    words = kokkai.load_keywords(s.topics)
    kw_months = sorted({day.replace(day=1) for day in dates})
    for m in kw_months:
        lo, hi = max(m, start), min(_month_end(m), end)
        for w in words:
            progress.fetch(
                Path("speech") / quote(w, safe="") / f"{lo}_{hi}",
                lambda w=w, lo=lo, hi=hi: kokkai.fetch_keywords(
                    client, staging, [w], lo, hi, unit="month"
                ),
            )

    moved = promote_kokkai(
        stage_root, main_root, s.raw / "kokkai_replaced" / run.as_of.isoformat()
    )
    st = client.stats
    return {
        "window": [start.isoformat(), end.isoformat()],
        "meetings_in_window": len(snapshot),
        "new_meetings": len(new_ids),
        "fulltext_dates": [d.isoformat() for d in dates],
        "keyword_months": [m.strftime("%Y-%m") for m in kw_months],
        "decreases": decreases,
        "latest_lag_days": lag,
        "dirs_promoted": moved,
        "requests": st.requests - before_requests,
        "retries": st.retries,
        "pages_saved": st.pages_saved,
        "pages_skipped": st.pages_skipped,
    }


# ---------------------------------------------------------------- 前処理と指標


def stage_speeches(run: Run) -> dict[str, Any]:
    s = run.settings
    rules = ps.rules_from_config(ps.load_config(s.preprocess))
    r = ps.build_speeches(s.raw, s.interim, rules, log=log.info)
    return {"rows": r["rows"], "excluded": r["excluded"], "kept": r["kept"]}


def stage_pageviews(run: Run) -> dict[str, Any]:
    s = run.settings
    r = pw.build_pageviews(
        s.raw,
        s.interim,
        wikimedia.unique_articles(wikimedia.load_topics(s.topics)),
        pw.load_overrides(ps.load_config(s.preprocess)),
    )
    return {
        "period": r["period"],
        "daily_rows": r["daily_rows"],
        "daily_null_rows": r["daily_null_rows"],
        "aggregate_null_rows": r["aggregate_null_rows"],
    }


def stage_diet_index(run: Run) -> dict[str, Any]:
    s = run.settings
    r = di.build_index(s.raw, s.interim, di.load_topic_rules(s.topics), log_fn=log.info)
    return {
        "last_day": r["last_day"],
        "daily_rows": r["daily_rows"],
        "meetings": r["meetings"],
        "rows_with_numerator_over_denominator": r[
            "rows_with_numerator_over_denominator"
        ],
    }


def stage_attention(run: Run) -> dict[str, Any]:
    s = run.settings
    r = attention.build(
        s.interim, wikimedia.load_topics(s.topics), attention.load_config(s.shocks)
    )
    return {k: r[k] for k in ("data_range",) if k in r}


def swap_dir(new: Path, target: Path) -> None:
    """new を target に入れ替える。失敗したら元の target を戻す。"""
    old = target.with_name(target.name + ".old")
    if old.exists():
        shutil.rmtree(old)
    if target.exists():
        os.replace(target, old)
    try:
        os.replace(new, target)
    except BaseException:
        if old.exists() and not target.exists():
            os.replace(old, target)
        raise
    if old.exists():
        shutil.rmtree(old)


def stage_site(run: Run) -> dict[str, Any]:
    s = run.settings
    tmp = s.site_dir.with_name(s.site_dir.name + ".new")
    if tmp.exists():
        shutil.rmtree(tmp)
    pages = site_mod.build(s.data_dir, s.topics, tmp)
    swap_dir(tmp, s.site_dir)
    return {"pages": pages, "out": s.site_dir.as_posix()}


def stage_publish(run: Run) -> dict[str, Any]:
    """書き出したサイトを Pages 用のブランチに送る。設定で切ってあれば何もしない。"""
    s = run.settings
    if not s.publish_enabled:
        return {"skipped": True, "reason": "publish.enabled が false"}
    return publish_mod.publish(
        s.site_dir,
        remote=s.publish_remote,
        branch=s.publish_branch,
        message=f"サイトを更新（{run.as_of.isoformat()}）",
    )


# ---------------------------------------------------------------- 実行


@dataclass
class Clients:
    """取得のクライアント。必要になったときに1回だけ作る。"""

    user_agent: str
    make_kokkai: Callable[[str, Callable[[dict], None]], kokkai.KokkaiClient]
    make_wikimedia: Callable[[str], wikimedia.Fetcher]
    _k: kokkai.KokkaiClient | None = None
    _w: wikimedia.Fetcher | None = None
    made: list[str] = field(default_factory=list)

    def kokkai(self, log_fn: Callable[[dict], None]) -> kokkai.KokkaiClient:
        if self._k is None:
            self._k = self.make_kokkai(self.user_agent, log_fn)
            self.made.append("kokkai")
        return self._k

    @property
    def wikimedia(self) -> wikimedia.Fetcher:
        if self._w is None:
            self._w = self.make_wikimedia(self.user_agent)
            self.made.append("wikimedia")
        return self._w

    def close(self) -> None:
        for c in (self._k, self._w):
            if c is not None:
                c.close()


def _default_kokkai(ua: str, log_fn: Callable[[dict], None]) -> kokkai.KokkaiClient:
    return kokkai.KokkaiClient(ua, log=log_fn)


def _default_wikimedia(ua: str) -> wikimedia.Fetcher:
    return wikimedia.Fetcher(ua)


def run_daily(
    settings: Settings,
    *,
    as_of: dt.date | None = None,
    accept: Iterable[str] = (),
    now: Callable[[], dt.datetime] | None = None,
    env: dict[str, str] | None = None,
    make_kokkai: Callable[
        [str, Callable[[dict], None]], kokkai.KokkaiClient
    ] = _default_kokkai,
    make_wikimedia: Callable[[str], wikimedia.Fetcher] = _default_wikimedia,
) -> int:
    now = now or (lambda: dt.datetime.now().astimezone())
    as_of = as_of or now().date()
    run = Run(settings, as_of, accept, now)
    began = time.monotonic()
    run.save()

    try:
        ua = wikimedia.get_user_agent(env)
    except wikimedia.UserAgentError as exc:
        return _finish(run, "not_started", str(exc), began, EXIT_NOT_STARTED)

    lock = Lock(settings.ops_dir / "daily.lock")
    try:
        lock.acquire()
    except FileExistsError:
        return _finish(
            run,
            "not_started",
            f"{lock.path} がある。別の実行が動いているか、前の実行が異常終了した。"
            "動いていないことを確かめてから消す",
            began,
            EXIT_NOT_STARTED,
        )

    state = State(settings.ops_dir / "state" / f"{as_of.isoformat()}.json")
    clients = Clients(ua, make_kokkai, make_wikimedia)
    stage_fns: dict[str, Callable[[], dict[str, Any]]] = {
        "wikimedia": lambda: stage_wikimedia(run, clients.wikimedia),
        "kokkai": lambda: stage_kokkai(run, clients.kokkai),
        "speeches": lambda: stage_speeches(run),
        "pageviews": lambda: stage_pageviews(run),
        "diet_index": lambda: stage_diet_index(run),
        "attention": lambda: stage_attention(run),
        "site": lambda: stage_site(run),
        "publish": lambda: stage_publish(run),
    }
    status, message, code = "success", None, EXIT_OK
    try:
        for name in STAGES:
            entry = run.record["stages"][name]
            if name in state.completed:
                entry.update(status="done_earlier", result=state.results.get(name))
                continue
            run.stage = name
            entry.update(status="running", started_at=_iso_now(now))
            run.save()
            t0 = time.monotonic()
            log.info("段階 %s を始める", name)
            try:
                result = stage_fns[name]()
            except StopForAnomaly as exc:
                entry.update(status="stopped", error=str(exc))
                status, message, code = "stopped", f"{name}: {exc}", EXIT_STOPPED
            except Exception as exc:  # noqa: BLE001  どの失敗でも、記録して止める
                cond = classify(exc, name)
                text = f"{type(exc).__name__}: {exc}"
                run.flag(cond, text, ERROR)
                entry.update(status="failed", error=text, condition=cond)
                status, message, code = "failed", f"{name}: {text}", EXIT_STOPPED
            else:
                entry.update(status="done", result=result)
                state.done(name, result)
            entry.update(
                finished_at=_iso_now(now),
                seconds=round(time.monotonic() - t0, 1),
            )
            run.save()
            if code != EXIT_OK:
                for later in STAGES[STAGES.index(name) + 1 :]:
                    run.record["stages"][later]["status"] = "not_run"
                break
    finally:
        clients.close()
        lock.release()
    run.record["requests"] = _request_counts(clients)
    return _finish(run, status, message, began, code)


def _request_counts(clients: Clients) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if clients._k is not None:
        out["kokkai"] = vars(clients._k.stats)
    if clients._w is not None:
        w = clients._w
        out["wikimedia"] = {
            "requests": w.requests,
            "retries_429": w.retries_429,
            "retries_other": w.retries_other,
        }
    return out


def _finish(run: Run, status: str, message: str | None, began: float, code: int) -> int:
    run.record.update(
        status=status,
        message=message,
        finished_at=_iso_now(run.now),
        elapsed_seconds=round(time.monotonic() - began, 1),
        warnings=sum(1 for a in run.anomalies if a.level == WARNING),
        errors=sum(1 for a in run.anomalies if a.level == ERROR),
    )
    run.save()
    log.info("%s: %s（記録 %s）", status, message or "", run.path)
    return code


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m kokkai_agenda.daily",
        description="毎日の更新。User-Agent は環境変数 KA_USER_AGENT から読む。",
    )
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--data-dir", type=Path, help="設定の paths.data_dir を上書きする")
    p.add_argument("--ops-dir", type=Path, help="設定の paths.ops_dir を上書きする")
    p.add_argument("--site-dir", type=Path, help="設定の paths.site_dir を上書きする")
    p.add_argument(
        "--as-of",
        type=dt.date.fromisoformat,
        help="実行日（既定は今日）。同じ日の再実行は続きから進む",
    )
    p.add_argument(
        "--accept",
        action="append",
        default=[],
        metavar="条件名",
        help="記録を確かめたうえで、この条件の error を warning として進める",
    )
    return p


def _setup_logging(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in (logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler()):
        h.setFormatter(fmt)
        root.addHandler(h)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings(
            args.config,
            data_dir=args.data_dir,
            ops_dir=args.ops_dir,
            site_dir=args.site_dir,
        )
    except (ConfigError, OSError) as exc:
        print(f"エラー: 設定を読めない: {exc}", file=sys.stderr)
        return EXIT_NOT_STARTED
    _setup_logging(settings.ops_dir / "daily.log")
    return run_daily(settings, as_of=args.as_of, accept=args.accept)


if __name__ == "__main__":
    sys.exit(main())
