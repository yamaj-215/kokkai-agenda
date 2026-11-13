"""Google Trends の重なる窓を、論点ごとに1本の週次系列につなぐ。

定義は docs/design.md 2.3節、reports/analysis_plan.md 7節、つなぎ方の規則は
docs/data_format.md の「Google Trends の週次系列」による。入力は
trends_export が書き出した CSV と記録だけで、国会側の表や閲覧数の表は読まない。

    python -m kokkai_agenda.trends_chain build --trends-dir data/external/trends
    python -m kokkai_agenda.trends_chain summary

窓は前から順に、重なる週の値の合計の比（前の窓の合計 ÷ 後の窓の合計）で、最初の窓の
スケールに合わせる。重なりの値が少なすぎて比が決まらない窓は、つながずに欠測とする。
重なる週の値は前の窓から取る。Trends の週は日曜始まりで、その翌日の月曜に始まる
プロジェクトの週に当てる（日曜 d の週 d〜d+6 は、月曜 d+1 の週と6日重なる）。
欠測を0で埋めない。値の0（検索が少なすぎて値が出ない）と欠測は区別する。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa

from kokkai_agenda.attention import _write_parquet

DEFAULT_TRENDS = Path("data/external/trends")
DEFAULT_INTERIM = Path("data/interim")
LOG_NAME = "export_log.csv"
WINDOWS_NAME = "windows.json"

WEEKLY_FILE = "trends_chain_weekly.parquet"
PAIRS_FILE = "trends_chain_pairs.parquet"
TOPICS_FILE = "trends_chain_topics.parquet"
REPORT_FILE = "trends_chain_report.json"

# 「<1」（日本語では「1 未満」）は0ではないが1未満の値で、区間の中央の0.5とする。
BELOW_ONE_VALUE = 0.5
# 重なる週の値の合計が、どちらの窓でもこの値以上であること。値は整数に丸められて
# いて、丸めの誤差は1週あたり標準偏差0.29、53週で約2.1になる。合計が20なら、
# 丸めによる比の相対誤差は片方あたり約1割以下に収まる。
MIN_OVERLAP_SUM = 20.0
# 両方の窓で値が1以上（0と「<1」を除く）の週が、重なりの中にこの週数以上あること。
# 1週の山だけで比を決めない。
MIN_BOTH_GE1 = 3

# 欠測の理由。値がある行は null。
REASON_NO_SCALE_LINK = "no_scale_link"  # 窓の比が決まらず、最初の窓のスケールに乗らない
REASON_PARTIAL_WEEK = "partial_week"  # 書き出した日までに終わっていない最後の週
REASON_NO_DATA = "no_data"  # どの窓にもその週がない

# つなげない理由（つなぎの記録の reason）。複数あるときは ; で並べる。
LINK_OK = "ok"
LINK_SUM_SMALL_EARLIER = "sum_small_earlier"
LINK_SUM_SMALL_LATER = "sum_small_later"
LINK_FEW_BOTH_GE1 = "few_both_ge1"
LINK_NO_OVERLAP = "no_overlap"
LINK_MISSING_WINDOW = "missing_window"
LINK_PREVIOUS_FAILED = "previous_window_not_attached"

WEEKLY_SCHEMA = pa.schema(
    [
        ("topic_id", pa.string()),
        ("week", pa.date32()),
        ("value", pa.float64()),
        ("raw_value", pa.float64()),
        ("below_one", pa.bool_()),
        ("source_window", pa.string()),
        ("scale_factor", pa.float64()),
        ("missing_reason", pa.string()),
    ]
)
PAIRS_SCHEMA = pa.schema(
    [
        ("topic_id", pa.string()),
        ("pair", pa.int32()),
        ("earlier_window", pa.string()),
        ("later_window", pa.string()),
        ("n_overlap", pa.int32()),
        ("sum_earlier", pa.float64()),
        ("sum_later", pa.float64()),
        ("n_nonzero_earlier", pa.int32()),
        ("n_nonzero_later", pa.int32()),
        ("n_both_ge1", pa.int32()),
        ("ratio", pa.float64()),
        ("cum_factor", pa.float64()),
        ("corr", pa.float64()),
        ("mean_abs_diff", pa.float64()),
        ("rel_abs_diff", pa.float64()),
        ("linked", pa.bool_()),
        ("reason", pa.string()),
    ]
)
TOPICS_SCHEMA = pa.schema(
    [
        ("topic_id", pa.string()),
        ("term", pa.string()),
        ("n_windows", pa.int32()),
        ("n_attached", pa.int32()),
        ("linked", pa.bool_()),
        ("reason", pa.string()),
        ("n_weeks", pa.int32()),
        ("n_valued", pa.int32()),
        ("n_nonzero", pa.int32()),
        ("nonzero_share", pa.float64()),
        ("n_below_one", pa.int32()),
    ]
)


# ---------------------------------------------------------------- 読み込み


@dataclass(frozen=True)
class Obs:
    value: float  # 「<1」は BELOW_ONE_VALUE
    below_one: bool


Series = dict[dt.date, Obs]  # キーは Trends の週の始まり（日曜）


@dataclass(frozen=True)
class Window:
    start: dt.date
    end: dt.date

    @property
    def label(self) -> str:
        return f"{self.start.isoformat()}_{self.end.isoformat()}"


def parse_value(text: str) -> Obs:
    """Trends の値。「<1」と「1 未満」は0.5、整数はそのまま。"""
    s = text.strip()
    if s.startswith("<") or s.endswith("未満"):
        return Obs(BELOW_ONE_VALUE, True)
    return Obs(float(s), False)


def read_series(path: Path) -> Series:
    """CSV の「日付,値」の行を読む。カテゴリの行と見出しの行は日付でないので飛ばす。"""
    out: Series = {}
    text = path.read_text(encoding="utf-8-sig")
    for row in csv.reader(text.splitlines()):
        if len(row) < 2:
            continue
        try:
            day = dt.date.fromisoformat(row[0].strip()[:10])
        except ValueError:
            continue
        if day.weekday() != 6:
            raise ValueError(f"{path.name}: {day} は日曜でない")
        if day in out:
            raise ValueError(f"{path.name}: {day} が重複している")
        out[day] = parse_value(row[1])
    return out


def project_week(trends_week: dt.date) -> dt.date:
    """Trends の週の始まり（日曜）を、6日重なる月曜始まりの週の月曜に対応させる。"""
    if trends_week.weekday() != 6:
        raise ValueError(f"日曜でない: {trends_week}")
    return trends_week + dt.timedelta(days=1)


def load_windows(trends_dir: Path) -> list[Window]:
    raw = json.loads((trends_dir / WINDOWS_NAME).read_text(encoding="utf-8"))
    return [
        Window(dt.date.fromisoformat(w["start"]), dt.date.fromisoformat(w["end"]))
        for w in raw["windows"]
    ]


def read_export_log(trends_dir: Path) -> list[dict[str, str]]:
    with (trends_dir / LOG_NAME).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_topic_series(
    trends_dir: Path, windows: Sequence[Window], log: list[dict[str, str]]
) -> list[tuple[str, str, list[Series | None]]]:
    """記録に出てくる順に、論点ごとの (id, 検索語, 窓ごとの系列) を返す。

    ファイルがない窓、データなしとして飛ばした窓は None。記録のハッシュと
    ファイルが合わないときは取り込まずに止める。
    """
    order: dict[str, str] = {}
    by_file: dict[str, dict[str, str]] = {}
    for row in log:
        order.setdefault(row["topic_id"], row["term"])
        by_file[row["file"]] = row
    out = []
    for topic_id, term in order.items():
        series: list[Series | None] = []
        for w in windows:
            name = f"{topic_id}_{w.label}.csv"
            path = trends_dir / name
            row = by_file.get(name)
            if (row is not None and row.get("note") == "skipped") or not path.is_file():
                series.append(None)
                continue
            if row is not None and row.get("sha256"):
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest != row["sha256"]:
                    raise ValueError(f"{name}: 記録のハッシュと合わない")
            series.append(read_series(path))
        out.append((topic_id, term, series))
    return out


# ---------------------------------------------------------------- つなぎ


@dataclass(frozen=True)
class PairResult:
    n_overlap: int
    sum_earlier: float
    sum_later: float
    n_nonzero_earlier: int
    n_nonzero_later: int
    n_both_ge1: int
    ratio: float | None  # つなげたときだけ
    corr: float | None
    mean_abs_diff: float | None
    rel_abs_diff: float | None
    linked: bool
    reason: str


def link_pair(earlier: Series, later: Series) -> PairResult:
    """2つの窓の重なる週から、後の窓を前の窓のスケールに合わせる倍率を決める。

    倍率は 前の窓の合計 ÷ 後の窓の合計。どちらかの合計が MIN_OVERLAP_SUM 未満、
    または両方で1以上の週が MIN_BOTH_GE1 週未満なら、つなげない。
    """
    days = sorted(set(earlier) & set(later))
    a = [earlier[d].value for d in days]
    b = [later[d].value for d in days]
    sum_a = math.fsum(a)
    sum_b = math.fsum(b)
    n_both = sum(1 for x, y in zip(a, b, strict=True) if x >= 1 and y >= 1)
    reasons = []
    if not days:
        reasons.append(LINK_NO_OVERLAP)
    else:
        if sum_a < MIN_OVERLAP_SUM:
            reasons.append(LINK_SUM_SMALL_EARLIER)
        if sum_b < MIN_OVERLAP_SUM:
            reasons.append(LINK_SUM_SMALL_LATER)
        if n_both < MIN_BOTH_GE1:
            reasons.append(LINK_FEW_BOTH_GE1)
    base = {
        "n_overlap": len(days),
        "sum_earlier": sum_a,
        "sum_later": sum_b,
        "n_nonzero_earlier": sum(1 for x in a if x > 0),
        "n_nonzero_later": sum(1 for y in b if y > 0),
        "n_both_ge1": n_both,
    }
    if reasons:
        return PairResult(
            **base,
            ratio=None,
            corr=None,
            mean_abs_diff=None,
            rel_abs_diff=None,
            linked=False,
            reason=";".join(reasons),
        )
    ratio = sum_a / sum_b
    try:
        corr: float | None = statistics.correlation(a, b)
    except statistics.StatisticsError:
        corr = None  # どちらかが一定
    diffs = [abs(x - ratio * y) for x, y in zip(a, b, strict=True)]
    return PairResult(
        **base,
        ratio=ratio,
        corr=corr,
        mean_abs_diff=math.fsum(diffs) / len(diffs),
        rel_abs_diff=math.fsum(diffs) / sum_a,
        linked=True,
        reason=LINK_OK,
    )


@dataclass(frozen=True)
class WeekRow:
    week: dt.date  # 月曜
    value: float | None
    raw_value: float | None
    below_one: bool | None
    source_window: str | None
    scale_factor: float | None
    missing_reason: str | None


@dataclass(frozen=True)
class PairRow:
    pair: int
    earlier_window: str
    later_window: str
    result: PairResult | None  # 窓がなく比べられなかったとき None
    cum_factor: float | None
    reason: str


@dataclass(frozen=True)
class TopicChain:
    weeks: list[WeekRow]
    pairs: list[PairRow]
    n_attached: int


def chain_topic(
    series: Sequence[Series | None], windows: Sequence[Window]
) -> TopicChain:
    """窓を前から順に最初の窓のスケールにつなぐ。

    つながらなかった窓と、それより後の窓の週は欠測（no_scale_link）にする。
    重なる週は前の窓の値を使い、後の窓は前の窓の最後の週の次の週から使う。
    最後の窓の最後の週が、窓の終わりの日（書き出した日）までに終わっていなければ
    partial_week とする。
    """
    n = len(windows)
    factors: list[float | None] = [None] * n
    attached = [False] * n
    pairs: list[PairRow] = []
    if series[0] is not None:
        factors[0] = 1.0
        attached[0] = True
    for i in range(1, n):
        label_a, label_b = windows[i - 1].label, windows[i].label
        a, b = series[i - 1], series[i]
        if not attached[i - 1]:
            pairs.append(PairRow(i, label_a, label_b, None, None, LINK_PREVIOUS_FAILED))
            continue
        if b is None:
            pairs.append(PairRow(i, label_a, label_b, None, None, LINK_MISSING_WINDOW))
            continue
        assert a is not None
        res = link_pair(a, b)
        if res.linked:
            assert res.ratio is not None and factors[i - 1] is not None
            factors[i] = factors[i - 1] * res.ratio
            attached[i] = True
            pairs.append(PairRow(i, label_a, label_b, res, factors[i], res.reason))
        else:
            pairs.append(PairRow(i, label_a, label_b, res, None, res.reason))

    # 週を割り当てる。窓 i は、窓 i-1 の最後の週より後の週を受け持つ。
    chosen: dict[dt.date, tuple[int, Obs]] = {}
    covered_until: dt.date | None = None
    for i, s in enumerate(series):
        if s is None:
            continue
        for day in sorted(s):
            if covered_until is None or day > covered_until:
                chosen[day] = (i, s[day])
        covered_until = max(s) if covered_until is None else max(covered_until, max(s))
    rows: list[WeekRow] = []
    last_window_end = windows[-1].end
    if chosen:
        first, last = min(chosen), max(chosen)
        day = first
        while day <= last:
            week = project_week(day)
            if day not in chosen:
                rows.append(WeekRow(week, None, None, None, None, None, REASON_NO_DATA))
            else:
                i, obs = chosen[day]
                label = windows[i].label
                factor = factors[i]
                if i == n - 1 and day + dt.timedelta(days=6) > last_window_end:
                    reason, value = REASON_PARTIAL_WEEK, None
                elif not attached[i] or factor is None:
                    reason, value = REASON_NO_SCALE_LINK, None
                else:
                    reason, value = None, obs.value * factor
                rows.append(
                    WeekRow(
                        week, value, obs.value, obs.below_one, label, factor, reason
                    )
                )
            day += dt.timedelta(days=7)
    return TopicChain(rows, pairs, sum(attached))


def topic_summary(
    topic_id: str, term: str, chain: TopicChain, n_windows: int
) -> dict[str, Any]:
    valued = [w for w in chain.weeks if w.value is not None]
    nonzero = sum(1 for w in valued if w.value is not None and w.value > 0)
    failed = next((p for p in chain.pairs if p.reason != LINK_OK), None)
    linked = chain.n_attached == n_windows
    if linked:
        reason = LINK_OK
    elif chain.n_attached == 0:
        reason = "first_window_missing"
    else:
        assert failed is not None
        reason = f"pair{failed.pair}:{failed.reason}"
    return {
        "topic_id": topic_id,
        "term": term,
        "n_windows": n_windows,
        "n_attached": chain.n_attached,
        "linked": linked,
        "reason": reason,
        "n_weeks": len(chain.weeks),
        "n_valued": len(valued),
        "n_nonzero": nonzero,
        "nonzero_share": nonzero / len(valued) if valued else None,
        "n_below_one": sum(1 for w in valued if w.below_one),
    }


# ---------------------------------------------------------------- 書き出し


def build(trends_dir: Path, interim_dir: Path) -> dict[str, Any]:
    windows = load_windows(trends_dir)
    log = read_export_log(trends_dir)
    topics = load_topic_series(trends_dir, windows, log)
    weekly: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for topic_id, term, series in topics:
        chain = chain_topic(series, windows)
        summaries.append(topic_summary(topic_id, term, chain, len(windows)))
        for w in chain.weeks:
            weekly.append(
                {
                    "topic_id": topic_id,
                    "week": w.week,
                    "value": w.value,
                    "raw_value": w.raw_value,
                    "below_one": w.below_one,
                    "source_window": w.source_window,
                    "scale_factor": w.scale_factor,
                    "missing_reason": w.missing_reason,
                }
            )
        for p in chain.pairs:
            r = p.result
            pairs.append(
                {
                    "topic_id": topic_id,
                    "pair": p.pair,
                    "earlier_window": p.earlier_window,
                    "later_window": p.later_window,
                    "n_overlap": r.n_overlap if r else None,
                    "sum_earlier": r.sum_earlier if r else None,
                    "sum_later": r.sum_later if r else None,
                    "n_nonzero_earlier": r.n_nonzero_earlier if r else None,
                    "n_nonzero_later": r.n_nonzero_later if r else None,
                    "n_both_ge1": r.n_both_ge1 if r else None,
                    "ratio": r.ratio if r else None,
                    "cum_factor": p.cum_factor,
                    "corr": r.corr if r else None,
                    "mean_abs_diff": r.mean_abs_diff if r else None,
                    "rel_abs_diff": r.rel_abs_diff if r else None,
                    "linked": bool(r and r.linked),
                    "reason": p.reason,
                }
            )
    for name, rows, schema in (
        (WEEKLY_FILE, weekly, WEEKLY_SCHEMA),
        (PAIRS_FILE, pairs, PAIRS_SCHEMA),
        (TOPICS_FILE, summaries, TOPICS_SCHEMA),
    ):
        _write_parquet(pa.Table.from_pylist(rows, schema=schema), interim_dir / name)
    report = {
        "windows": [w.label for w in windows],
        "n_topics": len(summaries),
        "n_linked": sum(1 for s in summaries if s["linked"]),
        "n_partial": sum(
            1 for s in summaries if not s["linked"] and s["n_attached"] > 0
        ),
        "reasons": dict(sorted(Counter(s["reason"] for s in summaries).items())),
        "n_weekly_rows": len(weekly),
        "missing_reasons": dict(
            sorted(Counter(w["missing_reason"] or "none" for w in weekly).items())
        ),
        "min_overlap_sum": MIN_OVERLAP_SUM,
        "min_both_ge1": MIN_BOTH_GE1,
    }
    interim_dir.mkdir(parents=True, exist_ok=True)
    (interim_dir / REPORT_FILE).write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return report


# ---------------------------------------------------------------- 要約


def _quartiles(xs: list[float]) -> str:
    if not xs:
        return "-"
    if len(xs) == 1:
        return f"{xs[0]:.3f}"
    q = statistics.quantiles(xs, n=4, method="inclusive")
    return " / ".join(f"{v:.3f}" for v in (min(xs), q[0], q[1], q[2], max(xs)))


def summary(interim_dir: Path) -> str:
    """要約を Markdown の断片で返す。数字は reports/trends_chain.md に写す。"""
    import pyarrow.parquet as pq

    topics = pq.read_table(interim_dir / TOPICS_FILE).to_pylist()
    pairs = pq.read_table(interim_dir / PAIRS_FILE).to_pylist()
    lines = []
    n = len(topics)
    linked = [t for t in topics if t["linked"]]
    lines.append(f"論点 {n}、3窓ともつながった {len(linked)}")
    lines.append("")
    lines.append("つながらなかった論点（理由・つながった窓の数）")
    for t in topics:
        if not t["linked"]:
            lines.append(
                f"- {t['topic_id']} {t['term']}: {t['reason']}, {t['n_attached']}"
            )
    lines.append("")
    lines.append("組ごとの結果（pair 1 = 窓1→窓2、pair 2 = 窓2→窓3）")
    for k in sorted({p["pair"] for p in pairs}):
        ps = [p for p in pairs if p["pair"] == k]
        ok = [p for p in ps if p["linked"]]
        head = "（最小/25%/中央/75%/最大）"
        corr = [p["corr"] for p in ok if p["corr"] is not None]
        lines.append(f"pair {k}: つながった {len(ok)} / {len(ps)}")
        lines.append(f"  相関{head}: {_quartiles(corr)}")
        lines.append(f"  相関が定義できない: {len(ok) - len(corr)}")
        lines.append(f"  相対差{head}: {_quartiles([p['rel_abs_diff'] for p in ok])}")
        lines.append(f"  倍率{head}: {_quartiles([p['ratio'] for p in ok])}")
        for p in sorted(ps, key=lambda p: (p["corr"] is None, p["corr"] or 0))[:3]:
            if p["linked"] and p["corr"] is not None:
                lines.append(
                    f"  相関の低い順: {p['topic_id']} 相関 {p['corr']:.3f}"
                    f"、相対差 {p['rel_abs_diff']:.3f}、倍率 {p['ratio']:.3f}"
                )
        for p in ps:
            if not p["linked"] and p["n_overlap"] is not None:
                lines.append(
                    f"  不成立: {p['topic_id']} 合計 {p['sum_earlier']:g}/"
                    f"{p['sum_later']:g}、両方1以上の週 {p['n_both_ge1']}"
                )
    lines.append("")
    low = [
        t for t in topics if t["nonzero_share"] is not None and t["nonzero_share"] < 0.5
    ]
    lines.append(f"0でない週の割合が0.5未満の論点 {len(low)}")
    for t in sorted(low, key=lambda t: t["nonzero_share"]):
        lines.append(
            f"- {t['topic_id']} {t['term']}: {t['nonzero_share']:.3f}"
            f"（{t['n_nonzero']}/{t['n_valued']}週、つながった窓 {t['n_attached']}）"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m kokkai_agenda.trends_chain")
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="つないだ週次系列とつなぎの記録を作る")
    b.add_argument("--trends-dir", type=Path, default=DEFAULT_TRENDS)
    b.add_argument("--interim-dir", type=Path, default=DEFAULT_INTERIM)
    s = sub.add_parser("summary", help="結果の要約を表示する")
    s.add_argument("--interim-dir", type=Path, default=DEFAULT_INTERIM)
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    if args.command == "build":
        print(
            json.dumps(
                build(args.trends_dir, args.interim_dir), ensure_ascii=False, indent=1
            )
        )
    else:
        print(summary(args.interim_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
