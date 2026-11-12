"""注目 A と注目ショック D を作る。

定義は docs/design.md 4章と reports/analysis_plan.md 3.2〜3.3節による。設定は
config/shocks.yaml にある。入力は前処理の閲覧数の表だけで、国会側の表は読まない。

    python -m kokkai_agenda.attention build --interim-dir data/interim
    python -m kokkai_agenda.attention plot --interim-dir data/interim

週は月曜始まり・日曜終わりで、閲覧数の日付（UTC）のまま週に割り当てる。記事名ごとの
週の閲覧数は、7日すべてが欠測でないときだけ値を持つ。初版の日が週の途中にある記事名は
その週が欠測になり、翌週から論点の合計に入る。欠測を0で埋めない。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import itertools
import json
import math
import os
import statistics
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from kokkai_agenda import preprocess_wiki as pw
from kokkai_agenda import wikimedia

DEFAULT_INTERIM = Path("data/interim")
DEFAULT_CONFIG = Path("config/shocks.yaml")
DEFAULT_TOPICS = Path("config/topics.yaml")

WEEKLY_FILE = "attention_weekly.parquet"
SHOCKS_FILE = "attention_shocks.parquet"
TOPIC_ARTICLES_FILE = "attention_topic_articles.parquet"
COUNTS_TOTAL_FILE = "shock_counts_total.csv"
COUNTS_TOPIC_FILE = "shock_counts_by_topic.csv"
COUNTS_YEAR_FILE = "shock_counts_by_year.csv"
REPORT_FILE = "attention_build_report.json"
FIGURE_DIR = Path("figures") / "attention"

# 欠測の理由。A が値を持つ行は null。
REASON_INCOMPLETE_WEEK = "incomplete_week"  # 週の一部が閲覧数の取得期間の外
REASON_TOTAL_MISSING = "total_missing"  # 日本語版全体の閲覧数が欠けている
REASON_NO_ARTICLE = "no_article"  # 論点の記事名が1つも存在しない
REASON_ZERO_VIEWS = "zero_views"  # log_offset が0で、V が0

WEEKLY_SCHEMA = pa.schema(
    [
        ("topic_id", pa.string()),
        ("week", pa.date32()),
        ("log_offset", pa.int32()),
        ("attention", pa.float64()),
        ("views", pa.int64()),
        ("total_views", pa.int64()),
        ("n_articles", pa.int32()),
        ("missing_reason", pa.string()),
    ]
)
SHOCK_SCHEMA = pa.schema(
    [
        ("spec", pa.string()),
        ("topic_id", pa.string()),
        ("week", pa.date32()),
        ("z", pa.float64()),
        ("attention", pa.float64()),
        ("baseline_median", pa.float64()),
        ("baseline_mad", pa.float64()),
        ("threshold", pa.float64()),
        ("baseline_weeks", pa.int32()),
        ("log_offset", pa.int32()),
        ("new_article_quarantine_weeks", pa.int32()),
        ("is_main", pa.bool_()),
        ("in_period", pa.bool_()),
    ]
)
TOPIC_ARTICLES_SCHEMA = pa.schema(
    [
        ("topic_id", pa.string()),
        ("article", pa.string()),
        ("first_included_week", pa.date32()),
        ("added_after_start", pa.bool_()),
    ]
)


# ---------------------------------------------------------------- 設定


@dataclass(frozen=True)
class Spec:
    threshold: float
    baseline_weeks: int
    log_offset: int
    quarantine_weeks: int

    @property
    def name(self) -> str:
        return (
            f"t{self.threshold:g}_b{self.baseline_weeks}"
            f"_o{self.log_offset}_q{self.quarantine_weeks}"
        )


@dataclass(frozen=True)
class Config:
    first_week: dt.date
    last_week: dt.date
    robust_scale: float
    main: Spec
    specs: tuple[Spec, ...]


def _spec(d: dict[str, Any]) -> Spec:
    return Spec(
        float(d["threshold"]),
        int(d["baseline_weeks"]),
        int(d["log_offset"]),
        int(d["new_article_quarantine_weeks"]),
    )


def load_config(path: Path = DEFAULT_CONFIG) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    period = raw["period"]
    first = dt.date.fromisoformat(str(period["first_week"]))
    last = dt.date.fromisoformat(str(period["last_week"]))
    if first.weekday() != 0 or last.weekday() != 0:
        raise ValueError("period の first_week と last_week は月曜の日付にする")
    main = _spec(raw["main"])
    g = raw.get("grid") or {}
    keys = ["threshold", "baseline_weeks", "log_offset", "new_article_quarantine_weeks"]
    specs = [
        _spec(dict(zip(keys, combo, strict=True)))
        for combo in itertools.product(*(g.get(k, [raw["main"][k]]) for k in keys))
    ]
    for s in specs + [main]:
        if s.baseline_weeks < 1 or s.log_offset < 0 or s.quarantine_weeks < 0:
            raise ValueError(f"設定の値が範囲の外: {s}")
    if main not in specs:
        specs.insert(0, main)
    return Config(first, last, float(raw["robust_scale"]), main, tuple(specs))


# ---------------------------------------------------------------- 週


def week_of(d: dt.date) -> dt.date:
    """その日を含む週の月曜。"""
    return d - dt.timedelta(days=d.weekday())


def week_grid(first_week: dt.date, last_day: dt.date) -> list[dt.date]:
    """first_week から、last_day を含む週までの月曜の列。"""
    n = (week_of(last_day) - first_week).days // 7 + 1
    return [first_week + dt.timedelta(weeks=i) for i in range(n)]


def weekly_sum(daily: dict[dt.date, int | None], week: dt.date) -> int | None:
    """週の7日の合計。1日でも欠測（表にない日を含む）なら欠測。"""
    total = 0
    for i in range(7):
        v = daily.get(week + dt.timedelta(days=i))
        if v is None:
            return None
        total += v
    return total


# ---------------------------------------------------------------- 注目 A


@dataclass(frozen=True)
class TopicWeeks:
    """論点1つの週次の系列。リストの位置は weeks と対応する。"""

    topic_id: str
    weeks: list[dt.date]
    views: list[int | None]  # 合計に入った記事名の閲覧数の合計。0件なら None
    total: list[int | None]
    n_articles: list[int]
    incomplete: list[bool]
    first_included: dict[str, int | None]  # 記事名 → 初めて合計に入った週の位置


def topic_weeks(
    topic_id: str,
    articles: Sequence[str],
    article_daily: dict[str, dict[dt.date, int | None]],
    total_daily: dict[dt.date, int | None],
    weeks: list[dt.date],
    data_range: tuple[dt.date, dt.date],
) -> TopicWeeks:
    names = list(dict.fromkeys(articles))
    per_article = {
        a: [weekly_sum(article_daily.get(a, {}), w) for w in weeks] for a in names
    }
    views: list[int | None] = []
    n: list[int] = []
    for i in range(len(weeks)):
        vals = [per_article[a][i] for a in names if per_article[a][i] is not None]
        n.append(len(vals))
        views.append(sum(vals) if vals else None)
    first_included = {
        a: next((i for i, v in enumerate(per_article[a]) if v is not None), None)
        for a in names
    }
    lo, hi = data_range
    incomplete = [not (lo <= w and w + dt.timedelta(days=6) <= hi) for w in weeks]
    return TopicWeeks(
        topic_id,
        weeks,
        views,
        [weekly_sum(total_daily, w) for w in weeks],
        n,
        incomplete,
        first_included,
    )


def attention_value(
    views: int | None, total: int | None, n_articles: int, incomplete: bool, offset: int
) -> tuple[float | None, str | None]:
    """A と欠測の理由。A = log((V + offset) / T)。"""
    if incomplete:
        return None, REASON_INCOMPLETE_WEEK
    if total is None or total <= 0:
        return None, REASON_TOTAL_MISSING
    if n_articles == 0 or views is None:
        return None, REASON_NO_ARTICLE
    if views + offset <= 0:
        return None, REASON_ZERO_VIEWS
    return math.log((views + offset) / total), None


def attention_series(
    tw: TopicWeeks, offset: int
) -> list[tuple[float | None, str | None]]:
    return [
        attention_value(v, t, n, inc, offset)
        for v, t, n, inc in zip(
            tw.views, tw.total, tw.n_articles, tw.incomplete, strict=True
        )
    ]


def added_positions(tw: TopicWeeks) -> list[int]:
    """記事名が新しく合計に加わった週の位置。最初の週から入っている記事名は除く。"""
    return sorted({i for i in tw.first_included.values() if i is not None and i > 0})


# ---------------------------------------------------------------- ショック D


@dataclass(frozen=True)
class Baseline:
    median: float
    mad: float
    z: float | None  # 中央絶対偏差が0なら None


def baselines(
    a: Sequence[float | None], baseline_weeks: int, robust_scale: float
) -> list[Baseline | None]:
    """週ごとの基準と z。基準はその週より前の baseline_weeks 週だけから作る。

    その週の A が欠測か、基準の週に1つでも欠測があれば None。
    """
    out: list[Baseline | None] = []
    for t, x in enumerate(a):
        if x is None or t < baseline_weeks:
            out.append(None)
            continue
        base = a[t - baseline_weeks : t]
        if any(v is None for v in base):
            out.append(None)
            continue
        vals = [float(v) for v in base if v is not None]
        med = statistics.median(vals)
        mad = statistics.median(abs(v - med) for v in vals)
        z = None if mad == 0 else (x - med) / (robust_scale * mad)
        out.append(Baseline(med, mad, z))
    return out


def detect_shocks(
    a: Sequence[float | None],
    added: Sequence[int],
    spec: Spec,
    robust_scale: float,
) -> list[tuple[int, Baseline]]:
    """採用したショックの週の位置と基準。週を古い順に見る。

    1. 直前 B 週の A がすべて欠測でない。
    2. z が閾値以上（中央絶対偏差が0なら z を定義せず、ショックとしない）。
    3. 直前 B 週に、すでに採用したショックがない。
    4. 記事名が合計に加わった週 s について、s ≦ t < s + Q でない。
    """
    b = spec.baseline_weeks
    q = spec.quarantine_weeks
    adopted: list[tuple[int, Baseline]] = []
    for t, base in enumerate(baselines(a, b, robust_scale)):
        if base is None or base.z is None or base.z < spec.threshold:
            continue
        if adopted and t - adopted[-1][0] <= b:
            continue
        if any(0 <= t - s < q for s in added):
            continue
        adopted.append((t, base))
    return adopted


# ---------------------------------------------------------------- 入力


def load_daily(
    interim_dir: Path,
) -> tuple[
    dict[str, dict[dt.date, int | None]],
    dict[dt.date, int | None],
    tuple[dt.date, dt.date],
]:
    daily = pq.read_table(Path(interim_dir) / pw.DAILY_FILE)
    article_daily: dict[str, dict[dt.date, int | None]] = {}
    for a, d, v in zip(
        daily.column("article").to_pylist(),
        daily.column("date").to_pylist(),
        daily.column("views").to_pylist(),
        strict=True,
    ):
        article_daily.setdefault(a, {})[d] = v
    agg = pq.read_table(Path(interim_dir) / pw.AGGREGATE_FILE)
    total_daily = dict(
        zip(
            agg.column("date").to_pylist(), agg.column("views").to_pylist(), strict=True
        )
    )
    # 記事の表と全体の表の両方にある日だけを、取得期間とする。
    article_dates = [d for days in article_daily.values() for d in days]
    lo = max(min(total_daily), min(article_dates))
    hi = min(max(total_daily), max(article_dates))
    return article_daily, total_daily, (lo, hi)


# ---------------------------------------------------------------- 作る


def _write_parquet(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def _write_csv(rows: list[dict[str, Any]], header: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def build(
    interim_dir: Path,
    topics: list[wikimedia.Topic],
    cfg: Config,
) -> dict[str, Any]:
    interim_dir = Path(interim_dir)
    article_daily, total_daily, data_range = load_daily(interim_dir)
    weeks = week_grid(cfg.first_week, data_range[1])
    offsets = sorted({s.log_offset for s in cfg.specs}, reverse=True)

    weekly_rows: dict[str, list[Any]] = {f.name: [] for f in WEEKLY_SCHEMA}
    shock_rows: dict[str, list[Any]] = {f.name: [] for f in SHOCK_SCHEMA}
    ta_rows: dict[str, list[Any]] = {f.name: [] for f in TOPIC_ARTICLES_SCHEMA}
    for topic in topics:
        tw = topic_weeks(
            topic.id, topic.articles, article_daily, total_daily, weeks, data_range
        )
        for a, pos in tw.first_included.items():
            ta_rows["topic_id"].append(topic.id)
            ta_rows["article"].append(a)
            ta_rows["first_included_week"].append(None if pos is None else weeks[pos])
            ta_rows["added_after_start"].append(pos is not None and pos > 0)
        added = added_positions(tw)
        series: dict[int, list[float | None]] = {}
        for off in offsets:
            av = attention_series(tw, off)
            series[off] = [x for x, _ in av]
            for i, (x, reason) in enumerate(av):
                weekly_rows["topic_id"].append(topic.id)
                weekly_rows["week"].append(weeks[i])
                weekly_rows["log_offset"].append(off)
                weekly_rows["attention"].append(x)
                weekly_rows["views"].append(tw.views[i])
                weekly_rows["total_views"].append(tw.total[i])
                weekly_rows["n_articles"].append(tw.n_articles[i])
                weekly_rows["missing_reason"].append(reason)
        for spec in cfg.specs:
            for t, base in detect_shocks(
                series[spec.log_offset], added, spec, cfg.robust_scale
            ):
                w = weeks[t]
                shock_rows["spec"].append(spec.name)
                shock_rows["topic_id"].append(topic.id)
                shock_rows["week"].append(w)
                shock_rows["z"].append(base.z)
                shock_rows["attention"].append(series[spec.log_offset][t])
                shock_rows["baseline_median"].append(base.median)
                shock_rows["baseline_mad"].append(base.mad)
                shock_rows["threshold"].append(spec.threshold)
                shock_rows["baseline_weeks"].append(spec.baseline_weeks)
                shock_rows["log_offset"].append(spec.log_offset)
                shock_rows["new_article_quarantine_weeks"].append(spec.quarantine_weeks)
                shock_rows["is_main"].append(spec == cfg.main)
                shock_rows["in_period"].append(cfg.first_week <= w <= cfg.last_week)

    weekly = pa.table(weekly_rows, WEEKLY_SCHEMA)
    shocks = pa.table(shock_rows, SHOCK_SCHEMA)
    order = {s.name: i for i, s in enumerate(cfg.specs)}
    idx = sorted(
        range(shocks.num_rows),
        key=lambda i: (
            order[shock_rows["spec"][i]],
            shock_rows["topic_id"][i],
            shock_rows["week"][i],
        ),
    )
    shocks = shocks.take(pa.array(idx, pa.int64()))
    _write_parquet(weekly, interim_dir / WEEKLY_FILE)
    _write_parquet(shocks, interim_dir / SHOCKS_FILE)
    _write_parquet(
        pa.table(ta_rows, TOPIC_ARTICLES_SCHEMA), interim_dir / TOPIC_ARTICLES_FILE
    )

    counts = count_tables(shocks, topics, cfg)
    _write_csv(counts["total"], counts["total_header"], interim_dir / COUNTS_TOTAL_FILE)
    _write_csv(counts["topic"], counts["topic_header"], interim_dir / COUNTS_TOPIC_FILE)
    _write_csv(counts["year"], counts["year_header"], interim_dir / COUNTS_YEAR_FILE)

    report = _report(weekly, cfg, data_range, counts)
    (interim_dir / REPORT_FILE).write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return report


def count_tables(
    shocks: pa.Table, topics: list[wikimedia.Topic], cfg: Config
) -> dict[str, Any]:
    """設定ごとのショックの件数。分析期間（period）の週だけを数える。"""
    rows = [r for r in shocks.to_pylist() if r["in_period"]]
    by_spec: Counter = Counter(r["spec"] for r in rows)
    by_topic: Counter = Counter((r["spec"], r["topic_id"]) for r in rows)
    by_year: Counter = Counter((r["spec"], r["week"].year) for r in rows)
    years = list(range(cfg.first_week.year, cfg.last_week.year + 1))

    total = []
    for s in cfg.specs:
        per_topic = [by_topic[(s.name, t.id)] for t in topics]
        total.append(
            {
                "spec": s.name,
                "is_main": s == cfg.main,
                "threshold": f"{s.threshold:g}",
                "baseline_weeks": s.baseline_weeks,
                "log_offset": s.log_offset,
                "new_article_quarantine_weeks": s.quarantine_weeks,
                "shocks": by_spec[s.name],
                "topics_with_zero": sum(1 for n in per_topic if n == 0),
                "max_per_topic": max(per_topic) if per_topic else 0,
            }
        )
    topic_rows = [
        {"topic_id": t.id, "name": t.name}
        | {s.name: by_topic[(s.name, t.id)] for s in cfg.specs}
        for t in topics
    ]
    year_rows = [
        {"year": y} | {s.name: by_year[(s.name, y)] for s in cfg.specs} for y in years
    ]
    spec_names = [s.name for s in cfg.specs]
    return {
        "total": total,
        "total_header": list(total[0]) if total else ["spec"],
        "topic": topic_rows,
        "topic_header": ["topic_id", "name", *spec_names],
        "year": year_rows,
        "year_header": ["year", *spec_names],
    }


def _report(
    weekly: pa.Table,
    cfg: Config,
    data_range: tuple[dt.date, dt.date],
    counts: dict[str, Any],
) -> dict[str, Any]:
    rows = [
        r for r in weekly.to_pylist() if cfg.first_week <= r["week"] <= cfg.last_week
    ]
    reasons: Counter = Counter(
        (r["log_offset"], r["missing_reason"] or "present") for r in rows
    )
    return {
        "data_range": [data_range[0].isoformat(), data_range[1].isoformat()],
        "period": [cfg.first_week.isoformat(), cfg.last_week.isoformat()],
        "main_spec": cfg.main.name,
        "weekly_rows_in_period_by_offset_and_reason": {
            f"offset{o}:{k}": n for (o, k), n in sorted(reasons.items())
        },
        "shock_counts": {r["spec"]: r["shocks"] for r in counts["total"]},
    }


# ---------------------------------------------------------------- 図


_JP_FONTS = (
    "Yu Gothic",
    "Meiryo",
    "MS Gothic",
    "Hiragino Sans",
    "Noto Sans CJK JP",
    "IPAexGothic",
    "IPAGothic",
    "TakaoGothic",
)


def _japanese_font() -> str | None:
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    return next((f for f in _JP_FONTS if f in available), None)


def plot(
    interim_dir: Path,
    out_dir: Path,
    topics: list[wikimedia.Topic],
    cfg: Config,
    only: set[str] | None = None,
) -> list[Path]:
    """論点ごとに、A の週次系列（主仕様の log_offset）と主仕様のショックを描く。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    font = _japanese_font()
    if font:
        plt.rcParams["font.family"] = font
    plt.rcParams["svg.hashsalt"] = "kokkai-agenda"

    interim_dir = Path(interim_dir)
    weekly = pq.read_table(interim_dir / WEEKLY_FILE).to_pylist()
    shocks = pq.read_table(interim_dir / SHOCKS_FILE).to_pylist()
    ta = pq.read_table(interim_dir / TOPIC_ARTICLES_FILE).to_pylist()
    main = cfg.main
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for topic in topics:
        if only and topic.id not in only:
            continue
        rows = [
            r
            for r in weekly
            if r["topic_id"] == topic.id
            and r["log_offset"] == main.log_offset
            and cfg.first_week <= r["week"] <= cfg.last_week
        ]
        sh = [
            r
            for r in shocks
            if r["topic_id"] == topic.id and r["spec"] == main.name and r["in_period"]
        ]
        added = [
            r
            for r in ta
            if r["topic_id"] == topic.id
            and r["added_after_start"]
            and r["first_included_week"] <= cfg.last_week
        ]
        fig, ax = plt.subplots(figsize=(11, 3.6), dpi=110)
        x = [r["week"] for r in rows]
        y = [math.nan if r["attention"] is None else r["attention"] for r in rows]
        ax.plot(x, y, color="#3a6ea5", linewidth=0.9, label="注目 A（週次）")
        if sh:
            ax.scatter(
                [r["week"] for r in sh],
                [r["attention"] for r in sh],
                color="#c0392b",
                s=22,
                zorder=3,
                label=f"ショック（閾値{main.threshold:g}、基準{main.baseline_weeks}週）",
            )
        for i, r in enumerate(added):
            ax.axvline(
                r["first_included_week"],
                color="#888888",
                linestyle=":",
                linewidth=0.9,
                label="記事名が合計に加わった週" if i == 0 else None,
            )
        ax.set_title(f"{topic.name}（{topic.id}）　ショック {len(sh)} 件")
        ax.set_ylabel(f"log((V+{main.log_offset})/T)")
        ax.set_xlim(cfg.first_week, cfg.last_week + dt.timedelta(days=6))
        ax.grid(True, linewidth=0.3, alpha=0.6)
        ax.legend(loc="upper left", fontsize=8, frameon=False)
        fig.tight_layout()
        path = out_dir / f"{topic.id}.png"
        fig.savefig(path, metadata={"Software": None})
        plt.close(fig)
        written.append(path)
    return written


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m kokkai_agenda.attention")
    sub = p.add_subparsers(dest="command", required=True)
    for name, help_ in (
        ("build", "注目の週次の表とショックの表、件数の表を作る"),
        ("plot", "論点ごとの図を作る"),
    ):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--interim-dir", type=Path, default=DEFAULT_INTERIM)
        sp.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        sp.add_argument("--topics", type=Path, default=DEFAULT_TOPICS)
        if name == "plot":
            sp.add_argument(
                "--out-dir",
                type=Path,
                default=None,
                help="既定は <interim-dir>/figures/attention",
            )
            sp.add_argument("--topic", action="append", help="論点のIDで絞る")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    topics = wikimedia.load_topics(args.topics)
    if args.command == "build":
        report = build(args.interim_dir, topics, cfg)
        print(json.dumps(report, ensure_ascii=False, indent=1))
    else:
        out = args.out_dir or (args.interim_dir / FIGURE_DIR)
        paths = plot(
            args.interim_dir, out, topics, cfg, set(args.topic) if args.topic else None
        )
        if not _japanese_font():
            print("警告: 日本語のフォントが見つからない", file=sys.stderr)
        print(f"図 {len(paths)} 枚: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
