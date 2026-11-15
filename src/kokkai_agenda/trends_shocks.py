"""Google Trends の週次系列から注目ショックを検出する。

Wikipedia の閲覧数で定義したショック（attention.py）とは別に、Trends の指数でも
ショックを定義する。頑健性の確認に使う（分析計画 reports/analysis_plan.md の3.3節、
7節、11節）。

系列は G = log(100 × x ÷ max(x) + 1)。x はつなぎ合わせた週次の指数で、max は分析期間で
値のある週の最大である。検出は attention.detect_shocks をそのまま使う。条件1〜3を
G に当て、条件4（記事名が加わった週の扱い）は当てはめない。閾値と基準期間は
config/shocks.yaml の組み合わせを検出する（log_offset と条件4の週数は Trends に
関係しないので組み合わせに入れない）。

読むのは Trends の週次系列と、Wikipedia 側のショックの表（重なりの確認のみ）だけである。
国会側の系列は読まない。

    python -m kokkai_agenda.trends_shocks --data-dir data --out-dir data/interim
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from kokkai_agenda import attention as at
from kokkai_agenda import trends_chain as tc

DEFAULT_DATA = Path(os.environ.get("KA_DATA_DIR", "data"))
DEFAULT_OUT = Path("data/interim")
DEFAULT_CONFIG = Path("config/shocks.yaml")

SHOCKS_FILE = "trends_shocks.parquet"
REPORT_FILE = "trends_shocks_report.json"

# G = log(TRENDS_SCALE_MAX × x ÷ max(x) + TRENDS_LOG_OFFSET)（分析計画11節）。
TRENDS_SCALE_MAX = 100.0
TRENDS_LOG_OFFSET = 1.0

SHOCK_SCHEMA = pa.schema(
    [
        ("spec", pa.string()),
        ("topic_id", pa.string()),
        ("week", pa.date32()),
        ("z", pa.float64()),
        ("g", pa.float64()),
        ("baseline_median", pa.float64()),
        ("baseline_mad", pa.float64()),
        ("threshold", pa.float64()),
        ("baseline_weeks", pa.int32()),
        ("is_main", pa.bool_()),
        ("in_period", pa.bool_()),
    ]
)


# ---------------------------------------------------------------- 系列 G


def trends_log(
    values: Mapping[dt.date, float | None],
) -> dict[dt.date, float] | None:
    """G = log(TRENDS_SCALE_MAX × x ÷ max(x) + TRENDS_LOG_OFFSET)。

    analysis_plan.md 11節（2026-11-15）の定義。values は分析期間の週だけを渡す。
    欠測（None）の週は使わない。値のある週がすべて0（最大が0）か、値のある週が
    なければ None（相関もショックも定義しない）。
    """
    xs = {w: v for w, v in values.items() if v is not None}
    if not xs:
        return None
    top = max(xs.values())
    if top <= 0:
        return None
    return {
        w: math.log(TRENDS_SCALE_MAX * v / top + TRENDS_LOG_OFFSET)
        for w, v in xs.items()
    }


def read_trends_raw(
    interim_dir: Path, cfg: at.Config
) -> dict[str, dict[dt.date, float | None]]:
    """つなぎ合わせた Trends の値（分析期間の週）。欠測は None のまま持つ。"""
    out: dict[str, dict[dt.date, float | None]] = defaultdict(dict)
    for r in pq.read_table(Path(interim_dir) / tc.WEEKLY_FILE).to_pylist():
        if cfg.first_week <= r["week"] <= cfg.last_week:
            out[r["topic_id"]][r["week"]] = r["value"]
    return dict(out)


def period_weeks(cfg: at.Config) -> list[dt.date]:
    n = (cfg.last_week - cfg.first_week).days // 7 + 1
    return [cfg.first_week + dt.timedelta(weeks=k) for k in range(n)]


def g_series(
    raw: Mapping[dt.date, float | None], weeks: Sequence[dt.date]
) -> list[float | None]:
    """分析期間の週に沿った G の列。欠測の週と、G が定義できない論点は None。"""
    in_period = set(weeks)
    g = trends_log({w: v for w, v in raw.items() if w in in_period}) or {}
    return [g.get(w) for w in weeks]


# ---------------------------------------------------------------- 設定


def trends_specs(cfg: at.Config) -> list[at.Spec]:
    """閾値と基準期間の組み合わせ（config の順）。Trends に関係しない軸は固定する。"""
    seen: dict[tuple[float, int], at.Spec] = {}
    for s in cfg.specs:
        seen.setdefault(
            (s.threshold, s.baseline_weeks),
            at.Spec(s.threshold, s.baseline_weeks, 0, 0),
        )
    return list(seen.values())


def spec_name(s: at.Spec) -> str:
    return f"t{s.threshold:g}_b{s.baseline_weeks}"


def is_main(s: at.Spec, cfg: at.Config) -> bool:
    return (s.threshold, s.baseline_weeks) == (
        cfg.main.threshold,
        cfg.main.baseline_weeks,
    )


# ---------------------------------------------------------------- 検出


def detect(
    g: Sequence[float | None], spec: at.Spec, robust_scale: float
) -> list[tuple[int, at.Baseline]]:
    """G の列からショックを検出する。attention.detect_shocks に条件4なしで渡す。"""
    return at.detect_shocks(g, [], spec, robust_scale)


def week_status(
    g: Sequence[float | None], baseline_weeks: int, robust_scale: float
) -> dict[str, int]:
    """週ごとに、条件1と z の定義の状態を数える（週の数）。

    no_baseline: 最初の baseline_weeks 週（直前の週が分析期間の外）。
    own_missing: その週の G が欠測。
    baseline_missing: その週の G はあるが、直前の週に欠測がある。
    mad_zero: 条件1を満たすが、中央絶対偏差が0で z を定義しない。
    mad_zero_above: そのうち G が基準の中央より大きい週。
    defined: z が定義できる週。
    """
    c = Counter()
    for t, base in enumerate(at.baselines(g, baseline_weeks, robust_scale)):
        if t < baseline_weeks:
            c["no_baseline"] += 1
        elif g[t] is None:
            c["own_missing"] += 1
        elif base is None:
            c["baseline_missing"] += 1
        elif base.z is None:
            c["mad_zero"] += 1
            c["mad_zero_above"] += g[t] > base.median  # type: ignore[operator]
        else:
            c["defined"] += 1
    keys = (
        "no_baseline",
        "own_missing",
        "baseline_missing",
        "mad_zero",
        "mad_zero_above",
        "defined",
    )
    return {k: int(c[k]) for k in keys}


def build(
    interim_dir: Path, out_dir: Path, cfg: at.Config
) -> tuple[pa.Table, dict[str, Any]]:
    raw = read_trends_raw(interim_dir, cfg)
    topics = sorted(
        r["topic_id"]
        for r in pq.read_table(Path(interim_dir) / tc.TOPICS_FILE).to_pylist()
    )
    weeks = period_weeks(cfg)
    specs = trends_specs(cfg)
    series = {t: g_series(raw.get(t, {}), weeks) for t in topics}

    rows: dict[str, list[Any]] = {f.name: [] for f in SHOCK_SCHEMA}
    status: dict[str, dict[str, dict[str, int]]] = {}
    for s in specs:
        for t in topics:
            g = series[t]
            status.setdefault(spec_name(s), {})[t] = week_status(
                g, s.baseline_weeks, cfg.robust_scale
            )
            for i, base in detect(g, s, cfg.robust_scale):
                rows["spec"].append(spec_name(s))
                rows["topic_id"].append(t)
                rows["week"].append(weeks[i])
                rows["z"].append(base.z)
                rows["g"].append(g[i])
                rows["baseline_median"].append(base.median)
                rows["baseline_mad"].append(base.mad)
                rows["threshold"].append(s.threshold)
                rows["baseline_weeks"].append(s.baseline_weeks)
                rows["is_main"].append(is_main(s, cfg))
                rows["in_period"].append(cfg.first_week <= weeks[i] <= cfg.last_week)
    table = pa.table(rows, SHOCK_SCHEMA)
    order = {spec_name(s): i for i, s in enumerate(specs)}
    idx = sorted(
        range(table.num_rows),
        key=lambda i: (order[rows["spec"][i]], rows["topic_id"][i], rows["week"][i]),
    )
    table = table.take(pa.array(idx, pa.int64()))

    report = make_report(table, series, status, topics, specs, cfg, interim_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table, out_dir / SHOCKS_FILE, compression="zstd", use_dictionary=True
    )
    (out_dir / REPORT_FILE).write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return table, report


# ---------------------------------------------------------------- 集計


def load_wiki_main(interim_dir: Path) -> set[tuple[str, dt.date]]:
    """Wikipedia 側の主仕様のショック（分析期間）。重なりの確認だけに使う。"""
    t = pq.read_table(Path(interim_dir) / at.SHOCKS_FILE).to_pylist()
    return {(r["topic_id"], r["week"]) for r in t if r["is_main"] and r["in_period"]}


def overlap(
    trends: set[tuple[str, dt.date]],
    wiki: set[tuple[str, dt.date]],
    detectable: set[tuple[str, dt.date]],
) -> dict[str, int]:
    """主仕様どうしの重なり。同じ論点・同じ週と、前後1週まで許した場合。

    detectable は、Trends 側で条件1を満たし z が定義できる（論点, 週）。
    """
    one = dt.timedelta(weeks=1)

    def near(key: tuple[str, dt.date], other: set[tuple[str, dt.date]]) -> bool:
        t, w = key
        return any((t, w + k * one) in other for k in (-1, 0, 1))

    exact = trends & wiki
    return {
        "trends": len(trends),
        "wikipedia": len(wiki),
        "same_week": len(exact),
        "trends_only_same_week": len(trends - wiki),
        "wikipedia_only_same_week": len(wiki - trends),
        "trends_with_wikipedia_within_1week": sum(near(k, wiki) for k in trends),
        "wikipedia_with_trends_within_1week": sum(near(k, trends) for k in wiki),
        "trends_only_within_1week": sum(not near(k, wiki) for k in trends),
        "wikipedia_only_within_1week": sum(not near(k, trends) for k in wiki),
        "wikipedia_in_detectable_weeks": len(wiki & detectable),
        "wikipedia_in_detectable_weeks_same_week": len(wiki & detectable & trends),
        "wikipedia_in_detectable_weeks_within_1week": sum(
            near(k, trends) for k in wiki & detectable
        ),
    }


def make_report(
    table: pa.Table,
    series: Mapping[str, Sequence[float | None]],
    status: Mapping[str, Mapping[str, Mapping[str, int]]],
    topics: Sequence[str],
    specs: Sequence[at.Spec],
    cfg: at.Config,
    interim_dir: Path,
) -> dict[str, Any]:
    rows = [r for r in table.to_pylist() if r["in_period"]]
    names = [spec_name(s) for s in specs]
    main = next(spec_name(s) for s in specs if is_main(s, cfg))
    weeks = period_weeks(cfg)
    by_spec = Counter(r["spec"] for r in rows)
    main_rows = [r for r in rows if r["spec"] == main]
    by_topic = Counter(r["topic_id"] for r in main_rows)
    by_year = Counter(r["week"].year for r in main_rows)
    per_topic_counts = sorted(by_topic[t] for t in topics)
    no_g = [t for t in topics if all(x is None for x in series[t])]
    main_spec = next(s for s in specs if is_main(s, cfg))

    # Trends 側で検出できる週（条件1を満たし z が定義できる週）。
    detectable: set[tuple[str, dt.date]] = set()
    for t in topics:
        for i, base in enumerate(
            at.baselines(series[t], main_spec.baseline_weeks, cfg.robust_scale)
        ):
            if base is not None and base.z is not None:
                detectable.add((t, weeks[i]))
    trends_set = {(r["topic_id"], r["week"]) for r in main_rows}
    wiki_set = {k for k in load_wiki_main(interim_dir) if k[0] in set(topics)}

    return {
        "period": [cfg.first_week.isoformat(), cfg.last_week.isoformat()],
        "n_period_weeks": len(weeks),
        "main_spec": main,
        "scale_max": TRENDS_SCALE_MAX,
        "log_offset": TRENDS_LOG_OFFSET,
        "n_topics": len(topics),
        "topics_without_g": no_g,
        "shock_counts": {n: by_spec[n] for n in names},
        "main_by_topic": {t: by_topic[t] for t in topics},
        "main_by_year": {
            str(y): by_year[y]
            for y in range(cfg.first_week.year, cfg.last_week.year + 1)
        },
        "main_per_topic_min_median_max": [
            per_topic_counts[0],
            statistics.median(per_topic_counts),
            per_topic_counts[-1],
        ],
        "main_topics_with_zero": sum(n == 0 for n in per_topic_counts),
        "week_status": {n: {t: dict(status[n][t]) for t in topics} for n in names},
        "week_status_total": {
            n: {
                k: sum(status[n][t][k] for t in topics)
                for k in next(iter(status[n].values()))
            }
            for n in names
        },
        "overlap_main": overlap(trends_set, wiki_set, detectable),
    }


# ---------------------------------------------------------------- コマンド


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m kokkai_agenda.trends_shocks")
    p.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA,
        help="interim/ を含むフォルダ。既定は環境変数 KA_DATA_DIR か data",
    )
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    cfg = at.load_config(args.config)
    _, report = build(args.data_dir / "interim", args.out_dir, cfg)
    print(
        json.dumps(
            {k: report[k] for k in ("main_spec", "shock_counts", "overlap_main")},
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
