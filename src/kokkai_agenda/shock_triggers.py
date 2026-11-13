"""注目ショックのきっかけを分類するための表を作る。

主仕様のショックを z の大きい順に30件選び、きっかけを調べる手がかり（どの記事が、
どの日に読まれたか）をつけて CSV に書く。分類と根拠は人が書き入れる。

    python -m kokkai_agenda.shock_triggers

国会側のデータは読まない。分類は国会側の系列を見ずに行う決まりで、この表にも
国会側の値は入れない（`reports/analysis_plan.md` 3.4節）。

表がすでにあれば、書き入れた分類を消さないよう、上書きせずに止まる。
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import quote

import pyarrow.parquet as pq
import yaml

DEFAULT_INTERIM = Path("data/interim")
DEFAULT_TOPICS = Path("config/topics.yaml")
DEFAULT_OUT = Path("annotation/shock_triggers.csv")
TOP_N = 30

CATEGORIES = (
    "災害・事故",
    "海外の出来事",
    "テレビ・娯楽作品",
    "記念日・定例行事",
    "国内の政策・政治の動き",
    "不明",
)

FIELDS = (
    "rank",
    "topic_id",
    "topic_name",
    "week_start",
    "week_end",
    "z",
    "views_week",
    "views_baseline_median",
    "top_article",
    "top_article_share",
    "peak_date",
    "peak_views",
    "pageviews_url",
    # ここから下は人が書き入れる。
    "category",
    "event",
    "evidence_url",
    "classified_on",
    "note",
)


def top_shocks(interim: Path, n: int = TOP_N) -> list[dict]:
    """主仕様で分析期間に入るショックを、z の大きい順に n 件。"""
    rows = [
        r
        for r in pq.read_table(interim / "attention_shocks.parquet").to_pylist()
        if r["is_main"] and r["in_period"]
    ]
    # z が同じときも順序が決まるよう、論点と週でそろえる。
    rows.sort(key=lambda r: (-r["z"], r["topic_id"], r["week"]))
    return rows[:n]


def _median(values: list[int]) -> float:
    s = sorted(values)
    mid = len(s) // 2
    return float(s[mid]) if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def pageviews_url(articles: list[str], week: date) -> str:
    """Wikimedia の閲覧数の表示ツールで、ショックの前後4週を開く URL。"""
    start = week - timedelta(days=28)
    end = week + timedelta(days=34)
    pages = "|".join(quote(a.replace(" ", "_"), safe="") for a in articles[:10])
    return (
        "https://pageviews.wmcloud.org/?project=ja.wikipedia.org&platform=all-access"
        f"&agent=user&redirects=0&start={start}&end={end}&pages={pages}"
    )


def build_rows(interim: Path, topics_path: Path, n: int = TOP_N) -> list[dict]:
    topics = {
        t["id"]: t
        for t in yaml.safe_load(Path(topics_path).read_text(encoding="utf-8"))
        if t.get("status") == "approved"
    }
    shocks = top_shocks(interim, n)
    wanted = {a for s in shocks for a in topics[s["topic_id"]]["wiki_articles"]}
    daily: dict[str, dict[date, int]] = defaultdict(dict)
    table = pq.read_table(interim / "pageviews_daily.parquet")
    for a, d, v in zip(
        table.column("article").to_pylist(),
        table.column("date").to_pylist(),
        table.column("views").to_pylist(),
        strict=True,
    ):
        if a in wanted and v is not None:
            daily[a][d] = v

    out = []
    for rank, s in enumerate(shocks, 1):
        topic = topics[s["topic_id"]]
        articles = topic["wiki_articles"]
        week = s["week"]
        days = [week + timedelta(days=i) for i in range(7)]
        by_article = {a: sum(daily[a].get(d, 0) for d in days) for a in articles}
        total = sum(by_article.values())
        top = max(articles, key=lambda a: (by_article[a], -articles.index(a)))
        by_day = {d: sum(daily[a].get(d, 0) for a in articles) for d in days}
        peak = max(days, key=lambda d: (by_day[d], -d.toordinal()))
        baseline = [
            sum(
                daily[a].get(week - timedelta(days=7 * k) + timedelta(days=i), 0)
                for a in articles
                for i in range(7)
            )
            for k in range(1, s["baseline_weeks"] + 1)
        ]
        out.append(
            {
                "rank": rank,
                "topic_id": s["topic_id"],
                "topic_name": topic["name"],
                "week_start": week.isoformat(),
                "week_end": days[-1].isoformat(),
                "z": f"{s['z']:.1f}",
                "views_week": total,
                "views_baseline_median": f"{_median(baseline):.0f}",
                "top_article": top,
                "top_article_share": f"{by_article[top] / total:.2f}" if total else "",
                "peak_date": peak.isoformat(),
                "peak_views": by_day[peak],
                "pageviews_url": pageviews_url(articles, week),
                "category": "",
                "event": "",
                "evidence_url": "",
                "classified_on": "",
                "note": "",
            }
        )
    return out


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Excel で開いても文字化けしないよう、BOM つきで書く。
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def check(path: Path) -> list[str]:
    """書き入れた表を確かめる。問題を文字列で返す。"""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        where = f"{r['rank']} {r['topic_id']} {r['week_start']}"
        cat = r["category"].strip()
        if not cat:
            out.append(f"{where}: category が空")
        elif cat not in CATEGORIES:
            out.append(f"{where}: category が6分類のどれでもない: {cat!r}")
        if cat and cat != "不明" and not r["evidence_url"].strip():
            out.append(f"{where}: evidence_url が空")
        if cat and not r["classified_on"].strip():
            out.append(f"{where}: classified_on が空")
    return out


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="python -m kokkai_agenda.shock_triggers")
    p.add_argument("--interim-dir", type=Path, default=DEFAULT_INTERIM)
    p.add_argument("--topics", type=Path, default=DEFAULT_TOPICS)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--check", action="store_true", help="書き入れた表を確かめる")
    args = p.parse_args(argv)

    if args.check:
        found = check(args.out)
        for line in found:
            print(line)
        print(f"問題 {len(found)} 件")
        return 1 if found else 0
    if args.out.exists():
        print(
            f"{args.out} がすでにある。書き入れた分類を消さないよう、上書きしない。",
            file=sys.stderr,
        )
        return 2
    rows = build_rows(args.interim_dir, args.topics)
    write_csv(rows, args.out)
    print(f"{args.out} に {len(rows)} 件を書いた。分類: {'、'.join(CATEGORIES)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
