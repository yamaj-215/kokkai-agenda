"""前処理のコマンド。

生データ（data/raw）から、発言の表と記事×日の閲覧数の表を data/interim に作る。
形式は docs/data_format.md、規則は config/preprocess.yaml にある。

    python -m kokkai_agenda.preprocess speeches
    python -m kokkai_agenda.preprocess exclusions
    python -m kokkai_agenda.preprocess first-revisions  （MediaWiki APIを使う）
    python -m kokkai_agenda.preprocess pageviews
    python -m kokkai_agenda.preprocess checks
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.compute as pc
import pyarrow.parquet as pq

from kokkai_agenda import preprocess_speech as ps
from kokkai_agenda import preprocess_wiki as pw
from kokkai_agenda import wikimedia

DEFAULT_RAW = Path("data/raw")
DEFAULT_OUT = Path("data/interim")
DEFAULT_CONFIG = Path("config/preprocess.yaml")
DEFAULT_TOPICS = Path("config/topics.yaml")
CHECKS_FILE = "checks.json"

log = logging.getLogger("kokkai_agenda.preprocess")


# ---------------------------------------------------------------- 除外の確認


def format_exclusions(report: dict[str, Any]) -> str:
    lines = [
        f"発言 {report['rows']:,} 件のうち、除外 {report['excluded']:,} 件、"
        f"残り {report['kept']:,} 件。",
        "除外の理由別の件数:",
    ]
    for reason, n in report["excluded_by_reason"].items():
        lines.append(f"  {reason}\t{n:,}")
    lines.append("理由と取得元の別（both は検索と全文の両方に出た発言）:")
    for key, n in report["excluded_by_reason_and_source"].items():
        lines.append(f"  {key}\t{n:,}")
    lines.append(
        f"進行役で、{report['min_chars_to_keep']}字以上のため残した発言: "
        f"{report['chair_kept_long']:,} 件"
    )
    lines.append("進行役とみなした根拠の語別の件数（除外・残した発言の合計）:")
    for title, n in report["chair_matched_titles"].items():
        lines.append(f"  {title}\t{n:,}")
    return "\n".join(lines)


# ---------------------------------------------------------------- 確認


def _latest_counts_dir(kokkai_dir: Path) -> Path:
    dirs = sorted(p for p in (kokkai_dir / "counts").glob("*") if p.is_dir())
    if not dirs:
        raise FileNotFoundError(f"{kokkai_dir / 'counts'} に年ごとの総発言数がない")
    return dirs[-1]


def run_checks(raw_dir: Path, out_dir: Path) -> dict[str, Any]:
    """年ごとの総発言数（counts）と全文の発言数の比較、会議単位の中身の確認。"""
    kokkai_dir = Path(raw_dir) / "kokkai"
    table = pq.read_table(
        Path(out_dir) / ps.SPEECHES_FILE,
        columns=["meeting_date", "speech_order", "in_fulltext", "speaker_kind"],
    )
    table = table.filter(pc.field("in_fulltext"))
    years = pc.year(table.column("meeting_date")).to_pylist()
    is_info = [k == ps.KIND_INFO for k in table.column("speaker_kind").to_pylist()]
    all_n: Counter = Counter(years)
    info_n: Counter = Counter(y for y, i in zip(years, is_info, strict=True) if i)

    counts_dir = _latest_counts_dir(kokkai_dir)
    report_path = Path(out_dir) / ps.REPORT_FILE
    build = json.loads(report_path.read_text(encoding="utf-8"))
    first_day = build["fulltext_first_day"]
    first_year = int(first_day[:4]) if first_day else None

    counts: dict[str, Any] = {"counts_dir": counts_dir.name, "years": {}}
    for path in sorted(counts_dir.glob("*.json")):
        year = int(path.stem)
        total = json.loads(path.read_text(encoding="utf-8"))["numberOfRecords"]
        full_year = first_year is not None and year > first_year and year in all_n
        entry: dict[str, Any] = {"counts_number_of_records": total}
        if year in all_n:
            entry.update(
                fulltext_including_info=all_n[year],
                fulltext_excluding_info=all_n[year] - info_n[year],
                fulltext_info_records=info_n[year],
                diff_counts_minus_including_info=total - all_n[year],
                diff_counts_minus_excluding_info=total - (all_n[year] - info_n[year]),
                year_fully_covered_by_fulltext=full_year and year < 2026,
            )
        counts["years"][str(year)] = entry

    c = build["counters"]
    meeting_prefix = {
        "meetings": c.get("meeting_meetings", 0),
        "image_kinds": _prefixed(c, "meeting_image_kind:"),
        "nonstandard_issue_labels": _prefixed(c, "meeting_issue_label:"),
        "closing_values": _prefixed(c, "meeting_closing:"),
        "records_with_speech_order_0": c.get("meeting_order0_records", 0),
    }
    search = {
        "records": c.get("search_speech_records", 0),
        "image_kinds": _prefixed(c, "search_image_kind:"),
        "records_with_speech_order_0": c.get("search_order0_records", 0),
    }
    result = {"counts_vs_fulltext": counts, "meeting": meeting_prefix, "search": search}
    (Path(out_dir) / CHECKS_FILE).write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return result


def _prefixed(counters: dict[str, int], prefix: str) -> dict[str, int]:
    return {k[len(prefix) :]: v for k, v in counters.items() if k.startswith(prefix)}


def format_checks(result: dict[str, Any]) -> str:
    lines = [f"総発言数の取得日: {result['counts_vs_fulltext']['counts_dir']}"]
    for year, e in result["counts_vs_fulltext"]["years"].items():
        if "fulltext_including_info" not in e:
            lines.append(
                f"{year}: counts {e['counts_number_of_records']:,}（全文なし）"
            )
            continue
        lines.append(
            f"{year}: counts {e['counts_number_of_records']:,}、"
            f"全文（会議録情報を含む）{e['fulltext_including_info']:,}、"
            f"全文（除く）{e['fulltext_excluding_info']:,}、"
            f"差（counts－含む）{e['diff_counts_minus_including_info']:+,}、"
            f"差（counts－除く）{e['diff_counts_minus_excluding_info']:+,}"
            + ("" if e["year_fully_covered_by_fulltext"] else "（全文が年の一部のみ）")
        )
    m = result["meeting"]
    lines.append(
        f"会議単位の取得: 会議 {m['meetings']:,} 件、imageKind {m['image_kinds']}"
    )
    lines.append(f"  「第N号」の形でない号数 {m['nonstandard_issue_labels']}")
    lines.append(f"  closing の値 {m['closing_values']}")
    s = result["search"]
    lines.append(
        f"検索の結果: 発言 {s['records']:,} 件、imageKind {s['image_kinds']}、"
        f"発言番号0 {s['records_with_speech_order_0']:,} 件"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m kokkai_agenda.preprocess")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser, *, raw: bool = True) -> None:
        if raw:
            sp.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
        sp.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
        sp.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        sp.add_argument("--topics", type=Path, default=DEFAULT_TOPICS)

    common(sub.add_parser("speeches", help="発言の表を作る"))
    common(sub.add_parser("exclusions", help="除外の件数を表示する"), raw=False)
    common(
        sub.add_parser(
            "first-revisions",
            help="記事の初版の日をMediaWiki APIで取る（生データに追加）",
        )
    )
    pv = sub.add_parser("pageviews", help="記事×日の閲覧数の表を作る")
    common(pv)
    pv.add_argument(
        "--merge-ranges",
        action="store_true",
        help="期間の違う応答をつないで使う。毎日の更新のあとはこれをつける",
    )
    common(sub.add_parser("checks", help="総発言数と会議単位の中身を確かめる"))
    return p


def _setup_logging() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> int:
    _setup_logging()
    args = build_parser().parse_args(argv)
    cfg = ps.load_config(args.config)
    began = time.monotonic()

    if args.command == "speeches":
        report = ps.build_speeches(
            args.raw_dir, args.out_dir, ps.rules_from_config(cfg), log=log.info
        )
        print(format_exclusions(report))
        print(f"{report['elapsed_seconds']} 秒")
    elif args.command == "exclusions":
        path = args.out_dir / ps.REPORT_FILE
        if not path.is_file():
            print(f"エラー: {path} がない。先に speeches を実行する。", file=sys.stderr)
            return 1
        print(format_exclusions(json.loads(path.read_text(encoding="utf-8"))))
        print(f"例の一覧: {args.out_dir / ps.EXAMPLES_FILE}")
    elif args.command == "first-revisions":
        return _first_revisions(args, cfg)
    elif args.command == "pageviews":
        report = pw.build_pageviews(
            args.raw_dir,
            args.out_dir,
            wikimedia.unique_articles(wikimedia.load_topics(args.topics)),
            pw.load_overrides(cfg),
            merge_ranges=args.merge_ranges,
        )
        print(json.dumps(report, ensure_ascii=False, indent=1))
    elif args.command == "checks":
        print(format_checks(run_checks(args.raw_dir, args.out_dir)))
    print(f"{args.command}: {time.monotonic() - began:.0f}秒", file=sys.stderr)
    return 0


def _first_revisions(args: argparse.Namespace, cfg: dict[str, Any]) -> int:
    try:
        user_agent = wikimedia.get_user_agent()
    except wikimedia.UserAgentError as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 2
    articles = wikimedia.unique_articles(wikimedia.load_topics(args.topics))
    titles = pw.titles_to_fetch(articles, pw.load_overrides(cfg))
    store = wikimedia.RawStore(args.raw_dir / "wikimedia" / pw.FIRST_REVISION_DIR)
    fetcher = wikimedia.Fetcher(user_agent)
    summary = wikimedia.Summary()
    try:
        pw.fetch_first_revisions(fetcher, store, titles, summary)
    except wikimedia.FetchError as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1
    finally:
        fetcher.close()
    print(
        f"初版: 対象 {len(titles)} ページ、取得 {summary.fetched}、"
        f"取得済みで省略 {summary.skipped}、警告 {len(summary.warnings)}、"
        f"送信 {fetcher.requests}",
        file=sys.stderr,
    )
    for w in summary.warnings:
        print(f"警告: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
