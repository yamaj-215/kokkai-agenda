"""国会側の指標（論点×日、論点×週）を作る。

発言の本文に対してキーワードを文字列として照合し、論点ごとに日と週で集計する。
定義は docs/design.md の2.1節、3章、4章、表の形式は docs/data_format.md にある。

    python -m kokkai_agenda.diet_index index   --raw-dir R --interim-dir I
    python -m kokkai_agenda.diet_index compare --raw-dir R --interim-dir I

本文の表は大きい（約220MB）ので、バッチで読んで読んだそばから集計する。
メモリに残すのは、本文を除いた1発言1行のメタデータと、集計だけである。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from kokkai_agenda import preprocess_speech as ps

DAILY_FILE = "diet_index_daily.parquet"
WEEKLY_FILE = "diet_index_weekly.parquet"
REPORT_FILE = "diet_index_report.json"

DEFAULT_START = date(2016, 1, 4)
TEXT_BATCH = 4000

# 除外語を取り除いた跡に入れる文字。取り除いた前後がつながって、
# 本来ないキーワードができるのを防ぐ。
GAP = "\x00"

log = logging.getLogger("kokkai_agenda.diet_index")

_COMMON = [
    ("topic_id", pa.string()),
    ("n_match", pa.int32()),
    ("n_chars_match", pa.int64()),
    ("n_meetings_touched", pa.int32()),
    ("n_meetings", pa.int32()),
    ("n_speeches_all", pa.int32()),
    ("n_speeches_substantive", pa.int32()),
    ("n_chars_substantive", pa.int64()),
    ("share_speeches_all", pa.float64()),
    ("share_speeches_substantive", pa.float64()),
    ("share_chars", pa.float64()),
    ("share_meetings", pa.float64()),
]
DAILY_SCHEMA = pa.schema(
    [_COMMON[0], ("date", pa.date32()), ("week_start", pa.date32()), *_COMMON[1:]]
)
WEEKLY_SCHEMA = pa.schema(
    [
        _COMMON[0],
        ("week_start", pa.date32()),
        ("n_meeting_days", pa.int32()),
        *_COMMON[1:],
    ]
)


# ---------------------------------------------------------------- 論点と照合


@dataclass(frozen=True)
class TopicRule:
    topic_id: str
    keywords: tuple[str, ...]
    exclude: tuple[str, ...]


def load_topic_rules(path: Path) -> list[TopicRule]:
    """status が approved の論点を、設定ファイルの順に返す。"""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    rules = []
    for t in raw:
        if t.get("status") != "approved":
            continue
        keywords = tuple(dict.fromkeys(normalize(k) for k in t["diet_keywords"]))
        if not keywords or any(not k for k in keywords):
            raise ValueError(f"{t['id']}: diet_keywords が空、または空の語を含む")
        exclude = tuple(
            sorted(
                {normalize(w) for w in t.get("diet_exclude") or []},
                key=lambda w: (-len(w), w),
            )
        )
        if any(not w for w in exclude):
            raise ValueError(f"{t['id']}: diet_exclude に空の語がある")
        rules.append(TopicRule(t["id"], keywords, exclude))
    ids = [r.topic_id for r in rules]
    if len(set(ids)) != len(ids):
        raise ValueError("論点の id が重複している")
    return rules


def normalize(text: str) -> str:
    """英数字・記号・カタカナの全角と半角をそろえる（NFKC）。

    会議録の本文は英字を全角で書く。そろえないと「生成AI」が本文の「生成ＡＩ」に
    一致しない。ひらがなとカタカナの違い、句読点や空白は変えない。
    """
    return unicodedata.normalize("NFKC", text)


def strip_excluded(text: str, exclude: Iterable[str]) -> str:
    """除外語を本文から取り除く。長い語から順に取り除く。"""
    for w in exclude:
        text = text.replace(w, GAP)
    return text


def topic_match(text: str, rule: TopicRule, *, normalized: bool = False) -> bool:
    """全角・半角をそろえ、除外語を取り除いたうえで、キーワードのどれかを含めば True。

    1つの発言を多くの論点と照らすときは、先に normalize を1回かけて
    normalized=True で渡す。
    """
    if not normalized:
        text = normalize(text)
    if rule.exclude:
        text = strip_excluded(text, rule.exclude)
    return any(k in text for k in rule.keywords)


# ---------------------------------------------------------------- 会議の一覧


@dataclass(frozen=True)
class Meeting:
    issue_id: str
    date: date
    n_speeches: int  # 発言番号0（会議録情報）を除く


@dataclass
class MeetingList:
    meetings: dict[str, Meeting]
    coverage_start: date
    coverage_end: date
    stats: Counter


def iter_meeting_records(raw_dir: Path) -> Iterator[dict]:
    root = Path(raw_dir) / "kokkai" / "meeting_list"
    for path in sorted(root.glob("*/*.json"), key=lambda p: p.as_posix()):
        yield from json.loads(path.read_bytes()).get("meetingRecord") or []


def read_meeting_list(raw_dir: Path) -> MeetingList:
    """meeting_list から、会議ごとの開催日と発言数（会議録情報を除く）を読む。"""
    root = Path(raw_dir) / "kokkai" / "meeting_list"
    spans = []
    for p in root.glob("*"):
        a, _, b = p.name.partition("_")
        if p.is_dir() and b:
            spans.append((date.fromisoformat(a), date.fromisoformat(b)))
    if not spans:
        raise FileNotFoundError(f"{root} に会議の一覧がない")
    stats: Counter = Counter()
    meetings: dict[str, Meeting] = {}
    for m in iter_meeting_records(raw_dir):
        stats["records"] += 1
        speeches = m.get("speechRecord") or []
        info = sum(1 for s in speeches if int(s["speechOrder"]) == 0)
        stats["speech_records"] += len(speeches)
        stats["info_records"] += info
        stats["info_by_speaker_differs"] += sum(
            1
            for s in speeches
            if (int(s["speechOrder"]) == 0) != (s.get("speaker") == "会議録情報")
        )
        meeting = Meeting(
            m["issueID"], date.fromisoformat(m["date"]), len(speeches) - info
        )
        if meeting.issue_id in meetings:
            stats["duplicate_meetings"] += 1
            continue
        meetings[meeting.issue_id] = meeting
    return MeetingList(
        meetings, min(a for a, _ in spans), max(b for _, b in spans), stats
    )


# ---------------------------------------------------------------- 発言のメタデータ


@dataclass(frozen=True)
class SpeechMeta:
    issue_id: str
    date: date
    n_chars: int
    excluded: bool
    in_fulltext: bool
    speech_order: int
    keywords: tuple[str, ...]


def read_speech_meta(
    interim_dir: Path, *, with_keywords: bool = False
) -> dict[str, SpeechMeta]:
    cols = [
        "speech_id",
        "issue_id",
        "meeting_date",
        "n_chars",
        "excluded",
        "in_fulltext",
        "speech_order",
    ]
    if with_keywords:
        cols.append("matched_keywords")
    t = pq.read_table(Path(interim_dir) / ps.SPEECHES_FILE, columns=cols)
    data = {c: t.column(c).to_pylist() for c in cols}
    kw = data.get("matched_keywords") or [()] * t.num_rows
    return {
        sid: SpeechMeta(iss, d, n, ex, ft, o, tuple(k))
        for sid, iss, d, n, ex, ft, o, k in zip(
            data["speech_id"],
            data["issue_id"],
            data["meeting_date"],
            data["n_chars"],
            data["excluded"],
            data["in_fulltext"],
            data["speech_order"],
            kw,
            strict=True,
        )
    }


def iter_texts(interim_dir: Path) -> Iterator[tuple[str, str]]:
    pf = pq.ParquetFile(Path(interim_dir) / ps.TEXT_FILE)
    for batch in pf.iter_batches(batch_size=TEXT_BATCH):
        yield from zip(
            batch.column("speech_id").to_pylist(),
            batch.column("text").to_pylist(),
            strict=True,
        )


# ---------------------------------------------------------------- 集計


def monday(d: date) -> date:
    return d - timedelta(days=d.weekday())


def days_between(first: date, last: date) -> Iterator[date]:
    d = first
    while d <= last:
        yield d
        d += timedelta(days=1)


@dataclass
class Hits:
    """論点×日の一致。issues は、その日に論点に触れた会議の会議録ID。"""

    n: dict[tuple[str, date], int]
    chars: dict[tuple[str, date], int]
    issues: dict[tuple[str, date], set[str]]

    @classmethod
    def empty(cls) -> Hits:
        return cls(defaultdict(int), defaultdict(int), defaultdict(set))

    def add(self, topic_id: str, meta: SpeechMeta) -> None:
        key = (topic_id, meta.date)
        self.n[key] += 1
        self.chars[key] += meta.n_chars
        self.issues[key].add(meta.issue_id)


def scan_hits(
    texts: Iterable[tuple[str, str]],
    meta: dict[str, SpeechMeta],
    rules: list[TopicRule],
    stats: Counter,
) -> Hits:
    """分子の数え上げ。excluded の発言は数えない。"""
    hits = Hits.empty()
    for sid, text in texts:
        m = meta.get(sid)
        if m is None:
            stats["text_without_meta"] += 1
            continue
        if m.excluded:
            stats["texts_excluded_skipped"] += 1
            continue
        stats["texts_matched_against"] += 1
        any_hit = False
        text = normalize(text)
        for rule in rules:
            if topic_match(text, rule, normalized=True):
                hits.add(rule.topic_id, m)
                stats["speech_topic_pairs"] += 1
                any_hit = True
        stats["speeches_with_any_topic"] += any_hit
    return hits


@dataclass
class DayTotals:
    """日ごとの分母。"""

    n_meetings: dict[date, int]
    n_speeches_all: dict[date, int]
    n_speeches_substantive: dict[date, int]
    n_chars_substantive: dict[date, int]

    @classmethod
    def build(
        cls,
        meetings: Iterable[Meeting],
        meta: dict[str, SpeechMeta],
        fulltext_from: date | None,
    ) -> DayTotals:
        n_meet: dict[date, int] = defaultdict(int)
        n_all: dict[date, int] = defaultdict(int)
        for m in meetings:
            n_meet[m.date] += 1
            n_all[m.date] += m.n_speeches
        n_sub: dict[date, int] = defaultdict(int)
        n_chars: dict[date, int] = defaultdict(int)
        if fulltext_from is not None:
            for s in meta.values():
                if s.date >= fulltext_from and not s.excluded:
                    n_sub[s.date] += 1
                    n_chars[s.date] += s.n_chars
        return cls(n_meet, n_all, n_sub, n_chars)


def ratio(num: int, den: int | None) -> float | None:
    """分母が欠測または0なら欠測。0を入れない。"""
    if den is None or den == 0:
        return None
    return num / den


def build_rows(
    rules: list[TopicRule],
    hits: Hits,
    totals: DayTotals,
    *,
    first_day: date,
    last_day: date,
    fulltext_from: date | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter]:
    """論点×日と論点×週の行を作る。全論点、全日、全週の行を持つ。"""
    if monday(first_day) != first_day:
        raise ValueError("first_day は月曜にする")
    stats: Counter = Counter()
    days = list(days_between(first_day, last_day))

    def in_fulltext(d: date) -> bool:
        return fulltext_from is not None and d >= fulltext_from

    def row_values(
        topic_id: str,
        n: int,
        chars: int,
        touched: int,
        meetings: int,
        all_n: int,
        sub_n: int | None,
        sub_chars: int | None,
    ) -> dict[str, Any]:
        has_meeting = meetings > 0
        return {
            "topic_id": topic_id,
            "n_match": n,
            "n_chars_match": chars,
            "n_meetings_touched": touched,
            "n_meetings": meetings,
            "n_speeches_all": all_n,
            "n_speeches_substantive": sub_n,
            "n_chars_substantive": sub_chars,
            "share_speeches_all": ratio(n, all_n) if has_meeting else None,
            "share_speeches_substantive": ratio(n, sub_n) if has_meeting else None,
            "share_chars": ratio(chars, sub_chars) if has_meeting else None,
            "share_meetings": ratio(touched, meetings) if has_meeting else None,
        }

    daily: list[dict[str, Any]] = []
    weekly: list[dict[str, Any]] = []
    for rule in sorted(rules, key=lambda r: r.topic_id):
        tid = rule.topic_id
        week: dict[date, list[int]] = {}
        for d in days:
            key = (tid, d)
            n = hits.n.get(key, 0)
            chars = hits.chars.get(key, 0)
            touched = len(hits.issues.get(key, ()))
            meetings = totals.n_meetings.get(d, 0)
            all_n = totals.n_speeches_all.get(d, 0)
            full = in_fulltext(d)
            sub_n = totals.n_speeches_substantive.get(d, 0) if full else None
            sub_chars = totals.n_chars_substantive.get(d, 0) if full else None
            row = row_values(tid, n, chars, touched, meetings, all_n, sub_n, sub_chars)
            row["date"] = d
            row["week_start"] = monday(d)
            daily.append(row)
            w = week.setdefault(monday(d), [0] * 8)
            w[0] += n
            w[1] += chars
            w[2] += touched
            w[3] += meetings
            w[4] += all_n
            w[5] += 1 if meetings else 0
            if full:
                w[6] += sub_n or 0
                w[7] += sub_chars or 0
            if meetings and all_n == 0:
                stats["day_with_meeting_but_no_speech"] += 1
        for ws in sorted(week):
            n, chars, touched, meetings, all_n, meeting_days, sub_n, sub_chars = week[
                ws
            ]
            # 全文の始まりが週の途中なら、その週の実質的な発言数は欠測にする。
            whole = in_fulltext(ws)
            row = row_values(
                tid,
                n,
                chars,
                touched,
                meetings,
                all_n,
                sub_n if whole else None,
                sub_chars if whole else None,
            )
            row["week_start"] = ws
            row["n_meeting_days"] = meeting_days
            weekly.append(row)
    return daily, weekly, stats


def to_table(rows: list[dict[str, Any]], schema: pa.Schema) -> pa.Table:
    cols = {f.name: [r[f.name] for r in rows] for f in schema}
    return pa.table(cols, schema)


def write_table(table: pa.Table, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd", row_group_size=100_000)
    os.replace(tmp, path)


# ---------------------------------------------------------------- 全体


def check_consistency(
    meeting_list: MeetingList,
    meta: dict[str, SpeechMeta],
    fulltext_from: date | None,
) -> dict[str, Any]:
    """会議の一覧と発言の表が食い違わないかを数える。"""
    meetings = meeting_list.meetings
    unknown_issue = {s.issue_id for s in meta.values()} - set(meetings)
    all_meta_n: Counter = Counter()
    full_n: Counter = Counter()
    for s in meta.values():
        if s.speech_order != 0:
            all_meta_n[s.issue_id] += 1
            if s.in_fulltext:
                full_n[s.issue_id] += 1
    out: dict[str, Any] = {
        "issue_ids_in_speeches_but_not_in_meeting_list": len(unknown_issue),
        "speeches_more_than_meeting_list": sum(
            1
            for i, n in all_meta_n.items()
            if i in meetings and n > meetings[i].n_speeches
        ),
        "meetings_on_sunday": sum(
            1 for m in meetings.values() if m.date.weekday() == 6
        ),
        "meetings_with_no_speech": sum(
            1 for m in meetings.values() if m.n_speeches == 0
        ),
    }
    if fulltext_from is not None:
        period = [m for m in meetings.values() if m.date >= fulltext_from]
        out["fulltext_period_meetings"] = len(period)
        out["fulltext_period_meetings_without_fulltext"] = sum(
            1 for m in period if full_n[m.issue_id] == 0
        )
        out["fulltext_period_meetings_with_different_speech_count"] = sum(
            1 for m in period if full_n[m.issue_id] != m.n_speeches
        )
        out["fulltext_period_speech_rows_not_in_fulltext"] = sum(
            1
            for s in meta.values()
            if s.date >= fulltext_from and not s.in_fulltext and s.speech_order != 0
        )
    return out


def build_index(
    raw_dir: Path,
    interim_dir: Path,
    rules: list[TopicRule],
    *,
    first_day: date = DEFAULT_START,
    fulltext_from: date | None = None,
    log_fn=lambda msg: None,
) -> dict[str, Any]:
    """論点×日と論点×週の表を interim_dir に書き、集計を返す。"""
    began = time.monotonic()
    interim_dir = Path(interim_dir)
    kokkai_dir = Path(raw_dir) / "kokkai"
    if fulltext_from is None:
        fulltext_from = ps._fulltext_first_day(kokkai_dir)

    meeting_list = read_meeting_list(raw_dir)
    log_fn(f"会議 {len(meeting_list.meetings):,} 件を読んだ")
    meta = read_speech_meta(interim_dir)
    log_fn(f"発言のメタデータ {len(meta):,} 行を読んだ")
    stats: Counter = Counter()
    hits = scan_hits(iter_texts(interim_dir), meta, rules, stats)
    log_fn(f"本文の照合が終わった（{time.monotonic() - began:.0f}秒）")

    meeting_days = {m.date for m in meeting_list.meetings.values()}
    stray = [key for key in hits.n if key[1] not in meeting_days]
    totals = DayTotals.build(meeting_list.meetings.values(), meta, fulltext_from)
    last_day = meeting_list.coverage_end
    daily, weekly, row_stats = build_rows(
        rules,
        hits,
        totals,
        first_day=first_day,
        last_day=last_day,
        fulltext_from=fulltext_from,
    )
    outside = sum(1 for (_, d) in hits.n if d < first_day or d > last_day)

    interim_dir.mkdir(parents=True, exist_ok=True)
    write_table(to_table(daily, DAILY_SCHEMA), interim_dir / DAILY_FILE)
    write_table(to_table(weekly, WEEKLY_SCHEMA), interim_dir / WEEKLY_FILE)

    over = sum(
        1
        for r in daily
        if r["n_match"] > r["n_speeches_all"]
        or r["n_meetings_touched"] > r["n_meetings"]
    )
    missing_weeks = sorted({r["week_start"] for r in weekly if r["n_meetings"] == 0})
    n_topics = len(rules)
    report = {
        "topics": n_topics,
        "first_day": first_day.isoformat(),
        "last_day": last_day.isoformat(),
        "fulltext_from": fulltext_from.isoformat() if fulltext_from else None,
        "daily_rows": len(daily),
        "weekly_rows": len(weekly),
        "weeks": len(weekly) // n_topics if n_topics else 0,
        "weeks_without_meeting": len(missing_weeks),
        "days_without_meeting": sum(
            1 for r in daily[: len(daily) // n_topics] if r["n_meetings"] == 0
        )
        if n_topics
        else 0,
        "weeks_with_substantive_denominator": sum(
            1
            for r in weekly[: len(weekly) // n_topics]
            if r["n_speeches_substantive"] is not None
        )
        if n_topics
        else 0,
        "meetings": len(meeting_list.meetings),
        "speeches_in_meeting_list_excluding_info": sum(
            m.n_speeches for m in meeting_list.meetings.values()
        ),
        "matches_total": sum(hits.n.values()),
        "matched_speeches_any_topic": stats["speeches_with_any_topic"],
        "speech_topic_pairs": stats["speech_topic_pairs"],
        "texts_matched_against": stats["texts_matched_against"],
        "texts_excluded_skipped": stats["texts_excluded_skipped"],
        "text_without_meta": stats["text_without_meta"],
        "hits_on_days_without_meeting_in_list": len(stray),
        "hits_outside_period": outside,
        "rows_with_numerator_over_denominator": over,
        "days_with_meeting_but_no_speech": row_stats["day_with_meeting_but_no_speech"]
        // max(n_topics, 1),
        "meeting_list_stats": dict(sorted(meeting_list.stats.items())),
        "consistency": check_consistency(meeting_list, meta, fulltext_from),
        "elapsed_seconds": round(time.monotonic() - began, 1),
    }
    (interim_dir / REPORT_FILE).write_text(
        json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m kokkai_agenda.diet_index")
    sub = p.add_subparsers(dest="command", required=True)
    for name, helptext in (
        ("index", "論点×日と論点×週の表を作る"),
        ("compare", "APIの検索と手元の照合を比べる"),
    ):
        sp = sub.add_parser(name, help=helptext)
        sp.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
        sp.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
        sp.add_argument("--topics", type=Path, default=Path("config/topics.yaml"))
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    began = time.monotonic()
    rules = load_topic_rules(args.topics)
    if args.command == "index":
        report = build_index(args.raw_dir, args.interim_dir, rules, log_fn=log.info)
    else:
        from kokkai_agenda import diet_compare

        report = diet_compare.build_comparison(
            args.raw_dir, args.interim_dir, rules, log_fn=log.info
        )
    print(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True))
    print(f"{args.command}: {time.monotonic() - began:.0f}秒", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
