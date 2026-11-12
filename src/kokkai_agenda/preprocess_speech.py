"""会議録の生JSONから、発言の表を作る。

入力は ``data/raw/kokkai/`` のキーワード検索の結果（speech）と会議単位の全文
（meeting）。同じ発言は発言IDで1行にまとめる。メタデータは本文を含まない
``speeches.parquet`` に、本文は ``speech_text.parquet`` に分けて書く。
形式は docs/data_format.md、除外の規則は config/preprocess.yaml にある。

1.5GB を超える JSON を一度に読まないよう、ファイルを1つずつ読み、本文は
読んだそばから書き出す。メモリに残すのは、本文を除いた1発言1行のメタデータだけである。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

SPEECHES_FILE = "speeches.parquet"
TEXT_FILE = "speech_text.parquet"
REPORT_FILE = "speech_build_report.json"
EXAMPLES_FILE = "speech_exclusion_examples.tsv"

REASON_MEETING_INFO = "meeting_info"
REASON_PROCEDURAL = "procedural_chair"
KIND_INFO = "meeting_info"
KIND_CHAIR = "chair"
KIND_OTHER = "other"

TEXT_BATCH = 4000

SPEECH_SCHEMA = pa.schema(
    [
        ("speech_id", pa.string()),
        ("issue_id", pa.string()),
        ("meeting_date", pa.date32()),
        ("session", pa.int16()),
        ("house", pa.string()),
        ("meeting_name", pa.string()),
        ("issue_label", pa.string()),
        ("closing", pa.string()),
        ("speech_order", pa.int32()),
        ("speaker_position", pa.string()),
        ("speaker_role", pa.string()),
        ("speaker_kind", pa.string()),
        ("n_chars", pa.int32()),
        ("is_procedural", pa.bool_()),
        ("excluded", pa.bool_()),
        ("exclude_reason", pa.string()),
        ("in_fulltext", pa.bool_()),
        ("in_search", pa.bool_()),
        ("matched_keywords", pa.list_(pa.string())),
        ("start_page", pa.int32()),
        ("speech_url", pa.string()),
    ]
)
TEXT_SCHEMA = pa.schema([("speech_id", pa.string()), ("text", pa.string())])
_COLUMNS = [f.name for f in SPEECH_SCHEMA]


# ---------------------------------------------------------------- 規則


@dataclass(frozen=True)
class Rules:
    info_speaker: str
    info_order: int
    min_chars_to_keep: int
    chair_positions: frozenset[str]
    chair_titles: tuple[str, ...]
    max_name_chars: int
    examples_per_group: int
    example_head_chars: int


def load_config(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} が辞書になっていない")
    return cfg


def rules_from_config(cfg: dict[str, Any]) -> Rules:
    proc = cfg["procedural"]
    titles = tuple(sorted(set(proc["chair_titles"]), key=lambda t: (-len(t), t)))
    if not titles or any(not t for t in titles):
        raise ValueError("procedural.chair_titles が空、または空の語を含む")
    if int(proc["min_chars_to_keep"]) < 0:
        raise ValueError("procedural.min_chars_to_keep は0以上にする")
    ex = cfg.get("examples", {})
    return Rules(
        info_speaker=cfg["meeting_info"]["speaker"],
        info_order=int(cfg["meeting_info"]["speech_order"]),
        min_chars_to_keep=int(proc["min_chars_to_keep"]),
        chair_positions=frozenset(proc["chair_positions"]),
        chair_titles=titles,
        max_name_chars=int(proc["max_name_chars"]),
        examples_per_group=int(ex.get("per_group", 40)),
        example_head_chars=int(ex.get("head_chars", 30)),
    )


# ---------------------------------------------------------------- 1発言の分類

# 発言は「○委員長（安住淳君）　本文」「○安住委員長　本文」の形で始まる。
_HEADER = re.compile(r"○([^（　\r\n]*)(?:（[^）\r\n]*）)?　*")


def call_name(text: str) -> str | None:
    """冒頭の呼称（「○」から「（」または全角空白まで）。○で始まらなければ None。"""
    m = _HEADER.match(text)
    return m.group(1) if m else None


def body_chars(text: str) -> int:
    """冒頭の呼称を除き、空白と改行を数えない文字数。"""
    m = _HEADER.match(text)
    body = text[m.end() :] if m else text
    return sum(1 for c in body if not c.isspace())


def matched_chair_title(text: str, position: str | None, rules: Rules) -> str | None:
    """進行役と判定した根拠（肩書きまたは呼称の語）を返す。進行役でなければ None。"""
    if position is not None and position in rules.chair_positions:
        return position
    name = call_name(text)
    if not name:
        return None
    for title in rules.chair_titles:
        if name == title:
            return title
        if name.endswith(title) and len(name) - len(title) <= rules.max_name_chars:
            return title
    return None


def classify(
    speech_order: int,
    speaker: str | None,
    position: str | None,
    text: str,
    rules: Rules,
) -> tuple[str, int, bool, str | None, str | None]:
    """(speaker_kind, n_chars, is_procedural, exclude_reason, 進行役の根拠)。"""
    n = body_chars(text)
    if speech_order == rules.info_order or speaker == rules.info_speaker:
        return KIND_INFO, n, False, REASON_MEETING_INFO, None
    title = matched_chair_title(text, position, rules)
    if title is None:
        return KIND_OTHER, n, False, None, None
    if n < rules.min_chars_to_keep:
        return KIND_CHAIR, n, True, REASON_PROCEDURAL, title
    return KIND_CHAIR, n, False, None, title


# ---------------------------------------------------------------- 読み込み


def _files(root: Path, pattern: str) -> list[Path]:
    # 並びを環境に依存させない。相対パスの文字列順にそろえる。
    return sorted(root.glob(pattern), key=lambda p: p.relative_to(root).as_posix())


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def iter_meeting_speeches(
    kokkai_dir: Path, stats: Counter
) -> Iterator[tuple[dict, dict]]:
    """(会議のレコード, 発言のレコード) を、ファイルのパス順に返す。"""
    for path in _files(kokkai_dir, "meeting/*/*.json"):
        for m in read_json(path).get("meetingRecord") or []:
            _count_meeting(m, stats, "meeting")
            for s in m.get("speechRecord") or []:
                yield m, s


def iter_search_speeches(kokkai_dir: Path) -> Iterator[tuple[str, dict]]:
    """(一致した語, 発言のレコード) を、ファイルのパス順に返す。"""
    for path in _files(kokkai_dir, "speech/*/*/*.json"):
        word = unquote(path.relative_to(kokkai_dir).parts[1])
        for s in read_json(path).get("speechRecord") or []:
            yield word, s


def _count_meeting(m: dict, stats: Counter, source: str) -> None:
    stats[f"{source}_meetings"] += 1
    stats[f"{source}_image_kind:{m.get('imageKind')}"] += 1
    label = m.get("issue") or ""
    if not re.fullmatch(r"第[1-9]\d*号", label):
        stats[f"{source}_issue_label:{label}"] += 1
    if m.get("closing") is not None:
        stats[f"{source}_closing:{m.get('closing')}"] += 1


# ---------------------------------------------------------------- 行


@dataclass(slots=True)
class Row:
    speech_id: str
    issue_id: str
    meeting_date: date
    session: int
    house: str
    meeting_name: str
    issue_label: str
    closing: str | None
    speech_order: int
    speaker_position: str | None
    speaker_role: str | None
    speaker_kind: str
    n_chars: int
    is_procedural: bool
    exclude_reason: str | None
    in_fulltext: bool
    in_search: bool
    keywords: set[str]
    start_page: int | None
    speech_url: str | None

    def values(self) -> list[Any]:
        return [
            self.speech_id,
            self.issue_id,
            self.meeting_date,
            self.session,
            self.house,
            self.meeting_name,
            self.issue_label,
            self.closing,
            self.speech_order,
            self.speaker_position,
            self.speaker_role,
            self.speaker_kind,
            self.n_chars,
            self.is_procedural,
            self.exclude_reason is not None,
            self.exclude_reason,
            self.in_fulltext,
            self.in_search,
            sorted(self.keywords),
            self.start_page,
            self.speech_url,
        ]


def _i(s: str) -> str:
    return sys.intern(s) if isinstance(s, str) else s


def make_row(
    meeting: dict, s: dict, rules: Rules, *, fulltext: bool
) -> tuple[Row, str, str | None]:
    """(行, 本文, 進行役の根拠)。検索の結果では meeting に発言と同じ辞書を渡す。"""
    text = s.get("speech") or ""
    order = int(s["speechOrder"])
    position = s.get("speakerPosition")
    kind, n, procedural, reason, title = classify(
        order, s.get("speaker"), position, text, rules
    )
    row = Row(
        speech_id=s["speechID"],
        issue_id=_i(meeting["issueID"]),
        meeting_date=date.fromisoformat(meeting["date"]),
        session=int(meeting["session"]),
        house=_i(meeting["nameOfHouse"]),
        meeting_name=_i(meeting["nameOfMeeting"]),
        issue_label=_i(meeting["issue"]),
        closing=meeting.get("closing"),
        speech_order=order,
        speaker_position=_i(position) if position is not None else None,
        speaker_role=s.get("speakerRole"),
        speaker_kind=kind,
        n_chars=n,
        is_procedural=procedural,
        exclude_reason=reason,
        in_fulltext=fulltext,
        in_search=not fulltext,
        keywords=set(),
        start_page=s.get("startPage"),
        speech_url=s.get("speechURL"),
    )
    return row, text, title


def _digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()


def _flatten(text: str, n: int) -> str:
    return " ".join(text.split())[:n]


# ---------------------------------------------------------------- 全体


class _TextWriter:
    def __init__(self, path: Path):
        self.path = path
        self.tmp = path.with_name(path.name + ".tmp")
        self.writer = pq.ParquetWriter(self.tmp, TEXT_SCHEMA, compression="zstd")
        self.ids: list[str] = []
        self.texts: list[str] = []
        self.rows = 0

    def add(self, speech_id: str, text: str) -> None:
        self.ids.append(speech_id)
        self.texts.append(text)
        if len(self.ids) >= TEXT_BATCH:
            self.flush()

    def flush(self) -> None:
        if self.ids:
            self.writer.write_table(
                pa.table({"speech_id": self.ids, "text": self.texts}, TEXT_SCHEMA)
            )
            self.rows += len(self.ids)
            self.ids, self.texts = [], []

    def close(self) -> None:
        self.flush()
        self.writer.close()
        os.replace(self.tmp, self.path)

    def abort(self) -> None:
        self.writer.close()
        self.tmp.unlink(missing_ok=True)


def build_speeches(
    raw_dir: Path, out_dir: Path, rules: Rules, *, log=lambda msg: None
) -> dict[str, Any]:
    """発言の表と本文の表を書き、集計を返す。"""
    kokkai_dir = Path(raw_dir) / "kokkai"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    stats: Counter = Counter()
    rows: dict[str, Row] = {}
    digests: dict[str, bytes] = {}
    heads: dict[str, tuple[str, str]] = {}  # 除外した発言: id -> (理由, 先頭)
    kept_chair: dict[str, str] = {}  # 長いので残した進行役の発言: id -> 先頭
    chair_titles: Counter = Counter()
    keyword_hits: Counter = Counter()
    n = rules.example_head_chars

    text_writer = _TextWriter(out_dir / TEXT_FILE)
    try:
        # 1. 会議単位の全文
        for m, s in iter_meeting_speeches(kokkai_dir, stats):
            stats["meeting_speech_records"] += 1
            if int(s["speechOrder"]) == rules.info_order:
                stats["meeting_order0_records"] += 1
            sid = s["speechID"]
            if sid in rows:
                stats["meeting_duplicate_records"] += 1
                continue
            row, text, title = make_row(m, s, rules, fulltext=True)
            rows[sid] = row
            digests[sid] = _digest(text)
            _note(row, text, title, heads, kept_chair, chair_titles, n)
            if row.speaker_kind != KIND_INFO:
                text_writer.add(sid, text)
        stats["meeting_unique_speeches"] = len(rows)
        log(f"全文 {len(rows)} 発言を読んだ（{time.monotonic() - began:.0f}秒）")

        # 2. キーワード検索の結果
        for word, s in iter_search_speeches(kokkai_dir):
            stats["search_speech_records"] += 1
            stats[f"search_image_kind:{s.get('imageKind')}"] += 1
            if int(s["speechOrder"]) == rules.info_order:
                stats["search_order0_records"] += 1
            sid = s["speechID"]
            keyword_hits[word] += 1
            row = rows.get(sid)
            if row is None:
                row, text, title = make_row(s, s, rules, fulltext=False)
                rows[sid] = row
                digests[sid] = _digest(text)
                _note(row, text, title, heads, kept_chair, chair_titles, n)
                if row.speaker_kind != KIND_INFO:
                    text_writer.add(sid, text)
                stats["search_only_speeches"] += 1
            else:
                if not row.in_search:
                    stats["search_also_in_fulltext"] += 1
                if digests[sid] != _digest(s.get("speech") or ""):
                    stats["search_text_differs_from_other_source"] += 1
                _check_same(row, s, stats)
            row.in_search = True
            row.keywords.add(word)
        log(f"検索を含め {len(rows)} 発言（{time.monotonic() - began:.0f}秒）")
    except BaseException:
        text_writer.abort()
        raise
    text_writer.close()

    table = _to_table(rows)
    table = table.sort_by(
        [
            ("meeting_date", "ascending"),
            ("issue_id", "ascending"),
            ("speech_order", "ascending"),
            ("speech_id", "ascending"),
        ]
    )
    _write_table(table, out_dir / SPEECHES_FILE)

    report = _report(rows, stats, chair_titles, keyword_hits, kokkai_dir, rules)
    report["text_rows"] = text_writer.rows
    report["elapsed_seconds"] = round(time.monotonic() - began, 1)
    _write_examples(out_dir / EXAMPLES_FILE, heads, kept_chair, rules)
    (out_dir / REPORT_FILE).write_text(
        json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def _note(
    row: Row,
    text: str,
    title: str | None,
    heads: dict[str, tuple[str, str]],
    kept_chair: dict[str, str],
    chair_titles: Counter,
    n: int,
) -> None:
    if title is not None:
        chair_titles[title] += 1
    if row.exclude_reason is not None:
        heads[row.speech_id] = (row.exclude_reason, _flatten(text, n))
    elif row.speaker_kind == KIND_CHAIR:
        kept_chair[row.speech_id] = _flatten(text, n)


def _check_same(row: Row, s: dict, stats: Counter) -> None:
    """検索の結果と、すでにある行で、会議の項目が食い違わないかを数える。"""
    if row.issue_id != s["issueID"] or row.meeting_date.isoformat() != s["date"]:
        stats["search_meeting_fields_differ"] += 1
    if row.speech_order != int(s["speechOrder"]):
        stats["search_speech_order_differs"] += 1


def _to_table(rows: dict[str, Row]) -> pa.Table:
    cols: list[list[Any]] = [[] for _ in _COLUMNS]
    for row in rows.values():
        for col, v in zip(cols, row.values(), strict=True):
            col.append(v)
    return pa.table(dict(zip(_COLUMNS, cols, strict=True)), SPEECH_SCHEMA)


def _write_table(table: pa.Table, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd", row_group_size=100_000)
    os.replace(tmp, path)


def _report(
    rows: dict[str, Row],
    stats: Counter,
    chair_titles: Counter,
    keyword_hits: Counter,
    kokkai_dir: Path,
    rules: Rules,
) -> dict[str, Any]:
    by_reason: Counter = Counter()
    by_reason_source: Counter = Counter()
    kinds: Counter = Counter()
    kept_chair = 0
    full_from = _fulltext_first_day(kokkai_dir)
    search_missing_in_fulltext = 0
    for r in rows.values():
        kinds[r.speaker_kind] += 1
        if r.exclude_reason:
            by_reason[r.exclude_reason] += 1
            src = (
                "both"
                if r.in_search and r.in_fulltext
                else ("fulltext" if r.in_fulltext else "search")
            )
            by_reason_source[f"{r.exclude_reason}:{src}"] += 1
        elif r.speaker_kind == KIND_CHAIR:
            kept_chair += 1
        if (
            full_from is not None
            and r.in_search
            and not r.in_fulltext
            and r.meeting_date >= full_from
        ):
            search_missing_in_fulltext += 1
    total = len(rows)
    excluded = sum(by_reason.values())
    counted = {k: v for k, v in sorted(stats.items())}
    return {
        "rows": total,
        "rows_in_fulltext": sum(1 for r in rows.values() if r.in_fulltext),
        "rows_in_search": sum(1 for r in rows.values() if r.in_search),
        "rows_in_both": sum(1 for r in rows.values() if r.in_search and r.in_fulltext),
        "rows_search_only": sum(
            1 for r in rows.values() if r.in_search and not r.in_fulltext
        ),
        "fulltext_first_day": full_from.isoformat() if full_from else None,
        "search_only_after_fulltext_start": search_missing_in_fulltext,
        "excluded": excluded,
        "kept": total - excluded,
        "excluded_by_reason": dict(sorted(by_reason.items())),
        "excluded_by_reason_and_source": dict(sorted(by_reason_source.items())),
        "speaker_kinds": dict(sorted(kinds.items())),
        "chair_kept_long": kept_chair,
        "chair_matched_titles": dict(chair_titles.most_common()),
        "min_chars_to_keep": rules.min_chars_to_keep,
        "keyword_hit_records": dict(sorted(keyword_hits.items())),
        "counters": counted,
    }


def _fulltext_first_day(kokkai_dir: Path) -> date | None:
    days = []
    for p in (kokkai_dir / "meeting").glob("*"):
        m = re.match(r"(\d{4}-\d{2}-\d{2})_", p.name)
        if m:
            days.append(date.fromisoformat(m.group(1)))
    return min(days) if days else None


def _spread(ids: list[str], k: int) -> list[str]:
    """並べた列から等間隔にk件を選ぶ。乱数を使わない。"""
    if len(ids) <= k:
        return ids
    return [ids[i * len(ids) // k] for i in range(k)]


def _write_examples(
    path: Path,
    heads: dict[str, tuple[str, str]],
    kept_chair: dict[str, str],
    rules: Rules,
) -> None:
    """除外した発言と、長いので残した進行役の発言の例を、タブ区切りで書く。"""
    groups: dict[str, dict[str, str]] = {}
    for sid, (reason, head) in heads.items():
        groups.setdefault(reason, {})[sid] = head
    groups["kept_long_chair"] = kept_chair
    lines = ["group\tspeech_id\thead"]
    for group in sorted(groups):
        members = groups[group]
        for sid in _spread(sorted(members), rules.examples_per_group):
            lines.append(f"{group}\t{sid}\t{members[sid]}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
