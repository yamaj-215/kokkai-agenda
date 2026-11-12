"""APIの検索で返った発言と、手元の本文に対する文字列照合の比較。

全文のある期間で、検索語ごとに次の3つの件数を出す。

- 両方: 検索の結果にも、手元の照合にも出る
- APIだけ: 検索の結果には出るが、手元の本文には語が文字列として含まれない
- 手元だけ: 手元の本文には語が含まれるが、検索の結果には出ない

検索の結果は ``speeches.parquet`` の ``matched_keywords`` にある。手元の照合は
照合の前に何も加工しない（指標の定義と同じ）。APIだけの発言は、原因を表記の揺れなどに
分類する。分類のための加工は、この比較の中だけで使い、指標には使わない。
"""

from __future__ import annotations

import json
import time
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from kokkai_agenda import diet_index as di
from kokkai_agenda import preprocess_speech as ps

COMPARISON_FILE = "diet_keyword_comparison.tsv"
EXAMPLES_FILE = "diet_keyword_comparison_examples.tsv"
REPORT_FILE = "diet_keyword_comparison.json"
EXAMPLES_PER_GROUP = 5

CAT_INFO = "meeting_info"
CAT_WIDTH = "width_or_case"
CAT_KANA = "kana"
CAT_PUNCT = "punctuation_or_space"
CAT_NO_TEXT = "no_local_text"
CAT_UNEXPLAINED = "unexplained"
API_ONLY_CATEGORIES = (
    CAT_INFO,
    CAT_WIDTH,
    CAT_KANA,
    CAT_PUNCT,
    CAT_NO_TEXT,
    CAT_UNEXPLAINED,
)


# ---------------------------------------------------------------- 分類のための加工


def fold_width(s: str) -> str:
    """全角・半角（NFKC）と英字の大文字・小文字をそろえる。"""
    return unicodedata.normalize("NFKC", s).casefold()


def to_hiragana(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def fold_kana(s: str) -> str:
    """全角・半角と大文字・小文字に加えて、カタカナをひらがなにそろえる。"""
    return to_hiragana(fold_width(s))


def strip_marks(s: str) -> str:
    """空白、改行、句読点、中点などを取り除く。かな・全角半角もそろえる。"""
    return "".join(
        c for c in fold_kana(s) if unicodedata.category(c)[0] not in ("P", "Z", "C")
    )


def classify_api_only(keyword: str, text: str | None, speech_order: int) -> str:
    """APIの検索に出たが、手元の照合では語が見つからない発言の原因。"""
    if speech_order == 0:
        return CAT_INFO
    if text is None:
        return CAT_NO_TEXT
    if fold_width(keyword) in fold_width(text):
        return CAT_WIDTH
    if fold_kana(keyword) in fold_kana(text):
        return CAT_KANA
    if strip_marks(keyword) in strip_marks(text):
        return CAT_PUNCT
    return CAT_UNEXPLAINED


# ---------------------------------------------------------------- 比較


@dataclass
class KeywordCount:
    both: int = 0
    api_only: int = 0
    local_only: int = 0
    # 指標の分子に入る発言（excluded でない）だけの件数
    both_counted: int = 0
    api_only_counted: int = 0
    local_only_counted: int = 0


def _form_matcher(
    rules: list[di.TopicRule], fold: Callable[[str], str]
) -> Callable[[str], tuple[int, bool]]:
    """加工した本文について、(一致した論点の数, どれかに一致したか) を返す。"""
    plain: list[set[str]] = []
    with_exclude: list[di.TopicRule] = []
    for r in rules:
        if r.exclude:
            with_exclude.append(
                di.TopicRule(
                    r.topic_id,
                    tuple(fold(k) for k in r.keywords),
                    tuple(
                        sorted({fold(w) for w in r.exclude}, key=lambda w: (-len(w), w))
                    ),
                )
            )
        else:
            plain.append({fold(k) for k in r.keywords})

    def match(text: str) -> tuple[int, bool]:
        n = 0
        for kws in plain:
            if any(k in text for k in kws):
                n += 1
        for r in with_exclude:
            # 加工の種類ごとの差を見るので、渡された本文をそのまま照合する。
            if di.topic_match(text, r, normalized=True):
                n += 1
        return n, n > 0

    return match


def compare(
    texts: Iterable[tuple[str, str]],
    meta: dict[str, di.SpeechMeta],
    rules: list[di.TopicRule],
    *,
    period_from: date,
    period_until: date,
) -> dict[str, Any]:
    """比較の集計を返す。texts は (発言ID, 本文)。"""
    vocab = sorted(
        {k for m in meta.values() for k in m.keywords}
        | {k for r in rules for k in (*r.keywords, *r.exclude)}
    )
    in_period = {
        sid
        for sid, m in meta.items()
        if m.in_fulltext and period_from <= m.date <= period_until
    }
    per: dict[str, KeywordCount] = defaultdict(KeywordCount)
    api_only_cat: dict[str, Counter] = defaultdict(Counter)
    api_only_cat_counted: Counter = Counter()
    examples: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    seen_text: set[str] = set()
    sensitivity: dict[str, Counter] = {
        "raw": Counter(),
        "width": Counter(),
        "marks": Counter(),
    }
    forms: dict[str, tuple[Callable[[str], str], Callable[[str], tuple[int, bool]]]] = {
        "raw": (lambda s: s, _form_matcher(rules, lambda s: s)),
        "width": (fold_width, _form_matcher(rules, fold_width)),
        "marks": (strip_marks, _form_matcher(rules, strip_marks)),
    }

    def tally(sid: str, keyword: str, kind: str, text: str | None) -> None:
        m = meta[sid]
        c = per[keyword]
        counted = not m.excluded
        if kind == "both":
            c.both += 1
            c.both_counted += counted
            return
        if kind == "local":
            c.local_only += 1
            c.local_only_counted += counted
            cat = "local_only"
        else:
            c.api_only += 1
            c.api_only_counted += counted
            cat = classify_api_only(keyword, text, m.speech_order)
            api_only_cat[keyword][cat] += 1
            api_only_cat_counted[cat] += counted
        ex = examples[(keyword, kind, cat)]
        if len(ex) < EXAMPLES_PER_GROUP:
            ex.append(sid)

    for sid, text in texts:
        if sid not in in_period:
            continue
        seen_text.add(sid)
        m = meta[sid]
        api = set(m.keywords)
        local = {k for k in vocab if k in text}
        for k in sorted(api | local):
            if k in api and k in local:
                tally(sid, k, "both", text)
            elif k in api:
                tally(sid, k, "api", text)
            else:
                tally(sid, k, "local", text)
        if not m.excluded:
            for name, (fold, matcher) in forms.items():
                pairs, any_hit = matcher(fold(text))
                sensitivity[name]["speech_topic_pairs"] += pairs
                sensitivity[name]["speeches_with_any_topic"] += any_hit
                sensitivity[name]["speeches"] += 1
    # 本文の表にない発言（会議録情報など）は、APIだけの側に数える。
    for sid in sorted(in_period - seen_text):
        for k in sorted(meta[sid].keywords):
            tally(sid, k, "api", None)
    return _summarize(
        per,
        api_only_cat,
        api_only_cat_counted,
        examples,
        sensitivity,
        period_from,
        period_until,
    )


def _summarize(
    per: dict[str, KeywordCount],
    api_only_cat: dict[str, Counter],
    api_only_cat_counted: Counter,
    examples: dict[tuple[str, str, str], list[str]],
    sensitivity: dict[str, Counter],
    period_from: date,
    period_until: date,
) -> dict[str, Any]:
    tot = KeywordCount()
    for c in per.values():
        for f in tot.__dataclass_fields__:
            setattr(tot, f, getattr(tot, f) + getattr(c, f))
    cat_total: Counter = Counter()
    for cats in api_only_cat.values():
        cat_total.update(cats)
    # 手元だけの割合: 手元の照合で一致した発言のうち、検索の結果に出なかった割合。
    local_matches = tot.both + tot.local_only
    local_matches_counted = tot.both_counted + tot.local_only_counted
    return {
        "period_from": period_from.isoformat(),
        "period_until": period_until.isoformat(),
        "keywords": len(per),
        "all_speeches": {
            "both": tot.both,
            "api_only": tot.api_only,
            "local_only": tot.local_only,
        },
        "counted_speeches": {
            "both": tot.both_counted,
            "api_only": tot.api_only_counted,
            "local_only": tot.local_only_counted,
        },
        "api_only_by_category": {c: cat_total.get(c, 0) for c in API_ONLY_CATEGORIES},
        "api_only_by_category_counted": {
            c: api_only_cat_counted.get(c, 0) for c in API_ONLY_CATEGORIES
        },
        "local_only_share_of_local_matches": (
            tot.local_only / local_matches if local_matches else None
        ),
        "local_only_share_of_local_matches_counted": (
            tot.local_only_counted / local_matches_counted
            if local_matches_counted
            else None
        ),
        "local_matches": local_matches,
        "local_matches_counted": local_matches_counted,
        "sensitivity_of_matching": {k: dict(v) for k, v in sensitivity.items()},
        "per_keyword": {
            k: {
                **{f: getattr(c, f) for f in c.__dataclass_fields__},
                "api_only_by_category": dict(api_only_cat.get(k, {})),
            }
            for k, c in sorted(per.items())
        },
        "_examples": {"|".join(k): v for k, v in sorted(examples.items())},
    }


# ---------------------------------------------------------------- 検索の取得が完全か


def search_completeness(raw_dir: Path) -> dict[str, Any]:
    """manifest.jsonl から、語×年の検索が最後のページまで取れているかを確かめる。"""
    path = Path(raw_dir) / "kokkai" / "manifest.jsonl"
    totals: dict[tuple[str, str], int] = {}
    returned: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("event") != "page" or r.get("endpoint") != "speech":
            continue
        key = (r["keyword"], r["from"])
        totals[key] = r["number_of_records"]
        returned[key][r["path"]] = r["number_of_return"]
    incomplete = {
        f"{k[0]}|{k[1]}": {"number_of_records": totals[k], "returned": sum(v.values())}
        for k, v in sorted(returned.items())
        if sum(v.values()) != totals[k]
    }
    return {
        "keyword_years": len(returned),
        "incomplete_keyword_years": len(incomplete),
        "incomplete": incomplete,
        "records_total": sum(totals.values()),
    }


# ---------------------------------------------------------------- 出力


def write_outputs(result: dict[str, Any], interim_dir: Path) -> None:
    interim_dir = Path(interim_dir)
    examples = result.pop("_examples")
    cols = [
        "keyword",
        "both",
        "api_only",
        "local_only",
        "both_counted",
        "api_only_counted",
        "local_only_counted",
        *[f"api_only_{c}" for c in API_ONLY_CATEGORIES],
    ]
    lines = ["\t".join(cols)]
    for k, c in result["per_keyword"].items():
        cats = c["api_only_by_category"]
        vals = [
            k,
            c["both"],
            c["api_only"],
            c["local_only"],
            c["both_counted"],
            c["api_only_counted"],
            c["local_only_counted"],
            *[cats.get(cat, 0) for cat in API_ONLY_CATEGORIES],
        ]
        lines.append("\t".join(str(v) for v in vals))
    (interim_dir / COMPARISON_FILE).write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    ex_lines = ["keyword\tkind\tcategory\tspeech_id"]
    for key, ids in examples.items():
        keyword, kind, cat = key.split("|")
        ex_lines.extend(f"{keyword}\t{kind}\t{cat}\t{i}" for i in ids)
    (interim_dir / EXAMPLES_FILE).write_text(
        "\n".join(ex_lines) + "\n", encoding="utf-8"
    )
    summary = {k: v for k, v in result.items() if k != "per_keyword"}
    (interim_dir / REPORT_FILE).write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def build_comparison(
    raw_dir: Path,
    interim_dir: Path,
    rules: list[di.TopicRule],
    *,
    log_fn=lambda msg: None,
) -> dict[str, Any]:
    began = time.monotonic()
    kokkai_dir = Path(raw_dir) / "kokkai"
    period_from = ps._fulltext_first_day(kokkai_dir)
    if period_from is None:
        raise FileNotFoundError("全文の期間がない")
    period_until = di.read_meeting_list(raw_dir).coverage_end
    meta = di.read_speech_meta(interim_dir, with_keywords=True)
    log_fn(f"発言のメタデータ {len(meta):,} 行を読んだ")
    result = compare(
        di.iter_texts(interim_dir),
        meta,
        rules,
        period_from=period_from,
        period_until=period_until,
    )
    result["search_completeness"] = search_completeness(raw_dir)
    result["elapsed_seconds"] = round(time.monotonic() - began, 1)
    write_outputs(result, interim_dir)
    result.pop("per_keyword", None)
    return result
