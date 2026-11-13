"""検証用の標本の抽出と、ラベルづけの端末用の道具。

標本の設計は annotation/sampling.md、判定の基準は annotation/codebook.md、
表の形式は docs/data_format.md にある。

    python -m kokkai_agenda.annotate sample --interim-dir data/interim
    python -m kokkai_agenda.annotate label --interim-dir data/interim
    python -m kokkai_agenda.annotate status --interim-dir data/interim

sample は、検証用の論点ごとに、キーワードに一致した発言（層A）、一致しないが類似度が
閾値以上の発言（層B）、それ以外（層C）から、本標本と予備を抜く。鍵の表（層、抽出確率、
類似度を含む）とラベルづけ用の表（本文を含み、層を含まない）を data/interim/annotation/
に書く。ラベルがつき始めたあとは、標本を作り直さない。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import json
import os
import re
import shutil
import sys
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from kokkai_agenda import diet_index as di

DEFAULT_INTERIM = Path("data/interim")
DEFAULT_TOPICS = Path("config/topics.yaml")
DEFAULT_LABELS_DIR = Path("annotation")
DEFAULT_CODEBOOK = Path("annotation/codebook.md")
ANNOTATION_SUBDIR = "annotation"
KEY_FILE = "sample_key.parquet"
ITEMS_FILE = "label_items.parquet"
STRATA_FILE = "sample_strata.csv"
REPORT_FILE = "sample_report.json"

SEED = 20261112
THRESHOLD_QUANTILE = 0.5

STRATA = ("A", "B", "C")
MAIN_N = {"A": 15, "B": 10, "C": 5}
RESERVE_N = {"A": 5, "B": 3, "C": 2}
ROUND2_N = {"A": 2, "B": 2, "C": 1}
SETS = ("main", "reserve")

LABEL_FIELDS = ("item_id", "label", "unsure", "reason", "labeled_at", "round")
LABELS = ("0", "1", "2")

KEY_SCHEMA = pa.schema(
    [
        ("item_id", pa.string()),
        ("topic_id", pa.string()),
        ("speech_id", pa.string()),
        ("stratum", pa.string()),
        ("stratum_size", pa.int32()),
        ("n_drawn", pa.int32()),
        ("inclusion_prob", pa.float64()),
        ("sample_set", pa.string()),
        ("similarity", pa.float32()),
        ("keyword_match", pa.bool_()),
        ("in_round2", pa.bool_()),
    ]
)
ITEMS_SCHEMA = pa.schema(
    [
        ("item_id", pa.string()),
        ("topic_id", pa.string()),
        ("topic_name", pa.string()),
        ("speech_id", pa.string()),
        ("text", pa.string()),
        ("n_chars", pa.int32()),
        ("meeting_date", pa.date32()),
        ("house", pa.string()),
        ("meeting_name", pa.string()),
        ("sample_set", pa.string()),
        ("order", pa.int32()),
        ("order_round2", pa.int32()),
    ]
)


# ---------------------------------------------------------------- 標本の抽出


@dataclass(frozen=True)
class TopicInput:
    """1つの論点について、対象の発言（昇順に並べたもの）と同じ並びの配列。"""

    topic_id: str
    keyword: np.ndarray  # bool
    similarity: np.ndarray | None  # float32、欠測は nan
    threshold: float | None


def derive_seed(seed: int, topic_id: str, stratum: str) -> int:
    """論点と層ごとの種。論点や層を処理する順序に依存しない。"""
    h = hashlib.sha256(f"{seed}|{topic_id}|{stratum}".encode()).digest()
    return int.from_bytes(h[:8], "big")


def rank_key(derived: int, speech_id: str) -> str:
    """発言ごとの乱数の代わりになる値。小さい順に取れば単純無作為・非復元になる。"""
    return hashlib.sha256(f"{derived}|{speech_id}".encode()).hexdigest()


def assign_strata(ti: TopicInput) -> np.ndarray:
    """A: キーワードに一致。B: 一致せず類似度が閾値以上。C: それ以外（欠測を含む）。"""
    n = len(ti.keyword)
    out = np.full(n, "C", dtype="U1")
    if ti.similarity is not None and ti.threshold is not None:
        sim = np.asarray(ti.similarity, dtype=np.float32)
        with np.errstate(invalid="ignore"):
            above = sim >= np.float32(ti.threshold)
        out[above & ~ti.keyword] = "B"
    out[ti.keyword] = "A"
    return out


def draw_stratum(
    members: Sequence[str], derived: int, n_main: int, n_reserve: int
) -> tuple[list[str], list[str]]:
    """層の中から本標本と予備を、重ならないように抜く。足りなければあるだけ。"""
    k = min(len(members), n_main + n_reserve)
    chosen = heapq.nsmallest(k, members, key=lambda s: rank_key(derived, s))
    n_m = min(n_main, len(chosen))
    return chosen[:n_m], chosen[n_m:]


def build_sample(
    speech_ids: Sequence[str],
    inputs: Sequence[TopicInput],
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(標本の行, 層の集計の行) を返す。

    speech_ids は昇順に並べておく。行には item_id、round2、提示の順番は入っていない
    （assemble で付ける）。
    """
    if list(speech_ids) != sorted(speech_ids):
        raise ValueError("speech_ids は昇順でなければならない")
    items: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for ti in inputs:
        strata = assign_strata(ti)
        for s in STRATA:
            idx = np.flatnonzero(strata == s)
            members = [speech_ids[i] for i in idx]
            pos = {sid: int(i) for sid, i in zip(members, idx, strict=True)}
            main, reserve = draw_stratum(
                members, derive_seed(seed, ti.topic_id, s), MAIN_N[s], RESERVE_N[s]
            )
            size = len(members)
            summary.append(
                {
                    "topic_id": ti.topic_id,
                    "stratum": s,
                    "stratum_size": size,
                    "threshold": ti.threshold,
                    "n_main_planned": MAIN_N[s],
                    "n_main": len(main),
                    "n_reserve_planned": RESERVE_N[s],
                    "n_reserve": len(reserve),
                    "main_prob": len(main) / size if size else None,
                    "reserve_prob": len(reserve) / size if size else None,
                    "short": len(main) < MAIN_N[s] or len(reserve) < RESERVE_N[s],
                }
            )
            for name, ids in (("main", main), ("reserve", reserve)):
                for sid in ids:
                    i = pos[sid]
                    sim = None
                    if ti.similarity is not None and not np.isnan(ti.similarity[i]):
                        sim = float(ti.similarity[i])
                    items.append(
                        {
                            "topic_id": ti.topic_id,
                            "speech_id": sid,
                            "stratum": s,
                            "stratum_size": size,
                            "n_drawn": len(ids),
                            "inclusion_prob": len(ids) / size,
                            "sample_set": name,
                            "similarity": sim,
                            "keyword_match": bool(ti.keyword[i]),
                        }
                    )
    return items, summary


def _hash_order(seed: int, tag: str, *parts: str) -> str:
    return hashlib.sha256("|".join([str(seed), tag, *parts]).encode()).hexdigest()


def pick_round2(items: list[dict[str, Any]], seed: int = SEED) -> set[tuple[str, str]]:
    """2回目の判定に使う本標本の (論点, 発言ID)。論点ごとに層A 2、B 2、C 1。"""
    chosen: set[tuple[str, str]] = set()
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for it in items:
        if it["sample_set"] == "main":
            groups.setdefault((it["topic_id"], it["stratum"]), []).append(it)
    for (topic, stratum), rows in groups.items():
        k = ROUND2_N[stratum]
        pick = heapq.nsmallest(
            k,
            rows,
            key=lambda r: _hash_order(seed, "round2", topic, stratum, r["speech_id"]),
        )
        chosen.update((topic, r["speech_id"]) for r in pick)
    return chosen


def assemble(items: list[dict[str, Any]], seed: int = SEED) -> list[dict[str, Any]]:
    """item_id、提示の順番、2回目の対象を付け、並べ替えて返す。

    提示の順番は、本標本と予備の全体を論点と層に関係なく混ぜたもの。順番は
    (論点, 発言ID) のハッシュだけで決まり、層には依存しない。item_id はこの順番の
    通し番号で、番号から層や論点はわからない。
    """
    items = [dict(it) for it in items]
    items.sort(key=lambda r: _hash_order(seed, "order", r["topic_id"], r["speech_id"]))
    round2 = pick_round2(items, seed)
    counters = Counter()
    for n, it in enumerate(items, 1):
        it["item_id"] = f"i{n:04d}"
        counters[it["sample_set"]] += 1
        it["order"] = counters[it["sample_set"]]
        it["in_round2"] = (it["topic_id"], it["speech_id"]) in round2
    r2 = [it for it in items if it["in_round2"]]
    r2.sort(key=lambda r: _hash_order(seed, "order2", r["topic_id"], r["speech_id"]))
    for n, it in enumerate(r2, 1):
        it["order_round2"] = n
    for it in items:
        it.setdefault("order_round2", None)
    items.sort(key=lambda r: (r["sample_set"], r["order"]))
    return items


# ---------------------------------------------------------------- 入出力


def _write_parquet(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def key_table(items: list[dict[str, Any]], topic_order: Sequence[str]) -> pa.Table:
    rank = {t: i for i, t in enumerate(topic_order)}
    rows = sorted(
        items,
        key=lambda r: (
            rank[r["topic_id"]],
            r["stratum"],
            r["sample_set"],
            r["speech_id"],
        ),
    )
    return pa.Table.from_pylist(
        [{f.name: r[f.name] for f in KEY_SCHEMA} for r in rows], schema=KEY_SCHEMA
    )


def items_table(rows: list[dict[str, Any]]) -> pa.Table:
    return pa.Table.from_pylist(
        [{f.name: r[f.name] for f in ITEMS_SCHEMA} for r in rows], schema=ITEMS_SCHEMA
    )


@dataclass(frozen=True)
class TopicDef:
    topic_id: str
    name: str
    rule: di.TopicRule


def load_validation_topics(path: Path) -> list[TopicDef]:
    """検証用の論点を、設定ファイルの順に返す。"""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    rules = {r.topic_id: r for r in di.load_topic_rules(path)}
    out = [
        TopicDef(t["id"], t["name"], rules[t["id"]])
        for t in raw
        if t.get("status") == "approved" and t.get("validation")
    ]
    if not out:
        raise ValueError("検証用の論点がない")
    return out


def read_thresholds(path: Path, topics: Sequence[TopicDef]) -> dict[str, dict]:
    """主の分位点の行を論点ごとに返す。閾値がない論点があれば止める。"""
    rows = pq.read_table(path).to_pylist()
    out = {
        r["topic_id"]: r
        for r in rows
        if abs(float(r["quantile"]) - THRESHOLD_QUANTILE) < 1e-9
    }
    for t in topics:
        r = out.get(t.topic_id)
        if r is None or r["threshold"] is None:
            raise ValueError(f"{t.topic_id}: 閾値（分位点 {THRESHOLD_QUANTILE}）がない")
    return out


def keyword_flags(
    texts: Iterable[tuple[str, str]],
    index: dict[str, int],
    topics: Sequence[TopicDef],
) -> np.ndarray:
    """対象の発言×論点のキーワード一致。diet_index.topic_match の判定そのまま。"""
    out = np.zeros((len(index), len(topics)), dtype=bool)
    for sid, text in texts:
        i = index.get(sid)
        if i is None:
            continue
        norm = di.normalize(text)
        for j, t in enumerate(topics):
            out[i, j] = di.topic_match(norm, t.rule, normalized=True)
    return out


def read_similarity(
    path: Path, ids: Sequence[str], topics: Sequence[TopicDef]
) -> np.ndarray:
    """ids の並びに合わせた (発言, 論点) の類似度。ない発言は nan。"""
    t = pq.read_table(path, columns=["speech_id", *[x.topic_id for x in topics]])
    row = {s: i for i, s in enumerate(t.column("speech_id").to_pylist())}
    sel = np.array([row.get(s, -1) for s in ids])
    out = np.full((len(ids), len(topics)), np.nan, dtype=np.float32)
    ok = sel >= 0
    for j, x in enumerate(topics):
        col = t.column(x.topic_id).to_numpy(zero_copy_only=False).astype(np.float32)
        out[ok, j] = col[sel[ok]]
    return out


def read_meta(interim_dir: Path, want: set[str]) -> dict[str, dict[str, Any]]:
    t = pq.read_table(
        Path(interim_dir) / "speeches.parquet",
        columns=["speech_id", "meeting_date", "house", "meeting_name", "n_chars"],
    )
    return {r["speech_id"]: r for r in t.to_pylist() if r["speech_id"] in want}


def read_texts(interim_dir: Path, want: set[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for sid, text in di.iter_texts(interim_dir):
        if sid in want:
            out[sid] = text
    return out


def label_rows(
    items: list[dict[str, Any]],
    topics: Sequence[TopicDef],
    meta: dict[str, dict[str, Any]],
    texts: dict[str, str],
) -> list[dict[str, Any]]:
    names = {t.topic_id: t.name for t in topics}
    out = []
    for it in items:
        m = meta[it["speech_id"]]
        out.append(
            {
                "item_id": it["item_id"],
                "topic_id": it["topic_id"],
                "topic_name": names[it["topic_id"]],
                "speech_id": it["speech_id"],
                "text": texts[it["speech_id"]],
                "n_chars": m["n_chars"],
                "meeting_date": m["meeting_date"],
                "house": m["house"],
                "meeting_name": m["meeting_name"],
                "sample_set": it["sample_set"],
                "order": it["order"],
                "order_round2": it["order_round2"],
            }
        )
    return out


STRATA_FIELDS = (
    "topic_id",
    "stratum",
    "stratum_size",
    "threshold",
    "n_main_planned",
    "n_main",
    "n_reserve_planned",
    "n_reserve",
    "main_prob",
    "reserve_prob",
    "short",
)


def write_strata(path: Path, summary: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=STRATA_FIELDS)
        w.writeheader()
        for r in summary:
            w.writerow({k: "" if r[k] is None else r[k] for k in STRATA_FIELDS})


def existing_labels(labels_dir: Path) -> list[Path]:
    return sorted(Path(labels_dir).glob("labels_*.csv"))


def run_sample(
    interim_dir: Path,
    topics_path: Path,
    labels_dir: Path,
    out_dir: Path | None = None,
    seed: int = SEED,
    say: Callable[[str], None] = print,
) -> dict[str, Any]:
    interim_dir = Path(interim_dir)
    out_dir = Path(out_dir) if out_dir else interim_dir / ANNOTATION_SUBDIR
    found = existing_labels(labels_dir)
    if found:
        raise SystemExit(
            "ラベルがすでにある（"
            + "、".join(p.name for p in found)
            + "）ので、標本を作り直さない。"
        )
    topics = load_validation_topics(topics_path)
    emb = interim_dir / "embeddings"
    ids = sorted(pq.read_table(emb / "targets.parquet").column("speech_id").to_pylist())
    index = {s: i for i, s in enumerate(ids)}
    thr = read_thresholds(emb / "embedding_thresholds.parquet", topics)
    sims = read_similarity(emb / "speech_topic_similarity.parquet", ids, topics)
    say(f"対象の発言 {len(ids):,} 件。キーワードの一致を数える。")
    kw = keyword_flags(di.iter_texts(interim_dir), index, topics)
    for j, t in enumerate(topics):
        n = int(kw[:, j].sum())
        if n != thr[t.topic_id]["n_keyword"]:
            raise SystemExit(
                f"{t.topic_id}: キーワード一致 {n} 件が、埋め込みの表の"
                f" {thr[t.topic_id]['n_keyword']} 件と合わない。"
                "対象が違う可能性がある。"
            )
    inputs = [
        TopicInput(
            t.topic_id, kw[:, j], sims[:, j], float(thr[t.topic_id]["threshold"])
        )
        for j, t in enumerate(topics)
    ]
    items, summary = build_sample(ids, inputs, seed)
    items = assemble(items, seed)
    want = {it["speech_id"] for it in items}
    meta = read_meta(interim_dir, want)
    texts = read_texts(interim_dir, want)
    missing = want - meta.keys() | want - texts.keys()
    if missing:
        raise SystemExit(f"本文か会議の情報がない発言がある: {sorted(missing)[:3]}")
    rows = label_rows(items, topics, meta, texts)
    _write_parquet(key_table(items, [t.topic_id for t in topics]), out_dir / KEY_FILE)
    _write_parquet(items_table(rows), out_dir / ITEMS_FILE)
    write_strata(out_dir / STRATA_FILE, summary)
    chars = sorted(r["n_chars"] for r in rows if r["sample_set"] == "main")
    report = {
        "seed": seed,
        "n_targets": len(ids),
        "n_main": sum(it["sample_set"] == "main" for it in items),
        "n_reserve": sum(it["sample_set"] == "reserve" for it in items),
        "n_round2": sum(it["in_round2"] for it in items),
        "short_strata": [
            f"{r['topic_id']}/{r['stratum']}" for r in summary if r["short"]
        ],
        "main_n_chars_median": chars[len(chars) // 2] if chars else None,
        "main_n_chars_max": chars[-1] if chars else None,
        "main_over_10000": sum(c > 10000 for c in chars),
    }
    (out_dir / REPORT_FILE).write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return {"report": report, "summary": summary}


# ---------------------------------------------------------------- 論点の範囲


_TOPIC_HEADING = re.compile(r"^###\s+.*[（(]`([a-z0-9_]+)`[）)]\s*$")


def load_scopes(codebook: Path) -> dict[str, str]:
    """codebook.md の「論点ごとの範囲」から、論点 id ごとの範囲の1文を読む。"""
    scopes: dict[str, str] = {}
    current: str | None = None
    for line in Path(codebook).read_text(encoding="utf-8").splitlines():
        m = _TOPIC_HEADING.match(line)
        if m:
            current = m.group(1)
            continue
        if line.startswith("#"):
            current = None
        elif current and line.startswith("範囲は"):
            scopes[current] = line.strip()
            current = None
    return scopes


# ---------------------------------------------------------------- 表示


def char_width(ch: str) -> int:
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def wrap_text(text: str, width: int) -> list[str]:
    """表示幅（全角を2）で折り返す。元の改行は残し、空行は1行にまとめる。"""
    lines: list[str] = []
    blank = False
    for para in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if not para.strip():
            if not blank and lines:
                lines.append("")
            blank = True
            continue
        blank = False
        cur, w = "", 0
        for ch in para:
            cw = char_width(ch)
            if w + cw > width:
                lines.append(cur)
                cur, w = "", 0
            cur += ch
            w += cw
        lines.append(cur)
    return lines


def show_body(
    text: str,
    *,
    width: int,
    page_lines: int,
    ask: Callable[[str], str],
    say: Callable[[str], None],
) -> None:
    """本文を折り返して出す。長いときは区切り、Enter で続き、a で残りを全部出す。"""
    lines = wrap_text(text, width)
    i = 0
    while i < len(lines):
        for line in lines[i : i + page_lines]:
            say(line)
        i += page_lines
        if i < len(lines):
            left = len(lines) - i
            while True:
                ans = ask(f"-- 続き（残り {left} 行）Enter で続き、a で残りを全部 > ")
                ans = ans.strip().lower()
                if ans in ("", "a"):
                    break
                say("ここでは Enter か a だけ。判定は本文を読み終えてから入れる。")
            if ans == "a":
                for line in lines[i:]:
                    say(line)
                return


# ---------------------------------------------------------------- ラベルの保存


def read_labels(path: Path) -> dict[tuple[str, int], dict[str, str]]:
    path = Path(path)
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != LABEL_FIELDS:
            raise ValueError(f"{path}: 列が想定と違う: {reader.fieldnames}")
        return {(r["item_id"], int(r["round"])): r for r in reader}


def write_labels(path: Path, labels: dict[tuple[str, int], dict[str, str]]) -> None:
    """全体を一時ファイルに書いてから置き換える。途中で止まっても壊れない。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
        w.writeheader()
        for key in sorted(labels, key=lambda k: (k[1], labels[k]["labeled_at"], k[0])):
            w.writerow({k: labels[key][k] for k in LABEL_FIELDS})
    os.replace(tmp, path)


def labels_path(labels_dir: Path, labeler: str) -> Path:
    return Path(labels_dir) / f"labels_{labeler}.csv"


def read_items(path: Path) -> list[dict[str, Any]]:
    return pq.read_table(path).to_pylist()


def select_items(
    items: list[dict[str, Any]], set_name: str, round_no: int
) -> list[dict[str, Any]]:
    """その組で判定する項目を、提示の順に返す。2回目は本標本から選んだ50件。"""
    if round_no == 2:
        if set_name != "main":
            raise ValueError("2回目の判定は本標本だけ")
        sel = [r for r in items if r["order_round2"] is not None]
        return sorted(sel, key=lambda r: r["order_round2"])
    sel = [r for r in items if r["sample_set"] == set_name]
    return sorted(sel, key=lambda r: r["order"])


def parse_answer(raw: str) -> tuple[str, bool] | None:
    """「2」「1?」のような入力を (値, 迷った印) にする。全角も受け付ける。"""
    s = unicodedata.normalize("NFKC", raw).strip()
    unsure = s.endswith("?")
    if unsure:
        s = s[:-1].strip()
    if s in LABELS:
        return s, unsure
    return None


def run_label(
    items: list[dict[str, Any]],
    path: Path,
    scopes: dict[str, str],
    *,
    round_no: int = 1,
    ask: Callable[[str], str] = input,
    say: Callable[[str], None] = print,
    now: Callable[[], datetime] = lambda: datetime.now().astimezone(),
    width: int = 76,
    page_lines: int = 30,
) -> dict[str, int]:
    """1件ずつ表示して判定を受け、1件ごとに保存する。

    戻り値は {'saved': この実行で保存した件数, 'done': 済みの件数, 'total': 全体}。
    """
    labels = read_labels(path)
    total = len(items)
    pos = {it["item_id"]: n for n, it in enumerate(items, 1)}
    by_id = {it["item_id"]: it for it in items}

    def done() -> int:
        return sum((it["item_id"], round_no) in labels for it in items)

    queue = [it["item_id"] for it in items if (it["item_id"], round_no) not in labels]
    deferred: list[str] = []
    history: list[str] = []
    saved = 0
    if not queue:
        say("この組はすべて済んでいる。")
        return {"saved": 0, "done": done(), "total": total}
    say(f"残り {len(queue)} 件。2 1 0 で判定、迷ったら 2? のように ? をつける。")
    say("b: 1つ前に戻る  s: あとまわし  r: 本文をもう一度  q: やめる")
    current: str | None = None
    while True:
        if current is None:
            if not queue and deferred:
                queue, deferred = deferred, []
                say("\nあとまわしにした件をもう一度出す。")
            if not queue:
                break
            current = queue.pop(0)
        it = by_id[current]
        scope = scopes.get(it["topic_id"])
        if scope is None:
            raise ValueError(f"{it['topic_id']}: 論点の範囲が基準の文書にない")
        say("\n" + "=" * width)
        say(f"[{pos[current]}/{total}]  済み {done()} 件  論点: {it['topic_name']}")
        for line in wrap_text("範囲: " + scope.removeprefix("範囲は、"), width):
            say(line)
        say(
            f"会議: {it['house']} {it['meeting_name']} {it['meeting_date']}"
            f"  {it['n_chars']:,} 字"
        )
        prev = labels.get((current, round_no))
        if prev:
            say(
                f"（この回の今の判定: {prev['label']}"
                f"{'?' if prev['unsure'] == '1' else ''}）"
            )
        say("-" * width)
        show_body(it["text"], width=width, page_lines=page_lines, ask=ask, say=say)
        say("-" * width)
        while True:
            try:
                raw = ask("判定 (2/1/0, 迷い=?, b/s/r/q) > ")
            except (EOFError, KeyboardInterrupt):
                raw = "q"
            cmd = raw.strip().lower()
            if cmd == "q":
                say(f"\nやめた。この実行で {saved} 件保存した。")
                say("同じコマンドで続きから再開できる。")
                return {"saved": saved, "done": done(), "total": total}
            if cmd == "r":
                show_body(
                    it["text"], width=width, page_lines=page_lines, ask=ask, say=say
                )
                continue
            if cmd == "b":
                if not history:
                    say("戻れる件がない。")
                    continue
                back = history.pop()
                if back in deferred:
                    deferred.remove(back)
                queue.insert(0, current)
                current = back
                break
            if cmd == "s":
                if (current, round_no) not in labels:
                    deferred.append(current)
                history.append(current)
                current = None
                break
            parsed = parse_answer(raw)
            if parsed is None:
                say("2、1、0 のどれか（迷ったら 2? のように ?）、または b s r q。")
                continue
            label, unsure = parsed
            reason = ""
            if unsure:
                try:
                    reason = ask("迷った理由を1行で > ").strip()
                except (EOFError, KeyboardInterrupt):
                    reason = ""
            labels[(current, round_no)] = {
                "item_id": current,
                "label": label,
                "unsure": "1" if unsure else "0",
                "reason": reason,
                "labeled_at": now().isoformat(timespec="seconds"),
                "round": str(round_no),
            }
            write_labels(path, labels)
            saved += 1
            history.append(current)
            current = None
            break
    say(f"\n全部済んだ。この実行で {saved} 件保存した。")
    return {"saved": saved, "done": done(), "total": total}


def status_lines(
    items: list[dict[str, Any]], labels: dict[tuple[str, int], dict[str, str]]
) -> list[str]:
    """済みの件数、0/1/2 の数、迷った件数。層や論点ごとの集計は出さない。"""
    out = []
    for set_name, round_no in (("main", 1), ("reserve", 1), ("main", 2)):
        sel = select_items(items, set_name, round_no)
        if not sel:
            continue
        got = [
            labels[(it["item_id"], round_no)]
            for it in sel
            if (it["item_id"], round_no) in labels
        ]
        c = Counter(r["label"] for r in got)
        label = {"main": "本標本", "reserve": "予備"}[set_name]
        out.append(
            f"{label} {round_no}回目: 済み {len(got)}/{len(sel)} 件"
            f"（2: {c['2']}、1: {c['1']}、0: {c['0']}）"
            f"、迷った {sum(r['unsure'] == '1' for r in got)} 件"
        )
    known = {(it["item_id"], r) for it in items for r in (1, 2)}
    stray = [k for k in labels if k not in known]
    if stray:
        out.append(f"注意: 項目の表にない判定が {len(stray)} 件ある")
    return out


# ---------------------------------------------------------------- コマンド


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m kokkai_agenda.annotate")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--interim-dir", type=Path, default=DEFAULT_INTERIM)
        sp.add_argument("--labels-dir", type=Path, default=DEFAULT_LABELS_DIR)

    s = sub.add_parser("sample", help="標本を抜き、鍵の表とラベルづけ用の表を作る")
    common(s)
    s.add_argument("--topics", type=Path, default=DEFAULT_TOPICS)
    s.add_argument("--seed", type=int, default=SEED)

    lb = sub.add_parser("label", help="端末でラベルをつける")
    common(lb)
    lb.add_argument("--labeler", default="a")
    lb.add_argument("--set", dest="set_name", choices=SETS, default="main")
    lb.add_argument("--round", dest="round_no", type=int, choices=(1, 2), default=1)
    lb.add_argument("--codebook", type=Path, default=DEFAULT_CODEBOOK)
    lb.add_argument("--page-lines", type=int, default=30)
    lb.add_argument("--width", type=int, default=0, help="0 なら端末の幅")

    st = sub.add_parser("status", help="済みの件数と判定の内訳")
    common(st)
    st.add_argument("--labeler", default="a")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    if not sys.stdin.isatty() and hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    ann = Path(args.interim_dir) / ANNOTATION_SUBDIR
    if args.cmd == "sample":
        res = run_sample(args.interim_dir, args.topics, args.labels_dir, seed=args.seed)
        for r in res["summary"]:
            print(
                f"{r['topic_id']:<16}{r['stratum']}  層 {r['stratum_size']:>7,}"
                f"  本標本 {r['n_main']:>2}/{r['n_main_planned']:<2}"
                f"  予備 {r['n_reserve']}/{r['n_reserve_planned']}"
                + ("  不足" if r["short"] else "")
            )
        print(json.dumps(res["report"], ensure_ascii=False, indent=1))
        return 0
    items_path = ann / ITEMS_FILE
    if not items_path.is_file():
        print(
            f"ラベルづけ用の表がない: {items_path}（先に sample を実行する）",
            file=sys.stderr,
        )
        return 2
    items = read_items(items_path)
    path = labels_path(args.labels_dir, args.labeler)
    if args.cmd == "status":
        print(f"ラベルをつける人: {args.labeler}（{path}）")
        for line in status_lines(items, read_labels(path)):
            print(line)
        return 0
    sel = select_items(items, args.set_name, args.round_no)
    labels = read_labels(path)
    if args.round_no == 2:
        lack = [it for it in sel if (it["item_id"], 1) not in labels]
        if lack:
            print(
                f"1回目が済んでいない件が {len(lack)} 件ある。2回目はそのあとにする。",
                file=sys.stderr,
            )
            return 2
        last = max(labels[(it["item_id"], 1)]["labeled_at"] for it in sel)
        gap = datetime.now().astimezone() - datetime.fromisoformat(last)
        if gap.days < 3:
            print(
                f"注意: 1回目の最後の判定から {gap.days} 日しかたっていない"
                "（設計では数日あける）。"
            )
            if input("このまま続けるなら y > ").strip().lower() != "y":
                return 0
    scopes = load_scopes(args.codebook)
    width = args.width or max(40, shutil.get_terminal_size((80, 24)).columns - 4)
    run_label(
        sel,
        path,
        scopes,
        round_no=args.round_no,
        width=width,
        page_lines=args.page_lines,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
