"""文埋め込みによる国会側の副指標を作る。

主指標はキーワードの一致（diet_index.py）で、埋め込みは副指標である。
用途は、主指標との一致の確認、言い換えの発見、検証標本の層づくりの3つ
（docs/design.md 6.1節）。決め方の理由は docs/embedding.md、表の形式は
docs/data_format.md にある。

    python -m kokkai_agenda.embedding compare    --interim-dir I
    python -m kokkai_agenda.embedding embed      --interim-dir I
    python -m kokkai_agenda.embedding similarity --interim-dir I

embed は発言を shard_size 件ずつに分けて保存し、止まっても続きから計算する。
重い依存（torch など）は uv の embed グループにあり、モデルを使うときだけ読み込む。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import re
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from kokkai_agenda import diet_index as di
from kokkai_agenda import preprocess_speech as ps

DEFAULT_CONFIG = Path("config/embedding.yaml")
DEFAULT_TOPICS = Path("config/topics.yaml")
OUT_SUBDIR = "embeddings"
MANIFEST_FILE = "manifest.json"
TARGETS_FILE = "targets.parquet"
SHARD_DIR = "shards"
LOG_FILE = "run.log"
SIMILARITY_FILE = "speech_topic_similarity.parquet"
MATCHES_FILE = "embedding_matches.parquet"
THRESHOLDS_FILE = "embedding_thresholds.parquet"
REPORT_FILE = "embedding_report.json"
COMPARISON_FILE = "model_comparison.json"

log = logging.getLogger("kokkai_agenda.embedding")

CHUNK_SCHEMA = pa.schema(
    [
        ("speech_id", pa.string()),
        ("chunk_index", pa.int32()),
        ("char_start", pa.int32()),
        ("char_end", pa.int32()),
        ("n_tokens", pa.int32()),
        ("row", pa.int32()),
    ]
)
TARGET_SCHEMA = pa.schema([("speech_id", pa.string()), ("shard", pa.int32())])
MATCH_SCHEMA = pa.schema(
    [
        ("topic_id", pa.string()),
        ("speech_id", pa.string()),
        ("similarity", pa.float32()),
        ("keyword_match", pa.bool_()),
        ("above_threshold", pa.bool_()),
    ]
)
THRESHOLD_SCHEMA = pa.schema(
    [
        ("topic_id", pa.string()),
        ("validation", pa.bool_()),
        ("n_targets", pa.int32()),
        ("n_keyword", pa.int32()),
        ("quantile", pa.float64()),
        ("threshold", pa.float32()),
        ("n_above", pa.int32()),
        ("n_both", pa.int32()),
        ("n_keyword_only", pa.int32()),
        ("n_embedding_only", pa.int32()),
        ("auc_keyword", pa.float64()),
    ]
)


# ---------------------------------------------------------------- 設定と論点


def load_config(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    names = [c["name"] for c in cfg["candidates"]]
    if cfg["model"] not in names:
        raise ValueError(f"model {cfg['model']} が candidates にない")
    return cfg


def candidate(cfg: dict[str, Any], name: str | None = None) -> dict[str, Any]:
    name = name or cfg["model"]
    for c in cfg["candidates"]:
        if c["name"] == name:
            return c
    raise KeyError(name)


@dataclass(frozen=True)
class Topic:
    topic_id: str
    name: str
    keywords: tuple[str, ...]
    validation: bool
    rule: di.TopicRule


def load_topics(path: Path) -> list[Topic]:
    """status が approved の論点を、設定ファイルの順に返す。"""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    rules = {r.topic_id: r for r in di.load_topic_rules(path)}
    return [
        Topic(
            t["id"],
            t["name"],
            rules[t["id"]].keywords,
            bool(t.get("validation")),
            rules[t["id"]],
        )
        for t in raw
        if t.get("status") == "approved"
    ]


def topic_text(topic: Topic) -> str:
    """論点を表す問いの文。論点名と、国会側のキーワードを並べる。"""
    others = [k for k in topic.keywords if k != topic.name]
    if not others:
        return topic.name
    return f"{topic.name}（{'、'.join(others)}）"


# ---------------------------------------------------------------- 断片への分け方

# 文の終わり。句点、疑問符、感嘆符の並び、または改行。
_SENT_END = re.compile(r"[。？！?!]+|\r\n|\n|\r")


def body_start(text: str) -> int:
    """冒頭の呼称（「○委員長（氏名君）　」）の次の位置。呼称がなければ0。"""
    m = ps._HEADER.match(text)
    return m.end() if m else 0


def _trim(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def split_sentences(text: str, start: int = 0) -> list[tuple[int, int]]:
    """start から後ろを文に分け、前後の空白を除いた位置の組を返す。"""
    spans = []
    pos = start
    for m in _SENT_END.finditer(text, start):
        spans.append(_trim(text, pos, m.end()))
        pos = m.end()
    spans.append(_trim(text, pos, len(text)))
    return [(s, e) for s, e in spans if e > s]


def split_chunks(text: str, max_chars: int) -> list[tuple[int, int]]:
    """発言の本文を max_chars 字以内の断片に分け、本文の中の位置の組を返す。

    冒頭の呼称は除く。文の切れ目で分け、1文が max_chars を超えるときだけ
    文の途中で等分する。断片の数が最小になる個数 k を決め、各断片が
    おおむね全体の 1/k になるよう詰める。最後に短い断片が残るのを避けるため。
    """
    if max_chars < 1:
        raise ValueError("max_chars は1以上")
    pieces: list[tuple[int, int]] = []
    for s, e in split_sentences(text, body_start(text)):
        n = e - s
        if n <= max_chars:
            pieces.append((s, e))
            continue
        k = math.ceil(n / max_chars)
        cuts = [s + (n * i) // k for i in range(k + 1)]
        pieces.extend(zip(cuts[:-1], cuts[1:], strict=True))
    if not pieces:
        return []
    total = pieces[-1][1] - pieces[0][0]
    target = total / math.ceil(total / max_chars)
    chunks: list[tuple[int, int]] = []
    cur_s, cur_e = pieces[0]
    for s, e in pieces[1:]:
        if e - cur_s > max_chars or cur_e - cur_s >= target:
            chunks.append((cur_s, cur_e))
            cur_s = s
        cur_e = e
    chunks.append((cur_s, cur_e))
    return chunks


# ---------------------------------------------------------------- 発言の類似度


def speech_max(chunk_scores: np.ndarray, n_chunks: Sequence[int]) -> np.ndarray:
    """断片×論点の類似度から、発言×論点の類似度（断片の最大値）を作る。

    断片は発言の順に並んでいる前提。断片が0個の発言は NaN（欠測）にする。
    """
    counts = np.asarray(n_chunks, dtype=np.int64)
    if counts.sum() != chunk_scores.shape[0]:
        raise ValueError("断片の数が合わない")
    out = np.full((len(counts), chunk_scores.shape[1]), np.nan, dtype=np.float32)
    has = counts > 0
    if has.any():
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])[has]
        out[has] = np.maximum.reduceat(chunk_scores, starts, axis=0)
    return out


# ---------------------------------------------------------------- 埋め込み関数


class Encoder(Protocol):
    name: str
    revision: str
    dim: int

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...

    def count_tokens(self, texts: Sequence[str]) -> list[int]: ...


class SentenceTransformerEncoder:
    """Hugging Face Hub のモデルを、リビジョンを固定して CPU で使う。"""

    def __init__(self, spec: dict[str, Any], batch_size: int) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        torch.manual_seed(0)
        self.name = spec["name"]
        self.revision = spec["revision"]
        self.query_prefix = spec["query_prefix"]
        self.document_prefix = spec["document_prefix"]
        self.batch_size = batch_size
        self.model = SentenceTransformer(
            self.name, revision=self.revision, device="cpu"
        )
        self.model.max_seq_length = spec["max_seq_length"]
        self.dim = int(self.model.encode(["a"]).shape[1])

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self.document_prefix + t for t in texts])

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode([self.query_prefix + t for t in texts])

    def count_tokens(self, texts: Sequence[str]) -> list[int]:
        """前置きの文字列と特別なトークンを含めたトークン数（切り詰める前）。"""
        if not texts:
            return []
        enc = self.model.tokenizer(
            [self.document_prefix + t for t in texts], add_special_tokens=True
        )
        return [len(ids) for ids in enc["input_ids"]]


def encode_sorted(encoder: Encoder, texts: Sequence[str]) -> np.ndarray:
    """長さの順に並べ替えて埋め込み、元の順に戻す。詰め物を減らすため。"""
    order = sorted(range(len(texts)), key=lambda i: (-len(texts[i]), i))
    vecs = encoder.encode_documents([texts[i] for i in order])
    out = np.empty_like(vecs)
    out[order] = vecs
    return out


# ---------------------------------------------------------------- 対象の発言


def target_meta(
    interim_dir: Path, start: date, end: date
) -> dict[str, tuple[date, int]]:
    """対象の発言IDから（開催日、文字数）への対応。"""
    t = pq.read_table(
        Path(interim_dir) / ps.SPEECHES_FILE,
        columns=["speech_id", "meeting_date", "n_chars", "excluded", "in_fulltext"],
    )
    out = {}
    for sid, d, n, ex, ft in zip(
        *(t.column(c).to_pylist() for c in t.column_names), strict=True
    ):
        if ft and not ex and start <= d <= end:
            out[sid] = (d, n)
    return out


def ordered_targets(interim_dir: Path, targets: Iterable[str]) -> list[str]:
    """対象の発言IDを、本文の表に現れる順に並べる。本文のない対象は含めない。"""
    want = set(targets)
    pf = pq.ParquetFile(Path(interim_dir) / ps.TEXT_FILE)
    out = []
    for batch in pf.iter_batches(batch_size=50_000, columns=["speech_id"]):
        out.extend(s for s in batch.column("speech_id").to_pylist() if s in want)
    return out


def iter_target_texts(interim_dir: Path, want: set[str]) -> Iterator[tuple[str, str]]:
    for sid, text in di.iter_texts(interim_dir):
        if sid in want:
            yield sid, text


def ids_digest(ids: Sequence[str]) -> str:
    h = hashlib.sha256()
    for s in ids:
        h.update(s.encode("utf-8") + b"\n")
    return h.hexdigest()


# ---------------------------------------------------------------- 埋め込みの保存


def shard_paths(out_dir: Path, k: int) -> tuple[Path, Path]:
    base = Path(out_dir) / SHARD_DIR / f"shard_{k:05d}"
    return base.with_suffix(".npy"), base.with_suffix(".parquet")


def shard_done(out_dir: Path, k: int) -> bool:
    npy, idx = shard_paths(out_dir, k)
    return npy.exists() and idx.exists()


def _write_parquet(table: pa.Table, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def write_shard(
    out_dir: Path,
    k: int,
    rows: list[tuple[str, int, int, int, int]],
    vecs: np.ndarray,
) -> None:
    """断片の埋め込みと索引を書く。索引を最後に書き、その有無で完了とみなす。"""
    npy, idx = shard_paths(out_dir, k)
    npy.parent.mkdir(parents=True, exist_ok=True)
    tmp = npy.with_name(npy.stem + ".tmp.npy")
    np.save(tmp, vecs.astype(np.float16))
    os.replace(tmp, npy)
    cols = list(zip(*rows, strict=True)) if rows else [[]] * 5
    table = pa.table(
        {
            "speech_id": pa.array(cols[0], pa.string()),
            "chunk_index": pa.array(cols[1], pa.int32()),
            "char_start": pa.array(cols[2], pa.int32()),
            "char_end": pa.array(cols[3], pa.int32()),
            "n_tokens": pa.array(cols[4], pa.int32()),
            "row": pa.array(range(len(rows)), pa.int32()),
        },
        CHUNK_SCHEMA,
    )
    _write_parquet(table, idx)


def embed_shard(
    encoder: Encoder,
    speeches: Sequence[tuple[str, str]],
    max_chars: int,
) -> tuple[list[tuple[str, int, int, int, int]], np.ndarray]:
    rows: list[tuple[str, int, int, int, int]] = []
    texts: list[str] = []
    for sid, text in speeches:
        for i, (s, e) in enumerate(split_chunks(text, max_chars)):
            rows.append((sid, i, s, e, 0))
            texts.append(text[s:e])
    tokens = encoder.count_tokens(texts)
    rows = [(r[0], r[1], r[2], r[3], n) for r, n in zip(rows, tokens, strict=True)]
    vecs = encode_sorted(encoder, texts)
    return rows, vecs


def manifest_for(
    cfg: dict[str, Any], encoder: Encoder, ids: Sequence[str]
) -> dict[str, Any]:
    spec = candidate(cfg, encoder.name)
    return {
        "model": encoder.name,
        "revision": encoder.revision,
        "dim": encoder.dim,
        "query_prefix": spec["query_prefix"],
        "document_prefix": spec["document_prefix"],
        "max_seq_length": spec["max_seq_length"],
        "max_chars": cfg["chunk"]["max_chars"],
        "shard_size": cfg["shard_size"],
        "period": [str(cfg["period"]["start"]), str(cfg["period"]["end"])],
        "n_targets": len(ids),
        "targets_sha256": ids_digest(ids),
        "dtype": "float16",
        "normalized": True,
    }


def run_embed(
    interim_dir: Path,
    out_dir: Path,
    cfg: dict[str, Any],
    encoder: Encoder,
    *,
    max_shards: int | None = None,
    log_fn: Callable[[str], None] = lambda msg: None,
) -> dict[str, Any]:
    """対象の発言を埋め込み、shard ごとに保存する。済んだ shard は飛ばす。

    max_shards を与えると、新しく計算する shard をその数で止める（速度の計測用）。
    """
    began = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start, end = cfg["period"]["start"], cfg["period"]["end"]
    ids = ordered_targets(interim_dir, target_meta(interim_dir, start, end))
    size = int(cfg["shard_size"])
    manifest = manifest_for(cfg, encoder, ids)
    mpath = out_dir / MANIFEST_FILE
    if mpath.exists():
        old = json.loads(mpath.read_text(encoding="utf-8"))
        if old != manifest:
            diff = sorted(k for k in manifest if old.get(k) != manifest[k])
            raise RuntimeError(
                f"{mpath} と設定または入力が違う（{', '.join(diff)}）。"
                "別の出力先を使うか、古い出力を移す"
            )
    else:
        mpath.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    shard_of = {sid: i // size for i, sid in enumerate(ids)}
    _write_parquet(
        pa.table(
            {"speech_id": ids, "shard": [shard_of[s] for s in ids]}, TARGET_SCHEMA
        ),
        out_dir / TARGETS_FILE,
    )
    n_shards = math.ceil(len(ids) / size)
    todo = {k for k in range(n_shards) if not shard_done(out_dir, k)}
    if max_shards is not None:
        todo = set(sorted(todo)[:max_shards])
    log_fn(f"対象 {len(ids):,} 件、shard {n_shards} 個のうち計算するのは {len(todo)}")
    stats = {"shards_computed": 0, "speeches": 0, "chunks": 0, "chars": 0}
    want = {s for s in ids if shard_of[s] in todo}
    buf: dict[int, list[tuple[str, str]]] = {}
    for sid, text in iter_target_texts(interim_dir, want):
        k = shard_of[sid]
        buf.setdefault(k, []).append((sid, text))
        expected = min(size, len(ids) - k * size)
        if len(buf[k]) < expected:
            continue
        t0 = time.monotonic()
        rows, vecs = embed_shard(encoder, buf.pop(k), cfg["chunk"]["max_chars"])
        write_shard(out_dir, k, rows, vecs)
        n_chars = sum(r[3] - r[2] for r in rows)
        stats["shards_computed"] += 1
        stats["speeches"] += expected
        stats["chunks"] += len(rows)
        stats["chars"] += n_chars
        sec = time.monotonic() - t0
        log_fn(
            f"shard {k} 完了 発言 {expected} 断片 {len(rows)} "
            f"{sec:.1f}秒 {n_chars / max(sec, 1e-9):,.0f}字/秒 "
            f"残り {len(todo) - stats['shards_computed']}"
        )
    if buf:
        raise RuntimeError(f"本文の足りない shard がある: {sorted(buf)}")
    done = sum(shard_done(out_dir, k) for k in range(n_shards))
    stats.update(
        {
            "n_targets": len(ids),
            "n_shards": n_shards,
            "shards_done": done,
            "complete": done == n_shards,
            "elapsed_seconds": round(time.monotonic() - began, 1),
        }
    )
    return stats


def read_shards(out_dir: Path) -> Iterator[tuple[pa.Table, np.ndarray]]:
    m = json.loads((Path(out_dir) / MANIFEST_FILE).read_text(encoding="utf-8"))
    n_shards = math.ceil(m["n_targets"] / m["shard_size"])
    for k in range(n_shards):
        if not shard_done(out_dir, k):
            raise FileNotFoundError(f"shard {k} がまだない。embed を先に終える")
        npy, idx = shard_paths(out_dir, k)
        yield pq.read_table(idx), np.load(npy)


# ---------------------------------------------------------------- 類似度と閾値


def auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    """正例の値が負例より大きい確率（同順位は1/2）。どちらかが空なら None。"""
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), dtype=np.float64)
    ranks[order] = np.arange(1, len(allv) + 1)
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    r = ranks[: len(pos)].sum()
    return float((r - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def keyword_threshold(
    sims_keyword: np.ndarray, quantile: float, min_n: int
) -> float | None:
    """キーワードに一致した発言の類似度の分位点。件数が min_n 未満なら None。"""
    v = sims_keyword[~np.isnan(sims_keyword)]
    if len(v) < min_n:
        return None
    # 類似度と同じ float32 に丸め、表に書いた値と比べても判定が変わらないようにする。
    return float(np.float32(np.quantile(v.astype(np.float64), quantile)))


def keyword_matrix(
    texts: Iterable[tuple[str, str]], index: dict[str, int], topics: list[Topic]
) -> np.ndarray:
    """発言×論点のキーワード一致（diet_index と同じ判定）。

    全角と半角をそろえる正規化は、発言ごとに1回だけかける。
    """
    out = np.zeros((len(index), len(topics)), dtype=bool)
    for sid, text in texts:
        i = index.get(sid)
        if i is None:
            continue
        norm = di.normalize(text)
        for j, t in enumerate(topics):
            out[i, j] = di.topic_match(norm, t.rule, normalized=True)
    return out


def overlap_counts(
    sims: np.ndarray, kw: np.ndarray, thr: float | None
) -> dict[str, int]:
    if thr is None:
        above = np.zeros(len(sims), dtype=bool)
    else:
        above = ~np.isnan(sims) & (sims >= thr)
    return {
        "n_above": int(above.sum()),
        "n_both": int((above & kw).sum()),
        "n_keyword_only": int((~above & kw).sum()),
        "n_embedding_only": int((above & ~kw).sum()),
    }


def run_similarity(
    interim_dir: Path,
    out_dir: Path,
    cfg: dict[str, Any],
    topics: list[Topic],
    encoder: Encoder,
    *,
    log_fn: Callable[[str], None] = lambda msg: None,
) -> dict[str, Any]:
    """発言×論点の類似度、閾値、キーワード一致との重なりを書く。"""
    began = time.monotonic()
    out_dir = Path(out_dir)
    manifest = json.loads((out_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    if (manifest["model"], manifest["revision"]) != (encoder.name, encoder.revision):
        raise RuntimeError("保存した埋め込みと別のモデルで問いを埋め込もうとしている")
    queries = encoder.encode_queries([topic_text(t) for t in topics])
    ids: list[str] = []
    n_chunks: list[int] = []
    parts: list[np.ndarray] = []
    order_ids = pq.read_table(out_dir / TARGETS_FILE).column("speech_id").to_pylist()
    for idx, vecs in read_shards(out_dir):
        sid_col = idx.column("speech_id").to_pylist()
        scores = vecs.astype(np.float32) @ queries.T
        counts: dict[str, int] = {}
        for s in sid_col:
            counts[s] = counts.get(s, 0) + 1
        start = len(ids)
        shard_ids = order_ids[start : start + _shard_len(manifest, len(parts))]
        n = [counts.get(s, 0) for s in shard_ids]
        expanded = [s for s, c in zip(shard_ids, n, strict=True) for _ in range(c)]
        if sid_col != expanded:
            raise RuntimeError("shard の断片の並びが対象の並びと合わない")
        parts.append(speech_max(scores, n))
        ids.extend(shard_ids)
        n_chunks.extend(n)
    if ids != order_ids:
        raise RuntimeError("shard の発言が対象の一覧と合わない")
    sims = np.concatenate(parts) if parts else np.zeros((0, len(topics)), np.float32)
    log_fn(f"類似度を計算した（{len(ids):,} 発言 × {len(topics)} 論点）")

    order = sorted(range(len(ids)), key=ids.__getitem__)
    ids = [ids[i] for i in order]
    sims = sims[order]
    n_chunks = [n_chunks[i] for i in order]
    index = {s: i for i, s in enumerate(ids)}
    kw = keyword_matrix(iter_target_texts(interim_dir, set(ids)), index, topics)
    log_fn("キーワードの一致を数えた")

    cols: dict[str, Any] = {
        "speech_id": pa.array(ids, pa.string()),
        "n_chunks": pa.array(n_chunks, pa.int32()),
    }
    for j, t in enumerate(topics):
        col = sims[:, j]
        cols[t.topic_id] = pa.array(col, pa.float32(), mask=np.isnan(col))
    _write_parquet(pa.table(cols), out_dir / SIMILARITY_FILE)

    th_cfg = cfg["threshold"]
    q_main = float(th_cfg["quantile"])
    min_n = int(th_cfg["min_keyword_matches"])
    rows = []
    sensitivity: dict[str, dict[str, int]] = {}
    match_rows: list[tuple[str, str, float, bool, bool]] = []
    for j, t in enumerate(topics):
        s, k = sims[:, j], kw[:, j]
        thr = keyword_threshold(s[k], q_main, min_n)
        c = overlap_counts(s, k, thr)
        rows.append(
            {
                "topic_id": t.topic_id,
                "validation": t.validation,
                "n_targets": int((~np.isnan(s)).sum()),
                "n_keyword": int(k.sum()),
                "quantile": q_main,
                "threshold": thr,
                "auc_keyword": auc(s[k], s[~k]),
                **c,
            }
        )
        for q in th_cfg.get("sensitivity_quantiles") or []:
            cq = overlap_counts(s, k, keyword_threshold(s[k], float(q), min_n))
            tot = sensitivity.setdefault(str(q), dict.fromkeys(cq, 0))
            for key, v in cq.items():
                tot[key] += v
        above = (~np.isnan(s) & (s >= thr)) if thr is not None else np.zeros_like(k)
        for i in np.flatnonzero(above | k):
            match_rows.append(
                (t.topic_id, ids[i], float(s[i]), bool(k[i]), bool(above[i]))
            )
    match_rows.sort(key=lambda r: (r[0], r[1]))
    _write_parquet(
        pa.table(
            {
                f.name: pa.array([r[i] for r in match_rows], f.type)
                for i, f in enumerate(MATCH_SCHEMA)
            },
            MATCH_SCHEMA,
        ),
        out_dir / MATCHES_FILE,
    )
    rows.sort(key=lambda r: r["topic_id"])
    _write_parquet(
        pa.table(
            {
                f.name: pa.array([r[f.name] for r in rows], f.type)
                for f in THRESHOLD_SCHEMA
            },
            THRESHOLD_SCHEMA,
        ),
        out_dir / THRESHOLDS_FILE,
    )
    totals = {
        key: sum(r[key] for r in rows)
        for key in (
            "n_keyword",
            "n_above",
            "n_both",
            "n_keyword_only",
            "n_embedding_only",
        )
    }
    aucs = [r["auc_keyword"] for r in rows if r["auc_keyword"] is not None]
    thresholds = [r["threshold"] for r in rows if r["threshold"] is not None]
    report = {
        "model": encoder.name,
        "revision": encoder.revision,
        "speeches": len(ids),
        "speeches_without_chunk": int(sum(1 for n in n_chunks if n == 0)),
        "chunks": int(sum(n_chunks)),
        "topics": len(topics),
        "topics_without_threshold": [
            r["topic_id"] for r in rows if r["threshold"] is None
        ],
        "quantile": q_main,
        "threshold_min": min(thresholds) if thresholds else None,
        "threshold_median": float(np.median(thresholds)) if thresholds else None,
        "threshold_max": max(thresholds) if thresholds else None,
        "totals": totals,
        "totals_sensitivity": sensitivity,
        "auc_keyword_median": float(np.median(aucs)) if aucs else None,
        "auc_keyword_min": min(aucs) if aucs else None,
        "elapsed_seconds": round(time.monotonic() - began, 1),
    }
    (out_dir / REPORT_FILE).write_text(
        json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def _shard_len(manifest: dict[str, Any], k: int) -> int:
    size = manifest["shard_size"]
    return min(size, manifest["n_targets"] - k * size)


# ---------------------------------------------------------------- モデルの比較


def mask_keywords(text: str, keywords: Iterable[str], mask: str) -> str:
    """キーワードを伏せ字に置き換える。長い語から置き換える。"""
    for k in sorted(set(keywords), key=lambda w: (-len(w), w)):
        text = text.replace(k, mask)
    return text


@dataclass
class ComparisonSample:
    positives: dict[str, list[str]]  # 論点 → キーワードに一致した発言ID
    negatives: list[str]  # 対象から無作為に選んだ発言ID
    keyword_hits: dict[str, set[str]]  # 標本の発言ごとの、一致した論点


def draw_sample(
    texts: Iterable[tuple[str, str]],
    ids: Sequence[str],
    topics: list[Topic],
    *,
    seed: int,
    positives_per_topic: int,
    negatives: int,
) -> ComparisonSample:
    """検証用でない論点について、比較の標本を選ぶ。乱数の種で結果が決まる。"""
    use = [t for t in topics if not t.validation]
    matched: dict[str, list[str]] = {t.topic_id: [] for t in use}
    hits: dict[str, set[str]] = {}
    for sid, text in texts:
        for t in use:
            if di.topic_match(text, t.rule):
                matched[t.topic_id].append(sid)
                hits.setdefault(sid, set()).add(t.topic_id)
    rng = random.Random(seed)
    pos = {}
    for t in use:
        pool = sorted(matched[t.topic_id])
        pos[t.topic_id] = sorted(rng.sample(pool, min(positives_per_topic, len(pool))))
    neg = sorted(rng.sample(sorted(ids), min(negatives, len(ids))))
    return ComparisonSample(pos, neg, hits)


def score_speeches(
    encoder: Encoder, texts: Sequence[str], queries: np.ndarray, max_chars: int
) -> tuple[np.ndarray, dict[str, float]]:
    """発言の並びを埋め込み、発言×問いの類似度と、計算の量と時間を返す。"""
    chunk_texts: list[str] = []
    n_chunks = []
    for text in texts:
        spans = split_chunks(text, max_chars)
        n_chunks.append(len(spans))
        chunk_texts.extend(text[s:e] for s, e in spans)
    tokens = encoder.count_tokens(chunk_texts)
    t0 = time.monotonic()
    vecs = encode_sorted(encoder, chunk_texts)
    sec = time.monotonic() - t0
    chars = sum(len(c) for c in chunk_texts)
    info = {
        "speeches": len(texts),
        "chunks": len(chunk_texts),
        "chars": chars,
        "seconds": sec,
        "token_counts": tokens,
    }
    return speech_max(vecs @ queries.T, n_chunks), info


def compare_models(
    interim_dir: Path,
    out_dir: Path,
    cfg: dict[str, Any],
    topics: list[Topic],
    make_encoder: Callable[[dict[str, Any]], Encoder],
    *,
    log_fn: Callable[[str], None] = lambda msg: None,
) -> dict[str, Any]:
    """候補のモデルを同じ標本で比べる。検証用の論点は使わない。"""
    ccfg = cfg["compare"]
    start, end = cfg["period"]["start"], cfg["period"]["end"]
    meta = target_meta(interim_dir, start, end)
    ids = ordered_targets(interim_dir, meta)
    sample = draw_sample(
        iter_target_texts(interim_dir, set(ids)),
        ids,
        topics,
        seed=int(ccfg["seed"]),
        positives_per_topic=int(ccfg["positives_per_topic"]),
        negatives=int(ccfg["negatives"]),
    )
    need = set(sample.negatives).union(*sample.positives.values())
    texts = dict(iter_target_texts(interim_dir, need))
    use = [t for t in topics if not t.validation]
    total_chars = sum(n for _, n in meta.values())
    n_pos = sum(map(len, sample.positives.values()))
    log_fn(f"標本: 正例 {n_pos}、負例 {len(sample.negatives)}")

    max_chars = cfg["chunk"]["max_chars"]
    results = []
    for spec in cfg["candidates"]:
        enc = make_encoder(spec)
        log_fn(f"{spec['name']} を読み込んだ")
        q = enc.encode_queries([topic_text(t) for t in use])
        neg_s, neg_info = score_speeches(
            enc, [texts[s] for s in sample.negatives], q, max_chars
        )
        aucs_raw, aucs_masked = {}, {}
        for j, t in enumerate(use):
            pids = sample.positives[t.topic_id]
            negmask = [
                t.topic_id not in sample.keyword_hits.get(s, ())
                for s in sample.negatives
            ]
            neg_j = neg_s[np.asarray(negmask, dtype=bool), j]
            raw, _ = score_speeches(
                enc, [texts[s] for s in pids], q[j : j + 1], max_chars
            )
            masked_texts = [
                mask_keywords(texts[s], t.keywords, ccfg["mask"]) for s in pids
            ]
            msk, _ = score_speeches(enc, masked_texts, q[j : j + 1], max_chars)
            aucs_raw[t.topic_id] = auc(raw[:, 0], neg_j)
            aucs_masked[t.topic_id] = auc(msk[:, 0], neg_j)
        # 速度と長さは、無作為に選んだ負例（対象全体の縮図）で測る。
        # 全件の見積もりは、文字数（n_chars）の比で負例の時間を引き伸ばす。
        tok = neg_info["token_counts"]
        sec = neg_info["seconds"]
        neg_chars = sum(meta[s][1] for s in sample.negatives)
        chars_per_sec = neg_chars / sec if sec else None
        vr = [v for v in aucs_raw.values() if v is not None]
        vm = [v for v in aucs_masked.values() if v is not None]
        results.append(
            {
                "name": spec["name"],
                "revision": spec["revision"],
                "dim": enc.dim,
                "auc_raw_mean": float(np.mean(vr)),
                "auc_raw_median": float(np.median(vr)),
                "auc_raw_min": float(np.min(vr)),
                "auc_masked_mean": float(np.mean(vm)),
                "auc_masked_median": float(np.median(vm)),
                "auc_masked_min": float(np.min(vm)),
                "auc_raw_by_topic": aucs_raw,
                "auc_masked_by_topic": aucs_masked,
                "speed_speeches": neg_info["speeches"],
                "speed_chunks": neg_info["chunks"],
                "speed_chars": neg_chars,
                "speed_seconds": round(sec, 1),
                "chars_per_second": chars_per_sec,
                "chars_per_token": neg_info["chars"] / sum(tok) if tok else None,
                "estimated_full_hours": (
                    total_chars / chars_per_sec / 3600 if chars_per_sec else None
                ),
                "chunks_over_max_seq_length": sum(
                    1 for n in tok if n > int(spec["max_seq_length"])
                ),
                "chunk_tokens_max": max(tok) if tok else 0,
                "chunk_tokens_p99": float(np.quantile(tok, 0.99)) if tok else 0,
            }
        )
        log_fn(
            f"{spec['name']}: AUC 伏せ字なし {results[-1]['auc_raw_mean']:.3f} "
            f"伏せ字 {results[-1]['auc_masked_mean']:.3f} "
            f"{chars_per_sec or 0:,.0f}字/秒"
        )
        del enc
    chosen = choose_model(results, ccfg)
    report = {
        "seed": ccfg["seed"],
        "topics_used": [t.topic_id for t in use],
        "positives": sum(map(len, sample.positives.values())),
        "negatives": len(sample.negatives),
        "target_speeches": len(ids),
        "target_chars": total_chars,
        "max_chars": max_chars,
        "results": results,
        "chosen": chosen,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / COMPARISON_FILE).write_text(
        json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def choose_model(results: list[dict[str, Any]], ccfg: dict[str, Any]) -> str | None:
    """比べる前に決めた規則で選ぶ（config/embedding.yaml の compare）。"""
    ok = [
        r
        for r in results
        if r["estimated_full_hours"] is not None
        and r["estimated_full_hours"] <= ccfg["max_full_hours"]
    ]
    if not ok:
        return None
    best = max(ok, key=lambda r: r["auc_masked_mean"])
    close = [
        r
        for r in ok
        if best["auc_masked_mean"] - r["auc_masked_mean"] < ccfg["min_auc_difference"]
    ]
    return min(close, key=lambda r: r["estimated_full_hours"])["name"]


# ---------------------------------------------------------------- CLI


def _keep_awake() -> None:
    """実行中だけ、Windows が自動でスリープしないよう求める。設定は変えない。"""
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            es_continuous | es_system_required
        )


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
    for noisy in ("httpx", "huggingface_hub", "sentence_transformers", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m kokkai_agenda.embedding")
    sub = p.add_subparsers(dest="command", required=True)
    for name, helptext in (
        ("compare", "候補のモデルを標本で比べる"),
        ("embed", "対象の発言を埋め込んで保存する（続きから再開する）"),
        ("similarity", "発言×論点の類似度と閾値を計算する"),
    ):
        sp = sub.add_parser(name, help=helptext)
        sp.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
        sp.add_argument("--out-dir", type=Path, default=None)
        sp.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        sp.add_argument("--topics", type=Path, default=DEFAULT_TOPICS)
        if name == "embed":
            sp.add_argument(
                "--max-shards",
                type=int,
                default=None,
                help="新しく計算する shard の数の上限（速度の計測用）",
            )
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    out_dir = args.out_dir or args.interim_dir / OUT_SUBDIR
    _setup_logging(out_dir / LOG_FILE)
    cfg = load_config(args.config)
    topics = load_topics(args.topics)
    batch = int(cfg["batch_size"])
    _keep_awake()
    began = time.monotonic()
    if args.command == "compare":
        report = compare_models(
            args.interim_dir,
            out_dir,
            cfg,
            topics,
            lambda spec: SentenceTransformerEncoder(spec, batch),
            log_fn=log.info,
        )
        summary = {k: v for k, v in report.items() if k != "results"}
        summary["results"] = [
            {k: v for k, v in r.items() if not k.endswith("_by_topic")}
            for r in report["results"]
        ]
        report = summary
    else:
        encoder = SentenceTransformerEncoder(candidate(cfg), batch)
        if args.command == "embed":
            report = run_embed(
                args.interim_dir,
                out_dir,
                cfg,
                encoder,
                max_shards=args.max_shards,
                log_fn=log.info,
            )
        else:
            report = run_similarity(
                args.interim_dir, out_dir, cfg, topics, encoder, log_fn=log.info
            )
    log.info("%s: %.0f秒", args.command, time.monotonic() - began)
    print(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
