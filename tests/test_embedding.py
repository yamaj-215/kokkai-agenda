"""埋め込みによる副指標のテスト。

作り物の小さなデータと、文字の出現から作る偽の埋め込み関数だけを使う。
モデルはダウンロードせず、torch も読み込まない。
"""

from __future__ import annotations

import copy
import hashlib
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from kokkai_agenda import embedding as em
from kokkai_agenda import preprocess_speech as ps

DIM = 32


class FakeEncoder:
    """文字ごとに決まった次元を足し、長さで割って正規化する。"""

    def __init__(self, name: str = "fake/model", revision: str = "r1") -> None:
        self.name = name
        self.revision = revision
        self.dim = DIM
        self.document_calls = 0

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(DIM, dtype=np.float32)
        for c in text:
            v[int(hashlib.md5(c.encode()).hexdigest(), 16) % DIM] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_documents(self, texts):
        self.document_calls += 1
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, DIM))

    def encode_queries(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def count_tokens(self, texts):
        return [len(t) + 2 for t in texts]


class Interrupted(Exception):
    pass


class FailingEncoder(FakeEncoder):
    """fail_after 回目の文書の埋め込みで止まる。途中で止まった計算の代わり。"""

    def __init__(self, fail_after: int) -> None:
        super().__init__()
        self.fail_after = fail_after

    def encode_documents(self, texts):
        if self.document_calls >= self.fail_after:
            raise Interrupted
        return super().encode_documents(texts)


CFG = {
    "period": {"start": date(2024, 1, 1), "end": date(2024, 12, 31)},
    "chunk": {"max_chars": 30},
    "model": "fake/model",
    "candidates": [
        {
            "name": "fake/model",
            "revision": "r1",
            "query_prefix": "q: ",
            "document_prefix": "d: ",
            "max_seq_length": 40,
        }
    ],
    "batch_size": 4,
    "shard_size": 3,
    "compare": {
        "seed": 7,
        "positives_per_topic": 2,
        "negatives": 4,
        "mask": "□",
        "min_auc_difference": 0.02,
        "max_full_hours": 12,
    },
    "threshold": {
        "quantile": 0.5,
        "sensitivity_quantiles": [0.25],
        "min_keyword_matches": 2,
    },
}

TOPICS = [
    {
        "id": "tax",
        "name": "消費税",
        "field": "x",
        "diet_keywords": ["消費税", "軽減税率"],
        "diet_exclude": [],
        "status": "approved",
    },
    {
        "id": "bear",
        "name": "クマの被害",
        "field": "x",
        "diet_keywords": ["クマ"],
        "diet_exclude": [],
        "status": "approved",
        "validation": True,
    },
    {
        "id": "gone",
        "name": "不採用",
        "field": "x",
        "diet_keywords": ["なし"],
        "diet_exclude": [],
        "status": "rejected",
    },
]

# (発言ID, 開催日, 除外, 全文, 本文)
SPEECHES = [
    ("A_1", date(2024, 2, 1), False, True, "○委員長（甲君）　これより会議を開きます。"),
    ("A_2", date(2024, 2, 1), False, True, "○乙君　消費税の引き上げについて伺う。"),
    ("A_3", date(2024, 2, 1), True, True, "○委員長（甲君）　消費税。"),
    (
        "A_4",
        date(2024, 2, 1),
        False,
        True,
        "○丙君　" + "軽減税率の対象を広げるべきだ。" * 3,
    ),
    ("B_1", date(2024, 3, 5), False, True, "○丁君　クマが市街地に出没している。"),
    ("B_2", date(2024, 3, 5), False, True, "○戊君　クマの被害が増えた。クマ対策を。"),
    ("B_3", date(2024, 3, 5), False, True, "○己君　税の話と、消費税の話をする。"),
    ("C_1", date(2023, 5, 1), False, True, "○庚君　消費税の話。期間の外。"),
    ("C_2", date(2024, 4, 1), False, False, "○辛君　全文にない発言。"),
    ("C_3", date(2024, 4, 2), False, True, "○壬君　　"),
    ("C_4", date(2024, 4, 2), False, True, "○癸君　予算の審議を進める。"),
]


def make_interim(tmp_path: Path) -> Path:
    d = tmp_path / "interim"
    d.mkdir()
    pq.write_table(
        pa.table(
            {
                "speech_id": [s[0] for s in SPEECHES],
                "meeting_date": pa.array([s[1] for s in SPEECHES], pa.date32()),
                "n_chars": pa.array(
                    [ps.body_chars(s[4]) for s in SPEECHES], pa.int32()
                ),
                "excluded": [s[2] for s in SPEECHES],
                "in_fulltext": [s[3] for s in SPEECHES],
            }
        ),
        d / ps.SPEECHES_FILE,
    )
    # 本文の表の順は発言IDの順と変えておく。
    order = [10, 3, 0, 1, 2, 4, 5, 6, 7, 8, 9]
    pq.write_table(
        pa.table(
            {
                "speech_id": [SPEECHES[i][0] for i in order],
                "text": [SPEECHES[i][4] for i in order],
            }
        ),
        d / ps.TEXT_FILE,
    )
    return d


def make_topics(tmp_path: Path) -> list[em.Topic]:
    p = tmp_path / "topics.yaml"
    p.write_text(yaml.safe_dump(TOPICS, allow_unicode=True), encoding="utf-8")
    return em.load_topics(p)


def file_digests(d: Path) -> dict[str, str]:
    return {
        p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(d.rglob("*"))
        if p.is_file()
    }


# ---------------------------------------------------------------- 断片への分け方


def _nonspace(s: str) -> str:
    return "".join(c for c in s if not c.isspace())


def test_chunks_exclude_header_and_cover_body():
    text = "○委員長（安住淳君）　一文目です。二文目です。\n三文目です。"
    spans = em.split_chunks(text, 8)
    assert all(e - s <= 8 for s, e in spans)
    joined = "".join(text[s:e] for s, e in spans)
    assert _nonspace(joined) == "一文目です。二文目です。三文目です。"
    assert spans == sorted(spans)


def test_chunks_follow_sentence_boundaries():
    text = "○甲君　" + "あ" * 9 + "。" + "い" * 9 + "。" + "う" * 9 + "。"
    spans = em.split_chunks(text, 25)
    # 30字を25字以内に分けるには2つ要る。文の途中では切らない。
    assert len(spans) == 2
    for _, e in spans:
        assert text[e - 1] == "。"


def test_chunks_are_balanced():
    text = "○甲君　" + "。".join(["あ" * 9] * 5) + "。"  # 50字、10字の文が5つ
    spans = em.split_chunks(text, 40)
    # 40字と10字ではなく、30字と20字（または20字と30字）に分ける。
    lengths = sorted(e - s for s, e in spans)
    assert lengths == [20, 30]


def test_long_sentence_is_split_evenly():
    text = "○甲君　" + "あ" * 25
    spans = em.split_chunks(text, 10)
    assert [e - s for s, e in spans] == [8, 8, 9]
    assert "".join(text[s:e] for s, e in spans) == "あ" * 25


def test_empty_body_has_no_chunk():
    assert em.split_chunks("○甲君　　\n", 10) == []
    assert em.split_chunks("", 10) == []


def test_text_without_header_is_kept_whole():
    assert em.split_chunks("本文だけ。", 10) == [(0, 5)]


# ---------------------------------------------------------------- 発言の類似度


def test_speech_similarity_is_max_over_chunks():
    scores = np.array([[0.1, 0.9], [0.5, 0.2], [0.3, 0.3]], dtype=np.float32)
    out = em.speech_max(scores, [2, 0, 1])
    assert out[0].tolist() == pytest.approx([0.5, 0.9])
    assert np.isnan(out[1]).all()
    assert out[2].tolist() == pytest.approx([0.3, 0.3])


def test_speech_similarity_checks_counts():
    with pytest.raises(ValueError):
        em.speech_max(np.zeros((3, 1), dtype=np.float32), [1, 1])


def test_topic_text_lists_keywords(tmp_path: Path):
    topics = make_topics(tmp_path)
    assert em.topic_text(topics[0]) == "消費税（軽減税率）"
    assert em.topic_text(topics[1]) == "クマの被害（クマ）"


def test_auc():
    assert em.auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert em.auc(np.array([1.0]), np.array([2.0])) == 0.0
    assert em.auc(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.5
    assert em.auc(np.array([]), np.array([1.0])) is None


def test_keyword_threshold():
    v = np.array([0.1, 0.2, 0.3, np.nan], dtype=np.float32)
    assert em.keyword_threshold(v, 0.5, 3) == pytest.approx(0.2)
    assert em.keyword_threshold(v, 0.5, 4) is None


def test_keyword_matrix_normalizes_width(tmp_path: Path):
    p = tmp_path / "topics.yaml"
    topic = {**TOPICS[0], "id": "ai", "name": "人工知能", "diet_keywords": ["生成AI"]}
    p.write_text(yaml.safe_dump([topic], allow_unicode=True), encoding="utf-8")
    topics = em.load_topics(p)
    texts = [("a", "生成ＡＩの利用"), ("b", "生成AIの利用"), ("c", "別の話")]
    out = em.keyword_matrix(texts, {"a": 0, "b": 1, "c": 2}, topics)
    assert out[:, 0].tolist() == [True, True, False]


def test_mask_keywords_longest_first():
    assert em.mask_keywords("消費税と消費", ["消費", "消費税"], "□") == "□と□"


# ---------------------------------------------------------------- 埋め込みと再開


def test_targets_follow_text_order_and_rules(tmp_path: Path):
    d = make_interim(tmp_path)
    meta = em.target_meta(d, date(2024, 1, 1), date(2024, 12, 31))
    # 除外（A_3）、期間外（C_1）、全文にない（C_2）は入らない。
    assert set(meta) == {"A_1", "A_2", "A_4", "B_1", "B_2", "B_3", "C_3", "C_4"}
    ids = em.ordered_targets(d, meta)
    assert ids == ["C_4", "A_4", "A_1", "A_2", "B_1", "B_2", "B_3", "C_3"]


def test_embed_writes_shards(tmp_path: Path):
    d = make_interim(tmp_path)
    out = tmp_path / "emb"
    stats = em.run_embed(d, out, CFG, FakeEncoder())
    assert stats["complete"] and stats["n_shards"] == 3
    chunks = pq.read_table(out / "shards" / "shard_00000.parquet")
    vecs = np.load(out / "shards" / "shard_00000.npy")
    assert vecs.dtype == np.float16
    assert vecs.shape == (chunks.num_rows, DIM)
    assert chunks.column("row").to_pylist() == list(range(chunks.num_rows))
    # A_4 は45字なので、30字以内の断片2つになる。
    a4 = [r for r in chunks.to_pylist() if r["speech_id"] == "A_4"]
    assert [r["char_end"] - r["char_start"] for r in a4] == [30, 15]
    assert [r["chunk_index"] for r in a4] == list(range(len(a4)))


def test_resume_continues_and_matches_uninterrupted_run(tmp_path: Path):
    d = make_interim(tmp_path)
    once = tmp_path / "once"
    em.run_embed(d, once, CFG, FakeEncoder())

    resumed = tmp_path / "resumed"
    with pytest.raises(Interrupted):
        em.run_embed(d, resumed, CFG, FailingEncoder(fail_after=1))
    assert em.shard_done(resumed, 0) and not em.shard_done(resumed, 1)

    enc = FakeEncoder()
    stats = em.run_embed(d, resumed, CFG, enc)
    assert stats["shards_computed"] == 2
    assert enc.document_calls == 2
    assert stats["complete"]
    assert file_digests(once) == file_digests(resumed)

    # 終わったあとにもう一度動かしても、何も計算しない。
    enc = FakeEncoder()
    assert em.run_embed(d, resumed, CFG, enc)["shards_computed"] == 0
    assert enc.document_calls == 0


def test_max_shards_limits_new_work(tmp_path: Path):
    d = make_interim(tmp_path)
    stats = em.run_embed(d, tmp_path / "e", CFG, FakeEncoder(), max_shards=1)
    assert stats["shards_computed"] == 1 and not stats["complete"]


def test_resume_refuses_changed_settings(tmp_path: Path):
    d = make_interim(tmp_path)
    out = tmp_path / "emb"
    em.run_embed(d, out, CFG, FakeEncoder(), max_shards=1)
    cfg = copy.deepcopy(CFG)
    cfg["chunk"]["max_chars"] = 50
    with pytest.raises(RuntimeError, match="max_chars"):
        em.run_embed(d, out, cfg, FakeEncoder())


def test_similarity_refuses_other_model(tmp_path: Path):
    d = make_interim(tmp_path)
    out = tmp_path / "emb"
    em.run_embed(d, out, CFG, FakeEncoder())
    with pytest.raises(RuntimeError):
        em.run_similarity(
            d, out, CFG, make_topics(tmp_path), FakeEncoder(revision="other")
        )


# ---------------------------------------------------------------- 類似度の表と閾値


def test_similarity_tables(tmp_path: Path):
    d = make_interim(tmp_path)
    out = tmp_path / "emb"
    topics = make_topics(tmp_path)
    enc = FakeEncoder()
    em.run_embed(d, out, CFG, enc)
    report = em.run_similarity(d, out, CFG, topics, enc)

    wide = pq.read_table(out / em.SIMILARITY_FILE)
    assert wide.column_names == ["speech_id", "n_chunks", "tax", "bear"]
    ids = wide.column("speech_id").to_pylist()
    assert ids == sorted(ids) and len(ids) == 8
    rows = {r["speech_id"]: r for r in wide.to_pylist()}
    # 本文が空の発言は断片がなく、類似度は欠測。
    assert rows["C_3"]["n_chunks"] == 0 and rows["C_3"]["tax"] is None
    assert report["speeches_without_chunk"] == 1

    th = {r["topic_id"]: r for r in pq.read_table(out / em.THRESHOLDS_FILE).to_pylist()}
    # tax にキーワードで一致する対象は A_2、A_4、B_3 の3件（A_3 は除外）。
    assert th["tax"]["n_keyword"] == 3
    assert th["bear"]["n_keyword"] == 2 and th["bear"]["validation"]
    for r in th.values():
        assert r["n_both"] + r["n_keyword_only"] == r["n_keyword"]
        assert r["n_both"] + r["n_embedding_only"] == r["n_above"]
    tax_kw = [rows[s]["tax"] for s in ("A_2", "A_4", "B_3")]
    assert th["tax"]["threshold"] == pytest.approx(float(np.median(tax_kw)))

    matches = pq.read_table(out / em.MATCHES_FILE).to_pylist()
    kw_pairs = {(m["topic_id"], m["speech_id"]) for m in matches if m["keyword_match"]}
    assert kw_pairs == {
        ("tax", "A_2"),
        ("tax", "A_4"),
        ("tax", "B_3"),
        ("bear", "B_1"),
        ("bear", "B_2"),
    }
    for m in matches:
        assert m["keyword_match"] or m["above_threshold"]
        thr = th[m["topic_id"]]["threshold"]
        assert m["above_threshold"] == (m["similarity"] >= thr)
    assert report["totals"]["n_keyword"] == 5


def test_threshold_needs_enough_keyword_matches(tmp_path: Path):
    d = make_interim(tmp_path)
    out = tmp_path / "emb"
    cfg = copy.deepcopy(CFG)
    cfg["threshold"]["min_keyword_matches"] = 3
    enc = FakeEncoder()
    em.run_embed(d, out, cfg, enc)
    report = em.run_similarity(d, out, cfg, make_topics(tmp_path), enc)
    assert report["topics_without_threshold"] == ["bear"]
    th = {r["topic_id"]: r for r in pq.read_table(out / em.THRESHOLDS_FILE).to_pylist()}
    assert th["bear"]["threshold"] is None and th["bear"]["n_above"] == 0


def test_same_input_gives_same_bytes(tmp_path: Path):
    d = make_interim(tmp_path)
    topics = make_topics(tmp_path)
    digests = []
    for name in ("a", "b"):
        out = tmp_path / name
        enc = FakeEncoder()
        em.run_embed(d, out, CFG, enc)
        em.run_similarity(d, out, CFG, topics, enc)
        got = file_digests(out)
        got.pop(em.REPORT_FILE)  # 実行時間を含む
        digests.append(got)
    assert digests[0] == digests[1]
    assert em.SIMILARITY_FILE in digests[0]


# ---------------------------------------------------------------- モデルの比較


def test_sample_is_seeded_and_skips_validation_topics(tmp_path: Path):
    d = make_interim(tmp_path)
    topics = make_topics(tmp_path)
    meta = em.target_meta(d, date(2024, 1, 1), date(2024, 12, 31))
    ids = em.ordered_targets(d, meta)

    def draw(seed):
        return em.draw_sample(
            em.iter_target_texts(d, set(ids)),
            ids,
            topics,
            seed=seed,
            positives_per_topic=2,
            negatives=4,
        )

    a, b = draw(1), draw(1)
    assert a.positives == b.positives and a.negatives == b.negatives
    assert set(a.positives) == {"tax"}  # bear は検証用なので使わない
    assert set(a.positives["tax"]) <= {"A_2", "A_4", "B_3"}
    assert len(a.negatives) == 4 and set(a.negatives) <= set(ids)


def test_compare_models_runs_with_fake_encoder(tmp_path: Path):
    d = make_interim(tmp_path)
    cfg = copy.deepcopy(CFG)
    cfg["candidates"].append({**cfg["candidates"][0], "name": "fake/other"})
    report = em.compare_models(
        d,
        tmp_path / "emb",
        cfg,
        make_topics(tmp_path),
        lambda spec: FakeEncoder(spec["name"], spec["revision"]),
    )
    assert [r["name"] for r in report["results"]] == ["fake/model", "fake/other"]
    assert report["topics_used"] == ["tax"]
    assert (tmp_path / "emb" / em.COMPARISON_FILE).exists()


def test_choose_model_rule():
    ccfg = {"min_auc_difference": 0.02, "max_full_hours": 10}

    def r(name, a, h):
        return {"name": name, "auc_masked_mean": a, "estimated_full_hours": h}

    # 差が大きければ AUC の高いほう。
    assert em.choose_model([r("a", 0.90, 5), r("b", 0.80, 1)], ccfg) == "a"
    # 差が小さければ速いほう。
    assert em.choose_model([r("a", 0.90, 5), r("b", 0.89, 1)], ccfg) == "b"
    # 時間がかかりすぎるものは選ばない。
    assert em.choose_model([r("a", 0.90, 50), r("b", 0.70, 1)], ccfg) == "b"
    assert em.choose_model([r("a", 0.90, 50)], ccfg) is None
