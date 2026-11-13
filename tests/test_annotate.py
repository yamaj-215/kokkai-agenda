import csv
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from kokkai_agenda import annotate as an

NOW = datetime(2026, 11, 13, 9, 0, tzinfo=UTC)
CODEBOOK = """# 基準

## 論点ごとの範囲と、迷いやすい例

### 甲の論点（`t1`）

範囲は、甲に関する議論である。

- 例。

### 乙の論点（`t2`）

範囲は、乙に関する議論である。
"""


# ---------------------------------------------------------------- 作り物の標本


def synthetic(n: int = 4000):
    """発言 n 件。論点ごとにキーワード一致が約10%、類似度が高いものが約20%。"""
    ids = [f"S{i:06d}" for i in range(n)]
    rng = np.random.default_rng(1)
    inputs = []
    for t in ("t1", "t2"):
        kw = rng.random(n) < 0.1
        sim = rng.random(n).astype(np.float32)
        sim[rng.random(n) < 0.05] = np.nan
        inputs.append(an.TopicInput(t, kw, sim, 0.8))
    return ids, inputs


def test_strata_assignment():
    kw = np.array([True, True, False, False, False])
    sim = np.array([0.9, 0.1, 0.9, 0.5, np.nan], dtype=np.float32)
    ti = an.TopicInput("t", kw, sim, 0.8)
    assert list(an.assign_strata(ti)) == ["A", "A", "B", "C", "C"]


def test_missing_similarity_goes_to_c():
    ti = an.TopicInput("t", np.array([False, False]), None, None)
    assert list(an.assign_strata(ti)) == ["C", "C"]


def test_counts_and_probabilities():
    ids, inputs = synthetic()
    items, summary = an.build_sample(ids, inputs)
    for t in ("t1", "t2"):
        for s in an.STRATA:
            for name, n in (("main", an.MAIN_N[s]), ("reserve", an.RESERVE_N[s])):
                rows = [
                    r
                    for r in items
                    if (r["topic_id"], r["stratum"], r["sample_set"]) == (t, s, name)
                ]
                assert len(rows) == n
                size = rows[0]["stratum_size"]
                assert all(r["inclusion_prob"] == n / size for r in rows)
    assert all(not r["short"] for r in summary)


def test_main_and_reserve_do_not_overlap_and_match_stratum():
    ids, inputs = synthetic()
    items, _ = an.build_sample(ids, inputs)
    keys = [(r["topic_id"], r["speech_id"]) for r in items]
    assert len(keys) == len(set(keys))
    by = {i.topic_id: an.assign_strata(i) for i in inputs}
    index = {s: i for i, s in enumerate(ids)}
    for r in items:
        assert by[r["topic_id"]][index[r["speech_id"]]] == r["stratum"]


def test_reproducible_and_independent_of_order():
    ids, inputs = synthetic()
    a, _ = an.build_sample(ids, inputs)
    b, _ = an.build_sample(ids, inputs)
    assert a == b
    c, _ = an.build_sample(ids, list(reversed(inputs)))
    key = lambda r: (r["topic_id"], r["stratum"], r["sample_set"], r["speech_id"])  # noqa: E731
    assert sorted(a, key=key) == sorted(c, key=key)


def test_seed_changes_sample():
    ids, inputs = synthetic()
    a, _ = an.build_sample(ids, inputs, seed=1)
    b, _ = an.build_sample(ids, inputs, seed=2)
    assert {r["speech_id"] for r in a} != {r["speech_id"] for r in b}


def test_small_stratum_takes_what_exists():
    ids = [f"S{i:03d}" for i in range(100)]
    kw = np.zeros(100, dtype=bool)
    kw[:18] = True  # 層Aは18件。本標本15、予備5の20件には足りない
    sim = np.full(100, 0.1, dtype=np.float32)
    sim[20:25] = 0.9  # 層Bは5件。本標本10、予備3には足りない
    ti = an.TopicInput("t", kw, sim, 0.8)
    items, summary = an.build_sample(ids, [ti])
    row_a = next(r for r in summary if r["stratum"] == "A")
    row_b = next(r for r in summary if r["stratum"] == "B")
    assert (row_a["n_main"], row_a["n_reserve"]) == (15, 3)
    assert (row_b["n_main"], row_b["n_reserve"]) == (5, 0)
    assert row_a["short"] and row_b["short"]
    assert not next(r for r in summary if r["stratum"] == "C")["short"]
    assert sum(r["stratum"] == "C" for r in items if r["sample_set"] == "main") == 5
    probs = {
        r["inclusion_prob"]
        for r in items
        if r["stratum"] == "B" and r["sample_set"] == "main"
    }
    assert probs == {1.0}


def test_unsorted_ids_rejected():
    with pytest.raises(ValueError):
        an.build_sample(["b", "a"], [])


def test_assemble_ids_order_and_round2():
    ids, inputs = synthetic()
    items, _ = an.build_sample(ids, inputs)
    rows = an.assemble(items)
    assert len({r["item_id"] for r in rows}) == len(rows) == 2 * 40
    main = [r for r in rows if r["sample_set"] == "main"]
    assert [r["order"] for r in main] == list(range(1, len(main) + 1))
    r2 = [r for r in rows if r["in_round2"]]
    assert all(r["sample_set"] == "main" for r in r2)
    for t in ("t1", "t2"):
        got = [r["stratum"] for r in r2 if r["topic_id"] == t]
        assert sorted(got) == ["A", "A", "B", "B", "C"]
    assert sorted(r["order_round2"] for r in r2) == list(range(1, len(r2) + 1))
    again = an.assemble(items)
    assert rows == again


def test_presentation_order_mixes_topics_and_strata():
    ids, inputs = synthetic()
    rows = an.assemble(an.build_sample(ids, inputs)[0])
    main = [r for r in rows if r["sample_set"] == "main"]
    first = main[:10]
    assert len({r["topic_id"] for r in first}) == 2
    assert len({r["stratum"] for r in first}) >= 2


# ---------------------------------------------------------------- 実行（作り物の表）


def make_interim(tmp_path: Path, n: int = 600):
    interim = tmp_path / "interim"
    emb = interim / "embeddings"
    emb.mkdir(parents=True)
    ids = [f"S{i:05d}" for i in range(n)]
    topics = [
        {
            "id": "t1",
            "name": "甲の論点",
            "status": "approved",
            "diet_keywords": ["甲語"],
            "diet_exclude": [],
            "validation": True,
        },
        {
            "id": "t2",
            "name": "乙の論点",
            "status": "approved",
            "diet_keywords": ["乙語"],
            "diet_exclude": [],
            "validation": True,
        },
        {
            "id": "t3",
            "name": "丙の論点",
            "status": "approved",
            "diet_keywords": ["丙語"],
            "diet_exclude": [],
        },
    ]
    topics_path = tmp_path / "topics.yaml"
    topics_path.write_text(yaml.safe_dump(topics, allow_unicode=True), encoding="utf-8")
    texts = []
    for i in range(n):
        t = f"本文{i}。"
        if i % 5 == 0:
            t += "甲語を述べる。"
        if i % 7 == 0:
            t += "乙語を述べる。"
        texts.append(t)
    rng = np.random.default_rng(3)
    sims = {t: rng.random(n).astype(np.float32) for t in ("t1", "t2", "t3")}
    pq.write_table(
        pa.table({"speech_id": ids, "shard": pa.array([0] * n, pa.int32())}),
        emb / "targets.parquet",
    )
    cols = {"speech_id": ids, "n_chunks": pa.array([1] * n, pa.int32())}
    cols.update({t: pa.array(v, pa.float32()) for t, v in sims.items()})
    pq.write_table(pa.table(cols), emb / "speech_topic_similarity.parquet")
    thr = []
    for t, mod in (("t1", 5), ("t2", 7)):
        thr.append(
            {
                "topic_id": t,
                "quantile": 0.5,
                "threshold": float(np.float32(np.quantile(sims[t][::mod], 0.5))),
                "n_keyword": len(range(0, n, mod)),
            }
        )
    pq.write_table(pa.Table.from_pylist(thr), emb / "embedding_thresholds.parquet")
    pq.write_table(
        pa.table(
            {
                "speech_id": ids,
                "meeting_date": pa.array([date(2024, 1, 1)] * n, pa.date32()),
                "house": ["衆議院"] * n,
                "meeting_name": ["予算委員会"] * n,
                "n_chars": pa.array([len(t) for t in texts], pa.int32()),
            }
        ),
        interim / "speeches.parquet",
    )
    pq.write_table(
        pa.table({"speech_id": ids, "text": texts}), interim / "speech_text.parquet"
    )
    return interim, topics_path


def test_run_sample_end_to_end(tmp_path):
    interim, topics = make_interim(tmp_path)
    labels_dir = tmp_path / "labels"
    res = an.run_sample(interim, topics, labels_dir, say=lambda m: None)
    ann = interim / "annotation"
    key = pq.read_table(ann / an.KEY_FILE).to_pylist()
    table = pq.read_table(ann / an.ITEMS_FILE)
    assert len(key) == 80 and table.num_rows == 80
    # ラベルづけ用の表に、層・キーワード一致・類似度が出ていない
    leaked = {
        "stratum",
        "keyword_match",
        "similarity",
        "inclusion_prob",
        "stratum_size",
    }
    assert leaked.isdisjoint(table.column_names)
    assert {r["topic_id"] for r in key} == {"t1", "t2"}
    assert res["report"]["n_main"] == 60 and res["report"]["n_reserve"] == 20
    assert res["report"]["n_round2"] == 10
    # 層Aの鍵の行は、本文のキーワード一致と合っている
    text = dict(
        zip(*[table.column(c).to_pylist() for c in ("item_id", "text")], strict=True)
    )
    for r in key:
        word = {"t1": "甲語", "t2": "乙語"}[r["topic_id"]]
        assert (word in text[r["item_id"]]) == r["keyword_match"]
        assert (r["stratum"] == "A") == r["keyword_match"]
    # 作り直しても同じバイト列
    before = {p.name: p.read_bytes() for p in ann.iterdir() if p.suffix != ".json"}
    an.run_sample(interim, topics, labels_dir, say=lambda m: None)
    after = {p.name: p.read_bytes() for p in ann.iterdir() if p.suffix != ".json"}
    assert before == after


def test_run_sample_refuses_after_labels(tmp_path):
    interim, topics = make_interim(tmp_path)
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    (labels_dir / "labels_a.csv").write_text("item_id\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        an.run_sample(interim, topics, labels_dir, say=lambda m: None)
    assert not (interim / "annotation" / an.KEY_FILE).exists()


def test_run_sample_stops_when_keyword_counts_differ(tmp_path):
    interim, topics = make_interim(tmp_path)
    p = interim / "embeddings" / "embedding_thresholds.parquet"
    rows = pq.read_table(p).to_pylist()
    rows[0]["n_keyword"] += 1
    pq.write_table(pa.Table.from_pylist(rows), p)
    with pytest.raises(SystemExit):
        an.run_sample(interim, topics, tmp_path / "labels", say=lambda m: None)


# ---------------------------------------------------------------- 範囲と表示


def test_load_scopes(tmp_path):
    p = tmp_path / "c.md"
    p.write_text(CODEBOOK, encoding="utf-8")
    assert an.load_scopes(p) == {
        "t1": "範囲は、甲に関する議論である。",
        "t2": "範囲は、乙に関する議論である。",
    }


def test_load_real_codebook_covers_validation_topics():
    scopes = an.load_scopes(Path("annotation/codebook.md"))
    topics = an.load_validation_topics(Path("config/topics.yaml"))
    assert {t.topic_id for t in topics} <= set(scopes)


def test_wrap_text_width_and_blank_lines():
    lines = an.wrap_text("あいうえお\n\n\nabcdefghij", 6)
    assert lines == ["あいう", "えお", "", "abcdef", "ghij"]


def test_show_body_pages():
    said, asked = [], []

    def ask(prompt):
        asked.append(prompt)
        return ""

    text = "\n".join(f"行{i}" for i in range(7))
    an.show_body(text, width=40, page_lines=3, ask=ask, say=said.append)
    assert said == [f"行{i}" for i in range(7)]
    assert len(asked) == 2


def test_show_body_rejects_judgment_at_page_break():
    said, answers = [], iter(["2", ""])
    text = "\n".join(f"行{i}" for i in range(5))
    an.show_body(
        text, width=40, page_lines=3, ask=lambda p: next(answers), say=said.append
    )
    assert any("Enter か a だけ" in m for m in said)
    assert [m for m in said if m.startswith("行")] == [f"行{i}" for i in range(5)]


def test_show_body_all():
    said = []
    text = "\n".join(f"行{i}" for i in range(7))
    an.show_body(text, width=40, page_lines=3, ask=lambda p: "a", say=said.append)
    assert len(said) == 7


def test_parse_answer():
    assert an.parse_answer("2") == ("2", False)
    assert an.parse_answer(" 1? ") == ("1", True)
    assert an.parse_answer("０？") == ("0", True)
    assert an.parse_answer("3") is None
    assert an.parse_answer("x") is None


# ---------------------------------------------------------------- ラベルづけの道具


def fake_items(n=4, topic="t1"):
    return [
        {
            "item_id": f"i{k:04d}",
            "topic_id": topic,
            "topic_name": "甲の論点",
            "speech_id": f"S{k}",
            "text": f"本文{k}",
            "n_chars": 3,
            "meeting_date": date(2024, 1, 1),
            "house": "衆議院",
            "meeting_name": "予算委員会",
            "sample_set": "main",
            "order": k,
            "order_round2": k if k <= 2 else None,
        }
        for k in range(1, n + 1)
    ]


SCOPES = {"t1": "範囲は、甲に関する議論である。"}


def drive(items, path, inputs, round_no=1):
    it = iter(inputs)
    out = []

    def ask(prompt):
        try:
            return next(it)
        except StopIteration:
            return "q"

    res = an.run_label(
        items, path, SCOPES, round_no=round_no, ask=ask, say=out.append, now=lambda: NOW
    )
    return res, "\n".join(out)


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_label_saves_each_item_and_resumes(tmp_path):
    path = tmp_path / "labels_a.csv"
    items = fake_items()
    res, _ = drive(items, path, ["2", "0", "q"])
    assert res["saved"] == 2 and res["done"] == 2
    assert [r["label"] for r in rows(path)] == ["2", "0"]
    assert list(rows(path)[0]) == list(an.LABEL_FIELDS)
    res, _ = drive(items, path, ["1", "1"])
    assert res["done"] == 4
    assert [r["item_id"] for r in rows(path)] == [f"i000{k}" for k in (1, 2, 3, 4)]


def test_label_display_has_no_stratum_info(tmp_path):
    path = tmp_path / "labels_a.csv"
    _, shown = drive(fake_items(), path, ["q"])
    assert (
        "[1/4]" in shown
        and "甲の論点" in shown
        and "範囲: 甲に関する議論である。" in shown
    )
    assert "予算委員会" in shown and "本文1" in shown
    for word in ("層", "類似度", "キーワード一致"):
        assert word not in shown


def test_label_unsure_asks_reason(tmp_path):
    path = tmp_path / "labels_a.csv"
    drive(fake_items(2), path, ["2?", "主題か前置きか", "1"])
    r = rows(path)
    assert (r[0]["label"], r[0]["unsure"], r[0]["reason"]) == (
        "2",
        "1",
        "主題か前置きか",
    )
    assert (r[1]["label"], r[1]["unsure"], r[1]["reason"]) == ("1", "0", "")


def test_label_back_overwrites(tmp_path):
    path = tmp_path / "labels_a.csv"
    drive(fake_items(3), path, ["2", "1", "b", "0", "q"])
    r = {x["item_id"]: x["label"] for x in rows(path)}
    assert r == {"i0001": "2", "i0002": "0"}


def test_label_back_at_start_is_refused(tmp_path):
    path = tmp_path / "labels_a.csv"
    _, shown = drive(fake_items(2), path, ["b", "q"])
    assert "戻れる件がない" in shown


def test_label_defer_comes_back_at_end(tmp_path):
    path = tmp_path / "labels_a.csv"
    res, shown = drive(fake_items(3), path, ["s", "2", "1", "0"])
    assert res["done"] == 3
    got = {r["item_id"]: r["label"] for r in rows(path)}
    assert got == {"i0002": "2", "i0003": "1", "i0001": "0"}
    assert "あとまわし" in shown


def test_label_defer_not_saved_on_quit(tmp_path):
    path = tmp_path / "labels_a.csv"
    drive(fake_items(3), path, ["s", "q"])
    assert not path.exists()


def test_label_invalid_input_and_reshow(tmp_path):
    path = tmp_path / "labels_a.csv"
    _, shown = drive(fake_items(1), path, ["9", "r", "2"])
    assert shown.count("本文1") == 2
    assert [r["label"] for r in rows(path)] == ["2"]


def test_label_round2_is_separate_and_hides_round1(tmp_path):
    path = tmp_path / "labels_a.csv"
    items = fake_items(4)
    drive(items, path, ["2", "1", "0", "0"])
    r2 = an.select_items(items, "main", 2)
    assert [it["item_id"] for it in r2] == ["i0001", "i0002"]
    res, shown = drive(r2, path, ["1", "0"], round_no=2)
    assert res["done"] == 2
    assert "今の判定" not in shown
    got = rows(path)
    assert len(got) == 6
    assert {
        (r["item_id"], r["round"], r["label"]) for r in got if r["round"] == "2"
    } == {
        ("i0001", "2", "1"),
        ("i0002", "2", "0"),
    }


def test_round2_only_for_main():
    with pytest.raises(ValueError):
        an.select_items(fake_items(), "reserve", 2)


def test_status_counts_without_strata(tmp_path):
    path = tmp_path / "labels_a.csv"
    items = fake_items(4)
    drive(items, path, ["2", "2?", "x", "1", "0"])
    lines = an.status_lines(items, an.read_labels(path))
    assert lines[0] == "本標本 1回目: 済み 4/4 件（2: 2、1: 1、0: 1）、迷った 1 件"
    assert len(lines) == 2  # 2回目はまだ0件だが、対象の2件は数える
    assert "済み 0/2" in lines[1]


def test_read_labels_rejects_bad_header(tmp_path):
    p = tmp_path / "labels_a.csv"
    p.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        an.read_labels(p)


def test_missing_scope_stops(tmp_path):
    items = fake_items(1, topic="zz")
    with pytest.raises(ValueError):
        an.run_label(
            items,
            tmp_path / "l.csv",
            SCOPES,
            ask=lambda p: "q",
            say=lambda m: None,
            now=lambda: NOW,
        )
