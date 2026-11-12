"""発言の表を作る前処理のテスト。作り物の小さなデータだけを使う。"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

import pyarrow.parquet as pq
import pytest

from kokkai_agenda import preprocess
from kokkai_agenda import preprocess_speech as ps

CONFIG = Path(__file__).resolve().parents[1] / "config" / "preprocess.yaml"


@pytest.fixture(scope="module")
def rules() -> ps.Rules:
    return ps.rules_from_config(ps.load_config(CONFIG))


def _speech(issue_id: str, order: int, header: str, body: str, **extra) -> dict:
    rec = {
        "speechID": f"{issue_id}_{order:03d}",
        "speechOrder": order,
        "speaker": "テスト",
        "speakerYomi": None,
        "speakerGroup": None,
        "speakerPosition": None,
        "speakerRole": None,
        "speech": f"○{header}　{body}" if header else body,
        "startPage": 1,
        "speechURL": f"https://example.invalid/txt/{issue_id}/{order}",
    }
    rec.update(extra)
    return rec


MEETING = {
    "issueID": "ISSUE000000000000001",
    "imageKind": "会議録",
    "searchObject": 0,
    "session": 213,
    "nameOfHouse": "衆議院",
    "nameOfMeeting": "テスト委員会",
    "issue": "第1号",
    "date": "2024-02-01",
    "closing": None,
    "meetingURL": "https://example.invalid/txt/ISSUE000000000000001",
    "pdfURL": "https://example.invalid/img/ISSUE000000000000001",
}


def _speeches() -> list[dict]:
    i = MEETING["issueID"]
    return [
        _speech(
            i, 0, "", "令和六年二月一日 午前九時開議 出席委員", speaker="会議録情報"
        ),
        _speech(i, 1, "テスト委員長", "これより会議を開きます。"),
        _speech(i, 2, "甲野太郎君", "テストの語について質問します。" * 3),
        _speech(i, 3, "委員長（乙山花子君）", "あ" * 200),
        _speech(i, 4, "議長（丙川君）", "ごきげんよう。", speakerPosition="議長"),
        _speech(i, 5, "参考人（丁原君）", "意見を述べます。", speakerRole="参考人"),
        _speech(i, 6, "事務総長", "御報告いたします。"),
    ]


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _search_page(records: list[dict]) -> dict:
    return {
        "numberOfRecords": len(records),
        "numberOfReturn": len(records),
        "startRecord": 1,
        "nextRecordPosition": None,
        "speechRecord": records,
    }


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    kokkai = tmp_path / "raw" / "kokkai"
    meeting = {**MEETING, "speechRecord": _speeches()}
    _write(
        kokkai / "meeting" / "2024-02-01_2024-02-29" / "0000001.json",
        {
            "numberOfRecords": 1,
            "numberOfReturn": 1,
            "startRecord": 1,
            "nextRecordPosition": None,
            "meetingRecord": [meeting],
        },
    )
    # 同じ発言が2つの語で一致し、全文にも出る。検索だけに出る発言もある。
    s = _speeches()
    old = {
        **MEETING,
        "issueID": "ISSUE000000000000002",
        "date": "2020-03-04",
        "session": 201,
    }
    old_speech = {**old, **_speech(old["issueID"], 3, "乙野君", "テストの語です。")}
    old_info = {
        **old,
        **_speech(old["issueID"], 0, "", "令和二年三月四日", speaker="会議録情報"),
    }
    hits = {
        "テスト": [{**MEETING, **s[2]}, {**MEETING, **s[1]}, old_speech],
        "語": [{**MEETING, **s[2]}, old_info],
    }
    for word, recs in hits.items():
        _write(
            kokkai
            / "speech"
            / quote(word, safe="")
            / "2016-01-01_2024-12-31"
            / "0000001.json",
            _search_page(recs),
        )
    return tmp_path / "raw"


# ---------------------------------------------------------------- 分類


def test_chair_forms_are_recognised(rules):
    def kind(header, body="本文", position=None):
        text = f"○{header}　{body}"
        return ps.classify(5, "x", position, text, rules)[0]

    assert kind("安住委員長") == ps.KIND_CHAIR
    assert kind("委員長（和田政宗君）") == ps.KIND_CHAIR
    assert kind("小野寺委員長代理") == ps.KIND_CHAIR
    assert kind("会長（テスト君）") == ps.KIND_CHAIR
    assert kind("牧島主査") == ps.KIND_CHAIR
    assert kind("平主査代理") == ps.KIND_CHAIR
    assert kind("理事（石田昌宏君）") == ps.KIND_CHAIR
    assert kind("小島座長代理") == ps.KIND_CHAIR
    assert kind("団長（滝波宏文君）") == ps.KIND_CHAIR
    assert kind("議長（尾辻秀久君）", position="議長") == ps.KIND_CHAIR
    # 肩書きだけで進行役とする（呼称が人名のとき）
    assert kind("尾辻秀久君", position="議長") == ps.KIND_CHAIR
    assert kind("甲野太郎君") == ps.KIND_OTHER
    assert kind("参考人（丁原君）") == ps.KIND_OTHER
    assert kind("事務総長") == ps.KIND_OTHER
    assert kind("国務大臣（乙山君）", position="総務大臣") == ps.KIND_OTHER
    # 氏名として長すぎる呼称は、役職名とみなさない
    assert kind("日本放送協会経営委員会会長代行代理") == ps.KIND_OTHER


def test_meeting_info_is_recognised_by_order_or_speaker(rules):
    assert (
        ps.classify(0, "会議録情報", None, "令和", rules)[3] == ps.REASON_MEETING_INFO
    )
    assert (
        ps.classify(7, "会議録情報", None, "令和", rules)[3] == ps.REASON_MEETING_INFO
    )
    assert ps.classify(0, "誰か", None, "令和", rules)[0] == ps.KIND_INFO


def test_threshold_comes_from_config(rules):
    text = "○委員長（甲君）　" + "あ" * 50
    assert ps.classify(3, "x", None, text, rules)[3] == ps.REASON_PROCEDURAL
    low = replace(rules, min_chars_to_keep=50)
    assert ps.classify(3, "x", None, text, low)[3] is None
    just_below = replace(rules, min_chars_to_keep=51)
    assert ps.classify(3, "x", None, text, just_below)[3] == ps.REASON_PROCEDURAL


def test_titles_come_from_config(rules):
    text = "○幹事長　よろしくお願いします。"
    assert ps.classify(3, "x", None, text, rules)[0] == ps.KIND_OTHER
    extended = replace(rules, chair_titles=(*rules.chair_titles, "幹事長"))
    assert ps.classify(3, "x", None, text, extended)[0] == ps.KIND_CHAIR


def test_length_ignores_header_and_whitespace(rules):
    assert ps.body_chars("○委員長（甲君）　あ い\r\nう　え") == 4
    assert ps.body_chars("本文だけ") == 4
    assert ps.call_name("○安住委員長　本文") == "安住委員長"
    assert ps.call_name("本文だけ") is None


def test_chair_at_exactly_threshold_is_kept(rules):
    text = "○委員長（甲君）　" + "あ" * rules.min_chars_to_keep
    assert ps.classify(3, "x", None, text, rules)[3] is None
    text = "○委員長（甲君）　" + "あ" * (rules.min_chars_to_keep - 1)
    assert ps.classify(3, "x", None, text, rules)[3] == ps.REASON_PROCEDURAL


# ---------------------------------------------------------------- 表


def test_build_dedupes_and_flags(raw, tmp_path, rules):
    out = tmp_path / "out"
    report = ps.build_speeches(raw, out, rules)
    table = pq.read_table(out / ps.SPEECHES_FILE).to_pylist()
    ids = [r["speech_id"] for r in table]
    assert len(ids) == len(set(ids)) == 9  # 全文7 + 検索だけ2
    by = {r["speech_id"]: r for r in table}
    i = MEETING["issueID"]

    s2 = by[f"{i}_002"]
    assert s2["in_fulltext"] and s2["in_search"]
    assert s2["matched_keywords"] == ["テスト", "語"]
    assert not s2["excluded"]
    assert by[f"{i}_001"]["matched_keywords"] == ["テスト"]
    assert by[f"{i}_004"]["matched_keywords"] == []
    assert not by[f"{i}_004"]["in_search"]

    assert by[f"{i}_000"]["exclude_reason"] == ps.REASON_MEETING_INFO
    assert by[f"{i}_001"]["exclude_reason"] == ps.REASON_PROCEDURAL
    assert by[f"{i}_001"]["is_procedural"]
    assert by[f"{i}_003"]["speaker_kind"] == ps.KIND_CHAIR  # 200字なので残る
    assert not by[f"{i}_003"]["excluded"]
    assert not by[f"{i}_003"]["is_procedural"]
    assert by[f"{i}_004"]["exclude_reason"] == ps.REASON_PROCEDURAL
    assert by[f"{i}_005"]["speaker_role"] == "参考人"
    assert by[f"{i}_006"]["speaker_kind"] == ps.KIND_OTHER

    old = by["ISSUE000000000000002_003"]
    assert old["in_search"] and not old["in_fulltext"]
    assert old["session"] == 201
    assert old["meeting_date"].isoformat() == "2020-03-04"
    assert by["ISSUE000000000000002_000"]["exclude_reason"] == ps.REASON_MEETING_INFO

    assert report["rows"] == 9
    assert report["excluded_by_reason"] == {
        ps.REASON_MEETING_INFO: 2,
        ps.REASON_PROCEDURAL: 2,
    }
    assert report["chair_kept_long"] == 1
    assert report["counters"]["search_also_in_fulltext"] == 2
    assert report["counters"]["search_speech_records"] == 5


def test_meta_table_has_no_text_and_text_table_skips_meeting_info(raw, tmp_path, rules):
    out = tmp_path / "out"
    ps.build_speeches(raw, out, rules)
    meta = pq.read_table(out / ps.SPEECHES_FILE)
    assert "speech" not in meta.column_names
    assert "text" not in meta.column_names
    text = pq.read_table(out / ps.TEXT_FILE).to_pylist()
    ids = [r["speech_id"] for r in text]
    assert len(ids) == len(set(ids)) == 7  # 会議録情報の2件を除く
    assert all(not i.endswith("_000") for i in ids)
    assert all(r["text"].startswith("○") for r in text)


def test_rows_sorted_by_date_issue_order(raw, tmp_path, rules):
    out = tmp_path / "out"
    ps.build_speeches(raw, out, rules)
    rows = pq.read_table(out / ps.SPEECHES_FILE).to_pylist()
    keys = [(r["meeting_date"], r["issue_id"], r["speech_order"]) for r in rows]
    assert keys == sorted(keys)
    assert rows[0]["meeting_date"].isoformat() == "2020-03-04"


def test_build_is_reproducible(raw, tmp_path, rules):
    a, b = tmp_path / "a", tmp_path / "b"
    ps.build_speeches(raw, a, rules)
    ps.build_speeches(raw, b, rules)
    for name in (ps.SPEECHES_FILE, ps.TEXT_FILE, ps.EXAMPLES_FILE):
        assert (a / name).read_bytes() == (b / name).read_bytes()
    ra = json.loads((a / ps.REPORT_FILE).read_text(encoding="utf-8"))
    rb = json.loads((b / ps.REPORT_FILE).read_text(encoding="utf-8"))
    ra.pop("elapsed_seconds")
    rb.pop("elapsed_seconds")
    assert ra == rb


def test_text_difference_between_sources_is_counted(raw, tmp_path, rules):
    path = next((raw / "kokkai" / "speech").glob("*/*/*.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    for rec in data["speechRecord"]:
        if rec["speechID"] == f"{MEETING['issueID']}_002":
            rec["speech"] += "（食い違い）"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    report = ps.build_speeches(raw, tmp_path / "out", rules)
    assert report["counters"]["search_text_differs_from_other_source"] >= 1


def test_examples_file_has_ids_and_short_heads(raw, tmp_path, rules):
    out = tmp_path / "out"
    ps.build_speeches(raw, out, rules)
    lines = (out / ps.EXAMPLES_FILE).read_text(encoding="utf-8").splitlines()
    assert lines[0] == "group\tspeech_id\thead"
    groups = {ln.split("\t")[0] for ln in lines[1:]}
    assert groups == {ps.REASON_MEETING_INFO, ps.REASON_PROCEDURAL, "kept_long_chair"}
    for ln in lines[1:]:
        _, sid, head = ln.split("\t")
        assert sid.startswith("ISSUE")
        assert len(head) <= rules.example_head_chars


def test_exclusion_summary_command(raw, tmp_path, capsys):
    out = tmp_path / "out"
    assert (
        preprocess.main(
            [
                "speeches",
                "--raw-dir",
                str(raw),
                "--out-dir",
                str(out),
                "--config",
                str(CONFIG),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert preprocess.main(["exclusions", "--out-dir", str(out)]) == 0
    shown = capsys.readouterr().out
    assert "meeting_info\t2" in shown
    assert "procedural_chair\t2" in shown


def test_checks_compare_counts_with_fulltext(raw, tmp_path, rules):
    out = tmp_path / "out"
    ps.build_speeches(raw, out, rules)
    counts = raw / "kokkai" / "counts" / "2026-11-12"
    _write(counts / "2024.json", {"numberOfRecords": 8, "numberOfReturn": 1})
    _write(counts / "2020.json", {"numberOfRecords": 99, "numberOfReturn": 1})
    result = preprocess.run_checks(raw, out)
    y = result["counts_vs_fulltext"]["years"]
    assert y["2024"]["fulltext_including_info"] == 7
    assert y["2024"]["fulltext_excluding_info"] == 6
    assert y["2024"]["diff_counts_minus_including_info"] == 1
    assert y["2024"]["diff_counts_minus_excluding_info"] == 2
    assert "fulltext_including_info" not in y["2020"]
    assert result["meeting"]["image_kinds"] == {"会議録": 1}
    assert result["search"]["records_with_speech_order_0"] == 1
