"""国会側の指標のテスト。作り物の小さなデータだけを使う。"""

from __future__ import annotations

import json
from collections import Counter
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from kokkai_agenda import diet_compare as dc
from kokkai_agenda import diet_index as di
from kokkai_agenda import preprocess_speech as ps

FULLTEXT_FROM = date(2024, 1, 3)  # 水曜。この日を含む週の月曜は2024-01-01


def _rule(tid: str, keywords: list[str], exclude: list[str] | None = None):
    return di.TopicRule(
        tid, tuple(keywords), tuple(sorted(exclude or [], key=lambda w: (-len(w), w)))
    )


# ---------------------------------------------------------------- 照合


def test_match_contains_keyword():
    rule = _rule("a", ["消費税", "軽減税率"])
    assert di.topic_match("消費税を引き上げる", rule)
    assert di.topic_match("軽減税率の対象", rule)
    assert not di.topic_match("所得税の話", rule)


def test_exclude_words_removed_before_matching():
    rule = _rule("bully", ["いじめ"], ["弱い者いじめ"])
    assert not di.topic_match("弱い者いじめはいけない", rule)
    assert di.topic_match("いじめ対策を議論する", rule)
    # 除外語の中のキーワードは数えないが、別の箇所のキーワードは数える。
    assert di.topic_match("弱い者いじめと、学校のいじめ", rule)


def test_removal_does_not_join_neighbors():
    rule = _rule("x", ["あい"], ["う"])
    assert not di.topic_match("あうい", rule)


def test_matching_folds_width_only():
    # 全角の英字は半角の語に一致する。ひらがなとカタカナ、句読点はそろえない。
    rule = _rule("ai", ["生成AI"])
    assert di.topic_match("生成AIの利用", rule)
    assert di.topic_match("生成ＡＩの利用", rule)
    assert di.topic_match("ﾗｲﾄﾞｼｪｱ", _rule("r", ["ライドシェア"]))
    assert not di.topic_match("いじめ", _rule("b", ["イジメ"]))
    assert not di.topic_match("大気汚染、水質", _rule("w", ["汚染水"]))


def test_load_topic_rules_normalizes_keywords(tmp_path: Path):
    p = tmp_path / "topics.yaml"
    p.write_text(
        yaml.safe_dump(
            [{"id": "a", "diet_keywords": ["生成ＡＩ"], "status": "approved"}],
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    assert di.load_topic_rules(p)[0].keywords == ("生成AI",)


def test_load_topic_rules_only_approved(tmp_path: Path):
    p = tmp_path / "topics.yaml"
    p.write_text(
        yaml.safe_dump(
            [
                {
                    "id": "a",
                    "diet_keywords": ["x", "x", "y"],
                    "diet_exclude": [],
                    "status": "approved",
                },
                {
                    "id": "b",
                    "diet_keywords": ["z"],
                    "diet_exclude": ["zz"],
                    "status": "rejected",
                },
            ],
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    rules = di.load_topic_rules(p)
    assert [r.topic_id for r in rules] == ["a"]
    assert rules[0].keywords == ("x", "y")


def test_actual_config_loads():
    rules = di.load_topic_rules(
        Path(__file__).resolve().parents[1] / "config" / "topics.yaml"
    )
    assert len(rules) == 55
    assert sum(1 for r in rules if r.exclude) == 1


# ---------------------------------------------------------------- 作り物の入力


def _speech_id(issue: str, order: int) -> str:
    return f"{issue}_{order:03d}"


# (issue_id, 開催日, 発言: (発言番号, 本文, excluded, n_chars, 検索語))
MEETINGS = {
    # 全文より前（検索の結果だけ）。月曜から金曜までの週。
    "I1": (date(2023, 12, 4), 5),
    "I2": (date(2023, 12, 5), 3),
    # 2023-12-11 の週は会議なし。
    # 全文の始まりの週（2024-01-01の週）の会議。
    "I3": (date(2024, 1, 3), 4),
    # 次の週は会議なし。その次の週に2件。
    "I4": (date(2024, 1, 16), 3),
    "I5": (date(2024, 1, 17), 4),
}
LAST_DAY = date(2024, 1, 21)  # 日曜


def _write_raw(raw: Path) -> None:
    d = raw / "kokkai" / "meeting_list" / "2023-12-01_2024-01-31"
    d.mkdir(parents=True)
    records = []
    for issue, (day, n) in MEETINGS.items():
        speeches = [{"speechID": _speech_id(issue, 0), "speechOrder": 0}]
        speeches[0]["speaker"] = "会議録情報"
        for i in range(1, n + 1):
            speeches.append(
                {"speechID": _speech_id(issue, i), "speechOrder": i, "speaker": "甲"}
            )
        records.append(
            {
                "issueID": issue,
                "date": day.isoformat(),
                "nameOfHouse": "衆議院",
                "nameOfMeeting": "本会議",
                "speechRecord": speeches,
            }
        )
    (d / "0000001.json").write_text(
        json.dumps({"meetingRecord": records}, ensure_ascii=False), encoding="utf-8"
    )
    # 全文は2024-01-03から。ディレクトリ名で全文の始まりを決める。
    (raw / "kokkai" / "meeting" / "2024-01-03_2024-01-31").mkdir(parents=True)
    # 会議の一覧は2023-12-01から2024-01-31までの範囲を取った、という扱い。
    # 末日を LAST_DAY にそろえるため、ディレクトリ名を直す。
    d.rename(d.with_name("2023-12-01_2024-01-21"))


# 発言: (issue, order, 本文, excluded, n_chars, 検索語, 全文か)
SPEECHES = [
    ("I1", 1, "消費税の話です", False, 7, ["消費税"], False),
    ("I1", 2, "消費税と物価高の話", False, 9, ["消費税", "物価高"], False),
    ("I1", 3, "進行です", True, 4, [], False),  # excluded。語を含まない
    (
        "I2",
        1,
        "物価高騰について",
        False,
        8,
        ["物価高"],
        False,
    ),  # 検索には出たが語は違う
    ("I3", 1, "消費税を下げる", False, 7, [], True),
    ("I3", 2, "弱い者いじめの話", False, 8, [], True),
    ("I3", 3, "消費税を議題とします", True, 10, [], True),  # excluded で語を含む
    ("I3", 4, "天気の話", False, 4, [], True),
    ("I4", 1, "いじめの対策と消費税", False, 10, [], True),
    ("I4", 2, "天気", False, 2, [], True),
    ("I4", 3, "消費税消費税", False, 6, [], True),
    ("I5", 1, "雑談", False, 2, [], True),
]


def _write_interim(interim: Path) -> None:
    interim.mkdir(parents=True)
    meta = []
    texts = []
    for issue, order, text, excluded, n, kws, full in SPEECHES:
        day = MEETINGS[issue][0]
        meta.append(
            {
                "speech_id": _speech_id(issue, order),
                "issue_id": issue,
                "meeting_date": day,
                "n_chars": n,
                "excluded": excluded,
                "in_fulltext": full,
                "speech_order": order,
                "matched_keywords": kws,
            }
        )
        texts.append((_speech_id(issue, order), text))
    schema = pa.schema(
        [
            ("speech_id", pa.string()),
            ("issue_id", pa.string()),
            ("meeting_date", pa.date32()),
            ("n_chars", pa.int32()),
            ("excluded", pa.bool_()),
            ("in_fulltext", pa.bool_()),
            ("speech_order", pa.int32()),
            ("matched_keywords", pa.list_(pa.string())),
        ]
    )
    pq.write_table(
        pa.table({f.name: [m[f.name] for m in meta] for f in schema}, schema),
        interim / ps.SPEECHES_FILE,
    )
    pq.write_table(
        pa.table(
            {"speech_id": [t[0] for t in texts], "text": [t[1] for t in texts]},
            ps.TEXT_SCHEMA,
        ),
        interim / ps.TEXT_FILE,
    )


RULES = [
    _rule("tax", ["消費税"]),
    _rule("prices", ["物価高"]),
    _rule("bully", ["いじめ"], ["弱い者いじめ"]),
]


@pytest.fixture
def built(tmp_path: Path):
    raw, interim = tmp_path / "raw", tmp_path / "interim"
    _write_raw(raw)
    _write_interim(interim)
    report = di.build_index(raw, interim, RULES, first_day=date(2023, 12, 4))
    daily = pq.read_table(interim / di.DAILY_FILE).to_pylist()
    weekly = pq.read_table(interim / di.WEEKLY_FILE).to_pylist()
    return raw, interim, report, daily, weekly


def _find(rows, topic, **kw):
    out = [
        r
        for r in rows
        if r["topic_id"] == topic and all(r[k] == v for k, v in kw.items())
    ]
    assert len(out) == 1
    return out[0]


# ---------------------------------------------------------------- 表


def test_all_topics_all_weeks_have_rows(built):
    _, _, report, daily, weekly = built
    # 2023-12-04 の週から、データのある最後の週（2024-01-15）まで。
    weeks = sorted({r["week_start"] for r in weekly})
    assert weeks[0] == date(2023, 12, 4)
    assert weeks[-1] == date(2024, 1, 15)
    assert len(weeks) == 7
    assert len(weekly) == 7 * len(RULES)
    assert report["weekly_rows"] == len(weekly)
    days = (LAST_DAY - date(2023, 12, 4)).days + 1
    assert len(daily) == days * len(RULES)
    assert report["weeks_without_meeting"] == 4


def test_week_starts_monday(built):
    _, _, _, daily, weekly = built
    assert all(r["week_start"].weekday() == 0 for r in weekly)
    assert all(r["week_start"].weekday() == 0 for r in daily)
    # 日曜は前の月曜の週に入る
    sunday = _find(daily, "tax", date=date(2024, 1, 21))
    assert sunday["week_start"] == date(2024, 1, 15)


def test_excluded_speeches_not_in_numerator(built):
    _, _, _, daily, weekly = built
    # I3 は消費税を含む発言が2件あるが、1件は excluded。
    day = _find(daily, "tax", date=date(2024, 1, 3))
    assert day["n_match"] == 1
    assert day["n_chars_match"] == 7
    assert day["n_meetings_touched"] == 1


def test_multiple_keywords_and_topics_counted_once_per_topic(built):
    _, _, _, daily, _ = built
    # I1-002 は消費税と物価高に一致する。税の論点は2件、物価の論点は1件。
    tax = _find(daily, "tax", date=date(2023, 12, 4))
    prices = _find(daily, "prices", date=date(2023, 12, 4))
    assert tax["n_match"] == 2
    assert prices["n_match"] == 1
    # 同じ論点の語を重ねて含む発言は1件。
    dup = _find(daily, "tax", date=date(2024, 1, 16))
    assert dup["n_match"] == 2  # 「いじめの対策と消費税」と「消費税消費税」
    assert dup["n_chars_match"] == 16


def test_exclude_words_in_table(built):
    _, _, _, daily, _ = built
    # I3 の「弱い者いじめの話」は除外語だけなので一致しない。
    assert _find(daily, "bully", date=date(2024, 1, 3))["n_match"] == 0
    assert _find(daily, "bully", date=date(2024, 1, 16))["n_match"] == 1


def test_search_hit_without_the_word_is_not_counted(built):
    _, _, _, daily, _ = built
    # I2-001 は検索には出たが本文は「物価高騰」。「物価高」を含むので一致する。
    # 一方、検索に出ただけでは数えず、本文の照合で決める。
    assert _find(daily, "prices", date=date(2023, 12, 5))["n_match"] == 1


def test_missing_week_is_null_but_zero_match_week_is_zero(built):
    _, _, _, daily, weekly = built
    # 会議のない週: 割合は欠測。件数は0。
    no_meeting = _find(weekly, "tax", week_start=date(2023, 12, 11))
    assert no_meeting["n_meetings"] == 0
    assert no_meeting["n_match"] == 0
    for col in (
        "share_speeches_all",
        "share_speeches_substantive",
        "share_chars",
        "share_meetings",
    ):
        assert no_meeting[col] is None
    # 会議はあったが一致が0の週: 割合は0。
    zero = _find(weekly, "prices", week_start=date(2024, 1, 15))
    assert zero["n_meetings"] == 2
    assert zero["n_match"] == 0
    assert zero["share_speeches_all"] == 0.0
    assert zero["share_meetings"] == 0.0
    # 日次も同じ。会議のない日は欠測、会議があって一致のない日は0。
    assert _find(daily, "tax", date=date(2023, 12, 6))["share_speeches_all"] is None
    assert _find(daily, "prices", date=date(2024, 1, 17))["share_speeches_all"] == 0.0


def test_denominators(built):
    _, _, _, daily, weekly = built
    w = _find(weekly, "tax", week_start=date(2023, 12, 4))
    # I1 は発言5件、I2 は3件（会議録情報を除く）。
    assert w["n_speeches_all"] == 8
    assert w["n_meetings"] == 2
    assert w["n_meeting_days"] == 2
    assert w["n_match"] == 2
    assert w["share_speeches_all"] == 2 / 8
    assert w["share_meetings"] == 0.5  # 税の語に触れたのは I1 だけ
    # 全文より前は実質的な分母が欠測。0ではない。
    assert w["n_speeches_substantive"] is None
    assert w["n_chars_substantive"] is None
    assert w["share_speeches_substantive"] is None
    assert w["share_chars"] is None
    assert _find(daily, "tax", date=date(2023, 12, 4))["n_speeches_substantive"] is None


def test_substantive_denominator_only_in_fulltext_period(built):
    _, _, _, daily, weekly = built
    # 2024-01-03 は全文の始まりの日。その日の分母は入る。
    d = _find(daily, "tax", date=date(2024, 1, 3))
    # I3 の excluded でない発言は 1, 2, 4 の3件、文字数は 7+8+4。
    assert d["n_speeches_substantive"] == 3
    assert d["n_chars_substantive"] == 19
    assert d["share_speeches_substantive"] == 1 / 3
    assert d["share_chars"] == 7 / 19
    # 全文の始まりが週の途中（水曜）なので、その週の週次の分母は欠測にする。
    partial = _find(weekly, "tax", week_start=date(2024, 1, 1))
    assert partial["n_speeches_substantive"] is None
    assert partial["share_speeches_substantive"] is None
    assert partial["share_chars"] is None
    assert partial["n_speeches_all"] == 4  # 全発言数は全期間で使える
    # 全文の期間に丸ごと入る週は値が入る。
    whole = _find(weekly, "tax", week_start=date(2024, 1, 15))
    assert (
        whole["n_speeches_substantive"] == 4
    )  # I4: 3件、I5: 1件、いずれも excluded でない
    # 全文の期間で会議のない週は、分母は0、割合は欠測。
    quiet = _find(weekly, "tax", week_start=date(2024, 1, 8))
    assert quiet["n_speeches_substantive"] == 0
    assert quiet["share_speeches_substantive"] is None


def test_meetings_touched_counted_once_per_meeting(built):
    _, _, _, daily, weekly = built
    w = _find(weekly, "tax", week_start=date(2024, 1, 15))
    # I4 で2件一致するが、論点に触れた会議は1つ。
    assert w["n_match"] == 2
    assert w["n_meetings_touched"] == 1
    assert w["n_meetings"] == 2
    assert w["share_meetings"] == 0.5


def test_no_numerator_over_denominator(built):
    _, _, report, daily, weekly = built
    assert report["rows_with_numerator_over_denominator"] == 0
    for r in weekly:
        assert r["n_match"] <= r["n_speeches_all"]


def test_same_input_gives_same_bytes(tmp_path: Path):
    raw = tmp_path / "raw"
    _write_raw(raw)
    digests = []
    for name in ("a", "b"):
        interim = tmp_path / name
        _write_interim(interim)
        di.build_index(raw, interim, RULES, first_day=date(2023, 12, 4))
        digests.append(
            [(interim / f).read_bytes() for f in (di.DAILY_FILE, di.WEEKLY_FILE)]
        )
    assert digests[0] == digests[1]


def test_first_day_must_be_monday():
    with pytest.raises(ValueError):
        di.build_rows(
            RULES,
            di.Hits.empty(),
            di.DayTotals({}, {}, {}, {}),
            first_day=date(2024, 1, 3),
            last_day=date(2024, 1, 10),
            fulltext_from=None,
        )


def test_ratio_never_fills_zero_for_missing_denominator():
    assert di.ratio(0, None) is None
    assert di.ratio(0, 0) is None
    assert di.ratio(0, 5) == 0.0


# ---------------------------------------------------------------- 比較


def test_classify_api_only():
    assert dc.classify_api_only("生成AI", None, 0) == dc.CAT_INFO
    assert dc.classify_api_only("生成AI", None, 3) == dc.CAT_NO_TEXT
    assert dc.classify_api_only("生成AI", "生成ＡＩの話", 3) == dc.CAT_WIDTH
    assert dc.classify_api_only("サイバー", "さいばーの話", 3) == dc.CAT_KANA
    assert dc.classify_api_only("汚染水", "大気汚染、水質", 3) == dc.CAT_PUNCT
    assert dc.classify_api_only("汚染水", "まったく別", 3) == dc.CAT_UNEXPLAINED


def test_compare_counts_both_api_only_and_local_only():
    meta = {
        "a": di.SpeechMeta("I", date(2024, 1, 3), 5, False, True, 1, ("消費税",)),
        "b": di.SpeechMeta("I", date(2024, 1, 3), 5, False, True, 2, ("消費税",)),
        "c": di.SpeechMeta("I", date(2024, 1, 3), 5, False, True, 3, ()),
        "d": di.SpeechMeta("I", date(2024, 1, 3), 5, True, True, 0, ("消費税",)),
        # 期間の外
        "e": di.SpeechMeta("J", date(2023, 12, 1), 5, False, False, 1, ("消費税",)),
    }
    texts = [
        ("a", "消費税の話"),  # 両方
        ("b", "消費ｔａｘ"),  # APIだけ（語を含まない）
        ("c", "消費税を下げる"),  # 手元だけ
        ("e", "消費税"),  # 期間外は数えない
    ]
    result = dc.compare(
        texts,
        meta,
        [_rule("tax", ["消費税"])],
        period_from=date(2024, 1, 3),
        period_until=date(2024, 1, 31),
    )
    assert result["all_speeches"] == {"both": 1, "api_only": 2, "local_only": 1}
    # d は発言番号0で本文の表にない。分子には入らない。
    assert result["counted_speeches"] == {"both": 1, "api_only": 1, "local_only": 1}
    cats = result["api_only_by_category"]
    assert cats[dc.CAT_INFO] == 1
    assert cats[dc.CAT_UNEXPLAINED] == 1
    assert result["local_only_share_of_local_matches"] == 0.5


def test_search_completeness(tmp_path: Path):
    kokkai = tmp_path / "kokkai"
    kokkai.mkdir()
    pages = [
        ("語", "2024-01-01", "p1", 150, 100),
        ("語", "2024-01-01", "p2", 150, 50),
        ("別", "2024-01-01", "q1", 120, 100),
    ]
    lines = [
        json.dumps(
            {
                "event": "page",
                "endpoint": "speech",
                "keyword": k,
                "from": f,
                "path": p,
                "number_of_records": n,
                "number_of_return": r,
            },
            ensure_ascii=False,
        )
        for k, f, p, n, r in pages
    ]
    (kokkai / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = dc.search_completeness(tmp_path)
    assert out["keyword_years"] == 2
    assert out["incomplete_keyword_years"] == 1
    assert "別|2024-01-01" in out["incomplete"]


def test_scan_hits_counts_stats():
    meta = {
        "a": di.SpeechMeta("I", date(2024, 1, 3), 5, False, True, 1, ()),
        "b": di.SpeechMeta("I", date(2024, 1, 3), 5, True, True, 2, ()),
    }
    stats: Counter = Counter()
    hits = di.scan_hits(
        [("a", "消費税"), ("b", "消費税"), ("zz", "消費税")], meta, RULES, stats
    )
    assert hits.n == {("tax", date(2024, 1, 3)): 1}
    assert stats["texts_excluded_skipped"] == 1
    assert stats["text_without_meta"] == 1
