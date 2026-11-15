import datetime as dt
import math

import pytest

from kokkai_agenda import diet_index as di
from kokkai_agenda import validity as v

# ---------------------------------------------------------------- 統計の部品


def test_wilson_matches_known_values():
    lo, hi = v.wilson_interval(91, 150)
    assert lo == pytest.approx(0.5268, abs=1e-4)
    assert hi == pytest.approx(0.6812, abs=1e-4)
    lo, hi = v.wilson_interval(4, 5)
    assert lo == pytest.approx(0.3755, abs=1e-4)
    assert hi == pytest.approx(0.9638, abs=1e-4)


def test_wilson_edges():
    assert v.wilson_interval(0, 0) is None
    lo, hi = v.wilson_interval(15, 15)
    assert hi == 1.0 and 0.79 < lo < 0.80
    lo, hi = v.wilson_interval(0, 10)
    assert lo == 0.0 and hi > 0
    with pytest.raises(ValueError):
        v.wilson_interval(3, 2)


def test_kappa_hand_computed():
    # 一致 3/4、偶然の一致 (2*1 + 2*3)/16 = 0.5 → (0.75-0.5)/(1-0.5) = 0.5
    assert v.cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    assert v.cohen_kappa([2, 1, 0], [2, 1, 0]) == pytest.approx(1.0)
    # 3段階: a = 2,2,1,0、b = 2,1,1,0。po = 3/4。
    # pe = (2*1 + 1*2 + 1*1)/16 = 5/16。κ = (12/16 - 5/16)/(11/16) = 7/11
    assert v.cohen_kappa([2, 2, 1, 0], [2, 1, 1, 0]) == pytest.approx(7 / 11)


def test_kappa_undefined_when_one_category():
    assert v.cohen_kappa([1, 1, 1], [1, 1, 1]) is None
    assert v.cohen_kappa([], []) is None


def test_confusion_rows_are_first_labeler():
    m = v.confusion([2, 2, 1, 0], [2, 1, 1, 0], (2, 1, 0))
    assert m == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]


def test_weighted_recall_and_precision():
    pos = [True, True, False, True]
    pred = [True, False, True, False]
    w = [10.0, 100.0, 5.0, 1000.0]
    assert v.weighted_recall(pos, pred, w) == pytest.approx(10 / 1110)
    assert v.weighted_precision(pos, pred, w) == pytest.approx(10 / 15)
    assert v.weighted_recall([False], [True], [1.0]) is None
    assert v.weighted_precision([True], [False], [1.0]) is None


def test_pearson():
    assert v.pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert v.pearson([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert v.pearson([1, 1, 1], [1, 2, 3]) is None
    assert v.pearson([1], [1]) is None


# ---------------------------------------------------------------- 作り物の標本


def item(iid, stratum, weight, kw, topic="t1", sample_set="main", sim=None, r2=False):
    return v.Item(iid, topic, stratum, sample_set, weight, kw, sim, r2)


def toy_items():
    # 層A 4件（重み10）、層B 2件（重み50）、層C 2件（重み1000）。
    return [
        item("a1", "A", 10, True, sim=0.9),
        item("a2", "A", 10, True, sim=0.7),
        item("a3", "A", 10, True, sim=0.9),
        item("a4", "A", 10, True, sim=0.9),
        item("b1", "B", 50, False, sim=0.85),
        item("b2", "B", 50, False, sim=0.85),
        item("c1", "C", 1000, False, sim=0.1),
        item("c2", "C", 1000, False, sim=None),
    ]


def test_metric_row_precision_from_stratum_a_and_weighted_recall():
    labels = {"a1": 2, "a2": 1, "a3": 0, "a4": 2, "b1": 2, "b2": 0, "c1": 0, "c2": 0}
    r = v.metric_row(toy_items(), labels, v.CRITERIA["21"])
    assert (r["n_match"], r["n_match_positive"]) == (4, 3)
    assert r["precision"] == pytest.approx(0.75)
    assert r["precision_w"] == pytest.approx(0.75)
    # 正例: a1, a2, a4（各10）、b1（50）。一致は層Aの30。
    assert r["recall_w"] == pytest.approx(30 / 80)
    # 層Cの1件が正例だったら 30 / (80 + 1000)
    assert r["recall_w_if_one_more_C"] == pytest.approx(30 / 1080)
    assert r["pos_C"] == 0 and r["weight_C"] == 1000
    assert r["meets_precision"] is False and r["meets_recall"] is False

    r2 = v.metric_row(toy_items(), labels, v.CRITERIA["2"])
    assert r2["n_match_positive"] == 2
    assert r2["recall_w"] == pytest.approx(20 / 70)


def test_metric_row_drops_unlabeled_and_uses_given_predictions():
    labels = {"a1": 2, "b1": 2}
    pred = {"a1": False, "b1": True}
    r = v.metric_row(toy_items(), labels, v.CRITERIA["21"], pred)
    assert r["n_items"] == 2
    assert r["precision"] == pytest.approx(1.0)
    assert r["recall_w"] == pytest.approx(50 / 60)


def test_embedding_metrics_threshold_and_stratum_b():
    labels = {"a1": 2, "a2": 1, "a3": 0, "a4": 2, "b1": 2, "b2": 0, "c1": 0, "c2": 0}
    topics = [v.TopicInfo("t1", "甲", "分野", True, True)]
    (row,) = v.embedding_metrics(toy_items(), labels, {"t1": 0.8}, topics)
    # 閾値以上: a1, a3, a4, b1, b2（a2 は0.7、c2 は欠測で閾値以上としない）
    assert row["n_above"] == 5
    assert row["precision_w_21"] == pytest.approx((10 + 10 + 50) / (30 + 100))
    assert row["recall_w_21"] == pytest.approx(70 / 80)
    assert (row["B_positive_21"], row["n_B"]) == (1, 2)


def test_agreement_three_kappas():
    items = [item(f"i{k}", "A", 1, True) for k in range(4)]
    a = {"i0": 2, "i1": 2, "i2": 1, "i3": 0}
    b = {"i0": 2, "i1": 1, "i2": 1, "i3": 0}
    res, conf = v.agreement(items, a, b)
    assert res["n"] == 4
    assert res["kappa_3"] == pytest.approx(7 / 11)
    # 2対それ以外: a=1,1,0,0 b=1,0,0,0 → 0.5
    assert res["kappa_2_vs_rest"] == pytest.approx(0.5)
    # 2と1対0: a=1,1,1,0 b=1,1,1,0 → 1
    assert res["kappa_21_vs_0"] == pytest.approx(1.0)
    assert conf == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]


def test_stability_without_round2():
    items = [item("i1", "A", 1, True, r2=True), item("i2", "B", 1, False)]
    labels = {("i1", 1): {"label": 2, "unsure": False}}
    res = v.stability(items, labels)
    assert res == {"status": "no_round2", "n_planned": 1, "n_round2": 0}


def test_stability_with_round2():
    items = [item("i1", "A", 1, True, r2=True), item("i2", "B", 1, False, r2=True)]
    labels = {
        ("i1", 1): {"label": 2, "unsure": False},
        ("i2", 1): {"label": 0, "unsure": False},
        ("i1", 2): {"label": 2, "unsure": False},
        ("i2", 2): {"label": 0, "unsure": False},
    }
    res = v.stability(items, labels)
    assert res["status"] == "done"
    assert res["n"] == 2 and res["kappa_3"] == pytest.approx(1.0)


def test_read_labels_accepts_bom(tmp_path):
    p = tmp_path / "labels_x.csv"
    p.write_text(
        "﻿item_id,label,unsure,reason,labeled_at,round\n"
        "i0001,2,1,迷った,2026-11-14T00:00:00+09:00,1\n"
        "i0001,1,0,,2026-11-18T00:00:00+09:00,2\n",
        encoding="utf-8",
    )
    got = v.read_labels(p)
    assert got[("i0001", 1)] == {"label": 2, "unsure": True}
    assert got[("i0001", 2)]["label"] == 1
    assert v.read_labels(tmp_path / "none.csv") == {}


# ---------------------------------------------------------------- 単独の「AI」


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("AIの活用", True),
        ("生成AIを使う", True),
        ("(AI)", True),
        ("AI", True),
        ("AIS（船舶自動識別装置）", False),
        ("DAISY図書", False),
        ("JAIPの報告", False),
        ("aiは小文字", False),
        ("MAIL", False),
    ],
)
def test_standalone_ai(text, expected):
    assert v.has_standalone_ai(text) is expected


def test_standalone_ai_after_nfkc():
    assert v.has_standalone_ai(di.normalize("生成ＡＩ")) is True
    assert v.has_standalone_ai(di.normalize("ＡＩＳ")) is False


RULE = di.TopicRule("ai", ("人工知能", "生成AI", "AI"), ("USAID", "AIIB"))


def test_ai_false_match_classification():
    n = di.normalize
    assert v.is_ai_false_match(n("ＡＩＳの搭載を義務づける"), RULE) is True
    assert v.is_ai_false_match(n("ＡＩの規制とＡＩＳ"), RULE) is False
    assert v.is_ai_false_match(n("人工知能の研究"), RULE) is False
    # 除外語を取り除くと一致しない発言は数えない
    assert v.is_ai_false_match(n("ＵＳＡＩＤの支援"), RULE) is None
    assert v.is_ai_false_match(n("関係のない発言"), RULE) is None
    # 除外語の跡は英字ではないので、隣の「AI」は単独として数える
    assert v.is_ai_false_match(n("AIIB AI"), RULE) is False


def test_ai_false_matches_by_year_skips_excluded_and_out_of_range():
    texts = [
        ("s1", "ＡＩＳの搭載"),
        ("s2", "ＡＩの規制"),
        ("s3", "ＡＩＳの搭載"),  # excluded
        ("s4", "ＡＩＳの搭載"),  # 期間外
        ("s5", "人工知能"),
        ("s6", "メタデータがない ＡＩＳ"),
    ]
    meta = {
        "s1": (dt.date(2016, 3, 1), False),
        "s2": (dt.date(2016, 4, 1), False),
        "s3": (dt.date(2016, 5, 1), True),
        "s4": (dt.date(2015, 12, 31), False),
        "s5": (dt.date(2024, 1, 10), False),
    }
    got = v.ai_false_matches(texts, meta, RULE)
    assert got == {2016: [2, 1], 2024: [1, 0]}


# ---------------------------------------------------------------- 閲覧数


def test_compare_sets():
    w = [dt.date(2020, 1, 6) + dt.timedelta(weeks=k) for k in range(10)]
    full = {w[0], w[3], w[6]}
    other = {w[0], w[4], w[9]}
    r = v.compare_sets(full, other)
    assert (r["n_common"], r["n_lost"], r["n_new"]) == (1, 2, 2)
    assert r["jaccard"] == pytest.approx(1 / 5)
    assert r["retained"] == pytest.approx(1 / 3)
    # w[3] は w[4] と1週ずれ
    assert r["retained_pm1"] == pytest.approx(2 / 3)
    assert v.compare_sets(set(), set())["jaccard"] is None


def test_topic_correlations_uses_common_weeks_and_fields():
    w0 = dt.date(2020, 1, 6)
    weeks = [w0 + dt.timedelta(weeks=k) for k in range(60)]
    s1 = {w: float(i) for i, w in enumerate(weeks)}
    s2 = {w: float(i) ** 1.5 for i, w in enumerate(weeks) if i != 10}
    s3 = {w: math.sin(i) for i, w in enumerate(weeks)}
    rows = v.topic_correlations(
        {"x": s1, "y": s2, "z": s3}, {"x": "f1", "y": "f1", "z": "f2"}, min_weeks=52
    )
    xy = next(r for r in rows if (r["topic_a"], r["topic_b"]) == ("x", "y"))
    assert xy["same_field"] is True
    assert xy["n_level"] == 59
    # y の10週目が欠けるので、差は9週目→10週目と10週目→11週目が作れない
    assert xy["n_diff"] == 57
    assert xy["corr_level"] > 0.9
    summary = v.correlation_summary(rows)
    assert {(s["pairs"], s["kind"]) for s in summary} == {
        ("different_field", "level"),
        ("different_field", "diff"),
        ("same_field", "level"),
        ("same_field", "diff"),
    }


TW = [dt.date(2020, 1, 6) + dt.timedelta(weeks=k) for k in range(6)]


def test_trends_log_scales_max_to_100_then_adds_one():
    g = v.trends_log({TW[0]: 0.0, TW[1]: 5.0, TW[2]: None, TW[3]: 10.0})
    assert set(g) == {TW[0], TW[1], TW[3]}  # 欠測の週は使わない
    assert g[TW[0]] == pytest.approx(math.log(1))
    assert g[TW[1]] == pytest.approx(math.log(51))
    assert g[TW[3]] == pytest.approx(math.log(101))
    # 定数倍しても、最大を100にそろえるので G は同じ
    g2 = v.trends_log({TW[0]: 0.0, TW[1]: 0.25, TW[2]: None, TW[3]: 0.5})
    assert g2 == pytest.approx(g)


def test_trends_log_undefined_when_all_zero_or_empty():
    assert v.trends_log({TW[0]: 0.0, TW[1]: 0.0, TW[2]: None}) is None
    assert v.trends_log({TW[0]: None}) is None
    assert v.trends_log({}) is None


def test_scale_invariance_holds_before_adding_one_only():
    """そろえずに1を足すと、定数倍で相関が変わる。そろえれば変わらない。"""
    a = {w: float(k) for k, w in enumerate(TW)}
    x = {w: [0.0, 1.0, 3.0, 2.0, 8.0, 5.0][k] for k, w in enumerate(TW)}
    big = {w: 40 * val for w, val in x.items()}

    def corr_plain(series):
        ws = sorted(series)
        return v.pearson([a[w] for w in ws], [math.log(series[w] + 1) for w in ws])

    # 1を足す前の log(c·x) は c に依存しないが、log(x+1) は c で変わる
    assert corr_plain(x) != pytest.approx(corr_plain(big))
    names = {"t": "甲"}
    r1 = v.trends_correlations({"t": a}, {"t": x}, names, {"t": True}, TW, 2)[0]
    r2 = v.trends_correlations({"t": a}, {"t": big}, names, {"t": True}, TW, 2)[0]
    assert r1["corr_level"] == pytest.approx(r2["corr_level"])
    assert r1["corr_dev"] == pytest.approx(r2["corr_dev"])
    assert r1["trends_max_raw"] == 8.0 and r2["trends_max_raw"] == 320.0
    assert r1["n_zero_weeks"] == 1


def test_trends_correlations_common_weeks_and_undefined():
    a = {w: float(k) for k, w in enumerate(TW) if k != 1}  # A が欠ける週
    x = {w: float(k + 1) for k, w in enumerate(TW)}
    x[TW[2]] = None  # Trends が欠ける週
    zero = {w: 0.0 for w in TW}
    names = {"t": "甲", "z": "乙", "n": "丙"}
    rows = v.trends_correlations(
        {"t": a, "z": a, "n": a},
        {"t": x, "z": zero},
        names,
        {"t": True, "z": False},
        TW,
        1,
    )
    t, z, n = rows
    assert t["n_weeks_level"] == 4 and t["corr_level"] > 0.9
    assert t["below_level"] is False
    # ずれ（基準1週）は、A は TW[3..5] のうち TW[3] 以降、G は TW[4], TW[5]
    assert t["n_weeks_dev"] == 2
    assert z["corr_dev"] is None and z["not_linked"] is None and z["n_weeks_dev"] == 0
    assert z["n_zero_weeks"] == 6 and z["trends_all_windows_linked"] is False
    assert n["corr_level"] is None and n["trends_max_raw"] is None


W40 = [dt.date(2018, 1, 1) + dt.timedelta(weeks=k) for k in range(40)]


def test_deviations_use_only_previous_weeks_and_skip_missing():
    s = {w: float(k) for k, w in enumerate(W40[:12])}
    s[W40[5]] = 100.0
    d = v.deviations(s, W40[:12], 3)
    # 週3: 0,1,2 の中央1 → 3-1
    assert d[W40[3]] == pytest.approx(2.0)
    # 週5 の値は100、基準は週2〜4（2,3,4）の中央3。その週より前だけを使う
    assert d[W40[5]] == pytest.approx(97.0)
    # 週6: 基準 3,4,100 の中央4
    assert d[W40[6]] == pytest.approx(2.0)
    assert W40[0] not in d and W40[2] not in d
    s2 = dict(s)
    s2[W40[7]] = None
    d2 = v.deviations(s2, W40[:12], 3)
    # 週7 そのものと、週7 を基準に含む週8〜10 は定義しない
    assert all(W40[k] not in d2 for k in (7, 8, 9, 10)) and W40[11] in d2


def test_deviations_ignore_weeks_outside_given_period():
    s = {w: 1.0 for w in W40}
    s[W40[0]] = 50.0  # 期間より前の週
    d = v.deviations(s, W40[1:10], 3)
    assert min(d) == W40[4]
    assert all(x == pytest.approx(0.0) for x in d.values())


def test_opposite_trends_same_peaks_level_negative_deviation_positive():
    peaks = {8, 17, 26, 33}
    a = {w: -0.05 * k + (2.0 if k in peaks else 0.0) for k, w in enumerate(W40)}
    g = {w: 0.05 * k + (1.0 if k in peaks else 0.0) for k, w in enumerate(W40)}
    graw = {w: math.exp(x) for w, x in g.items()}  # trends_log の前の値
    row = v.trends_correlations({"t": a}, {"t": graw}, {"t": "甲"}, {}, W40, 8)[0]
    assert row["corr_level"] < 0
    assert row["corr_dev"] > 0.5
    assert row["not_linked"] is False and row["below_level"] is True


def test_trend_checks_counts():
    a = {w: -0.01 * k for k, w in enumerate(W40)}
    g = {w: math.exp(0.02 * k) for k, w in enumerate(W40)}
    rows, s = v.trends_trend_checks(
        {"t": a}, {"t": g}, {"t": {W40[20], W40[2]}}, W40, 8, edge_weeks=10
    )
    assert s["n_a_down"] == 1 and s["n_g_up"] == 1
    assert s["n_shock_weeks"] == 2 and s["n_shock_g_dev_defined"] == 1
    assert s["n_shock_g_dev_positive"] == 1


def test_trends_recheck(tmp_path):
    orig = tmp_path / "orig"
    re_ = tmp_path / "recheck"
    orig.mkdir()
    re_.mkdir()
    head = "カテゴリ: すべてのカテゴリ\n\n週,x: (日本)\n"
    (orig / "t1_2016-01-01_2020-12-31.csv").write_text(
        head + "2016-01-03,10\n2016-01-10,20\n2016-01-17,<1\n", encoding="utf-8"
    )
    (re_ / "t1_2016-01-01_2020-12-31.csv").write_text(
        head + "2016-01-03,12\n2016-01-10,20\n2016-01-17,0\n", encoding="utf-8"
    )
    (re_ / "t2_2016-01-01_2020-12-31.csv").write_text(head, encoding="utf-8")
    rows = v.trends_recheck(orig, re_)
    assert rows[0]["n_weeks"] == 3
    assert rows[0]["mean_abs_diff"] == pytest.approx((2 + 0 + 0.5) / 3)
    assert rows[0]["rel_abs_diff"] == pytest.approx(2.5 / 30.5)
    assert rows[0]["n_exact"] == 1
    assert rows[1] == {"file": "t2_2016-01-01_2020-12-31.csv", "status": "no_original"}
    assert v.trends_recheck(orig, tmp_path / "none") == []


def test_trends_recheck_skips_logs_and_flags_window_mismatch(tmp_path):
    orig = tmp_path / "orig"
    re_ = tmp_path / "recheck"
    orig.mkdir()
    re_.mkdir()
    body = "週,x: (日本)\n2024-01-07,10\n2024-01-14,20\n"
    (orig / "t1_2024-01-01_2026-11-12.csv").write_text(body, encoding="utf-8")
    (orig / "t1_2016-01-01_2020-12-31.csv").write_text(body, encoding="utf-8")
    (re_ / "t1_2024-01-01_2026-11-15.csv").write_text(body, encoding="utf-8")
    (re_ / "t1_2016-01-01_2020-12-31.csv").write_text(body, encoding="utf-8")
    (re_ / "export_log.csv").write_text("topic_id,file\nt1,x.csv\n", encoding="utf-8")
    (re_ / "windows.json").write_text("{}", encoding="utf-8")
    rows = v.trends_recheck(orig, re_)
    assert [r["file"] for r in rows] == [
        "t1_2016-01-01_2020-12-31.csv",
        "t1_2024-01-01_2026-11-15.csv",
    ]
    assert rows[0]["status"] == "ok" and rows[0]["corr"] == pytest.approx(1.0)
    assert rows[1] == {
        "file": "t1_2024-01-01_2026-11-15.csv",
        "status": "window_mismatch",
        "original": "t1_2024-01-01_2026-11-12.csv",
    }
    assert "corr" not in rows[1]


def test_shock_trigger_summary(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text(
        "rank,topic_id,category\n1,a,災害・事故\n2,b,不明\n3,a,海外の出来事\n"
        "4,c,国内の政策・政治の動き\n",
        encoding="utf-8",
    )
    s = v.shock_trigger_summary(p)
    assert s["n"] == 4 and s["n_explained"] == 3
    assert s["n_outside_politics"] == 2 and s["n_outside_politics_topics"] == 1
