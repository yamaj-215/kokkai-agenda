import datetime as dt
import math

import numpy as np
import pytest

from kokkai_agenda import rq1

# ---------------------------------------------------------------- 系列


def test_attention_dev_needs_all_nine_values():
    a = [float(i) for i in range(10)]
    d = rq1.attention_dev(a, 8)
    assert d[:8] == [None] * 8
    assert d[8] == 8 - 3.5  # 直前8週 0..7 の中央は3.5
    a[3] = None
    d = rq1.attention_dev(a, 8)
    assert d[8] is None and d[9] is None  # 基準の週に欠測がある
    assert d[3] is None


def test_diet_dev_counts_meeting_weeks_only():
    # 会議のない週（None）は飛ばし、前の会議のあった3週の中央を引く。
    y = [1.0, None, 2.0, 3.0, None, 10.0, None, 4.0]
    d = rq1.diet_dev(y, 3)
    assert d == [None, None, None, None, None, 10.0 - 2.0, None, 4.0 - 3.0]
    # 欠測を0で埋めていない（会議のない週はずれも None）。
    assert d[1] is None and d[4] is None


# ---------------------------------------------------------------- 相互相関


def test_peak_at_k2_when_diet_lags_attention_by_two_weeks():
    rng = np.random.default_rng(1)
    x = rng.normal(size=300)
    adev = list(x)
    ydev = [None, None] + list(x[:-2] + 0.3 * rng.normal(size=298))
    rows = rq1.cross_correlations(adev, ydev)
    pk = rq1.classify_peak(rows)
    assert pk["peak_k"] == 2
    assert pk["class"] == rq1.CLASS_ATT


def test_diet_leading_and_same_week():
    rng = np.random.default_rng(2)
    x = rng.normal(size=300)
    ydev = list(x)
    adev = [None] + list(x[:-1])  # 注目が国会より1週遅い
    assert rq1.classify_peak(rq1.cross_correlations(adev, ydev))["class"] == (
        rq1.CLASS_DIET
    )
    assert rq1.classify_peak(rq1.cross_correlations(list(x), list(x)))["peak_k"] == 0


def test_unrelated_series_has_no_peak():
    rng = np.random.default_rng(3)
    adev = list(rng.normal(size=400))
    ydev = list(rng.normal(size=400))
    pk = rq1.classify_peak(rq1.cross_correlations(adev, ydev))
    assert pk["class"] == rq1.CLASS_NONE
    assert pk["peak_corr"] <= 2 / math.sqrt(pk["peak_n"])


def test_k_with_few_pairs_is_dropped_and_ties():
    adev = [float(i * i % 7) for i in range(55)]
    ydev = [float(i * i % 11) for i in range(55)]
    ks = {r["k"] for r in rq1.cross_correlations(adev, ydev)}
    # 組が52以上になる k だけ（k=3 は52組、k=4 は51組で出さない）。
    assert ks == set(range(-3, 4))
    # 同じ相関なら |k| の小さいほう、次に k の小さいほう。
    rows = [
        {"k": -2, "n": 100, "corr": 0.5},
        {"k": 2, "n": 100, "corr": 0.5},
        {"k": 1, "n": 100, "corr": 0.4},
    ]
    assert rq1.classify_peak(rows)["peak_k"] == -2
    assert rq1.classify_peak([])["class"] == rq1.CLASS_UNDEF


# ---------------------------------------------------------------- グレンジャー型


def _series(tid, n, meeting, a, y):
    d0 = dt.date(2020, 1, 6)
    return rq1.TopicSeries(
        tid, [d0 + dt.timedelta(weeks=i) for i in range(n)], a, y, meeting
    )


def test_granger_rows_skip_weeks_without_meetings():
    # 週1と週4は会議がない。過去2期は会議のあった週の並びで数える。
    meeting = [True, False, True, True, False, True]
    a = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
    y = [0.0, None, 2.0, 3.0, None, 5.0]
    s = _series("x", 6, meeting, a, y)
    ys, xs, units, times, dropped = rq1.granger_rows([s], 2, "diet")
    # 会議の位置は 0,2,3,5。2期の過去がそろうのは位置3と5。
    assert ys == [3.0, 5.0]
    assert xs[0] == [2.0, 0.0, 12.0, 10.0]
    assert xs[1] == [3.0, 2.0, 13.0, 12.0]
    assert times == [s.times[3], s.times[5]]
    assert dropped == 2


def test_granger_rows_drop_missing():
    meeting = [True] * 5
    a = [1.0, None, 3.0, 4.0, 5.0]
    y = [1.0, 2.0, 3.0, 4.0, 5.0]
    s = _series("x", 5, meeting, a, y)
    ys, xs, *_ = rq1.granger_rows([s], 1, "diet")
    # 位置2は注目の過去（位置1）が欠測で落ちる。位置1の結果は国会側なので残る。
    assert ys == [2.0, 4.0, 5.0]
    ys, xs, *_ = rq1.granger_rows([s], 1, "attention")
    # 結果が注目のとき、位置1（結果が欠測）と位置2（過去が欠測）が落ちる。
    assert ys == [4.0, 5.0]


def test_cluster_se_matches_dummy_regression():
    # 3論点×4時点、説明変数1つ。手で作ったダミー変数の回帰と比べる。
    unit = ["a"] * 4 + ["b"] * 4 + ["c"] * 4
    time = [0, 1, 2, 3] * 3
    x = np.array([1.0, 2.0, 0.5, 3.0, 2.0, 1.0, 4.0, 0.0, 1.5, 2.5, 3.5, 1.0])
    y = np.array([2.0, 3.5, 1.0, 5.0, 4.1, 2.2, 7.9, 0.3, 2.0, 5.5, 6.0, 1.9])
    fit = rq1.twfe_cluster(y, x[:, None], unit, time)

    D = np.column_stack(
        [x]
        + [np.array([u == g for u in unit], float) for g in "abc"]
        + [np.array([t == s for t in time], float) for s in (1, 2, 3)]
    )
    beta, *_ = np.linalg.lstsq(D, y, rcond=None)
    assert fit.coef[0] == pytest.approx(beta[0], rel=1e-9)
    e = y - D @ beta
    # FWL: 固定効果を取り除いた x で、クラスタごとのスコアを足す。
    Dfe = D[:, 1:]
    xt = x - Dfe @ np.linalg.lstsq(Dfe, x, rcond=None)[0]
    bread = 1 / (xt @ xt)
    meat = sum(
        (xt[[u == g for u in unit]] @ e[[u == g for u in unit]]) ** 2 for g in "abc"
    )
    n, g, k = 12, 3, 1 + 4 - 1
    c = g / (g - 1) * (n - 1) / (n - k)
    assert fit.vcov[0, 0] == pytest.approx(c * bread * meat * bread, rel=1e-8)
    assert fit.n_clusters == 3 and fit.n_time == 4 and fit.k_dof == 4

    w = rq1.wald(fit, [0])
    assert w["f_stat"] == pytest.approx(fit.coef[0] ** 2 / fit.vcov[0, 0])
    assert w["df1"] == 1 and w["df2"] == 2


# ---------------------------------------------------------------- 生存時間


def test_kaplan_meier_by_hand():
    times = [1, 2, 2, 3, 3]
    events = [True, True, False, True, False]
    km = {r["t"]: r for r in rq1.kaplan_meier(times, events, horizon=4)}
    assert km[0]["survival"] == 1.0
    assert km[1]["survival"] == pytest.approx(0.8)
    # 時点2: リスク集合4（打ち切りの1件も入る）、出来事1。
    assert km[2]["n_risk"] == 4 and km[2]["n_censor"] == 1
    assert km[2]["survival"] == pytest.approx(0.8 * 3 / 4)
    assert km[3]["survival"] == pytest.approx(0.6 * 1 / 2)
    assert km[4]["n_risk"] == 0 and km[4]["survival"] == pytest.approx(0.3)


def test_follow_event_in_calendar_and_meeting_weeks():
    y = [1.0] * 8 + [None, 1.0, None, 2.0]  # 位置7がショック
    r = rq1.follow(y, 7, None, follow_weeks=12, base_weeks=4)
    # 位置9は基準（1.0）を超えない。位置11で超える。暦では4週、会議の週では2週目。
    assert r["event"] and r["time_calendar"] == 4 and r["time_meeting"] == 2


def test_follow_censoring():
    y = [1.0] * 30
    # 次のショックが3週後なら、その前の週（2週後）で打ち切る。
    r = rq1.follow(y, 10, 13, follow_weeks=12, base_weeks=8)
    assert (
        not r["event"]
        and r["time_calendar"] == 2
        and r["censor_reason"] == "next_shock"
    )
    # 次のショックの週に基準を超えても、出来事に数えない。
    y2 = list(y)
    y2[13] = 9.0
    assert not rq1.follow(y2, 10, 13, base_weeks=8)["event"]
    # 系列の終わり。
    r = rq1.follow(y, 25, None, follow_weeks=12, base_weeks=8)
    assert r["censor_reason"] == "period_end" and r["time_calendar"] == 4
    # 12週を追いきった。
    r = rq1.follow(y, 10, None, follow_weeks=12, base_weeks=8)
    assert r["censor_reason"] == "follow_up_end" and r["time_calendar"] == 12
    assert r["time_meeting"] == 12
    # 前に会議の週が8つない。
    assert rq1.follow([None, 1.0, 1.0], 2, None)["exclusion"] == (
        "few_prior_meeting_weeks"
    )


def test_survival_units_comparison_excludes_topics_with_shocks_in_window():
    weeks = [dt.date(2020, 1, 6) + dt.timedelta(weeks=i) for i in range(40)]
    ys = {t: [1.0] * 40 for t in "abc"}
    shocks = {"a": [20], "b": [30], "c": [5]}
    units = rq1.survival_units(ys, shocks, weeks, ["a", "b", "c"])
    comp = [u for u in units if u.group == "comparison" and u.shock_topic == "a"]
    # b のショック（位置30）は a の窓（12〜32）の中なので比較対象にならない。
    assert [u.topic_id for u in comp] == ["c"]
    shock_c = [u for u in units if u.group == "shock" and u.topic_id == "c"]
    assert shock_c[0].exclusion == "few_prior_meeting_weeks"
