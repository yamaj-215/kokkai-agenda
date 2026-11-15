"""合成コントロールの事例（cases.py）のテスト。データはすべて作り物。"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pytest

from kokkai_agenda import cases as cs


def _row(rank, topic, week, z, outside=True, main=True, in_session=True):
    return {
        "topic_id": topic,
        "week_start": week,
        "main_analysis": main,
        "in_session": in_session,
        "shock_main": True,
        "shock_z": z,
        "trigger_rank": rank,
        "trigger_category": "災害・事故" if outside else "国内の政策・政治の動き",
        "trigger_outside_politics": outside,
    }


D = dt.date(2018, 6, 4)


# ---------------------------------------------------------------- 重み


def test_weights_nonnegative_and_sum_to_one():
    rng = np.random.default_rng(0)
    for _ in range(5):
        X = rng.normal(5, 2, size=(40, 12))
        y1 = rng.normal(5, 2, size=40)
        w, ok = cs.simplex_ls(y1, X)
        assert ok
        assert (w >= 0).all()
        assert w.sum() == pytest.approx(1.0, abs=1e-12)


def test_weights_recover_known_combination():
    rng = np.random.default_rng(1)
    X = rng.normal(10, 3, size=(40, 8))
    w_true = np.array([0.5, 0.0, 0.3, 0.0, 0.0, 0.2, 0.0, 0.0])
    w, _ = cs.simplex_ls(X @ w_true, X)
    np.testing.assert_allclose(w, w_true, atol=1e-5)


def test_weights_outside_hull_go_to_nearest_donor():
    # 処置がすべてのドナーより上にあれば、いちばん上のドナーに重みが集まる。
    X = np.column_stack([np.full(20, 1.0), np.full(20, 2.0), np.full(20, 3.0)])
    w, _ = cs.simplex_ls(np.full(20, 10.0), X)
    np.testing.assert_allclose(w, [0, 0, 1], atol=1e-8)


# ---------------------------------------------------------------- 選び方


def test_candidate_filters_and_order():
    rows = [
        _row(1, "a", D, 50.0, outside=False),  # 政治の外でない
        _row(2, "b", D, 40.0, main=False),  # 主分析の論点でない
        _row(3, "c", D, 35.0, in_session=False),  # 閉会中
        _row(4, "d", dt.date(2016, 2, 22), 34.0),  # 窓の期間の外
        _row(5, "e", dt.date(2026, 6, 8), 33.0),  # 窓の期間の外
        _row(7, "f", D, 20.0),
        _row(6, "g", D, 30.0),
        _row(31, "h", D, 60.0),  # 上位30件の外
        {**_row(None, "i", D, 70.0), "trigger_rank": None},
        _row(8, "j", dt.date(2016, 2, 29), 10.0),  # 期間の端は入る
    ]
    rows[-1]["trigger_outside_politics"] = True
    cands = cs.list_candidates(rows)
    assert [c.topic_id for c in cands] == ["a", "b", "c", "d", "e", "g", "f", "j"]
    eligible = [c for c in cands if c.eligible]
    assert [(c.topic_id, c.order) for c in eligible] == [("g", 1), ("f", 2), ("j", 3)]
    reasons = {c.topic_id: c.excluded_reason for c in cands if not c.eligible}
    assert reasons == {
        "a": "政治の外でない",
        "b": "主分析の論点でない",
        "c": "閉会中",
        "d": "窓の期間の外",
        "e": "窓の期間の外",
    }


def test_unknown_trigger_is_not_outside():
    r = _row(1, "a", D, 50.0)
    r["trigger_outside_politics"] = None
    assert not cs.list_candidates([r])[0].eligible


def _cands(*topics):
    rows = [_row(i + 1, t, D, 100.0 - i) for i, t in enumerate(topics)]
    return cs.list_candidates(rows)


def test_choose_skips_same_topic():
    seen = []

    def ev(c):
        seen.append(c.topic_id)
        return cs.FitCheck(bad_fit=False)

    sel, log, exhausted = cs.choose_cases(_cands("a", "a", "b", "c"), ev)
    assert [c.topic_id for c in sel] == ["a", "b"]
    assert [r["status"] for r in log] == [
        "selected",
        "skipped_same_topic",
        "selected",
        "not_reached",
    ]
    assert seen == ["a", "b"]
    assert not exhausted


def test_choose_replaces_bad_fit():
    bad = {"a"}
    sel, log, exhausted = cs.choose_cases(
        _cands("a", "b", "a", "c"), lambda c: cs.FitCheck(bad_fit=c.topic_id in bad)
    )
    # 替えた候補の論点は、あとの候補を飛ばす理由にならない。
    assert [r["status"] for r in log] == [
        "replaced_bad_fit",
        "selected",
        "replaced_bad_fit",
        "selected",
    ]
    assert [c.topic_id for c in sel] == ["b", "c"]
    assert [r.get("case") for r in log] == [None, 1, None, 2]
    assert not exhausted


def test_choose_reports_exhaustion():
    sel, _, exhausted = cs.choose_cases(
        _cands("a", "b"), lambda c: cs.FitCheck(bad_fit=c.topic_id == "a")
    )
    assert [c.topic_id for c in sel] == ["b"]
    assert exhausted


# ---------------------------------------------------------------- 当てはまりと入れ替え


def test_bad_fit_rule_against_pre_sd():
    week = 30
    pre = list(range(10, 30))
    actual = np.full(50, np.nan)
    actual[pre] = np.tile([1.0, 3.0], 10)  # 平均2、標準偏差1
    # 合成が平均より悪い（誤差の二乗平均平方根が1を超える）。
    s = cs.series_stats(actual, actual + 1.5, week, pre)
    assert s["pre_sd"] == pytest.approx(1.0)
    assert s["pre_rmspe"] == pytest.approx(1.5)
    assert s["bad_fit"]
    s = cs.series_stats(actual, actual + 0.5, week, pre)
    assert not s["bad_fit"]
    assert s["its_pred"] == pytest.approx(2.0)


def test_bad_fit_triggers_replacement_with_arrays():
    """処置がドナーの凸包から大きく外れると当てはまりが悪くなり、次の候補に替わる。"""
    rng = np.random.default_rng(3)
    n_topics, n_weeks = 8, 120
    base = rng.normal(0, 1, size=n_weeks)
    y = np.empty((n_topics, n_weeks))
    for i in range(n_topics):
        y[i] = 5 + i * 0.5 + base + rng.normal(0, 0.3, size=n_weeks)
    y[0] = 50 + rng.normal(0, 0.3, size=n_weeks)  # 凸包の外、値が平らで標準偏差が小さい
    shock = np.zeros_like(y, dtype=bool)
    sample = list(range(n_topics))
    week = 80

    def ev(c):
        topic = int(c.topic_id)
        donors = cs.donors_for(shock, sample, topic, week)
        _, fit = cs.check_fit(y, topic, week, donors)
        return cs.FitCheck(bad_fit=fit.stats["bad_fit"])

    sel, log, _ = cs.choose_cases(_cands("0", "3", "5"), ev)
    assert log[0]["status"] == "replaced_bad_fit"
    assert [c.topic_id for c in sel] == ["3", "5"]


# ---------------------------------------------------------------- ドナーと前の期間


def test_donors_exclude_shock_in_window():
    shock = np.zeros((5, 60), dtype=bool)
    week = 30
    shock[1, week - 8] = True  # 窓の端（−8週）
    shock[2, week + 12] = True  # 窓の端（+12週）
    shock[3, week - 9] = True  # 窓の外
    shock[4, week + 13] = True  # 窓の外
    assert cs.donors_for(shock, [0, 1, 2, 3, 4], 0, week) == [3, 4]


def test_pre_columns_skip_missing_weeks_and_stop_at_start():
    y = np.ones((3, 60))
    y[:, 25] = np.nan  # 会議のない週
    y[1, 20] = np.nan
    cols = cs.pre_columns(y, [0, 1, 2], 30, n_pre=5)
    assert cols == [24, 26, 27, 28, 29]
    cols = cs.pre_columns(y, [0, 1, 2], 10, n_pre=40)
    assert cols == list(range(10))  # 期間の初めで止まる


def test_missing_weeks_stay_missing_in_series():
    rng = np.random.default_rng(5)
    y = rng.normal(5, 1, size=(4, 60))
    y[:, 33] = np.nan
    w = np.array([0.5, 0.5, 0.0])
    s = cs.synthetic_series(y, [1, 2, 3], w)
    assert np.isnan(s[33])
    st = cs.series_stats(y[0], s, 30, list(range(10, 30)))
    assert st["n_gap_weeks"] == 3  # 31, 32, 34
    assert st["n_post_weeks"] == 11


# ---------------------------------------------------------------- プラセボ


def test_rank_among_counts_ties_against_treated():
    assert cs.rank_among(5.0, [1.0, 2.0, 6.0]) == 2
    assert cs.rank_among(5.0, [5.0, 1.0]) == 2
    assert cs.rank_among(9.0, [1.0, None]) == 1
    assert cs.rank_among(None, [1.0]) is None
    assert cs.rank_among(math.inf, [1.0]) == 1


def test_placebo_rank_of_large_effect_is_first():
    rng = np.random.default_rng(7)
    n_topics, n_weeks, week = 11, 100, 70
    common = rng.normal(0, 1, size=n_weeks)
    y = np.empty((n_topics, n_weeks))
    for i in range(n_topics):
        y[i] = 5 + 0.3 * i + common + rng.normal(0, 0.2, size=n_weeks)
    y[5, week + 1 : week + 13] += 10.0  # 中ほどの論点に大きな効果
    donors = [i for i in range(n_topics) if i != 5]
    pre = cs.pre_columns(y, [5, *donors], week)
    res = cs.run_placebos(y, 5, week, donors, pre)
    assert len(res.placebos) == 10
    assert res.rank_ratio == 1
    assert res.p_ratio == pytest.approx(1 / 11)
    assert res.rank_std_gap == 1
    assert res.fit.stats["gap_1_4"] == pytest.approx(10.0, abs=0.6)
    assert not res.fit.stats["bad_fit"]


def test_placebo_rank_without_effect_is_not_extreme():
    rng = np.random.default_rng(11)
    n_topics, n_weeks, week = 21, 100, 70
    common = rng.normal(0, 1, size=n_weeks)
    y = np.empty((n_topics, n_weeks))
    for i in range(n_topics):
        y[i] = 5 + 0.2 * i + common + rng.normal(0, 0.3, size=n_weeks)
    donors = [i for i in range(n_topics) if i != 10]
    pre = cs.pre_columns(y, [10, *donors], week)
    res = cs.run_placebos(y, 10, week, donors, pre)
    assert len(res.placebos) == 20
    assert 1 <= res.rank_ratio <= 21
    # プラセボのドナーには本当の処置の論点を入れない。
    for _j, f in res.placebos:
        assert len(f.weights) == 19


def test_stats_deterministic():
    rng = np.random.default_rng(2)
    y = rng.normal(5, 1, size=(9, 80))
    a = cs.run_placebos(y, 0, 60, list(range(1, 9)), list(range(20, 60)))
    b = cs.run_placebos(y, 0, 60, list(range(1, 9)), list(range(20, 60)))
    np.testing.assert_array_equal(a.fit.weights, b.fit.weights)
    assert a.rank_ratio == b.rank_ratio
