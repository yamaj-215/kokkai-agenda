import datetime as dt

import numpy as np
import pytest

from kokkai_agenda import eventstudy as es
from kokkai_agenda import robustness as rb

# ---------------------------------------------------------------- 人工データ


def synthetic(n_per_group=6, n_weeks=125, noise=0.0, seed=0):
    """3群の論点が週20、60、100でショックを受け、最後の群は受けない。効果は1〜4週に2。"""
    rng = np.random.default_rng(seed)
    T = 4 * n_per_group
    y = (
        rng.normal(size=T)[:, None] * 2
        + rng.normal(size=n_weeks)[None, :]
        + noise * rng.normal(size=(T, n_weeks))
    )
    shock = np.zeros((T, n_weeks), dtype=bool)
    events = []
    for g, k in enumerate((20, 60, 100)):
        for i in range(g * n_per_group, (g + 1) * n_per_group):
            shock[i, k] = True
            events.append(es.Event(i, k))
            for h in (1, 2, 3, 4):
                y[i, k + h] += 2.0
    events.sort(key=lambda e: (e.week, e.topic))
    return y, shock, events, list(range(T))


def weeks_from(first, n):
    return [first + dt.timedelta(weeks=i) for i in range(n)]


# ---------------------------------------------------------------- 標本の絞り方


def test_drop_window_overlap_uses_whole_window():
    events = [es.Event(0, 20), es.Event(1, 60)]
    for bad_at, kept in ((11, [20, 60]), (12, [60]), (32, [60]), (33, [20, 60])):
        bad = np.zeros(100, dtype=bool)
        bad[bad_at] = True
        assert [e.week for e in rb.drop_window_overlap(events, bad)] == kept


def test_drop_months_uses_monday():
    weeks = [dt.date(2021, 2, 22), dt.date(2021, 3, 1), dt.date(2021, 7, 26)]
    events = [es.Event(0, 0), es.Event(0, 1), es.Event(1, 2)]
    # 2021-07-26 の週は8月にかかるが、月曜は7月なので残す
    assert [e.week for e in rb.drop_months(events, weeks, (3, 8))] == [0, 2]


def test_coincident_needs_same_topic_and_week():
    other = np.zeros((2, 10), dtype=bool)
    other[0, 5] = True
    other[1, 6] = True
    events = [es.Event(0, 5), es.Event(1, 5), es.Event(0, 6)]
    assert rb.coincident(events, other) == [es.Event(0, 5)]


def test_linked_topics_threshold_and_missing():
    rows = [
        {"topic_id": "a", "corr_dev": "0.5"},
        {"topic_id": "b", "corr_dev": "0.49"},
        {"topic_id": "c", "corr_dev": ""},
        {"topic_id": "d", "corr_dev": "0.9"},
        {"topic_id": "e", "corr_dev": "nan"},
    ]
    topics = ["a", "b", "c", "d", "e"]
    # d は sample に入っていない
    assert rb.linked_topics(rows, "corr_dev", topics, [0, 1, 2, 4]) == [0]
    assert rb.linked_topics(rows, "corr_dev", topics, [0, 1, 2, 3, 4]) == [0, 3]


def test_window_events_and_shock_matrix():
    weeks = weeks_from(dt.date(2016, 1, 4), 556)
    rows = [
        {"spec": "s", "topic_id": "a", "week": weeks[7]},  # 窓が収まらない
        {"spec": "s", "topic_id": "a", "week": weeks[8]},
        {"spec": "s", "topic_id": "b", "week": weeks[100]},
        {"spec": "x", "topic_id": "b", "week": weeks[200]},
        {"spec": "s", "topic_id": "zz", "week": weeks[50]},
    ]
    S = rb.shock_matrix(rows, "s", ["a", "b"], weeks)
    assert S.sum() == 3
    ev = rb.window_events(S, [0, 1], weeks)
    assert ev == [es.Event(0, 8), es.Event(1, 100)]
    assert rb.window_events(S, [1], weeks) == [es.Event(1, 100)]


# ---------------------------------------------------------------- 会議のあった週


def test_meeting_weeks_version_maps_to_next_meeting_week():
    W = 60
    meeting = np.ones(W, dtype=bool)
    meeting[[10, 11, 30, 31, 32]] = False
    y = np.arange(3 * W, dtype=float).reshape(3, W)
    y[:, ~meeting] = np.nan
    shock = np.zeros((3, W), dtype=bool)
    shock[0, 31] = True  # 会議のない週 → 33週に移る
    shock[1, 20] = True
    shock[2, 2] = True  # 窓がはみ出す
    events = [es.Event(0, 31), es.Event(1, 20), es.Event(2, 2)]
    c = rb.meeting_weeks_version(y, shock, events, meeting)
    assert c.outcome.shape == (3, W - 5)
    assert not np.isnan(c.outcome).any()
    k33 = int(np.flatnonzero(c.columns == 33)[0])
    k20 = int(np.flatnonzero(c.columns == 20)[0])
    assert c.shock_all[0, k33] and c.shock_all[1, k20]
    assert c.shock_all.sum() == 3
    assert sorted((e.topic, e.week) for e in c.events) == [(0, k33), (1, k20)]
    assert c.n_dropped_outside == 1
    # 並びの上で窓が数えられている: 33週の8つ前の会議のあった週は 22週
    assert c.columns[k33 - 8] == 22


def test_meeting_weeks_version_merges_same_week():
    W = 80
    meeting = np.ones(W, dtype=bool)
    meeting[30:41] = False
    y = np.zeros((1, W))
    shock = np.zeros((1, W), dtype=bool)
    shock[0, [30, 40]] = True
    events = [es.Event(0, 30), es.Event(0, 40)]
    c = rb.meeting_weeks_version(y, shock, events, meeting)
    assert len(c.events) == 1 and c.n_merged == 1


# ---------------------------------------------------------------- 比較対象


def test_stack_excluding_field_drops_same_field_controls():
    y, shock, events, sample = synthetic()
    fields = ["A" if i % 2 == 0 else "B" for i in sample]
    d = rb.stack_excluding_field(y, events, shock, sample, fields)
    assert d.n_events == len(events)
    for s, e in enumerate(events):
        ctrl = set(d.cluster[(d.stack == s) & ~d.treated])
        assert ctrl and all(fields[j] != fields[e.topic] for j in ctrl)
        assert set(d.cluster[(d.stack == s) & d.treated]) == {e.topic}


def test_stack_excluding_field_equals_plain_when_fields_distinct():
    y, shock, events, sample = synthetic(noise=0.3)
    fields = [str(i) for i in sample]
    d1 = rb.stack_excluding_field(y, events, shock, sample, fields)
    d2 = es.stack_events(y, events, shock, sample)
    f1, f2 = es.ols_fe(d1), es.ols_fe(d2)
    assert np.allclose(f1.coef, f2.coef)
    assert np.allclose(f1.vcov, f2.vcov)


# ---------------------------------------------------------------- 推測


def test_twoway_vcov_reduces_to_one_way():
    y, shock, events, sample = synthetic(noise=0.5)
    d = es.stack_events(y, events, shock, sample)
    fit = es.ols_fe(d)
    weeks = rb.calendar_week_of_rows(d, events)
    # 週のまとまりを論点×週にすると、V_週 と V_論点×週 が打ち消し合う
    V, G1, G2 = rb.twoway_vcov(fit, d.cluster, d.cluster * 1000 + weeks)
    assert np.allclose(V, fit.vcov)
    assert G1 == len(sample)


def test_calendar_week_of_rows():
    y, shock, events, sample = synthetic()
    d = es.stack_events(y, events, shock, sample)
    w = rb.calendar_week_of_rows(d, events)
    ev_week = np.array([e.week for e in events])
    assert np.array_equal(w - ev_week[d.stack], d.rel)


def test_run_spec_recovers_effect_and_inference_variants():
    y, shock, events, sample = synthetic(noise=0.05)
    base = dict(outcome=y, events=events, shock_all=shock, sample=sample)
    rows = {}
    for inf in ("boot", "crve_t", "twoway_t"):
        sp = rb.RSpec(f"m_{inf}", "g", "l", inference=inf, **base)
        rows[inf], _ = rb.run_spec(sp, reps=199)
    for r in rows.values():
        assert r["summary"] == pytest.approx(2.0, abs=0.1)
        assert r["ci_lo"] < r["summary"] < r["ci_hi"]
    assert rows["boot"]["summary"] == rows["crve_t"]["summary"]
    assert rows["boot"]["ci_method"] != rows["crve_t"]["ci_method"]


def test_run_spec_without_events():
    y, shock, _, sample = synthetic()
    r, c = rb.run_spec(rb.RSpec("x", "g", "l", y, [], shock, sample), reps=9)
    assert r["error"] == "no_events" and c == []


# ---------------------------------------------------------------- 偽の割り当て


def test_placebo_topic_events():
    y, shock, events, sample = synthetic()
    fields = [str(i % 3) for i in sample]
    a = rb.placebo_topic_events(events, shock, sample, fields, np.random.default_rng(1))
    b = rb.placebo_topic_events(events, shock, sample, fields, np.random.default_rng(1))
    assert a == b and len(a) == len(events)
    for e in a:
        assert not shock[e.topic, e.week - 8 : e.week + 13].any()
    # 候補がないショックは使わない
    one = rb.placebo_topic_events(
        events, shock, sample, ["A"] * len(sample), np.random.default_rng(1)
    )
    assert one == []


def test_placebo_topic_events_field_differs_from_its_source():
    shock = np.zeros((4, 60), dtype=bool)
    shock[0, 30] = True
    events = [es.Event(0, 30)]
    fields = ["A", "A", "B", "B"]
    for s in range(20):
        (e,) = rb.placebo_topic_events(
            events, shock, [0, 1, 2, 3], fields, np.random.default_rng(s)
        )
        assert e.topic in (2, 3) and e.week == 30


def test_placebo_time_events():
    weeks = weeks_from(dt.date(2016, 1, 4), 556)
    shock = np.zeros((2, 556), dtype=bool)
    shock[0, [100, 300]] = True
    shock[1, 200] = True
    events = [es.Event(0, 100), es.Event(0, 300), es.Event(1, 200)]
    a = rb.placebo_time_events(events, shock, weeks, np.random.default_rng(5))
    b = rb.placebo_time_events(events, shock, weeks, np.random.default_rng(5))
    assert a == b
    assert sorted(e.topic for e in a) == [0, 0, 1]
    for e in a:
        assert es.in_window(weeks, e.week)
        assert not shock[e.topic, e.week - 8 : e.week + 13].any()


def test_linear_summary_and_placebo_position():
    y, shock, events, sample = synthetic()
    assert rb.linear_summary(y, events, shock, sample) == pytest.approx(2.0)
    pos = rb.placebo_position([0.0, 1.0, 2.0, 3.0, -3.0, None], 2.0)
    assert pos["n"] == 5
    assert pos["share_le_main"] == pytest.approx(0.8)
    assert pos["share_ge_main"] == pytest.approx(0.4)
    assert pos["share_abs_ge_main"] == pytest.approx(0.6)


# ---------------------------------------------------------------- 仕様曲線と判断


def row(name, s, lo, hi, p=0.5):
    return {"name": name, "summary": s, "ci_lo": lo, "ci_hi": hi, "pretrend_p": p}


def test_curve_stats():
    main = row("main", 1.0, 0.2, 1.8)
    rows = [
        row("a", 1.2, 0.1, 2.0),
        row("b", 0.5, -0.1, 1.0),  # 区間が0を含む → 変わった
        row("c", -0.3, -1.0, -0.1),  # 符号が逆
        row("d", 0.9, 0.1, 1.5, p=0.01),  # 事前の傾向が棄却 → 変わった
        {"name": "e", "summary": None},
    ]
    s = rb.curve_stats(rows, main)
    assert s["n_estimated"] == 4 and s["n_not_estimated"] == 1
    assert s["share_same_sign"] == pytest.approx(0.75)
    assert s["share_ci_excludes_zero"] == pytest.approx(0.75)
    assert s["depends_on_spec"] is True
    assert s["main_verdict"] == "supported"
    assert s["changed"] == ["b", "c", "d"]
    s2 = rb.curve_stats(rows[:1] * 4 + rows[2:3], main)
    assert s2["share_same_sign"] == pytest.approx(0.8)
    assert s2["depends_on_spec"] is False


def test_trends_rule():
    main = row("main", 1.0, 0.2, 1.8)
    assert rb.trends_rule(main, row("x", 0.5, -0.1, 1.1))["verdict"] == "consistent"
    assert rb.trends_rule(main, row("x", -0.5, -1.0, 0.3))["verdict"] == "withdraw"
    assert rb.trends_rule(main, row("x", 0.1, 0.05, 0.15))["verdict"] == "attenuated"
    assert (
        rb.trends_rule(main, row("x", 3.0, 2.0, 4.0))["verdict"]
        == "larger_outside_rule"
    )
    assert rb.trends_rule(main, {"summary": None})["verdict"] == "not_estimable"


def test_verdict_uses_spec_interval():
    assert rb.verdict(row("x", 1.0, 0.2, 1.8))["verdict"] == "supported"
    assert rb.verdict(row("x", 1.0, -0.2, 1.8))["verdict"] == "not_confirmed"
