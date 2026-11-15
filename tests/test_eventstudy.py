import datetime as dt
import json
import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kokkai_agenda import eventstudy as es
from kokkai_agenda import panel as pn

H = es.HORIZONS


# ---------------------------------------------------------------- 人工データ


def true_effect(h):
    """埋め込む効果。ショックの週から+12週まで。"""
    if h < 0:
        return 0.0
    return {0: 0.5, 1: 2.0, 2: 1.5, 3: 1.0, 4: 0.8}.get(h, 0.3 if h <= 12 else 0.0)


def synthetic(n_groups=10, noise=0.0, pre=None, seed=0, n_weeks=125, missing_weeks=()):
    """4群の論点。群ごとに週20、60、100でショック、最後の群はショックなし。

    ショックの間隔が広いので、比較対象に前のショックの効果は残らない。
    pre は h → 効果（ショックの前の傾向）の関数。
    """
    rng = np.random.default_rng(seed)
    T = 4 * n_groups
    alpha = rng.normal(size=T) * 2
    gamma = rng.normal(size=n_weeks)
    y = alpha[:, None] + gamma[None, :] + noise * rng.normal(size=(T, n_weeks))
    shock = np.zeros((T, n_weeks), dtype=bool)
    events = []
    for g, k in enumerate((20, 60, 100)):
        for i in range(g * n_groups, (g + 1) * n_groups):
            shock[i, k] = True
            events.append(es.Event(i, k))
            for h in range(-8, 13):
                eff = true_effect(h)
                if pre is not None and h < -1:
                    eff += pre(h)
                y[i, k + h] += eff
    for w in missing_weeks:
        y[:, w] = np.nan
    events.sort(key=lambda e: (e.week, e.topic))
    return y, shock, events, list(range(T))


# ---------------------------------------------------------------- 積み上げ


def test_controls_have_no_shock_in_window():
    W = 60
    shock = np.zeros((4, W), dtype=bool)
    shock[0, 30] = True  # 処置
    shock[1, 22] = True  # 窓（22〜42）の最初の週にショック → 比較対象にしない
    shock[2, 21] = True  # 窓の外 → 比較対象
    shock[3, 43] = True  # 窓の外 → 比較対象
    y = np.ones((4, W))
    d = es.stack_events(y, [es.Event(0, 30)], shock, [0, 1, 2, 3])
    assert d.n_controls == [2]
    assert set(np.unique(d.cluster[~d.treated])) == {2, 3}
    # 標本に入っていない論点は比較対象にしない
    d = es.stack_events(y, [es.Event(0, 30)], shock, [0, 1, 2])
    assert set(np.unique(d.cluster[~d.treated])) == {2}


def test_window_is_minus8_to_plus12():
    y, shock, events, sample = synthetic(n_groups=2)
    d = es.stack_events(y, events[:1], shock, sample)
    tr = d.treated
    assert sorted(d.rel[tr].tolist()) == list(range(-8, 13))
    assert d.X.shape[1] == 20 and -1 not in H
    # 処置の行だけがダミーを持つ
    assert d.X[~tr].sum() == 0
    assert np.all(d.X[tr].sum(axis=1) == (d.rel[tr] != -1))
    with pytest.raises(ValueError):
        es.stack_events(y, [es.Event(0, 5)], shock, sample)
    with pytest.raises(ValueError):
        es.stack_events(y, [es.Event(0, y.shape[1] - 12)], shock, sample)


def test_missing_weeks_are_dropped_not_zero_filled():
    y, shock, events, sample = synthetic(n_groups=3, missing_weeks=(58, 63, 70))
    d = es.stack_events(y, events, shock, sample)
    assert not np.isnan(d.y).any()
    full = es.stack_events(synthetic(n_groups=3)[0], events, shock, sample)  # 欠測なし
    # 欠測の週の行だけが落ちる（週60のショックの窓は52〜72）
    dropped = len(full.y) - len(d.y)
    n_units_60 = 1 + d.n_controls[[e.week for e in events].index(60)]
    n_events_60 = sum(e.week == 60 for e in events)
    assert dropped == 3 * n_units_60 * n_events_60
    assert not np.any(d.stack < 0)


# ---------------------------------------------------------------- 線形


def test_recovers_true_effect_without_noise():
    y, shock, events, sample = synthetic()
    d = es.stack_events(y, events, shock, sample)
    fit = es.ols_fe(d)
    for h in H:
        b, _ = fit.get(h)
        assert b == pytest.approx(true_effect(h), abs=1e-8)


def test_recovers_true_effect_with_noise_and_missing_weeks():
    y, shock, events, sample = synthetic(
        n_groups=15, noise=0.5, seed=3, missing_weeks=(23, 64, 101)
    )
    d = es.stack_events(y, events, shock, sample)
    fit = es.ols_fe(d)
    c = fit.contrast(es.SUMMARY_H)
    th = float(c @ fit.coef)
    se = math.sqrt(float(c @ fit.vcov @ c))
    truth = np.mean([true_effect(h) for h in es.SUMMARY_H])
    assert abs(th - truth) < 4 * se
    assert se < 0.2
    # 事前の傾向はない
    assert es.wald_f(fit, es.PRE_H)["p_value"] > 0.01


def test_pretrend_is_rejected():
    y, shock, events, sample = synthetic(
        n_groups=15, noise=0.5, seed=4, pre=lambda h: 0.6 * (h + 1)
    )
    d = es.stack_events(y, events, shock, sample)
    fit = es.ols_fe(d)
    test = es.wald_f(fit, es.PRE_H)
    assert test["df1"] == 7
    assert test["df2"] == fit.n_clusters - 1
    assert test["p_value"] < 0.05


def test_projector_matches_dummy_regression():
    rng = np.random.default_rng(7)
    y, shock, events, sample = synthetic(n_groups=3, noise=1.0, seed=7)
    d = es.stack_events(y, events, shock, sample)
    fit = es.ols_fe(d)
    F = _dummies(d)
    full = np.linalg.lstsq(np.column_stack([d.X, F]), d.y, rcond=None)[0]
    assert np.allclose(full[: d.X.shape[1]], fit.coef, atol=1e-8)
    # 重みつきでも同じ
    w = rng.uniform(0.5, 2.0, size=len(d.y))
    proj = es.Projector(d.stack, d.unit, d.time)
    Mt = proj(d.X, w=w)
    sw = np.sqrt(w)[:, None]
    coef = np.linalg.lstsq(F * sw, d.X * sw, rcond=None)[0]
    assert np.allclose(Mt, d.X - F @ coef, atol=1e-8)


def _dummies(d):
    us = d.stack * 1000 + d.unit
    ts = d.stack * 1000 + d.time
    _, ui = np.unique(us, return_inverse=True)
    _, tj = np.unique(ts, return_inverse=True)
    F = np.zeros((len(d.y), ui.max() + 1 + tj.max() + 1))
    F[np.arange(len(d.y)), ui] = 1
    F[np.arange(len(d.y)), ui.max() + 1 + tj] = 1
    return F


# ---------------------------------------------------------------- ブートストラップ


def test_bootstrap_same_seed_same_interval():
    y, shock, events, sample = synthetic(n_groups=8, noise=0.7, seed=5)
    d = es.stack_events(y, events, shock, sample)
    fit = es.ols_fe(d)
    c = fit.contrast(es.SUMMARY_H)
    w1 = es.rademacher(999, fit.n_clusters)
    w2 = es.rademacher(999, fit.n_clusters)
    assert np.array_equal(w1, w2)
    b1 = es.wild_bootstrap(fit, c, w1)
    b2 = es.wild_bootstrap(fit, c, w2)
    assert b1.interval() == b2.interval()
    lo, hi = b1.interval()
    assert lo < b1.theta_hat < hi
    assert b1.pvalue(lo - 1e-6) < 0.05 <= b1.pvalue(lo + 1e-6)
    w3 = es.rademacher(999, fit.n_clusters, seed=1)
    assert not np.array_equal(w1, w3)


def test_bootstrap_matches_brute_force_reestimation():
    """WCR の t を θ0 の式で計算した値が、各回で推定し直した値と一致する。"""
    y, shock, events, sample = synthetic(n_groups=3, noise=1.0, seed=11)
    d = es.stack_events(y, events, shock, sample)
    fit = es.ols_fe(d)
    c = fit.contrast(es.SUMMARY_H)
    W = es.rademacher(6, fit.n_clusters, seed=2)
    wb = es.wild_bootstrap(fit, c, W)
    F = _dummies(d)
    X = d.X[:, [H.index(h) for h in fit.names]]
    g, G = es._cluster_codes(d.cluster)
    for theta0 in (0.0, wb.theta_hat + 0.3):
        t_obs, ts = wb.tstats(theta0)
        # 制約つきの推定（β_j を消去）
        j = int(np.flatnonzero(c)[0])
        others = [k for k in range(X.shape[1]) if k != j]
        Z = X[:, others] - np.outer(X[:, j], c[others] / c[j])
        yy = d.y - X[:, j] * theta0 / c[j]
        coef = np.linalg.lstsq(np.column_stack([Z, F]), yy, rcond=None)[0]
        fitted_r = d.y - (yy - np.column_stack([Z, F]) @ coef)
        u_r = d.y - fitted_r
        full = np.column_stack([X, F])
        for b in range(W.shape[0]):
            ystar = fitted_r + u_r * W[b, g]
            beta = np.linalg.lstsq(full, ystar, rcond=None)[0]
            e = ystar - full @ beta
            Xt = es.Projector(d.stack, d.unit, d.time)(X)
            A = np.linalg.inv(Xt.T @ Xt)
            S = np.zeros((G, X.shape[1]))
            np.add.at(S, g, Xt * e[:, None])
            V = fit.c_ss * A @ S.T @ S @ A
            t_star = (c @ beta[: X.shape[1]] - theta0) / math.sqrt(c @ V @ c)
            assert ts[b] == pytest.approx(t_star, rel=1e-6, abs=1e-8)
        se = math.sqrt(float(c @ fit.vcov @ c))
        assert t_obs == pytest.approx((wb.theta_hat - theta0) / se)


def test_bootstrap_interval_covers_truth_reasonably():
    y, shock, events, sample = synthetic(n_groups=12, noise=0.5, seed=21)
    d = es.stack_events(y, events, shock, sample)
    fit = es.ols_fe(d)
    row, coefs = es.summarize(fit, d, lambda G: es.rademacher(199, G))
    truth = np.mean([true_effect(h) for h in es.SUMMARY_H])
    assert row["boot_ci_lo"] < truth < row["boot_ci_hi"]
    assert row["boot_p"] < 0.05
    assert [r["h"] for r in coefs] == list(range(-8, 13))


# ---------------------------------------------------------------- ポアソン


def test_poisson_recovers_log_effect():
    rng = np.random.default_rng(9)
    T, W = 60, 125
    shock = np.zeros((T, W), dtype=bool)
    events = []
    eff = {h: (0.4 if 1 <= h <= 4 else 0.0) for h in range(-8, 13)}
    log_rate = rng.normal(size=T)[:, None] * 0.5 + rng.normal(size=W)[None, :] * 0.3
    for g, k in enumerate((20, 60, 100)):
        for i in range(g * 15, (g + 1) * 15):
            shock[i, k] = True
            events.append(es.Event(i, k))
            for h, v in eff.items():
                log_rate[i, k + h] += v
    expo = rng.integers(2000, 6000, size=(T, W)).astype(float)
    count = rng.poisson(expo * 0.002 * np.exp(log_rate)).astype(float)
    count[:5, :] = 0  # すべて0の論点は落ちる
    y = 1000 * count / expo
    events.sort(key=lambda e: (e.week, e.topic))
    d = es.stack_events(y, events, shock, list(range(T)), count, expo)
    fit = es.ppml_fe(d)
    assert fit.extra["n_dropped_all_zero"] > 0
    c = fit.contrast(es.SUMMARY_H)
    th = float(c @ fit.coef)
    se = math.sqrt(float(c @ fit.vcov @ c))
    assert abs(th - 0.4) < 4 * se
    assert se < 0.1


def test_drop_all_zero_groups():
    y = np.ones((3, 40))
    count = np.ones((3, 40))
    count[1] = 0
    shock = np.zeros((3, 40), dtype=bool)
    shock[0, 15] = True
    d = es.stack_events(y, [es.Event(0, 15)], shock, [0, 1, 2], count, count * 100)
    d2, n = es.drop_all_zero(d)
    assert n == 21
    assert 1 not in set(d2.cluster.tolist())


# ---------------------------------------------------------------- 国会側のショック


def test_diet_shocks_use_meeting_weeks_only():
    base = [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]
    y = np.array(base[:4] + [np.nan, np.nan] + base[4:] + [np.nan, 10.0, 1.5])
    flags, rows, counts = es.diet_shocks(y)
    # 会議のあった週だけを並べると、10.0 は直前8つ（中央1.5、MAD0.5）から z≈11.5
    assert flags.tolist() == [False] * 11 + [True, False]
    assert counts["n_meeting_weeks"] == 10
    assert counts["n_eligible_weeks"] == 2
    assert counts["n_shocks"] == 1
    assert rows[0]["week_pos"] == 11


def test_diet_shocks_mad_zero_is_not_a_shock():
    y = np.array([0.0] * 8 + [5.0, 0.0])
    flags, _, counts = es.diet_shocks(y)
    assert not flags.any()
    assert counts["n_mad_zero_weeks"] == 2


# ---------------------------------------------------------------- 週の中の前後


def _days(att_week, y_week):
    att = np.concatenate([np.zeros(56), att_week])
    y = np.concatenate([np.full(56, 1.0), y_week])
    return att, y


def test_diet_first_needs_two_days():
    nan = np.nan
    att, y = _days([0, 0, 0, 5, 6, 0, 0], [3, nan, 1, 1, 1, nan, nan])
    o = es.within_week_order(att, y, 56)
    assert o["attention_day"] == 3 and o["diet_day"] == 0
    assert o["diet_first"]
    att, y = _days([0, 0, 0, 5, 6, 0, 0], [1, 1, 3, 1, 1, nan, nan])
    o = es.within_week_order(att, y, 56)
    assert o["diet_day"] == 2 and not o["diet_first"]  # 1日の差は判定しない
    att, y = _days([0, 9, 0, 0, 0, 0, 0], [1, 1, 1, 3, 1, nan, nan])
    assert not es.within_week_order(att, y, 56)["diet_first"]  # 注目が先


def test_diet_first_undefined_days():
    nan = np.nan
    # 国会が増えていない
    att, y = _days([0, 0, 0, 5, 0, 0, 0], [1, 1, 1, 1, 1, nan, nan])
    o = es.within_week_order(att, y, 56)
    assert o["diet_day"] is None and not o["diet_first"]
    # 閲覧数が基準の最大を超えない（ピークの日の版では判定する）
    att = np.concatenate([np.zeros(55), [9.0], [0, 0, 0, 5, 0, 0, 0]])
    y = np.concatenate([np.full(56, 1.0), [3, 1, 1, 1, 1, nan, nan]])
    o = es.within_week_order(att, y, 56)
    assert o["attention_day"] is None and not o["diet_first"]
    assert o["attention_peak_day"] == 3 and o["diet_first_peak"]


# ---------------------------------------------------------------- 判断の規則


def _row(th, lo, hi, p):
    return {"summary": th, "boot_ci_lo": lo, "boot_ci_hi": hi, "pretrend_p": p}


def test_stage_rules():
    assert es.stage_rule(_row(1.0, 0.2, 1.8, 0.4), "B")["verdict"] == "supported"
    assert es.stage_rule(_row(1.0, 0.2, 1.8, 0.4), "B")["met"]
    r = es.stage_rule(_row(1.0, 0.2, 1.8, 0.01), "B")
    assert r["verdict"] == "pretrend_rejected" and not r["met"]
    r = es.stage_rule(_row(0.3, -0.2, 0.8, 0.4), "B")
    assert r["verdict"] == "not_confirmed" and r["ruled_out_above"] == 0.8
    assert es.stage_rule(_row(0.3, -0.2, 0.8, 0.4), "C")["verdict"] == "cannot_judge"
    assert es.stage_rule(_row(-1.0, -1.8, -0.2, 0.4), "B")["verdict"] == "negative"


# ---------------------------------------------------------------- 全体


def _fake_panel(tmp_path, seed=0):
    rng = np.random.default_rng(seed)
    first = dt.date(2016, 1, 4)
    n_weeks = 556
    weeks = [first + dt.timedelta(weeks=k) for k in range(n_weeks)]
    topics = [f"t{i:02d}" for i in range(12)]
    rows, drows = [], []
    for i, t in enumerate(topics):
        shocks = set(rng.choice(np.arange(10, 540, 25), size=8, replace=False).tolist())
        for k, w in enumerate(weeks):
            meeting = k % 9 != 0
            n_all = int(rng.integers(3000, 6000)) if meeting else 0
            lam = 0.003 * n_all * (3.0 if any(0 < k - s <= 4 for s in shocks) else 1.0)
            n_match = int(rng.poisson(lam)) if meeting else 0
            is_shock = k in shocks
            rank = (i * 3 + k % 3) if is_shock and k % 50 == 10 else None
            rows.append(
                {
                    "topic_id": t,
                    "week_start": w,
                    "main_analysis": i < 10,
                    "n_match": n_match,
                    "n_speeches_all": n_all,
                    "y_per_1000": 1000 * n_match / n_all if meeting else None,
                    "attention": float(rng.normal() + (3 if is_shock else 0)),
                    "shock_main": is_shock,
                    "shock_z": 4.0 if is_shock else None,
                    "trigger_rank": rank,
                    "trigger_category": "災害・事故" if rank is not None else None,
                    "trigger_outside_politics": True if rank is not None else None,
                    "in_session": k % 52 < 30,
                }
            )
            for dd in range(7):
                day = w + dt.timedelta(days=dd)
                dm = meeting and dd < 5
                drows.append(
                    {
                        "topic_id": t,
                        "date": day,
                        "n_match": n_match // 5 if dm else 0,
                        "n_speeches_all": n_all // 5 if dm else 0,
                        "had_meeting": dm,
                        "attention": float(rng.normal()),
                    }
                )
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / pn.WEEKLY_FILE)
    pq.write_table(pa.Table.from_pylist(drows), tmp_path / pn.DAILY_FILE)
    (tmp_path / pn.MANIFEST_FILE).write_text(
        json.dumps({"outputs": {"fake": True}}), encoding="utf-8"
    )


def test_run_end_to_end(tmp_path):
    panel = tmp_path / "panel"
    panel.mkdir()
    _fake_panel(panel)
    out = tmp_path / "out"
    s = es.run(panel, out, reps=99, plot=False, say=lambda *a: None)
    assert s["stage_b"]["verdict"] in {
        "supported",
        "not_confirmed",
        "pretrend_rejected",
        "negative",
    }
    for f in (
        "estimates.csv",
        "coefs.csv",
        "shocks.csv",
        "diet_shocks.csv",
        "diet_shock_topics.csv",
        "summary.json",
    ):
        assert (out / f).exists()
    first = {f: (out / f).read_bytes() for f in ("estimates.csv", "coefs.csv")}
    es.run(panel, out, reps=99, plot=False, say=lambda *a: None)
    for f, b in first.items():
        assert (out / f).read_bytes() == b
