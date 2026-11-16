"""主分析（RQ2〜RQ4）の積み上げ型イベントスタディ。

    python -m kokkai_agenda.eventstudy --panel-dir data/frozen --out-dir reports/main

定義は reports/analysis_plan.md の2〜6節と11節、docs/design.md 5.1〜5.5節による。
入力は固定パネル（data/frozen/panel_v1*.parquet）だけで、パネルは書き換えない。

定義に書かれていない細部は、実データで回す前に次のように決めた。

推定
1. 固定効果（論点×ショック、暦週×ショック）は、ショックごとの塊の中で、論点と暦週の
   ダミーへの（重みつき）最小二乗の射影を正確に引いて取り除く。2つの固定効果はどちらも
   ショックの中に入れ子なので、塊ごとに解けば全体の射影と同じになる。
2. 比較対象の条件「窓の21週に一度もショックを受けていない」は、その論点の主仕様の
   ショックのすべて（部分標本の推定でも、部分標本に入らないショックを含む）で判断する。
   窓は分析期間の中に収まる（2016-02-29〜2026-06-01の週のショックだけを使う）。
3. 結果が欠測の行（会議のない週）は落とす。処置の論点の −1週が欠測でも、そのショックは
   落とさない。h = −1 の係数を0とする正規化は、全体で1つである。
4. 標準誤差は論点でクラスタ化したサンドイッチ型（CR1）。小標本の補正は
   G/(G−1) × (N−1)/(N−K) で、K は傾きの数 + 暦週×ショックの固定効果の水準の数 − 1。
   論点×ショックの固定効果はクラスタの中に入れ子なので数えない（rq1.py と同じ）。
5. 係数ごとの95%区間（図）は、クラスタ化した標準誤差と自由度 G−1 の t 分布で出す。
6. 事前の傾向の検定は、−8〜−2週の7係数がすべて0という仮説のワルド検定で、
   F = W/7 を自由度 (7, G−1) の F 分布と比べる（rq1.py と同じ）。5%で判断する。
7. 識別できない係数（その h に処置の行がない、またはポアソンで落ちた）は推定から外し、
   空欄で出す。要約値に使う1〜4週の係数のどれかがなければ、要約値は出さない。

ワイルドクラスタ・ブートストラップ（線形の要約値）
8. 帰無仮説 θ = θ0（θ は1〜4週の係数の平均）を課した制約つきの版（WCR）で、
   ラーデマッハ重みを論点ごとに引く。統計量は、クラスタ化した標準誤差で割った t で、
   p 値は |t*| ≧ |t| の割合（両側、対称）。重みは推定ごとに種 20261112 から 9,999 組を
   引き、どの θ0 にも同じ重みを使う。重みの列は、推定に入った論点をパネルの論点の順
   （config/topics.yaml の順）に並べたものに対応する。
9. 95%信頼区間は検定の反転で出す。θ̂ から外側へ、p 値が 0.05 を下回る点が見つかるまで
   標準誤差の倍数で広げ、θ̂ とその点のあいだを二分法で詰める。区間は θ̂ を含む、
   p 値が 0.05 以上の範囲の端である。
10. 制約つきの残差は θ0 について1次なので、ブートストラップの t は θ0 の式として
    厳密に計算する。各回で推定をやり直すのと同じ値になる（テストで確かめる）。
    固定効果はクラスタの中に入れ子でないので、各回の残差の固定効果の射影も
    厳密に入れている。
11. ポアソン擬似最尤の区間は、クラスタ化した標準誤差と t(G−1) で出す。ブートストラップは
    線形だけに当てる。ポアソンでは、一致した発言数がすべて0の論点×ショックと
    暦週×ショックの行を、なくなるまで繰り返し落とす（その固定効果は −∞ に発散する）。
    曝露量は全発言数で、対数をオフセットにする。反復重みつき最小二乗で、逸脱度の
    相対変化が 1e-10 未満になるまで回す。

RQ4（国会側のショック）
12. 会議のあった週（Y が欠測でない週）だけを並べた系列に、3.3節の条件1〜3を当てる。
    「直前8週」は、この系列で直前の8つ（会議のあった8週）とする。条件3の「直前8週」も
    同じく系列の8つである。判定は attention.detect_shocks を使う（条件4は当てない）。
13. 結果は A。窓・比較対象・固定効果は4節と同じで、窓は暦の週で数える。比較対象は、
    窓の21週に国会側のショックが一度もない論点である。

週の中の前後
14. 注目ショックの週（月曜〜日曜）の7日で、次の2つの日を決める。
    - 閲覧数の増加の日: 日次の A が、その週の前の56日の日次 A の最大を初めて超えた日。
    - 国会での言及の増加の日: 会議のあった日の日次 Y（一致した発言数 ÷ 全発言数 ×
      1,000）が、その週の前の56日のうち会議のあった日の日次 Y の最大を初めて超えた日。
    基準は分析計画11節の「ショックから言及が増えるまで」と同じく「直前の最大」にした。
    国会の日が閲覧数の日より2日以上前（国会の日 ≦ 閲覧数の日 − 2）のショックを
    「国会が先だった」とする。1日以内の前後は判定しない（6節）。どちらかの日が
    決まらないショックは「国会が先だった」としない。
15. 確認として、閲覧数の日を「週の中で日次 A が最大の日」に替えた判定も出す。
    主な版は14の定義である。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from scipy import stats

from kokkai_agenda import attention as at
from kokkai_agenda import panel as pn

DEFAULT_PANEL = Path("data/frozen")
DEFAULT_OUT = Path("reports/main")

# 定義の値（analysis_plan.md 2〜6節）。
WINDOW_BEFORE = 8
WINDOW_AFTER = 12
REF = -1
HORIZONS = tuple(h for h in range(-WINDOW_BEFORE, WINDOW_AFTER + 1) if h != REF)
SUMMARY_H = (1, 2, 3, 4)
PRE_H = tuple(range(-WINDOW_BEFORE, -1))  # −8〜−2
FIRST_SHOCK_WEEK = dt.date(2016, 2, 29)
LAST_SHOCK_WEEK = dt.date(2026, 6, 1)
ALPHA = 0.05
BOOT_REPS = 9999
BOOT_SEED = 20261112
DIET_SHOCK_SPEC = at.Spec(
    threshold=3.0, baseline_weeks=8, log_offset=1, quarantine_weeks=0
)
ROBUST_SCALE = 1.4826
DAY_BASE = 56  # 週の中の前後の基準（前の8週の日数）
MIN_GAP_DAYS = 2  # 1日以内の前後は判定しない

PPML_TOL = 1e-10
PPML_MAX_ITER = 200


def col_of(h: int) -> int:
    return HORIZONS.index(h)


# ---------------------------------------------------------------- 積み上げ


@dataclass
class Event:
    topic: int  # 論点の位置
    week: int  # 週の位置


@dataclass
class Stacked:
    """縦に積んだデータ。行はショック（塊）の順に並ぶ。"""

    y: np.ndarray
    X: np.ndarray  # (N, len(HORIZONS)) 処置×経過週のダミー
    cluster: np.ndarray  # 論点の位置
    stack: np.ndarray  # 塊の番号
    unit: np.ndarray  # 塊の中の論点の番号
    time: np.ndarray  # 塊の中の週の番号（0〜20）
    treated: np.ndarray
    rel: np.ndarray  # 経過週
    count: np.ndarray | None = None
    exposure: np.ndarray | None = None
    n_events: int = 0
    n_controls: list[int] = field(default_factory=list)


def stack_events(
    outcome: np.ndarray,
    events: Sequence[Event],
    shock_all: np.ndarray,
    sample: Sequence[int],
    count: np.ndarray | None = None,
    exposure: np.ndarray | None = None,
) -> Stacked:
    """ショックごとに窓を切り、比較対象と一緒に縦に積む。

    outcome は (論点, 週) の配列で、欠測は nan。shock_all は比較対象を決めるための
    ショックの有無（同じ形の bool）。sample は使う論点の位置。
    """
    n_weeks = outcome.shape[1]
    span = WINDOW_BEFORE + WINDOW_AFTER + 1
    parts: dict[str, list[np.ndarray]] = {
        k: [] for k in ("y", "cl", "st", "un", "tm", "tr", "rel", "cnt", "exp")
    }
    n_controls = []
    sample = list(sample)
    for s, ev in enumerate(events):
        lo, hi = ev.week - WINDOW_BEFORE, ev.week + WINDOW_AFTER
        if lo < 0 or hi >= n_weeks:
            raise ValueError("窓が分析期間からはみ出す")
        controls = [
            j for j in sample if j != ev.topic and not shock_all[j, lo : hi + 1].any()
        ]
        n_controls.append(len(controls))
        units = np.array([ev.topic, *controls], dtype=np.int64)
        grid = outcome[np.ix_(units, np.arange(lo, hi + 1))]
        ui, ti = np.nonzero(~np.isnan(grid))
        parts["y"].append(grid[ui, ti])
        parts["cl"].append(units[ui])
        parts["st"].append(np.full(len(ui), s, dtype=np.int64))
        parts["un"].append(ui.astype(np.int64))
        parts["tm"].append(ti.astype(np.int64))
        parts["tr"].append(ui == 0)
        parts["rel"].append(ti.astype(np.int64) - WINDOW_BEFORE)
        if count is not None:
            parts["cnt"].append(count[units[ui], lo + ti].astype(float))
            parts["exp"].append(exposure[units[ui], lo + ti].astype(float))
    cat = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in parts.items()}
    y = cat["y"].astype(float)
    tr = cat["tr"].astype(bool)
    rel = cat["rel"].astype(np.int64)
    X = np.zeros((len(y), len(HORIZONS)))
    for c, h in enumerate(HORIZONS):
        X[:, c] = (tr & (rel == h)).astype(float)
    assert span == len(HORIZONS) + 1
    return Stacked(
        y=y,
        X=X,
        cluster=cat["cl"].astype(np.int64),
        stack=cat["st"].astype(np.int64),
        unit=cat["un"].astype(np.int64),
        time=cat["tm"].astype(np.int64),
        treated=tr,
        rel=rel,
        count=cat["cnt"].astype(float) if count is not None else None,
        exposure=cat["exp"].astype(float) if count is not None else None,
        n_events=len(events),
        n_controls=n_controls,
    )


def subset(d: Stacked, keep: np.ndarray) -> Stacked:
    return Stacked(
        y=d.y[keep],
        X=d.X[keep],
        cluster=d.cluster[keep],
        stack=d.stack[keep],
        unit=d.unit[keep],
        time=d.time[keep],
        treated=d.treated[keep],
        rel=d.rel[keep],
        count=None if d.count is None else d.count[keep],
        exposure=None if d.exposure is None else d.exposure[keep],
        n_events=d.n_events,
        n_controls=d.n_controls,
    )


# ---------------------------------------------------------------- 固定効果の射影


class Projector:
    """塊ごとに、論点と週のダミーへの射影を引く（決めたこと1）。"""

    def __init__(self, stack: np.ndarray, unit: np.ndarray, time: np.ndarray):
        if len(stack) and np.any(np.diff(stack) < 0):
            raise ValueError("行が塊の順に並んでいない")
        self.n = len(stack)
        bounds = np.flatnonzero(np.diff(stack)) + 1
        self.starts = np.concatenate([[0], bounds, [len(stack)]]).astype(np.int64)
        if self.n == 0:
            self.starts = np.array([0], dtype=np.int64)
        self.designs = []
        for a, b in zip(self.starts[:-1], self.starts[1:], strict=True):
            _, u = np.unique(unit[a:b], return_inverse=True)
            _, t = np.unique(time[a:b], return_inverse=True)
            nu, nt = int(u.max()) + 1, int(t.max()) + 1
            D = np.zeros((b - a, nu + nt - 1))
            r = np.arange(b - a)
            D[r, u] = 1.0
            m = t > 0
            D[r[m], nu + t[m] - 1] = 1.0
            self.designs.append(D)
        self.n_time_levels = sum(
            len(np.unique(time[a:b]))
            for a, b in zip(self.starts[:-1], self.starts[1:], strict=True)
        )
        self._bases: list[np.ndarray] | None = None

    def _orth(self) -> list[np.ndarray]:
        """重みなしの射影に使う、ダミーの張る空間の正規直交基底。"""
        if self._bases is None:
            self._bases = []
            for D in self.designs:
                U, s, _ = np.linalg.svd(D, full_matrices=False)
                tol = s.max() * max(D.shape) * np.finfo(float).eps if s.size else 0
                self._bases.append(U[:, s > tol])
        return self._bases

    def __call__(self, M: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        M = np.asarray(M, dtype=float)
        one = M.ndim == 1
        if one:
            M = M[:, None]
        out = np.empty_like(M)
        bases = self._orth() if w is None else [None] * len(self.designs)
        for (a, b), D, Q in zip(
            zip(self.starts[:-1], self.starts[1:], strict=True),
            self.designs,
            bases,
            strict=True,
        ):
            blk = M[a:b]
            if Q is not None:
                out[a:b] = blk - Q @ (Q.T @ blk)
            else:
                sw = np.sqrt(w[a:b])[:, None]
                coef = np.linalg.lstsq(D * sw, blk * sw, rcond=None)[0]
                out[a:b] = blk - D @ coef
        return out[:, 0] if one else out


# ---------------------------------------------------------------- 線形


@dataclass
class Fit:
    model: str
    names: list[int]  # 推定した係数の h
    coef: np.ndarray
    vcov: np.ndarray
    n_obs: int
    n_clusters: int
    k_dof: int
    c_ss: float
    # ブートストラップに使う中身（線形だけ）
    Xt: np.ndarray | None = None
    resid: np.ndarray | None = None
    bread: np.ndarray | None = None
    cluster: np.ndarray | None = None
    projector: Projector | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def get(self, h: int) -> tuple[float | None, float | None]:
        if h not in self.names:
            return None, None
        i = self.names.index(h)
        return float(self.coef[i]), float(math.sqrt(self.vcov[i, i]))

    def contrast(self, hs: Sequence[int]) -> np.ndarray | None:
        if any(h not in self.names for h in hs):
            return None
        c = np.zeros(len(self.names))
        for h in hs:
            c[self.names.index(h)] = 1.0 / len(hs)
        return c


def _cluster_codes(cluster: np.ndarray) -> tuple[np.ndarray, int]:
    """論点の位置を 0..G−1 に詰める（位置の昇順）。"""
    _, codes = np.unique(cluster, return_inverse=True)
    return codes.astype(np.int64), int(codes.max()) + 1 if len(codes) else 0


def _identified(Xt: np.ndarray, X: np.ndarray) -> np.ndarray:
    """処置の行があり、射影のあとも0でない列。"""
    raw = np.abs(X).sum(axis=0) > 0
    norm = np.sqrt((Xt**2).sum(axis=0))
    return raw & (norm > 1e-8)


def ols_fe(d: Stacked, projector: Projector | None = None) -> Fit:
    proj = projector or Projector(d.stack, d.unit, d.time)
    Z = proj(np.column_stack([d.y, d.X]))
    yt, Xt_all = Z[:, 0], Z[:, 1:]
    keep = _identified(Xt_all, d.X)
    Xt = Xt_all[:, keep]
    names = [h for h, k in zip(HORIZONS, keep, strict=True) if k]
    bread = np.linalg.inv(Xt.T @ Xt)
    b = bread @ (Xt.T @ yt)
    e = yt - Xt @ b
    g, G = _cluster_codes(d.cluster)
    scores = np.zeros((G, Xt.shape[1]))
    np.add.at(scores, g, Xt * e[:, None])
    n = len(yt)
    k = Xt.shape[1] + proj.n_time_levels - 1
    c_ss = (G / (G - 1)) * ((n - 1) / (n - k))
    V = c_ss * bread @ (scores.T @ scores) @ bread
    return Fit(
        "linear",
        names,
        b,
        V,
        n,
        G,
        k,
        c_ss,
        Xt=Xt,
        resid=e,
        bread=bread,
        cluster=g,
        projector=proj,
    )


def wald_f(fit: Fit, hs: Sequence[int]) -> dict[str, Any]:
    """係数 hs がすべて0という仮説のワルド検定（決めたこと6）。"""
    idx = [fit.names.index(h) for h in hs if h in fit.names]
    if not idx:
        return {"f_stat": None, "df1": 0, "df2": None, "p_value": None}
    b = fit.coef[idx]
    V = fit.vcov[np.ix_(idx, idx)]
    w = float(b @ np.linalg.solve(V, b))
    q = len(idx)
    df2 = fit.n_clusters - 1
    return {
        "f_stat": w / q,
        "df1": q,
        "df2": df2,
        "p_value": float(stats.f.sf(w / q, q, df2)),
        "wald_chi2": w,
    }


# ---------------------------------------------------------------- ブートストラップ


def rademacher(reps: int, n_clusters: int, seed: int = BOOT_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=(reps, n_clusters)).astype(float) * 2.0 - 1.0


@dataclass
class WildBoot:
    """制約つきワイルドクラスタ・ブートストラップの t を θ0 の式として持つ。"""

    theta_hat: float
    se: float
    num_u: np.ndarray  # (B,)
    num_v: np.ndarray
    p0: np.ndarray
    p1: np.ndarray
    p2: np.ndarray
    c_ss: float

    def tstats(self, theta0: float) -> tuple[float, np.ndarray]:
        delta = self.theta_hat - theta0
        t = delta / self.se
        num = self.num_u + delta * self.num_v
        den2 = self.c_ss * (self.p0 + 2 * delta * self.p1 + delta * delta * self.p2)
        den = np.sqrt(np.maximum(den2, 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            ts = np.where(den > 0, num / den, 0.0)
        return t, ts

    def pvalue(self, theta0: float) -> float:
        t, ts = self.tstats(theta0)
        return float(np.mean(np.abs(ts) >= abs(t) - 1e-12))

    def interval(self, alpha: float = ALPHA) -> tuple[float, float]:
        """検定の反転（決めたこと9）。"""
        return (self._bound(-1.0, alpha), self._bound(1.0, alpha))

    def _bound(self, sign: float, alpha: float) -> float:
        inner = self.theta_hat
        step = self.se if self.se > 0 else 1.0
        outer = inner + sign * step
        for _ in range(200):
            if self.pvalue(outer) < alpha:
                break
            inner = outer
            step *= 2.0
            outer = self.theta_hat + sign * step
        else:
            return math.inf * sign
        for _ in range(200):
            mid = 0.5 * (inner + outer)
            if self.pvalue(mid) < alpha:
                outer = mid
            else:
                inner = mid
            if abs(outer - inner) <= 1e-12 * (1.0 + abs(self.theta_hat)) + 1e-14:
                break
        return 0.5 * (inner + outer)


def wild_bootstrap(fit: Fit, c: np.ndarray, weights: np.ndarray) -> WildBoot:
    """線形の推定で、c'β = θ0 を課したブートストラップを用意する（決めたこと8、10）。

    weights は (B, G) のラーデマッハ重み。列はクラスタの番号（論点の位置の昇順）。
    """
    Xt, u, A, g = fit.Xt, fit.resid, fit.bread, fit.cluster
    G = fit.n_clusters
    a = A @ c
    caa = float(c @ a)
    xa = Xt @ a
    v = xa / caa  # 制約つきの残差 = û + δ v

    def parts(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # m_g = Σ_{i∈g} xa_i r_i、S_g = Xt_g' r_g
        m = np.bincount(g, weights=xa * r, minlength=G)
        S = np.zeros((G, Xt.shape[1]))
        np.add.at(S, g, Xt * r[:, None])
        # C[h, g] = Σ_{i∈h} xa_i (M_FE(r ⊙ 1_g))_i
        C = np.zeros((G, G))
        chunk = 32
        for start in range(0, G, chunk):
            gs = range(start, min(G, start + chunk))
            R = np.zeros((len(r), len(gs)))
            for j, gg in enumerate(gs):
                sel = g == gg
                R[sel, j] = r[sel]
            P = fit.projector(R)
            for j, gg in enumerate(gs):
                C[:, gg] = np.bincount(g, weights=xa * P[:, j], minlength=G)
        # M[h, g] = a' H_h A s_g,  H_h = Xt_h' Xt_h
        Rh = np.zeros((G, Xt.shape[1]))
        np.add.at(Rh, g, Xt * xa[:, None])  # H_h a
        M = Rh @ A @ S.T
        return m, C - M

    m_u, K_u = parts(u)
    m_v, K_v = parts(v)
    theta_hat = float(c @ fit.coef)
    se = math.sqrt(fit.c_ss * float(m_u @ m_u))
    Qu = weights @ K_u.T  # (B, G): q_bh
    Qv = weights @ K_v.T
    return WildBoot(
        theta_hat=theta_hat,
        se=se,
        num_u=weights @ m_u,
        num_v=weights @ m_v,
        p0=(Qu * Qu).sum(axis=1),
        p1=(Qu * Qv).sum(axis=1),
        p2=(Qv * Qv).sum(axis=1),
        c_ss=fit.c_ss,
    )


# ---------------------------------------------------------------- ポアソン


def drop_all_zero(d: Stacked) -> tuple[Stacked, int]:
    """一致した発言数がすべて0の論点×ショックと週×ショックの行を繰り返し落とす。"""
    keep = np.ones(len(d.y), dtype=bool)
    unit_key = d.stack * 10_000 + d.unit
    time_key = d.stack * 10_000 + d.time
    while True:
        changed = False
        for key in (unit_key, time_key):
            _, inv = np.unique(key[keep], return_inverse=True)
            tot = np.bincount(inv, weights=d.count[keep])
            bad = tot[inv] <= 0
            if bad.any():
                idx = np.flatnonzero(keep)
                keep[idx[bad]] = False
                changed = True
        if not changed:
            break
    return subset(d, keep), int((~keep).sum())


def ppml_fe(d0: Stacked) -> Fit:
    """ポアソン擬似最尤（決めたこと11）。"""
    d, n_dropped = drop_all_zero(d0)
    if not d.treated.any():
        raise RuntimeError("すべて0の行を落とすと処置の行が残らない")
    proj = Projector(d.stack, d.unit, d.time)
    y = d.count
    off = np.log(d.exposure)
    keep = np.abs(d.X).sum(axis=0) > 0
    X = d.X[:, keep]
    names = [h for h, k in zip(HORIZONS, keep, strict=True) if k]
    mu = (y + y.mean()) / 2.0
    xb = np.log(mu) - off
    dev_old = math.inf
    converged = False
    b = np.zeros(X.shape[1])
    n_iter = 0
    while n_iter < PPML_MAX_ITER:
        n_iter += 1
        z = xb + (y - mu) / mu
        Z = proj(np.column_stack([z, X]), w=mu)
        zt, Xt = Z[:, 0], Z[:, 1:]
        XtW = Xt.T * mu
        b = np.linalg.solve(XtW @ Xt, XtW @ zt)
        resid = zt - Xt @ b
        xb = z - resid
        mu = np.exp(xb + off)
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(y > 0, y * np.log(y / mu), 0.0)
        dev = float(2.0 * np.sum(term - (y - mu)))
        if abs(dev - dev_old) / (0.1 + abs(dev)) < PPML_TOL:
            converged = True
            break
        dev_old = dev
    if not converged:
        raise RuntimeError("ポアソンの推定が収束しない")
    Xt = proj(X, w=mu)
    bread = np.linalg.inv((Xt.T * mu) @ Xt)
    g, G = _cluster_codes(d.cluster)
    scores = np.zeros((G, X.shape[1]))
    np.add.at(scores, g, Xt * (y - mu)[:, None])
    n = len(y)
    k = X.shape[1] + proj.n_time_levels - 1
    c_ss = (G / (G - 1)) * ((n - 1) / (n - k))
    V = c_ss * bread @ (scores.T @ scores) @ bread
    return Fit(
        "poisson",
        names,
        b,
        V,
        n,
        G,
        k,
        c_ss,
        extra={"n_dropped_all_zero": n_dropped, "iterations": n_iter},
    )


# ---------------------------------------------------------------- 1つの推定


def summarize(
    fit: Fit,
    d: Stacked,
    boot_weights_fn: Callable[[int], np.ndarray] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """要約値、区間、事前の傾向の検定、係数の表。"""
    df = fit.n_clusters - 1
    tq = float(stats.t.ppf(1 - ALPHA / 2, df))
    c = fit.contrast(SUMMARY_H)
    row: dict[str, Any] = {
        "model": fit.model,
        "n_obs": fit.n_obs,
        "n_clusters": fit.n_clusters,
        "k_dof": fit.k_dof,
    }
    if c is not None:
        th = float(c @ fit.coef)
        se = math.sqrt(float(c @ fit.vcov @ c))
        row.update(
            summary=th,
            summary_se=se,
            crve_ci_lo=th - tq * se,
            crve_ci_hi=th + tq * se,
            crve_p=float(2 * stats.t.sf(abs(th / se), df)) if se > 0 else None,
        )
    else:
        row.update(
            summary=None, summary_se=None, crve_ci_lo=None, crve_ci_hi=None, crve_p=None
        )
    row.update(
        boot_ci_lo=None, boot_ci_hi=None, boot_p=None, boot_reps=None, boot_seed=None
    )
    if c is not None and boot_weights_fn is not None and fit.model == "linear":
        W = boot_weights_fn(fit.n_clusters)
        wb = wild_bootstrap(fit, c, W)
        lo, hi = wb.interval(ALPHA)
        row.update(
            boot_ci_lo=lo,
            boot_ci_hi=hi,
            boot_p=wb.pvalue(0.0),
            boot_reps=W.shape[0],
            boot_seed=BOOT_SEED,
        )
    pre = wald_f(fit, PRE_H)
    row.update(
        pretrend_f=pre["f_stat"],
        pretrend_df1=pre["df1"],
        pretrend_df2=pre["df2"],
        pretrend_p=pre["p_value"],
    )
    row.update({f"extra_{k}": v for k, v in fit.extra.items()})
    coefs = []
    for h in range(-WINDOW_BEFORE, WINDOW_AFTER + 1):
        if h == REF:
            coefs.append(
                {
                    "model": fit.model,
                    "h": h,
                    "coef": 0.0,
                    "se": None,
                    "lo": None,
                    "hi": None,
                }
            )
            continue
        b, s = fit.get(h)
        coefs.append(
            {
                "model": fit.model,
                "h": h,
                "coef": b,
                "se": s,
                "lo": None if b is None else b - tq * s,
                "hi": None if b is None else b + tq * s,
            }
        )
    return row, coefs


def describe_sample(d: Stacked) -> dict[str, Any]:
    tr = d.treated
    pre = tr & (d.rel == REF)
    return {
        "n_events": d.n_events,
        "n_events_with_rows": int(len(np.unique(d.stack[tr]))) if tr.any() else 0,
        "n_treated_topics": int(len(np.unique(d.cluster[tr]))) if tr.any() else 0,
        "n_control_units": int(sum(d.n_controls)),
        "n_events_without_controls": int(sum(1 for n in d.n_controls if n == 0)),
        "mean_controls_per_event": (
            float(np.mean(d.n_controls)) if d.n_controls else None
        ),
        "n_rows": int(len(d.y)),
        "n_rows_treated": int(tr.sum()),
        "treated_mean_at_ref": float(d.y[pre].mean()) if pre.any() else None,
        "n_treated_ref_rows": int(pre.sum()),
    }


# ---------------------------------------------------------------- 入力


@dataclass
class PanelData:
    topics: list[str]
    weeks: list[dt.date]
    main: np.ndarray
    y: np.ndarray
    n_match: np.ndarray
    n_all: np.ndarray
    att: np.ndarray
    shock: np.ndarray
    shock_z: np.ndarray
    in_session: np.ndarray  # (週,)
    trigger_rank: np.ndarray
    trigger_category: np.ndarray
    trigger_outside: np.ndarray  # object: None / True / False
    days: list[dt.date] = field(default_factory=list)
    att_day: np.ndarray | None = None
    y_day: np.ndarray | None = None


def _grid(cols, key, ti, wi, shape, dtype=float, fill=np.nan):
    out = np.full(shape, fill, dtype=dtype)
    for t, w, v in zip(cols["topic_id"], cols[key[0]], cols[key[1]], strict=True):
        if v is not None:
            out[ti[t], wi[w]] = v
    return out


def load_panel(panel_dir: Path, daily: bool = True) -> PanelData:
    panel_dir = Path(panel_dir)
    cols = pq.read_table(panel_dir / pn.WEEKLY_FILE).to_pydict()
    topics = list(dict.fromkeys(cols["topic_id"]))
    weeks = sorted(set(cols["week_start"]))
    ti = {t: i for i, t in enumerate(topics)}
    wi = {w: i for i, w in enumerate(weeks)}
    shape = (len(topics), len(weeks))
    main = np.zeros(len(topics), dtype=bool)
    for t, m in zip(cols["topic_id"], cols["main_analysis"], strict=True):
        main[ti[t]] = m
    in_session = np.zeros(len(weeks), dtype=bool)
    for w, s in zip(cols["week_start"], cols["in_session"], strict=True):
        in_session[wi[w]] = s
    trig_cat = np.full(shape, None, dtype=object)
    trig_out = np.full(shape, None, dtype=object)
    for t, w, c, o in zip(
        cols["topic_id"],
        cols["week_start"],
        cols["trigger_category"],
        cols["trigger_outside_politics"],
        strict=True,
    ):
        trig_cat[ti[t], wi[w]] = c
        trig_out[ti[t], wi[w]] = o
    p = PanelData(
        topics=topics,
        weeks=weeks,
        main=main,
        y=_grid(cols, ("week_start", "y_per_1000"), ti, wi, shape),
        n_match=_grid(cols, ("week_start", "n_match"), ti, wi, shape),
        n_all=_grid(cols, ("week_start", "n_speeches_all"), ti, wi, shape),
        att=_grid(cols, ("week_start", "attention"), ti, wi, shape),
        shock=_grid(cols, ("week_start", "shock_main"), ti, wi, shape, bool, False),
        shock_z=_grid(cols, ("week_start", "shock_z"), ti, wi, shape),
        in_session=in_session,
        trigger_rank=_grid(cols, ("week_start", "trigger_rank"), ti, wi, shape),
        trigger_category=trig_cat,
        trigger_outside=trig_out,
    )
    if daily:
        dc = pq.read_table(
            panel_dir / pn.DAILY_FILE,
            columns=[
                "topic_id",
                "date",
                "n_match",
                "n_speeches_all",
                "had_meeting",
                "attention",
            ],
        ).to_pydict()
        days = sorted(set(dc["date"]))
        di = {d: i for i, d in enumerate(days)}
        dshape = (len(topics), len(days))
        p.days = days
        p.att_day = _grid(dc, ("date", "attention"), ti, di, dshape)
        yd = np.full(dshape, np.nan)
        for t, d, nm, na, hm in zip(
            dc["topic_id"],
            dc["date"],
            dc["n_match"],
            dc["n_speeches_all"],
            dc["had_meeting"],
            strict=True,
        ):
            if hm and na and na > 0:
                yd[ti[t], di[d]] = 1000.0 * nm / na
        p.y_day = yd
    return p


# ---------------------------------------------------------------- ショックの選び方


def in_window(weeks: Sequence[dt.date], w: int) -> bool:
    return FIRST_SHOCK_WEEK <= weeks[w] <= LAST_SHOCK_WEEK


def attention_events(p: PanelData, sample: Sequence[int]) -> list[Event]:
    out = []
    for i in sample:
        for w in np.flatnonzero(p.shock[i]):
            if in_window(p.weeks, int(w)):
                out.append(Event(i, int(w)))
    out.sort(key=lambda e: (e.week, e.topic))
    return out


def diet_shocks(
    y: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, int]]:
    """会議のあった週だけの系列で国会側のショックを決める（決めたこと12）。

    y は1論点の週の Y（欠測は nan）。返り値は、ショックの有無（週の長さの bool）、
    ショックの記録、件数（会議のあった週、条件1を満たす週、そのうち中央絶対偏差が0の週）。
    """
    pos = np.flatnonzero(~np.isnan(y))
    ym = [float(y[i]) for i in pos]
    bases = at.baselines(ym, DIET_SHOCK_SPEC.baseline_weeks, ROBUST_SCALE)
    adopted = at.detect_shocks(ym, [], DIET_SHOCK_SPEC, ROBUST_SCALE)
    out = np.zeros(len(y), dtype=bool)
    rows = []
    for j, base in adopted:
        out[pos[j]] = True
        rows.append(
            {
                "week_pos": int(pos[j]),
                "y": ym[j],
                "baseline_median": base.median,
                "baseline_mad": base.mad,
                "z": base.z,
            }
        )
    eligible = [b for b in bases if b is not None]
    counts = {
        "n_meeting_weeks": len(pos),
        "n_eligible_weeks": len(eligible),
        "n_mad_zero_weeks": sum(1 for b in eligible if b.z is None),
        "n_shocks": len(adopted),
    }
    return out, rows, counts


# ---------------------------------------------------------------- 週の中の前後


def first_exceed(values: np.ndarray, base: np.ndarray) -> int | None:
    """values（7日）のうち、base の値のある日の最大を初めて超えた日の位置。"""
    b = base[~np.isnan(base)]
    if b.size == 0:
        return None
    m = float(b.max())
    for k, v in enumerate(values):
        if not np.isnan(v) and v > m:
            return k
    return None


def within_week_order(
    att_day: np.ndarray, y_day: np.ndarray, start: int
) -> dict[str, Any]:
    """1つのショックについて、週の中の閲覧数と国会の増加の日（決めたこと14、15）。

    att_day と y_day は1論点の日次の値、start はショックの週の月曜の位置。
    """
    week = slice(start, start + 7)
    base = slice(max(0, start - DAY_BASE), start)
    a_day = first_exceed(att_day[week], att_day[base])
    d_day = first_exceed(y_day[week], y_day[base])
    aw = att_day[week]
    a_peak = None if np.all(np.isnan(aw)) else int(np.nanargmax(aw))
    first = a_day is not None and d_day is not None and d_day <= a_day - MIN_GAP_DAYS
    first_peak = (
        a_peak is not None and d_day is not None and d_day <= a_peak - MIN_GAP_DAYS
    )
    return {
        "attention_day": a_day,
        "attention_peak_day": a_peak,
        "diet_day": d_day,
        "diet_first": bool(first),
        "diet_first_peak": bool(first_peak),
    }


# ---------------------------------------------------------------- 判断の規則


def stage_rule(row: dict[str, Any], stage: str) -> dict[str, Any]:
    """5節の判断の規則を機械的に当てる。stage は "B" か "C"。"""
    th, lo, hi, pp = (
        row.get("summary"),
        row.get("boot_ci_lo"),
        row.get("boot_ci_hi"),
        row.get("pretrend_p"),
    )
    if th is None or lo is None:
        return {"stage": stage, "verdict": "not_estimable", "met": False}
    excludes = lo > 0 or hi < 0
    rejected = pp is not None and pp < ALPHA
    met = th > 0 and lo > 0 and not rejected
    if rejected:
        verdict = "pretrend_rejected"
    elif not excludes:
        verdict = "not_confirmed" if stage == "B" else "cannot_judge"
    elif th > 0:
        verdict = "supported"
    else:
        verdict = "negative"
    return {
        "stage": stage,
        "summary": th,
        "boot_ci": [lo, hi],
        "ci_excludes_zero": excludes,
        "positive": th > 0,
        "pretrend_p": pp,
        "pretrend_rejected": rejected,
        "met": met,
        "verdict": verdict,
        # 区間が0を含むとき、否定できる効果の大きさ（区間の外）
        "ruled_out_above": hi if not excludes else None,
        "ruled_out_below": lo if not excludes else None,
    }


# ---------------------------------------------------------------- 全体


def _write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: list[str] = []
    for r in rows:
        for k in r:
            if k not in header:
                header.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in header})


def _fmt(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, float | np.floating):
        return repr(float(v))
    if isinstance(v, dt.date):
        return v.isoformat()
    return v


def _json_default(o: Any) -> Any:
    if isinstance(o, dt.date):
        return o.isoformat()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


@dataclass
class Spec:
    name: str
    label: str
    outcome: str  # "y" か "attention"
    events: list[Event]
    shock_all: np.ndarray
    sample: list[int]
    poisson: bool


def estimate(
    p: PanelData, spec: Spec, reps: int, say=print
) -> tuple[list[dict], list[dict], dict[str, Any]]:
    t0 = time.perf_counter()
    if spec.outcome == "y":
        d = stack_events(
            p.y, spec.events, spec.shock_all, spec.sample, p.n_match, p.n_all
        )
    else:
        d = stack_events(p.att, spec.events, spec.shock_all, spec.sample)
    info = describe_sample(d)
    rows, coefs = [], []
    if not d.treated.any():
        rows = [{"model": "linear", "error": "no_treated_rows"}]
        if spec.poisson:
            rows.append({"model": "poisson", "error": "no_treated_rows"})
        for r in rows:
            r.update({"estimation": spec.name, **info})
        say(f"  {spec.name}: 処置の行がない")
        return rows, coefs, {}
    lin = ols_fe(d)
    t1 = time.perf_counter()
    r, c = summarize(lin, d, lambda G: rademacher(reps, G))
    t2 = time.perf_counter()
    rows.append(r)
    coefs += c
    timing = {"linear_sec": t1 - t0, "bootstrap_sec": t2 - t1}
    if spec.poisson:
        try:
            pf = ppml_fe(d)
            r, c = summarize(pf, d, None)
        except (RuntimeError, np.linalg.LinAlgError) as e:
            r, c = {"model": "poisson", "error": str(e)}, []
        rows.append(r)
        coefs += c
        timing["poisson_sec"] = time.perf_counter() - t2
    for r in rows:
        r.update({"estimation": spec.name, **info})
    for c in coefs:
        c["estimation"] = spec.name
    say(
        f"  {spec.name}: ショック {info['n_events']}、行 {info['n_rows']}、"
        + "、".join(f"{k} {v:.1f}秒" for k, v in timing.items())
    )
    return rows, coefs, timing


def run(
    panel_dir: Path,
    out_dir: Path,
    reps: int = BOOT_REPS,
    plot: bool = True,
    say=print,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = load_panel(panel_dir)
    T = len(p.topics)
    main52 = [i for i in range(T) if p.main[i]]
    all55 = list(range(T))
    ev52 = attention_events(p, main52)
    ev55 = attention_events(p, all55)

    # 週の中の前後
    shock_rows = []
    order = {}
    for e in ev55:
        start = p.days.index(p.weeks[e.week])
        o = within_week_order(p.att_day[e.topic], p.y_day[e.topic], start)
        order[(e.topic, e.week)] = o
        tr = p.trigger_outside[e.topic, e.week]
        rank = p.trigger_rank[e.topic, e.week]
        shock_rows.append(
            {
                "topic_id": p.topics[e.topic],
                "week_start": p.weeks[e.week],
                "main_analysis": bool(p.main[e.topic]),
                "shock_z": float(p.shock_z[e.topic, e.week]),
                "in_session": bool(p.in_session[e.week]),
                "trigger_rank": None if np.isnan(rank) else int(rank),
                "trigger_category": p.trigger_category[e.topic, e.week],
                "trigger_outside_politics": tr,
                **o,
            }
        )

    def sel(events, pred):
        return [e for e in events if pred(e)]

    def is_top30(e):
        return not np.isnan(p.trigger_rank[e.topic, e.week])

    # 国会側のショック（RQ4）
    diet_shock = np.zeros_like(p.shock)
    diet_rows, diet_topic_rows = [], []
    for i in range(T):
        flags, rows, counts = diet_shocks(p.y[i])
        diet_shock[i] = flags
        y = p.y[i][~np.isnan(p.y[i])]
        diet_topic_rows.append(
            {
                "topic_id": p.topics[i],
                "main_analysis": bool(p.main[i]),
                **counts,
                "n_shocks_in_window": int(
                    sum(1 for r in rows if in_window(p.weeks, r["week_pos"]))
                ),
                "mean_y": float(y.mean()),
                "share_zero_weeks": float((y == 0).mean()),
                "n_attention_shocks": int(p.shock[i].sum()),
            }
        )
        for r in rows:
            w = r.pop("week_pos")
            diet_rows.append(
                {
                    "topic_id": p.topics[i],
                    "week_start": p.weeks[w],
                    "main_analysis": bool(p.main[i]),
                    "in_window": in_window(p.weeks, w),
                    **r,
                }
            )
    ev_diet = []
    for i in main52:
        for w in np.flatnonzero(diet_shock[i]):
            if in_window(p.weeks, int(w)):
                ev_diet.append(Event(i, int(w)))
    ev_diet.sort(key=lambda e: (e.week, e.topic))

    S = p.shock
    specs = [
        Spec("main52", "主仕様（52論点）", "y", ev52, S, main52, True),
        Spec("all55", "55論点", "y", ev55, S, all55, True),
        Spec(
            "in_session",
            "会期中のショック",
            "y",
            sel(ev52, lambda e: p.in_session[e.week]),
            S,
            main52,
            True,
        ),
        Spec(
            "out_of_session",
            "閉会中のショック",
            "y",
            sel(ev52, lambda e: not p.in_session[e.week]),
            S,
            main52,
            True,
        ),
        Spec(
            "outside_politics",
            "政治の外がきっかけ（段階C）",
            "y",
            sel(ev52, lambda e: p.trigger_outside[e.topic, e.week] is True),
            S,
            main52,
            True,
        ),
        Spec(
            "top30",
            "上位30件（参考）",
            "y",
            sel(ev52, is_top30),
            S,
            main52,
            True,
        ),
        Spec(
            "top30_not_outside",
            "上位30件のうち政治の外でない（参考）",
            "y",
            sel(
                ev52,
                lambda e: is_top30(e) and p.trigger_outside[e.topic, e.week] is False,
            ),
            S,
            main52,
            True,
        ),
        Spec(
            "excl_diet_first",
            "週の中で国会が先だったショックを除く",
            "y",
            sel(ev52, lambda e: not order[(e.topic, e.week)]["diet_first"]),
            S,
            main52,
            True,
        ),
        Spec(
            "excl_diet_first_peak",
            "同上（閲覧数の日を週の最大の日にした確認）",
            "y",
            sel(ev52, lambda e: not order[(e.topic, e.week)]["diet_first_peak"]),
            S,
            main52,
            True,
        ),
        Spec(
            "rq4_diet_to_attention",
            "国会側のショックと注目（RQ4）",
            "attention",
            ev_diet,
            diet_shock,
            main52,
            False,
        ),
    ]

    say("推定")
    est_rows, coef_rows, timing = [], [], {}
    for sp in specs:
        r, c, tm = estimate(p, sp, reps, say=say)
        for x in r:
            x["label"] = sp.label
        est_rows += r
        coef_rows += c
        timing[sp.name] = tm

    def get(name, model="linear"):
        return next(
            r for r in est_rows if r["estimation"] == name and r["model"] == model
        )

    m_lin, m_poi = get("main52"), get("main52", "poisson")
    same_dir = None
    if m_lin.get("summary") is not None and m_poi.get("summary") is not None:
        same_dir = (m_lin["summary"] > 0) == (m_poi["summary"] > 0)
    excl = sum(1 for e in ev52 if order[(e.topic, e.week)]["diet_first"])
    excl_peak = sum(1 for e in ev52 if order[(e.topic, e.week)]["diet_first_peak"])
    summary = {
        "panel": json.loads((Path(panel_dir) / pn.MANIFEST_FILE).read_text("utf-8"))[
            "outputs"
        ],
        "settings": {
            "window": [-WINDOW_BEFORE, WINDOW_AFTER],
            "reference": REF,
            "summary_horizons": list(SUMMARY_H),
            "pretrend_horizons": list(PRE_H),
            "shock_weeks": [FIRST_SHOCK_WEEK, LAST_SHOCK_WEEK],
            "boot_reps": reps,
            "boot_seed": BOOT_SEED,
            "alpha": ALPHA,
        },
        "n_topics": {"main52": len(main52), "all55": len(all55)},
        "stage_b": stage_rule(m_lin, "B"),
        "stage_c": stage_rule(get("outside_politics"), "C"),
        "linear_poisson_same_direction": same_dir,
        "within_week": {
            "n_shocks_main52": len(ev52),
            "n_diet_first": excl,
            "n_diet_first_peak": excl_peak,
            "n_attention_day_defined": sum(
                1 for e in ev52 if order[(e.topic, e.week)]["attention_day"] is not None
            ),
            "n_diet_day_defined": sum(
                1 for e in ev52 if order[(e.topic, e.week)]["diet_day"] is not None
            ),
        },
        "rq4": {
            "n_diet_shocks_main52": sum(
                r["n_shocks"] for r in diet_topic_rows if r["main_analysis"]
            ),
            "n_diet_shocks_main52_in_window": len(ev_diet),
            "n_topics_with_diet_shock_in_window": len({e.topic for e in ev_diet}),
            "n_meeting_weeks_main52": sum(
                r["n_meeting_weeks"] for r in diet_topic_rows if r["main_analysis"]
            ),
            "n_eligible_weeks_main52": sum(
                r["n_eligible_weeks"] for r in diet_topic_rows if r["main_analysis"]
            ),
            "n_mad_zero_weeks_main52": sum(
                r["n_mad_zero_weeks"] for r in diet_topic_rows if r["main_analysis"]
            ),
            "spearman_mean_y_vs_n_shocks": _spearman(
                [r["mean_y"] for r in diet_topic_rows if r["main_analysis"]],
                [r["n_shocks"] for r in diet_topic_rows if r["main_analysis"]],
            ),
            "spearman_share_zero_vs_n_shocks": _spearman(
                [r["share_zero_weeks"] for r in diet_topic_rows if r["main_analysis"]],
                [r["n_shocks"] for r in diet_topic_rows if r["main_analysis"]],
            ),
        },
        "trigger_counts_main52": dict(
            sorted(
                Counter(
                    str(p.trigger_category[e.topic, e.week])
                    for e in ev52
                    if is_top30(e)
                ).items()
            )
        ),
    }

    _write_csv(est_rows, out_dir / "estimates.csv")
    _write_csv(coef_rows, out_dir / "coefs.csv")
    _write_csv(shock_rows, out_dir / "shocks.csv")
    _write_csv(diet_rows, out_dir / "diet_shocks.csv")
    _write_csv(diet_topic_rows, out_dir / "diet_shock_topics.csv")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, default=_json_default) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (out_dir / "runtime.json").write_text(
        json.dumps(timing, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    if plot:
        plot_figures(coef_rows, est_rows, out_dir)
    return summary


def _spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    r = stats.spearmanr(x, y)
    return None if np.isnan(r.statistic) else float(r.statistic)


# ---------------------------------------------------------------- 図


def plot_figures(coef_rows, est_rows, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    font = at._japanese_font()
    if font:
        plt.rcParams["font.family"] = font

    def series(name, model):
        rs = [r for r in coef_rows if r["estimation"] == name and r["model"] == model]
        hs = [r["h"] for r in rs if r["coef"] is not None]
        b = [r["coef"] for r in rs if r["coef"] is not None]
        lo = [
            r["lo"] if r["lo"] is not None else r["coef"]
            for r in rs
            if r["coef"] is not None
        ]
        hi = [
            r["hi"] if r["hi"] is not None else r["coef"]
            for r in rs
            if r["coef"] is not None
        ]
        return hs, b, lo, hi

    def panel(ax, name, model, color, title, ylabel):
        hs, b, lo, hi = series(name, model)
        ax.axhline(0, color="#888888", linewidth=0.8)
        ax.axvline(-0.5, color="#888888", linestyle=":", linewidth=0.8)
        ax.vlines(hs, lo, hi, color=color, linewidth=1.2)
        ax.plot(hs, b, "o", color=color, markersize=3.5)
        ax.axvspan(0.5, 4.5, color="#f0e0c0", alpha=0.5, linewidth=0)
        ax.set_xticks(range(-WINDOW_BEFORE, WINDOW_AFTER + 1, 2))
        ax.set_xlabel("ショックからの週（0がショックの週、基準は −1週）")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(True, linewidth=0.3, alpha=0.6)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=110)
    panel(
        axes[0],
        "main52",
        "linear",
        "#c0392b",
        "線形（Y、発言1,000件あたり）",
        "係数と95%区間",
    )
    panel(
        axes[1],
        "main52",
        "poisson",
        "#3a6ea5",
        "ポアソン擬似最尤（対数の比）",
        "係数と95%区間",
    )
    fig.suptitle("注目ショックのあとの国会での言及（主分析の52論点）")
    fig.tight_layout()
    fig.savefig(out_dir / "main_coefs.png", metadata={"Software": None})
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), dpi=110, sharey=True)
    for ax, name, title in (
        (axes[0], "in_session", "会期中のショック"),
        (axes[1], "out_of_session", "閉会中のショック"),
        (axes[2], "outside_politics", "政治の外がきっかけ（段階C）"),
    ):
        panel(ax, name, "linear", "#c0392b", title, "係数と95%区間（Y）")
    fig.suptitle("ショックの種類別の推定（線形）")
    fig.tight_layout()
    fig.savefig(out_dir / "rq3_coefs.png", metadata={"Software": None})
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.8), dpi=110)
    panel(
        ax,
        "rq4_diet_to_attention",
        "linear",
        "#3a6ea5",
        "国会側のショックのあとの注目 A（対数）",
        "係数と95%区間（A）",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "rq4_coefs.png", metadata={"Software": None})
    plt.close(fig)

    rows = [
        r
        for r in est_rows
        if r["model"] == "linear"
        and r["estimation"] != "rq4_diet_to_attention"
        and r.get("summary") is not None
    ]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(rows) + 1.2), dpi=110)
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows, strict=True):
        ax.hlines(y, r["boot_ci_lo"], r["boot_ci_hi"], color="#c0392b", linewidth=1.4)
        ax.plot(r["summary"], y, "o", color="#c0392b", markersize=4)
    ax.axvline(0, color="#888888", linewidth=0.8)
    ax.set_yticks(ys)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=8)
    ax.set_xlabel("1〜4週の係数の平均（Y、発言1,000件あたり）と95%区間", fontsize=9)
    ax.set_title("要約値（線形、ワイルドクラスタ・ブートストラップ）", fontsize=10)
    ax.grid(True, axis="x", linewidth=0.3, alpha=0.6)
    fig.tight_layout()
    fig.savefig(out_dir / "summary_forest.png", metadata={"Software": None})
    plt.close(fig)


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m kokkai_agenda.eventstudy")
    p.add_argument("--panel-dir", type=Path, default=DEFAULT_PANEL)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument(
        "--reps",
        type=int,
        default=BOOT_REPS,
        help="ブートストラップの回数（既定 9999）",
    )
    p.add_argument("--no-plot", action="store_true", help="図を描かない")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    summary = run(args.panel_dir, args.out_dir, reps=args.reps, plot=not args.no_plot)
    print(
        json.dumps(
            {k: summary[k] for k in ("stage_b", "stage_c")},
            ensure_ascii=False,
            indent=1,
            default=_json_default,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
