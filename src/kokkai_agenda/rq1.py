"""RQ1（注目と国会のどちらが先に動くか）の記述的な集計。

    python -m kokkai_agenda.rq1 --panel-dir data/frozen --out-dir reports/rq1

定義は reports/analysis_plan.md 11節「2026-11-15 RQ1 の集計の定義」と5節（段階A）に
よる。入力は固定パネル（data/frozen/panel_v1*.parquet）だけで、パネルは書き換えない。
乱数は使わない。

定義に書かれていない細部は、集計を回す前に次のように決めた。

1. 会議のあった週は、Y が欠測でない週とする。会議が1日あったが全発言数が0だった
   2017-11-06の週は、Y が欠測なので会議のない週と同じに扱う。日次も同じで、Y_d が
   欠測でない日（会議があり全発言数が1以上の日）を会議のあった日とする。
2. 相互相関のピークが同じ値のときは |k| の小さいほう、それも同じなら k の小さいほうを
   とる。組が52以上の k が1つもない論点は「定義なし」とする。
3. 固定効果（論点と時点）は、交互に平均を引く方法（交互射影）で取り除き、残りを
   最小二乗で解く。収束の判定は、1回の更新の変化の最大が 1e-11 ×（1 + 値の最大）
   未満になったときである。
4. 標準誤差は論点でクラスタ化したサンドイッチ型で、小標本の補正
   G/(G−1) × (N−1)/(N−K) をかける。K は傾きの数と時点の固定効果の水準の数 − 1 の和。
   論点の固定効果はクラスタの中に入れ子なので数えない。
5. ワルド検定は F = W/q を自由度 (q, G−1) の F 分布と比べる（W はクラスタ化した
   分散によるワルド統計量、q は制約の数、G は論点の数）。カイ二乗分布による p 値も
   並べるが、判断には F の p 値を使う。
6. カプラン・マイヤーでは、同じ時点に出来事と打ち切りがあるとき、打ち切りはその時点の
   出来事のあとに起きたとみなす（打ち切りの単位も、その時点のリスク集合に入る）。
7. 同じ論点の次のショックが t_e + 12 までに来たときは、その週の前の週までを追い、
   そこで打ち切る。次のショックの週の Y は使わない。
8. 比較対象は (ショック, 論点) の組ごとに1単位とする。同じ週に複数のショックがあれば、
   同じ論点が複数回数えられる。窓の21週にショックがないかは、パネルにある分析期間の
   ショックで判断する。
9. 追う週が残っていないショック（分析期間の最後の週のショック）も使い、時点0で
   打ち切りとして数える。曲線の値には影響しない。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import stats

from kokkai_agenda import panel as pn

DEFAULT_PANEL = Path("data/frozen")
DEFAULT_OUT = Path("reports/rq1")

# 定義の値（analysis_plan.md 11節）。
ATT_WINDOW_WEEKS = 8
DIET_WINDOW_WEEKS = 8
ATT_WINDOW_DAYS = 56
DIET_WINDOW_DAYS = 40
K_MAX = 8
MIN_PAIRS = 52
LAGS_WEEKLY = 4
LAGS_DAILY = 5
FOLLOW_WEEKS = 12
SHOCK_BASE_WEEKS = 8
WINDOW_BEFORE = 8  # 比較対象の窓（4節）。−8週から+12週。
WINDOW_AFTER = 12
ALPHA = 0.05
MAJORITY = 27  # 52論点の過半

CLASS_ATT = "attention_leads"
CLASS_SAME = "same_week"
CLASS_DIET = "diet_leads"
CLASS_NONE = "no_peak"
CLASS_UNDEF = "undefined"
CLASSES = (CLASS_ATT, CLASS_SAME, CLASS_DIET, CLASS_NONE, CLASS_UNDEF)

SAMPLES = ("main52", "all55")


# ---------------------------------------------------------------- 系列


def _median(xs: Sequence[float]) -> float:
    return statistics.median(xs)


def attention_dev(a: Sequence[float | None], window: int) -> list[float | None]:
    """A_t − 直前 window 期の A の中央。window + 1 個の値のどれかが欠測なら None。"""
    out: list[float | None] = []
    for t, x in enumerate(a):
        if x is None or t < window:
            out.append(None)
            continue
        base = a[t - window : t]
        if any(v is None for v in base):
            out.append(None)
            continue
        out.append(x - _median([float(v) for v in base if v is not None]))
    return out


def diet_dev(y: Sequence[float | None], window: int) -> list[float | None]:
    """会議のあった時点の y − それより前の会議のあった window 時点の y の中央。

    会議のあった時点は y が欠測でない時点である。会議のない時点と、前に会議の
    あった時点が window に満たない時点は None。
    """
    out: list[float | None] = [None] * len(y)
    seen: list[float] = []
    for t, v in enumerate(y):
        if v is None:
            continue
        if len(seen) >= window:
            out[t] = v - _median(seen[-window:])
        seen.append(v)
    return out


# ---------------------------------------------------------------- 相互相関


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    """ピアソンの相関。2点未満、またはどちらかが一定なら None。"""
    if len(x) < 2:
        return None
    xa = np.asarray(x, dtype=float) - np.mean(x)
    ya = np.asarray(y, dtype=float) - np.mean(y)
    sx = math.sqrt(float(xa @ xa))
    sy = math.sqrt(float(ya @ ya))
    if sx == 0 or sy == 0:
        return None
    return float(xa @ ya) / (sx * sy)


def cross_correlations(
    adev: Sequence[float | None],
    ydev: Sequence[float | None],
    k_max: int = K_MAX,
    min_pairs: int = MIN_PAIRS,
) -> list[dict[str, Any]]:
    """k = −k_max…k_max の corr(注目のずれ_t, 国会のずれ_{t+k})。

    組が min_pairs 未満の k と、相関を定義できない k は出さない。
    """
    out = []
    n = len(adev)
    for k in range(-k_max, k_max + 1):
        xs, ys = [], []
        for t in range(n):
            u = t + k
            if 0 <= u < n and adev[t] is not None and ydev[u] is not None:
                xs.append(adev[t])
                ys.append(ydev[u])
        if len(xs) < min_pairs:
            continue
        c = pearson(xs, ys)
        if c is None:
            continue
        out.append({"k": k, "n": len(xs), "corr": c})
    return out


def classify_peak(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """ピークの k と分類。

    相関が最大の k をとる。同じなら |k| の小さいほう、次に k の小さいほう。
    """
    if not rows:
        return {
            "peak_k": None,
            "peak_corr": None,
            "peak_n": None,
            "threshold": None,
            "class": CLASS_UNDEF,
        }
    best = min(rows, key=lambda r: (-r["corr"], abs(r["k"]), r["k"]))
    thr = 2 / math.sqrt(best["n"])
    if best["corr"] <= thr:
        cls = CLASS_NONE
    elif best["k"] >= 1:
        cls = CLASS_ATT
    elif best["k"] == 0:
        cls = CLASS_SAME
    else:
        cls = CLASS_DIET
    return {
        "peak_k": best["k"],
        "peak_corr": best["corr"],
        "peak_n": best["n"],
        "threshold": thr,
        "class": cls,
    }


# ---------------------------------------------------------------- 固定効果の回帰


def demean(
    m: np.ndarray, groups: Sequence[np.ndarray], tol: float = 1e-11, max_iter=20000
) -> np.ndarray:
    """複数の固定効果を交互射影で取り除く。m は (N, p)。"""
    x = np.array(m, dtype=float, copy=True)
    if x.ndim == 1:
        x = x[:, None]
    counts = [np.bincount(g).astype(float) for g in groups]
    scale = 1.0 + float(np.max(np.abs(x))) if x.size else 1.0
    for _ in range(max_iter):
        delta = 0.0
        for g, c in zip(groups, counts, strict=True):
            for j in range(x.shape[1]):
                means = np.bincount(g, weights=x[:, j], minlength=len(c)) / np.where(
                    c > 0, c, 1
                )
                d = means[g]
                x[:, j] -= d
                delta = max(delta, float(np.max(np.abs(d))) if d.size else 0.0)
        if delta < tol * scale:
            return x
    raise RuntimeError("固定効果を取り除く計算が収束しない")


@dataclass
class FitResult:
    coef: np.ndarray
    vcov: np.ndarray
    n_obs: int
    n_clusters: int
    n_time: int
    k_dof: int
    names: list[str] = field(default_factory=list)


def _codes(values: Sequence[Any]) -> np.ndarray:
    index: dict[Any, int] = {}
    return np.array([index.setdefault(v, len(index)) for v in values], dtype=np.int64)


def twfe_cluster(
    y: Sequence[float],
    X: np.ndarray,
    unit: Sequence[Any],
    time: Sequence[Any],
    names: Sequence[str] | None = None,
) -> FitResult:
    """論点と時点の固定効果を入れた最小二乗。標準誤差は論点でクラスタ化（CR1）。"""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X.shape
    u = _codes(unit)
    tm = _codes(time)
    z = demean(np.column_stack([y, X]), [u, tm])
    yt, Xt = z[:, 0], z[:, 1:]
    xtx = Xt.T @ Xt
    inv = np.linalg.inv(xtx)
    b = inv @ (Xt.T @ yt)
    e = yt - Xt @ b
    g_count = int(u.max()) + 1
    scores = np.zeros((g_count, p))
    np.add.at(scores, u, Xt * e[:, None])
    meat = scores.T @ scores
    n_time = int(tm.max()) + 1
    k = p + n_time - 1
    c = (g_count / (g_count - 1)) * ((n - 1) / (n - k))
    v = c * inv @ meat @ inv
    return FitResult(b, v, n, g_count, n_time, k, list(names or []))


def wald(fit: FitResult, idx: Sequence[int]) -> dict[str, Any]:
    """係数 idx がすべて0という仮説のワルド検定。"""
    b = fit.coef[list(idx)]
    v = fit.vcov[np.ix_(list(idx), list(idx))]
    w = float(b @ np.linalg.solve(v, b))
    q = len(idx)
    df2 = fit.n_clusters - 1
    f = w / q
    return {
        "wald_chi2": w,
        "f_stat": f,
        "df1": q,
        "df2": df2,
        "p_value": float(stats.f.sf(f, q, df2)),
        "p_value_chi2": float(stats.chi2.sf(w, q)),
    }


# ---------------------------------------------------------------- グレンジャー型


@dataclass(frozen=True)
class TopicSeries:
    topic_id: str
    times: list[dt.date]
    adev: list[float | None]
    ydev: list[float | None]
    meeting: list[bool]


def granger_rows(
    series: Sequence[TopicSeries], lags: int, outcome: str
) -> tuple[list[float], list[list[float]], list[str], list[dt.date], int]:
    """会議のあった時点の並びで、過去 lags 期を説明変数にした行を作る。

    outcome が "diet" なら国会のずれを結果にし、説明変数は国会のずれの過去と注目の
    ずれの過去。"attention" なら逆。説明変数の並びは、自分の過去、相手の過去の順。
    必要な値のどれかが欠測の行は落とす。返り値の最後は落とした行の数。
    """
    ys, xs, units, times = [], [], [], []
    dropped = 0
    for s in series:
        pos = [i for i, m in enumerate(s.meeting) if m]
        own, other = (s.ydev, s.adev) if outcome == "diet" else (s.adev, s.ydev)
        for j in range(lags, len(pos)):
            t = pos[j]
            prev = [pos[j - L] for L in range(1, lags + 1)]
            vals = [own[t]] + [own[q] for q in prev] + [other[q] for q in prev]
            if any(v is None for v in vals):
                dropped += 1
                continue
            ys.append(vals[0])
            xs.append(vals[1:])
            units.append(s.topic_id)
            times.append(s.times[t])
        dropped += min(lags, len(pos))
    return ys, xs, units, times, dropped


def granger(series: Sequence[TopicSeries], lags: int, outcome: str) -> dict[str, Any]:
    ys, xs, units, times, dropped = granger_rows(series, lags, outcome)
    own = "diet" if outcome == "diet" else "attention"
    other = "attention" if outcome == "diet" else "diet"
    names = [f"{own}_lag{L}" for L in range(1, lags + 1)] + [
        f"{other}_lag{L}" for L in range(1, lags + 1)
    ]
    fit = twfe_cluster(ys, np.array(xs), units, times, names)
    test = wald(fit, range(lags, 2 * lags))
    se = np.sqrt(np.diag(fit.vcov))
    return {
        "direction": "attention_to_diet" if outcome == "diet" else "diet_to_attention",
        "lags": lags,
        "n_rows": fit.n_obs,
        "n_rows_dropped": dropped,
        "n_topics": fit.n_clusters,
        "n_time": fit.n_time,
        "k_dof": fit.k_dof,
        **test,
        "coefs": [
            {"term": nm, "coef": float(b), "se": float(s)}
            for nm, b, s in zip(names, fit.coef, se, strict=True)
        ],
    }


# ---------------------------------------------------------------- 生存時間


@dataclass(frozen=True)
class Unit:
    group: str  # "shock" か "comparison"
    topic_id: str
    shock_topic: str
    shock_week: dt.date
    used: bool
    exclusion: str | None
    event: bool | None
    time_calendar: int | None
    time_meeting: int | None
    censor_reason: str | None


def follow(
    y: Sequence[float | None],
    e: int,
    next_shock: int | None,
    follow_weeks: int = FOLLOW_WEEKS,
    base_weeks: int = SHOCK_BASE_WEEKS,
) -> dict[str, Any]:
    """位置 e のショックから、言及が基準を超えるまでの時間。

    基準は e より前の会議のあった base_weeks 週の Y の最大。追うのは e+1 から
    e+follow_weeks まで。次のショックの週の前の週と、系列の終わりで打ち切る。
    """
    prior = [v for v in y[:e] if v is not None]
    if len(prior) < base_weeks:
        return {"used": False, "exclusion": "few_prior_meeting_weeks"}
    base = max(prior[-base_weeks:])
    end = e + follow_weeks
    reason = "follow_up_end"
    if next_shock is not None and next_shock - 1 < end:
        end = next_shock - 1
        reason = "next_shock"
    if len(y) - 1 < end:
        end = len(y) - 1
        reason = "period_end"
    meet = 0
    for t in range(e + 1, end + 1):
        if y[t] is None:
            continue
        meet += 1
        if y[t] > base:
            return {
                "used": True,
                "event": True,
                "time_calendar": t - e,
                "time_meeting": meet,
                "censor_reason": None,
            }
    return {
        "used": True,
        "event": False,
        "time_calendar": max(end - e, 0),
        "time_meeting": meet,
        "censor_reason": reason,
    }


def survival_units(
    ys: dict[str, list[float | None]],
    shocks: dict[str, list[int]],
    weeks: Sequence[dt.date],
    topics: Sequence[str],
) -> list[Unit]:
    """ショックと比較対象の単位。topics は標本の論点（ショックも比較対象もこの中）。"""
    out = []
    for i in topics:
        for n, e in enumerate(shocks.get(i, [])):
            nxt = shocks[i][n + 1] if n + 1 < len(shocks[i]) else None
            out.append(_unit("shock", i, i, weeks[e], follow(ys[i], e, nxt)))
            lo, hi = e - WINDOW_BEFORE, e + WINDOW_AFTER
            for j in topics:
                if j == i or any(lo <= s <= hi for s in shocks.get(j, [])):
                    continue
                out.append(_unit("comparison", j, i, weeks[e], follow(ys[j], e, None)))
    return out


def _unit(group, topic, shock_topic, week, r) -> Unit:
    return Unit(
        group,
        topic,
        shock_topic,
        week,
        r["used"],
        r.get("exclusion"),
        r.get("event"),
        r.get("time_calendar"),
        r.get("time_meeting"),
        r.get("censor_reason"),
    )


def kaplan_meier(
    times: Sequence[int], events: Sequence[bool], horizon: int = FOLLOW_WEEKS
) -> list[dict[str, Any]]:
    """t = 0…horizon のまだ増えていない割合。打ち切りは同じ時点の出来事のあと。"""
    out = []
    s = 1.0
    for t in range(horizon + 1):
        at_risk = sum(1 for x in times if x >= t)
        d = sum(1 for x, ev in zip(times, events, strict=True) if x == t and ev)
        c = sum(1 for x, ev in zip(times, events, strict=True) if x == t and not ev)
        if at_risk > 0 and d > 0:
            s *= 1 - d / at_risk
        out.append(
            {"t": t, "n_risk": at_risk, "n_event": d, "n_censor": c, "survival": s}
        )
    return out


# ---------------------------------------------------------------- 入力と全体


def load_panel(panel_dir: Path) -> tuple[list[dict], list[dict]]:
    panel_dir = Path(panel_dir)
    weekly = pq.read_table(panel_dir / pn.WEEKLY_FILE).to_pylist()
    daily = pq.read_table(panel_dir / pn.DAILY_FILE).to_pylist()
    return weekly, daily


def weekly_series(weekly: Sequence[dict]) -> dict[str, dict[str, Any]]:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in weekly:
        by[r["topic_id"]].append(r)
    out = {}
    for t, rows in by.items():
        rows.sort(key=lambda r: r["week_start"])
        a = [r["attention"] for r in rows]
        y = [r["y_per_1000"] for r in rows]
        out[t] = {
            "main": rows[0]["main_analysis"],
            "weeks": [r["week_start"] for r in rows],
            "y": y,
            "shocks": [i for i, r in enumerate(rows) if r["shock_main"]],
            "series": TopicSeries(
                t,
                [r["week_start"] for r in rows],
                attention_dev(a, ATT_WINDOW_WEEKS),
                diet_dev(y, DIET_WINDOW_WEEKS),
                [v is not None for v in y],
            ),
        }
    return out


def daily_series(daily: Sequence[dict]) -> dict[str, TopicSeries]:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in daily:
        by[r["topic_id"]].append(r)
    out = {}
    for t, rows in by.items():
        rows.sort(key=lambda r: r["date"])
        a = [r["attention"] for r in rows]
        y = [
            1000.0 * r["n_match"] / r["n_speeches_all"]
            if r["had_meeting"] and r["n_speeches_all"] > 0
            else None
            for r in rows
        ]
        out[t] = TopicSeries(
            t,
            [r["date"] for r in rows],
            attention_dev(a, ATT_WINDOW_DAYS),
            diet_dev(y, DIET_WINDOW_DAYS),
            [v is not None for v in y],
        )
    return out


def _write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(v) for k, v in r.items()})


def _fmt(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, dt.date):
        return v.isoformat()
    return v


def run(panel_dir: Path, out_dir: Path, plot: bool = True, say=print) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weekly, daily = load_panel(panel_dir)
    ws = weekly_series(weekly)
    order = list(dict.fromkeys(r["topic_id"] for r in weekly))
    samples = {
        "main52": [t for t in order if ws[t]["main"]],
        "all55": order,
    }
    summary: dict[str, Any] = {
        "panel": json.loads((Path(panel_dir) / pn.MANIFEST_FILE).read_text("utf-8"))[
            "outputs"
        ],
        "n_topics": {k: len(v) for k, v in samples.items()},
    }

    say("相互相関")
    cc_rows, peak_rows = [], []
    for t in order:
        s = ws[t]["series"]
        rows = cross_correlations(s.adev, s.ydev)
        for r in rows:
            cc_rows.append({"topic_id": t, "main_analysis": ws[t]["main"], **r})
        pk = classify_peak(rows)
        peak_rows.append(
            {
                "topic_id": t,
                "main_analysis": ws[t]["main"],
                "n_k": len(rows),
                **pk,
                "n_adev": sum(v is not None for v in s.adev),
                "n_ydev": sum(v is not None for v in s.ydev),
            }
        )
    _write_csv(cc_rows, out_dir / "crosscorr.csv")
    _write_csv(peak_rows, out_dir / "crosscorr_peaks.csv")
    summary["crosscorr"] = {}
    for name, tps in samples.items():
        sel = [r for r in peak_rows if r["topic_id"] in tps]
        summary["crosscorr"][name] = {
            "classes": {c: sum(r["class"] == c for r in sel) for c in CLASSES},
            "peak_k": {
                str(k): n
                for k, n in sorted(
                    Counter(r["peak_k"] for r in sel if r["peak_k"] is not None).items()
                )
            },
            "peak_k_with_peak": {
                str(k): n
                for k, n in sorted(
                    Counter(
                        r["peak_k"]
                        for r in sel
                        if r["class"] in (CLASS_ATT, CLASS_SAME, CLASS_DIET)
                    ).items()
                )
            },
        }

    say("グレンジャー型の検定")
    ds = daily_series(daily)
    g_rows, g_coefs = [], []
    for name, tps in samples.items():
        for freq, ser, lags in (
            ("weekly", [ws[t]["series"] for t in tps], LAGS_WEEKLY),
            ("daily", [ds[t] for t in tps], LAGS_DAILY),
        ):
            for outcome in ("diet", "attention"):
                say(f"  {name} {freq} {outcome}")
                g = granger(ser, lags, outcome)
                coefs = g.pop("coefs")
                g_rows.append({"sample": name, "freq": freq, **g})
                for c in coefs:
                    g_coefs.append(
                        {
                            "sample": name,
                            "freq": freq,
                            "direction": g["direction"],
                            **c,
                        }
                    )
    _write_csv(g_rows, out_dir / "granger.csv")
    _write_csv(g_coefs, out_dir / "granger_coefs.csv")

    say("ショックから言及が増えるまでの時間")
    weeks = ws[order[0]]["weeks"]
    ys = {t: ws[t]["y"] for t in order}
    shocks = {t: ws[t]["shocks"] for t in order}
    km_rows: list[dict[str, Any]] = []
    unit_tables = []
    summary["survival"] = {}
    for name, tps in samples.items():
        units = survival_units(ys, shocks, weeks, tps)
        unit_tables.append((name, units))
        summary["survival"][name] = {}
        for group in ("shock", "comparison"):
            us = [u for u in units if u.group == group]
            used = [u for u in us if u.used]
            info = {
                "n_units": len(us),
                "n_used": len(used),
                "n_excluded": len(us) - len(used),
                "exclusions": dict(Counter(u.exclusion for u in us if not u.used)),
                "n_events": sum(1 for u in used if u.event),
                "n_censored": sum(1 for u in used if not u.event),
                "censor_reasons": dict(
                    sorted(
                        Counter(u.censor_reason for u in used if not u.event).items()
                    )
                ),
            }
            if group == "comparison":
                info["n_shocks_with_comparison"] = len(
                    {(u.shock_topic, u.shock_week) for u in us}
                )
            for clock in ("calendar", "meeting"):
                times = [
                    u.time_calendar if clock == "calendar" else u.time_meeting
                    for u in used
                ]
                curve = kaplan_meier(times, [bool(u.event) for u in used])
                for r in curve:
                    km_rows.append(
                        {"sample": name, "group": group, "clock": clock, **r}
                    )
                info[f"survival_{clock}"] = {
                    str(r["t"]): r["survival"] for r in curve if r["t"] in (4, 8, 12)
                }
            summary["survival"][name][group] = info
    _write_csv(km_rows, out_dir / "km.csv")
    _write_units(unit_tables, out_dir / "survival_units.parquet")

    summary["granger"] = g_rows
    summary["stage_a"] = stage_a(summary, g_rows)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, default=_json_default) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    if plot:
        plot_figures(peak_rows, km_rows, samples, out_dir)
    return summary


def stage_a(summary: dict[str, Any], g_rows: Sequence[dict]) -> dict[str, Any]:
    """5節と11節の規則を主分析の52論点に機械的に当てる。"""
    n_att = summary["crosscorr"]["main52"]["classes"][CLASS_ATT]
    p = {
        r["freq"]: r["p_value"]
        for r in g_rows
        if r["sample"] == "main52" and r["direction"] == "attention_to_diet"
    }
    sig = {f: p[f] < ALPHA for f in ("weekly", "daily")}
    majority = n_att >= MAJORITY
    met = majority and sig["weekly"] and sig["daily"]
    split = sig["weekly"] != sig["daily"]
    return {
        "n_attention_leads": n_att,
        "majority_threshold": MAJORITY,
        "majority": majority,
        "p_attention_to_diet": p,
        "significant": sig,
        "weekly_daily_split": split,
        "stage_a_met": met,
    }


def _write_units(tables, path: Path) -> None:
    cols: dict[str, list[Any]] = defaultdict(list)
    for name, units in tables:
        for u in units:
            cols["sample"].append(name)
            for k, v in u.__dict__.items():
                cols[k].append(v)
    schema = pa.schema(
        [
            ("sample", pa.string()),
            ("group", pa.string()),
            ("topic_id", pa.string()),
            ("shock_topic", pa.string()),
            ("shock_week", pa.date32()),
            ("used", pa.bool_()),
            ("exclusion", pa.string()),
            ("event", pa.bool_()),
            ("time_calendar", pa.int32()),
            ("time_meeting", pa.int32()),
            ("censor_reason", pa.string()),
        ]
    )
    pq.write_table(pa.table(dict(cols), schema), path, compression="zstd")


def _json_default(o: Any) -> Any:
    if isinstance(o, dt.date):
        return o.isoformat()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


# ---------------------------------------------------------------- 図


def plot_figures(peak_rows, km_rows, samples, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from kokkai_agenda import attention as at

    font = at._japanese_font()
    if font:
        plt.rcParams["font.family"] = font

    main = set(samples["main52"])
    fig, ax = plt.subplots(figsize=(7, 3.4), dpi=110)
    ks = list(range(-K_MAX, K_MAX + 1))
    with_peak = Counter(
        r["peak_k"]
        for r in peak_rows
        if r["topic_id"] in main and r["class"] in (CLASS_ATT, CLASS_SAME, CLASS_DIET)
    )
    no_peak = Counter(
        r["peak_k"]
        for r in peak_rows
        if r["topic_id"] in main and r["class"] == CLASS_NONE
    )
    a = [with_peak.get(k, 0) for k in ks]
    b = [no_peak.get(k, 0) for k in ks]
    ax.bar(ks, a, color="#3a6ea5", label="ピークあり")
    ax.bar(ks, b, bottom=a, color="#bbbbbb", label="ピークなし（相関が 2/√n 以下）")
    ax.axvline(0.5, color="#888888", linestyle=":", linewidth=0.8)
    ax.axvline(-0.5, color="#888888", linestyle=":", linewidth=0.8)
    ax.set_xticks(ks)
    ax.set_xlabel("ピークの k（正: 注目が先、負: 国会が先。単位は週）")
    ax.set_ylabel("論点の数")
    ax.set_title("相互相関のピークの位置（主分析の52論点）")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "peak_k.png", metadata={"Software": None})
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=110, sharey=True)
    for ax, clock, xlabel in (
        (axes[0], "calendar", "ショックからの週数（暦の週）"),
        (axes[1], "meeting", "ショックからの週数（会議のあった週だけを数える）"),
    ):
        for group, color, label in (
            ("shock", "#c0392b", "ショックを受けた論点"),
            ("comparison", "#3a6ea5", "比較対象の論点"),
        ):
            rows = [
                r
                for r in km_rows
                if r["sample"] == "main52"
                and r["clock"] == clock
                and r["group"] == group
            ]
            ax.step(
                [r["t"] for r in rows],
                [r["survival"] for r in rows],
                where="post",
                color=color,
                label=label,
            )
        ax.set_xlabel(xlabel)
        ax.set_xlim(0, FOLLOW_WEEKS)
        ax.set_ylim(0, 1.02)
        ax.grid(True, linewidth=0.3, alpha=0.6)
    axes[0].set_ylabel("まだ言及が基準を超えていない割合")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("ショックから言及が増えるまで（主分析の52論点、カプラン・マイヤー）")
    fig.tight_layout()
    fig.savefig(out_dir / "km.png", metadata={"Software": None})
    plt.close(fig)


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m kokkai_agenda.rq1")
    p.add_argument("--panel-dir", type=Path, default=DEFAULT_PANEL)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--no-plot", action="store_true", help="図を描かない")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    summary = run(args.panel_dir, args.out_dir, plot=not args.no_plot)
    print(json.dumps(summary["stage_a"], ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
