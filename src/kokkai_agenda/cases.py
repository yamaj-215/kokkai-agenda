"""合成コントロールによる事例2件と、中断時系列との比較（設計資料5.6節）。

    python -m kokkai_agenda.cases --panel-dir data/frozen --out-dir reports/cases
    python -m kokkai_agenda.cases --select-only   # 候補の一覧だけを書く（Y を読まない）

大きな注目ショック2件について、1件ずつ図で確かめる補助的な分析である。平均の効果の
根拠にはしない。入力は固定パネル（data/frozen/panel_v1.parquet）と
annotation/shock_triggers.csv（出来事の記述だけ）で、パネルは書き換えない。

事例の選び方（国会側の系列を見ずに決める）
1. 候補は、きっかけを分類した上位30件（パネルの trigger_rank が1〜30）のうち、
   次をすべて満たすもの。
   - パネルの trigger_outside_politics が真（政治の外がきっかけ）。
   - 論点が主分析の52論点（main_analysis が真）。
   - ショックの週の月曜が会期中（in_session が真）。
   - ショックの週が 2016-02-29〜2026-06-01 に入る。
2. 候補を z（パネルの shock_z）の大きい順に並べる。同じ z なら trigger_rank の順。
3. 上から順に見て、すでに選んだ事例と同じ論点の候補は飛ばす。比べる相手は「選んだ」
   事例だけで、当てはまりが悪くて替えた候補の論点は飛ばす理由にならない。
4. 当てはまりの基準（下の9）を満たさない候補は替え、次の候補に進む。2件選んだら止める。
   候補が尽きたら、選べた件数のまま報告する（summary.json の exhausted）。
5. 候補の一覧（candidates.csv）は Y を読まずに作る。--select-only はこの一覧だけを書く。
   Y を読むのは、当てはまりの判定と推定のときだけである。

推定の細部（実データで回す前に決めた）
6. 結果は Y（発言1,000件あたり、y_per_1000）。会議のない週は欠測のまま使わない。
   0で埋めない。
7. 重みを決めるショック前の期間は、ショックの週より前の、会議のあった週を新しい方から
   40週とする。「会議のあった週」は、処置の論点とすべてのドナーで Y が欠測でない週で
   ある（Y の欠測は週ごとに全論点で同じなので、実際は会議のない週を飛ばすことになる）。
   分析期間の初め（2016-01-04の週）より前は使わないので、40週に足りないときはある分
   だけを使い、その数を出力に書く。40週はおよそ1年（常会と臨時会）にあたる。
8. ドナーは、主分析の52論点のうち処置の論点を除き、ショックの週の −8〜+12週（暦の週）
   に一度も主仕様のショックがない論点（主分析の比較対象と同じ条件）。窓より前の
   ショックは問わない。
9. 重みは非負で和が1。予測変数はショック前の期間の Y の各週の値だけで、共変量は使わ
   ない（すべての週を同じ重みで当てる。V 行列は単位行列）。切片は置かない。
   最小化するのは、ショック前の期間の (Y_処置 − Σ w_j Y_j) の二乗和である。
   解き方は scipy の SLSQP（初期値は等しい重み、ftol 1e-15、最大 5,000 回）で、
   解いたあと −1e-12 未満の重みはないことを確かめ、負の値を0にして和を1に戻す。
   ドナーの数がショック前の週の数より多いと解は1つに決まらないことがある。その場合も
   同じ初期値と同じ手順で、毎回同じ解になる。
10. 当てはまりの指標は、ショック前の期間の予測誤差の二乗平均平方根（pre RMSPE）。
    当てはまりが悪いとする基準は、pre RMSPE がその論点のショック前の期間の Y の
    標準偏差（自由度で割らない、ddof=0）を超えることである。この標準偏差は、下の
    11の単純な予測（期間の平均）の当てはまりの二乗平均平方根と同じ値なので、基準は
    「合成コントロールの当てはまりが、平均をそのまま延ばした予測より悪い」と読める。
11. 中断時系列の単純な予測は、ショック前の期間（7と同じ40週）の Y の平均を、ショック
    後もそのまま延ばしたもの（傾向は入れない）。
12. ショック後の差は、実績 − 合成。要約は1〜4週（暦の週）のうち会議のあった週の差の
    平均で、主分析の要約値と同じく0週は入れない。会議のあった週がなければ欠測にする。
    単純な予測との差も同じ週で出す。
13. プラセボ検定は、ドナーを1つずつ処置とみなし、残りのドナー（本当の処置の論点は
    入れない）から同じ手順で合成を作る。ショック前の期間は本当の事例と同じ週を使う。
    統計量は post RMSPE ÷ pre RMSPE で、post は1〜12週の会議のあった週である。
    順位は、本当の事例とプラセボを合わせた J + 1 個のうち、本当の事例の値以上の個数
    （同じ値は不利な側に数える）。p 値はその順位 ÷ (J + 1) で、刻みは 1/(J + 1)。
    pre RMSPE の大きいプラセボを除く操作はしない。
14. 参考として、1〜4週の差の平均 ÷ pre RMSPE（符号つき）の順位も出す。大きいほど
    上位とする（増えた向きの片側）。判断に使う統計量は13の比だけである。
15. 乱数は使わない。浮動小数は出力のときに有効数字10桁に丸める。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import yaml
from scipy.optimize import minimize

from kokkai_agenda import attention as at
from kokkai_agenda import eventstudy as es
from kokkai_agenda import panel as pn

DEFAULT_PANEL = Path("data/frozen")
DEFAULT_OUT = Path("reports/cases")
DEFAULT_TRIGGERS = Path("annotation/shock_triggers.csv")
DEFAULT_TOPICS = Path("config/topics.yaml")

N_CASES = 2
TOP_N = 30
WINDOW_BEFORE = es.WINDOW_BEFORE  # 8
WINDOW_AFTER = es.WINDOW_AFTER  # 12
FIRST_SHOCK_WEEK = es.FIRST_SHOCK_WEEK
LAST_SHOCK_WEEK = es.LAST_SHOCK_WEEK
PRE_MEETING_WEEKS = 40
GAP_H = (1, 2, 3, 4)
POST_H = tuple(range(1, WINDOW_AFTER + 1))
NEG_TOL = 1e-12

# 候補を選ぶときに読む列。Y と国会側の列は読まない。
SELECTION_COLUMNS = [
    "topic_id",
    "week_start",
    "main_analysis",
    "in_session",
    "shock_main",
    "shock_z",
    "trigger_rank",
    "trigger_category",
    "trigger_outside_politics",
]


# ---------------------------------------------------------------- 候補の選び方


@dataclass
class Candidate:
    trigger_rank: int
    topic_id: str
    week_start: dt.date
    z: float
    category: str | None
    outside_politics: bool | None
    main_analysis: bool
    in_session: bool
    in_period: bool
    eligible: bool = False
    excluded_reason: str = ""
    order: int | None = None  # 候補の中での順（1から）


def list_candidates(
    rows: Sequence[dict[str, Any]], top_n: int = TOP_N
) -> list[Candidate]:
    """上位 top_n 件を z の大きい順に並べ、候補の条件を当てる（決めたこと1、2）。

    rows はパネルの週の行（SELECTION_COLUMNS の列を持つ dict）。
    """
    top = [
        r
        for r in rows
        if r.get("trigger_rank") is not None and int(r["trigger_rank"]) <= top_n
    ]
    top.sort(key=lambda r: (-float(r["shock_z"]), int(r["trigger_rank"])))
    out: list[Candidate] = []
    order = 0
    for r in top:
        week = r["week_start"]
        c = Candidate(
            trigger_rank=int(r["trigger_rank"]),
            topic_id=r["topic_id"],
            week_start=week,
            z=float(r["shock_z"]),
            category=r.get("trigger_category"),
            outside_politics=r.get("trigger_outside_politics"),
            main_analysis=bool(r["main_analysis"]),
            in_session=bool(r["in_session"]),
            in_period=FIRST_SHOCK_WEEK <= week <= LAST_SHOCK_WEEK,
        )
        reasons = []
        if c.outside_politics is not True:
            reasons.append("政治の外でない")
        if not c.main_analysis:
            reasons.append("主分析の論点でない")
        if not c.in_session:
            reasons.append("閉会中")
        if not c.in_period:
            reasons.append("窓の期間の外")
        c.excluded_reason = "、".join(reasons)
        c.eligible = not reasons
        if c.eligible:
            order += 1
            c.order = order
        out.append(c)
    return out


@dataclass
class FitCheck:
    bad_fit: bool
    info: dict[str, Any] = field(default_factory=dict)


def choose_cases(
    candidates: Sequence[Candidate],
    evaluate: Callable[[Candidate], FitCheck],
    n: int = N_CASES,
) -> tuple[list[Candidate], list[dict[str, Any]], bool]:
    """候補を上から見て n 件を選ぶ（決めたこと3、4）。

    evaluate は当てはまりを判定する関数。選んだ事例、候補ごとの記録、候補が尽きたか、
    を返す。
    """
    selected: list[Candidate] = []
    log: list[dict[str, Any]] = []
    for c in candidates:
        if not c.eligible:
            continue
        rec: dict[str, Any] = {
            "order": c.order,
            "topic_id": c.topic_id,
            "week_start": c.week_start,
            "z": c.z,
        }
        if len(selected) >= n:
            rec["status"] = "not_reached"
        elif c.topic_id in {s.topic_id for s in selected}:
            rec["status"] = "skipped_same_topic"
        else:
            chk = evaluate(c)
            rec.update(chk.info)
            rec["bad_fit"] = chk.bad_fit
            if chk.bad_fit:
                rec["status"] = "replaced_bad_fit"
            else:
                rec["status"] = "selected"
                rec["case"] = len(selected) + 1
                selected.append(c)
        log.append(rec)
    return selected, log, len(selected) < n


# ---------------------------------------------------------------- 合成コントロール


def simplex_ls(y1: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, bool]:
    """非負で和が1の w で ||y1 − X w||² を最小にする（決めたこと9）。

    y1 は (T,)、X は (T, J)。重みと、最適化が収束したかを返す。
    """
    y1 = np.asarray(y1, dtype=float)
    X = np.asarray(X, dtype=float)
    J = X.shape[1]
    if J == 0:
        raise ValueError("ドナーがない")
    if J == 1:
        return np.ones(1), True
    G = X.T @ X
    b = X.T @ y1
    scale = max(float(np.trace(G)) / J, 1e-12)

    def f(w: np.ndarray) -> float:
        r = X @ w - y1
        return 0.5 * float(r @ r) / scale

    def g(w: np.ndarray) -> np.ndarray:
        return (G @ w - b) / scale

    res = minimize(
        f,
        np.full(J, 1.0 / J),
        jac=g,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * J,
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: float(w.sum() - 1.0),
                "jac": lambda w: np.ones_like(w),
            }
        ],
        options={"ftol": 1e-15, "maxiter": 5000},
    )
    w = np.asarray(res.x, dtype=float)
    if (w < -NEG_TOL).any():
        raise RuntimeError("重みに負の値が残った")
    w = np.clip(w, 0.0, None)
    w = w / w.sum()
    return w, bool(res.success)


def donors_for(
    shock: np.ndarray, sample: Sequence[int], topic: int, week: int
) -> list[int]:
    """窓の21週に主仕様のショックがない、処置以外の論点（決めたこと8）。"""
    lo, hi = week - WINDOW_BEFORE, week + WINDOW_AFTER
    return [j for j in sample if j != topic and not shock[j, lo : hi + 1].any()]


def pre_columns(
    y: np.ndarray, units: Sequence[int], week: int, n_pre: int = PRE_MEETING_WEEKS
) -> list[int]:
    """ショックより前の、全員の Y がある週を新しい方から n_pre 個（決めたこと7）。"""
    cols: list[int] = []
    units = list(units)
    w = week - 1
    while w >= 0 and len(cols) < n_pre:
        if np.isfinite(y[units, w]).all():
            cols.append(w)
        w -= 1
    return sorted(cols)


def synthetic_series(y: np.ndarray, donors: Sequence[int], w: np.ndarray) -> np.ndarray:
    """全週の合成系列。重みが正のドナーのどれかが欠測の週は欠測。"""
    donors = np.asarray(donors, dtype=np.int64)
    pos = w > 0
    return w[pos] @ y[donors[pos], :]


def series_stats(
    actual: np.ndarray, synth: np.ndarray, week: int, pre_cols: Sequence[int]
) -> dict[str, Any]:
    """当てはまり、ショック後の差、単純な予測との比較（決めたこと10〜14）。"""
    pre = np.asarray(pre_cols, dtype=np.int64)
    a_pre = actual[pre]
    pre_rmspe = float(np.sqrt(np.mean((a_pre - synth[pre]) ** 2)))
    pre_sd = float(np.std(a_pre, ddof=0))
    its = float(np.mean(a_pre))
    n_weeks = len(actual)

    def weeks_of(hs: Sequence[int]) -> list[int]:
        out = []
        for h in hs:
            t = week + h
            if 0 <= t < n_weeks and np.isfinite(actual[t]) and np.isfinite(synth[t]):
                out.append(t)
        return out

    post = weeks_of(POST_H)
    gap = weeks_of(GAP_H)
    post_rmspe = (
        float(np.sqrt(np.mean((actual[post] - synth[post]) ** 2))) if post else None
    )
    if post_rmspe is None:
        ratio = None
    elif pre_rmspe > 0:
        ratio = post_rmspe / pre_rmspe
    else:
        ratio = math.inf
    gap_1_4 = float(np.mean(actual[gap] - synth[gap])) if gap else None
    std_gap = (
        None
        if gap_1_4 is None
        else (
            gap_1_4 / pre_rmspe if pre_rmspe > 0 else math.copysign(math.inf, gap_1_4)
        )
    )
    return {
        "n_pre_weeks": len(pre),
        "pre_rmspe": pre_rmspe,
        "pre_sd": pre_sd,
        "bad_fit": bool(pre_rmspe > pre_sd),
        "n_post_weeks": len(post),
        "post_rmspe": post_rmspe,
        "ratio": ratio,
        "n_gap_weeks": len(gap),
        "actual_1_4": float(np.mean(actual[gap])) if gap else None,
        "synthetic_1_4": float(np.mean(synth[gap])) if gap else None,
        "gap_1_4": gap_1_4,
        "std_gap_1_4": std_gap,
        "its_pred": its,
        "its_gap_1_4": float(np.mean(actual[gap] - its)) if gap else None,
        "its_post_rmspe": (
            float(np.sqrt(np.mean((actual[post] - its) ** 2))) if post else None
        ),
    }


def rank_among(value: float | None, others: Sequence[float | None]) -> int | None:
    """value 以上の値の個数（value 自身を含む）。大きいほど上位（決めたこと13）。"""
    if value is None:
        return None
    vals = [v for v in others if v is not None]
    return 1 + sum(1 for v in vals if v >= value)


@dataclass
class Fit:
    weights: np.ndarray
    converged: bool
    synth: np.ndarray
    stats: dict[str, Any]


def fit_unit(
    y: np.ndarray, unit: int, donors: Sequence[int], week: int, pre_cols: Sequence[int]
) -> Fit:
    pre = np.asarray(pre_cols, dtype=np.int64)
    w, ok = simplex_ls(y[unit, pre], y[np.ix_(list(donors), pre)].T)
    synth = synthetic_series(y, donors, w)
    return Fit(w, ok, synth, series_stats(y[unit], synth, week, pre_cols))


@dataclass
class CaseResult:
    topic: int
    week: int
    donors: list[int]
    pre_cols: list[int]
    fit: Fit
    placebos: list[tuple[int, Fit]]
    rank_ratio: int | None = None
    p_ratio: float | None = None
    rank_std_gap: int | None = None
    p_std_gap: float | None = None


def check_fit(
    y: np.ndarray, topic: int, week: int, donors: Sequence[int]
) -> tuple[list[int], Fit]:
    pre_cols = pre_columns(y, [topic, *donors], week)
    return pre_cols, fit_unit(y, topic, donors, week, pre_cols)


def run_placebos(
    y: np.ndarray, topic: int, week: int, donors: Sequence[int], pre_cols: Sequence[int]
) -> CaseResult:
    fit = fit_unit(y, topic, donors, week, pre_cols)
    placebos = []
    for j in donors:
        others = [k for k in donors if k != j]
        if not others:
            continue
        placebos.append((j, fit_unit(y, j, others, week, pre_cols)))
    n = len(placebos) + 1
    r = rank_among(fit.stats["ratio"], [f.stats["ratio"] for _, f in placebos])
    g = rank_among(
        fit.stats["std_gap_1_4"], [f.stats["std_gap_1_4"] for _, f in placebos]
    )
    return CaseResult(
        topic=topic,
        week=week,
        donors=list(donors),
        pre_cols=list(pre_cols),
        fit=fit,
        placebos=placebos,
        rank_ratio=r,
        p_ratio=None if r is None else r / n,
        rank_std_gap=g,
        p_std_gap=None if g is None else g / n,
    )


# ---------------------------------------------------------------- 入力


def load_selection_rows(panel_dir: Path) -> list[dict[str, Any]]:
    """候補を選ぶための列だけを読む（Y は読まない）。"""
    cols = pq.read_table(
        Path(panel_dir) / pn.WEEKLY_FILE, columns=SELECTION_COLUMNS
    ).to_pydict()
    keys = list(cols)
    return [
        dict(zip(keys, vals, strict=True)) for vals in zip(*cols.values(), strict=True)
    ]


def load_topic_names(path: Path) -> dict[str, str]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {t["id"]: t["name"] for t in raw}


def load_events(path: Path) -> dict[tuple[str, str], str]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        return {(r["topic_id"], r["week_start"]): r["event"] for r in csv.DictReader(f)}


# ---------------------------------------------------------------- 出力


def _fmt(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, bool | np.bool_):
        return "true" if v else "false"
    if isinstance(v, float | np.floating):
        v = float(v)
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return format(v, ".10g")
    if isinstance(v, dt.date):
        return v.isoformat()
    return v


def _round(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_round(x) for x in v]
    if isinstance(v, float | np.floating):
        v = float(v)
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return float(format(v, ".10g"))
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, dt.date):
        return v.isoformat()
    return v


def write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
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


def candidate_rows(
    cands: Sequence[Candidate],
    names: dict[str, str],
    events: dict[tuple[str, str], str],
) -> list[dict[str, Any]]:
    rows = []
    for c in cands:
        d = asdict(c)
        rows.append(
            {
                "order": d["order"],
                "trigger_rank": d["trigger_rank"],
                "topic_id": c.topic_id,
                "topic_name": names.get(c.topic_id, ""),
                "week_start": c.week_start,
                "z": c.z,
                "trigger_category": c.category,
                "event": events.get((c.topic_id, c.week_start.isoformat()), ""),
                "outside_politics": c.outside_politics,
                "main_analysis": c.main_analysis,
                "in_session": c.in_session,
                "in_period": c.in_period,
                "eligible": c.eligible,
                "excluded_reason": c.excluded_reason,
            }
        )
    return rows


def write_candidates(
    panel_dir: Path, out_dir: Path, topics_path: Path, triggers_path: Path
) -> tuple[list[Candidate], dict[str, str], dict[tuple[str, str], str]]:
    cands = list_candidates(load_selection_rows(panel_dir))
    names = load_topic_names(topics_path)
    events = load_events(triggers_path)
    write_csv(candidate_rows(cands, names, events), Path(out_dir) / "candidates.csv")
    return cands, names, events


# ---------------------------------------------------------------- 実行


SETTINGS = {
    "outcome": "y_per_1000",
    "window": [-WINDOW_BEFORE, WINDOW_AFTER],
    "pre_meeting_weeks": PRE_MEETING_WEEKS,
    "gap_h": list(GAP_H),
    "post_h": [POST_H[0], POST_H[-1]],
    "bad_fit_rule": "pre_rmspe > pre_sd (ddof=0)",
    "its_method": "ショック前の期間の Y の平均",
    "placebo_stat": "post_rmspe / pre_rmspe",
    "optimizer": "SLSQP, ftol 1e-15, maxiter 5000, 初期値は等しい重み",
    "top_n": TOP_N,
    "n_cases": N_CASES,
    "shock_weeks": [FIRST_SHOCK_WEEK.isoformat(), LAST_SHOCK_WEEK.isoformat()],
}


def run(
    panel_dir: Path,
    out_dir: Path,
    topics_path: Path = DEFAULT_TOPICS,
    triggers_path: Path = DEFAULT_TRIGGERS,
    plot: bool = True,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cands, names, events = write_candidates(
        panel_dir, out_dir, topics_path, triggers_path
    )

    p = es.load_panel(panel_dir, daily=False)
    ti = {t: i for i, t in enumerate(p.topics)}
    wi = {w: i for i, w in enumerate(p.weeks)}
    sample = [i for i in range(len(p.topics)) if p.main[i]]
    y = p.y

    def evaluate(c: Candidate) -> FitCheck:
        topic, week = ti[c.topic_id], wi[c.week_start]
        donors = donors_for(p.shock, sample, topic, week)
        pre_cols, fit = check_fit(y, topic, week, donors)
        s = fit.stats
        return FitCheck(
            bad_fit=s["bad_fit"],
            info={
                "n_donors": len(donors),
                "n_pre_weeks": s["n_pre_weeks"],
                "pre_start": p.weeks[pre_cols[0]] if pre_cols else None,
                "pre_rmspe": s["pre_rmspe"],
                "pre_sd": s["pre_sd"],
                "converged": fit.converged,
            },
        )

    selected, log, exhausted = choose_cases(cands, evaluate)
    write_csv(log, out_dir / "selection.csv")

    series_rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    placebo_rows: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    results: list[tuple[Candidate, CaseResult]] = []
    for k, c in enumerate(selected, start=1):
        topic, week = ti[c.topic_id], wi[c.week_start]
        donors = donors_for(p.shock, sample, topic, week)
        pre_cols = pre_columns(y, [topic, *donors], week)
        res = run_placebos(y, topic, week, donors, pre_cols)
        results.append((c, res))
        s = res.fit.stats
        pre_set = set(pre_cols)
        for t in range(pre_cols[0], week + WINDOW_AFTER + 1):
            a, sy = y[topic, t], res.fit.synth[t]
            has = bool(np.isfinite(a))
            series_rows.append(
                {
                    "case": k,
                    "topic_id": c.topic_id,
                    "week_start": p.weeks[t],
                    "h": t - week,
                    "in_pre_fit": t in pre_set,
                    "actual": float(a) if has else None,
                    "synthetic": float(sy) if np.isfinite(sy) else None,
                    "gap": float(a - sy) if has and np.isfinite(sy) else None,
                    "its_pred": s["its_pred"],
                    "its_gap": float(a - s["its_pred"]) if has else None,
                }
            )
        order = np.argsort(-res.fit.weights, kind="stable")
        for r in order:
            j = donors[r]
            weight_rows.append(
                {
                    "case": k,
                    "topic_id": c.topic_id,
                    "donor_id": p.topics[j],
                    "donor_name": names.get(p.topics[j], ""),
                    "weight": float(res.fit.weights[r]),
                }
            )
        units = [(topic, res.fit, True)] + [(j, f, False) for j, f in res.placebos]
        for j, f, is_t in units:
            placebo_rows.append(
                {
                    "case": k,
                    "topic_id": c.topic_id,
                    "unit_id": p.topics[j],
                    "is_treated": is_t,
                    "pre_rmspe": f.stats["pre_rmspe"],
                    "post_rmspe": f.stats["post_rmspe"],
                    "ratio": f.stats["ratio"],
                    "gap_1_4": f.stats["gap_1_4"],
                    "std_gap_1_4": f.stats["std_gap_1_4"],
                    "converged": f.converged,
                }
            )
        top = [
            {"donor_id": p.topics[donors[r]], "weight": float(res.fit.weights[r])}
            for r in order
            if res.fit.weights[r] >= 0.01
        ]
        cases.append(
            {
                "case": k,
                "order": c.order,
                "topic_id": c.topic_id,
                "topic_name": names.get(c.topic_id, ""),
                "week_start": c.week_start,
                "z": c.z,
                "trigger_category": c.category,
                "event": events.get((c.topic_id, c.week_start.isoformat()), ""),
                "n_donors": len(donors),
                "pre_start": p.weeks[pre_cols[0]],
                "converged": res.fit.converged,
                "n_placebos": len(res.placebos),
                "rank_ratio": res.rank_ratio,
                "p_ratio": res.p_ratio,
                "rank_std_gap_1_4": res.rank_std_gap,
                "p_std_gap_1_4": res.p_std_gap,
                "n_placebos_converged": sum(f.converged for _, f in res.placebos),
                "donors_weight_ge_0_01": top,
                "n_donors_weight_gt_0": int((res.fit.weights > 0).sum()),
                **s,
            }
        )

    write_csv(series_rows, out_dir / "series.csv")
    write_csv(weight_rows, out_dir / "weights.csv")
    write_csv(placebo_rows, out_dir / "placebo.csv")
    summary = {
        "settings": SETTINGS,
        "n_candidates_top": len(cands),
        "n_candidates_eligible": sum(c.eligible for c in cands),
        "n_selected": len(selected),
        "exhausted": exhausted,
        "replaced": [r for r in log if r["status"] == "replaced_bad_fit"],
        "cases": cases,
    }
    summary = _round(summary)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    if plot:
        plot_cases(results, y, names, out_dir)
    return summary


# ---------------------------------------------------------------- 図


def plot_cases(
    results: Sequence[tuple[Candidate, CaseResult]],
    y: np.ndarray,
    names: dict[str, str],
    out_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    font = at._japanese_font()
    if font:
        plt.rcParams["font.family"] = font

    for k, (c, res) in enumerate(results, start=1):
        week = res.week
        t0 = res.pre_cols[0]
        ts = np.arange(t0, week + WINDOW_AFTER + 1)
        hs = ts - week
        actual = y[res.topic, ts]
        synth = res.fit.synth[ts]
        its = res.fit.stats["its_pred"]
        ok = np.isfinite(actual)

        fig, axes = plt.subplots(
            1, 2, figsize=(12, 4.2), dpi=110, gridspec_kw={"width_ratios": [1.5, 1]}
        )
        ax = axes[0]
        ax.axvspan(0.5, 4.5, color="#f0e0c0", alpha=0.5, linewidth=0)
        ax.axvline(-0.5, color="#888888", linestyle=":", linewidth=0.8)
        ax.plot(
            hs[ok],
            actual[ok],
            "o-",
            color="#222222",
            markersize=2.8,
            linewidth=1.0,
            label="実績",
        )
        ok_s = ok & np.isfinite(synth)
        ax.plot(
            hs[ok_s],
            synth[ok_s],
            "s--",
            color="#c0392b",
            markersize=2.5,
            linewidth=1.0,
            label="合成コントロール",
        )
        post = hs >= 0
        ax.plot(
            hs[post],
            np.full(post.sum(), its),
            color="#3a6ea5",
            linewidth=1.2,
            label="単純な予測（ショック前の平均）",
        )
        ax.plot(
            hs[~post],
            np.full((~post).sum(), its),
            color="#3a6ea5",
            linewidth=0.8,
            linestyle=":",
        )
        ax.set_xlabel("ショックからの週（暦の週、0がショックの週）")
        ax.set_ylabel("Y（発言1,000件あたり）")
        ax.set_title(
            f"{names.get(c.topic_id, c.topic_id)}（{c.week_start.isoformat()}の週）",
            fontsize=10,
        )
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, linewidth=0.3, alpha=0.6)

        ax = axes[1]
        lo = -WINDOW_BEFORE
        sel = hs >= lo
        for j, f in res.placebos:
            g = y[j, ts] - f.synth[ts]
            m = sel & np.isfinite(g)
            ax.plot(hs[m], g[m], color="#bbbbbb", linewidth=0.7)
        g = actual - synth
        m = sel & np.isfinite(g)
        ax.plot(hs[m], g[m], "o-", color="#c0392b", markersize=2.8, linewidth=1.3)
        ax.axhline(0, color="#888888", linewidth=0.8)
        ax.axvline(-0.5, color="#888888", linestyle=":", linewidth=0.8)
        ax.axvspan(0.5, 4.5, color="#f0e0c0", alpha=0.5, linewidth=0)
        ax.set_xticks(range(-WINDOW_BEFORE, WINDOW_AFTER + 1, 4))
        ax.set_xlabel("ショックからの週")
        ax.set_ylabel("実績 − 合成")
        ax.set_title(
            f"差（赤）とプラセボ{len(res.placebos)}件（灰）。比の順位 "
            f"{res.rank_ratio}/{len(res.placebos) + 1}",
            fontsize=10,
        )
        ax.grid(True, linewidth=0.3, alpha=0.6)
        fig.tight_layout()
        fig.savefig(out_dir / f"case{k}.png", metadata={"Software": None})
        plt.close(fig)


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m kokkai_agenda.cases")
    p.add_argument("--panel-dir", type=Path, default=DEFAULT_PANEL)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--topics", type=Path, default=DEFAULT_TOPICS)
    p.add_argument("--triggers", type=Path, default=DEFAULT_TRIGGERS)
    p.add_argument(
        "--select-only",
        action="store_true",
        help="Y を読まずに候補の一覧（candidates.csv）だけを書く",
    )
    p.add_argument("--no-plot", action="store_true", help="図を描かない")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    if args.select_only:
        cands, names, _ = write_candidates(
            args.panel_dir, args.out_dir, args.topics, args.triggers
        )
        for c in cands:
            if c.eligible:
                print(
                    c.order,
                    c.topic_id,
                    names.get(c.topic_id, ""),
                    c.week_start.isoformat(),
                    f"z={c.z:.1f}",
                    c.category,
                )
        return 0
    summary = run(
        args.panel_dir,
        args.out_dir,
        topics_path=args.topics,
        triggers_path=args.triggers,
        plot=not args.no_plot,
    )
    print(
        json.dumps(
            {k: summary[k] for k in ("n_selected", "exhausted", "replaced")},
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
