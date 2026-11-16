"""頑健性の確認と仕様曲線、偽の論点・偽の時点での推定。

    python -m kokkai_agenda.robustness --panel-dir data/frozen --data-dir data \
        --out-dir reports/robustness

定義は reports/analysis_plan.md の4節（主仕様）、7節（Trends）、9節（頑健性）、11節と、
docs/design.md 5.4、5.5、5.7節による。推定は eventstudy.py の関数をそのまま使い、
主仕様の定義と主分析の出力は変えない。確認の結果が主仕様と違っても、主仕様は替えない。

入力は固定パネル（data/frozen/panel_v1*.parquet）、妥当性の確認の表
（reports/validity/trends_correlation.csv）、設定ファイル（config/topics.yaml、
config/shocks.yaml）と、Git の管理外の表（<data-dir>/interim の trends_shocks.parquet、
閲覧数の2つの表、speeches.parquet、embeddings/）である。管理外の表がなければ、
その仕様は推定せず、理由を出力に書く。

仕様の組み立て
主仕様（4節）から1点だけ替えた仕様を推定する。掛け合わせはしない。ただし文字数の
割合と埋め込みの指標は全文のある期間にしか値がないので、結果変数と期間の2つが同時に
替わる。期間だけを替えた版（Y を同じ期間に限る）を参考として並べる。

仕様曲線に入れる仕様（74）
- ショックの定義（4）: 閾値2.5、閾値4、基準6週、基準12週。ほかの3つの値は主仕様のまま
  （panel_v1_shocks.parquet の t2.5_b8_o1_q8、t4_b8_o1_q8、t3_b6_o1_q8、t3_b12_o1_q8）。
  比較対象もその設定のショックで決める。
- 結果変数（4）: ポアソン擬似最尤、会議の割合、文字数の割合、埋め込みの指標。
- 記事の選び方（1）、時間の単位（1）、標本（4）、比較対象（1）、推測の方法（2）、
  55論点（1）、論点を1つずつ抜いた再推定（52）、Trends の版（4）。
参考として推定し、仕様曲線の割合には入れない仕様
- log_offset を0にした版と、条件4（記事名が加わった週の除外）をなくした版。どちらも
  凍結の前に決めた設定（分析計画10節の2と3）で、5.7節の一覧にはない。
- Y を全文のある期間に限った版（文字数の割合・埋め込みと比べるため）。
- 週の中の前後を「閲覧数が週の最大の日」で判定して除いた版
  （eventstudy の決めたこと15）。

実データで回す前に決めた細部
1. 区間は、線形の仕様ではワイルドクラスタ・ブートストラップ（9,999回、種 20261112、
   eventstudy の決めたこと8〜10）。ポアソンは主分析と同じく、クラスタ化した標準誤差と
   t(G−1) の区間。推測の方法を替える2つの仕様は、その方法の t の区間である。
   出力の ci_method 列にどれを使ったかを書く。
2. 「結果が変わった仕様」は、5節の段階Bの判断の規則（eventstudy.stage_rule）をその仕様の
   区間に当てた判定が、主仕様の判定と違う仕様とする。
3. 仕様曲線の割合の分母は、要約値が出た仕様の数である。全74仕様での割合を主に報告し、
   論点を1つずつ抜いた52仕様を除いた22仕様での割合も並べる。
4. ショックの閾値・基準期間を替えても、主分析に入るショックの週の範囲
   （2016-02-29〜2026-06-01の週）は替えない。窓が分析期間に収まる条件だからである。
5. 会議の割合は n_meetings_touched ÷ n_meetings × 1,000（会議1,000件あたり）、文字数の
   割合は n_chars_match ÷ n_chars_substantive × 1,000（1,000字あたり）。どちらも Y が
   欠測の週は欠測。文字数の割合は全文のある期間（実質的な発言の文字数に値のある最初の
   週から）だけ値があるので、窓の全体がその期間に入るショックだけを使う。
6. 埋め込みの指標は、embedding_matches.parquet で類似度が閾値以上の発言（excluded でない
   もの）を論点×週で数え、全発言数で割って1,000を掛けたもの。期間は文字数の割合と同じ。
   閾値が決まっていない論点は、すべての週を欠測にする（0で埋めない）。閾値は
   キーワードを直す前に決めた値のままである（分析計画11節）。
7. 記事の選び方を替える版は、論点ごとに config/topics.yaml の wiki_articles の先頭の
   記事名だけで A を作り、主仕様の設定（閾値3、基準8週、1を足す、条件4は8週）で
   ショックを検出し直す。検出は attention.detect_shocks。先頭の記事名だけの論点では
   ショックは主仕様と同じになる。同じ手順で全記事名から作ったショックがパネルの
   ショックと一致することを確かめ、出力に書く。
8. 時間の単位を替える版は、会議のあった週（Y に値のある週。全論点で共通）だけを並べた
   系列で窓を数える。ショックの週に会議がなければ、そのあとの最初の会議のあった週を
   0週とする。比較対象の条件と −8〜+12 の窓も、この並びで数える。暦の週のショックは、
   それを含む「直前の会議のあった週の次の週から、その会議のあった週まで」の区間で、
   その会議のあった週のショックとみなす。並びの上で窓がはみ出すショックは使わない。
   2つのショックが同じ会議のあった週に当たったら、1つにまとめる。
9. 標本の絞り方:
   - 解散の期間を除く: 窓（−8〜+12週）のどこかが解散の期間（dissolution_gap）にかかる
     ショックを除く。
   - 2020年を除く: 窓のどこかに、月曜が2020年の週が入るショックを除く。
   - 定例の注目を除く: ショックの週の月曜が3月か8月のショックを除く（全論点）。
   - 週の中で国会が先だったショックを除く: eventstudy の決めたこと14の判定で除く。
   除いたショックは比較対象の判断には残す（eventstudy の決めたこと2と同じ）。
10. 比較対象から同じ分野を除く版は、処置の論点と field が同じ論点を、そのショックの
    比較対象にしない。
11. 推測の方法を替える版は2つ。(a) ブートストラップの代わりに、論点でクラスタ化した
    標準誤差と t(G−1) の区間。(b) 論点と暦週の二方向でクラスタ化した標準誤差
    （V = V_論点 + V_週 − V_論点×週。それぞれに G/(G−1) × (N−1)/(N−K) の補正）と、
    t(min(G_論点, G_週) − 1) の区間。事前の傾向の検定もその分散で行う。
12. Trends の版（7節）:
    (a) Trends でショックを定義した版: trends_shocks.parquet の主仕様（t3_b8）のショック
        を主分析の52論点で使い、比較対象も Trends のショックで決める。Trends の G が
        欠測の週は、ショックがない週として扱う（主仕様で A が欠測の週と同じ扱い）。
    (b) 連動している論点に絞った版: trends_correlation.csv の corr_dev が0.5以上の論点
        （42論点の版）と、corr_level が0.5以上の論点（19論点の版）。主分析の52論点との
        共通部分で、処置にも比較対象にもその論点だけを使う。相関が定義されない論点は
        連動している論点に入れない。
    (c) 両方で同じ週にショックが出た週だけを処置とする版: 主仕様のショックのうち、
        同じ論点・同じ週に Trends の主仕様のショックもあるもの。比較対象は主仕様の
        ショックで決める。
    判断の規則は7節のとおり、主仕様と同じ向き（要約値の符号）で95%区間（どちらも
    ブートストラップ）が重なれば「一致」、向きが逆なら「取り下げ」、同じ向きで区間が
    重ならず Trends 側の絶対値が小さければ「減衰」とする。同じ向きで区間が重ならず
    Trends 側が大きい場合は規則に書かれていないので「規則の外」と書く。規則は (a) に
    当てるものとして書かれているが、(b) と (c) にも同じように当てて並べる。
13. 偽の論点: ショックごとに、主分析の52論点のうち、処置の論点と分野が違い、その窓の
    21週に主仕様のショックが一度もない論点を一様に1つ引き、その論点を処置とみなす。
    週は元のまま。候補がなければそのショックを使わない。
14. 偽の時点: ショックごとに、同じ論点で、ショックの週の範囲（2016-02-29〜2026-06-01）の
    うち、窓の21週にその論点の主仕様のショックがない週を一様に1つ引く。ショックごとに
    独立に引く（重なりを許す）。
15. 偽の論点・偽の時点の比較対象は、本当のショックで決める（主仕様と同じ条件）。推定は
    線形の要約値だけで、ブートストラップはしない。500回、種は (20261112, 1) と
    (20261112, 2) から numpy の default_rng で作る。主仕様の位置は、偽の値のうち主仕様
    以下の割合（分位）、主仕様以上の割合（片側）、絶対値が主仕様以上の割合（両側）で示す。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from kokkai_agenda import attention as at
from kokkai_agenda import eventstudy as es
from kokkai_agenda import panel as pn
from kokkai_agenda import wikimedia

DEFAULT_PANEL = Path("data/frozen")
DEFAULT_DATA = Path(os.environ.get("KA_DATA_DIR", "data"))
DEFAULT_OUT = Path("reports/robustness")
DEFAULT_VALIDITY = Path("reports/validity")
DEFAULT_TOPICS = Path("config/topics.yaml")
DEFAULT_SHOCKS_CONFIG = Path("config/shocks.yaml")
DEFAULT_MAIN_ESTIMATES = Path("reports/main/estimates.csv")

MAIN_SPEC = "t3_b8_o1_q8"
TRENDS_MAIN = "t3_b8"
SHOCK_VARIANTS = (
    ("shock_t2.5", "閾値2.5", "t2.5_b8_o1_q8"),
    ("shock_t4", "閾値4", "t4_b8_o1_q8"),
    ("shock_b6", "基準6週", "t3_b6_o1_q8"),
    ("shock_b12", "基準12週", "t3_b12_o1_q8"),
)
REFERENCE_SHOCK_VARIANTS = (
    ("shock_o0", "閲覧数に1を足さない（参考）", "t3_b8_o0_q8"),
    ("shock_q0", "記事名が加わった週を除かない（参考）", "t3_b8_o1_q0"),
)
ROUTINE_MONTHS = (3, 8)
EXCLUDE_YEAR = 2020
LINK_TARGET = 0.5
SIGN_SHARE_TARGET = 0.8
PLACEBO_REPS = 500
PLACEBO_SEED_TOPIC = (es.BOOT_SEED, 1)
PLACEBO_SEED_TIME = (es.BOOT_SEED, 2)
SPAN = es.WINDOW_BEFORE + es.WINDOW_AFTER + 1

TRENDS_SHOCKS_FILE = "trends_shocks.parquet"
CORR_FILE = "trends_correlation.csv"
EMB_MATCHES = Path("embeddings") / "embedding_matches.parquet"
EMB_THRESHOLDS = Path("embeddings") / "embedding_thresholds.parquet"
SPEECHES_FILE = "speeches.parquet"


# ---------------------------------------------------------------- ショックと標本


def shock_matrix(
    rows: Sequence[dict[str, Any]],
    spec: str,
    topics: Sequence[str],
    weeks: Sequence[dt.date],
) -> np.ndarray:
    """ショックの表の行から、(論点, 週) の bool 配列を作る。表にない論点・週は無視。"""
    ti = {t: i for i, t in enumerate(topics)}
    wi = {w: i for i, w in enumerate(weeks)}
    out = np.zeros((len(topics), len(weeks)), dtype=bool)
    for r in rows:
        if r["spec"] != spec:
            continue
        i, w = ti.get(r["topic_id"]), wi.get(r["week"])
        if i is not None and w is not None:
            out[i, w] = True
    return out


def window_events(
    shock: np.ndarray, sample: Sequence[int], weeks: Sequence[dt.date]
) -> list[es.Event]:
    """sample の論点のショックのうち、窓が分析期間に収まるもの（決めたこと4）。"""
    out = [
        es.Event(i, int(w))
        for i in sample
        for w in np.flatnonzero(shock[i])
        if es.in_window(weeks, int(w))
    ]
    out.sort(key=lambda e: (e.week, e.topic))
    return out


def drop_window_overlap(
    events: Sequence[es.Event], bad_week: np.ndarray
) -> list[es.Event]:
    """窓（−8〜+12週）のどこかが bad_week にかかるショックを除く（決めたこと9）。"""
    return [
        e
        for e in events
        if not bad_week[e.week - es.WINDOW_BEFORE : e.week + es.WINDOW_AFTER + 1].any()
    ]


def drop_months(
    events: Sequence[es.Event], weeks: Sequence[dt.date], months: Sequence[int]
) -> list[es.Event]:
    """ショックの週の月曜が months に入るショックを除く（決めたこと9）。"""
    return [e for e in events if weeks[e.week].month not in months]


def coincident(events: Sequence[es.Event], other: np.ndarray) -> list[es.Event]:
    """同じ論点・同じ週に other のショックもあるショックだけ（決めたこと12(c)）。"""
    return [e for e in events if other[e.topic, e.week]]


def linked_topics(
    corr_rows: Sequence[dict[str, Any]],
    column: str,
    topics: Sequence[str],
    sample: Sequence[int],
    target: float = LINK_TARGET,
) -> list[int]:
    """相関が target 以上の論点と sample の共通部分（決めたこと12(b)）。"""
    ok = set()
    for r in corr_rows:
        v = r.get(column)
        if v in (None, ""):
            continue
        v = float(v)
        if not math.isnan(v) and v >= target:
            ok.add(r["topic_id"])
    return [i for i in sample if topics[i] in ok]


# ------------------------------------------------------- 会議のあった週で数える


@dataclass
class Compressed:
    outcome: np.ndarray
    shock_all: np.ndarray
    events: list[es.Event]
    columns: np.ndarray  # 並びの位置 → 暦の週の位置
    n_dropped_outside: int
    n_merged: int


def meeting_weeks_version(
    outcome: np.ndarray,
    shock_all: np.ndarray,
    events: Sequence[es.Event],
    meeting: np.ndarray,
) -> Compressed:
    """会議のあった週だけを並べた系列に移す（決めたこと8）。

    meeting は (週,) の bool。暦の週 w のショックは、w 以降で最初の会議のあった週に
    移す。
    """
    cols = np.flatnonzero(meeting)
    n = len(cols)
    # 暦の週 → それ以降で最初の会議のあった週の並びの位置（なければ n）
    nxt = np.searchsorted(cols, np.arange(outcome.shape[1]), side="left")
    shock_c = np.zeros((outcome.shape[0], n), dtype=bool)
    ti, wi = np.nonzero(shock_all)
    for i, w in zip(ti, wi, strict=True):
        k = nxt[w]
        if k < n:
            shock_c[i, k] = True
    seen = set()
    ev_c = []
    dropped = merged = 0
    for e in events:
        k = int(nxt[e.week])
        if k - es.WINDOW_BEFORE < 0 or k + es.WINDOW_AFTER >= n:
            dropped += 1
            continue
        if (e.topic, k) in seen:
            merged += 1
            continue
        seen.add((e.topic, k))
        ev_c.append(es.Event(e.topic, k))
    ev_c.sort(key=lambda e: (e.week, e.topic))
    return Compressed(outcome[:, cols], shock_c, ev_c, cols, dropped, merged)


# ---------------------------------------------------------------- 積み上げの変種


def concat_stacks(parts: Sequence[es.Stacked]) -> es.Stacked:
    """1ショックずつ積んだものをつなぐ。塊の番号は通し番号にする。"""
    off = 0
    ys, Xs, cl, st, un, tm, tr, rel, cnt, exp = ([] for _ in range(10))
    n_controls: list[int] = []
    for d in parts:
        ys.append(d.y)
        Xs.append(d.X)
        cl.append(d.cluster)
        st.append(d.stack + off)
        un.append(d.unit)
        tm.append(d.time)
        tr.append(d.treated)
        rel.append(d.rel)
        if d.count is not None:
            cnt.append(d.count)
            exp.append(d.exposure)
        off += d.n_events
        n_controls += d.n_controls

    def cat(v, dtype=None, shape=None):
        if v:
            return np.concatenate(v)
        return np.zeros(shape or 0, dtype=dtype)

    return es.Stacked(
        y=cat(ys, float),
        X=cat(Xs, float, (0, len(es.HORIZONS))),
        cluster=cat(cl, np.int64),
        stack=cat(st, np.int64),
        unit=cat(un, np.int64),
        time=cat(tm, np.int64),
        treated=cat(tr, bool),
        rel=cat(rel, np.int64),
        count=cat(cnt, float) if cnt else None,
        exposure=cat(exp, float) if exp else None,
        n_events=off,
        n_controls=n_controls,
    )


def stack_excluding_field(
    outcome: np.ndarray,
    events: Sequence[es.Event],
    shock_all: np.ndarray,
    sample: Sequence[int],
    fields: Sequence[str],
    count: np.ndarray | None = None,
    exposure: np.ndarray | None = None,
) -> es.Stacked:
    """比較対象から処置の論点と同じ分野の論点を除いて積む（決めたこと10）。"""
    parts = []
    for e in events:
        smp = [j for j in sample if fields[j] != fields[e.topic]]
        parts.append(es.stack_events(outcome, [e], shock_all, smp, count, exposure))
    return concat_stacks(parts)


# ---------------------------------------------------------------- 二方向のクラスタ


def _crve(
    Xt: np.ndarray, e: np.ndarray, bread: np.ndarray, groups: np.ndarray, k: int
) -> tuple[np.ndarray, int]:
    _, g = np.unique(groups, return_inverse=True)
    G = int(g.max()) + 1
    S = np.zeros((G, Xt.shape[1]))
    np.add.at(S, g, Xt * e[:, None])
    n = len(e)
    c = (G / (G - 1)) * ((n - 1) / (n - k))
    return c * bread @ (S.T @ S) @ bread, G


def twoway_vcov(fit: es.Fit, topic: np.ndarray, week: np.ndarray) -> tuple:
    """論点と暦週の二方向でクラスタ化した分散（決めたこと11(b)）。

    返り値は (分散, 論点の数, 週の数)。
    """
    Xt, e, A, k = fit.Xt, fit.resid, fit.bread, fit.k_dof
    V1, G1 = _crve(Xt, e, A, topic, k)
    V2, G2 = _crve(Xt, e, A, week, k)
    inter = topic.astype(np.int64) * 1_000_000 + week.astype(np.int64)
    V3, _ = _crve(Xt, e, A, inter, k)
    return V1 + V2 - V3, G1, G2


def calendar_week_of_rows(d: es.Stacked, events: Sequence[es.Event]) -> np.ndarray:
    ev_week = np.array([e.week for e in events], dtype=np.int64)
    return ev_week[d.stack] - es.WINDOW_BEFORE + d.time


# ---------------------------------------------------------------- 偽の論点・偽の時点


def placebo_topic_events(
    events: Sequence[es.Event],
    shock_all: np.ndarray,
    sample: Sequence[int],
    fields: Sequence[str],
    rng: np.random.Generator,
) -> list[es.Event]:
    """偽の論点（決めたこと13）。"""
    out = []
    for e in events:
        lo, hi = e.week - es.WINDOW_BEFORE, e.week + es.WINDOW_AFTER + 1
        cand = [
            j
            for j in sample
            if j != e.topic
            and fields[j] != fields[e.topic]
            and not shock_all[j, lo:hi].any()
        ]
        if not cand:
            continue
        out.append(es.Event(int(cand[int(rng.integers(len(cand)))]), e.week))
    out.sort(key=lambda e: (e.week, e.topic))
    return out


def placebo_time_events(
    events: Sequence[es.Event],
    shock_all: np.ndarray,
    weeks: Sequence[dt.date],
    rng: np.random.Generator,
) -> list[es.Event]:
    """偽の時点（決めたこと14）。"""
    allowed = [w for w in range(len(weeks)) if es.in_window(weeks, w)]
    cache: dict[int, list[int]] = {}
    out = []
    for e in events:
        if e.topic not in cache:
            s = shock_all[e.topic]
            cache[e.topic] = [
                w
                for w in allowed
                if not s[w - es.WINDOW_BEFORE : w + es.WINDOW_AFTER + 1].any()
            ]
        cand = cache[e.topic]
        if not cand:
            continue
        out.append(es.Event(e.topic, int(cand[int(rng.integers(len(cand)))])))
    out.sort(key=lambda e: (e.week, e.topic))
    return out


def linear_summary(
    outcome: np.ndarray,
    events: Sequence[es.Event],
    shock_all: np.ndarray,
    sample: Sequence[int],
) -> float | None:
    """線形の要約値だけ（区間なし）。"""
    d = es.stack_events(outcome, events, shock_all, sample)
    if not d.treated.any():
        return None
    fit = es.ols_fe(d)
    c = fit.contrast(es.SUMMARY_H)
    return None if c is None else float(c @ fit.coef)


def placebo_position(values: Sequence[float], main: float) -> dict[str, Any]:
    """偽の分布の中の主仕様の位置（決めたこと15）。"""
    v = np.array([x for x in values if x is not None and not math.isnan(x)])
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "main": main,
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if v.size > 1 else None,
        "q025": float(np.quantile(v, 0.025)),
        "q50": float(np.quantile(v, 0.5)),
        "q975": float(np.quantile(v, 0.975)),
        "share_le_main": float((v <= main).mean()),
        "share_ge_main": float((v >= main).mean()),
        "share_abs_ge_main": float((np.abs(v) >= abs(main)).mean()),
    }


# ---------------------------------------------------------------- 判断


def verdict(row: dict[str, Any]) -> dict[str, Any]:
    """その仕様の区間に5節の段階Bの規則を当てる（決めたこと2）。"""
    return es.stage_rule(
        {
            "summary": row.get("summary"),
            "boot_ci_lo": row.get("ci_lo"),
            "boot_ci_hi": row.get("ci_hi"),
            "pretrend_p": row.get("pretrend_p"),
        },
        "B",
    )


def curve_stats(rows: Sequence[dict[str, Any]], main: dict[str, Any]) -> dict:
    """仕様曲線の割合（分析計画9節）。rows は要約値の有無を問わず渡す。"""
    est = [r for r in rows if r.get("summary") is not None]
    ms = main["summary"] > 0
    same = [r for r in est if (r["summary"] > 0) == ms]
    excl = [
        r
        for r in est
        if r.get("ci_lo") is not None and (r["ci_lo"] > 0 or r["ci_hi"] < 0)
    ]
    mv = verdict(main)["verdict"]
    changed = [r["name"] for r in est if verdict(r)["verdict"] != mv]
    n = len(est)
    share = len(same) / n if n else None
    return {
        "n_specs": len(rows),
        "n_estimated": n,
        "n_not_estimated": len(rows) - n,
        "n_same_sign": len(same),
        "share_same_sign": share,
        "n_ci_excludes_zero": len(excl),
        "share_ci_excludes_zero": len(excl) / n if n else None,
        "depends_on_spec": share is not None and share < SIGN_SHARE_TARGET,
        "main_verdict": mv,
        "changed": changed,
    }


def trends_rule(main: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    """7節の判断の規則（決めたこと12）。"""
    th, lo, hi = row.get("summary"), row.get("ci_lo"), row.get("ci_hi")
    if th is None or lo is None:
        return {"verdict": "not_estimable"}
    same = (th > 0) == (main["summary"] > 0)
    overlap = lo <= main["ci_hi"] and main["ci_lo"] <= hi
    if not same:
        v = "withdraw"
    elif overlap:
        v = "consistent"
    elif abs(th) < abs(main["summary"]):
        v = "attenuated"
    else:
        v = "larger_outside_rule"
    return {
        "verdict": v,
        "same_direction": same,
        "ci_overlap": overlap,
        "summary": th,
        "ci": [lo, hi],
    }


# ---------------------------------------------------------------- 仕様と推定


@dataclass
class RSpec:
    name: str
    group: str
    label: str
    outcome: np.ndarray
    events: list[es.Event]
    shock_all: np.ndarray
    sample: list[int]
    model: str = "linear"  # linear / poisson
    inference: str = "boot"  # boot / crve_t / twoway_t
    in_curve: bool = True
    unit: str = "Y"
    fields: Sequence[str] | None = None  # 比較対象から同じ分野を除くとき
    count: np.ndarray | None = None
    exposure: np.ndarray | None = None
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


CI_METHOD = {
    "boot": "ワイルドクラスタ・ブートストラップ",
    "crve_t": "論点でクラスタ化した標準誤差と t",
    "twoway_t": "論点と暦週の二方向クラスタと t",
}


def build_stack(sp: RSpec) -> es.Stacked:
    if sp.fields is not None:
        return stack_excluding_field(
            sp.outcome,
            sp.events,
            sp.shock_all,
            sp.sample,
            sp.fields,
            sp.count,
            sp.exposure,
        )
    return es.stack_events(
        sp.outcome, sp.events, sp.shock_all, sp.sample, sp.count, sp.exposure
    )


def run_spec(sp: RSpec, reps: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    base = {
        "name": sp.name,
        "group": sp.group,
        "label": sp.label,
        "unit": sp.unit,
        "model": sp.model,
        "in_curve": sp.in_curve,
        "n_sample_topics": len(sp.sample),
        "note": sp.note,
        **sp.extra,
    }
    if not sp.events:
        return {**base, "error": "no_events"}, []
    d = build_stack(sp)
    base.update(es.describe_sample(d))
    if not d.treated.any():
        return {**base, "error": "no_treated_rows"}, []
    if sp.model == "poisson":
        fit = es.ppml_fe(d)
        r, coefs = es.summarize(fit, d, None)
        method = "crve_t"
    else:
        fit = es.ols_fe(d)
        method = sp.inference
        if method == "boot":
            r, coefs = es.summarize(fit, d, lambda G: es.rademacher(reps, G))
        elif method == "crve_t":
            r, coefs = es.summarize(fit, d, None)
        elif method == "twoway_t":
            weeks = calendar_week_of_rows(d, sp.events)
            V, G1, G2 = twoway_vcov(fit, d.cluster, weeks)
            fit2 = replace(fit, vcov=V, n_clusters=min(G1, G2))
            r, coefs = es.summarize(fit2, d, None)
            r["n_clusters"] = G1
            r["n_week_clusters"] = G2
        else:
            raise ValueError(method)
    lo = r["boot_ci_lo"] if method == "boot" else r["crve_ci_lo"]
    hi = r["boot_ci_hi"] if method == "boot" else r["crve_ci_hi"]
    pv = r["boot_p"] if method == "boot" else r["crve_p"]
    row = {
        **base,
        "summary": r.get("summary"),
        "summary_se": r.get("summary_se"),
        "ci_lo": lo,
        "ci_hi": hi,
        "ci_method": CI_METHOD[method],
        "p_value": pv,
        "boot_reps": r.get("boot_reps"),
        "crve_ci_lo": r.get("crve_ci_lo"),
        "crve_ci_hi": r.get("crve_ci_hi"),
        "pretrend_f": r.get("pretrend_f"),
        "pretrend_p": r.get("pretrend_p"),
        "n_obs": r.get("n_obs"),
        "n_clusters": r.get("n_clusters"),
        "n_week_clusters": r.get("n_week_clusters"),
    }
    v = verdict(row)
    row.update(verdict=v["verdict"], ci_excludes_zero=v.get("ci_excludes_zero"))
    for c in coefs:
        c["name"] = sp.name
    return row, coefs


# ---------------------------------------------------------------- 入力


@dataclass
class Extra:
    fields: list[str]
    dissolution: np.ndarray  # (週,)
    meetings: np.ndarray  # 会議の割合 × 1,000
    chars: np.ndarray  # 文字数の割合 × 1,000
    fulltext_first: int  # 文字数に値のある最初の週の位置


def load_extra(panel_dir: Path, p: es.PanelData) -> Extra:
    cols = pq.read_table(
        Path(panel_dir) / pn.WEEKLY_FILE,
        columns=[
            "topic_id",
            "week_start",
            "field",
            "dissolution_gap",
            "n_meetings",
            "n_meetings_touched",
            "n_chars_match",
            "n_chars_substantive",
        ],
    ).to_pydict()
    ti = {t: i for i, t in enumerate(p.topics)}
    wi = {w: i for i, w in enumerate(p.weeks)}
    shape = (len(p.topics), len(p.weeks))
    fields = [""] * len(p.topics)
    diss = np.zeros(len(p.weeks), dtype=bool)
    meet = np.full(shape, np.nan)
    chars = np.full(shape, np.nan)
    for t, w, f, g, nm, nt, cm, cs in zip(
        cols["topic_id"],
        cols["week_start"],
        cols["field"],
        cols["dissolution_gap"],
        cols["n_meetings"],
        cols["n_meetings_touched"],
        cols["n_chars_match"],
        cols["n_chars_substantive"],
        strict=True,
    ):
        i, j = ti[t], wi[w]
        fields[i] = f
        diss[j] = bool(g)
        if np.isnan(p.y[i, j]):
            continue  # Y が欠測の週は欠測（会議のない週）
        if nm:
            meet[i, j] = 1000.0 * nt / nm
        if cs:
            chars[i, j] = 1000.0 * cm / cs
    has = np.flatnonzero((~np.isnan(chars)).any(axis=0))
    first = int(has[0]) if has.size else len(p.weeks)
    return Extra(fields, diss, meet, chars, first)


def embedding_outcome(
    interim: Path, p: es.PanelData, first_week: int
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """埋め込みの指標（決めたこと6）。"""
    mpath, tpath = interim / EMB_MATCHES, interim / EMB_THRESHOLDS
    spath = interim / SPEECHES_FILE
    missing = [str(x.name) for x in (mpath, tpath, spath) if not x.exists()]
    if missing:
        return None, {"error": "missing_input", "files": missing}
    thr = pq.read_table(tpath, columns=["topic_id", "threshold"]).to_pydict()
    no_thr = {
        t for t, v in zip(thr["topic_id"], thr["threshold"], strict=True) if v is None
    }
    sp = pq.read_table(spath, columns=["speech_id", "meeting_date", "excluded"])
    date = {
        s: d
        for s, d, x in zip(
            sp.column("speech_id").to_pylist(),
            sp.column("meeting_date").to_pylist(),
            sp.column("excluded").to_pylist(),
            strict=True,
        )
        if not x
    }
    m = pq.read_table(
        mpath, columns=["topic_id", "speech_id", "above_threshold"]
    ).to_pydict()
    ti = {t: i for i, t in enumerate(p.topics)}
    wi = {w: i for i, w in enumerate(p.weeks)}
    cnt = np.zeros((len(p.topics), len(p.weeks)))
    n_unmatched = 0
    for t, s, a in zip(
        m["topic_id"], m["speech_id"], m["above_threshold"], strict=True
    ):
        if not a or t not in ti:
            continue
        d = date.get(s)
        if d is None:
            n_unmatched += 1
            continue
        j = wi.get(at.week_of(d))
        if j is not None:
            cnt[ti[t], j] += 1
    out = np.where(
        np.isnan(p.y), np.nan, 1000.0 * cnt / np.where(p.n_all > 0, p.n_all, np.nan)
    )
    out[:, :first_week] = np.nan
    for t in no_thr:
        if t in ti:
            out[ti[t]] = np.nan
    return out, {
        "topics_without_threshold": sorted(no_thr),
        "n_above_not_in_speeches": n_unmatched,
    }


def article_shocks(
    interim: Path,
    topics_path: Path,
    shocks_cfg: Path,
    p: es.PanelData,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """先頭の記事名だけで検出したショック（決めたこと7）と、全記事名での再現の確認。"""
    from kokkai_agenda import preprocess_wiki as pw

    need = [interim / pw.DAILY_FILE, interim / pw.AGGREGATE_FILE]
    missing = [x.name for x in need if not x.exists()]
    if missing:
        return None, {"error": "missing_input", "files": missing}
    cfg = at.load_config(shocks_cfg)
    topics = {t.id: t for t in wikimedia.load_topics(topics_path)}
    article_daily, total_daily, rng = at.load_daily(interim)
    grid = at.week_grid(cfg.first_week, rng[1])
    gi = {w: i for i, w in enumerate(grid)}
    to_panel = {gi[w]: k for k, w in enumerate(p.weeks)}
    first = np.zeros_like(p.shock)
    full = np.zeros_like(p.shock)
    n_single = 0
    for i, tid in enumerate(p.topics):
        arts = list(dict.fromkeys(topics[tid].articles))
        n_single += len(arts) == 1
        for target, use in ((first, arts[:1]), (full, arts)):
            tw = at.topic_weeks(tid, use, article_daily, total_daily, grid, rng)
            a = [x for x, _ in at.attention_series(tw, cfg.main.log_offset)]
            for t, _ in at.detect_shocks(
                a, at.added_positions(tw), cfg.main, cfg.robust_scale
            ):
                if t in to_panel:
                    target[i, to_panel[t]] = True
    mismatch = int((full != p.shock).sum())
    return first, {
        "n_topics_single_article": n_single,
        "full_articles_mismatch_cells": mismatch,
        "n_shocks_first_article": int(first.sum()),
    }


# ---------------------------------------------------------------- 全体


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_specs(
    p: es.PanelData,
    x: Extra,
    shock_rows: Sequence[dict[str, Any]],
    trends_rows: Sequence[dict[str, Any]] | None,
    corr_rows: Sequence[dict[str, Any]] | None,
    emb: np.ndarray | None,
    first_article: np.ndarray | None,
    say: Callable[[str], None] = print,
) -> tuple[list[RSpec], dict[str, Any]]:
    T = len(p.topics)
    main52 = [i for i in range(T) if p.main[i]]
    all55 = list(range(T))
    S = p.shock
    ev = window_events(S, main52, p.weeks)
    info: dict[str, Any] = {"not_run": []}

    def Y(name, group, label, events, shock_all=S, sample=main52, **kw):
        return RSpec(
            name, group, label, p.y, list(events), shock_all, list(sample), **kw
        )

    specs = [Y("main", "主仕様", "主仕様（52論点、閾値3、基準8週）", ev)]

    # ショックの定義
    for name, label, sname in SHOCK_VARIANTS + REFERENCE_SHOCK_VARIANTS:
        Sv = shock_matrix(shock_rows, sname, p.topics, p.weeks)
        ref = sname in {s for _, _, s in REFERENCE_SHOCK_VARIANTS}
        specs.append(
            Y(
                name,
                "ショックの定義",
                label,
                window_events(Sv, main52, p.weeks),
                Sv,
                in_curve=not ref,
            )
        )

    # 結果変数
    specs.append(
        RSpec(
            "poisson",
            "結果変数",
            "ポアソン擬似最尤（対数の比）",
            p.y,
            ev,
            S,
            main52,
            model="poisson",
            unit="対数の比",
            count=p.n_match,
            exposure=p.n_all,
        )
    )
    specs.append(
        RSpec(
            "meetings",
            "結果変数",
            "会議の割合",
            x.meetings,
            ev,
            S,
            main52,
            unit="会議1,000件あたり",
        )
    )
    ev_ft = [e for e in ev if e.week - es.WINDOW_BEFORE >= x.fulltext_first]
    info["fulltext_first_week"] = p.weeks[x.fulltext_first]
    info["n_events_fulltext"] = len(ev_ft)
    specs.append(
        RSpec(
            "chars",
            "結果変数",
            "文字数の割合（全文のある期間）",
            x.chars,
            ev_ft,
            S,
            main52,
            unit="1,000字あたり",
        )
    )
    if emb is not None:
        specs.append(
            RSpec(
                "embedding",
                "結果変数",
                "埋め込みの指標（全文のある期間）",
                emb,
                ev_ft,
                S,
                main52,
                unit="発言1,000件あたり（埋め込み）",
            )
        )
    else:
        info["not_run"].append({"name": "embedding", "reason": "入力の表がない"})
    specs.append(
        Y(
            "y_fulltext_period",
            "結果変数",
            "Y を全文のある期間に限る（参考）",
            ev_ft,
            in_curve=False,
        )
    )

    # 記事の選び方
    if first_article is not None:
        specs.append(
            Y(
                "first_article",
                "記事の選び方",
                "先頭の記事名だけ",
                window_events(first_article, main52, p.weeks),
                first_article,
            )
        )
    else:
        info["not_run"].append({"name": "first_article", "reason": "閲覧数の表がない"})

    # 時間の単位
    meeting = ~np.isnan(p.y).all(axis=0)
    cmp = meeting_weeks_version(p.y, S, ev, meeting)
    info["meeting_weeks"] = {
        "n_meeting_weeks": int(meeting.sum()),
        "n_events": len(cmp.events),
        "n_dropped_outside": cmp.n_dropped_outside,
        "n_merged": cmp.n_merged,
    }
    specs.append(
        RSpec(
            "meeting_weeks",
            "時間の単位",
            "会議のあった週で数える",
            cmp.outcome,
            cmp.events,
            cmp.shock_all,
            main52,
        )
    )

    # 標本
    year_bad = np.array([w.year == EXCLUDE_YEAR for w in p.weeks])
    order = {}
    for e in ev:
        start = p.days.index(p.weeks[e.week])
        order[(e.topic, e.week)] = es.within_week_order(
            p.att_day[e.topic], p.y_day[e.topic], start
        )
    smp = [
        (
            "excl_dissolution",
            "解散の期間を除く",
            drop_window_overlap(ev, x.dissolution),
        ),
        ("excl_2020", "2020年を除く", drop_window_overlap(ev, year_bad)),
        (
            "excl_routine",
            "3月と8月のショックを除く",
            drop_months(ev, p.weeks, ROUTINE_MONTHS),
        ),
        (
            "excl_diet_first",
            "週の中で国会が先だったショックを除く",
            [e for e in ev if not order[(e.topic, e.week)]["diet_first"]],
        ),
    ]
    for name, label, evs in smp:
        specs.append(Y(name, "標本", label, evs))
    specs.append(
        Y(
            "excl_diet_first_peak",
            "標本",
            "同上（閲覧数の日を週の最大の日にした判定、参考）",
            [e for e in ev if not order[(e.topic, e.week)]["diet_first_peak"]],
            in_curve=False,
        )
    )

    # 比較対象
    specs.append(
        Y(
            "excl_same_field",
            "比較対象",
            "同じ分野の論点を比較対象から除く",
            ev,
            fields=x.fields,
        )
    )

    # 推測の方法
    specs.append(
        Y("crve_t", "推測の方法", "クラスタ化した標準誤差と t", ev, inference="crve_t")
    )
    specs.append(
        Y(
            "twoway_t",
            "推測の方法",
            "論点と暦週の二方向クラスタ",
            ev,
            inference="twoway_t",
        )
    )

    # 論点
    specs.append(
        Y(
            "all55",
            "論点",
            "外した3論点を含む55論点",
            window_events(S, all55, p.weeks),
            sample=all55,
        )
    )
    for i in main52:
        specs.append(
            Y(
                f"loo_{p.topics[i]}",
                "論点を1つ抜く",
                f"{p.topics[i]} を抜く",
                [e for e in ev if e.topic != i],
                sample=[j for j in main52 if j != i],
                extra={"dropped_topic": p.topics[i]},
            )
        )

    # Trends
    if trends_rows is not None:
        St = shock_matrix(trends_rows, TRENDS_MAIN, p.topics, p.weeks)
        specs.append(
            Y(
                "trends_a",
                "Trends",
                "(a) Trends でショックを定義",
                window_events(St, main52, p.weeks),
                St,
            )
        )
        specs.append(
            Y("trends_c", "Trends", "(c) 両方で同じ週にショック", coincident(ev, St))
        )
    else:
        info["not_run"].append(
            {"name": "trends_a, trends_c", "reason": "Trends のショックの表がない"}
        )
    if corr_rows is not None:
        for name, col, label in (
            ("trends_b_dev", "corr_dev", "(b) 連動する論点（ずれの相関）"),
            ("trends_b_level", "corr_level", "(b) 連動する論点（値の相関）"),
        ):
            smp_l = linked_topics(corr_rows, col, p.topics, main52)
            info[f"{name}_n_topics"] = len(smp_l)
            specs.append(
                Y(
                    name,
                    "Trends",
                    f"{label} {len(smp_l)}論点",
                    [e for e in ev if e.topic in set(smp_l)],
                    sample=smp_l,
                )
            )
    else:
        info["not_run"].append({"name": "trends_b", "reason": "相関の表がない"})
    return specs, info


def run_placebo(
    p: es.PanelData,
    fields: Sequence[str],
    reps: int,
    say: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    T = len(p.topics)
    main52 = [i for i in range(T) if p.main[i]]
    ev = window_events(p.shock, main52, p.weeks)
    rows = []
    for kind, seed in (("topic", PLACEBO_SEED_TOPIC), ("time", PLACEBO_SEED_TIME)):
        rng = np.random.default_rng(list(seed))
        t0 = time.perf_counter()
        for r in range(reps):
            if kind == "topic":
                evs = placebo_topic_events(ev, p.shock, main52, fields, rng)
            else:
                evs = placebo_time_events(ev, p.shock, p.weeks, rng)
            s = linear_summary(p.y, evs, p.shock, main52)
            rows.append({"kind": kind, "rep": r, "n_events": len(evs), "summary": s})
            if (r + 1) % 50 == 0:
                what = "論点" if kind == "topic" else "時点"
                sec = time.perf_counter() - t0
                say(f"  偽の{what} {r + 1}/{reps}（{sec:.0f}秒）")
    return rows


def run(
    panel_dir: Path,
    data_dir: Path,
    out_dir: Path,
    validity_dir: Path = DEFAULT_VALIDITY,
    topics_path: Path = DEFAULT_TOPICS,
    shocks_cfg: Path = DEFAULT_SHOCKS_CONFIG,
    main_estimates: Path = DEFAULT_MAIN_ESTIMATES,
    reps: int = es.BOOT_REPS,
    placebo_reps: int = PLACEBO_REPS,
    plot: bool = True,
    say: Callable[[str], None] = print,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    interim = Path(data_dir) / "interim"
    p = es.load_panel(panel_dir)
    x = load_extra(panel_dir, p)
    shock_rows = pq.read_table(
        Path(panel_dir) / pn.SHOCKS_FILE, columns=["spec", "topic_id", "week"]
    ).to_pylist()
    tpath = interim / TRENDS_SHOCKS_FILE
    trends_rows = (
        pq.read_table(
            tpath, columns=["spec", "topic_id", "week", "in_period"]
        ).to_pylist()
        if tpath.exists()
        else None
    )
    if trends_rows is not None:
        trends_rows = [r for r in trends_rows if r["in_period"]]
    cpath = Path(validity_dir) / CORR_FILE
    corr_rows = _read_csv(cpath) if cpath.exists() else None
    say("埋め込みの指標")
    emb, emb_info = embedding_outcome(interim, p, x.fulltext_first)
    say("先頭の記事名だけのショック")
    first_article, art_info = article_shocks(interim, topics_path, shocks_cfg, p)

    specs, info = build_specs(
        p, x, shock_rows, trends_rows, corr_rows, emb, first_article, say
    )
    info["embedding"] = emb_info
    info["first_article"] = art_info

    say(f"推定（{len(specs)}仕様）")
    rows, coefs, timing = [], [], {}
    for sp in specs:
        t0 = time.perf_counter()
        try:
            r, c = run_spec(sp, reps)
        except (RuntimeError, np.linalg.LinAlgError) as err:
            r, c = (
                {
                    "name": sp.name,
                    "group": sp.group,
                    "label": sp.label,
                    "error": str(err),
                },
                [],
            )
        timing[sp.name] = time.perf_counter() - t0
        rows.append(r)
        coefs += c
        s = r.get("summary")
        shown = "—" if s is None else f"{s:.3f}"
        say(f"  {sp.name}: {shown}（{timing[sp.name]:.1f}秒）")

    main = next(r for r in rows if r["name"] == "main")
    # 主分析の出力との突き合わせ
    check = None
    if Path(main_estimates).exists():
        ref = next(
            r
            for r in _read_csv(main_estimates)
            if r["estimation"] == "main52" and r["model"] == "linear"
        )
        check = {
            "main_summary_reports_main": float(ref["summary"]),
            "main_boot_ci_reports_main": [
                float(ref["boot_ci_lo"]),
                float(ref["boot_ci_hi"]),
            ],
            "abs_diff_summary": abs(float(ref["summary"]) - main["summary"]),
        }
    curve = [r for r in rows if r.get("in_curve") and r["name"] != "main"]
    curve_noloo = [r for r in curve if r.get("group") != "論点を1つ抜く"]
    loo = [r for r in curve if r.get("group") == "論点を1つ抜く"]
    trends = {
        r["name"]: {
            **trends_rule(main, r),
            "label": r["label"],
            "n_events": r.get("n_events"),
        }
        for r in rows
        if r.get("group") == "Trends"
    }

    say(f"偽の論点・偽の時点（各{placebo_reps}回）")
    t0 = time.perf_counter()
    placebo = run_placebo(p, x.fields, placebo_reps, say) if placebo_reps else []
    timing["placebo"] = time.perf_counter() - t0
    pos = {
        kind: placebo_position(
            [r["summary"] for r in placebo if r["kind"] == kind], main["summary"]
        )
        for kind in ("topic", "time")
    }
    for kind in ("topic", "time"):
        ns = [r["n_events"] for r in placebo if r["kind"] == kind]
        if ns:
            pos[kind].update(n_events_min=min(ns), n_events_max=max(ns))

    summary = {
        "panel": json.loads((Path(panel_dir) / pn.MANIFEST_FILE).read_text("utf-8"))[
            "outputs"
        ],
        "settings": {
            "boot_reps": reps,
            "boot_seed": es.BOOT_SEED,
            "placebo_reps": placebo_reps,
            "placebo_seeds": {
                "topic": list(PLACEBO_SEED_TOPIC),
                "time": list(PLACEBO_SEED_TIME),
            },
            "sign_share_target": SIGN_SHARE_TARGET,
            "link_target": LINK_TARGET,
        },
        "main": {
            k: main.get(k)
            for k in ("summary", "ci_lo", "ci_hi", "pretrend_p", "verdict", "n_events")
        },
        "main_check": check,
        "curve_all": curve_stats(curve, main),
        "curve_without_loo": curve_stats(curve_noloo, main),
        "curve_loo": curve_stats(loo, main),
        "loo_range": (
            [min(r["summary"] for r in loo), max(r["summary"] for r in loo)]
            if loo
            else None
        ),
        "trends": trends,
        "placebo": pos,
        "info": info,
        "n_specs_run": len(rows),
    }
    timing["total"] = time.perf_counter() - t_start

    es._write_csv(rows, out_dir / "specs.csv")
    es._write_csv(coefs, out_dir / "coefs.csv")
    es._write_csv(placebo, out_dir / "placebo.csv")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, default=es._json_default)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (out_dir / "runtime.json").write_text(
        json.dumps(timing, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    if plot:
        plot_figures(rows, placebo, main, out_dir)
    return summary


# ---------------------------------------------------------------- 図


def plot_figures(rows, placebo, main, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    font = at._japanese_font()
    if font:
        plt.rcParams["font.family"] = font

    colors = {
        "主仕様": "#000000",
        "ショックの定義": "#c0392b",
        "結果変数": "#8e44ad",
        "記事の選び方": "#e91e63",
        "時間の単位": "#16a085",
        "標本": "#2980b9",
        "比較対象": "#7f8c8d",
        "推測の方法": "#27ae60",
        "論点": "#b7950b",
        "論点を1つ抜く": "#bbbbbb",
        "Trends": "#e67e22",
    }
    ys = [
        r
        for r in rows
        if r.get("summary") is not None
        and r.get("unit") == "Y"
        and (r.get("in_curve") or r["name"] == "main")
    ]
    ys.sort(key=lambda r: r["summary"])
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=110)
    for k, r in enumerate(ys):
        c = colors.get(r["group"], "#333333")
        ax.vlines(k, r["ci_lo"], r["ci_hi"], color=c, linewidth=1.0)
        ax.plot(
            k, r["summary"], "o", color=c, markersize=3.5 if r["name"] != "main" else 6
        )
    ax.axhline(0, color="#888888", linewidth=0.8)
    ax.axhline(main["summary"], color="#000000", linewidth=0.6, linestyle=":")
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=c, label=g)
        for g, c in colors.items()
        if any(r["group"] == g for r in ys)
    ]
    ax.legend(handles=handles, fontsize=7, ncol=4, loc="upper left")
    ax.set_xticks([])
    ax.set_xlabel("仕様（要約値の小さい順）")
    ax.set_ylabel("1〜4週の係数の平均（Y、発言1,000件あたり）と95%区間")
    ax.set_title("仕様曲線（Y を結果にした仕様）", fontsize=10)
    ax.grid(True, axis="y", linewidth=0.3, alpha=0.6)
    fig.tight_layout()
    fig.savefig(out_dir / "spec_curve.png", metadata={"Software": None})
    plt.close(fig)

    # 単位の違う仕様
    other = [
        r
        for r in rows
        if r.get("summary") is not None and r.get("unit") != "Y" and r.get("in_curve")
    ]
    if other:
        fig, axes = plt.subplots(
            1, len(other), figsize=(3.2 * len(other), 2.8), dpi=110
        )
        axes = np.atleast_1d(axes)
        for ax, r in zip(axes, other, strict=True):
            ax.hlines(0, r["ci_lo"], r["ci_hi"], color="#8e44ad", linewidth=1.4)
            ax.plot(r["summary"], 0, "o", color="#8e44ad")
            ax.axvline(0, color="#888888", linewidth=0.8)
            ax.set_yticks([])
            ax.set_title(r["label"], fontsize=8)
            ax.set_xlabel(r["unit"], fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "spec_other_units.png", metadata={"Software": None})
        plt.close(fig)

    if placebo:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), dpi=110, sharey=True)
        for ax, kind, title in (
            (axes[0], "topic", "偽の論点"),
            (axes[1], "time", "偽の時点"),
        ):
            v = [
                r["summary"]
                for r in placebo
                if r["kind"] == kind and r["summary"] is not None
            ]
            ax.hist(v, bins=30, color="#95a5a6")
            ax.axvline(main["summary"], color="#c0392b", linewidth=1.5)
            ax.axvline(0, color="#555555", linewidth=0.6, linestyle=":")
            ax.set_title(f"{title}（{len(v)}回）", fontsize=10)
            ax.set_xlabel("要約値（Y、発言1,000件あたり）。赤は主仕様")
        fig.tight_layout()
        fig.savefig(out_dir / "placebo.png", metadata={"Software": None})
        plt.close(fig)


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    a = argparse.ArgumentParser(prog="python -m kokkai_agenda.robustness")
    a.add_argument("--panel-dir", type=Path, default=DEFAULT_PANEL)
    a.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA,
        help="Git の管理外の表のあるデータのルート（既定は KA_DATA_DIR か data）",
    )
    a.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    a.add_argument("--validity-dir", type=Path, default=DEFAULT_VALIDITY)
    a.add_argument("--reps", type=int, default=es.BOOT_REPS)
    a.add_argument("--placebo-reps", type=int, default=PLACEBO_REPS)
    a.add_argument("--no-plot", action="store_true")
    return a


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    s = run(
        args.panel_dir,
        args.data_dir,
        args.out_dir,
        validity_dir=args.validity_dir,
        reps=args.reps,
        placebo_reps=args.placebo_reps,
        plot=not args.no_plot,
    )
    print(
        json.dumps(
            {
                k: s[k]
                for k in ("main", "curve_all", "curve_without_loo", "trends", "placebo")
            },
            ensure_ascii=False,
            indent=1,
            default=es._json_default,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
