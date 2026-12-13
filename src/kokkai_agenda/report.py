"""分析の報告（reports/report.md）を、各報告の出力から作る。

    python -m kokkai_agenda.report            # reports/report.md を書き直す
    python -m kokkai_agenda.report --check    # 作り直した結果がファイルと同じか

本文は雛形 src/kokkai_agenda/report.tmpl に置く。数字はすべて、各報告の出力
（reports/*/summary.json と CSV）、固定パネルの記録（data/frozen/panel_v1.json）、
設定（config/）から読んで埋める。推定はしない。乱数も使わない。同じ入力からは
同じバイト列ができる（改行は LF、文字コードは UTF-8）。

雛形の書き方
- {{名前}} を、build_context が作る文字列で置き換える。ない名前があれば止める。
- {% if 名前 %}、{% else %}、{% endif %} は、それだけの行に書く。名前は真偽の値。
  選ばれなかった側の {{名前}} は使わないので、値がなくてもよい。
- {# … #} は注釈で、書き出さない（それだけの行なら行ごと消す）。

雛形に直接書いてよい数字（tests/test_report.py の DIGIT_RULES が確かめる）
1. 西暦の年（後ろに 年、-、〜、/ が続くもの）と日付（2016-01-04）、月（3月）。
2. 節と章の番号（5節、11節、8章、5.6節）と、問いの番号（RQ1〜RQ4）。
3. 順番を表す語（1組目、2回目）と、判定の符号（判定2、判定2と1）。
4. 結果の単位「1,000件あたり」。
5. 2組目の判定に使ったモデルの名前（Claude Opus 5.5）。
6. コード（バッククォートの中と、``` で囲んだ塊）と、リンクの行き先。
7. 数式（$ で囲んだものと、$$ で囲んだ塊）。式の添え字や定数で、統計の値ではない。
これ以外の数字は、統計の値でも設定の値でも、出力か設定から埋める。数を表す
ふつうの言葉（一つ、三段階、一人）は漢数字で書く。

本文の判断と出力の判断
雛形の文は、段階A・B・Cの判定などの結論を前提にしている。check_claims が、
その前提が出力と合っているかを確かめ、合わなければ理由を並べて止める。出力の
判断が変わったときは、数字だけでなく雛形の文を書き直す。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import yaml

# 測定の目安。値は validity.py と同じ（分析計画8節）。
from kokkai_agenda.validity import (
    PRECISION_TARGET,
    RECALL_TARGET,
    TRENDS_CORR_TARGET,
)

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).with_name("report.tmpl")
OUT_REL = Path("reports/report.md")

# 読む出力。値は、その出力を作るコマンド（欠けていたときに知らせる）。
INPUTS: dict[str, str] = {
    "reports/main/summary.json": "python -m kokkai_agenda.eventstudy",
    "reports/main/estimates.csv": "python -m kokkai_agenda.eventstudy",
    "reports/rq1/summary.json": "python -m kokkai_agenda.rq1",
    "reports/rq1/granger.csv": "python -m kokkai_agenda.rq1",
    "reports/robustness/summary.json": "python -m kokkai_agenda.robustness",
    "reports/robustness/specs.csv": "python -m kokkai_agenda.robustness",
    "reports/cases/summary.json": "python -m kokkai_agenda.cases",
    "reports/validity/summary.json": "python -m kokkai_agenda.validity",
    "reports/validity/diet_metrics.csv": "python -m kokkai_agenda.validity",
    "reports/validity/revised_metrics.csv": "python -m kokkai_agenda.validity",
    "reports/validity/ai_false_match_by_year.csv": "python -m kokkai_agenda.validity",
    "reports/validity/topic_pair_correlation_summary.csv": (
        "python -m kokkai_agenda.validity"
    ),
    "data/frozen/panel_v1.json": "python -m kokkai_agenda.panel",
    "config/topics.yaml": "設定ファイル（リポジトリにある）",
    "config/shocks.yaml": "設定ファイル（リポジトリにある）",
}


class ReportInputError(RuntimeError):
    """必要な出力が欠けているか、読めない。"""


class ReportClaimError(RuntimeError):
    """雛形の文が前提にしている判断が、出力の判断と合わない。"""


# ---------------------------------------------------------------- 読み込み


class Inputs:
    """出力を読み、欠けたキーや行を、どのファイルの何かを添えて知らせる。"""

    def __init__(self, root: Path):
        self.root = root
        missing = [p for p in INPUTS if not (root / p).is_file()]
        if missing:
            lines = [f"- {p}（{INPUTS[p]} で作る）" for p in missing]
            raise ReportInputError(
                "報告に必要な出力がない。先に次を作る。\n" + "\n".join(lines)
            )
        self._cache: dict[str, object] = {}

    def load(self, rel: str):
        if rel not in self._cache:
            path = self.root / rel
            try:
                if rel.endswith(".json"):
                    obj = json.loads(path.read_text(encoding="utf-8"))
                elif rel.endswith(".csv"):
                    with path.open(encoding="utf-8", newline="") as f:
                        obj = list(csv.DictReader(f))
                elif rel.endswith(".yaml"):
                    obj = yaml.safe_load(path.read_text(encoding="utf-8"))
                else:  # pragma: no cover - INPUTS にない形式
                    raise ReportInputError(f"{rel} の形式を読めない")
            except (json.JSONDecodeError, yaml.YAMLError, UnicodeDecodeError) as e:
                raise ReportInputError(f"{rel} を読めない: {e}") from e
            self._cache[rel] = obj
        return self._cache[rel]

    def get(self, rel: str, *keys):
        obj = self.load(rel)
        for i, k in enumerate(keys):
            try:
                obj = obj[k]
            except (KeyError, IndexError, TypeError):
                path = ".".join(str(x) for x in keys[: i + 1])
                raise ReportInputError(
                    f"{rel} に {path} がない（{INPUTS[rel]} で作り直す）"
                ) from None
        return obj

    def row(self, rel: str, **match) -> dict:
        rows = [
            r for r in self.load(rel) if all(r.get(k) == v for k, v in match.items())
        ]
        if len(rows) != 1:
            cond = ", ".join(f"{k}={v}" for k, v in match.items())
            raise ReportInputError(
                f"{rel} に {cond} の行が {len(rows)} 行ある（1行のはず）"
            )
        return rows[0]

    def rows(self, rel: str, **match) -> list[dict]:
        return [
            r for r in self.load(rel) if all(r.get(k) == v for k, v in match.items())
        ]


def num(x) -> float:
    if x is None or x == "":
        raise ReportInputError("必要な値が空欄である")
    return float(x)


# ---------------------------------------------------------------- 書式


def _minus(s: str) -> str:
    return s.replace("-", "−")


def f2(x) -> str:
    return _minus(f"{num(x):.2f}")


def f3(x) -> str:
    return _minus(f"{num(x):.3f}")


def fint(x) -> str:
    return f"{int(num(x)):,}"


def pct(x, digits: int = 0) -> str:
    return f"{100 * num(x):.{digits}f}%"


def fp(p) -> str:
    """p 値。0.001 未満はそう書く。"""
    p = num(p)
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def fp4(p) -> str:
    """5% の境目に近い p 値は4桁で書く。"""
    p = num(p)
    return "p < 0.001" if p < 0.001 else f"p = {p:.4f}"


def rng(lo: str, hi: str) -> str:
    return f"{lo}〜{hi}"


def topic_names(inp: Inputs) -> dict[str, str]:
    topics = inp.load("config/topics.yaml")
    return {t["id"]: t["name"] for t in topics if t.get("status") == "approved"}


def join_names(names: list[str]) -> str:
    return "、".join(names)


# ---------------------------------------------------------------- 値を作る


def build_context(inp: Inputs) -> tuple[dict[str, object], dict[str, object]]:
    """雛形に埋める文字列（ctx）と、判断の照合に使う生の値（raw）を返す。"""
    ctx: dict[str, object] = {}
    raw: dict[str, object] = {}
    N = topic_names(inp)
    order = [t["id"] for t in inp.load("config/topics.yaml")]

    M, MS = "reports/main/estimates.csv", "reports/main/summary.json"
    R1, R1G = "reports/rq1/summary.json", "reports/rq1/granger.csv"
    RB, RBS = "reports/robustness/summary.json", "reports/robustness/specs.csv"
    CS = "reports/cases/summary.json"
    V = "reports/validity/summary.json"
    VD = "reports/validity/diet_metrics.csv"
    VR = "reports/validity/revised_metrics.csv"
    PN = "data/frozen/panel_v1.json"
    SH = "config/shocks.yaml"

    # 期間とパネル
    ctx["period_first"] = inp.get(PN, "period", "first_week")
    ctx["period_last"] = inp.get(PN, "period", "last_week")
    ctx["period_last_day"] = inp.get(PN, "period", "last_day")
    ctx["period_first_year"] = str(ctx["period_first"])[:4]
    ctx["n_weeks"] = fint(inp.get(PN, "period", "n_weeks"))
    ctx["panel_built"] = inp.get(PN, "built_on")
    panel_rows = {p["file"]: p["rows"] for p in inp.get(MS, "panel")}
    if "panel_v1.parquet" not in panel_rows:
        raise ReportInputError(f"{MS} の panel に panel_v1.parquet がない")
    ctx["panel_rows"] = fint(panel_rows["panel_v1.parquet"])
    n_main = int(inp.get(MS, "n_topics", "main52"))
    n_all = int(inp.get(MS, "n_topics", "all55"))
    if n_main != int(inp.get(PN, "n_topics_main_analysis")):
        raise ReportInputError("主分析の論点の数が main と panel で食い違う")
    ctx["n_main"], ctx["n_all"] = str(n_main), str(n_all)
    excluded = inp.get(V, "excluded_from_main")
    excl_ids = [t for t in order if t in excluded]
    ctx["n_excluded"] = str(len(excl_ids))
    ctx["excluded_names"] = join_names([N[t] for t in excl_ids])
    ctx["threshold"] = f"{num(inp.get(SH, 'main', 'threshold')):g}"
    ctx["baseline"] = str(inp.get(SH, "main", "baseline_weeks"))
    ctx["fulltext_first"] = inp.get(RB, "info", "fulltext_first_week")
    ctx["n_shocks_all"] = fint(
        inp.get(V, "leave_one_article_out", "n_shocks_recomputed")
    )

    # 主分析の設定
    win = inp.get(MS, "settings", "window")
    ref = int(inp.get(MS, "settings", "reference"))
    hs = inp.get(MS, "settings", "summary_horizons")
    pre = inp.get(MS, "settings", "pretrend_horizons")
    alpha = num(inp.get(MS, "settings", "alpha"))
    raw["alpha"] = alpha
    ctx["win_pre"], ctx["win_post"] = str(-int(win[0])), str(int(win[1]))
    ctx["win_len"] = str(int(win[1]) - int(win[0]) + 1)
    ctx["ref_label"] = f"{-ref}週前"
    ctx["h_range"] = f"{min(hs)}〜{max(hs)}"
    ctx["pre_range"] = f"{-min(pre)}週前から{-max(pre)}週前"
    ctx["boot_reps"] = fint(inp.get(MS, "settings", "boot_reps"))
    ctx["boot_seed"] = str(inp.get(MS, "settings", "boot_seed"))
    ctx["ci_level"] = f"{100 * (1 - alpha):g}"
    ctx["alpha_pct"] = f"{100 * alpha:g}%"

    def est(name, model="linear"):
        return inp.row(M, estimation=name, model=model)

    def lin(prefix, name):
        r = est(name)
        ctx[f"{prefix}_n"] = fint(r["n_events"])
        ctx[f"{prefix}_sum"] = f2(r["summary"])
        ctx[f"{prefix}_ci"] = rng(f2(r["boot_ci_lo"]), f2(r["boot_ci_hi"]))
        ctx[f"{prefix}_pre_p"] = fp(r["pretrend_p"])
        raw[prefix] = r
        return r

    # 段階B
    ml = lin("b", "main52")
    ctx["b_ref"] = f2(ml["treated_mean_at_ref"])
    ctx["b_rel"] = f"{100 * num(ml['summary']) / num(ml['treated_mean_at_ref']):.0f}%"
    mp = est("main52", "poisson")
    ctx["pois_sum"] = f3(mp["summary"])
    ctx["pois_ci"] = rng(f3(mp["crve_ci_lo"]), f3(mp["crve_ci_hi"]))
    ctx["pois_pre_p"] = fp(mp["pretrend_p"])
    ctx["pois_pct"] = f"{100 * (math.exp(num(mp['summary'])) - 1):.0f}%"
    raw["pois"] = mp
    raw["stage_b"] = inp.get(MS, "stage_b")
    raw["same_direction"] = inp.get(MS, "linear_poisson_same_direction")
    lin("in", "in_session")
    out = lin("out", "out_of_session")
    ctx["out_ref_rows"] = fint(out["n_treated_ref_rows"])
    lin("x1", "excl_diet_first")
    lin("a55", "all55")
    ww = inp.get(MS, "within_week")
    ctx["ww_first"] = fint(ww["n_diet_first"])
    ctx["ww_diet_def"] = fint(ww["n_diet_day_defined"])

    # 段階C
    c = lin("c", "outside_politics")
    ctx["c_topics"] = fint(c["n_treated_topics"])
    sc = inp.get(MS, "stage_c")
    raw["stage_c"] = sc
    ctx["c_hi"] = f2(sc["ruled_out_above"])
    ctx["c_lo"] = f2(sc["ruled_out_below"])
    cp = est("outside_politics", "poisson")
    ctx["cp_sum"] = f2(cp["summary"])
    ctx["cp_pre_p"] = fp(cp["pretrend_p"])
    raw["cp"] = cp
    ctx["top_in"] = fint(est("top30")["n_events"])
    ctx["n_top"] = fint(inp.get(V, "shock_triggers", "n"))
    ctx["n_explained"] = fint(inp.get(V, "shock_triggers", "n_explained"))

    # 逆方向
    r4 = est("rq4_diet_to_attention")
    raw["r4"] = r4
    ctx["r4_n"] = fint(r4["n_events"])
    ctx["r4_sum"] = f3(r4["summary"])
    ctx["r4_ci"] = rng(f3(r4["boot_ci_lo"]), f3(r4["boot_ci_hi"]))
    ctx["r4_pre_p"] = fp(r4["pretrend_p"])
    q4 = inp.get(MS, "rq4")
    ctx["r4_mad0"] = pct(
        num(q4["n_mad_zero_weeks_main52"]) / num(q4["n_eligible_weeks_main52"])
    )

    # 段階A
    sa = inp.get(R1, "stage_a")
    raw["stage_a"] = sa
    cl = inp.get(R1, "crosscorr", "main52", "classes")
    ctx["a_thr"] = fint(sa["majority_threshold"])
    ctx["a_leads"] = fint(cl["attention_leads"])
    ctx["a_same"] = fint(cl["same_week"])
    ctx["a_diet"] = fint(cl["diet_leads"])
    ctx["a_nopeak"] = fint(cl["no_peak"])
    g = {
        (f, d): inp.row(R1G, sample="main52", freq=f, direction=d)
        for f in ("weekly", "daily")
        for d in ("attention_to_diet", "diet_to_attention")
    }
    raw["granger"] = {k: num(v["p_value"]) for k, v in g.items()}
    ctx["lag_w"] = str(g["weekly", "attention_to_diet"]["lags"])
    ctx["lag_d"] = str(g["daily", "attention_to_diet"]["lags"])
    ctx["gw_ad"] = fp(g["weekly", "attention_to_diet"]["p_value"])
    ctx["gd_ad"] = fp(g["daily", "attention_to_diet"]["p_value"])
    ctx["gw_da"] = fp(g["weekly", "diet_to_attention"]["p_value"])
    ctx["gd_da"] = fp(g["daily", "diet_to_attention"]["p_value"])
    sv = inp.get(R1, "survival", "main52")
    h_last = str(max(int(k) for k in sv["shock"]["survival_calendar"]))
    ctx["surv_h"] = h_last
    ctx["surv_shock"] = f2(sv["shock"]["survival_calendar"][h_last])
    ctx["surv_comp"] = f2(sv["comparison"]["survival_calendar"][h_last])

    # 事例
    cases = inp.get(CS, "cases")
    raw["cases"] = cases
    ctx["n_cases"] = fint(len(cases))
    for i, cs in enumerate(cases[:2], start=1):
        k = f"case{i}"
        ctx[f"{k}_name"] = N[cs["topic_id"]]
        ctx[f"{k}_week"] = cs["week_start"]
        ctx[f"{k}_event"] = cs["event"]
        ctx[f"{k}_gap"] = f2(cs["gap_1_4"])
        ctx[f"{k}_units"] = fint(int(cs["n_placebos"]) + 1)
        ctx[f"{k}_rank"] = fint(cs["rank_ratio"])
        ctx[f"{k}_p"] = fp(cs["p_ratio"])
        ctx[f"{k}_fit"] = f2(num(cs["pre_rmspe"]) / num(cs["pre_sd"]))

    # 頑健性
    ca = inp.get(RB, "curve_all")
    cn = inp.get(RB, "curve_without_loo")
    clo = inp.get(RB, "curve_loo")
    raw["curve_all"] = ca
    ctx["rb_n"] = fint(ca["n_estimated"])
    ctx["rb_ex"] = fint(ca["n_ci_excludes_zero"])
    ctx["rb_ex_pct"] = pct(ca["share_ci_excludes_zero"])
    ctx["rb_loo_n"] = fint(clo["n_estimated"])
    ctx["rb_nl_n"] = fint(cn["n_estimated"])
    ctx["rb_nl_ex"] = fint(cn["n_ci_excludes_zero"])
    ctx["rb_nl_ex_pct"] = pct(cn["share_ci_excludes_zero"])
    ctx["rb_changed_n"] = fint(len(ca["changed"]))
    ctx["sign_target"] = pct(inp.get(RB, "settings", "sign_share_target"))
    lr = inp.get(RB, "loo_range")
    ctx["loo_lo"], ctx["loo_hi"] = f2(lr[0]), f2(lr[1])

    def spec(prefix, name):
        r = inp.row(RBS, name=name)
        ctx[f"{prefix}_sum"] = f2(r["summary"])
        ctx[f"{prefix}_ci"] = rng(f2(r["ci_lo"]), f2(r["ci_hi"]))
        ctx[f"{prefix}_n"] = fint(r["n_events"])
        ctx[f"{prefix}_topics"] = fint(r["n_treated_topics"])
        raw[f"spec_{name}"] = r
        return r

    spec("tra", "trends_a")
    trc = spec("trc", "trends_c")
    ctx["trc_pre_p"] = fp(trc["pretrend_p"])
    spec("trbl", "trends_b_level")
    spec("trbd", "trends_b_dev")
    spec("chars", "chars")
    spec("emb", "embedding")
    spec("yft", "y_fulltext_period")
    ctx["ft_n"] = ctx["chars_n"]
    fa = spec("fa", "first_article")
    ctx["fa_pre_p"] = fp4(fa["pretrend_p"])
    spec("mw", "meeting_weeks")
    spec("x2020", "excl_2020")
    spec("xsf", "excl_same_field")
    for name in ("excl_diet_first", "main"):
        raw[f"spec_{name}"] = inp.row(RBS, name=name)
    raw["trends"] = inp.get(RB, "trends")
    pt = inp.get(RB, "placebo", "topic")
    pm = inp.get(RB, "placebo", "time")
    raw["placebo"] = (pt, pm)
    ctx["plc_n"] = fint(pt["n"])
    ctx["plc_t_med"] = f2(pt["q50"])
    ctx["plc_m_med"] = f2(pm["q50"])
    ctx["plc_t_abs"] = pct(pt["share_abs_ge_main"], 1)
    ctx["plc_m_abs"] = pct(pm["share_abs_ge_main"], 1)

    # 測定の妥当性
    def dm(labeler, crit, topic="all"):
        return inp.row(VD, labeler=labeler, criterion=crit, topic_id=topic)

    def topics_of(labeler, crit):
        return [
            r
            for r in inp.rows(VD, labeler=labeler, criterion=crit)
            if r["topic_id"] != "all"
        ]

    n_val = len(topics_of("a", "21"))
    ctx["n_val"] = str(n_val)
    ctx["n_unval"] = str(n_all - n_val)
    ctx["target_prec"] = f"{PRECISION_TARGET:.2f}"
    ctx["target_rec"] = f"{RECALL_TARGET:.2f}"
    ctx["link_target"] = f"{TRENDS_CORR_TARGET:g}"
    labels = inp.get(V, "labels", "a")
    ctx["n_sample_main"] = fint(labels["round1_main"])
    ctx["n_sample_reserve"] = fint(labels["round1_reserve"])
    for crit, k in (("21", "a21"), ("2", "a2")):
        r = dm("a", crit)
        ctx[f"{k}_pos"] = f"{fint(r['n_match_positive'])} / {fint(r['n_match'])}"
        ctx[f"{k}_prec"] = f2(r["precision"])
        ctx[f"{k}_ci"] = rng(f2(r["precision_lo"]), f2(r["precision_hi"]))
        ctx[f"{k}_rec"] = f2(r["recall_w"])
        both = sum(
            x["meets_precision"] == "True" and x["meets_recall"] == "True"
            for x in topics_of("a", crit)
        )
        ctx[f"{k}_both"] = f"{both} / {n_val}"
    per_topic = {x["n_match"] for x in topics_of("a", "21")}
    if len(per_topic) != 1:
        raise ReportInputError(f"{VD} の論点ごとの一致の件数がそろっていない")
    ctx["n_per_topic_match"] = per_topic.pop()
    failed = [
        x["topic_id"]
        for x in topics_of("a", "21")
        if not (x["meets_precision"] == "True" and x["meets_recall"] == "True")
    ]
    ctx["n_fail21"] = str(len(failed))
    reserve = inp.rows(VR, sample_set="reserve")
    revised = [r["topic_id"] for r in reserve]
    dropped = [t for t in failed if t not in revised]
    ctx["revised_names"] = join_names([N[t] for t in order if t in revised])
    ctx["birthrate_name"] = join_names([N[t] for t in order if t in dropped])
    rfail = [r for r in reserve if r["keep_by_rule"] != "True"]
    rfail.sort(key=lambda r: order.index(r["topic_id"]))
    ctx["reserve_fail_names"] = join_names([N[r["topic_id"]] for r in rfail])
    ctx["n_reserve_fail"] = str(len(rfail))
    raw["reserve_fail"] = rfail
    if rfail:
        sizes = {(r["n_match"], r["n_match_positive"]) for r in rfail}
        cis = {(r["precision_lo"], r["precision_hi"]) for r in rfail}
        if len(sizes) != 1 or len(cis) != 1:
            raise ReportClaimError(
                "予備で外れた論点の件数がそろっていない。雛形の文を書き直す"
            )
        nm, npos = sizes.pop()
        lo, hi = cis.pop()
        ctx["reserve_fail_match"] = nm
        ctx["reserve_fail_neg"] = str(int(nm) - int(npos))
        ctx["reserve_fail_ci"] = rng(f2(lo), f2(hi))
    ag = inp.get(V, "agreement_ab")
    ctx["kappa3"] = f2(ag["kappa_3"])
    ctx["kappa21"] = f2(ag["kappa_21_vs_0"])
    b21 = dm("b", "21")
    ctx["b21_prec"] = f2(b21["precision"])
    ctx["b21_rec"] = f2(b21["recall_w"])

    ai = inp.get(V, "ai_false_match")
    ctx["ai_name"] = N["ai"]
    ctx["ai_first"], ctx["ai_last"] = ai["first"], ai["last"]
    ctx["ai_n"] = fint(ai["n_match"])
    ctx["ai_false"] = fint(ai["n_false"])
    ctx["ai_share"] = pct(ai["share_false"], 1)
    years = sorted(
        inp.load("reports/validity/ai_false_match_by_year.csv"),
        key=lambda r: int(r["year"]),
    )
    if not years:
        raise ReportInputError("ai_false_match_by_year.csv に行がない")
    ctx["ai_y0"] = years[0]["year"]
    ctx["ai_y0_share"] = pct(years[0]["share_false"])
    # 割合が最後まで2%未満に下がった年から後を「以降」としてまとめる。
    recent_from = None
    for r in years:
        if num(r["share_false"]) < 0.02:
            recent_from = recent_from or r["year"]
        else:
            recent_from = None
    if recent_from is None:
        raise ReportClaimError(
            "人工知能の誤った一致の割合が近年も下がっていない。雛形の文を書き直す"
        )
    ctx["ai_recent_from"] = recent_from
    ctx["ai_recent_max"] = pct(
        max(num(r["share_false"]) for r in years if r["year"] >= recent_from), 1
    )

    pairs = inp.row(
        "reports/validity/topic_pair_correlation_summary.csv",
        pairs="different_field",
        kind="diff",
    )
    ctx["pair_diff_med"] = f2(pairs["median"])
    loo = inp.get(V, "leave_one_article_out")
    ctx["loo_n"] = fint(loo["n_drops_share_lt_0_5"])
    ctx["loo_j"] = f2(loo["jaccard_share_lt_0_5"]["median"])
    ctx["loo_r"] = f2(loo["retained_share_lt_0_5"]["median"])
    tc = inp.get(V, "trends_correlation")
    ctx["tr_dev_med"] = f2(tc["dev"]["corr"]["median"])
    ctx["tr_dev_below"] = fint(tc["dev"]["n_below_target"])
    ctx["tr_lev_med"] = f2(tc["level"]["corr"]["median"])
    ctx["tr_lev_below"] = fint(tc["level"]["n_below_target"])
    tk = inp.get(V, "trends_trend_checks")
    ctx["edge_weeks"] = fint(tk["edge_weeks"])
    ctx["a_down"] = fint(tk["n_a_down"])
    ctx["g_up"] = fint(tk["n_g_up"])
    if int(tk["n_topics_compared"]) != n_all:
        raise ReportClaimError("Trends の傾向を比べた論点の数が全論点と違う")
    raw["trend_checks"] = tk

    st = inp.get(V, "stability_a")
    raw["stability"] = st
    ctx["stability_done"] = st.get("status") != "no_round2"
    ctx["stab_planned"] = fint(st["n_planned"])
    if ctx["stability_done"]:
        for key in ("n_round2", "kappa_3", "kappa_21_vs_0"):
            if key not in st:
                raise ReportInputError(f"{V} の stability_a に {key} がない")
        ctx["stab_n"] = fint(st["n_round2"])
        ctx["stab_k3"] = f2(st["kappa_3"])
        ctx["stab_k21"] = f2(st["kappa_21_vs_0"])
    raw["automated"] = inp.get(V, "automated_traffic", "status")
    return ctx, raw


# ---------------------------------------------------------------- 文の前提


def ci_has_zero(lo, hi) -> bool:
    return num(lo) <= 0 <= num(hi)


def check_claims(raw: dict) -> None:
    """雛形の文が前提にしている判断を、出力と照らし合わせる。"""
    alpha = raw["alpha"]
    bad: list[str] = []

    def need(cond: bool, text: str) -> None:
        if not cond:
            bad.append(text)

    sa = raw["stage_a"]
    need(not sa["stage_a_met"], "段階Aを満たさなかった")
    need(not sa["majority"], "相互相関で注目が先行する論点が過半に届かなかった")
    gr = raw["granger"]
    need(gr["weekly", "attention_to_diet"] < alpha, "注目→国会が週次で有意")
    need(gr["daily", "attention_to_diet"] < alpha, "注目→国会が日次で有意")
    need(gr["weekly", "diet_to_attention"] < alpha, "国会→注目が週次で有意")
    need(gr["daily", "diet_to_attention"] >= alpha, "国会→注目が日次で有意でない")

    need(raw["stage_b"]["verdict"] == "supported", "段階Bを満たした")
    need(num(raw["b"]["summary"]) > 0, "主仕様の要約値が正")
    need(raw["same_direction"] is True, "線形とポアソンが同じ向き")
    need(
        not ci_has_zero(raw["in"]["boot_ci_lo"], raw["in"]["boot_ci_hi"]),
        "会期中のショックの区間がゼロを含まない",
    )
    need(
        ci_has_zero(raw["out"]["boot_ci_lo"], raw["out"]["boot_ci_hi"])
        and num(raw["out"]["summary"]) > num(raw["in"]["summary"]),
        "閉会中のショックは点推定が大きく、区間がゼロを含む",
    )
    need(
        raw["spec_excl_diet_first"]["verdict"] == "supported",
        "国会が先だったショックを除いても段階Bの条件を満たす",
    )
    need(raw["stage_c"]["verdict"] == "cannot_judge", "段階Cは判断できない")
    need(num(raw["cp"]["pretrend_p"]) < alpha, "段階Cのポアソンは事前の傾向が棄却")
    need(num(raw["r4"]["pretrend_p"]) < alpha, "逆方向は事前の傾向が棄却")

    for cs in raw["cases"]:
        need(num(cs["p_ratio"]) >= alpha, f"事例{cs['case']}で増加を確認できない")
        need(not cs["bad_fit"], f"事例{cs['case']}は当てはまりの基準を満たした")
    need(len(raw["cases"]) == 2, "事例は二件")

    ca = raw["curve_all"]
    need(num(ca["share_same_sign"]) == 1.0, "符号は全仕様で同じ")
    need(not ca["depends_on_spec"], "結果は仕様に左右されるには当たらない")
    weak = {"chars", "embedding", "first_article", "trends_a", "trends_c"}
    weak.add("trends_b_level")
    need(set(ca["changed"]) == weak, "判定が変わった仕様は本文に並べた六つ")
    for name in ("trends_a", "trends_c", "trends_b_level", "chars", "embedding"):
        r = raw[f"spec_{name}"]
        need(ci_has_zero(r["ci_lo"], r["ci_hi"]), f"{name} の区間がゼロを含む")
    need(
        ci_has_zero(
            raw["spec_y_fulltext_period"]["ci_lo"],
            raw["spec_y_fulltext_period"]["ci_hi"],
        ),
        "本文のある期間に限った Y の区間がゼロを含む",
    )
    need(
        raw["spec_trends_b_dev"]["verdict"] == "supported",
        "ずれの相関で連動する論点の版は段階Bの条件を満たす",
    )
    need(
        raw["spec_first_article"]["verdict"] == "pretrend_rejected",
        "先頭の記事名だけの版は事前の傾向が棄却",
    )
    need(
        all(t["verdict"] == "consistent" for t in raw["trends"].values()),
        "Trends の版は7節の規則ですべて一致",
    )
    need(
        num(raw["spec_trends_a"]["summary"]) < num(raw["b"]["summary"])
        and num(raw["spec_trends_c"]["summary"]) < num(raw["b"]["summary"]),
        "Trends の版 (a) (c) は主仕様より小さい",
    )
    pt, pm = raw["placebo"]
    need(
        num(pt["share_ge_main"]) == 0 and num(pm["share_ge_main"]) == 0,
        "偽の割り当てで主仕様以上になった回はない",
    )
    tk = raw["trend_checks"]
    need(
        2 * int(tk["n_a_down"]) > int(tk["n_topics_compared"]),
        "A は多くの論点で下がった",
    )
    need(raw["automated"] == "not_checked", "自動アクセスの比率は確かめていない")

    if bad:
        raise ReportClaimError(
            "雛形の文の前提が出力と合わない。雛形を書き直す。\n"
            + "\n".join(f"- {b}" for b in bad)
        )


# ---------------------------------------------------------------- 雛形


_COMMENT = re.compile(r"\{#.*?#\}", re.S)
_VAR = re.compile(r"\{\{\s*([A-Za-z0-9_]+)\s*\}\}")
_IF = re.compile(r"^\{%\s*if\s+([A-Za-z0-9_]+)\s*%\}$")
_ELSE = re.compile(r"^\{%\s*else\s*%\}$")
_ENDIF = re.compile(r"^\{%\s*endif\s*%\}$")


def render(template: str, ctx: dict[str, object]) -> str:
    """雛形に値を埋める。入れ子の if は使わない。"""
    template = template.replace("\r\n", "\n")
    lines: list[str] = []
    for line in template.split("\n"):
        stripped = _COMMENT.sub("", line)
        if stripped.strip() == "" and line.strip() != "":
            continue  # 注釈だけの行
        lines.append(stripped)

    kept: list[str] = []
    state = None  # None: 外、"take": 選んだ側、"skip": 選ばなかった側
    for i, line in enumerate(lines, start=1):
        s = line.strip()
        if m := _IF.match(s):
            if state is not None:
                raise ValueError(f"雛形の {i} 行目: if の入れ子は使えない")
            key = m.group(1)
            if key not in ctx:
                raise ReportInputError(f"雛形の if の名前 {key} の値がない")
            state = "take" if ctx[key] else "skip"
            continue
        if _ELSE.match(s):
            if state is None:
                raise ValueError(f"雛形の {i} 行目: if のない else")
            state = "skip" if state == "take" else "take"
            continue
        if _ENDIF.match(s):
            if state is None:
                raise ValueError(f"雛形の {i} 行目: if のない endif")
            state = None
            continue
        if state != "skip":
            kept.append(line)
    if state is not None:
        raise ValueError("雛形の if が閉じていない")

    text = "\n".join(kept)

    def sub(m: re.Match) -> str:
        key = m.group(1)
        if key not in ctx:
            raise ReportInputError(f"雛形の {{{{{key}}}}} の値がない")
        value = ctx[key]
        if isinstance(value, bool):
            raise ReportInputError(
                f"雛形の {{{{{key}}}}} は真偽の値で、文に埋められない"
            )
        return str(value)

    text = _VAR.sub(sub, text)
    if "{{" in text or "{%" in text:
        raise ValueError("雛形に置き換えられなかった記号が残っている")
    return text.rstrip("\n") + "\n"


_IMAGE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")


def check_images(text: str, out_dir: Path) -> None:
    missing = [p for p in _IMAGE.findall(text) if not (out_dir / p).is_file()]
    if missing:
        raise ReportInputError("報告が参照する図がない: " + "、".join(missing))


def build(root: Path = ROOT, template: Path = TEMPLATE) -> str:
    """報告の本文を作って返す。書き出しはしない。"""
    inp = Inputs(root)
    ctx, raw = build_context(inp)
    check_claims(raw)
    text = render(template.read_text(encoding="utf-8"), ctx)
    check_images(text, (root / OUT_REL).parent)
    return text


def write(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m kokkai_agenda.report")
    p.add_argument("--root", type=Path, default=ROOT, help="リポジトリのフォルダ")
    p.add_argument("--template", type=Path, default=TEMPLATE)
    p.add_argument("--out", type=Path, default=None, help="既定は reports/report.md")
    p.add_argument(
        "--check",
        action="store_true",
        help="書き出さずに、作り直した結果がファイルと同じかを確かめる",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    out = args.out or args.root / OUT_REL
    try:
        text = build(args.root, args.template)
    except (ReportInputError, ReportClaimError) as e:
        print(e, file=sys.stderr)
        return 2
    if args.check:
        current = out.read_bytes().replace(b"\r\n", b"\n") if out.is_file() else b""
        if current != text.encode("utf-8"):
            print(f"{out} は出力と合っていない", file=sys.stderr)
            return 1
        print(f"{out} は出力と合っている")
        return 0
    write(text, out)
    print(f"{out} を書いた（{len(text):,} 字）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
