"""測定の妥当性の集計（docs/design.md 6章、reports/analysis_plan.md 7・8・11節）。

    python -m kokkai_agenda.validity --data-dir data --out-dir reports/validity

出力は集計値だけの CSV と summary.json で、reports/validity.qmd がこれを読む。
会議録の本文、鍵の表の行は書き出さない。

国会側（6.1節）は、検証標本の判定（annotation/labels_*.csv）と鍵の表
（data/interim/annotation/sample_key.parquet）から、適合率、抽出確率の逆数で
重みづけした再現率、判定の一致度を出す。直したキーワードの評価は予備の100件で行い、
キーワードの一致は config/topics.yaml を diet_index.topic_match で当てて決める。
閲覧数（6.2節）は、注目の表、閲覧数の表、きっかけの分類の表から、手元のデータで
できる確認だけを行う。新しい取得はしない。

Trends との相関（分析計画7節）は、11節（2026-11-15）で決めた
G = log(100 × x ÷ max(x) + 1) を使う。max は論点ごとの分析期間の最大である。
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import yaml

from kokkai_agenda import attention as at
from kokkai_agenda import diet_index as di
from kokkai_agenda import trends_chain as tc
from kokkai_agenda import wikimedia

DEFAULT_DATA = Path(os.environ.get("KA_DATA_DIR", "data"))
DEFAULT_OUT = Path("reports/validity")
DEFAULT_TOPICS = Path("config/topics.yaml")
DEFAULT_SHOCKS = Path("config/shocks.yaml")
DEFAULT_LABELS_DIR = Path("annotation")
DEFAULT_TRIGGERS = Path("annotation/shock_triggers.csv")

# 目安（docs/design.md 6.1節、analysis_plan.md 8節）。点推定で判定する。
PRECISION_TARGET = 0.85
RECALL_TARGET = 0.60
# 連動の基準（analysis_plan.md 7節）。
TRENDS_CORR_TARGET = 0.5
# Trends の指数の対数のとり方（analysis_plan.md 11節、2026-11-15）。分析期間の
# 最大をこの値にそろえ、この値を足して対数をとる。
TRENDS_SCALE_MAX = 100.0
TRENDS_LOG_OFFSET = 1.0
Z95 = 1.959963984540054

# 正例とする判定。主な基準は 2と1（analysis_plan.md 11節、2026-11-14）。
CRITERIA = {"21": frozenset({1, 2}), "2": frozenset({2})}
MAIN_CRITERION = "21"

# キーワードを直した4論点（analysis_plan.md 11節、2026-11-14）。
REVISED_TOPICS = ("ai", "nuclear_power", "nk_missiles", "bullying")

# 人工知能の誤った一致（analysis_plan.md 11節、2026-11-15）。
AI_TOPIC = "ai"
AI_STANDALONE = re.compile(r"(?<![A-Za-z])AI(?![A-Za-z])")
AI_JINKOU = "人工知能"
AI_SCAN_FIRST = dt.date(2016, 1, 1)
AI_SCAN_LAST = dt.date(2026, 10, 31)

# 判定の表を作った鍵の表と、判定する人の名前。
KEY_FILE = "annotation/sample_key.parquet"
ITEMS_FILE = "annotation/label_items.parquet"
THRESHOLDS_FILE = "embeddings/embedding_thresholds.parquet"
THRESHOLD_QUANTILE = 0.5
LABELERS = ("a", "b")


# ---------------------------------------------------------------- 統計の部品


def wilson_interval(k: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """二項の割合 k/n のウィルソンの信頼区間。n が0なら None。"""
    if n <= 0:
        return None
    if not 0 <= k <= n:
        raise ValueError("k は0以上 n 以下")
    p = k / n
    z2 = z * z
    den = 1 + z2 / n
    center = (p + z2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> float | None:
    """コーエンのκ（重みなし）。偶然の一致が1のときは定義しない（None）。"""
    if len(a) != len(b):
        raise ValueError("長さが違う")
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    if pe >= 1:
        return None
    return (po - pe) / (1 - pe)


def confusion(
    a: Sequence[Any], b: Sequence[Any], cats: Sequence[Any]
) -> list[list[int]]:
    """行が a、列が b の件数。"""
    idx = {c: i for i, c in enumerate(cats)}
    m = [[0] * len(cats) for _ in cats]
    for x, y in zip(a, b, strict=True):
        m[idx[x]][idx[y]] += 1
    return m


def weighted_recall(
    positive: Sequence[bool], predicted: Sequence[bool], weight: Sequence[float]
) -> float | None:
    """Σ w（正例かつ一致）÷ Σ w（正例）。正例がなければ None。"""
    num = den = 0.0
    for p, q, w in zip(positive, predicted, weight, strict=True):
        if p:
            den += w
            if q:
                num += w
    return num / den if den > 0 else None


def weighted_precision(
    positive: Sequence[bool], predicted: Sequence[bool], weight: Sequence[float]
) -> float | None:
    """Σ w（正例かつ一致）÷ Σ w（一致）。一致がなければ None。"""
    num = den = 0.0
    for p, q, w in zip(positive, predicted, weight, strict=True):
        if q:
            den += w
            if p:
                num += w
    return num / den if den > 0 else None


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    """ピアソンの相関。2点未満、またはどちらかが一定なら None。"""
    if len(x) != len(y):
        raise ValueError("長さが違う")
    if len(x) < 2:
        return None
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    xa = xa - xa.mean()
    ya = ya - ya.mean()
    sx = math.sqrt(float((xa * xa).sum()))
    sy = math.sqrt(float((ya * ya).sum()))
    if sx == 0 or sy == 0:
        return None
    return float((xa * ya).sum()) / (sx * sy)


def quantiles(xs: Sequence[float]) -> dict[str, float | None]:
    """最小、25%、中央、75%、最大（statistics.quantiles の inclusive）。"""
    if not xs:
        return {k: None for k in ("min", "q25", "median", "q75", "max")}
    s = sorted(xs)
    if len(s) == 1:
        q = [s[0]] * 3
    else:
        q = statistics.quantiles(s, n=4, method="inclusive")
    return {"min": s[0], "q25": q[0], "median": q[1], "q75": q[2], "max": s[-1]}


# ---------------------------------------------------------------- 判定の読み込み


def read_labels(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """判定の CSV を {(item_id, 回): {'label': int, 'unsure': bool}} にする。

    先頭に BOM があっても読む。ファイルがなければ空。
    """
    path = Path(path)
    if not path.is_file():
        return {}
    out: dict[tuple[str, int], dict[str, Any]] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["item_id"], int(r["round"]))
            if key in out:
                raise ValueError(f"{path.name}: {key} が重複している")
            label = int(r["label"])
            if label not in (0, 1, 2):
                raise ValueError(f"{path.name}: 判定の値が 0/1/2 でない: {key}")
            out[key] = {"label": label, "unsure": r.get("unsure") == "1"}
    return out


@dataclass(frozen=True)
class Item:
    """検証標本の1項目（発言×論点）。本文は持たない。"""

    item_id: str
    topic_id: str
    stratum: str
    sample_set: str
    weight: float  # 抽出確率の逆数
    keyword_match: bool  # 直す前のキーワード（鍵の表の値）
    similarity: float | None
    in_round2: bool


def read_items(interim_dir: Path) -> list[Item]:
    rows = pq.read_table(Path(interim_dir) / KEY_FILE).to_pylist()
    return [
        Item(
            r["item_id"],
            r["topic_id"],
            r["stratum"],
            r["sample_set"],
            1.0 / r["inclusion_prob"],
            bool(r["keyword_match"]),
            r["similarity"],
            bool(r["in_round2"]),
        )
        for r in rows
    ]


@dataclass(frozen=True)
class TopicInfo:
    topic_id: str
    name: str
    field: str
    validation: bool
    main_analysis: bool


def read_topic_info(path: Path) -> list[TopicInfo]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return [
        TopicInfo(
            t["id"],
            t["name"],
            t["field"],
            bool(t.get("validation")),
            t.get("main_analysis", True) is not False,
        )
        for t in raw
        if t.get("status") == "approved"
    ]


# ---------------------------------------------------------------- 国会側の指標


def metric_row(
    items: Sequence[Item],
    labels: Mapping[str, int],
    positive: frozenset[int],
    predicted: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """1つの論点（または全論点）の適合率と重みつき再現率。

    predicted がなければ鍵の表の keyword_match を使う。適合率は一致した項目の
    件数（重みなし）から出す。本標本では一致した項目は層Aにあたる。再現率は
    抽出確率の逆数で重みづけする。判定のない項目は落とす。
    """
    sel = [it for it in items if it.item_id in labels]
    pred = [
        predicted[it.item_id] if predicted is not None else it.keyword_match
        for it in sel
    ]
    pos = [labels[it.item_id] in positive for it in sel]
    w = [it.weight for it in sel]
    n_match = sum(pred)
    k_match = sum(p and q for p, q in zip(pos, pred, strict=True))
    ci = wilson_interval(k_match, n_match)
    recall = weighted_recall(pos, pred, w)
    out: dict[str, Any] = {
        "n_items": len(sel),
        "n_match": n_match,
        "n_match_positive": k_match,
        "precision": k_match / n_match if n_match else None,
        "precision_lo": ci[0] if ci else None,
        "precision_hi": ci[1] if ci else None,
        # 一致した項目が複数の層にまたがるとき（直したキーワード）は、件数の比と
        # 重みつきの比が違う。直す前のキーワードでは一致は層Aだけなので同じ値になる。
        "precision_w": weighted_precision(pos, pred, w),
        "recall_w": recall,
    }
    # 層ごとの正例の件数と重み。層Cの重みの大きさを示すため。
    den = sum(wi for wi, p in zip(w, pos, strict=True) if p)
    num = sum(wi for wi, p, q in zip(w, pos, pred, strict=True) if p and q)
    for s in ("A", "B", "C"):
        ss = [i for i, it in enumerate(sel) if it.stratum == s]
        out[f"n_{s}"] = len(ss)
        out[f"pos_{s}"] = sum(pos[i] for i in ss)
        ws = sorted({round(sel[i].weight, 6) for i in ss})
        out[f"weight_{s}"] = ws[0] if len(ws) == 1 else None
    # 層Cの負例が1件だけ正例だった場合の再現率（1件で動く幅）。
    cw = [it.weight for it in sel if it.stratum == "C"]
    if cw and den + max(cw) > 0:
        out["recall_w_if_one_more_C"] = num / (den + max(cw))
    else:
        out["recall_w_if_one_more_C"] = None
    out["meets_precision"] = (
        None if out["precision"] is None else out["precision"] >= PRECISION_TARGET
    )
    out["meets_recall"] = None if recall is None else recall >= RECALL_TARGET
    return out


def diet_metrics(
    items: Sequence[Item],
    labels_by: Mapping[str, Mapping[str, int]],
    topics: Sequence[TopicInfo],
    sample_set: str = "main",
) -> list[dict[str, Any]]:
    """判定する人×基準×論点（と全論点）の表。"""
    rows = []
    sel = [it for it in items if it.sample_set == sample_set]
    vt = [t for t in topics if t.validation]
    for labeler, labels in labels_by.items():
        if not labels:
            continue
        for crit, positive in CRITERIA.items():
            for t in vt:
                ti = [it for it in sel if it.topic_id == t.topic_id]
                r = metric_row(ti, labels, positive)
                rows.append(
                    {
                        "labeler": labeler,
                        "criterion": crit,
                        "topic_id": t.topic_id,
                        "topic_name": t.name,
                        "main_analysis": t.main_analysis,
                        **r,
                    }
                )
            r = metric_row(sel, labels, positive)
            rows.append(
                {
                    "labeler": labeler,
                    "criterion": crit,
                    "topic_id": "all",
                    "topic_name": "全論点",
                    "main_analysis": None,
                    **r,
                }
            )
    return rows


def round_labels(
    labels: Mapping[tuple[str, int], dict[str, Any]], round_no: int
) -> dict[str, int]:
    return {i: v["label"] for (i, r), v in labels.items() if r == round_no}


def revised_matches(
    texts: Mapping[str, tuple[str, str]], rules: Mapping[str, di.TopicRule]
) -> dict[str, bool]:
    """item_id → 直したあとのキーワードでの一致。texts は item_id → (論点, 本文)。"""
    return {
        iid: di.topic_match(text, rules[topic]) for iid, (topic, text) in texts.items()
    }


def revised_metrics(
    items: Sequence[Item],
    labels: Mapping[str, int],
    new_match: Mapping[str, bool],
    topics: Sequence[TopicInfo],
) -> list[dict[str, Any]]:
    """直した4論点の、予備（評価）と本標本（参考）での値。正例は判定2と1。"""
    names = {t.topic_id: t.name for t in topics}
    rows = []
    for sample_set in ("reserve", "main"):
        for tid in REVISED_TOPICS:
            ti = [
                it for it in items if it.sample_set == sample_set and it.topic_id == tid
            ]
            r = metric_row(ti, labels, CRITERIA[MAIN_CRITERION], new_match)
            r_old = metric_row(ti, labels, CRITERIA[MAIN_CRITERION])
            keep = None
            if sample_set == "reserve":
                keep = bool(r["meets_precision"]) and bool(r["meets_recall"])
            rows.append(
                {
                    "sample_set": sample_set,
                    "topic_id": tid,
                    "topic_name": names[tid],
                    **r,
                    "old_n_match": r_old["n_match"],
                    "old_precision": r_old["precision"],
                    "old_recall_w": r_old["recall_w"],
                    "keep_by_rule": keep,
                }
            )
    return rows


def agreement(
    items: Sequence[Item], a: Mapping[str, int], b: Mapping[str, int]
) -> tuple[dict[str, Any], list[list[int]]]:
    """2組の判定の一致度。両方に判定がある項目だけを使う。"""
    ids = [it.item_id for it in items if it.item_id in a and it.item_id in b]
    xa = [a[i] for i in ids]
    xb = [b[i] for i in ids]

    def collapse(xs: list[int], pos: frozenset[int]) -> list[int]:
        return [int(x in pos) for x in xs]

    out = {
        "n": len(ids),
        "agree_3": (sum(x == y for x, y in zip(xa, xb, strict=True)) / len(ids))
        if ids
        else None,
        "kappa_3": cohen_kappa(xa, xb),
        "kappa_2_vs_rest": cohen_kappa(
            collapse(xa, CRITERIA["2"]), collapse(xb, CRITERIA["2"])
        ),
        "kappa_21_vs_0": cohen_kappa(
            collapse(xa, CRITERIA["21"]), collapse(xb, CRITERIA["21"])
        ),
    }
    return out, confusion(xa, xb, (2, 1, 0))


def stability(
    items: Sequence[Item], labels: Mapping[tuple[str, int], dict[str, Any]]
) -> dict[str, Any]:
    """同じ人の1回目と2回目の一致。2回目がなければ status が no_round2。"""
    r1 = round_labels(labels, 1)
    r2 = round_labels(labels, 2)
    planned = sum(it.in_round2 for it in items)
    if not r2:
        return {"status": "no_round2", "n_planned": planned, "n_round2": 0}
    stray = sorted(set(r2) - {it.item_id for it in items if it.in_round2})
    res, conf = agreement(items, r1, r2)
    return {
        "status": "done" if len(r2) >= planned else "partial",
        "n_planned": planned,
        "n_round2": len(r2),
        "n_not_planned": len(stray),
        **res,
        "confusion": conf,
    }


def embedding_metrics(
    items: Sequence[Item],
    labels: Mapping[str, int],
    thresholds: Mapping[str, float],
    topics: Sequence[TopicInfo],
) -> list[dict[str, Any]]:
    """類似度が閾値以上の発言の、重みつき適合率と再現率（本標本、論点ごと）。"""
    rows = []
    sel = [it for it in items if it.sample_set == "main" and it.item_id in labels]
    for t in [t for t in topics if t.validation]:
        thr = np.float32(thresholds[t.topic_id])
        ti = [it for it in sel if it.topic_id == t.topic_id]
        above = [
            it.similarity is not None and np.float32(it.similarity) >= thr for it in ti
        ]
        w = [it.weight for it in ti]
        row: dict[str, Any] = {
            "topic_id": t.topic_id,
            "topic_name": t.name,
            "threshold": float(thr),
            "n_items": len(ti),
            "n_above": sum(above),
        }
        for crit, positive in CRITERIA.items():
            pos = [labels[it.item_id] in positive for it in ti]
            row[f"precision_w_{crit}"] = weighted_precision(pos, above, w)
            row[f"recall_w_{crit}"] = weighted_recall(pos, above, w)
            b = [p for p, it in zip(pos, ti, strict=True) if it.stratum == "B"]
            row[f"B_positive_{crit}"] = sum(b)
            row["n_B"] = len(b)
            ci = wilson_interval(sum(b), len(b))
            row[f"B_share_{crit}"] = sum(b) / len(b) if b else None
            row[f"B_share_lo_{crit}"] = ci[0] if ci else None
            row[f"B_share_hi_{crit}"] = ci[1] if ci else None
        rows.append(row)
    return rows


# ---------------------------------------------------------------- 人工知能の誤った一致


def has_standalone_ai(text: str) -> bool:
    """前後が英字（A-Z、a-z）でない「AI」を含むか。text は NFKC でそろえたもの。"""
    return AI_STANDALONE.search(text) is not None


def is_ai_false_match(normalized: str, rule: di.TopicRule) -> bool | None:
    """論点に一致しない発言は None。一致した発言のうち、除外語を取り除いた本文に
    単独の「AI」も「人工知能」もなければ True。"""
    stripped = di.strip_excluded(normalized, rule.exclude)
    if not any(k in stripped for k in rule.keywords):
        return None
    return not (has_standalone_ai(stripped) or AI_JINKOU in stripped)


def ai_false_matches(
    texts: Iterable[tuple[str, str]],
    meta: Mapping[str, tuple[dt.date, bool]],
    rule: di.TopicRule,
    first: dt.date = AI_SCAN_FIRST,
    last: dt.date = AI_SCAN_LAST,
) -> dict[int, list[int]]:
    """年 → [一致した発言, うち単独のAIも人工知能も含まない発言]。

    meta は speech_id → (開催日, excluded)。excluded の発言は数えない
    （diet_index.scan_hits と同じ）。
    """
    out: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for sid, text in texts:
        m = meta.get(sid)
        if m is None or m[1] or not first <= m[0] <= last:
            continue
        res = is_ai_false_match(di.normalize(text), rule)
        if res is None:
            continue
        out[m[0].year][0] += 1
        out[m[0].year][1] += int(res)
    return dict(sorted(out.items()))


# ---------------------------------------------------------------- 閲覧数


def shock_trigger_summary(path: Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    cats = Counter(r["category"] for r in rows)
    outside = [
        r for r in rows if r["category"] not in ("国内の政策・政治の動き", "不明")
    ]
    return {
        "n": len(rows),
        "by_category": {c: cats.get(c, 0) for c in CATEGORY_ORDER},
        "n_explained": len(rows) - cats.get("不明", 0),
        "n_outside_politics": len(outside),
        "n_outside_politics_topics": len({r["topic_id"] for r in outside}),
        "n_blank": sum(1 for r in rows if not r["category"].strip()),
    }


CATEGORY_ORDER = (
    "国内の政策・政治の動き",
    "災害・事故",
    "海外の出来事",
    "記念日・定例行事",
    "テレビ・娯楽作品",
    "不明",
)


def shock_weeks(
    tw: at.TopicWeeks, cfg: at.Config, spec: at.Spec | None = None
) -> set[dt.date]:
    """主仕様（または spec）で採用したショックのうち、分析期間に入る週。"""
    spec = spec or cfg.main
    a = [x for x, _ in at.attention_series(tw, spec.log_offset)]
    added = at.added_positions(tw)
    return {
        tw.weeks[t]
        for t, _ in at.detect_shocks(a, added, spec, cfg.robust_scale)
        if cfg.first_week <= tw.weeks[t] <= cfg.last_week
    }


def compare_sets(
    full: set[dt.date], other: set[dt.date], tolerance_weeks: int = 1
) -> dict[str, Any]:
    common = full & other
    union = full | other
    near = sum(
        1
        for w in full
        if any(
            w + dt.timedelta(weeks=d) in other
            for d in range(-tolerance_weeks, tolerance_weeks + 1)
        )
    )
    return {
        "n_full": len(full),
        "n_drop": len(other),
        "n_common": len(common),
        "n_lost": len(full - other),
        "n_new": len(other - full),
        "jaccard": len(common) / len(union) if union else None,
        "retained": len(common) / len(full) if full else None,
        "retained_pm1": near / len(full) if full else None,
    }


def leave_one_article_out(
    topics: Sequence[wikimedia.Topic],
    article_daily: Mapping[str, Mapping[dt.date, int | None]],
    total_daily: Mapping[dt.date, int | None],
    data_range: tuple[dt.date, dt.date],
    cfg: at.Config,
) -> tuple[list[dict[str, Any]], dict[str, set[dt.date]]]:
    """記事名を1本ずつ抜いて、主仕様のショックの集合を作り直して比べる。

    記事名が1本の論点は抜けないので比べない。戻り値の2つめは、全記事名での集合。
    """
    weeks = at.week_grid(cfg.first_week, data_range[1])
    rows = []
    full_sets: dict[str, set[dt.date]] = {}
    for t in topics:
        arts = list(dict.fromkeys(t.articles))
        tw = at.topic_weeks(t.id, arts, article_daily, total_daily, weeks, data_range)
        full = shock_weeks(tw, cfg)
        full_sets[t.id] = full
        if len(arts) < 2:
            continue
        for a in arts:
            rest = [x for x in arts if x != a]
            tw2 = at.topic_weeks(
                t.id, rest, article_daily, total_daily, weeks, data_range
            )
            share = _article_share(tw, a, article_daily, cfg)
            rows.append(
                {
                    "topic_id": t.id,
                    "article": a,
                    "n_articles": len(arts),
                    "views_share": share,
                    **compare_sets(full, shock_weeks(tw2, cfg)),
                }
            )
    return rows, full_sets


def _article_share(
    tw: at.TopicWeeks,
    article: str,
    article_daily: Mapping[str, Mapping[dt.date, int | None]],
    cfg: at.Config,
) -> float | None:
    """分析期間で、論点の合計に入った閲覧数のうち、その記事名の割合。"""
    num = den = 0
    for i, w in enumerate(tw.weeks):
        if not cfg.first_week <= w <= cfg.last_week or tw.views[i] is None:
            continue
        v = at.weekly_sum(article_daily.get(article, {}), w)  # type: ignore[arg-type]
        den += tw.views[i]
        num += v or 0
    return num / den if den else None


def topic_correlations(
    series: Mapping[str, Mapping[dt.date, float]],
    fields: Mapping[str, str],
    min_weeks: int = 52,
) -> list[dict[str, Any]]:
    """論点の組ごとの、注目の週次系列の相関（水準と、前の週との差）。

    両方に値のある週だけを使う。差は連続する2週の両方に値があるときだけ作る。
    """
    ids = sorted(series)
    diffs = {
        t: {
            w: v - s[w - dt.timedelta(weeks=1)]
            for w, v in s.items()
            if (w - dt.timedelta(weeks=1)) in s
        }
        for t, s in series.items()
    }
    rows = []
    for i, x in enumerate(ids):
        for y in ids[i + 1 :]:
            row: dict[str, Any] = {
                "topic_a": x,
                "topic_b": y,
                "same_field": fields[x] == fields[y],
            }
            for kind, src in (("level", series), ("diff", diffs)):
                common = sorted(set(src[x]) & set(src[y]))
                row[f"n_{kind}"] = len(common)
                row[f"corr_{kind}"] = (
                    pearson([src[x][w] for w in common], [src[y][w] for w in common])
                    if len(common) >= min_weeks
                    else None
                )
            rows.append(row)
    return rows


def correlation_summary(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for same in (False, True):
        for kind in ("level", "diff"):
            xs = [
                r[f"corr_{kind}"]
                for r in rows
                if r["same_field"] is same and r[f"corr_{kind}"] is not None
            ]
            out.append(
                {
                    "pairs": "same_field" if same else "different_field",
                    "kind": kind,
                    "n_pairs": len(xs),
                    **quantiles(xs),
                    "n_ge_0_5": sum(x >= 0.5 for x in xs),
                    "n_le_-0_5": sum(x <= -0.5 for x in xs),
                }
            )
    return out


def attention_series_from_table(
    path: Path, cfg: at.Config
) -> dict[str, dict[dt.date, float]]:
    """主仕様の log_offset の A を、分析期間の欠測でない週だけ。"""
    t = pq.read_table(path).to_pylist()
    out: dict[str, dict[dt.date, float]] = defaultdict(dict)
    for r in t:
        if r["log_offset"] != cfg.main.log_offset:
            continue
        if r["attention"] is None or not cfg.first_week <= r["week"] <= cfg.last_week:
            continue
        out[r["topic_id"]][r["week"]] = r["attention"]
    return dict(out)


def trends_status(interim_dir: Path, cfg: at.Config) -> list[dict[str, Any]]:
    """論点ごとの、Trends のつながり方と、分析期間で値のある週の数。"""
    topics = pq.read_table(Path(interim_dir) / tc.TOPICS_FILE).to_pylist()
    weekly = pq.read_table(Path(interim_dir) / tc.WEEKLY_FILE).to_pylist()
    valued: Counter = Counter()
    nonzero: Counter = Counter()
    for r in weekly:
        if r["value"] is None or not cfg.first_week <= r["week"] <= cfg.last_week:
            continue
        valued[r["topic_id"]] += 1
        nonzero[r["topic_id"]] += r["value"] > 0
    return [
        {
            "topic_id": t["topic_id"],
            "term": t["term"],
            "n_attached": t["n_attached"],
            "linked": t["linked"],
            "reason": t["reason"],
            "nonzero_share": t["nonzero_share"],
            "period_weeks_valued": valued[t["topic_id"]],
            "period_weeks_nonzero": nonzero[t["topic_id"]],
        }
        for t in topics
    ]


def trends_log(
    values: Mapping[dt.date, float | None],
) -> dict[dt.date, float] | None:
    """G = log(TRENDS_SCALE_MAX × x ÷ max(x) + TRENDS_LOG_OFFSET)。

    analysis_plan.md 11節（2026-11-15）の定義。values は分析期間の週だけを渡す。
    欠測（None）の週は使わない。値のある週がすべて0（最大が0）か、値のある週が
    なければ None（相関を定義しない）。
    """
    xs = {w: v for w, v in values.items() if v is not None}
    if not xs:
        return None
    top = max(xs.values())
    if top <= 0:
        return None
    return {
        w: math.log(TRENDS_SCALE_MAX * v / top + TRENDS_LOG_OFFSET)
        for w, v in xs.items()
    }


def deviations(
    series: Mapping[dt.date, float], weeks: Sequence[dt.date], baseline_weeks: int
) -> dict[dt.date, float]:
    """週 t の値 − 直前 baseline_weeks 週（t−1〜t−B）の値の中央。

    weeks は分析期間の週を古い順に並べたもの。series に weeks の外の週があっても
    使わない。その週か基準の週のどれかが欠測なら、その週のずれは定義しない。
    """
    out: dict[dt.date, float] = {}
    for i in range(baseline_weeks, len(weeks)):
        x = series.get(weeks[i])
        base = [series.get(w) for w in weeks[i - baseline_weeks : i]]
        if x is None or any(v is None for v in base):
            continue
        out[weeks[i]] = x - statistics.median(base)  # type: ignore[type-var]
    return out


def _corr_on(
    a: Mapping[dt.date, float], b: Mapping[dt.date, float]
) -> tuple[float | None, int]:
    common = sorted(set(a) & set(b))
    return pearson([a[w] for w in common], [b[w] for w in common]), len(common)


def _below(c: float | None) -> bool | None:
    return None if c is None else c < TRENDS_CORR_TARGET


def trends_correlations(
    wiki: Mapping[str, Mapping[dt.date, float]],
    trends_raw: Mapping[str, Mapping[dt.date, float | None]],
    names: Mapping[str, str],
    linked: Mapping[str, bool],
    weeks: Sequence[dt.date],
    baseline_weeks: int,
) -> list[dict[str, Any]]:
    """Wikipedia の A と Trends の G の週次相関（分析計画7節、11節）。

    判定（not_linked）は、直前 baseline_weeks 週の中央からのずれどうしの相関で
    行う。値そのものの相関も並べるが、判定には使わない。wiki と trends_raw は
    分析期間の週だけを持つ。
    """
    rows = []
    for tid in names:
        raw = trends_raw.get(tid, {})
        xs = [v for v in raw.values() if v is not None]
        g = trends_log(raw) or {}
        a = wiki.get(tid, {})
        c_dev, n_dev = (None, 0)
        c_lev, n_lev = (None, 0)
        if g:
            c_dev, n_dev = _corr_on(
                deviations(a, weeks, baseline_weeks),
                deviations(g, weeks, baseline_weeks),
            )
            c_lev, n_lev = _corr_on(a, g)
        rows.append(
            {
                "topic_id": tid,
                "topic_name": names[tid],
                "corr_dev": c_dev,
                "n_weeks_dev": n_dev,
                "below_dev": _below(c_dev),
                "corr_level": c_lev,
                "n_weeks_level": n_lev,
                "below_level": _below(c_lev),
                "not_linked": _below(c_dev),
                "trends_max_raw": max(xs) if xs else None,
                "n_zero_weeks": sum(v == 0 for v in xs),
                "trends_all_windows_linked": linked.get(tid),
            }
        )
    return rows


def _first_diff(
    series: Mapping[dt.date, float], shift: int = 0
) -> dict[dt.date, float]:
    """前週との差。キーは週 + shift 週（shift=1 なら1週あとの週に当てる）。"""
    return {
        w + dt.timedelta(weeks=shift): v - series[w - dt.timedelta(weeks=1)]
        for w, v in series.items()
        if (w - dt.timedelta(weeks=1)) in series
    }


def trends_trend_checks(
    wiki: Mapping[str, Mapping[dt.date, float]],
    trends_raw: Mapping[str, Mapping[dt.date, float | None]],
    shocks: Mapping[str, set[dt.date]],
    weeks: Sequence[dt.date],
    baseline_weeks: int,
    edge_weeks: int = 52,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """連動の判定を直した経緯の裏づけ（分析計画11節、2026-11-15の項の3）。

    - A と G の両方に値のある週を古い順に並べ、最後の edge_weeks 週の平均から
      最初の edge_weeks 週の平均を引く。
    - 前週との差どうしの相関。同じ週、G を1週前にずらした場合（A の週 t と
      G の週 t−1）、1週後にずらした場合（A の週 t と G の週 t+1）。
    - Wikipedia のショックの週のうち、G のずれが定義できる週と、それが正の週。
    """
    rows = []
    n_def = n_pos = 0
    for tid, raw in sorted(trends_raw.items()):
        g = trends_log(raw)
        a = wiki.get(tid, {})
        if not g:
            continue
        common = sorted(set(a) & set(g))
        row: dict[str, Any] = {"topic_id": tid, "n_common": len(common)}
        if len(common) >= 2 * edge_weeks:
            head, tail = common[:edge_weeks], common[-edge_weeks:]
            for k, s in (("a", a), ("g", g)):
                row[f"{k}_last_minus_first"] = statistics.mean(
                    s[w] for w in tail
                ) - statistics.mean(s[w] for w in head)
        da = _first_diff(a)
        for label, shift in (("same", 0), ("g_lag1", 1), ("g_lead1", -1)):
            row[f"diff_corr_{label}"] = _corr_on(da, _first_diff(g, shift))[0]
        gd = deviations(g, weeks, baseline_weeks)
        sw = [w for w in shocks.get(tid, set()) if w in gd]
        row["n_shock_weeks"] = len(shocks.get(tid, set()))
        row["n_shock_g_dev_defined"] = len(sw)
        row["n_shock_g_dev_positive"] = sum(gd[w] > 0 for w in sw)
        n_def += len(sw)
        n_pos += row["n_shock_g_dev_positive"]
        rows.append(row)

    def med(key: str) -> float | None:
        xs = [r[key] for r in rows if r.get(key) is not None]
        return statistics.median(xs) if xs else None

    summary = {
        "edge_weeks": edge_weeks,
        "n_topics_compared": sum("a_last_minus_first" in r for r in rows),
        "n_a_down": sum(r.get("a_last_minus_first", 0) < 0 for r in rows),
        "n_g_up": sum(r.get("g_last_minus_first", 0) > 0 for r in rows),
        "diff_corr_median_same": med("diff_corr_same"),
        "diff_corr_median_g_lag1": med("diff_corr_g_lag1"),
        "diff_corr_median_g_lead1": med("diff_corr_g_lead1"),
        "n_shock_weeks": sum(r["n_shock_weeks"] for r in rows),
        "n_shock_g_dev_defined": n_def,
        "n_shock_g_dev_positive": n_pos,
    }
    return rows, summary


def read_trends_raw(
    interim_dir: Path, cfg: at.Config
) -> dict[str, dict[dt.date, float | None]]:
    """つなぎ合わせた Trends の値（分析期間の週）。欠測は None のまま持つ。"""
    out: dict[str, dict[dt.date, float | None]] = defaultdict(dict)
    for r in pq.read_table(Path(interim_dir) / tc.WEEKLY_FILE).to_pylist():
        if cfg.first_week <= r["week"] <= cfg.last_week:
            out[r["topic_id"]][r["week"]] = r["value"]
    return dict(out)


EXPORT_NAME = re.compile(
    r"^(?P<topic>[a-z0-9_]+)_(?P<start>\d{4}-\d{2}-\d{2})_(?P<end>\d{4}-\d{2}-\d{2})\.csv$"
)


def trends_recheck(trends_dir: Path, recheck_dir: Path) -> list[dict[str, Any]]:
    """取り直した書き出しを、同じ名前の元の書き出しと週ごとに比べる。

    対象は書き出しの CSV（{論点}_{開始}_{終了}.csv）だけで、export_log.csv などは
    数えない。元に同じ名前がなく、同じ論点・同じ開始日で終わりの日だけが違う元の
    ファイルがあれば window_mismatch とし、比較の値は出さない（期間が違う書き出しは
    同じ条件ではない）。どちらもなければ no_original。
    """
    rows = []
    trends_dir = Path(trends_dir)
    for path in sorted(Path(recheck_dir).glob("*.csv")):
        m = EXPORT_NAME.match(path.name)
        if m is None:
            continue
        orig = trends_dir / path.name
        if not orig.is_file():
            alt = sorted(
                p.name
                for p in trends_dir.glob(f"{m['topic']}_{m['start']}_*.csv")
                if (a := EXPORT_NAME.match(p.name)) and a["topic"] == m["topic"]
            )
            if alt:
                rows.append(
                    {"file": path.name, "status": "window_mismatch", "original": alt[0]}
                )
            else:
                rows.append({"file": path.name, "status": "no_original"})
            continue
        a = tc.read_series(orig)
        b = tc.read_series(path)
        common = sorted(set(a) & set(b))
        xa = [a[w].value for w in common]
        xb = [b[w].value for w in common]
        diff = [abs(x - y) for x, y in zip(xa, xb, strict=True)]
        rows.append(
            {
                "file": path.name,
                "status": "ok",
                "n_weeks": len(common),
                "corr": pearson(xa, xb),
                "mean_abs_diff": sum(diff) / len(diff) if diff else None,
                "rel_abs_diff": sum(diff) / sum(xa) if sum(xa) > 0 else None,
                "n_exact": sum(d == 0 for d in diff),
            }
        )
    return rows


# ---------------------------------------------------------------- 出力


def _fmt(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(v)
    return v


def write_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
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


def _json_default(o: Any) -> Any:
    if isinstance(o, dt.date):
        return o.isoformat()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


# ---------------------------------------------------------------- 全体


def run(
    data_dir: Path,
    out_dir: Path,
    topics_path: Path = DEFAULT_TOPICS,
    shocks_path: Path = DEFAULT_SHOCKS,
    labels_dir: Path = DEFAULT_LABELS_DIR,
    triggers_path: Path = DEFAULT_TRIGGERS,
    skip_ai_scan: bool = False,
    say=print,
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    interim = data_dir / "interim"
    trends_dir = data_dir / "external" / "trends"
    recheck_dir = data_dir / "external" / "trends_recheck"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    topics = read_topic_info(topics_path)
    summary: dict[str, Any] = {}

    # ---- 国会側
    items = read_items(interim)
    raw_labels = {lb: read_labels(labels_dir / f"labels_{lb}.csv") for lb in LABELERS}
    r1 = {lb: round_labels(v, 1) for lb, v in raw_labels.items()}
    main_items = [it for it in items if it.sample_set == "main"]
    summary["labels"] = {
        lb: {
            "round1_main": sum(it.item_id in r1[lb] for it in main_items),
            "round1_reserve": sum(
                it.item_id in r1[lb] for it in items if it.sample_set == "reserve"
            ),
            "round2": len(round_labels(raw_labels[lb], 2)),
            "unsure_round1_main": sum(
                raw_labels[lb][(it.item_id, 1)]["unsure"]
                for it in main_items
                if (it.item_id, 1) in raw_labels[lb]
            ),
            "label_counts_main": dict(
                sorted(
                    Counter(
                        r1[lb][it.item_id] for it in main_items if it.item_id in r1[lb]
                    ).items()
                )
            ),
        }
        for lb in LABELERS
    }
    say("適合率と再現率")
    write_csv(diet_metrics(items, r1, topics), out_dir / "diet_metrics.csv")

    say("直した4論点（予備）")
    rules = {r.topic_id: r for r in di.load_topic_rules(topics_path)}
    texts = {
        r["item_id"]: (r["topic_id"], r["text"])
        for r in pq.read_table(
            interim / ITEMS_FILE, columns=["item_id", "topic_id", "text"]
        ).to_pylist()
        if r["topic_id"] in REVISED_TOPICS
    }
    new_match = revised_matches(texts, rules)
    write_csv(
        revised_metrics(items, r1["a"], new_match, topics),
        out_dir / "revised_metrics.csv",
    )
    summary["main_analysis_topics"] = sum(t.main_analysis for t in topics)
    summary["excluded_from_main"] = [t.topic_id for t in topics if not t.main_analysis]

    say("2組の判定の一致")
    if r1["b"]:
        res, conf = agreement(main_items, r1["a"], r1["b"])
        summary["agreement_ab"] = res
        write_csv(
            [
                {"a": c, **{f"b_{d}": conf[i][j] for j, d in enumerate((2, 1, 0))}}
                for i, c in enumerate((2, 1, 0))
            ],
            out_dir / "confusion_ab.csv",
        )
    else:
        summary["agreement_ab"] = {"status": "no_labels_b"}
    summary["stability_a"] = stability(main_items, raw_labels["a"])

    say("埋め込み")
    thr = {
        r["topic_id"]: r["threshold"]
        for r in pq.read_table(interim / THRESHOLDS_FILE).to_pylist()
        if abs(r["quantile"] - THRESHOLD_QUANTILE) < 1e-9 and r["threshold"] is not None
    }
    write_csv(
        embedding_metrics(items, r1["a"], thr, topics),
        out_dir / "embedding_metrics.csv",
    )

    if not skip_ai_scan:
        say("人工知能の誤った一致（本文を読む）")
        sp = pq.read_table(
            interim / "speeches.parquet",
            columns=["speech_id", "meeting_date", "excluded"],
        )
        meta = dict(
            zip(
                sp.column("speech_id").to_pylist(),
                zip(
                    sp.column("meeting_date").to_pylist(),
                    sp.column("excluded").to_pylist(),
                    strict=True,
                ),
                strict=True,
            )
        )
        by_year = ai_false_matches(di.iter_texts(interim), meta, rules[AI_TOPIC])
        write_csv(
            [
                {
                    "year": y,
                    "n_match": n,
                    "n_false": k,
                    "share_false": k / n if n else None,
                }
                for y, (n, k) in by_year.items()
            ],
            out_dir / "ai_false_match_by_year.csv",
        )
        n = sum(v[0] for v in by_year.values())
        k = sum(v[1] for v in by_year.values())
        summary["ai_false_match"] = {
            "first": AI_SCAN_FIRST,
            "last": AI_SCAN_LAST,
            "n_match": n,
            "n_false": k,
            "share_false": k / n if n else None,
        }

    # ---- 閲覧数
    cfg = at.load_config(shocks_path)
    say("ショックのきっかけ")
    summary["shock_triggers"] = shock_trigger_summary(triggers_path)

    say("記事を1本抜いたときのショック")
    wtopics = wikimedia.load_topics(topics_path)
    article_daily, total_daily, data_range = at.load_daily(interim)
    loo, full_sets = leave_one_article_out(
        wtopics, article_daily, total_daily, data_range, cfg
    )
    write_csv(loo, out_dir / "leave_one_article_out.csv")
    stored: dict[str, set[dt.date]] = defaultdict(set)
    for r in pq.read_table(interim / at.SHOCKS_FILE).to_pylist():
        if r["is_main"] and r["in_period"]:
            stored[r["topic_id"]].add(r["week"])
    minor = [r for r in loo if r["views_share"] is not None and r["views_share"] < 0.5]
    major = [r for r in loo if r["views_share"] is not None and r["views_share"] >= 0.5]
    summary["leave_one_article_out"] = {
        "n_shocks_recomputed": sum(len(s) for s in full_sets.values()),
        "n_shocks_stored": sum(len(s) for s in stored.values()),
        "recomputed_equals_stored": all(
            full_sets[t] == stored.get(t, set()) for t in full_sets
        )
        and set(stored) <= set(full_sets),
        "n_drops_share_lt_0_5": len(minor),
        "jaccard_share_lt_0_5": quantiles(
            [r["jaccard"] for r in minor if r["jaccard"] is not None]
        ),
        "retained_share_lt_0_5": quantiles(
            [r["retained"] for r in minor if r["retained"] is not None]
        ),
        "n_drops_share_ge_0_5": len(major),
        "jaccard_share_ge_0_5": quantiles(
            [r["jaccard"] for r in major if r["jaccard"] is not None]
        ),
        "n_topics": len(wtopics),
        "n_topics_single_article": sum(len(set(t.articles)) < 2 for t in wtopics),
        "n_drops": len(loo),
        "retained": quantiles(
            [r["retained"] for r in loo if r["retained"] is not None]
        ),
        "jaccard": quantiles([r["jaccard"] for r in loo if r["jaccard"] is not None]),
        "n_drops_jaccard_lt_0_5": sum(
            1 for r in loo if r["jaccard"] is not None and r["jaccard"] < 0.5
        ),
    }

    say("論点どうしの注目の相関")
    wiki = attention_series_from_table(interim / at.WEEKLY_FILE, cfg)
    fields = {t.topic_id: t.field for t in topics}
    corr = topic_correlations(wiki, fields)
    write_csv(corr, out_dir / "topic_pair_correlations.csv")
    write_csv(correlation_summary(corr), out_dir / "topic_pair_correlation_summary.csv")

    say("Trends")
    status = trends_status(interim, cfg)
    write_csv(status, out_dir / "trends_status.csv")
    period_weeks = [
        cfg.first_week + dt.timedelta(weeks=k)
        for k in range((cfg.last_week - cfg.first_week).days // 7 + 1)
    ]
    b = cfg.main.baseline_weeks
    trends_raw = read_trends_raw(interim, cfg)
    tr = trends_correlations(
        wiki,
        trends_raw,
        {t.topic_id: t.name for t in topics},
        {r["topic_id"]: bool(r["linked"]) for r in status},
        period_weeks,
        b,
    )
    write_csv(tr, out_dir / "trends_correlation.csv")
    summary["trends_correlation"] = {
        "scale_max": TRENDS_SCALE_MAX,
        "log_offset": TRENDS_LOG_OFFSET,
        "baseline_weeks": b,
        "n_topics": len(tr),
    }
    for kind in ("dev", "level"):
        cs = [r[f"corr_{kind}"] for r in tr if r[f"corr_{kind}"] is not None]
        below = [r["topic_id"] for r in tr if r[f"below_{kind}"]]
        summary["trends_correlation"][kind] = {
            "n_defined": len(cs),
            "corr": quantiles(cs),
            "n_negative": sum(c < 0 for c in cs),
            "n_below_target": len(below),
            "below_target": below,
            "undefined": [r["topic_id"] for r in tr if r[f"corr_{kind}"] is None],
        }
    summary["trends_correlation"]["n_not_linked"] = sum(
        1 for r in tr if r["not_linked"]
    )
    checks, check_summary = trends_trend_checks(
        wiki, trends_raw, stored, period_weeks, b
    )
    write_csv(checks, out_dir / "trends_trend_checks.csv")
    summary["trends_trend_checks"] = check_summary
    rc = trends_recheck(trends_dir, recheck_dir) if recheck_dir.is_dir() else []
    if rc:
        write_csv(rc, out_dir / "trends_recheck.csv")
        ok = [r for r in rc if r["status"] == "ok"]
        summary["trends_recheck"] = {
            "status": "done",
            "n_files": len(rc),
            "n_compared": len(ok),
            "n_window_mismatch": sum(r["status"] == "window_mismatch" for r in rc),
            "n_no_original": sum(r["status"] == "no_original" for r in rc),
            "corr": quantiles([r["corr"] for r in ok if r["corr"] is not None]),
            "mean_abs_diff": quantiles(
                [r["mean_abs_diff"] for r in ok if r["mean_abs_diff"] is not None]
            ),
            "rel_abs_diff": quantiles(
                [r["rel_abs_diff"] for r in ok if r["rel_abs_diff"] is not None]
            ),
        }
    else:
        summary["trends_recheck"] = {"status": "no_files"}

    summary["automated_traffic"] = {
        "status": "not_checked",
        "reason": "閲覧数は agent=user だけを取得しており、自動アクセスの系列がない",
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1, default=_json_default) + "\n",
        encoding="utf-8",
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m kokkai_agenda.validity")
    p.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA,
        help="interim/ と external/ を含むフォルダ。既定は環境変数 KA_DATA_DIR か data",
    )
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--topics", type=Path, default=DEFAULT_TOPICS)
    p.add_argument("--shocks", type=Path, default=DEFAULT_SHOCKS)
    p.add_argument("--labels-dir", type=Path, default=DEFAULT_LABELS_DIR)
    p.add_argument("--triggers", type=Path, default=DEFAULT_TRIGGERS)
    p.add_argument("--skip-ai-scan", action="store_true", help="本文を読む集計を飛ばす")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    summary = run(
        args.data_dir,
        args.out_dir,
        topics_path=args.topics,
        shocks_path=args.shocks,
        labels_dir=args.labels_dir,
        triggers_path=args.triggers,
        skip_ai_scan=args.skip_ai_scan,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=_json_default))
    return 0


if __name__ == "__main__":
    sys.exit(main())
