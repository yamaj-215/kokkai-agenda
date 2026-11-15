"""Trends の注目ショックのテスト。作り物の小さなデータだけを使う。"""

from __future__ import annotations

import datetime as dt
import json
import math
import statistics
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kokkai_agenda import attention as at
from kokkai_agenda import trends_chain as tc
from kokkai_agenda import trends_shocks as ts
from kokkai_agenda import validity as v

D = dt.date
SCALE = 1.4826
FIRST = D(2020, 1, 6)  # 月曜
N = 40
WEEKS = [FIRST + dt.timedelta(weeks=k) for k in range(N)]


def spec(threshold=3.0, b=8) -> at.Spec:
    return at.Spec(threshold, b, 0, 0)


def base_raw(n: int = N) -> list[float | None]:
    """中央絶対偏差が0にならない、10と11が交互に並ぶ指数。"""
    return [10.0 + (k % 2) for k in range(n)]


def with_values(raw, **changes) -> list[float | None]:
    out = list(raw)
    for k, val in changes.items():
        out[int(k[1:])] = val  # w20=60 のように週の位置で指定
    return out


def g_of(raw) -> list[float | None]:
    return ts.g_series(dict(zip(WEEKS, raw, strict=True)), WEEKS)


def shock_index(raw, s=None) -> list[int]:
    return [t for t, _ in ts.detect(g_of(raw), s or spec(), SCALE)]


# ---------------------------------------------------------------- G


def test_g_is_shared_with_validity():
    assert v.trends_log is ts.trends_log


def test_g_scales_max_to_100_then_adds_one():
    raw = {WEEKS[0]: 0.0, WEEKS[1]: 5.0, WEEKS[2]: None, WEEKS[3]: 10.0}
    g = ts.trends_log(raw)
    assert set(g) == {WEEKS[0], WEEKS[1], WEEKS[3]}
    assert g[WEEKS[0]] == pytest.approx(math.log(1))
    assert g[WEEKS[1]] == pytest.approx(math.log(51))
    assert g[WEEKS[3]] == pytest.approx(math.log(101))


def test_g_series_uses_only_period_weeks_for_max():
    raw = {FIRST - dt.timedelta(weeks=1): 1000.0, WEEKS[0]: 10.0, WEEKS[1]: 5.0}
    g = ts.g_series(raw, WEEKS[:3])
    assert g[0] == pytest.approx(math.log(101))
    assert g[1] == pytest.approx(math.log(51))
    assert g[2] is None  # 行のない週は欠測


def test_all_zero_topic_has_no_g_and_no_shock():
    assert g_of([0.0] * N) == [None] * N
    assert shock_index([0.0] * N) == []


# ---------------------------------------------------------------- 条件1〜3


def test_condition2_spike_is_detected_with_hand_computed_z():
    raw = with_values(base_raw(), w20=100.0)
    g = g_of(raw)
    found = ts.detect(g, spec(), SCALE)
    assert [t for t, _ in found] == [20]
    base = found[0][1]
    window = g[12:20]
    med = statistics.median(window)
    mad = statistics.median(abs(x - med) for x in window)
    assert base.median == pytest.approx(med)
    assert base.mad == pytest.approx(mad)
    assert base.z == pytest.approx((g[20] - med) / (SCALE * mad))
    assert base.z >= 3


def test_condition2_threshold_is_inclusive_and_below_is_not_a_shock():
    raw = with_values(base_raw(), w20=100.0)
    g = g_of(raw)
    z = ts.detect(g, spec(), SCALE)[0][1].z
    assert shock_index(raw, spec(threshold=z)) == [20]
    assert shock_index(raw, spec(threshold=z + 1e-6)) == []


def test_condition1_missing_in_baseline_blocks_detection():
    raw = with_values(base_raw(), w20=100.0, w15=None)
    assert shock_index(raw) == []
    # 欠測が基準の外（9週前）なら検出できる
    raw = with_values(base_raw(), w20=100.0, w11=None)
    assert shock_index(raw) == [20]


def test_condition1_missing_own_week_is_not_a_shock_and_not_zero_filled():
    raw = with_values(base_raw(), w20=None)
    assert g_of(raw)[20] is None
    assert shock_index(raw) == []


def test_condition1_first_weeks_have_no_baseline():
    # 分析期間の最初の8週は、直前の週が期間の外なので検出しない。
    raw = with_values(base_raw(), w3=100.0)
    assert shock_index(raw) == []


def test_condition3_second_spike_within_baseline_weeks_is_not_adopted():
    raw = with_values(base_raw(), w20=100.0, w24=90.0)
    assert shock_index(raw) == [20]
    # 直前8週の外（9週後）なら採用する。
    raw = with_values(base_raw(n=N), w14=100.0, w23=90.0)
    assert shock_index(raw) == [14, 23]


def test_condition3_exactly_baseline_weeks_later_is_still_blocked():
    raw = with_values(base_raw(), w14=100.0, w22=95.0)
    # 14と22は8週違い。直前8週に採用済みのショックがあるので、22は採用しない。
    found = shock_index(raw)
    assert 14 in found and 22 not in found


def test_unadopted_exceedance_does_not_block_later_weeks():
    # 20週の山は採用される。24週の山は条件3で外れるが、そのあと29週の山は
    # 20週から9週後なので採用できる。24週の山が29週を妨げることはない。
    raw = with_values(base_raw(), w20=100.0, w24=90.0, w29=99.0)
    assert shock_index(raw) == [20, 29]


def test_mad_zero_gives_no_z_and_no_shock():
    raw = with_values([10.0] * N, w20=100.0)
    g = g_of(raw)
    assert ts.detect(g, spec(), SCALE) == []
    st = ts.week_status(g, 8, SCALE)
    assert st["mad_zero"] >= 1
    assert st["mad_zero_above"] >= 1  # 20週は基準の中央より上だが、z は定義しない
    assert st["defined"] + st["mad_zero"] + st["no_baseline"] == N
    base = at.baselines(g, 8, SCALE)[20]
    assert base is not None and base.z is None


def test_week_status_counts_missing_weeks():
    raw = with_values(base_raw(), w30=None, w31=None)
    st = ts.week_status(g_of(raw), 8, SCALE)
    assert st["no_baseline"] == 8
    assert st["own_missing"] == 2
    assert st["baseline_missing"] == 8  # 欠測のあとの8週のうち、基準に欠測が入る週
    assert (
        sum(st[k] for k in ("no_baseline", "own_missing", "baseline_missing"))
        + st["mad_zero"]
        + st["defined"]
        == N
    )


# ---------------------------------------------------------------- その週より後の値


def test_changing_later_values_does_not_change_earlier_detection():
    """最大が変わらない範囲で、その週より後の値を替えても、その週までの検出は同じ。

    最大は G の定数倍に効くので、最大が変わる替え方は対象外にする（下のテスト）。
    """
    a = with_values(base_raw(), w20=100.0)
    b = with_values(a, w25=5.0, w26=95.0, w30=None, w33=80.0)
    ga, gb = g_of(a), g_of(b)
    assert max(x for x in ga if x is not None) == max(x for x in gb if x is not None)
    fa = {t: base for t, base in ts.detect(ga, spec(), SCALE) if t <= 24}
    fb = {t: base for t, base in ts.detect(gb, spec(), SCALE) if t <= 24}
    assert list(fa) == list(fb) == [20]
    assert fa[20] == fb[20]


def test_changing_the_maximum_changes_g_of_earlier_weeks():
    """限界。最大が後の週で決まるので、足す1の重さが後の値に左右される。"""
    a = with_values(base_raw(), w20=100.0)
    b = with_values(a, w30=400.0)
    za = ts.detect(g_of(a), spec(), SCALE)[0][1].z
    zb = ts.detect(g_of(b), spec(), SCALE)[0][1].z
    assert g_of(a)[5] != pytest.approx(g_of(b)[5])
    assert za != pytest.approx(zb)


# ---------------------------------------------------------------- 設定


def make_cfg() -> at.Config:
    grid = [
        at.Spec(t, b, o, q)
        for t in (2.5, 3.0, 4.0)
        for b in (6, 8, 12)
        for o in (1, 0)
        for q in (8, 0)
    ]
    main = at.Spec(3.0, 8, 1, 8)
    return at.Config(FIRST, WEEKS[-1], SCALE, main, tuple(grid))


def test_specs_are_threshold_by_baseline_only():
    cfg = make_cfg()
    specs = ts.trends_specs(cfg)
    assert len(specs) == 9
    assert len({ts.spec_name(s) for s in specs}) == 9
    assert [s for s in specs if ts.is_main(s, cfg)] == [at.Spec(3.0, 8, 0, 0)]
    assert ts.spec_name(at.Spec(2.5, 12, 0, 0)) == "t2.5_b12"


def test_real_config_gives_nine_specs():
    cfg = at.load_config(Path(__file__).parents[1] / "config" / "shocks.yaml")
    assert len(ts.trends_specs(cfg)) == 9
    assert ts.spec_name(
        next(s for s in ts.trends_specs(cfg) if ts.is_main(s, cfg))
    ) == ("t3_b8")


# ---------------------------------------------------------------- 重なり


def test_overlap_counts():
    t = {("a", WEEKS[10]), ("a", WEEKS[20]), ("b", WEEKS[5])}
    w = {("a", WEEKS[10]), ("a", WEEKS[21]), ("b", WEEKS[30])}
    o = ts.overlap(t, w, detectable={("a", WEEKS[10]), ("b", WEEKS[30])})
    assert o["same_week"] == 1
    assert o["trends_only_same_week"] == 2
    assert o["wikipedia_only_same_week"] == 2
    assert o["trends_with_wikipedia_within_1week"] == 2  # a10, a20（a21が1週後）
    assert o["wikipedia_with_trends_within_1week"] == 2  # a10, a21
    assert o["trends_only_within_1week"] == 1
    assert o["wikipedia_only_within_1week"] == 1
    assert o["wikipedia_in_detectable_weeks"] == 2


# ---------------------------------------------------------------- 入出力


def _write_inputs(interim: Path, raws: dict[str, list[float | None]]) -> None:
    interim.mkdir(parents=True, exist_ok=True)
    weekly = {f.name: [] for f in tc.WEEKLY_SCHEMA}
    for tid, raw in raws.items():
        # 期間の外の週（前と後）も入れて、使われないことを確かめる。
        grid = [
            FIRST - dt.timedelta(weeks=1),
            *WEEKS,
            WEEKS[-1] + dt.timedelta(weeks=1),
        ]
        vals = [5000.0, *raw, 5000.0]
        for w, x in zip(grid, vals, strict=True):
            row = dict.fromkeys(weekly)
            row.update(topic_id=tid, week=w, value=x)
            for k, val in row.items():
                weekly[k].append(val)
    pq.write_table(pa.table(weekly, tc.WEEKLY_SCHEMA), interim / tc.WEEKLY_FILE)
    topics = {f.name: [] for f in tc.TOPICS_SCHEMA}
    for tid in raws:
        row = dict.fromkeys(topics)
        row["topic_id"] = tid
        for k, val in row.items():
            topics[k].append(val)
    pq.write_table(pa.table(topics, tc.TOPICS_SCHEMA), interim / tc.TOPICS_FILE)
    sh = {f.name: [] for f in at.SHOCK_SCHEMA}
    for tid, w in (("t1", WEEKS[20]), ("t1", WEEKS[30]), ("t2", WEEKS[20])):
        row = dict.fromkeys(sh)
        row.update(
            spec="t3_b8_o1_q8", topic_id=tid, week=w, is_main=True, in_period=True
        )
        for k, val in row.items():
            sh[k].append(val)
    pq.write_table(pa.table(sh, at.SHOCK_SCHEMA), interim / at.SHOCKS_FILE)


def test_build_end_to_end(tmp_path: Path):
    interim = tmp_path / "data" / "interim"
    raws = {
        "t1": with_values(base_raw(), w20=100.0),
        "t2": [0.0] * N,  # すべて0
        "t3": with_values([10.0] * N, w20=100.0),  # 中央絶対偏差が0
    }
    _write_inputs(interim, raws)
    out = tmp_path / "out"
    table, report = ts.build(interim, out, make_cfg())
    assert (out / ts.SHOCKS_FILE).is_file()
    assert json.loads((out / ts.REPORT_FILE).read_text(encoding="utf-8")) == report
    rows = table.to_pylist()
    main = [r for r in rows if r["spec"] == "t3_b8"]
    assert [(r["topic_id"], r["week"]) for r in main] == [("t1", WEEKS[20])]
    assert main[0]["is_main"] and main[0]["in_period"]
    assert main[0]["z"] >= 3 and main[0]["g"] == pytest.approx(math.log(101))
    assert table.schema == ts.SHOCK_SCHEMA
    assert report["shock_counts"]["t3_b8"] == 1
    assert report["topics_without_g"] == ["t2"]  # すべて0の論点は G を定義しない
    assert report["week_status"]["t3_b8"]["t3"]["mad_zero"] > 0
    assert report["week_status"]["t3_b8"]["t1"]["mad_zero"] == 0
    # Wikipedia 側の t1 の20週と30週、t2 の20週のうち、t1 の20週だけが重なる。
    ov = report["overlap_main"]
    assert ov["wikipedia"] == 3 and ov["same_week"] == 1
    # もう一度作ると同じバイト列になる。
    first = (out / ts.SHOCKS_FILE).read_bytes()
    ts.build(interim, out, make_cfg())
    assert (out / ts.SHOCKS_FILE).read_bytes() == first
