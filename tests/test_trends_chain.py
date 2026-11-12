"""Trends の窓のつなぎ合わせのテスト。作り物の小さなデータだけを使う。"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from kokkai_agenda import trends_chain as tc

D = dt.date
SUN0 = D(2020, 1, 5)  # 日曜


def sunday(k: int) -> dt.date:
    return SUN0 + dt.timedelta(weeks=k)


def series(ks, f) -> tc.Series:
    out = {}
    for k in ks:
        v = f(k)
        out[sunday(k)] = (
            tc.Obs(tc.BELOW_ONE_VALUE, True) if v == "<1" else tc.Obs(v, False)
        )
    return out


def truth(k: int) -> float:
    """山と谷のある、0にならない値。"""
    return 10.0 + (k % 5) * 3 + (40 if k % 17 == 0 else 0)


def windows3(last_end: dt.date | None = None) -> list[tc.Window]:
    return [
        tc.Window(sunday(0), sunday(51)),
        tc.Window(sunday(26), sunday(77)),
        tc.Window(sunday(60), last_end or sunday(120) + dt.timedelta(days=6)),
    ]


def three_series() -> list[tc.Series | None]:
    return [
        series(range(0, 52), truth),
        series(range(26, 78), lambda k: truth(k) / 2),
        series(range(60, 121), lambda k: truth(k) / 4),
    ]


# ---------------------------------------------------------------- 値と週


def test_parse_value():
    assert tc.parse_value("<1") == tc.Obs(0.5, True)
    assert tc.parse_value("1 未満") == tc.Obs(0.5, True)
    assert tc.parse_value("0") == tc.Obs(0.0, False)
    assert tc.parse_value("37") == tc.Obs(37.0, False)


def test_read_series_skips_category_and_header(tmp_path: Path):
    p = tmp_path / "x.csv"
    p.write_text(
        "カテゴリ: すべてのカテゴリ\n\n週,検索語: (日本)\n"
        "2020-01-05,3\n2020-01-12,<1\n2020-01-19,0\n2020-01-26,1 未満\n",
        encoding="utf-8-sig",
    )
    s = tc.read_series(p)
    assert list(s) == [D(2020, 1, 5), D(2020, 1, 12), D(2020, 1, 19), D(2020, 1, 26)]
    assert [o.value for o in s.values()] == [3.0, 0.5, 0.0, 0.5]
    assert [o.below_one for o in s.values()] == [False, True, False, True]


def test_read_series_rejects_non_sunday(tmp_path: Path):
    p = tmp_path / "x.csv"
    p.write_text("週,a\n2020-01-06,3\n", encoding="utf-8")
    with pytest.raises(ValueError):
        tc.read_series(p)


def test_project_week_maps_sunday_to_next_monday():
    sun = D(2024, 1, 7)
    mon = tc.project_week(sun)
    assert mon == D(2024, 1, 8)
    assert mon.weekday() == 0
    trends_days = {sun + dt.timedelta(days=i) for i in range(7)}
    this_week = {mon + dt.timedelta(days=i) for i in range(7)}
    prev_week = {mon - dt.timedelta(days=7) + dt.timedelta(days=i) for i in range(7)}
    assert len(trends_days & this_week) == 6
    assert len(trends_days & prev_week) == 1
    with pytest.raises(ValueError):
        tc.project_week(D(2024, 1, 8))


# ---------------------------------------------------------------- 倍率


def test_link_pair_ratio_is_ratio_of_sums():
    a = series(range(10), truth)
    b = series(range(10), lambda k: truth(k) / 4)
    r = tc.link_pair(a, b)
    assert r.linked and r.reason == tc.LINK_OK
    assert r.ratio == pytest.approx(4.0)
    assert r.corr == pytest.approx(1.0)
    assert r.mean_abs_diff == pytest.approx(0.0, abs=1e-9)
    assert r.rel_abs_diff == pytest.approx(0.0, abs=1e-9)
    assert r.n_overlap == 10


def test_link_pair_uses_only_common_weeks_and_reports_difference():
    a = series(range(0, 12), truth)
    b = series(range(4, 20), lambda k: truth(k) / 2 + (1 if k == 6 else 0))
    r = tc.link_pair(a, b)
    assert r.n_overlap == 8
    expected = sum(truth(k) for k in range(4, 12)) / sum(
        truth(k) / 2 + (1 if k == 6 else 0) for k in range(4, 12)
    )
    assert r.ratio == pytest.approx(expected)
    assert r.corr is not None and 0.95 < r.corr < 1.0
    assert r.rel_abs_diff is not None and r.rel_abs_diff > 0


def test_below_one_counts_as_half():
    # 値は 0.5 が多数。合計は 0.5 * 40 + 3 * 5 = 35 で、閾値の20を超える。
    f = lambda k: 3.0 if k < 5 else "<1"  # noqa: E731
    a = series(range(45), f)
    b = series(range(45), lambda k: 3.0 if k < 5 else "<1")
    r = tc.link_pair(a, b)
    assert r.sum_earlier == pytest.approx(0.5 * 40 + 3 * 5)
    assert r.ratio == pytest.approx(1.0)
    assert r.n_nonzero_earlier == 45  # 「<1」は0ではない
    assert r.n_both_ge1 == 5  # 「<1」は1以上に数えない


def test_all_zero_overlap_is_not_linked():
    a = series(range(20), lambda k: 0.0)
    b = series(range(20), lambda k: 0.0)
    r = tc.link_pair(a, b)
    assert not r.linked
    assert r.ratio is None and r.corr is None
    assert tc.LINK_SUM_SMALL_EARLIER in r.reason
    assert tc.LINK_SUM_SMALL_LATER in r.reason
    assert tc.LINK_FEW_BOTH_GE1 in r.reason


def test_one_sided_zero_overlap_is_not_linked():
    a = series(range(20), truth)
    b = series(range(20), lambda k: 0.0)
    r = tc.link_pair(a, b)
    assert not r.linked
    assert r.reason == f"{tc.LINK_SUM_SMALL_LATER};{tc.LINK_FEW_BOTH_GE1}"


def test_single_spike_is_not_enough():
    f = lambda k: 80.0 if k == 3 else 0.0  # noqa: E731
    r = tc.link_pair(series(range(20), f), series(range(20), f))
    assert not r.linked
    assert r.reason == tc.LINK_FEW_BOTH_GE1
    assert r.n_both_ge1 == 1


def test_no_overlap():
    r = tc.link_pair(series(range(5), truth), series(range(10, 15), truth))
    assert not r.linked and r.reason == tc.LINK_NO_OVERLAP and r.n_overlap == 0


def test_constant_overlap_has_no_correlation_but_links():
    a = series(range(10), lambda k: 5.0)
    b = series(range(10), lambda k: 10.0)
    r = tc.link_pair(a, b)
    assert r.linked and r.ratio == pytest.approx(0.5)
    assert r.corr is None


# ---------------------------------------------------------------- つなぎ


def test_chain_recovers_common_scale_and_uses_earlier_window():
    chain = tc.chain_topic(three_series(), windows3())
    assert chain.n_attached == 3
    assert [p.reason for p in chain.pairs] == [tc.LINK_OK, tc.LINK_OK]
    assert chain.pairs[0].cum_factor == pytest.approx(2.0)
    assert chain.pairs[1].cum_factor == pytest.approx(4.0)
    # 週は日曜 k の翌日の月曜。0〜120 まで途切れなく並ぶ。
    assert [w.week for w in chain.weeks] == [
        tc.project_week(sunday(k)) for k in range(121)
    ]
    for k, w in enumerate(chain.weeks):
        assert w.value == pytest.approx(truth(k))
        assert w.missing_reason is None
    labels = [w.source_window for w in chain.weeks]
    ws = windows3()
    assert labels[0] == ws[0].label and labels[51] == ws[0].label
    assert labels[52] == ws[1].label and labels[77] == ws[1].label
    assert labels[78] == ws[2].label


def test_chain_overlap_weeks_come_from_the_earlier_window():
    ser = three_series()
    # 窓2の重なりの週を少しずらす。採用されるのは窓1の値のまま。
    assert ser[1] is not None
    ser[1][sunday(30)] = tc.Obs(truth(30) / 2 + 1, False)
    chain = tc.chain_topic(ser, windows3())
    w = chain.weeks[30]
    assert w.source_window == windows3()[0].label
    assert w.raw_value == pytest.approx(truth(30))


def test_unlinked_window_and_later_ones_are_missing_not_zero():
    ser = three_series()
    ser[2] = series(range(60, 121), lambda k: 0.0)
    chain = tc.chain_topic(ser, windows3())
    assert chain.n_attached == 2
    assert chain.pairs[1].result is not None and not chain.pairs[1].result.linked
    late = chain.weeks[78:]
    assert late
    assert all(w.value is None for w in late)
    assert all(w.missing_reason == tc.REASON_NO_SCALE_LINK for w in late)
    assert all(w.raw_value == 0.0 for w in late)  # 元の値は残る
    assert all(w.value is not None for w in chain.weeks[:78])


def test_first_pair_failure_leaves_only_first_window():
    ser = three_series()
    ser[1] = series(range(26, 78), lambda k: 0.0)
    chain = tc.chain_topic(ser, windows3())
    assert chain.n_attached == 1
    assert chain.pairs[1].reason == tc.LINK_PREVIOUS_FAILED
    assert chain.weeks[51].value is not None
    assert chain.weeks[52].missing_reason == tc.REASON_NO_SCALE_LINK


def test_zero_value_is_kept_as_zero_and_missing_is_null():
    ser = three_series()
    assert ser[0] is not None
    ser[0][sunday(3)] = tc.Obs(0.0, False)
    del ser[0][sunday(4)]  # この週はどの窓にもない
    chain = tc.chain_topic(ser, windows3())
    zero = chain.weeks[3]
    assert zero.value == 0.0 and zero.missing_reason is None
    gap = chain.weeks[4]
    assert gap.value is None and gap.raw_value is None
    assert gap.missing_reason == tc.REASON_NO_DATA
    assert gap.source_window is None


def test_below_one_week_is_flagged_and_scaled():
    ser = three_series()
    assert ser[0] is not None
    ser[0][sunday(2)] = tc.Obs(0.5, True)
    chain = tc.chain_topic(ser, windows3())
    w = chain.weeks[2]
    assert w.below_one is True and w.value == 0.5 and w.raw_value == 0.5


def test_last_week_past_the_export_date_is_partial():
    end = sunday(120) + dt.timedelta(days=3)
    chain = tc.chain_topic(three_series(), windows3(end))
    last = chain.weeks[-1]
    assert last.week == tc.project_week(sunday(120))
    assert last.value is None and last.missing_reason == tc.REASON_PARTIAL_WEEK
    assert chain.weeks[-2].value is not None


def test_week_ending_on_the_export_date_is_complete():
    end = sunday(120) + dt.timedelta(days=6)
    chain = tc.chain_topic(three_series(), windows3(end))
    assert chain.weeks[-1].value is not None


def test_missing_window_is_not_attached():
    ser = three_series()
    ser[1] = None
    chain = tc.chain_topic(ser, windows3())
    assert chain.n_attached == 1
    assert chain.pairs[0].reason == tc.LINK_MISSING_WINDOW


# ---------------------------------------------------------------- 全体


def write_export(trends_dir: Path, topics: dict[str, list[tc.Series]]) -> None:
    ws = windows3()
    trends_dir.mkdir(parents=True, exist_ok=True)
    (trends_dir / tc.WINDOWS_NAME).write_text(
        json.dumps(
            {
                "fixed_on": ws[-1].end.isoformat(),
                "windows": [
                    {"start": w.start.isoformat(), "end": w.end.isoformat()} for w in ws
                ],
            }
        ),
        encoding="utf-8",
    )
    fields = ["topic_id", "term", "file", "sha256", "note"]
    with (trends_dir / tc.LOG_NAME).open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=fields)
        out.writeheader()
        for tid, sers in topics.items():
            for w, s in zip(ws, sers, strict=True):
                name = f"{tid}_{w.label}.csv"
                lines = ["カテゴリ: すべてのカテゴリ", "", f"週,{tid}語: (日本)"]
                for d in sorted(s):
                    v = s[d]
                    lines.append(
                        f"{d.isoformat()},{'<1' if v.below_one else int(v.value)}"
                    )
                p = trends_dir / name
                p.write_text("\n".join(lines) + "\n", encoding="utf-8")
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                out.writerow(
                    {
                        "topic_id": tid,
                        "term": f"{tid}語",
                        "file": name,
                        "sha256": digest,
                        "note": "",
                    }
                )


def synthetic_topics() -> dict[str, list[tc.Series]]:
    ok = [
        series(range(0, 52), lambda k: int(truth(k)) * 2),
        series(range(26, 78), lambda k: int(truth(k))),
        series(range(60, 121), lambda k: int(truth(k)) // 2 or 1),
    ]
    zeros = [
        series(range(0, 52), lambda k: 0),
        series(range(26, 78), lambda k: 0),
        series(range(60, 121), lambda k: 0),
    ]
    return {"alpha": ok, "beta": zeros}  # type: ignore[dict-item]


def test_build_writes_tables_and_is_deterministic(tmp_path: Path):
    trends = tmp_path / "trends"
    write_export(trends, synthetic_topics())
    out1, out2 = tmp_path / "o1", tmp_path / "o2"
    r1 = tc.build(trends, out1)
    tc.build(trends, out2)
    for name in (tc.WEEKLY_FILE, tc.PAIRS_FILE, tc.TOPICS_FILE, tc.REPORT_FILE):
        assert (out1 / name).read_bytes() == (out2 / name).read_bytes()
    assert r1["n_topics"] == 2 and r1["n_linked"] == 1
    topics = {
        t["topic_id"]: t for t in pq.read_table(out1 / tc.TOPICS_FILE).to_pylist()
    }
    assert topics["alpha"]["linked"] is True
    assert topics["beta"]["linked"] is False
    assert topics["beta"]["n_attached"] == 1
    assert topics["beta"]["reason"] == f"pair1:{tc.LINK_SUM_SMALL_EARLIER};" + ";".join(
        [tc.LINK_SUM_SMALL_LATER, tc.LINK_FEW_BOTH_GE1]
    )
    weekly = pq.read_table(out1 / tc.WEEKLY_FILE).to_pylist()
    beta = [w for w in weekly if w["topic_id"] == "beta"]
    # 窓1の週は0のまま値を持ち、それ以降は欠測。0と欠測は混ざらない。
    assert all(w["value"] == 0.0 for w in beta[:52])
    assert all(w["value"] is None for w in beta[52:])
    assert all(w["missing_reason"] == tc.REASON_NO_SCALE_LINK for w in beta[52:])
    assert topics["beta"]["n_nonzero"] == 0
    assert topics["beta"]["n_valued"] == 52


def test_build_rejects_a_file_that_differs_from_the_log(tmp_path: Path):
    trends = tmp_path / "trends"
    write_export(trends, synthetic_topics())
    target = next(trends.glob("alpha_*.csv"))
    target.write_text(
        target.read_text(encoding="utf-8") + "2030-01-06,5\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="ハッシュ"):
        tc.build(trends, tmp_path / "out")
