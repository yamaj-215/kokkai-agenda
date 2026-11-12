"""注目 A と注目ショック D のテスト。作り物の小さなデータだけを使う。"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kokkai_agenda import attention as at
from kokkai_agenda import preprocess_wiki as pw
from kokkai_agenda import wikimedia

D = dt.date
SCALE = 1.4826
MON = D(2024, 1, 1)  # 月曜


def spec(threshold=3.0, b=8, offset=1, q=0) -> at.Spec:
    return at.Spec(threshold, b, offset, q)


def flat(n: int, level: float = 0.0, seed: int = 1) -> list[float | None]:
    """中央絶対偏差が0にならない、ゆらぎのある系列。"""
    rng = random.Random(seed)
    return [level + rng.uniform(-0.1, 0.1) for _ in range(n)]


def shock_weeks(a, added=(), s=None) -> list[int]:
    return [t for t, _ in at.detect_shocks(a, list(added), s or spec(), SCALE)]


# ---------------------------------------------------------------- 週


def test_week_starts_on_monday_and_ends_on_sunday():
    assert at.week_of(D(2024, 1, 1)) == D(2024, 1, 1)
    assert at.week_of(D(2024, 1, 7)) == D(2024, 1, 1)  # 日曜は同じ週
    assert at.week_of(D(2024, 1, 8)) == D(2024, 1, 8)


def test_weekly_sum_is_missing_if_any_day_missing():
    daily = {MON + dt.timedelta(days=i): 1 for i in range(7)}
    assert at.weekly_sum(daily, MON) == 7
    daily[MON + dt.timedelta(days=3)] = None
    assert at.weekly_sum(daily, MON) is None
    # 表にない日（取得期間の外）も欠測。
    assert at.weekly_sum({MON: 1}, MON) is None


# ---------------------------------------------------------------- 基準は過去だけ


def test_baseline_uses_only_past_weeks():
    rng = random.Random(20261112)
    a = [rng.gauss(0, 1) for _ in range(80)]
    a[30] = 10.0
    a[55] = 8.0
    s = spec(threshold=2.5, b=8, q=6)
    added = [20, 40]
    full_base = at.baselines(a, 8, SCALE)
    full_shocks = shock_weeks(a, added, s)
    assert full_shocks  # 検出が空でないことを確かめてから比べる
    for cut in range(0, 80, 3):
        for trial in range(5):
            b = list(a)
            for i in range(cut + 1, 80):
                b[i] = rng.choice([None, rng.gauss(0, 50), 0.0, -100.0])
            base = at.baselines(b, 8, SCALE)
            assert base[: cut + 1] == full_base[: cut + 1], (cut, trial)
            got = [t for t in shock_weeks(b, added, s) if t <= cut]
            assert got == [t for t in full_shocks if t <= cut], (cut, trial)


def test_z_matches_definition():
    a = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 20.0]
    base = at.baselines(a, 8, SCALE)[8]
    assert base.median == 3.5
    assert base.mad == 2.0  # |x - 3.5| = 3.5, 2.5, 1.5, 0.5, 0.5, 1.5, 2.5, 3.5
    assert base.z == pytest.approx((20.0 - 3.5) / (SCALE * 2.0))
    # 基準期間に満たない週は判定しない。
    assert all(x is None for x in at.baselines(a, 8, SCALE)[:8])


# ---------------------------------------------------------------- 条件3


def test_week_after_adopted_shock_is_blocked_for_b_weeks():
    a = flat(30)
    a[15] = 5.0
    a[20] = 9.0  # 15 の5週後。z は大きいが直前8週にショックがある
    assert shock_weeks(a) == [15]


def test_shock_allowed_after_b_weeks():
    a = flat(60)
    a[15] = 5.0
    a[24] = 5.0  # 15 の9週後。直前8週（16〜23）にショックはない
    assert 24 in shock_weeks(a)


def test_only_adopted_shocks_block_later_weeks():
    a = flat(60, seed=3)
    a[10] = 5.0  # 採用
    a[16] = 6.0  # z は閾値以上だが 10 から6週なので不採用
    a[21] = 7.0  # 10 から11週。16 は採用していないので妨げない
    base = at.baselines(a, 8, SCALE)
    assert base[16].z >= 3
    assert base[21].z >= 3
    assert shock_weeks(a) == [10, 21]


# ---------------------------------------------------------------- 欠測と中央絶対偏差0


def test_missing_in_baseline_prevents_shock():
    a = flat(30)
    a[20] = 9.0
    assert shock_weeks(a) == [20]
    b = list(a)
    b[14] = None  # 20 の直前8週（12〜19）に欠測
    assert shock_weeks(b) == []
    c = list(a)
    c[11] = None  # 直前8週の外なら妨げない
    assert shock_weeks(c) == [20]


def test_missing_current_week_is_not_shock():
    a = flat(30)
    a[20] = None
    assert at.baselines(a, 8, SCALE)[20] is None
    assert shock_weeks(a) == []


def test_zero_mad_means_no_z_and_no_shock():
    a = [1.0] * 8 + [50.0]
    base = at.baselines(a, 8, SCALE)[8]
    assert base.mad == 0
    assert base.z is None
    assert shock_weeks(a) == []
    # 中央絶対偏差が0になるのは、過半が同じ値のとき。ばらつきが少しでもあれば z を出す。
    a2 = [1.0] * 4 + [1.1, 0.9, 1.2, 0.8] + [50.0]
    assert at.baselines(a2, 8, SCALE)[8].z is not None


# ---------------------------------------------------------------- 条件4と週の途中の記事


def test_quarantine_after_article_added():
    a = flat(30)
    a[20] = 9.0
    added = [15]  # 15週目に記事名が加わった
    assert shock_weeks(a, added, spec(q=8)) == []  # 15 ≦ 20 < 23
    assert shock_weeks(a, added, spec(q=0)) == [20]
    assert shock_weeks(a, added, spec(q=5)) == [20]  # 15 ≦ 20 < 20 でない
    # 加わった週そのものも検出しない。
    b = flat(30)
    b[15] = 9.0
    assert shock_weeks(b, [15], spec(q=1)) == []
    assert shock_weeks(b, [16], spec(q=8)) == [15]  # 加わる前の週は妨げない


def _daily(start: dt.date, end: dt.date, value, missing_before=None):
    out = {}
    for d in pw.calendar(start, end):
        out[d] = None if missing_before and d < missing_before else value
    return out


def test_article_created_midweek_enters_from_next_week():
    weeks = [MON + dt.timedelta(weeks=i) for i in range(4)]
    end = weeks[-1] + dt.timedelta(days=6)
    old = _daily(MON, end, 10)
    # 2週目の水曜にできた記事名。2週目は欠測で、3週目から合計に入る。
    new = _daily(MON, end, 100, missing_before=weeks[1] + dt.timedelta(days=2))
    total = _daily(MON, end, 1000)
    tw = at.topic_weeks(
        "x", ["old", "new"], {"old": old, "new": new}, total, weeks, (MON, end)
    )
    assert tw.views == [70, 70, 770, 770]
    assert tw.n_articles == [1, 1, 2, 2]
    assert tw.first_included == {"old": 0, "new": 2}
    assert at.added_positions(tw) == [2]


def test_article_present_from_first_week_is_not_added():
    weeks = [MON + dt.timedelta(weeks=i) for i in range(3)]
    end = weeks[-1] + dt.timedelta(days=6)
    tw = at.topic_weeks(
        "x",
        ["a"],
        {"a": _daily(MON, end, 1)},
        _daily(MON, end, 10),
        weeks,
        (MON, end),
    )
    assert at.added_positions(tw) == []


def test_no_article_week_is_missing():
    weeks = [MON + dt.timedelta(weeks=i) for i in range(3)]
    end = weeks[-1] + dt.timedelta(days=6)
    a = _daily(MON, end, 5, missing_before=weeks[2])
    tw = at.topic_weeks("x", ["a"], {"a": a}, _daily(MON, end, 100), weeks, (MON, end))
    av = at.attention_series(tw, 1)
    assert av[0] == (None, at.REASON_NO_ARTICLE)
    assert av[1] == (None, at.REASON_NO_ARTICLE)
    assert av[2][0] == pytest.approx(math.log((35 + 1) / 700))


def test_week_outside_data_range_is_incomplete():
    weeks = [MON, MON + dt.timedelta(weeks=1)]
    end = MON + dt.timedelta(days=10)  # 2週目の途中でデータが終わる
    tw = at.topic_weeks(
        "x", ["a"], {"a": _daily(MON, end, 1)}, _daily(MON, end, 10), weeks, (MON, end)
    )
    assert at.attention_series(tw, 1)[1] == (None, at.REASON_INCOMPLETE_WEEK)


# ---------------------------------------------------------------- 0と欠測


def test_zero_views_is_not_missing():
    # V = 0 は本当の0。log_offset 1 なら値を持ち、0 なら理由をつけて欠測。
    assert at.attention_value(0, 1000, 1, False, 1) == (math.log(1 / 1000), None)
    assert at.attention_value(0, 1000, 1, False, 0) == (None, at.REASON_ZERO_VIEWS)
    # 記事名がない週は、どちらの設定でも欠測。
    assert at.attention_value(None, 1000, 0, False, 1) == (None, at.REASON_NO_ARTICLE)
    assert at.attention_value(None, 1000, 0, False, 0) == (None, at.REASON_NO_ARTICLE)
    # 全体が欠けている週は欠測。
    assert at.attention_value(5, None, 1, False, 1) == (None, at.REASON_TOTAL_MISSING)


def test_zero_day_is_counted_but_missing_day_is_not():
    weeks = [MON]
    end = MON + dt.timedelta(days=6)
    zero = _daily(MON, end, 0)
    missing = _daily(MON, end, None)
    tw = at.topic_weeks(
        "x",
        ["zero", "missing"],
        {"zero": zero, "missing": missing},
        _daily(MON, end, 10),
        weeks,
        (MON, end),
    )
    assert tw.views == [0]
    assert tw.n_articles == [1]  # 0の記事名は合計に入り、欠測の記事名は入らない


# ---------------------------------------------------------------- 設定


def test_config_grid_contains_main(tmp_path: Path):
    cfg = at.load_config(Path("config/shocks.yaml"))
    assert cfg.main == at.Spec(3.0, 8, 1, 8)
    assert cfg.main in cfg.specs
    assert len(cfg.specs) == len(set(cfg.specs)) == 36
    assert cfg.first_week == D(2016, 1, 4)
    assert cfg.last_week == D(2026, 8, 24)


# ---------------------------------------------------------------- 全体と再現性


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    start, end = D(2023, 12, 29), D(2024, 9, 3)
    days = pw.calendar(start, end)
    created = {"A1": None, "A2": D(2024, 3, 13), "B1": None}
    spike = {D(2024, 5, 20) + dt.timedelta(days=i) for i in range(7)}
    arts, dates, views = [], [], []
    for a, c in created.items():
        for d in days:
            arts.append(a)
            dates.append(d)
            if c and d < c:
                views.append(None)
            elif a == "B1" and d.month == 2:
                views.append(0)
            else:
                # 月曜だけ、週の番号を8で割った余りを足す。直前8週の値は常に
                # 同じ8つの値の並べ替えになり、z は最大1.2で、ショックにならない。
                bump = (d - D(2024, 1, 1)).days // 7 % 8 if d.weekday() == 0 else 0
                v = (60 + bump) * (20 if a == "A1" and d in spike else 1)
                views.append(v)
    interim = tmp_path / "interim"
    interim.mkdir()
    pq.write_table(
        pa.table({"article": arts, "date": dates, "views": views}, pw.DAILY_SCHEMA),
        interim / pw.DAILY_FILE,
    )
    pq.write_table(
        pa.table(
            {"date": days, "views": [100_000] * len(days)},
            pw.AGGREGATE_SCHEMA,
        ),
        interim / pw.AGGREGATE_FILE,
    )
    topics = tmp_path / "topics.yaml"
    topics.write_text(
        "- {id: ta, name: 論点A, wiki_articles: [A1, A2], status: approved}\n"
        "- {id: tb, name: 論点B, wiki_articles: [B1], status: approved}\n"
        "- {id: tc, name: 不採用, wiki_articles: [B1], status: rejected}\n",
        encoding="utf-8",
    )
    cfg = tmp_path / "shocks.yaml"
    cfg.write_text(
        "period: {first_week: 2024-01-01, last_week: 2024-08-26}\n"
        "robust_scale: 1.4826\n"
        "main: {threshold: 3, baseline_weeks: 8, log_offset: 1,"
        " new_article_quarantine_weeks: 8}\n"
        "grid: {threshold: [3], baseline_weeks: [8], log_offset: [1, 0],"
        " new_article_quarantine_weeks: [8, 0]}\n",
        encoding="utf-8",
    )
    return interim, topics, cfg


def _hashes(d: Path) -> dict[str, str]:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(d.iterdir())
        if p.is_file()
    }


def test_build_end_to_end_and_reproducible(tmp_path: Path):
    interim, topics_path, cfg_path = _fixture(tmp_path)
    cfg = at.load_config(cfg_path)
    topics = wikimedia.load_topics(topics_path)
    at.build(interim, topics, cfg)
    first = _hashes(interim)
    at.build(interim, topics, cfg)
    assert _hashes(interim) == first

    weekly = pq.read_table(interim / at.WEEKLY_FILE).to_pylist()
    assert {r["topic_id"] for r in weekly} == {"ta", "tb"}
    ta = [r for r in weekly if r["topic_id"] == "ta" and r["log_offset"] == 1]
    # A2 は 2024-03-13（水）にできた。その週は1記事名、翌週から2記事名。
    by_week = {r["week"]: r for r in ta}
    assert by_week[D(2024, 3, 11)]["n_articles"] == 1
    assert by_week[D(2024, 3, 18)]["n_articles"] == 2
    # 2月の B1 は0で、欠測ではない。
    tb0 = [
        r
        for r in weekly
        if r["topic_id"] == "tb" and r["log_offset"] == 0 and r["week"].month == 2
    ]
    assert tb0 and all(r["views"] == 0 for r in tb0 if r["week"] <= D(2024, 2, 19))
    assert {r["missing_reason"] for r in tb0 if r["views"] == 0} == {
        at.REASON_ZERO_VIEWS
    }

    shocks = pq.read_table(interim / at.SHOCKS_FILE).to_pylist()
    main = [r for r in shocks if r["is_main"] and r["topic_id"] == "ta"]
    main_weeks = [r["week"] for r in main]
    assert main_weeks == [D(2024, 5, 20)]
    # 記事名が加わった週（3/18）は段差でショックに見える。条件4があれば検出しない。
    q0 = {
        r["week"]
        for r in shocks
        if r["spec"] == "t3_b8_o1_q0" and r["topic_id"] == "ta"
    }
    assert D(2024, 3, 18) in q0
    assert not [w for w in main_weeks if D(2024, 3, 18) <= w < D(2024, 5, 13)]
    # 基準の中央値と中央絶対偏差は、週次の表の A から計算し直した値と一致する。
    a_by_week = {r["week"]: r["attention"] for r in ta}
    for r in main:
        base = [a_by_week[r["week"] - dt.timedelta(weeks=k)] for k in range(1, 9)]
        med = sorted(base)[3] / 2 + sorted(base)[4] / 2
        assert r["baseline_median"] == pytest.approx(med)
        assert r["z"] == pytest.approx(
            (r["attention"] - med) / (SCALE * r["baseline_mad"])
        )

    ta_rows = pq.read_table(interim / at.TOPIC_ARTICLES_FILE).to_pylist()
    a2 = next(r for r in ta_rows if r["article"] == "A2")
    assert a2["first_included_week"] == D(2024, 3, 18)
    assert a2["added_after_start"] is True


def test_plot_writes_one_file_per_topic(tmp_path: Path):
    pytest.importorskip("matplotlib")
    interim, topics_path, cfg_path = _fixture(tmp_path)
    cfg = at.load_config(cfg_path)
    topics = wikimedia.load_topics(topics_path)
    at.build(interim, topics, cfg)
    out = tmp_path / "fig"
    paths = at.plot(interim, out, topics, cfg)
    assert sorted(p.name for p in paths) == ["ta.png", "tb.png"]
    assert all(p.stat().st_size > 0 for p in paths)
