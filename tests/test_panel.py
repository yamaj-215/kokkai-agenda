import csv
import json
import math
from datetime import date, timedelta

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from kokkai_agenda import panel

W1 = date(2020, 1, 6)  # 分析期間の最初の週（月曜）
WEEKS = [W1 + timedelta(weeks=i) for i in range(3)]
DAYS = [W1 + timedelta(days=i) for i in range(21)]
TOPICS = ("a", "b", "c")


# ---------------------------------------------------------------- 会期


def _sessions(tmp_path, rows):
    path = tmp_path / "sessions.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session", "kind", "convened", "ended", "dissolved"])
        w.writerows(rows)
    return panel.load_sessions(path)


def test_session_bounds_are_inclusive(tmp_path):
    ss = _sessions(tmp_path, [(1, "常会", "2020-01-20", "2020-06-17", 0)])
    assert panel.session_status(date(2020, 1, 20), ss).session.session == 1
    assert panel.session_status(date(2020, 6, 17), ss).session.session == 1
    assert panel.session_status(date(2020, 1, 19), ss).session is None
    assert panel.session_status(date(2020, 6, 18), ss).session is None
    assert not panel.session_status(date(2020, 6, 18), ss).dissolution_gap


def test_session_without_end_runs_on(tmp_path):
    ss = _sessions(
        tmp_path,
        [
            (1, "常会", "2020-01-20", "2020-06-17", 0),
            (2, "臨時会", "2020-10-05", "", 0),
        ],
    )
    st = panel.session_status(date(2031, 1, 1), ss)
    assert st.session.session == 2 and st.session.kind == "臨時会"
    assert panel.session_status(date(2020, 10, 4), ss).session is None


def test_dissolution_gap(tmp_path):
    ss = _sessions(
        tmp_path,
        [
            (1, "臨時会", "2017-09-28", "2017-09-28", 1),
            (2, "特別会", "2017-11-01", "2017-12-09", 0),
        ],
    )
    # 解散の日は会期中で、解散の期間には入れない。
    day = panel.session_status(date(2017, 9, 28), ss)
    assert day.session.session == 1 and not day.dissolution_gap
    # 解散の翌日から召集の前日までが解散の期間。
    for d in (date(2017, 9, 29), date(2017, 10, 31)):
        st = panel.session_status(d, ss)
        assert st.session is None and st.dissolution_gap
    # 召集の日は会期中。
    conv = panel.session_status(date(2017, 11, 1), ss)
    assert conv.session.session == 2 and not conv.dissolution_gap
    # 解散でない閉会のあとは、解散の期間ではない。
    assert not panel.session_status(date(2017, 12, 10), ss).dissolution_gap


def test_overlapping_sessions_rejected(tmp_path):
    with pytest.raises(ValueError):
        _sessions(
            tmp_path,
            [
                (1, "常会", "2020-01-20", "2020-06-17", 0),
                (2, "臨時会", "2020-06-17", "", 0),
            ],
        )


# ---------------------------------------------------------------- 作り物の入力


def _write(table, path):
    pq.write_table(table, path, compression="zstd")


def make_inputs(tmp_path, n_match_a_w2=3):
    data = tmp_path / "data"
    interim = data / "interim"
    interim.mkdir(parents=True)

    # 国会側。2週目は会議がない（件数は0、割合は null）。
    weekly = []
    daily = []
    for t in TOPICS:
        for i, w in enumerate(WEEKS):
            meeting = i != 1
            days = [w + timedelta(days=k) for k in range(7)]
            per_day = []
            for d in days:
                held = meeting and d.weekday() == 1  # 火曜だけ会議
                n_all = 100 if held else 0
                if held and t == "a" and i == 2:
                    nm = n_match_a_w2
                elif held and t == "b":
                    nm = 2
                else:
                    nm = 0
                per_day.append((d, held, nm, n_all))
                daily.append(
                    {
                        "topic_id": t,
                        "date": d,
                        "week_start": w,
                        "n_match": nm,
                        "n_chars_match": nm * 10,
                        "n_meetings_touched": 1 if nm else 0,
                        "n_meetings": 1 if held else 0,
                        "n_speeches_all": n_all,
                        "n_speeches_substantive": None,
                        "n_chars_substantive": None,
                        "share_speeches_all": nm / n_all if held else None,
                        "share_speeches_substantive": None,
                        "share_chars": None,
                        "share_meetings": (1 if nm else 0) if held else None,
                    }
                )
            nm = sum(x[2] for x in per_day)
            n_all = sum(x[3] for x in per_day)
            nmeet = sum(x[1] for x in per_day)
            weekly.append(
                {
                    "topic_id": t,
                    "week_start": w,
                    "n_meeting_days": nmeet,
                    "n_match": nm,
                    "n_chars_match": nm * 10,
                    "n_meetings_touched": 1 if nm else 0,
                    "n_meetings": nmeet,
                    "n_speeches_all": n_all,
                    "n_speeches_substantive": None,
                    "n_chars_substantive": None,
                    "share_speeches_all": nm / n_all if n_all else None,
                    "share_speeches_substantive": None,
                    "share_chars": None,
                    "share_meetings": (1 if nm else 0) / nmeet if nmeet else None,
                }
            )
    from kokkai_agenda import diet_index as di

    _write(pa.Table.from_pylist(weekly, di.WEEKLY_SCHEMA), interim / di.WEEKLY_FILE)
    _write(pa.Table.from_pylist(daily, di.DAILY_SCHEMA), interim / di.DAILY_FILE)

    # 閲覧数。丙は2020-01-15（水曜）に初版がある。c の記事は丙だけ。
    first = date(2020, 1, 1)
    last = date(2020, 2, 5)
    pv = []
    d = first
    while d <= last:
        pv.append(("甲", d, 10))
        pv.append(("乙", d, 0))
        pv.append(("丙", d, None if d < date(2020, 1, 15) else 4))
        d += timedelta(days=1)
    _write(
        pa.table(
            {
                "article": [r[0] for r in pv],
                "date": [r[1] for r in pv],
                "views": pa.array([r[2] for r in pv], pa.int64()),
            }
        ),
        interim / "pageviews_daily.parquet",
    )
    agg_days = sorted({r[1] for r in pv})
    _write(
        pa.table(
            {"date": agg_days, "views": pa.array([1000] * len(agg_days), pa.int64())}
        ),
        interim / "pageviews_aggregate_daily.parquet",
    )

    # 注目の週次の表（中身はこのテストでは作り物でよい。パネルは写すだけ）。
    from kokkai_agenda import attention as at

    aw = []
    for t in TOPICS:
        for off in (1, 0):
            for i, w in enumerate(WEEKS):
                missing = t == "c" and i < 2
                aw.append(
                    {
                        "topic_id": t,
                        "week": w,
                        "log_offset": off,
                        "attention": None if missing else -5.0 - i - off,
                        "views": None if missing else 70,
                        "total_views": 7000,
                        "n_articles": 0 if missing else 1,
                        "missing_reason": "no_article" if missing else None,
                    }
                )
    _write(pa.Table.from_pylist(aw, at.WEEKLY_SCHEMA), interim / at.WEEKLY_FILE)

    def shock(spec, t, w, z, is_main, in_period):
        return {
            "spec": spec,
            "topic_id": t,
            "week": w,
            "z": z,
            "attention": -5.0,
            "baseline_median": -6.0,
            "baseline_mad": 0.1,
            "threshold": 3.0,
            "baseline_weeks": 8,
            "log_offset": 1,
            "new_article_quarantine_weeks": 8,
            "is_main": is_main,
            "in_period": in_period,
        }

    shocks = [
        shock("t3_b8_o1_q8", "a", WEEKS[2], 5.0, True, True),
        shock("t3_b8_o1_q8", "b", WEEKS[0], 9.0, True, True),
        shock("t3_b8_o1_q8", "b", date(2020, 3, 2), 50.0, True, False),
        shock("t4_b8_o1_q8", "b", WEEKS[0], 9.0, False, True),
    ]
    _write(pa.Table.from_pylist(shocks, at.SHOCK_SCHEMA), interim / at.SHOCKS_FILE)

    topics = tmp_path / "topics.yaml"
    topics.write_text(
        yaml.safe_dump(
            [
                {
                    "id": "a",
                    "name": "論点A",
                    "field": "分野1",
                    "status": "approved",
                    "wiki_articles": ["甲"],
                    "validation": True,
                },
                {
                    "id": "b",
                    "name": "論点B",
                    "field": "分野2",
                    "status": "approved",
                    "wiki_articles": ["乙"],
                    "main_analysis": False,
                },
                {
                    "id": "c",
                    "name": "論点C",
                    "field": "分野2",
                    "status": "approved",
                    "wiki_articles": ["丙"],
                },
                {
                    "id": "z",
                    "name": "不採用",
                    "field": "分野2",
                    "status": "rejected",
                    "wiki_articles": ["甲"],
                },
            ],
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    shocks_cfg = tmp_path / "shocks.yaml"
    shocks_cfg.write_text(
        yaml.safe_dump(
            {
                "period": {"first_week": WEEKS[0], "last_week": WEEKS[-1]},
                "robust_scale": 1.4826,
                "main": {
                    "threshold": 3,
                    "baseline_weeks": 8,
                    "log_offset": 1,
                    "new_article_quarantine_weeks": 8,
                },
                "grid": {
                    "threshold": [3, 4],
                    "baseline_weeks": [8],
                    "log_offset": [1],
                    "new_article_quarantine_weeks": [8],
                },
            }
        ),
        encoding="utf-8",
    )
    sessions = tmp_path / "sessions.csv"
    sessions.write_text(
        "session,kind,convened,ended,dissolved\n"
        "1,臨時会,2020-01-01,2020-01-08,1\n"
        "2,特別会,2020-01-20,,0\n",
        encoding="utf-8",
    )
    triggers = tmp_path / "triggers.csv"
    with triggers.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "topic_id", "week_start", "category"])
        w.writerow([1, "b", WEEKS[0].isoformat(), "災害・事故"])
        w.writerow([2, "a", WEEKS[2].isoformat(), "不明"])
    return {
        "data_dir": data,
        "topics_path": topics,
        "shocks_path": shocks_cfg,
        "sessions_path": sessions,
        "triggers_path": triggers,
    }


def _build(paths, out, **kw):
    return panel.run_build(
        paths["data_dir"],
        out,
        topics_path=paths["topics_path"],
        shocks_path=paths["shocks_path"],
        sessions_path=paths["sessions_path"],
        triggers_path=paths["triggers_path"],
        today=date(2026, 11, 15),
        **kw,
    )


def _rows(path):
    return pq.read_table(path).to_pylist()


# ---------------------------------------------------------------- パネル


def test_weekly_panel(tmp_path):
    paths = make_inputs(tmp_path)
    out = tmp_path / "frozen"
    result, check = _build(paths, out)
    assert result == "written"
    rows = _rows(out / panel.WEEKLY_FILE)
    assert len(rows) == 3 * 3
    assert [r["topic_id"] for r in rows[::3]] == ["a", "b", "c"]
    by = {(r["topic_id"], r["week_start"]): r for r in rows}

    # 主分析の印。記載がなければ主分析に入る。
    assert by[("a", W1)]["main_analysis"] and by[("a", W1)]["validation"]
    assert not by[("b", W1)]["main_analysis"]
    assert by[("c", W1)]["main_analysis"] and not by[("c", W1)]["validation"]
    assert check["n_topics"] == 3 and check["n_topics_main_analysis"] == 2

    # 会議のない週は Y が欠測で、0で埋めない。件数は0のまま。
    r = by[("a", WEEKS[1])]
    assert r["n_meeting_days"] == 0 and r["y_per_1000"] is None and r["n_match"] == 0
    # 会議があって一致が0なら Y は0。
    assert by[("a", WEEKS[0])]["y_per_1000"] == 0.0
    assert by[("a", WEEKS[2])]["y_per_1000"] == pytest.approx(30.0)
    assert check["y_missing_weeks_total"] == 3

    # 注目の欠測はそのまま。
    assert by[("c", W1)]["attention"] is None
    assert by[("c", W1)]["attention_missing_reason"] == "no_article"
    assert by[("a", W1)]["attention"] == -6.0

    # ショックと分類。分析期間外のショックと、主仕様でないショックは入らない。
    assert by[("b", W1)]["shock_main"] and by[("b", W1)]["shock_z"] == 9.0
    assert by[("b", W1)]["trigger_category"] == "災害・事故"
    assert by[("b", W1)]["trigger_outside_politics"] is True
    assert by[("a", WEEKS[2])]["trigger_outside_politics"] is False  # 不明は入れない
    assert not by[("a", W1)]["shock_main"] and by[("a", W1)]["shock_z"] is None
    assert by[("a", W1)]["trigger_category"] is None
    assert check["main_shocks_weekly"] == 2 and check["main_shocks_main_analysis"] == 1

    # 会期。1週目の月曜は第1回の会期中、2週目は解散の期間、3週目は第2回（終了日なし）。
    assert by[("a", WEEKS[0])]["in_session"] and by[("a", WEEKS[0])]["session"] == 1
    assert (
        by[("a", WEEKS[1])]["dissolution_gap"] and not by[("a", WEEKS[1])]["in_session"]
    )
    assert by[("a", WEEKS[2])]["session_kind"] == "特別会"
    assert check["in_session_weeks"] == 2 and check["dissolution_gap_weeks"] == 1

    assert all(v == 0 for v in check["mismatch_vs_source"].values())
    assert all(v == 0 for v in check["mismatch_daily_sum_vs_weekly"].values())


def test_daily_panel(tmp_path):
    paths = make_inputs(tmp_path)
    out = tmp_path / "frozen"
    _build(paths, out)
    rows = _rows(out / panel.DAILY_FILE)
    assert len(rows) == 3 * 21
    by = {(r["topic_id"], r["date"]): r for r in rows}
    # 丙は初版の日（水曜）から入る。その前は A が欠測。
    assert by[("c", date(2020, 1, 14))]["attention"] is None
    assert by[("c", date(2020, 1, 14))]["attention_missing_reason"] == "no_article"
    r = by[("c", date(2020, 1, 15))]
    assert r["n_articles"] == 1 and r["views"] == 4
    assert r["attention"] == pytest.approx(math.log(5 / 1000))
    # 閲覧0の日は0で、A は log(1/T)。
    assert by[("b", W1)]["views"] == 0
    # 会議の有無と会期。
    assert by[("a", date(2020, 1, 7))]["had_meeting"]
    assert not by[("a", date(2020, 1, 8))]["had_meeting"]
    assert by[("a", date(2020, 1, 8))]["in_session"]
    assert not by[("a", date(2020, 1, 9))]["in_session"]


def test_shock_table_keeps_period_rows(tmp_path):
    paths = make_inputs(tmp_path)
    out = tmp_path / "frozen"
    _build(paths, out)
    rows = _rows(out / panel.SHOCKS_FILE)
    assert len(rows) == 3 and all(r["in_period"] for r in rows)


def test_triggers_must_match_top_shocks(tmp_path):
    paths = make_inputs(tmp_path)
    with paths["triggers_path"].open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "topic_id", "week_start", "category"])
        w.writerow([1, "a", WEEKS[2].isoformat(), "不明"])
        w.writerow([2, "b", WEEKS[0].isoformat(), "災害・事故"])
    with pytest.raises(ValueError):
        _build(paths, tmp_path / "frozen")


def test_deterministic_bytes(tmp_path):
    paths = make_inputs(tmp_path)
    _build(paths, tmp_path / "o1")
    _build(paths, tmp_path / "o2")
    for name in (panel.WEEKLY_FILE, panel.DAILY_FILE, panel.SHOCKS_FILE):
        assert (tmp_path / "o1" / name).read_bytes() == (
            tmp_path / "o2" / name
        ).read_bytes()
    m = json.loads((tmp_path / "o1" / panel.MANIFEST_FILE).read_text(encoding="utf-8"))
    assert m["n_topics"] == 3 and m["n_topics_main_analysis"] == 2
    assert [o["file"] for o in m["outputs"]] == [
        panel.WEEKLY_FILE,
        panel.DAILY_FILE,
        panel.SHOCKS_FILE,
    ]
    assert all(len(i["sha256"]) == 64 for i in m["inputs"])


def test_frozen_version_is_not_overwritten(tmp_path):
    paths = make_inputs(tmp_path)
    out = tmp_path / "frozen"
    _build(paths, out)
    before = (out / panel.WEEKLY_FILE).read_bytes()
    manifest = (out / panel.MANIFEST_FILE).read_bytes()

    # 同じ入力なら何も書き換えない。
    result, _ = _build(paths, out)
    assert result == "unchanged"
    assert (out / panel.MANIFEST_FILE).read_bytes() == manifest

    # 入力が変わると止まり、ファイルは元のまま。
    tmp2 = tmp_path / "second"
    tmp2.mkdir()
    changed = make_inputs(tmp2, n_match_a_w2=7)
    with pytest.raises(panel.FrozenMismatch) as e:
        _build(changed, out)
    assert "n_match" in str(e.value)
    assert (out / panel.WEEKLY_FILE).read_bytes() == before

    # --force なら上書きする。
    result, _ = _build(changed, out, force=True)
    assert result == "written"
    assert (out / panel.WEEKLY_FILE).read_bytes() != before
