"""閲覧数の前処理のテスト。作り物の小さなデータだけを使う。"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import httpx
import pyarrow.parquet as pq
import pytest

from kokkai_agenda import preprocess_wiki as pw
from kokkai_agenda import wikimedia

D = dt.date
START, END = D(2024, 1, 1), D(2024, 1, 10)


def series(views: dict[dt.date, int], status: int = 200) -> pw.Series:
    return pw.Series(status, START, END, views)


# ---------------------------------------------------------------- 欠測と0


def test_before_first_revision_is_missing_not_zero():
    s = series({D(2024, 1, 1): 50, D(2024, 1, 4): 7, D(2024, 1, 8): 3})
    days = pw.calendar(START, END)
    got = pw.daily_values(s, D(2024, 1, 3), days)
    # 初版（1/3）より前は、閲覧の記録（1/1の50）があっても使わず欠測にする。
    assert got[:2] == [None, None]
    # 初版の日以降で応答にない日は0。
    assert got[2] == 0
    assert got[3] == 7
    assert got[4:7] == [0, 0, 0]
    assert got[7] == 3
    assert got[8:] == [0, 0]


def test_first_revision_day_itself_is_observed():
    s = series({D(2024, 1, 3): 9})
    got = pw.daily_values(s, D(2024, 1, 3), pw.calendar(START, END))
    assert got[1] is None
    assert got[2] == 9


def test_zero_and_missing_are_different_values():
    s = series({})
    got = pw.daily_values(s, D(2024, 1, 5), pw.calendar(START, END))
    assert got.count(None) == 4
    assert got.count(0) == 6


def test_page_without_first_revision_is_all_missing():
    s = series({D(2024, 1, 2): 5})
    assert set(pw.daily_values(s, None, pw.calendar(START, END))) == {None}


def test_days_outside_requested_period_are_missing():
    s = pw.Series(200, D(2024, 1, 3), D(2024, 1, 6), {D(2024, 1, 4): 1})
    got = pw.daily_values(s, D(2000, 1, 1), pw.calendar(START, END))
    assert got == [None, None, 0, 1, 0, 0, None, None, None, None]


def test_parse_series_404_is_empty_and_duplicates_fail():
    assert pw.parse_series(b"{}", 404, START, END).views == {}
    body = json.dumps(
        {
            "items": [
                {"timestamp": "2024010100", "views": 3},
                {"timestamp": "2024010100", "views": 4},
            ]
        }
    ).encode()
    with pytest.raises(pw.PageviewsDataError):
        pw.parse_series(body, 200, START, END)


# ---------------------------------------------------------------- 初版


def _rev_response(title: str, timestamp: str | None) -> dict:
    if timestamp is None:
        return {"query": {"pages": [{"ns": 0, "title": title, "missing": True}]}}
    return {
        "query": {
            "pages": [
                {
                    "pageid": 1,
                    "ns": 0,
                    "title": title,
                    "revisions": [{"revid": 10, "parentid": 0, "timestamp": timestamp}],
                }
            ]
        }
    }


def test_parse_first_revision():
    r = pw.parse_first_revision("A", _rev_response("A", "2004-05-05T23:59:59Z"))
    assert r.exists and r.date == D(2004, 5, 5)
    m = pw.parse_first_revision("B", _rev_response("B", None))
    assert not m.exists and m.date is None
    with pytest.raises(wikimedia.FetchError):
        pw.parse_first_revision("C", {"error": {"code": "x"}})


def test_request_has_no_redirects_and_asks_oldest_first():
    p = pw.first_revision_params("夫婦別姓/log20210630")
    assert "redirects" not in p
    assert p["rvdir"] == "newer" and p["rvlimit"] == "1"
    assert p["prop"] == "revisions" and p["titles"] == "夫婦別姓/log20210630"


def test_fetch_first_revisions_saves_raw_and_skips_done(tmp_path: Path):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        title = request.url.params["titles"]
        ts = None if title == "無い記事" else "2010-02-03T04:05:06Z"
        return httpx.Response(200, json=_rev_response(title, ts))

    fetcher = wikimedia.Fetcher(
        "test/0.1", transport=httpx.MockTransport(handler), sleep=lambda s: None
    )
    store = wikimedia.RawStore(tmp_path / pw.FIRST_REVISION_DIR)
    summary = wikimedia.Summary()
    pw.fetch_first_revisions(fetcher, store, ["記事", "無い記事"], summary)
    assert len(seen) == 2 and summary.fetched == 2
    assert all("redirects" not in r.url.params for r in seen)
    assert (tmp_path / pw.FIRST_REVISION_DIR / "manifest.jsonl").is_file()
    assert pw.load_first_revision(store, "記事").date == D(2010, 2, 3)
    assert not pw.load_first_revision(store, "無い記事").exists
    assert summary.warnings == ["無い記事: ページが存在しない"]

    again = wikimedia.Summary()
    pw.fetch_first_revisions(fetcher, store, ["記事", "無い記事"], again)
    assert len(seen) == 2 and again.skipped == 2
    fetcher.close()


def test_load_first_revision_without_raw_response_stops(tmp_path: Path):
    store = wikimedia.RawStore(tmp_path / pw.FIRST_REVISION_DIR)
    with pytest.raises(pw.PageviewsDataError):
        pw.load_first_revision(store, "未取得")


# ---------------------------------------------------------------- 上書き


def test_overrides_need_page_and_reason():
    ok = pw.load_overrides(
        {"first_revision_overrides": {"A": {"history_page": "A/old", "reason": "分離"}}}
    )
    assert ok["A"].history_page == "A/old"
    with pytest.raises(ValueError):
        pw.load_overrides(
            {"first_revision_overrides": {"A": {"history_page": "A/old"}}}
        )
    with pytest.raises(ValueError):
        pw.load_overrides({"first_revision_overrides": {"A": {"reason": "分離"}}})
    assert pw.load_overrides({}) == {}


def test_titles_to_fetch_adds_history_pages_without_duplicates():
    ov = {"A": pw.Override("A/old", "分離")}
    assert pw.titles_to_fetch(["A", "B", "A"], ov) == ["A", "A/old", "B"]


# ---------------------------------------------------------------- 表の組み立て


def _put_series(store: wikimedia.RawStore, name: str, views: dict[str, int]) -> None:
    body = json.dumps(
        {"items": [{"timestamp": f"{d}00", "views": v} for d, v in views.items()]}
    ).encode()
    store.save(
        f"per-article-{name}",
        f"per-article/{name}.json",
        body,
        {
            "kind": "per-article",
            "condition": {
                "article": name,
                "start": START.isoformat(),
                "end": END.isoformat(),
            },
            "status": 200,
        },
    )


def _put_first_rev(raw_wiki: Path, title: str, timestamp: str | None) -> None:
    store = wikimedia.RawStore(raw_wiki / pw.FIRST_REVISION_DIR)
    body = json.dumps(_rev_response(title, timestamp)).encode()
    store.save(
        pw.first_revision_id(title),
        f"{wikimedia._short_name(title)}.json",
        body,
        {"kind": "mw-first-revision", "status": 200},
    )


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    raw_wiki = tmp_path / "raw" / "wikimedia"
    store = wikimedia.RawStore(raw_wiki)
    _put_series(store, "古い記事", {"20240102": 5, "20240105": 8})
    _put_series(store, "新しい記事", {"20240102": 40, "20240106": 6})
    _put_series(store, "分離された記事", {"20240103": 2})
    _put_series(store, "存在しない記事", {"20240103": 2})
    # 全体の系列は 1/4 の日が応答にない
    agg = {f"2024010{d}": 100 * d for d in (1, 2, 3, 5, 6, 7, 8, 9)} | {
        "20240110": 1000
    }
    store.save(
        "aggregate-x",
        "aggregate/x.json",
        json.dumps(
            {"items": [{"timestamp": f"{d}00", "views": v} for d, v in agg.items()]}
        ).encode(),
        {
            "kind": "aggregate",
            "condition": {"start": START.isoformat(), "end": END.isoformat()},
            "status": 200,
        },
    )
    _put_first_rev(raw_wiki, "古い記事", "2005-01-01T00:00:00Z")
    _put_first_rev(raw_wiki, "新しい記事", "2024-01-05T10:00:00Z")
    _put_first_rev(raw_wiki, "分離された記事", "2024-01-03T00:00:00Z")
    _put_first_rev(raw_wiki, "分離された記事/log", "2003-03-03T00:00:00Z")
    _put_first_rev(raw_wiki, "存在しない記事", None)
    return tmp_path / "raw"


ARTICLES = ["古い記事", "新しい記事", "分離された記事", "存在しない記事"]
OVERRIDES = {"分離された記事": pw.Override("分離された記事/log", "履歴の分離")}


def _daily(out: Path) -> dict[tuple[str, dt.date], int | None]:
    rows = pq.read_table(out / pw.DAILY_FILE).to_pylist()
    return {(r["article"], r["date"]): r["views"] for r in rows}


def test_build_pageviews(raw, tmp_path):
    out = tmp_path / "out"
    report = pw.build_pageviews(raw, out, ARTICLES, OVERRIDES)
    d = _daily(out)

    # 古い記事: 初版は期間より前なので、期間の全体が観測日。応答にない日は0。
    assert d[("古い記事", D(2024, 1, 1))] == 0
    assert d[("古い記事", D(2024, 1, 2))] == 5
    assert d[("古い記事", D(2024, 1, 10))] == 0
    # 新しい記事: 初版 1/5 より前は欠測。1/2 の 40 は使わない。
    assert d[("新しい記事", D(2024, 1, 2))] is None
    assert d[("新しい記事", D(2024, 1, 4))] is None
    assert d[("新しい記事", D(2024, 1, 5))] == 0
    assert d[("新しい記事", D(2024, 1, 6))] == 6
    # 上書き: 分離先の初版（2003年）を使うので、全期間が観測日。
    assert d[("分離された記事", D(2024, 1, 1))] == 0
    assert d[("分離された記事", D(2024, 1, 3))] == 2
    # ページがない記事は全期間が欠測。
    assert all(v is None for (a, _), v in d.items() if a == "存在しない記事")

    assert len(d) == 4 * 10
    assert report["missing_page"] == ["存在しない記事"]
    assert report["daily_null_rows"] == 4 + 10
    assert report["overrides"]["分離された記事"]["first_revision_date"] == "2003-03-03"
    flagged = {r["article"]: r for r in report["views_before_first_revision"]}
    assert flagged["新しい記事"]["dropped_views"] == 40
    assert "存在しない記事" not in flagged  # 初版がないので対象外

    fr = {r["article"]: r for r in pq.read_table(out / pw.FIRST_REV_FILE).to_pylist()}
    assert fr["分離された記事"]["basis"] == "override"
    assert fr["分離された記事"]["own_page_first_revision_date"] == D(2024, 1, 3)
    assert fr["分離された記事"]["first_revision_date"] == D(2003, 3, 3)
    assert fr["新しい記事"]["dropped_days_before_first_revision"] == 1
    assert fr["古い記事"]["override_reason"] is None


def test_aggregate_does_not_fill_missing_day_with_zero(raw, tmp_path):
    out = tmp_path / "out"
    pw.build_pageviews(raw, out, ARTICLES, OVERRIDES)
    rows = {
        r["date"]: r["views"]
        for r in pq.read_table(out / pw.AGGREGATE_FILE).to_pylist()
    }
    assert len(rows) == 10
    assert rows[D(2024, 1, 4)] is None
    assert rows[D(2024, 1, 5)] == 500


def test_build_pageviews_is_reproducible(raw, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    pw.build_pageviews(raw, a, ARTICLES, OVERRIDES)
    pw.build_pageviews(raw, b, ARTICLES, OVERRIDES)
    for name in (pw.DAILY_FILE, pw.FIRST_REV_FILE, pw.AGGREGATE_FILE, pw.REPORT_FILE):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_missing_series_stops(raw, tmp_path):
    with pytest.raises(pw.PageviewsDataError):
        pw.build_pageviews(raw, tmp_path / "o", [*ARTICLES, "未取得"], OVERRIDES)
