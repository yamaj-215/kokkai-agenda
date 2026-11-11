import datetime as dt
import json

import httpx
import pytest

from kokkai_agenda import wikimedia as wm

UA = "test-tool/0.0 (https://example.org/contact)"
D1 = dt.date(2016, 1, 1)
D2 = dt.date(2016, 1, 3)


class FakeTime:
    """sleep が時計を進める。実際には眠らない。"""

    def __init__(self) -> None:
        self.t = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


def make_fetcher(handler, ft=None, **kw):
    ft = ft or FakeTime()
    f = wm.Fetcher(
        UA,
        transport=httpx.MockTransport(handler),
        sleep=ft.sleep,
        clock=ft.clock,
        **kw,
    )
    return f, ft


def pv_body(article="x", days=(("20160101", 5),)):
    return {
        "items": [
            {"article": article, "timestamp": f"{d}00", "views": v} for d, v in days
        ]
    }


def test_user_agent_required():
    with pytest.raises(wm.UserAgentError):
        wm.get_user_agent({})
    with pytest.raises(wm.UserAgentError):
        wm.get_user_agent({"KA_USER_AGENT": "  "})
    assert wm.get_user_agent({"KA_USER_AGENT": UA}) == UA


def test_main_stops_before_any_request_without_user_agent(monkeypatch, capsys):
    monkeypatch.delenv("KA_USER_AGENT", raising=False)

    def boom(*a, **k):
        raise AssertionError("送信してはいけない")

    monkeypatch.setattr(httpx.Client, "get", boom)
    assert wm.main(["aggregate"]) == 2
    assert "KA_USER_AGENT" in capsys.readouterr().err


def test_user_agent_header_sent():
    seen = []

    def handler(req):
        seen.append(req.headers["user-agent"])
        return httpx.Response(200, json={})

    f, _ = make_fetcher(handler)
    f.get("https://example.org/")
    assert seen == [UA]


def test_interval_below_one_second_rejected():
    with pytest.raises(ValueError):
        wm.Fetcher(UA, interval=0.5)


def test_interval_between_requests():
    stamps = []
    ft = FakeTime()

    def handler(req):
        stamps.append(ft.clock())
        ft.t += 0.3  # 応答に時間がかかった
        return httpx.Response(200, json={})

    f, _ = make_fetcher(handler, ft)
    for _ in range(3):
        f.get("https://example.org/")
    done = [s + 0.3 for s in stamps]
    gaps = [stamps[i + 1] - done[i] for i in range(2)]
    assert all(g >= 1.0 - 1e-9 for g in gaps)


def test_429_uses_retry_after_and_widens_interval():
    calls = []

    def handler(req):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "7"})
        return httpx.Response(200, json={})

    f, ft = make_fetcher(handler)
    resp, attempts = f.get("https://example.org/")
    assert resp.status_code == 200 and attempts == 2
    assert 7.0 in ft.sleeps
    assert f.retries_429 == 1
    assert f.interval == 2.0


def test_429_without_retry_after_waits_five_seconds():
    n = []

    def handler(req):
        n.append(1)
        return httpx.Response(429 if len(n) == 1 else 200, json={})

    f, ft = make_fetcher(handler)
    f.get("https://example.org/")
    assert wm.FALLBACK_RETRY_AFTER in ft.sleeps


def test_5xx_backs_off_then_gives_up_after_five_retries():
    n = []

    def handler(req):
        n.append(1)
        return httpx.Response(503)

    f, ft = make_fetcher(handler)
    with pytest.raises(wm.FetchError):
        f.get("https://example.org/")
    assert len(n) == 6  # 最初の1回と再試行5回
    backoffs = [s for s in ft.sleeps if s >= 2.0]
    assert backoffs == [2.0, 4.0, 8.0, 16.0, 32.0]


def test_timeout_is_retried():
    n = []

    def handler(req):
        n.append(1)
        if len(n) < 3:
            raise httpx.ReadTimeout("t", request=req)
        return httpx.Response(200, json={})

    f, _ = make_fetcher(handler)
    resp, attempts = f.get("https://example.org/")
    assert resp.status_code == 200 and attempts == 3


def test_other_4xx_stops_without_retry():
    n = []

    def handler(req):
        n.append(1)
        return httpx.Response(400, text="bad")

    f, _ = make_fetcher(handler)
    with pytest.raises(wm.FetchError):
        f.get("https://example.org/")
    assert len(n) == 1


@pytest.mark.parametrize(
    "title, encoded",
    [
        ("消費税", "%E6%B6%88%E8%B2%BB%E7%A8%8E"),
        (
            "日本における同性結婚",
            "%E6%97%A5%E6%9C%AC%E3%81%AB%E3%81%8A%E3%81%91%E3%82%8B%E5%90%8C%E6%80%A7%E7%B5%90%E5%A9%9A",
        ),
        ("Foo bar", "Foo_bar"),
        ("AC/DC", "AC%2FDC"),
        ("ミニ (自動車)", "%E3%83%9F%E3%83%8B_%28%E8%87%AA%E5%8B%95%E8%BB%8A%29"),
        ("100%", "100%25"),
    ],
)
def test_encode_title(title, encoded):
    assert wm.encode_title(title) == encoded


def test_slash_stays_encoded_on_the_wire():
    raw = []

    def handler(req):
        raw.append(req.url.raw_path.decode())
        return httpx.Response(200, json=pv_body())

    f, _ = make_fetcher(handler)
    f.get(wm.article_url("AC/DC", D1, D2))
    assert "/user/AC%2FDC/daily/20160101/20160103" in raw[0]


def test_urls():
    assert wm.aggregate_url(D1, D2).endswith(
        "/aggregate/ja.wikipedia/all-access/user/daily/20160101/20160103"
    )
    assert wm.top_url(dt.date(2026, 11, 3)).endswith(
        "/top/ja.wikipedia/all-access/2026/11/03"
    )


def test_404_recorded_as_missing_and_run_continues(tmp_path):
    def handler(req):
        if "%E6%B6%88" in req.url.path or "/%E6%B6%88" in req.url.raw_path.decode():
            return httpx.Response(404, json={"detail": "no data"})
        return httpx.Response(200, json=pv_body("b", (("20160102", 9),)))

    f, _ = make_fetcher(handler)
    store = wm.RawStore(tmp_path)
    topics = [wm.Topic("t", "T", ("消費税", "物価"))]
    s = wm.Summary()
    wm.fetch_articles(f, store, topics, D1, D2, s)
    assert s.fetched == 2 and s.not_found == 1
    recs = {r["condition"]["article"]: r for r in store.records.values()}
    assert recs["消費税"]["status"] == 404 and recs["消費税"]["items"] == 0
    assert recs["消費税"]["warnings"]
    # 欠測はゼロで埋めない。生の応答のまま。
    assert recs["物価"]["items"] == 1
    assert recs["物価"]["first_date"] == "2016-01-02"
    body = json.loads(store.read(recs["物価"]["id"]))
    assert len(body["items"]) == 1
    assert any("消費税" in w for w in s.warnings)


def test_resume_skips_fetched(tmp_path):
    n = []

    def handler(req):
        n.append(1)
        return httpx.Response(200, json=pv_body())

    topics = [wm.Topic("t", "T", ("a", "b"))]
    f, _ = make_fetcher(handler)
    wm.fetch_articles(f, wm.RawStore(tmp_path), topics, D1, D2, wm.Summary())
    assert len(n) == 2
    # 新しい取得器・新しい保存器で再開しても取り直さない
    f2, _ = make_fetcher(handler)
    s = wm.Summary()
    wm.fetch_articles(f2, wm.RawStore(tmp_path), topics, D1, D2, s)
    assert len(n) == 2 and s.skipped == 2 and s.fetched == 0


def test_resume_refetches_when_raw_file_missing(tmp_path):
    n = []

    def handler(req):
        n.append(1)
        return httpx.Response(200, json=pv_body())

    topics = [wm.Topic("t", "T", ("a",))]
    f, _ = make_fetcher(handler)
    store = wm.RawStore(tmp_path)
    wm.fetch_articles(f, store, topics, D1, D2, wm.Summary())
    next(tmp_path.glob("per-article/*.json")).unlink()
    wm.fetch_articles(f, wm.RawStore(tmp_path), topics, D1, D2, wm.Summary())
    assert len(n) == 2


def test_truncated_manifest_line_is_ignored(tmp_path):
    (tmp_path / "manifest.jsonl").write_text('{"id": "x", "path"', encoding="utf-8")
    assert wm.RawStore(tmp_path).records == {}


def test_raw_body_saved_unmodified(tmp_path):
    payload = b'{"items":[{"timestamp":"2016010100","views":1}]}'

    def handler(req):
        return httpx.Response(200, content=payload)

    f, _ = make_fetcher(handler)
    store = wm.RawStore(tmp_path)
    wm.fetch_aggregate(f, store, D1, D2, wm.Summary())
    (path,) = tmp_path.glob("aggregate/*.json")
    assert path.read_bytes() == payload
    assert not list(tmp_path.glob("**/*.tmp"))


def test_aggregate_warns_on_missing_days(tmp_path):
    f, _ = make_fetcher(lambda r: httpx.Response(200, json=pv_body()))
    s = wm.Summary()
    wm.fetch_aggregate(f, wm.RawStore(tmp_path), D1, D2, s)
    assert s.warnings and "3日" in s.warnings[0]


def test_top_one_request_per_day(tmp_path):
    urls = []

    def handler(req):
        urls.append(req.url.path)
        return httpx.Response(
            200, json={"items": [{"articles": [{"article": "a", "views": 1}]}]}
        )

    f, _ = make_fetcher(handler)
    store = wm.RawStore(tmp_path)
    wm.fetch_top(f, store, dt.date(2026, 11, 1), dt.date(2026, 11, 3), wm.Summary())
    assert len(urls) == 3 and urls[0].endswith("/2026/11/01")
    assert all(r["items"] == 1 for r in store.records.values())


def test_load_topics_only_approved(tmp_path):
    p = tmp_path / "t.yaml"
    p.write_text(
        "- {id: a, name: A, wiki_articles: [x, y], status: approved}\n"
        "- {id: b, name: B, wiki_articles: [z], status: rejected}\n"
        "- {id: c, name: C, wiki_articles: [y, w], status: approved}\n",
        encoding="utf-8",
    )
    topics = wm.load_topics(p)
    assert [t.id for t in topics] == ["a", "c"]
    assert wm.unique_articles(topics) == ["x", "y", "w"]


def mw_response(pages, redirects=(), normalized=()):
    return {
        "query": {
            "normalized": [{"from": a, "to": b} for a, b in normalized],
            "redirects": [{"from": a, "to": b} for a, b in redirects],
            "pages": pages,
        }
    }


def codes(result, article):
    return result["articles"][article]["warnings"]


def test_analyze_status_warnings():
    topics = [
        wm.Topic("t1", "T1", ("現在", "転送元", "外へ転送", "無い", "曖昧")),
        wm.Topic("t2", "T2", ("旧名", "新名")),
    ]
    resp = mw_response(
        pages=[
            {"title": "現在", "pageid": 1},
            {"title": "無い", "missing": True},
            {"title": "外部", "pageid": 2},
            {"title": "曖昧", "pageid": 3, "pageprops": {"disambiguation": ""}},
            {"title": "新名", "pageid": 4},
        ],
        redirects=[("転送元", "現在"), ("外へ転送", "外部"), ("旧名", "新名")],
    )
    r = wm.analyze_status(topics, [resp])
    assert codes(r, "現在") == []
    assert codes(r, "転送元") == []  # 転送先が一覧にある
    assert codes(r, "外へ転送") == ["redirect_target_not_listed"]
    assert codes(r, "無い") == ["missing"]
    assert codes(r, "曖昧") == ["disambiguation"]
    # 先頭の「現在の記事名」が転送になっている
    assert codes(r, "旧名") == ["renamed"]
    assert r["articles"]["旧名"]["redirect_to"] == "新名"
    assert len(r["warnings"]) == 4


def test_analyze_status_normalized_title_and_double_redirect():
    topics = [wm.Topic("t", "T", ("foo_bar", "a"))]
    resp = mw_response(
        pages=[{"title": "Baz", "pageid": 1}],
        redirects=[("a", "b"), ("b", "Baz")],
        normalized=[("foo_bar", "foo bar")],
    )
    resp["query"]["pages"].append({"title": "foo bar", "pageid": 9})
    r = wm.analyze_status(topics, [resp])
    assert r["articles"]["foo_bar"]["exists"] is True
    assert r["articles"]["a"]["exists"] is True
    assert codes(r, "a") == ["redirect_target_not_listed"]


def test_run_check_batches_writes_status_and_resumes(tmp_path):
    names = tuple(f"n{i}" for i in range(120))
    topics = [wm.Topic("t", "T", names)]
    seen = []

    def handler(req):
        titles = req.url.params["titles"].split("|")
        seen.append(len(titles))
        pages = [{"title": t, "pageid": 1} for t in titles if t != "n3"]
        pages.append({"title": "n3", "missing": True})
        return httpx.Response(200, json=mw_response(pages))

    now = lambda: dt.datetime(2026, 11, 11, tzinfo=dt.UTC)  # noqa: E731
    f, _ = make_fetcher(handler)
    store = wm.RawStore(tmp_path)
    s = wm.Summary()
    wm.run_check(f, store, topics, s, now=now)
    assert seen == [50, 50, 20]
    assert any("n3" in w and "missing" in w for w in s.warnings)
    saved = json.loads((tmp_path / "status" / "article_status.json").read_text("utf-8"))
    assert saved["warnings"][0]["code"] == "missing"
    # 同じ日の再実行は取り直さない
    s2 = wm.Summary()
    wm.run_check(f, wm.RawStore(tmp_path), topics, s2, now=now)
    assert seen == [50, 50, 20] and s2.skipped == 3
    assert (tmp_path / "status").exists()


def test_404_is_retried_on_next_run_and_replaced_by_200(tmp_path):
    answers = [404, 200]
    n = []

    def handler(req):
        n.append(1)
        if answers[len(n) - 1] == 404:
            return httpx.Response(404, json={"detail": "not loaded"})
        return httpx.Response(200, json=pv_body("a", (("20160102", 3),)))

    day = dt.date(2026, 11, 10)
    f, _ = make_fetcher(handler)
    store = wm.RawStore(tmp_path)
    wm.fetch_top(f, store, day, day, wm.Summary())
    assert not store.done("top-20261110")

    s = wm.Summary()
    wm.fetch_top(f, wm.RawStore(tmp_path), day, day, s)
    assert len(n) == 2 and s.fetched == 1 and s.skipped == 0
    store2 = wm.RawStore(tmp_path)
    assert store2.done("top-20261110")
    assert store2.records["top-20261110"]["status"] == 200
    assert json.loads(store2.read("top-20261110"))["items"]

    # 200 で保存済みなら、もう送らない
    wm.fetch_top(f, wm.RawStore(tmp_path), day, day, wm.Summary())
    assert len(n) == 2
