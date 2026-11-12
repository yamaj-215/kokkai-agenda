import logging
from datetime import date

import httpx
import pytest

from kokkai_agenda import backfill, kokkai


def make_client(handler, store):
    return kokkai.KokkaiClient(
        "test-agent/0.0",
        transport=httpx.MockTransport(handler),
        sleep=lambda s: None,
        log=store.log,
    )


def page(start, total, n, nxt, key="speechRecord"):
    return {
        "numberOfRecords": total,
        "numberOfReturn": n,
        "startRecord": start,
        "nextRecordPosition": nxt,
        key: [{"speechID": f"X_{i:03d}", "speech": "作り物"} for i in range(n)],
    }


def test_runner_waits_and_retries_only_transient_errors():
    slept = []
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise kokkai.RetriesExhausted("混雑")

    runner = backfill.Runner(sleep=slept.append, wait_seconds=900)
    assert runner.unit("u", flaky, transient=(kokkai.RetriesExhausted,))
    assert slept == [900, 900]
    assert runner.done == 1 and runner.failed == []


def test_runner_gives_up_after_max_waits():
    def always():
        raise kokkai.RetriesExhausted("混雑")

    runner = backfill.Runner(sleep=lambda s: None, max_waits=2)
    assert not runner.unit("u", always, transient=(kokkai.RetriesExhausted,))
    assert runner.failed[0]["unit"] == "u"


def test_runner_does_not_wait_on_rejection():
    slept = []

    def rejected():
        raise kokkai.RequestRejected(400, "bad")

    runner = backfill.Runner(sleep=slept.append)
    assert not runner.unit("u", rejected, transient=(kokkai.RetriesExhausted,))
    assert slept == []


def test_runner_aborts_after_consecutive_failures():
    def rejected():
        raise kokkai.RequestRejected(400, "bad")

    runner = backfill.Runner(sleep=lambda s: None, max_consecutive=3)
    runner.unit("a", rejected)
    runner.unit("ok", lambda: None)  # 成功で連続の数え直し
    runner.unit("b", rejected)
    runner.unit("c", rejected)
    with pytest.raises(backfill.Aborted):
        runner.unit("d", rejected)
    assert len(runner.failed) == 4


def test_keywords_continue_after_one_year_fails(tmp_path):
    store = kokkai.Store(tmp_path)
    sent = []

    def handler(request):
        q = dict(request.url.params)
        sent.append((q["any"], q["from"]))
        if q["any"] == "甲" and q["from"] == "2016-01-01":
            body = {"message": "(19011)検索条件の入力に誤りがあります。", "details": []}
            return httpx.Response(400, json=body)
        return httpx.Response(200, json=page(1, 1, 1, None))

    client = make_client(handler, store)
    runner = backfill.Runner(sleep=lambda s: None)
    backfill.run_keywords(
        runner, client, store, ["甲", "乙"], date(2016, 1, 1), date(2017, 12, 31)
    )
    assert sent == [
        ("甲", "2016-01-01"),
        ("甲", "2017-01-01"),
        ("乙", "2016-01-01"),
        ("乙", "2017-01-01"),
    ]
    assert [f["unit"] for f in runner.failed] == ["keywords 甲 2016-01-01_2016-12-31"]
    assert runner.done == 3


def test_rerun_skips_saved_pages(tmp_path):
    store = kokkai.Store(tmp_path)
    sent = []

    def handler(request):
        sent.append(dict(request.url.params)["from"])
        return httpx.Response(200, json=page(1, 1, 1, None, "meetingRecord"))

    for _ in range(2):
        client = make_client(handler, store)
        backfill.run_meetings(
            backfill.Runner(sleep=lambda s: None),
            client,
            store,
            date(2026, 9, 1),
            date(2026, 10, 31),
        )
    assert sent == ["2026-09-01", "2026-10-01"]


def test_meeting_list_is_fetched_by_month(tmp_path):
    store = kokkai.Store(tmp_path)
    sent = []

    def handler(request):
        q = dict(request.url.params)
        sent.append((request.url.path, q["from"], q["until"], q["maximumRecords"]))
        return httpx.Response(200, json=page(1, 1, 1, None, "meetingRecord"))

    client = make_client(handler, store)
    runner = backfill.Runner(sleep=lambda s: None)
    backfill.run_meeting_list(
        runner, client, store, date(2016, 1, 1), date(2016, 2, 29)
    )
    assert sent == [
        ("/api/meeting_list", "2016-01-01", "2016-01-31", "100"),
        ("/api/meeting_list", "2016-02-01", "2016-02-29", "100"),
    ]
    assert (
        tmp_path / "meeting_list" / "2016-01-01_2016-01-31" / "0000001.json"
    ).is_file()
    assert runner.done == 2


def test_main_stops_without_user_agent(monkeypatch, tmp_path):
    monkeypatch.delenv("KA_USER_AGENT", raising=False)
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        code = backfill.main(
            ["--log", str(tmp_path / "b.log"), "--summary", str(tmp_path / "s.json")]
        )
    finally:
        for h in [h for h in root.handlers if h not in before]:
            root.removeHandler(h)
            h.close()
    assert code == 2
    assert not (tmp_path / "s.json").exists()
    assert "KA_USER_AGENT" in (tmp_path / "b.log").read_text(encoding="utf-8")
