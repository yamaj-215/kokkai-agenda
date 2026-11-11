import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from kokkai_agenda import kokkai
from kokkai_agenda.kokkai import (
    KokkaiClient,
    MissingUserAgentError,
    RequestRejected,
    RetriesExhausted,
    Store,
    UnexpectedResponse,
)


class FakeTime:
    """時計と sleep を差し替える。sleep は時計を進めるだけで、実際には眠らない。"""

    def __init__(self):
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def page(start, total, size, key="speechRecord", *, nxt="auto"):
    returned = max(0, min(size, total - start + 1))
    body = {
        "numberOfRecords": total,
        "numberOfReturn": returned,
        "startRecord": start,
        key: [
            {"speechID": f"X_{start + i:03d}", "speech": "作り物"}
            for i in range(returned)
        ],
    }
    if nxt == "auto":
        nxt = start + returned if start + returned <= total else None
    if nxt != "absent":
        body["nextRecordPosition"] = nxt
    return body


def make_client(handler, ft=None, log=None):
    ft = ft or FakeTime()
    client = KokkaiClient(
        "test-agent/0",
        transport=httpx.MockTransport(handler),
        sleep=ft.sleep,
        clock=ft.clock,
        log=log,
    )
    return client, ft


def test_missing_user_agent_stops_before_any_request(monkeypatch):
    monkeypatch.delenv("KA_USER_AGENT", raising=False)
    called = []

    def handler(request):
        called.append(request)
        return httpx.Response(200, json={})

    with pytest.raises(MissingUserAgentError):
        KokkaiClient(transport=httpx.MockTransport(handler))
    assert called == []


def test_user_agent_comes_from_env(monkeypatch):
    monkeypatch.setenv("KA_USER_AGENT", "dummy-agent/9")
    seen = []

    def handler(request):
        seen.append(request.headers["user-agent"])
        return httpx.Response(200, json=page(1, 1, 100))

    client = KokkaiClient(transport=httpx.MockTransport(handler), sleep=lambda s: None)
    client.fetch("speech", {"any": "x"})
    assert seen == ["dummy-agent/9"]


def test_interval_counts_from_end_of_previous_response():
    ft = FakeTime()
    sent, done = [], []

    def handler(request):
        sent.append(ft.now)
        ft.now += 2.0  # 応答を受け取り終えるまでに2秒かかる
        done.append(ft.now)
        return httpx.Response(200, json=page(1, 1, 100))

    client, _ = make_client(handler, ft)
    for _ in range(3):
        client.fetch("speech", {"any": "x"})
    assert [s - d for s, d in zip(sent[1:], done, strict=False)] == [3.0, 3.0]
    # 送信時刻から数えるなら待ちは1秒になる。実際の待ちは3秒でなければならない。
    assert ft.sleeps == [3.0, 3.0]


def test_interval_has_no_wait_if_enough_time_already_passed():
    ft = FakeTime()

    def handler(request):
        return httpx.Response(200, json=page(1, 1, 100))

    client, _ = make_client(handler, ft)
    client.fetch("speech", {"any": "x"})
    ft.now += 10
    client.fetch("speech", {"any": "x"})
    assert ft.sleeps == []


def test_retries_busy_5xx_and_timeout_then_succeeds():
    ft = FakeTime()
    outcomes = iter(
        [
            httpx.Response(400, json={"message": "(19001)現在、混み合っております。"}),
            httpx.Response(503, text="unavailable"),
            httpx.ReadTimeout("slow"),
            httpx.ConnectError("refused"),
            httpx.Response(200, json=page(1, 1, 100)),
        ]
    )

    def handler(request):
        o = next(outcomes)
        if isinstance(o, Exception):
            raise o
        return o

    events = []
    client, _ = make_client(handler, ft, log=events.append)
    raw, data = client.fetch("speech", {"any": "x"})
    assert data["numberOfRecords"] == 1
    assert client.stats.requests == 5
    assert client.stats.retries == 4
    assert [e["event"] for e in events] == ["retry"] * 4
    # 待ち時間は延びていき、どれも3秒を下回らない
    assert ft.sleeps == list(kokkai.RETRY_BACKOFF[:4])


def test_gives_up_after_five_retries():
    ft = FakeTime()
    count = 0

    def handler(request):
        nonlocal count
        count += 1
        return httpx.Response(500, text="error")

    client, _ = make_client(handler, ft)
    with pytest.raises(RetriesExhausted):
        client.fetch("speech", {"any": "x"})
    assert count == 6  # 最初の1回と再試行5回
    assert client.stats.retries == 5
    assert client.stats.failures == 1


def test_400_stops_at_once_and_records_body():
    body = {
        "message": "(19011)検索条件の入力に誤りがあります。",
        "details": ["(0) (19005)maximumRecordsには1～100の値を指定してください。"],
    }
    count = 0

    def handler(request):
        nonlocal count
        count += 1
        return httpx.Response(400, json=body)

    events = []
    client, ft = make_client(handler, log=events.append)
    with pytest.raises(RequestRejected) as err:
        client.fetch("meeting_list", {"maximumRecords": 101})
    assert count == 1
    assert err.value.status == 400
    assert "19005" in err.value.body
    assert ft.sleeps == []
    assert events[0]["event"] == "rejected"
    assert events[0]["status"] == 400
    assert "19011" in events[0]["body"]


def test_error_message_with_status_200_is_rejected():
    def handler(request):
        return httpx.Response(
            200, json={"message": "(19007)検索条件を指定してください。"}
        )

    client, _ = make_client(handler)
    with pytest.raises(RequestRejected):
        client.fetch("speech", {})


def test_non_json_200_stops():
    def handler(request):
        return httpx.Response(200, text="<html>maintenance</html>")

    client, _ = make_client(handler)
    with pytest.raises(UnexpectedResponse):
        client.fetch("speech", {"any": "x"})


@pytest.mark.parametrize("nxt", [None, "absent"])
def test_paging_ends_when_next_is_null_or_missing(tmp_path, nxt):
    starts = []

    def handler(request):
        start = int(request.url.params["startRecord"])
        starts.append(start)
        assert request.url.params["recordPacking"] == "json"
        assert request.url.params["maximumRecords"] == "100"
        if start == 1:
            return httpx.Response(200, json=page(1, 150, 100))
        return httpx.Response(200, json=page(101, 150, 100, nxt=nxt))

    client, _ = make_client(handler)
    store = Store(tmp_path)
    kokkai.fetch_pages(
        client, store, "speech", {"any": "x"}, Path("speech/x"), label={}
    )
    assert starts == [1, 101]
    assert sorted(p.name for p in (tmp_path / "speech/x").iterdir()) == [
        "0000001.json",
        "0000101.json",
    ]


def test_meeting_uses_page_size_10(tmp_path):
    seen = []

    def handler(request):
        seen.append(request.url.params["maximumRecords"])
        return httpx.Response(200, json=page(1, 3, 10, key="meetingRecord"))

    client, _ = make_client(handler)
    kokkai.fetch_pages(
        client, Store(tmp_path), "meeting", {"from": "a"}, Path("m"), label={}
    )
    assert seen == ["10"]


def test_raw_json_is_saved_unchanged_and_manifest_written(tmp_path):
    raw = json.dumps(page(1, 2, 100), ensure_ascii=False).encode("utf-8")

    def handler(request):
        return httpx.Response(200, content=raw)

    store = Store(tmp_path, now=lambda: __import__("datetime").datetime(2026, 1, 1))
    client, _ = make_client(handler, log=store.log)
    kokkai.fetch_pages(
        client, store, "speech", {"any": "語"}, Path("s"), label={"keyword": "語"}
    )
    assert (tmp_path / "s/0000001.json").read_bytes() == raw
    lines = [
        json.loads(x)
        for x in store.manifest_path.read_text(encoding="utf-8").splitlines()
    ]
    assert lines[0]["event"] == "page"
    assert lines[0]["keyword"] == "語"
    assert lines[0]["number_of_records"] == 2
    assert lines[0]["time"] == "2026-01-01T00:00:00"
    assert not list(tmp_path.rglob("*.tmp"))


def test_resume_skips_saved_pages(tmp_path):
    starts = []
    fail_at = {"start": 201}

    def handler(request):
        start = int(request.url.params["startRecord"])
        starts.append(start)
        if start == fail_at["start"]:
            return httpx.Response(400, json={"message": "(19011)x"})
        return httpx.Response(200, json=page(start, 250, 100))

    store = Store(tmp_path)
    client, _ = make_client(handler)
    with pytest.raises(RequestRejected):
        kokkai.fetch_pages(client, store, "speech", {"any": "x"}, Path("s"), label={})
    assert starts == [1, 101, 201]

    # 再開。取得済みの1と101は送らず、201から取る。
    starts.clear()
    fail_at["start"] = -1
    client2, _ = make_client(handler)
    kokkai.fetch_pages(client2, store, "speech", {"any": "x"}, Path("s"), label={})
    assert starts == [201]
    assert client2.stats.pages_skipped == 2
    assert client2.stats.pages_saved == 1

    # 完了後にもう一度走らせても、リクエストは1つも出ない
    starts.clear()
    client3, _ = make_client(handler)
    kokkai.fetch_pages(client3, store, "speech", {"any": "x"}, Path("s"), label={})
    assert starts == []


def test_unexpected_shape_stops_and_saves_nothing(tmp_path):
    def handler(request):
        body = page(1, 2, 100)
        body["numberOfRecords"] = "2"  # 型が違う
        return httpx.Response(200, json=body)

    client, _ = make_client(handler)
    with pytest.raises(UnexpectedResponse):
        kokkai.fetch_pages(
            client, Store(tmp_path), "speech", {"any": "x"}, Path("s"), label={}
        )
    assert not (tmp_path / "s").exists()


def test_start_record_mismatch_stops(tmp_path):
    def handler(request):
        return httpx.Response(200, json=page(5, 10, 100))

    client, _ = make_client(handler)
    with pytest.raises(UnexpectedResponse):
        kokkai.fetch_pages(
            client, Store(tmp_path), "speech", {"any": "x"}, Path("s"), label={}
        )


def test_date_chunks():
    assert list(kokkai.date_chunks(date(2025, 11, 15), date(2026, 2, 10), "month")) == [
        (date(2025, 11, 15), date(2025, 11, 30)),
        (date(2025, 12, 1), date(2025, 12, 31)),
        (date(2026, 1, 1), date(2026, 1, 31)),
        (date(2026, 2, 1), date(2026, 2, 10)),
    ]
    assert list(kokkai.date_chunks(date(2016, 1, 1), date(2017, 6, 30), "year")) == [
        (date(2016, 1, 1), date(2016, 12, 31)),
        (date(2017, 1, 1), date(2017, 6, 30)),
    ]


def test_load_keywords_dedupes_and_skips_unapproved(tmp_path):
    topics = tmp_path / "t.yaml"
    topics.write_text(
        """
- id: a
  diet_keywords: [甲, 乙]
  diet_exclude: [丙]
  status: approved
- id: b
  diet_keywords: [乙, 丁]
  diet_exclude: [甲]
  status: approved
- id: c
  diet_keywords: [戊]
  diet_exclude: []
  status: rejected
""",
        encoding="utf-8",
    )
    assert kokkai.load_keywords(topics) == ["甲", "乙", "丙", "丁"]


def test_load_keywords_rejects_whitespace(tmp_path):
    topics = tmp_path / "t.yaml"
    topics.write_text(
        "- id: a\n  diet_keywords: ['甲 乙']\n  diet_exclude: []\n  status: approved\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        kokkai.load_keywords(topics)


def test_real_topics_file_loads():
    words = kokkai.load_keywords(Path(__file__).parents[1] / "config/topics.yaml")
    assert len(words) == len(set(words)) > 50


def test_year_counts_use_date_only_and_one_record(tmp_path):
    seen = []

    def handler(request):
        p = request.url.params
        seen.append(dict(p))
        return httpx.Response(200, json=page(1, 1000 + int(p["from"][:4]), 1))

    client, _ = make_client(handler)
    counts = kokkai.fetch_year_counts(
        client, Store(tmp_path), 2016, 2017, date(2026, 11, 11)
    )
    assert counts == {2016: 3016, 2017: 3017}
    assert seen[0]["from"] == "2016-01-01"
    assert seen[0]["until"] == "2016-12-31"
    assert seen[0]["maximumRecords"] == "1"
    assert "any" not in seen[0]
    assert (tmp_path / "counts/2026-11-11/2016.json").is_file()
    # 再実行では送らない
    seen.clear()
    client2, _ = make_client(handler)
    assert (
        kokkai.fetch_year_counts(
            client2, Store(tmp_path), 2016, 2017, date(2026, 11, 11)
        )
        == counts
    )
    assert seen == []


def test_keywords_one_request_per_keyword_and_chunk(tmp_path):
    seen = []

    def handler(request):
        p = request.url.params
        seen.append((p["any"], p["from"], p["until"]))
        return httpx.Response(200, json=page(1, 0, 100))

    client, _ = make_client(handler)
    kokkai.fetch_keywords(
        client, Store(tmp_path), ["甲", "乙"], date(2025, 12, 1), date(2026, 1, 31)
    )
    assert seen == [
        ("甲", "2025-12-01", "2025-12-31"),
        ("甲", "2026-01-01", "2026-01-31"),
        ("乙", "2025-12-01", "2025-12-31"),
        ("乙", "2026-01-01", "2026-01-31"),
    ]


def test_summarize(tmp_path):
    def handler(request):
        if request.url.path.endswith("/meeting"):
            body = page(1, 1, 10, key="meetingRecord")
            body["meetingRecord"][0]["speechRecord"] = [{}, {}, {}]
            return httpx.Response(200, json=body)
        return httpx.Response(200, json=page(1, 7, 100))

    client, _ = make_client(handler)
    store = Store(tmp_path)
    kokkai.fetch_meetings(client, store, date(2026, 10, 1), date(2026, 10, 31))
    kokkai.fetch_keywords(client, store, ["甲"], date(2026, 10, 1), date(2026, 10, 31))
    assert kokkai.summarize(tmp_path) == {
        "meeting": {"pages": 1, "meetings": 1, "speeches": 3},
        "speech": {"requests": 1, "searches": 1, "hits": 7},
    }


def test_cli_without_user_agent_exits_before_requests(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("KA_USER_AGENT", raising=False)
    code = kokkai.main(["--data-dir", str(tmp_path), "counts", "--first-year", "2016"])
    assert code == 2
    assert "KA_USER_AGENT" in capsys.readouterr().err


def test_cli_exposes_no_interval_option():
    parser = kokkai.build_parser()
    text = parser.format_help()
    for sub in ("counts", "keywords", "meetings"):
        sp = [a for a in parser._subparsers._group_actions[0].choices[sub]._actions]
        flags = [f for a in sp for f in a.option_strings]
        assert not any("interval" in f or "sleep" in f or "wait" in f for f in flags)
    assert "interval" not in text


def test_total_change_between_pages_stops_without_saving(tmp_path):
    def handler(request):
        start = int(request.url.params["startRecord"])
        total = 250 if start == 1 else 260
        return httpx.Response(200, json=page(start, total, 100))

    store = Store(tmp_path)
    client, _ = make_client(handler)
    with pytest.raises(UnexpectedResponse) as err:
        kokkai.fetch_pages(client, store, "speech", {"any": "x"}, Path("s"), label={})
    assert "250" in str(err.value) and "260" in str(err.value)
    assert "取り直す" in str(err.value)
    assert (tmp_path / "s/0000001.json").is_file()
    assert not (tmp_path / "s/0000101.json").exists()
    lines = [
        json.loads(x)
        for x in store.manifest_path.read_text(encoding="utf-8").splitlines()
    ]
    assert lines[-1]["event"] == "unexpected"


def test_total_change_after_resume_stops(tmp_path):
    state = {"total": 250, "fail": True}

    def handler(request):
        start = int(request.url.params["startRecord"])
        if start == 101 and state["fail"]:
            return httpx.Response(400, json={"message": "(19011)x"})
        return httpx.Response(200, json=page(start, state["total"], 100))

    store = Store(tmp_path)
    client, _ = make_client(handler)
    with pytest.raises(RequestRejected):
        kokkai.fetch_pages(client, store, "speech", {"any": "x"}, Path("s"), label={})

    state.update(total=270, fail=False)  # 中断のあいだに掲載が増えた
    client2, _ = make_client(handler)
    with pytest.raises(UnexpectedResponse):
        kokkai.fetch_pages(client2, store, "speech", {"any": "x"}, Path("s"), label={})
    assert not (tmp_path / "s/0000101.json").exists()
    assert client2.stats.pages_skipped == 1
