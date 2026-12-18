"""毎日の更新のテスト。

実際のAPIには送らない。会議録と Wikimedia の応答は、このファイルの FakeWorld が
httpx.MockTransport で返す。データはすべて一時フォルダに作る。
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path
from urllib.parse import parse_qs, unquote

import httpx
import pyarrow.parquet as pq
import pytest

from kokkai_agenda import daily, kokkai, wikimedia
from kokkai_agenda import preprocess_wiki as pw

D = dt.date
REPO = Path(__file__).resolve().parents[1]
JST = dt.timezone(dt.timedelta(hours=9))
AS_OF = D(2026, 11, 16)
# 日本時間の朝7時。UTC ではまだ11月15日なので、閲覧数の最新は11月14日になる。
NOW = dt.datetime(2026, 11, 16, 7, 0, tzinfo=JST)
UA = {"KA_USER_AGENT": "kokkai-agenda-test/0.0 (test)"}

TOPICS_YAML = """\
- id: apple
  name: りんご税
  field: 分野一
  diet_keywords: [りんご税]
  diet_exclude: []
  wiki_articles: [りんご税, りんご]
  wiki_created: 2010-01-01
  status: approved
- id: orange
  name: みかん
  field: 分野二
  diet_keywords: [みかん]
  diet_exclude: []
  wiki_articles: [みかん]
  wiki_created: 2010-01-01
  status: approved
"""


# ---------------------------------------------------------------- 作り物のAPI


def _meeting(day: D, n_speeches: int = 3) -> dict:
    iid = f"1219{day:%m%d}X00{day:%Y%m%d}"[:21].ljust(21, "0")
    texts = [
        "○委員長（甲君）　これより会議を開きます。",
        "○乙君　りんご税について伺います。" + "あ" * 60,
        "○丙君　みかんの値段について。" + "い" * 60,
    ]
    speeches = [
        {
            "speechID": f"{iid}_000",
            "speechOrder": 0,
            "speaker": "会議録情報",
            "speakerPosition": None,
            "speakerRole": None,
            "speech": "出席者",
            "startPage": 1,
            "speechURL": f"https://example.invalid/{iid}/0",
        }
    ]
    for i in range(1, n_speeches + 1):
        speeches.append(
            {
                "speechID": f"{iid}_{i:03d}",
                "speechOrder": i,
                "speaker": "作り物",
                "speakerPosition": None,
                "speakerRole": None,
                "speech": texts[(i - 1) % len(texts)],
                "startPage": 1,
                "speechURL": f"https://example.invalid/{iid}/{i}",
            }
        )
    return {
        "issueID": iid,
        "imageKind": "会議録",
        "searchObject": 0,
        "session": 219,
        "nameOfHouse": "衆議院",
        "nameOfMeeting": "作り物委員会",
        "issue": "第1号",
        "date": day.isoformat(),
        "closing": None,
        "meetingURL": f"https://example.invalid/{iid}",
        "speechRecord": speeches,
    }


class FakeWorld:
    def __init__(self) -> None:
        self.meetings: dict[str, dict] = {}
        day = D(2026, 8, 3)
        while day <= D(2026, 11, 13):
            if day.weekday() < 5 and day.day % 3 == 0:
                m = _meeting(day)
                self.meetings[m["issueID"]] = m
            day += dt.timedelta(days=1)
        self.posted_until = D(2026, 10, 20)
        self.wiki_until = D(2026, 10, 31)
        self.article_until: D | None = None
        self.agg_views: dict[D, int] = {}
        self.article_views: dict[tuple[str, D], int] = {}
        self.redirects = {"りんご": "りんご税"}
        self.missing: set[str] = set()
        self.kokkai_fail = None  # (endpoint, params) -> httpx.Response | None
        self.wiki_fail = None  # (url) -> httpx.Response | None
        self.kokkai_log: list[tuple[str, dict]] = []
        self.wiki_log: list[str] = []

    # 会議録 ---------------------------------------------------------
    def kokkai_handler(self, request: httpx.Request) -> httpx.Response:
        endpoint = request.url.path.rsplit("/", 1)[-1]
        q = {k: v[0] for k, v in parse_qs(request.url.query.decode()).items()}
        self.kokkai_log.append((endpoint, q))
        if self.kokkai_fail is not None:
            resp = self.kokkai_fail(endpoint, q)
            if resp is not None:
                return resp
        lo, hi = D.fromisoformat(q["from"]), D.fromisoformat(q["until"])
        visible = sorted(
            (
                m
                for m in self.meetings.values()
                if lo <= D.fromisoformat(m["date"]) <= hi
                and D.fromisoformat(m["date"]) <= self.posted_until
            ),
            key=lambda m: (m["date"], m["issueID"]),
            reverse=True,
        )
        if endpoint == "speech":
            word = q.get("any")
            records = []
            for m in visible:
                for s in m["speechRecord"]:
                    if word and word in s["speech"]:
                        rec = {k: v for k, v in m.items() if k != "speechRecord"}
                        records.append({**rec, **s})
            key = "speechRecord"
        elif endpoint == "meeting_list":
            records = [
                {
                    **{k: v for k, v in m.items() if k != "speechRecord"},
                    "speechRecord": [
                        {k: s[k] for k in ("speechID", "speechOrder", "speaker")}
                        for s in m["speechRecord"]
                    ],
                }
                for m in visible
            ]
            key = "meetingRecord"
        else:
            records = visible
            key = "meetingRecord"
        start = int(q["startRecord"])
        size = int(q["maximumRecords"])
        page = records[start - 1 : start - 1 + size]
        nxt = start + len(page) if start - 1 + size < len(records) else None
        body = {
            "numberOfRecords": len(records),
            "numberOfReturn": len(page),
            "startRecord": start,
            "nextRecordPosition": nxt,
        }
        if page:
            body[key] = page
        return httpx.Response(200, json=body)

    # Wikimedia ------------------------------------------------------
    def wiki_handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.wiki_log.append(url)
        if self.wiki_fail is not None:
            resp = self.wiki_fail(url)
            if resp is not None:
                return resp
        if request.url.host == "ja.wikipedia.org":
            return self._mediawiki(request)
        parts = unquote(request.url.path).split("/")
        s, e = parts[-2], parts[-1]
        lo = D(int(s[:4]), int(s[4:6]), int(s[6:8]))
        hi = min(D(int(e[:4]), int(e[4:6]), int(e[6:8])), self.wiki_until)
        days = [lo + dt.timedelta(days=i) for i in range((hi - lo).days + 1)]
        if "/aggregate/" in url:
            items = [
                {
                    "timestamp": f"{d:%Y%m%d}00",
                    "views": self.agg_views.get(d, 30_000_000),
                }
                for d in days
            ]
        else:
            title = parts[-4].replace("_", " ")
            items = []
            for d in days:
                if self.article_until is not None and d > self.article_until:
                    continue  # 記事ごとのデータが全体より遅れて載る
                v = self.article_views.get((title, d), 100)
                if v > 0:
                    items.append({"timestamp": f"{d:%Y%m%d}00", "views": v})
        if not items:
            return httpx.Response(404, json={"detail": "not found"})
        return httpx.Response(200, json={"items": items})

    def _mediawiki(self, request: httpx.Request) -> httpx.Response:
        q = {k: v[0] for k, v in parse_qs(request.url.query.decode()).items()}
        titles = q["titles"].split("|")
        if q.get("prop") == "revisions":
            t = titles[0]
            if t in self.missing:
                page = {"title": t, "missing": True}
            else:
                page = {
                    "title": t,
                    "revisions": [{"revid": 1, "timestamp": "2010-01-01T00:00:00Z"}],
                }
            return httpx.Response(200, json={"query": {"pages": [page]}})
        redirects = []
        pages = []
        for t in titles:
            target = self.redirects.get(t)
            if target:
                redirects.append({"from": t, "to": target})
                t = target
            if t in self.missing:
                pages.append({"title": t, "missing": True})
            else:
                pages.append({"title": t, "pageid": abs(hash(t)) % 10000})
        return httpx.Response(
            200, json={"query": {"redirects": redirects, "pages": pages}}
        )


# ---------------------------------------------------------------- 準備


class Recorder:
    """クライアントが待った秒数を記録する。時計は止めておく。"""

    def __init__(self) -> None:
        self.sleeps: list[float] = []

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)


@pytest.fixture()
def env(tmp_path):
    return make_env(tmp_path)


def make_env(tmp_path: Path) -> dict:
    cfg = tmp_path / "config"
    cfg.mkdir()
    for name in ("daily.yaml", "preprocess.yaml", "shocks.yaml"):
        shutil.copy(REPO / "config" / name, cfg / name)
    (cfg / "topics.yaml").write_text(TOPICS_YAML, encoding="utf-8")
    data = tmp_path / "data"
    frozen = data / "frozen"
    frozen.mkdir(parents=True)
    (frozen / "panel_v1.json").write_text('{"version": 1}', encoding="utf-8")
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "result.md").write_text("推定値 0.12\n", encoding="utf-8")
    world = FakeWorld()
    settings = daily.load_settings(
        cfg / "daily.yaml",
        data_dir=data,
        ops_dir=data / "ops",
        site_dir=tmp_path / "site",
        topics=cfg / "topics.yaml",
        preprocess=cfg / "preprocess.yaml",
        shocks=cfg / "shocks.yaml",
    )
    # 本物の設定で送る段階が入っていても、テストからは送らない。
    # 送る段階を確かめるテストは、偽の publish に差し替えてから入れる。
    settings = dataclasses.replace(settings, publish_enabled=False)
    e = {
        "root": tmp_path,
        "world": world,
        "settings": settings,
        "k_rec": Recorder(),
        "w_rec": Recorder(),
    }
    backfill(e)
    return e


def kokkai_factory(e):
    def make(ua, log_fn):
        return kokkai.KokkaiClient(
            ua,
            transport=httpx.MockTransport(e["world"].kokkai_handler),
            sleep=e["k_rec"].sleep,
            clock=lambda: 0.0,
            log=log_fn,
        )

    return make


def wiki_factory(e):
    def make(ua):
        return wikimedia.Fetcher(
            ua,
            transport=httpx.MockTransport(e["world"].wiki_handler),
            sleep=e["w_rec"].sleep,
            clock=lambda: 0.0,
        )

    return make


def backfill(e: dict) -> None:
    """過去分の一括取得の代わり。既存の取得関数で、10月末までの生データを作る。"""
    s = e["settings"]
    raw = s.raw
    w = wiki_factory(e)("ua")
    store = wikimedia.RawStore(raw / "wikimedia")
    topics = wikimedia.load_topics(s.topics)
    summary = wikimedia.Summary()
    then = lambda: dt.datetime(2026, 11, 12, tzinfo=dt.UTC)  # noqa: E731
    wikimedia.run_check(w, store, topics, summary, now=then)
    lo, hi = D(2026, 9, 1), D(2026, 10, 31)
    wikimedia.fetch_articles(w, store, topics, lo, hi, summary, now=then)
    wikimedia.fetch_aggregate(w, store, lo, hi, summary, now=then)
    pw.fetch_first_revisions(
        w,
        wikimedia.RawStore(raw / "wikimedia" / pw.FIRST_REVISION_DIR),
        pw.titles_to_fetch(wikimedia.unique_articles(topics), {}),
        summary,
        now=then,
    )
    w.close()
    k_store = kokkai.Store(raw / "kokkai")
    k = kokkai_factory(e)("ua", k_store.log)
    kokkai.fetch_meeting_list(k, k_store, D(2026, 8, 1), D(2026, 10, 31))
    kokkai.fetch_meetings(k, k_store, D(2026, 8, 1), D(2026, 10, 31))
    words = kokkai.load_keywords(s.topics)
    kokkai.fetch_keywords(k, k_store, words, D(2026, 1, 1), D(2026, 10, 31))
    k.close()
    # 翌日分以降の世界。会議録は11月5日開催分まで、閲覧数は11月14日まで載った。
    e["world"].posted_until = D(2026, 11, 5)
    e["world"].wiki_until = D(2026, 11, 14)
    e["world"].kokkai_log.clear()
    e["world"].wiki_log.clear()
    e["k_rec"].sleeps.clear()
    e["w_rec"].sleeps.clear()


def run(e: dict, *, as_of=AS_OF, env_vars=UA, accept=(), now=NOW) -> int:
    return daily.run_daily(
        e["settings"],
        as_of=as_of,
        accept=accept,
        now=lambda: now,
        env=env_vars,
        make_kokkai=kokkai_factory(e),
        make_wikimedia=wiki_factory(e),
    )


def records(e: dict) -> list[dict]:
    runs = sorted((e["settings"].ops_dir / "runs").glob("*.json"))
    return [json.loads(p.read_text(encoding="utf-8")) for p in runs]


def last_record(e: dict) -> dict:
    return records(e)[-1]


def codes(rec: dict, level: str | None = None) -> set[str]:
    return {a["code"] for a in rec["anomalies"] if level is None or a["level"] == level}


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(p.relative_to(root).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def make_old_site(e: dict) -> Path:
    site = e["settings"].site_dir
    site.mkdir()
    (site / "index.html").write_text("前の日のサイト", encoding="utf-8")
    return site


# ---------------------------------------------------------------- 通しの成功


def test_full_run_updates_data_and_site(env):
    e = env
    root = e["root"]
    protected = {
        "config": tree_hash(root / "config"),
        "frozen": tree_hash(e["settings"].data_dir / "frozen"),
        "reports": tree_hash(root / "reports"),
    }
    repo_before = {d: tree_hash(REPO / d) for d in ("config", "reports")}
    make_old_site(e)

    assert run(e) == daily.EXIT_OK
    rec = last_record(e)
    assert rec["status"] == "success"
    assert all(rec["stages"][s]["status"] == "done" for s in daily.STAGES)
    assert codes(rec, "error") == set()
    assert rec["latest"]["wikimedia"] == "2026-11-14"
    assert rec["latest"]["kokkai_meeting"] == "2026-11-03"

    # 新しく載った会議が取り込まれ、ダッシュボードが書き直された。
    k = rec["stages"]["kokkai"]["result"]
    assert k["new_meetings"] > 0
    assert "2026-11-03" in k["fulltext_dates"]
    speeches = pq.read_table(e["settings"].interim / "speeches.parquet")
    assert max(speeches.column("meeting_date").to_pylist()) == D(2026, 11, 3)
    pv = pq.read_table(e["settings"].interim / "pageviews_daily.parquet").to_pydict()
    assert max(pv["date"]) == D(2026, 11, 14)
    assert min(pv["date"]) == D(2026, 9, 1)
    agg = pq.read_table(e["settings"].interim / "pageviews_aggregate_daily.parquet")
    assert agg.column("views").null_count == 0
    index = (e["settings"].site_dir / "index.html").read_text(encoding="utf-8")
    assert "前の日のサイト" not in index
    assert not e["settings"].site_dir.with_name("site.new").exists()

    # 仮置き場は片づき、置き換えた古い一覧は別の場所に残る。
    raw = e["settings"].raw
    assert not (raw / "kokkai_daily" / AS_OF.isoformat()).exists()
    assert not (raw / "wikimedia_daily" / AS_OF.isoformat()).exists()
    assert (raw / "kokkai_replaced" / AS_OF.isoformat() / "meeting_list").is_dir()
    lists = sorted(p.name for p in (raw / "kokkai" / "meeting_list").iterdir())
    assert lists == [
        "2026-08-01_2026-08-31",
        "2026-09-01_2026-09-30",
        "2026-10-01_2026-10-31",
        "2026-11-01_2026-11-15",
    ]
    # 過去分の検索の年ごとのディレクトリは動かさない。
    assert any(
        p.name == "2026-01-01_2026-10-31"
        for p in (raw / "kokkai" / "speech").glob("*/*")
    )

    # 固定パネル、reports、config には触れない。
    assert protected == {
        "config": tree_hash(root / "config"),
        "frozen": tree_hash(e["settings"].data_dir / "frozen"),
        "reports": tree_hash(root / "reports"),
    }
    assert repo_before == {d: tree_hash(REPO / d) for d in ("config", "reports")}

    # 間隔は既存のクライアントのまま。会議録は3秒以上、Wikimedia は1秒以上。
    assert e["k_rec"].sleeps and min(e["k_rec"].sleeps) >= 3.0
    assert e["w_rec"].sleeps and min(e["w_rec"].sleeps) >= 1.0
    assert rec["requests"]["kokkai"]["requests"] == len(e["world"].kokkai_log)


def test_second_day_takes_only_new_days(env):
    e = env
    assert run(e) == daily.EXIT_OK
    e["world"].wiki_until = D(2026, 11, 15)
    e["world"].posted_until = D(2026, 11, 6)
    e["world"].wiki_log.clear()
    nxt = NOW + dt.timedelta(days=1)
    assert run(e, as_of=AS_OF + dt.timedelta(days=1), now=nxt) == daily.EXIT_OK
    rec = last_record(e)
    assert rec["stages"]["wikimedia"]["result"]["new_days"] == 1
    per_article = [u for u in e["world"].wiki_log if "/per-article/" in u]
    assert per_article and all(u.endswith("/20261115/20261115") for u in per_article)
    pv = pq.read_table(e["settings"].interim / "pageviews_daily.parquet").to_pydict()
    assert max(pv["date"]) == D(2026, 11, 15)


def test_same_day_rerun_after_success_does_nothing(env):
    e = env
    assert run(e) == daily.EXIT_OK
    e["world"].kokkai_log.clear()
    e["world"].wiki_log.clear()
    assert run(e) == daily.EXIT_OK
    rec = last_record(e)
    assert all(rec["stages"][s]["status"] == "done_earlier" for s in daily.STAGES)
    assert e["world"].kokkai_log == [] and e["world"].wiki_log == []


# ---------------------------------------------------------------- 始める前に止まる


def test_missing_user_agent_stops_before_any_request(env):
    e = env
    assert run(e, env_vars={}) == daily.EXIT_NOT_STARTED
    rec = last_record(e)
    assert rec["status"] == "not_started"
    assert "KA_USER_AGENT" in rec["message"]
    assert e["world"].kokkai_log == [] and e["world"].wiki_log == []


def test_lock_prevents_second_run(env):
    e = env
    lock = e["settings"].ops_dir / "daily.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("123", encoding="utf-8")
    assert run(e) == daily.EXIT_NOT_STARTED
    assert last_record(e)["status"] == "not_started"
    assert e["world"].wiki_log == []


def test_exception_checks_cannot_be_warnings(tmp_path):
    cfg = (REPO / "config" / "daily.yaml").read_text(encoding="utf-8")
    bad = cfg.replace(
        "api_unavailable:\n    level: error", "api_unavailable:\n    level: warning"
    )
    assert bad != cfg
    p = tmp_path / "daily.yaml"
    p.write_text(bad, encoding="utf-8")
    with pytest.raises(daily.ConfigError):
        daily.load_settings(p)


# ---------------------------------------------------------------- APIの失敗


def test_kokkai_outage_stops_records_and_keeps_site(env):
    e = env
    site = make_old_site(e)
    raw_before = tree_hash(e["settings"].raw / "kokkai")
    e["world"].kokkai_fail = lambda ep, q: httpx.Response(503, text="down")

    assert run(e) == daily.EXIT_STOPPED
    rec = last_record(e)
    assert rec["status"] == "failed"
    assert rec["stages"]["wikimedia"]["status"] == "done"
    assert rec["stages"]["kokkai"]["status"] == "failed"
    assert rec["stages"]["kokkai"]["condition"] == "api_unavailable"
    for later in ("speeches", "pageviews", "diet_index", "attention", "site"):
        assert rec["stages"][later]["status"] == "not_run"
    assert "api_unavailable" in codes(rec, "error")
    # 再試行は既存のクライアントのまま5回。
    assert len(e["world"].kokkai_log) == 1 + len(kokkai.RETRY_BACKOFF)
    assert (site / "index.html").read_text(encoding="utf-8") == "前の日のサイト"
    assert tree_hash(e["settings"].raw / "kokkai") == raw_before
    assert not (e["settings"].ops_dir / "daily.lock").exists()


def test_kokkai_busy_code_counts_as_outage(env):
    e = env
    e["world"].kokkai_fail = lambda ep, q: httpx.Response(
        200, json={"message": "(19001)現在、混み合っております。"}
    )
    assert run(e) == daily.EXIT_STOPPED
    assert "api_unavailable" in codes(last_record(e), "error")


def test_rejected_request_is_not_retried(env):
    e = env
    e["world"].kokkai_fail = lambda ep, q: httpx.Response(
        400, json={"message": "(19011)検索条件の入力に誤りがあります。"}
    )
    assert run(e) == daily.EXIT_STOPPED
    rec = last_record(e)
    assert rec["stages"]["kokkai"]["condition"] == "request_rejected"
    assert len(e["world"].kokkai_log) == 1


def test_wikimedia_outage_stops_before_kokkai(env):
    e = env
    e["world"].wiki_fail = lambda url: httpx.Response(503)
    assert run(e) == daily.EXIT_STOPPED
    rec = last_record(e)
    assert rec["stages"]["wikimedia"]["condition"] == "api_unavailable"
    assert rec["stages"]["kokkai"]["status"] == "not_run"
    assert e["world"].kokkai_log == []


def test_unexpected_shape_stops(env):
    e = env

    def no_count(ep, q):
        if ep == "meeting_list":
            return httpx.Response(200, json={"numberOfReturn": 0, "startRecord": 1})
        return None

    e["world"].kokkai_fail = no_count
    assert run(e) == daily.EXIT_STOPPED
    assert last_record(e)["stages"]["kokkai"]["condition"] == "unexpected_response"


def test_pageviews_without_items_stops(env):
    e = env

    def no_items(url):
        if "/aggregate/" in url:
            return httpx.Response(200, json={"rows": []})
        return None

    e["world"].wiki_fail = no_items
    assert run(e) == daily.EXIT_STOPPED
    assert "unexpected_response" in codes(last_record(e), "error")


# ---------------------------------------------------------- 記事の改名・削除・転送


def test_renamed_article_stops_and_keeps_raw(env):
    e = env
    site = make_old_site(e)
    status_path = e["settings"].raw / "wikimedia" / "status" / "article_status.json"
    status_before = status_path.read_text(encoding="utf-8")
    e["world"].redirects["りんご税"] = "林檎税"

    assert run(e) == daily.EXIT_STOPPED
    rec = last_record(e)
    assert rec["status"] == "stopped"
    assert rec["stages"]["wikimedia"]["status"] == "stopped"
    assert "article_renamed" in codes(rec, "error")
    assert rec["stages"]["kokkai"]["status"] == "not_run"
    assert e["world"].kokkai_log == []
    # 異常の応答は仮置き場に残り、本来の場所には入らない。
    assert status_path.read_text(encoding="utf-8") == status_before
    staged = e["settings"].raw / "wikimedia_daily" / AS_OF.isoformat()
    assert (staged / "status" / "article_status.json").is_file()
    assert (site / "index.html").read_text(encoding="utf-8") == "前の日のサイト"


def test_accept_lets_a_reviewed_error_through(env):
    e = env
    e["world"].redirects["りんご税"] = "林檎税"
    assert run(e) == daily.EXIT_STOPPED
    # 記録を見て確かめたうえで、その条件だけを進める。
    assert run(e, accept=["article_renamed", "redirect_changed"]) == daily.EXIT_OK
    rec = last_record(e)
    renamed = [a for a in rec["anomalies"] if a["code"] == "article_renamed"]
    assert renamed and all(a["accepted"] and a["level"] == "warning" for a in renamed)


def test_missing_article_stops(env):
    e = env
    e["world"].missing.add("みかん")
    assert run(e) == daily.EXIT_STOPPED
    assert "article_missing" in codes(last_record(e), "error")


def test_redirect_target_change_stops(env):
    e = env
    e["world"].redirects["りんご"] = "梨"
    assert run(e) == daily.EXIT_STOPPED
    rec = last_record(e)
    assert "redirect_changed" in codes(rec, "error")
    assert any("転送先が りんご税 から 梨" in a["message"] for a in rec["anomalies"])


# ---------------------------------------------------------------- 閲覧数の急変


def test_article_suddenly_zero_stops(env):
    e = env
    for i in range(14):
        e["world"].article_views[("みかん", D(2026, 11, 1) + dt.timedelta(days=i))] = 0
    assert run(e) == daily.EXIT_STOPPED
    rec = last_record(e)
    assert "article_zero_views" in codes(rec, "error")
    assert any(a["message"].startswith("みかん") for a in rec["anomalies"])


def test_aggregate_far_off_stops(env):
    e = env
    e["world"].agg_views[D(2026, 11, 10)] = 10_000_000  # 中央値の約3分の1
    assert run(e) == daily.EXIT_STOPPED
    assert "aggregate_views" in codes(last_record(e), "error")


def test_aggregate_moderately_off_warns_and_continues(env):
    e = env
    e["world"].agg_views[D(2026, 11, 10)] = 22_000_000  # 約0.73倍
    assert run(e) == daily.EXIT_OK
    rec = last_record(e)
    assert "aggregate_views" in codes(rec, "warning")
    assert codes(rec, "error") == set()


def test_day_not_yet_posted_for_articles_is_taken_next_run(env):
    e = env
    # 全体は11月14日まであるが、記事ごとはまだ13日までしか載っていない。
    e["world"].article_until = D(2026, 11, 13)
    assert run(e) == daily.EXIT_OK
    rec = last_record(e)
    assert "articles_not_posted" in codes(rec, "warning")
    assert rec["stages"]["wikimedia"]["result"]["articles_not_posted_from"] == (
        "2026-11-14"
    )
    assert rec["latest"]["wikimedia"] == "2026-11-13"
    pv = pq.read_table(e["settings"].interim / "pageviews_daily.parquet").to_pydict()
    assert max(pv["date"]) == D(2026, 11, 13)  # 14日を0として取り込まない
    raw = wikimedia.RawStore(e["settings"].raw / "wikimedia")
    ends = {
        r["condition"]["end"]
        for r in raw.records.values()
        if r["kind"] == "per-article"
    }
    assert "2026-11-14" not in ends

    # 次の実行で、14日から取り直して取り込む。
    e["world"].article_until = None
    e["world"].wiki_until = D(2026, 11, 15)
    e["world"].wiki_log.clear()
    assert run(
        e, as_of=AS_OF + dt.timedelta(days=1), now=NOW + dt.timedelta(days=1)
    ) == (daily.EXIT_OK)
    rec = last_record(e)
    assert "articles_not_posted" not in codes(rec)
    per_article = [u for u in e["world"].wiki_log if "/per-article/" in u]
    assert per_article and all(u.endswith("/20261114/20261115") for u in per_article)
    pv = pq.read_table(e["settings"].interim / "pageviews_daily.parquet").to_pydict()
    rows = dict(
        zip(zip(pv["article"], pv["date"], strict=True), pv["views"], strict=True)
    )
    assert rows[("みかん", D(2026, 11, 14))] == 100
    assert max(pv["date"]) == D(2026, 11, 15)


def test_stale_wikimedia_stops(env):
    e = env
    e["world"].wiki_until = D(2026, 11, 10)  # UTC の今日（15日）から5日遅れ
    assert run(e) == daily.EXIT_STOPPED
    assert "wikimedia_stale" in codes(last_record(e), "error")


def test_stale_wikimedia_warns_when_slightly_late(env):
    e = env
    e["world"].wiki_until = D(2026, 11, 12)  # 3日遅れ
    assert run(e) == daily.EXIT_OK
    assert "wikimedia_stale" in codes(last_record(e), "warning")


# ---------------------------------------------------------------- 会議録の件数


def test_meeting_without_speeches_warns(env):
    e = env
    m = _meeting(D(2026, 11, 2), n_speeches=0)
    e["world"].meetings[m["issueID"]] = m
    assert run(e) == daily.EXIT_OK
    rec = last_record(e)
    assert "meeting_speech_count" in codes(rec, "warning")


def test_withdrawn_meetings_stop(env):
    e = env
    site = make_old_site(e)
    raw_before = tree_hash(e["settings"].raw / "kokkai")
    sept = [
        i for i, m in e["world"].meetings.items() if m["date"].startswith("2026-09")
    ]
    del e["world"].meetings[sept[0]]
    assert run(e) == daily.EXIT_STOPPED
    rec = last_record(e)
    assert "kokkai_records_decreased" in codes(rec, "error")
    assert tree_hash(e["settings"].raw / "kokkai") == raw_before
    assert (site / "index.html").read_text(encoding="utf-8") == "前の日のサイト"


def test_small_decrease_is_a_warning(env):
    e = env
    run_ = daily.Run(e["settings"], AS_OF, (), lambda: NOW)
    run_.stage = "kokkai"
    old = {f"m{i}": (D(2026, 9, 1), 100) for i in range(10)}
    new = dict(old)
    new["m0"] = (D(2026, 9, 1), 99)  # 1,000件のうち1件
    daily.check_decrease(run_, "2026-09", old, new)
    assert [(a.code, a.level) for a in run_.anomalies] == [
        ("kokkai_records_decreased", "warning")
    ]


def test_stale_kokkai_warns(env):
    e = env
    # 9月1日より後の会議が載らなくなった（取り下げとして扱われるので、それは認める）。
    for i in [i for i, m in e["world"].meetings.items() if m["date"] > "2026-09-01"]:
        del e["world"].meetings[i]
    assert run(e, accept=["kokkai_records_decreased"]) == daily.EXIT_OK
    assert "kokkai_stale" in codes(last_record(e), "warning")


# ---------------------------------------------------------------- 再開とダッシュボード


def test_rerun_after_failure_continues_where_it_stopped(env):
    e = env
    make_old_site(e)

    def fail_fulltext(ep, q):
        return httpx.Response(503) if ep == "meeting" else None

    e["world"].kokkai_fail = fail_fulltext
    assert run(e) == daily.EXIT_STOPPED
    first = last_record(e)
    assert first["stages"]["wikimedia"]["status"] == "done"
    assert first["stages"]["kokkai"]["status"] == "failed"
    staged = e["settings"].raw / "kokkai_daily" / AS_OF.isoformat()
    assert (staged / "meeting_list").is_dir()

    e["world"].kokkai_fail = None
    e["world"].kokkai_log.clear()
    e["world"].wiki_log.clear()
    assert run(e) == daily.EXIT_OK
    second = last_record(e)
    assert second["stages"]["wikimedia"]["status"] == "done_earlier"
    assert second["stages"]["kokkai"]["status"] == "done"
    assert e["world"].wiki_log == []
    # 会議の一覧は取り終えていたので、取り直さない。
    assert not any(ep == "meeting_list" for ep, _ in e["world"].kokkai_log)
    assert any(ep == "meeting" for ep, _ in e["world"].kokkai_log)
    assert len(records(e)) == 2


def test_failure_while_building_site_keeps_previous_site(env, monkeypatch):
    e = env
    site = make_old_site(e)

    def broken(data_dir, topics, out):
        Path(out).mkdir(parents=True)
        (Path(out) / "index.html").write_text("書きかけ", encoding="utf-8")
        raise RuntimeError("図を書けなかった")

    monkeypatch.setattr(daily.site_mod, "build", broken)
    assert run(e) == daily.EXIT_STOPPED
    rec = last_record(e)
    assert rec["stages"]["site"]["status"] == "failed"
    assert rec["stages"]["site"]["condition"] == "stage_failed"
    assert (site / "index.html").read_text(encoding="utf-8") == "前の日のサイト"

    monkeypatch.undo()
    assert run(e) == daily.EXIT_OK
    rec = last_record(e)
    assert rec["stages"]["attention"]["status"] == "done_earlier"
    assert rec["stages"]["site"]["status"] == "done"
    assert "前の日のサイト" not in (site / "index.html").read_text(encoding="utf-8")


def test_publish_is_skipped_unless_enabled(env, monkeypatch):
    calls = []
    monkeypatch.setattr(daily.publish_mod, "publish", lambda *a, **k: calls.append(1))
    assert run(env) == daily.EXIT_OK
    rec = last_record(env)
    assert rec["stages"]["publish"]["status"] == "done"
    assert rec["stages"]["publish"]["result"]["skipped"] is True
    assert calls == []


def test_publish_sends_site_when_enabled(env, monkeypatch):
    e = env
    e["settings"] = dataclasses.replace(
        e["settings"], publish_enabled=True, publish_branch="pages-test"
    )
    calls = []

    def fake(site_dir, **kw):
        calls.append((Path(site_dir), kw))
        return {"files": 1, "pushed": True}

    monkeypatch.setattr(daily.publish_mod, "publish", fake)
    assert run(e) == daily.EXIT_OK
    assert len(calls) == 1
    site_dir, kw = calls[0]
    assert site_dir == e["settings"].site_dir
    assert kw["branch"] == "pages-test"
    assert kw["message"].startswith("サイトを更新（")


def test_publish_failure_stops_and_keeps_new_site(env, monkeypatch):
    e = env
    e["settings"] = dataclasses.replace(e["settings"], publish_enabled=True)

    def broken(*a, **k):
        raise daily.publish_mod.PublishError("送れなかった")

    monkeypatch.setattr(daily.publish_mod, "publish", broken)
    assert run(e) == daily.EXIT_STOPPED
    rec = last_record(e)
    assert rec["stages"]["site"]["status"] == "done"
    assert rec["stages"]["publish"]["status"] == "failed"
    assert rec["stages"]["publish"]["condition"] == "stage_failed"
    assert (e["settings"].site_dir / "index.html").exists()


def test_record_is_one_file_per_run_with_times_and_counts(env):
    e = env
    run(e, env_vars={})
    run(e)
    recs = records(e)
    assert len(recs) == 2
    rec = recs[-1]
    assert rec["started_at"] and rec["finished_at"]
    assert rec["stages"]["wikimedia"]["result"]["articles_updated"] == 3
    assert rec["stages"]["kokkai"]["result"]["requests"] > 0


# ---------------------------------------------------------------- 系列をつなぐ


def test_merge_series_later_fetch_wins_and_gap_stops():
    a = pw.Series(
        200, D(2026, 1, 1), D(2026, 1, 3), {D(2026, 1, 1): 5, D(2026, 1, 3): 7}
    )
    b = pw.Series(200, D(2026, 1, 3), D(2026, 1, 4), {D(2026, 1, 4): 9})
    m = pw.merge_series([a, b])
    assert (m.start, m.end) == (D(2026, 1, 1), D(2026, 1, 4))
    # 1月3日は後の取得では応答になかった（閲覧0）。前の値で埋めない。
    assert m.views == {D(2026, 1, 1): 5, D(2026, 1, 4): 9}
    gap = pw.Series(200, D(2026, 1, 6), D(2026, 1, 6), {D(2026, 1, 6): 1})
    with pytest.raises(pw.PageviewsDataError):
        pw.merge_series([a, gap])


def test_merged_build_keeps_missing_as_null(env):
    e = env
    assert run(e) == daily.EXIT_OK
    pv = pq.read_table(e["settings"].interim / "pageviews_daily.parquet").to_pydict()
    rows = dict(
        zip(zip(pv["article"], pv["date"], strict=True), pv["views"], strict=True)
    )
    assert rows[("りんご税", D(2026, 11, 14))] == 100
    assert None not in pv["views"]  # 初版が2010年なので、取得期間の中に欠測はない
