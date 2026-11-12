"""国会会議録検索システム 検索用APIの取得。

仕様は docs/api_notes.md、取得の方針は docs/design.md 2.1節にある。
応答のJSONは加工せず、1リクエスト1ファイルで data/raw/kokkai/ 以下に保存する。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import httpx
import yaml

BASE_URL = "https://kokkai.ndl.go.jp/api"
USER_AGENT_ENV = "KA_USER_AGENT"

# 公式の利用条件は「取得し終えてから数秒程度」あけることを求めている。
# 3秒より短くできないよう、定数にして引数や設定には出さない。
MIN_INTERVAL = 3.0
# 再試行の待ち時間（秒）。最大5回まで、延ばしながら待つ。
RETRY_BACKOFF = (10.0, 20.0, 40.0, 80.0, 160.0)
TIMEOUT = 60.0

PAGE_SIZE = {"speech": 100, "meeting": 10, "meeting_list": 100}
LIST_KEY = {
    "speech": "speechRecord",
    "meeting": "meetingRecord",
    "meeting_list": "meetingRecord",
}
BUSY_CODE = "19001"

DEFAULT_DATA_DIR = Path("data/raw/kokkai")
DEFAULT_TOPICS = Path("config/topics.yaml")
KEYWORD_FIRST_DAY = date(2016, 1, 1)


class KokkaiError(Exception):
    """取得を続けられないときの基底の例外。"""


class MissingUserAgentError(KokkaiError):
    pass


class RequestRejected(KokkaiError):
    """再試行しても変わらない拒否（検索条件の誤りなど）。"""

    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body}")
        self.status = status
        self.body = body


class RetriesExhausted(KokkaiError):
    pass


class UnexpectedResponse(KokkaiError):
    pass


def _error_code(data: object) -> str | None:
    """エラー応答の message の先頭にあるかっこ書きのコードを返す。"""
    if isinstance(data, dict) and isinstance(data.get("message"), str):
        m = re.match(r"\((\d{5})\)", data["message"])
        if m:
            return m.group(1)
    return None


@dataclass
class Stats:
    requests: int = 0
    retries: int = 0
    failures: int = 0
    pages_saved: int = 0
    pages_skipped: int = 0


class KokkaiClient:
    """直列で1件ずつ取得するクライアント。

    待ち時間は、直前の応答を受け取り終えた時刻から数える。sleep と clock は
    テストで差し替えるためだけに受け取る。
    """

    def __init__(
        self,
        user_agent: str | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[dict], None] | None = None,
    ):
        ua = user_agent if user_agent is not None else os.environ.get(USER_AGENT_ENV)
        if not ua or not ua.strip():
            raise MissingUserAgentError(
                f"環境変数 {USER_AGENT_ENV} が未設定のため、送信せずに止めた。"
            )
        self._http = httpx.Client(
            headers={"User-Agent": ua.strip()},
            timeout=TIMEOUT,
            transport=transport,
        )
        self._sleep = sleep
        self._clock = clock
        self._log = log or (lambda event: None)
        self._last_done: float | None = None
        self.stats = Stats()

    def close(self) -> None:
        self._http.close()

    def _pace(self, min_gap: float) -> None:
        if self._last_done is None:
            return
        wait = self._last_done + min_gap - self._clock()
        if wait > 0:
            self._sleep(wait)

    def fetch(self, endpoint: str, params: dict) -> tuple[bytes, dict]:
        """1リクエストを送り、(生の本文, 解析したJSON) を返す。"""
        url = f"{BASE_URL}/{endpoint}"
        attempt = 0
        while True:
            gap = MIN_INTERVAL if attempt == 0 else RETRY_BACKOFF[attempt - 1]
            self._pace(max(MIN_INTERVAL, gap))
            self.stats.requests += 1
            reason: str | None = None
            try:
                resp = self._http.get(url, params=params)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                self._last_done = self._clock()
                reason = f"{type(exc).__name__}"
            else:
                self._last_done = self._clock()
                data = _parse_json(resp.content)
                code = _error_code(data)
                if resp.status_code >= 500:
                    reason = f"HTTP {resp.status_code}"
                elif code == BUSY_CODE:
                    reason = f"HTTP {resp.status_code} (19001)"
                elif resp.status_code != 200 or code is not None:
                    self.stats.failures += 1
                    body = resp.text[:2000]
                    self._log(
                        {
                            "event": "rejected",
                            "endpoint": endpoint,
                            "params": params,
                            "status": resp.status_code,
                            "body": body,
                        }
                    )
                    raise RequestRejected(resp.status_code, body)
                elif not isinstance(data, dict):
                    self.stats.failures += 1
                    self._log(
                        {
                            "event": "unexpected",
                            "endpoint": endpoint,
                            "params": params,
                            "status": resp.status_code,
                            "body": resp.text[:300],
                        }
                    )
                    raise UnexpectedResponse(
                        f"JSONオブジェクトではない応答（HTTP {resp.status_code}）"
                    )
                else:
                    return resp.content, data

            if attempt >= len(RETRY_BACKOFF):
                self.stats.failures += 1
                self._log(
                    {
                        "event": "exhausted",
                        "endpoint": endpoint,
                        "params": params,
                        "reason": reason,
                    }
                )
                raise RetriesExhausted(
                    f"再試行{len(RETRY_BACKOFF)}回でも成功しなかった（{reason}）"
                )
            attempt += 1
            self.stats.retries += 1
            self._log(
                {
                    "event": "retry",
                    "endpoint": endpoint,
                    "params": params,
                    "reason": reason,
                    "retry": attempt,
                }
            )


def _parse_json(content: bytes) -> object:
    try:
        return json.loads(content)
    except ValueError:
        return None


def check_page(endpoint: str, data: dict, start: int) -> None:
    """応答が api_notes.md 4.2節の形かを確かめる。違えば止める。"""
    for key in ("numberOfRecords", "numberOfReturn", "startRecord"):
        v = data.get(key)
        if not isinstance(v, int) or isinstance(v, bool):
            raise UnexpectedResponse(f"{key} が整数でない: {v!r}")
    if data["startRecord"] != start:
        raise UnexpectedResponse(
            f"startRecord が要求と違う: {data['startRecord']} (要求 {start})"
        )
    nxt = data.get("nextRecordPosition")
    if nxt is not None and (not isinstance(nxt, int) or isinstance(nxt, bool)):
        raise UnexpectedResponse(
            f"nextRecordPosition が整数でも null でもない: {nxt!r}"
        )
    if data["numberOfReturn"] > 0:
        records = data.get(LIST_KEY[endpoint])
        if not isinstance(records, list) or len(records) != data["numberOfReturn"]:
            raise UnexpectedResponse(
                f"{LIST_KEY[endpoint]} が配列でない、または件数が合わない"
            )


class Store:
    """生JSONとマニフェストの保存先。"""

    def __init__(self, root: Path, now: Callable[[], datetime] | None = None):
        self.root = Path(root)
        self._now = now or (lambda: datetime.now(UTC))
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.jsonl"

    def exists(self, rel: Path) -> bool:
        return (self.root / rel).is_file()

    def read_json(self, rel: Path) -> dict:
        data = _parse_json((self.root / rel).read_bytes())
        if not isinstance(data, dict):
            raise UnexpectedResponse(f"保存済みのファイルがJSONとして読めない: {rel}")
        return data

    def write_raw(self, rel: Path, raw: bytes) -> None:
        # 一時ファイルに書いてから名前を変え、途中で止まっても壊れたファイルを残さない。
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, path)

    def log(self, event: dict) -> None:
        line = {"time": self._now().isoformat(timespec="seconds"), **event}
        with self.manifest_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def date_chunks(start: date, end: date, unit: str) -> Iterator[tuple[date, date]]:
    """[start, end] を暦の年または月で区切る。端は start と end で切る。"""
    if unit not in ("year", "month"):
        raise ValueError(unit)
    cur = start
    while cur <= end:
        if unit == "year":
            edge = date(cur.year, 12, 31)
        else:
            first_next = date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
            edge = first_next - timedelta(days=1)
        stop = min(edge, end)
        yield cur, stop
        cur = stop + timedelta(days=1)


def fetch_pages(
    client: KokkaiClient,
    store: Store,
    endpoint: str,
    params: dict,
    rel_dir: Path,
    *,
    label: dict,
) -> None:
    """1つの検索条件について、最後のページまで取る。保存済みのページは取り直さない。"""
    size = PAGE_SIZE[endpoint]
    start = 1
    # 結果は新しい順で、会議録は後から掲載が増える。途中で総件数が変わると
    # ページの境目がずれ、重複や取りこぼしが黙って起きるので、変わったら止める。
    total: int | None = None

    def check_total(data: dict, query: dict | None) -> None:
        nonlocal total
        if total is None:
            total = data["numberOfRecords"]
        elif data["numberOfRecords"] != total:
            msg = (
                f"{rel_dir.as_posix()} の検索の途中で numberOfRecords が"
                f" {total} 件から {data['numberOfRecords']} 件に変わった。"
                "ページの境目がずれているので、このディレクトリを消して取り直す必要がある。"
            )
            store.log(
                {
                    "event": "unexpected",
                    "endpoint": endpoint,
                    "params": query,
                    "path": rel_dir.as_posix(),
                    "body": msg,
                }
            )
            client.stats.failures += 1
            raise UnexpectedResponse(msg)

    while True:
        rel = rel_dir / f"{start:07d}.json"
        if store.exists(rel):
            data = store.read_json(rel)
            check_page(endpoint, data, start)
            check_total(data, None)
            client.stats.pages_skipped += 1
        else:
            query = {
                **params,
                "startRecord": start,
                "maximumRecords": size,
                "recordPacking": "json",
            }
            raw, data = client.fetch(endpoint, query)
            try:
                check_page(endpoint, data, start)
            except UnexpectedResponse:
                store.log(
                    {
                        "event": "unexpected",
                        "endpoint": endpoint,
                        "params": query,
                        "body": raw[:300].decode("utf-8", "replace"),
                    }
                )
                client.stats.failures += 1
                raise
            check_total(data, query)
            store.write_raw(rel, raw)
            client.stats.pages_saved += 1
            store.log(
                {
                    "event": "page",
                    "endpoint": endpoint,
                    "params": query,
                    **label,
                    "path": rel.as_posix(),
                    "number_of_records": data["numberOfRecords"],
                    "number_of_return": data["numberOfReturn"],
                    "next_record_position": data.get("nextRecordPosition"),
                }
            )
        nxt = data.get("nextRecordPosition")
        if nxt is None:
            return
        if nxt <= start:
            raise UnexpectedResponse(f"nextRecordPosition が進まない: {start} -> {nxt}")
        start = nxt


def fetch_year_counts(
    client: KokkaiClient,
    store: Store,
    first_year: int,
    last_year: int,
    as_of: date,
) -> dict[int, int]:
    """日付だけを条件にした speech 検索の numberOfRecords を年ごとに取る。"""
    counts: dict[int, int] = {}
    for year in range(first_year, last_year + 1):
        rel = Path("counts") / as_of.isoformat() / f"{year}.json"
        if store.exists(rel):
            data = store.read_json(rel)
            check_page("speech", data, 1)
            client.stats.pages_skipped += 1
        else:
            query = {
                "from": f"{year}-01-01",
                "until": f"{year}-12-31",
                "startRecord": 1,
                "maximumRecords": 1,
                "recordPacking": "json",
            }
            raw, data = client.fetch("speech", query)
            check_page("speech", data, 1)
            store.write_raw(rel, raw)
            client.stats.pages_saved += 1
            store.log(
                {
                    "event": "count",
                    "endpoint": "speech",
                    "params": query,
                    "year": year,
                    "as_of": as_of.isoformat(),
                    "path": rel.as_posix(),
                    "number_of_records": data["numberOfRecords"],
                }
            )
        counts[year] = data["numberOfRecords"]
    return counts


def load_keywords(topics_path: Path) -> list[str]:
    """採用した論点の diet_keywords と diet_exclude を、重複なしで並べる。"""
    topics = yaml.safe_load(Path(topics_path).read_text(encoding="utf-8"))
    seen: dict[str, None] = {}
    for t in topics:
        if t.get("status") != "approved":
            continue
        for word in [*t.get("diet_keywords", []), *t.get("diet_exclude", [])]:
            seen.setdefault(word, None)
    words = list(seen)
    for w in words:
        # 空白区切りはAND検索になる。語の中に空白があると意図と違う検索になる。
        if not w or re.search(r"\s", w):
            raise ValueError(f"キーワードが空、または空白を含む: {w!r}")
    return words


def fetch_keywords(
    client: KokkaiClient,
    store: Store,
    keywords: list[str],
    start: date,
    end: date,
    unit: str = "year",
) -> None:
    for word in keywords:
        for lo, hi in date_chunks(start, end, unit):
            rel_dir = Path("speech") / quote(word, safe="") / f"{lo}_{hi}"
            params = {"any": word, "from": lo.isoformat(), "until": hi.isoformat()}
            fetch_pages(
                client,
                store,
                "speech",
                params,
                rel_dir,
                label={
                    "keyword": word,
                    "from": lo.isoformat(),
                    "until": hi.isoformat(),
                },
            )


def fetch_meetings(
    client: KokkaiClient,
    store: Store,
    start: date,
    end: date,
    unit: str = "month",
) -> None:
    for lo, hi in date_chunks(start, end, unit):
        rel_dir = Path("meeting") / f"{lo}_{hi}"
        params = {"from": lo.isoformat(), "until": hi.isoformat()}
        fetch_pages(
            client,
            store,
            "meeting",
            params,
            rel_dir,
            label={"from": lo.isoformat(), "until": hi.isoformat()},
        )


def fetch_meeting_list(
    client: KokkaiClient,
    store: Store,
    start: date,
    end: date,
    unit: str = "month",
) -> None:
    """会議の一覧と、各会議の発言の一覧（本文なし）を取る。

    日ごとの会議数と発言数を、本文を取っていない期間についても数えるために使う。
    """
    for lo, hi in date_chunks(start, end, unit):
        rel_dir = Path("meeting_list") / f"{lo}_{hi}"
        params = {"from": lo.isoformat(), "until": hi.isoformat()}
        fetch_pages(
            client,
            store,
            "meeting_list",
            params,
            rel_dir,
            label={"from": lo.isoformat(), "until": hi.isoformat()},
        )


def summarize(root: Path) -> dict:
    """保存済みのファイルから、ページ数と件数を数える。"""
    root = Path(root)
    out: dict = {"meeting": {"pages": 0, "meetings": 0, "speeches": 0}}
    out["speech"] = {"requests": 0, "searches": 0, "hits": 0}
    for path in sorted((root / "meeting").glob("*/*.json")):
        data = json.loads(path.read_bytes())
        out["meeting"]["pages"] += 1
        records = data.get("meetingRecord") or []
        out["meeting"]["meetings"] += len(records)
        out["meeting"]["speeches"] += sum(
            len(m.get("speechRecord") or []) for m in records
        )
    for path in sorted((root / "speech").glob("*/*/*.json")):
        data = json.loads(path.read_bytes())
        out["speech"]["requests"] += 1
        if path.name == f"{1:07d}.json":
            out["speech"]["searches"] += 1
            out["speech"]["hits"] += data["numberOfRecords"]
    return out


def _date(text: str) -> date:
    return date.fromisoformat(text)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m kokkai_agenda.kokkai")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("counts", help="年ごとの総発言数を取る")
    c.add_argument("--first-year", type=int, default=2016)
    c.add_argument("--last-year", type=int, default=date.today().year)

    k = sub.add_parser("keywords", help="論点のキーワードに一致した発言を取る")
    k.add_argument("--from", dest="start", type=_date, default=KEYWORD_FIRST_DAY)
    k.add_argument("--until", dest="end", type=_date, default=date.today())
    k.add_argument("--topics", type=Path, default=DEFAULT_TOPICS)

    m = sub.add_parser("meetings", help="会議単位で全発言の本文を取る")
    m.add_argument("--from", dest="start", type=_date, required=True)
    m.add_argument("--until", dest="end", type=_date, required=True)

    ml = sub.add_parser("meeting-list", help="会議と発言の一覧（本文なし）を取る")
    ml.add_argument("--from", dest="start", type=_date, default=KEYWORD_FIRST_DAY)
    ml.add_argument("--until", dest="end", type=_date, required=True)

    sub.add_parser("summary", help="保存済みのファイルの件数を数える")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "summary":
        print(json.dumps(summarize(args.data_dir), ensure_ascii=False, indent=2))
        return 0

    store = Store(args.data_dir)
    try:
        client = KokkaiClient(log=store.log)
    except MissingUserAgentError as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 2

    began = time.monotonic()
    try:
        if args.command == "counts":
            counts = fetch_year_counts(
                client, store, args.first_year, args.last_year, date.today()
            )
            for year, n in counts.items():
                print(f"{year}\t{n}")
        elif args.command == "keywords":
            words = load_keywords(args.topics)
            print(f"キーワード {len(words)} 語", file=sys.stderr)
            fetch_keywords(client, store, words, args.start, args.end)
        elif args.command == "meetings":
            fetch_meetings(client, store, args.start, args.end)
        elif args.command == "meeting-list":
            fetch_meeting_list(client, store, args.start, args.end)
    except KokkaiError as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        _print_stats(client, began)
        return 1
    finally:
        client.close()
    _print_stats(client, began)
    return 0


def _print_stats(client: KokkaiClient, began: float) -> None:
    s = client.stats
    print(
        f"送信 {s.requests} 回、保存 {s.pages_saved} ページ、"
        f"取得済みで省略 {s.pages_skipped} ページ、再試行 {s.retries} 回、"
        f"失敗 {s.failures} 回、{time.monotonic() - began:.0f} 秒",
        file=sys.stderr,
    )


if __name__ == "__main__":
    sys.exit(main())
