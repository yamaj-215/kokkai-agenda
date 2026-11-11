"""Wikimedia の閲覧数（Pageviews API）と記事の状態（MediaWiki API）の取得。

生の応答は加工せずに ``data/raw/wikimedia/`` へ置く。1リクエストが1ファイルで、
条件・時刻・件数・警告は同じ場所の ``manifest.jsonl`` に1行ずつ追記する。
取得済みのリクエストは取り直さないので、途中で止まっても同じコマンドで再開できる。

Pageviews API は閲覧数が0の日を応答に含めない。ここでは補わず、そのまま保存する。
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import os
import sys
import tempfile
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import yaml

log = logging.getLogger("kokkai_agenda.wikimedia")

PAGEVIEWS_BASE = "https://wikimedia.org/api/rest_v1/metrics/pageviews"
MEDIAWIKI_API = "https://ja.wikipedia.org/w/api.php"
PROJECT = "ja.wikipedia"
ACCESS = "all-access"
AGENT = "user"

DEFAULT_TOPICS = Path("config/topics.yaml")
DEFAULT_OUT = Path("data/raw/wikimedia")
DEFAULT_START = dt.date(2016, 1, 1)
DEFAULT_END = dt.date(2026, 10, 31)

MIN_INTERVAL = 1.0  # 応答を受け取り終えてから次の送信までの下限（秒）
MAX_RETRIES = 5
BACKOFF_BASE = 2.0  # 5xx・タイムアウトの待ち時間の初項（秒）
FALLBACK_RETRY_AFTER = 5.0  # 429 に Retry-After がないときの待ち時間（秒）
MAX_INTERVAL = 8.0  # 429 が出たあとに広げる間隔の上限（秒）
MW_BATCH = 50  # action=query が1回に受け付ける題名の数
TIMEOUT = 60.0


class UserAgentError(RuntimeError):
    """KA_USER_AGENT が未設定のとき。"""


class FetchError(RuntimeError):
    """再試行しても取れない、または再試行しても意味のない応答。"""


def get_user_agent(env: dict[str, str] | None = None) -> str:
    """環境変数 KA_USER_AGENT を読む。未設定・空なら、送信前に止める。"""
    value = (os.environ if env is None else env).get("KA_USER_AGENT", "").strip()
    if not value:
        raise UserAgentError(
            "環境変数 KA_USER_AGENT が未設定。Wikimedia のUser-Agent方針は"
            "ツール名・版・連絡先を求めている。"
            "例: KA_USER_AGENT='tool/0.1 (連絡先のURLかメールアドレス)'"
        )
    return value


# ---------------------------------------------------------------- URL


def encode_title(title: str) -> str:
    """記事名をパスの1区間として使える形にする。

    空白は下線にする。斜線も %2F にしないと、経路の区切りとみなされて404になる
    （AC/DC で確かめた）。
    """
    return quote(title.strip().replace(" ", "_"), safe="")


def _ymd(d: dt.date) -> str:
    return d.strftime("%Y%m%d")


def article_url(title: str, start: dt.date, end: dt.date) -> str:
    return (
        f"{PAGEVIEWS_BASE}/per-article/{PROJECT}/{ACCESS}/{AGENT}/"
        f"{encode_title(title)}/daily/{_ymd(start)}/{_ymd(end)}"
    )


def aggregate_url(start: dt.date, end: dt.date) -> str:
    return (
        f"{PAGEVIEWS_BASE}/aggregate/{PROJECT}/{ACCESS}/{AGENT}/daily/"
        f"{_ymd(start)}/{_ymd(end)}"
    )


def top_url(day: dt.date) -> str:
    return f"{PAGEVIEWS_BASE}/top/{PROJECT}/{ACCESS}/{day:%Y/%m/%d}"


# ---------------------------------------------------------------- 取得


class Fetcher:
    """直列・間隔つきの取得器。待ち時間の関数と時計は差し替えられる。"""

    def __init__(
        self,
        user_agent: str,
        *,
        interval: float = MIN_INTERVAL,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        max_retries: int = MAX_RETRIES,
    ) -> None:
        if interval < MIN_INTERVAL:
            raise ValueError(f"間隔は {MIN_INTERVAL} 秒以上にする（指定: {interval}）")
        self.interval = interval
        self._sleep = sleep
        self._clock = clock
        self._max_retries = max_retries
        self._last_done: float | None = None
        self._client = httpx.Client(
            headers={"User-Agent": user_agent},
            transport=transport,
            timeout=TIMEOUT,
        )
        self.requests = 0  # 送った回数（再試行を含む）
        self.retries_429 = 0
        self.retries_other = 0  # 5xx・タイムアウト・接続エラー

    def close(self) -> None:
        self._client.close()

    def _wait_turn(self) -> None:
        if self._last_done is None:
            return
        wait = self.interval - (self._clock() - self._last_done)
        if wait > 0:
            self._sleep(wait)

    def get(
        self, url: str, params: dict[str, str] | None = None
    ) -> tuple[httpx.Response, int]:
        """GET して (応答, 試行回数) を返す。404 は呼び出し側が記録する。"""
        attempt = 0
        while True:
            attempt += 1
            self._wait_turn()
            self.requests += 1
            try:
                resp = self._client.get(url, params=params)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                self._last_done = self._clock()
                if attempt > self._max_retries:
                    raise FetchError(f"再試行の上限: {url}: {exc!r}") from exc
                self.retries_other += 1
                delay = BACKOFF_BASE * 2 ** (attempt - 1)
                log.warning(
                    "通信エラー（%r）。%.0f秒後に再試行 (%d)", exc, delay, attempt
                )
                self._sleep(delay)
                continue
            self._last_done = self._clock()
            code = resp.status_code
            if code == 429:
                if attempt > self._max_retries:
                    raise FetchError(f"429 が続いたので止める: {url}")
                self.retries_429 += 1
                delay = _retry_after(resp)
                # 続けて叩かないよう、以後の間隔も広げる。
                self.interval = min(self.interval * 2, MAX_INTERVAL)
                log.warning(
                    "429。%.0f秒待って再試行 (%d)。以後の間隔は%.0f秒",
                    delay,
                    attempt,
                    self.interval,
                )
                self._sleep(delay)
                continue
            if code >= 500:
                if attempt > self._max_retries:
                    raise FetchError(f"{code} が続いたので止める: {url}")
                self.retries_other += 1
                delay = BACKOFF_BASE * 2 ** (attempt - 1)
                log.warning("%d。%.0f秒後に再試行 (%d)", code, delay, attempt)
                self._sleep(delay)
                continue
            if code == 404 or 200 <= code < 300:
                return resp, attempt
            raise FetchError(f"{code} は再試行しない: {url}: {resp.text[:200]}")


def _retry_after(resp: httpx.Response) -> float:
    raw = resp.headers.get("Retry-After")
    if raw is None:
        return FALLBACK_RETRY_AFTER
    raw = raw.strip()
    try:
        return max(float(raw), 0.0)
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(raw)
        return max((when - dt.datetime.now(when.tzinfo)).total_seconds(), 0.0)
    except (TypeError, ValueError):
        return FALLBACK_RETRY_AFTER


# ---------------------------------------------------------------- 保存


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class RawStore:
    """生の応答と manifest.jsonl。1リクエストにつき応答1ファイルと記録1行。"""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.manifest_path = root / "manifest.jsonl"
        self.records: dict[str, dict[str, Any]] = {}
        if self.manifest_path.exists():
            for line in self.manifest_path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # 書き込み中に止まった末尾の行
                self.records[rec["id"]] = rec

    def done(self, req_id: str) -> bool:
        rec = self.records.get(req_id)
        if rec is None or rec.get("status") == 404:
            # 直近の日の404は、データが未登録なだけのことがある。次の実行で取り直す。
            return False
        return (self.root / rec["path"]).exists()

    def save(self, req_id: str, rel_path: str, body: bytes, record: dict) -> None:
        # 応答ファイルを先に確定させ、そのあとで記録を足す。
        _atomic_write(self.root / rel_path, body)
        record = {"id": req_id, "path": rel_path, **record}
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with self.manifest_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.records[req_id] = record

    def read(self, req_id: str) -> bytes:
        return (self.root / self.records[req_id]["path"]).read_bytes()


def _now_iso(now: Callable[[], dt.datetime]) -> str:
    return now().astimezone(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


@dataclass
class Summary:
    fetched: int = 0
    skipped: int = 0
    not_found: int = 0
    warnings: list[str] = field(default_factory=list)


def _count_and_span(kind: str, data: Any) -> tuple[int, str | None, str | None]:
    """件数と、系列の最初・最後の日（YYYY-MM-DD）。保存する本体には手を加えない。"""
    items = data.get("items", []) if isinstance(data, dict) else []
    if kind == "top":
        arts = items[0].get("articles", []) if items else []
        return len(arts), None, None
    stamps = sorted(i["timestamp"][:8] for i in items if "timestamp" in i)
    if not stamps:
        return 0, None, None

    def fmt(s: str) -> str:
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"

    return len(items), fmt(stamps[0]), fmt(stamps[-1])


def fetch_one(
    fetcher: Fetcher,
    store: RawStore,
    summary: Summary,
    *,
    kind: str,
    req_id: str,
    rel_path: str,
    url: str,
    condition: dict[str, Any],
    expected_days: int | None = None,
    now: Callable[[], dt.datetime] = _utcnow,
) -> None:
    """1リクエストを取って保存する。保存済みなら何もしない。"""
    if store.done(req_id):
        summary.skipped += 1
        return
    resp, attempts = fetcher.get(url)
    warnings: list[str] = []
    n, first, last = 0, None, None
    if resp.status_code == 404:
        summary.not_found += 1
        detail = _problem_detail(resp)
        warnings.append(
            "404。記事がない、その期間に閲覧がない、データが未登録のいずれか"
            f"（APIは区別しない）: {detail}"
        )
    else:
        n, first, last = _count_and_span(kind, resp.json())
        if expected_days is not None and kind == "aggregate" and n < expected_days:
            warnings.append(f"全体の系列が{expected_days}日に対して{n}日分しかない")
    record = {
        "kind": kind,
        "url": url,
        "condition": condition,
        "requested_at": _now_iso(now),
        "status": resp.status_code,
        "attempts": attempts,
        "items": n,
        "first_date": first,
        "last_date": last,
        "warnings": warnings,
    }
    store.save(req_id, rel_path, resp.content, record)
    summary.fetched += 1
    for w in warnings:
        label = condition.get("article") or condition.get("date") or kind
        summary.warnings.append(f"{label}: {w}")
        log.warning("%s: %s", label, w)


def _problem_detail(resp: httpx.Response) -> str:
    try:
        return str(resp.json().get("detail", ""))[:120]
    except ValueError:
        return ""


# ---------------------------------------------------------------- 論点


@dataclass(frozen=True)
class Topic:
    id: str
    name: str
    articles: tuple[str, ...]


def load_topics(path: Path = DEFAULT_TOPICS) -> list[Topic]:
    """status が approved の論点だけを返す。"""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [
        Topic(t["id"], t["name"], tuple(a.strip() for a in t["wiki_articles"]))
        for t in raw
        if t.get("status") == "approved"
    ]


def unique_articles(topics: Iterable[Topic]) -> list[str]:
    """記事名ごとに1系列。論点をまたいで重なる名前は1回だけ取る。"""
    seen: dict[str, None] = {}
    for t in topics:
        for a in t.articles:
            seen.setdefault(a, None)
    return list(seen)


# ---------------------------------------------------------------- 記事の状態


def _chunks(seq: list[str], n: int) -> Iterable[list[str]]:
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def _normalize(title: str) -> str:
    return title.strip().replace("_", " ")


def analyze_status(
    topics: list[Topic], responses: list[dict[str, Any]]
) -> dict[str, Any]:
    """MediaWiki API の応答から、記事ごとの状態と警告を作る。

    警告にするもの:
    - 記事が存在しない。
    - 一覧にある転送元の転送先が、同じ論点の一覧にない。
    - 一覧の先頭（現在の記事名とみなす）が転送になっている。改名のしるし。
    - 曖昧さ回避ページである（転送先がそうである場合を含む）。
    """
    redirects: dict[str, str] = {}
    normalized: dict[str, str] = {}
    pages: dict[str, dict[str, Any]] = {}
    for r in responses:
        q = r.get("query", {})
        for item in q.get("normalized", []):
            normalized[item["from"]] = item["to"]
        for item in q.get("redirects", []):
            redirects[item["from"]] = item["to"]
        for p in q.get("pages", []):
            pages[p["title"]] = p

    def is_dab(page: dict[str, Any]) -> bool:
        return "disambiguation" in page.get("pageprops", {})

    articles: dict[str, dict[str, Any]] = {}
    warnings: list[dict[str, str]] = []

    def warn(article: str, code: str, message: str) -> None:
        warnings.append({"article": article, "code": code, "message": message})
        articles[article]["warnings"].append(code)

    for topic in topics:
        listed = {_normalize(a) for a in topic.articles}
        for idx, name in enumerate(topic.articles):
            title = normalized.get(name, _normalize(name))
            info = articles.setdefault(
                name,
                {"topics": [], "title": title, "warnings": []},
            )
            info["topics"].append(topic.id)
            if len(info["topics"]) > 1:
                continue  # 状態の判定は最初に出た論点で1回だけ
            target = redirects.get(title)
            final = target
            hops = 0
            while final in redirects and hops < 10:  # 二重転送をたどる
                final = redirects[final]
                hops += 1
            page = pages.get(final or title, {})
            exists = bool(page) and not page.get("missing", False)
            info.update(
                exists=exists,
                redirect_to=target,
                disambiguation=exists and is_dab(page),
                is_current_name=(idx == 0),
            )
            if not exists:
                where = f"（転送先 {target}）" if target else ""
                warn(name, "missing", f"記事が存在しない{where}")
                continue
            if target is not None:
                if idx == 0:
                    warn(
                        name,
                        "renamed",
                        f"現在の記事名とした先頭が転送になっている。転送先は {target}。"
                        "改名された可能性がある",
                    )
                if target not in listed:
                    warn(
                        name,
                        "redirect_target_not_listed",
                        f"転送先 {target} が同じ論点の一覧にない",
                    )
            if info["disambiguation"]:
                warn(name, "disambiguation", "曖昧さ回避ページ")
    return {"articles": articles, "warnings": warnings}


def run_check(
    fetcher: Fetcher,
    store: RawStore,
    topics: list[Topic],
    summary: Summary,
    *,
    now: Callable[[], dt.datetime] = _utcnow,
) -> dict[str, Any]:
    names = unique_articles(topics)
    today = now().astimezone(dt.UTC).strftime("%Y%m%d")
    responses: list[dict[str, Any]] = []
    for batch in _chunks(names, MW_BATCH):
        digest = hashlib.sha1("|".join(batch).encode()).hexdigest()[:10]
        req_id = f"mw-status-{today}-{digest}"
        rel = f"status/{req_id}.json"
        params = {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "redirects": "1",
            "prop": "pageprops",
            "ppprop": "disambiguation",
            "titles": "|".join(batch),
        }
        if store.done(req_id):
            summary.skipped += 1
        else:
            resp, attempts = fetcher.get(MEDIAWIKI_API, params=params)
            if resp.status_code != 200:
                raise FetchError(f"MediaWiki API が {resp.status_code} を返した")
            data = resp.json()
            if "error" in data:
                raise FetchError(f"MediaWiki API のエラー: {data['error']}")
            store.save(
                req_id,
                rel,
                resp.content,
                {
                    "kind": "mw-status",
                    "url": MEDIAWIKI_API,
                    "condition": {"params": params},
                    "requested_at": _now_iso(now),
                    "status": resp.status_code,
                    "attempts": attempts,
                    "items": len(data.get("query", {}).get("pages", [])),
                    "first_date": None,
                    "last_date": None,
                    "warnings": [],
                },
            )
            summary.fetched += 1
        responses.append(json.loads(store.read(req_id)))
    result = analyze_status(topics, responses)
    result["generated_at"] = _now_iso(now)
    result["note"] = "articles の先頭を現在の記事名、残りを転送元などとみなして判定した"
    _atomic_write(
        store.root / "status" / "article_status.json",
        json.dumps(result, ensure_ascii=False, indent=1).encode("utf-8"),
    )
    for w in result["warnings"]:
        line = f"{w['article']}: [{w['code']}] {w['message']}"
        summary.warnings.append(line)
        log.warning(line)
    return result


# ---------------------------------------------------------------- 取得の入口


def _short_name(title: str) -> str:
    """ファイル名用の短い識別子。記事名の百分率符号化は長く、Windows の
    パス長の上限（260字）に当たるので使わない。対応は manifest.jsonl にある。"""
    return hashlib.sha1(title.strip().encode("utf-8")).hexdigest()[:16]


def fetch_articles(
    fetcher: Fetcher,
    store: RawStore,
    topics: list[Topic],
    start: dt.date,
    end: dt.date,
    summary: Summary,
    *,
    now: Callable[[], dt.datetime] = _utcnow,
) -> None:
    for name in unique_articles(topics):
        key = f"{encode_title(name)}__{_ymd(start)}_{_ymd(end)}"
        fetch_one(
            fetcher,
            store,
            summary,
            kind="per-article",
            req_id=f"per-article-{key}",
            rel_path=f"per-article/{_short_name(name)}__{_ymd(start)}_{_ymd(end)}.json",
            url=article_url(name, start, end),
            condition={
                "article": name,
                "start": start.isoformat(),
                "end": end.isoformat(),
                "project": PROJECT,
                "access": ACCESS,
                "agent": AGENT,
            },
            now=now,
        )


def fetch_aggregate(
    fetcher: Fetcher,
    store: RawStore,
    start: dt.date,
    end: dt.date,
    summary: Summary,
    *,
    now: Callable[[], dt.datetime] = _utcnow,
) -> None:
    key = f"{_ymd(start)}_{_ymd(end)}"
    fetch_one(
        fetcher,
        store,
        summary,
        kind="aggregate",
        req_id=f"aggregate-{key}",
        rel_path=f"aggregate/{key}.json",
        url=aggregate_url(start, end),
        condition={
            "start": start.isoformat(),
            "end": end.isoformat(),
            "project": PROJECT,
            "access": ACCESS,
            "agent": AGENT,
        },
        expected_days=(end - start).days + 1,
        now=now,
    )


def fetch_top(
    fetcher: Fetcher,
    store: RawStore,
    start: dt.date,
    end: dt.date,
    summary: Summary,
    *,
    now: Callable[[], dt.datetime] = _utcnow,
) -> None:
    day = start
    while day <= end:
        fetch_one(
            fetcher,
            store,
            summary,
            kind="top",
            req_id=f"top-{_ymd(day)}",
            rel_path=f"top/{_ymd(day)}.json",
            url=top_url(day),
            condition={
                "date": day.isoformat(),
                "project": PROJECT,
                "access": ACCESS,
            },
            now=now,
        )
        day += dt.timedelta(days=1)


# ---------------------------------------------------------------- CLI


def _date(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m kokkai_agenda.wikimedia",
        description="Wikipedia日本語版の閲覧数と記事の状態を取得する。"
        "User-Agent は環境変数 KA_USER_AGENT から読む。",
    )
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--out", type=Path, default=DEFAULT_OUT)
        sp.add_argument(
            "--interval",
            type=float,
            default=MIN_INTERVAL,
            help=f"リクエストの間隔（秒、{MIN_INTERVAL}以上）",
        )

    def topics_arg(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--topics", type=Path, default=DEFAULT_TOPICS)

    def period(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--start", type=_date, default=DEFAULT_START)
        sp.add_argument("--end", type=_date, default=DEFAULT_END)

    sp = sub.add_parser("check", help="記事の存在・転送・曖昧さ回避を調べる")
    common(sp)
    topics_arg(sp)
    sp = sub.add_parser("articles", help="記事ごとの日次閲覧数")
    common(sp)
    topics_arg(sp)
    period(sp)
    sp = sub.add_parser("aggregate", help="日本語版全体の日次閲覧数")
    common(sp)
    period(sp)
    sp = sub.add_parser("top", help="日次の上位記事（1日1リクエスト）")
    common(sp)
    sp.add_argument("--start", type=_date)
    sp.add_argument("--end", type=_date)
    sp.add_argument(
        "--days",
        type=int,
        default=7,
        help="--start を省いたとき、昨日（UTC）までのこの日数分を取る",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")  # Windows の既定の文字コード対策
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # URL を毎回出さない
    args = build_parser().parse_args(argv)
    try:
        user_agent = get_user_agent()
    except UserAgentError as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 2
    if args.interval < MIN_INTERVAL:
        print(f"エラー: --interval は {MIN_INTERVAL} 以上", file=sys.stderr)
        return 2

    store = RawStore(args.out)
    fetcher = Fetcher(user_agent, interval=args.interval)
    summary = Summary()
    started = time.monotonic()
    try:
        if args.command == "check":
            run_check(fetcher, store, load_topics(args.topics), summary)
        elif args.command == "articles":
            fetch_articles(
                fetcher, store, load_topics(args.topics), args.start, args.end, summary
            )
        elif args.command == "aggregate":
            fetch_aggregate(fetcher, store, args.start, args.end, summary)
        else:
            end = args.end or (_utcnow().date() - dt.timedelta(days=1))
            start = args.start or (end - dt.timedelta(days=args.days - 1))
            fetch_top(fetcher, store, start, end, summary)
    except FetchError as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1
    finally:
        fetcher.close()
    print(
        f"{args.command}: 取得 {summary.fetched}、取得済みで省略 {summary.skipped}、"
        f"404 {summary.not_found}、警告 {len(summary.warnings)}、"
        f"送信 {fetcher.requests}、429再試行 {fetcher.retries_429}、"
        f"その他の再試行 {fetcher.retries_other}、"
        f"{time.monotonic() - started:.0f}秒",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
