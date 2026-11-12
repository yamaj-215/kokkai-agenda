"""過去分の一括取得。

Wikipedia の閲覧数、会議録の年ごとの総発言数、会議と発言の一覧、キーワードに
一致した発言、直近の全文を、1つのプロセスで順番に取る。数時間かかるので、進み具合と失敗を
ログファイルに書く。取得済みのものは取り直さないので、途中で止まっても同じ
コマンドで続きから取れる。

会議録のリクエストは1つのクライアントから直列で送る。間隔が保たれるのは
1つのプロセスの中だけなので、このコマンドを同時に2つ動かさない。
"""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path

from kokkai_agenda import kokkai, wikimedia

log = logging.getLogger("kokkai_agenda.backfill")

DEFAULT_LOG = Path("data/raw/backfill.log")
DEFAULT_SUMMARY = Path("data/raw/backfill_summary.json")
STEPS = ("wikimedia", "counts", "meeting_list", "keywords", "meetings")

# サーバーの混雑や通信の不調で再試行を使い切ったときは、時間をおいて同じ単位を
# やり直す。入力誤りや応答の形の違いは、待っても変わらないのでやり直さない。
WAIT_SECONDS = 900.0
MAX_WAITS = 4
# 続けて失敗するのは、個別の単位ではなく全体の問題である見込みが高い。
# 同じ失敗するリクエストを送り続けないよう、ここで止める。
MAX_CONSECUTIVE_FAILURES = 3


class Aborted(Exception):
    """失敗が続いたので、残りを取らずに止めた。"""


@dataclass
class Runner:
    """取得の単位を1つずつ実行し、失敗を記録して次へ進む。"""

    sleep: Callable[[float], None] = time.sleep
    wait_seconds: float = WAIT_SECONDS
    max_waits: int = MAX_WAITS
    max_consecutive: int = MAX_CONSECUTIVE_FAILURES
    done: int = 0
    failed: list[dict[str, str]] = field(default_factory=list)
    _consecutive: int = 0

    def unit(
        self,
        name: str,
        fn: Callable[[], None],
        transient: tuple[type[BaseException], ...] = (),
    ) -> bool:
        waits = 0
        while True:
            try:
                fn()
            except transient as exc:
                if waits < self.max_waits:
                    waits += 1
                    log.warning(
                        "%s: %s。%.0f分待ってやり直す（%d/%d）",
                        name,
                        exc,
                        self.wait_seconds / 60,
                        waits,
                        self.max_waits,
                    )
                    self.sleep(self.wait_seconds)
                    continue
                self._fail(name, exc)
                return False
            except Exception as exc:  # noqa: BLE001  1つの単位の失敗で夜間の取得全体を止めない
                self._fail(name, exc)
                return False
            self.done += 1
            self._consecutive = 0
            return True

    def _fail(self, name: str, exc: BaseException) -> None:
        log.error("失敗 %s: %s: %s", name, type(exc).__name__, exc)
        self.failed.append({"unit": name, "error": f"{type(exc).__name__}: {exc}"})
        self._consecutive += 1
        if self._consecutive >= self.max_consecutive:
            raise Aborted(f"{self._consecutive}単位続けて失敗した。最後は {name}")


def run_wikimedia(
    runner: Runner,
    fetcher: wikimedia.Fetcher,
    store: wikimedia.RawStore,
    topics: list[wikimedia.Topic],
    start: date,
    end: date,
) -> wikimedia.Summary:
    summary = wikimedia.Summary()
    runner.unit(
        "wikimedia check", lambda: wikimedia.run_check(fetcher, store, topics, summary)
    )
    runner.unit(
        "wikimedia articles",
        lambda: wikimedia.fetch_articles(fetcher, store, topics, start, end, summary),
    )
    runner.unit(
        "wikimedia aggregate",
        lambda: wikimedia.fetch_aggregate(fetcher, store, start, end, summary),
    )
    log.info(
        "wikimedia: 取得 %d、取得済みで省略 %d、404 %d、警告 %d、送信 %d",
        summary.fetched,
        summary.skipped,
        summary.not_found,
        len(summary.warnings),
        fetcher.requests,
    )
    return summary


def run_counts(
    runner: Runner,
    client: kokkai.KokkaiClient,
    store: kokkai.Store,
    first_year: int,
    last_year: int,
    as_of: date,
) -> None:
    def fn() -> None:
        counts = kokkai.fetch_year_counts(client, store, first_year, last_year, as_of)
        log.info("counts: %s", " ".join(f"{y}={n}" for y, n in counts.items()))

    runner.unit("counts", fn, transient=(kokkai.RetriesExhausted,))


def run_keywords(
    runner: Runner,
    client: kokkai.KokkaiClient,
    store: kokkai.Store,
    words: list[str],
    start: date,
    end: date,
) -> None:
    chunks = list(kokkai.date_chunks(start, end, "year"))
    for i, word in enumerate(words, 1):
        before = client.stats.pages_saved
        ok = True
        for lo, hi in chunks:
            # 年ごとに単位を分ける。1つの年で止まっても、ほかの年と語は取る。
            ok &= runner.unit(
                f"keywords {word} {lo}_{hi}",
                lambda word=word, lo=lo, hi=hi: kokkai.fetch_keywords(
                    client, store, [word], lo, hi
                ),
                transient=(kokkai.RetriesExhausted,),
            )
        log.info(
            "keywords %d/%d 「%s」%s 保存 %d ページ（累計: 送信 %d、再試行 %d）",
            i,
            len(words),
            word,
            "" if ok else " 失敗あり",
            client.stats.pages_saved - before,
            client.stats.requests,
            client.stats.retries,
        )


def run_meeting_list(
    runner: Runner,
    client: kokkai.KokkaiClient,
    store: kokkai.Store,
    start: date,
    end: date,
) -> None:
    chunks = list(kokkai.date_chunks(start, end, "month"))
    before = client.stats.pages_saved
    failed = 0
    for lo, hi in chunks:
        failed += not runner.unit(
            f"meeting_list {lo}_{hi}",
            lambda lo=lo, hi=hi: kokkai.fetch_meeting_list(client, store, lo, hi),
            transient=(kokkai.RetriesExhausted,),
        )
    log.info(
        "meeting_list: %d か月、失敗 %d、保存 %d ページ",
        len(chunks),
        failed,
        client.stats.pages_saved - before,
    )


def run_meetings(
    runner: Runner,
    client: kokkai.KokkaiClient,
    store: kokkai.Store,
    start: date,
    end: date,
) -> None:
    chunks = list(kokkai.date_chunks(start, end, "month"))
    for i, (lo, hi) in enumerate(chunks, 1):
        before = client.stats.pages_saved
        ok = runner.unit(
            f"meetings {lo}_{hi}",
            lambda lo=lo, hi=hi: kokkai.fetch_meetings(client, store, lo, hi),
            transient=(kokkai.RetriesExhausted,),
        )
        log.info(
            "meetings %d/%d %s〜%s%s 保存 %d ページ（累計: 送信 %d、再試行 %d）",
            i,
            len(chunks),
            lo,
            hi,
            "" if ok else " 失敗",
            client.stats.pages_saved - before,
            client.stats.requests,
            client.stats.retries,
        )


def _keep_awake() -> None:
    """実行中だけ、Windows が自動でスリープしないよう求める。設定は変えない。"""
    if sys.platform == "win32":
        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(
            es_continuous | es_system_required
        )


def _setup_logging(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"
    )
    handlers: list[logging.Handler] = [
        logging.FileHandler(path, encoding="utf-8"),
        logging.StreamHandler(sys.stderr),
    ]
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in handlers:
        h.setFormatter(fmt)
        root.addHandler(h)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _date(text: str) -> date:
    return date.fromisoformat(text)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m kokkai_agenda.backfill")
    p.add_argument("--from", dest="start", type=_date, default=date(2016, 1, 1))
    p.add_argument("--until", dest="end", type=_date, default=date(2026, 10, 31))
    p.add_argument(
        "--meetings-from",
        type=_date,
        default=date(2023, 11, 1),
        help="全文を取る期間の始まり（終わりは --until）",
    )
    p.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    p.add_argument("--topics", type=Path, default=kokkai.DEFAULT_TOPICS)
    p.add_argument("--kokkai-dir", type=Path, default=kokkai.DEFAULT_DATA_DIR)
    p.add_argument("--wikimedia-dir", type=Path, default=wikimedia.DEFAULT_OUT)
    p.add_argument("--log", type=Path, default=DEFAULT_LOG)
    p.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    _setup_logging(args.log)
    try:
        user_agent = wikimedia.get_user_agent()
    except wikimedia.UserAgentError as exc:
        log.error("%s", exc)
        return 2
    _keep_awake()

    began = time.monotonic()
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    log.info("開始 steps=%s 期間=%s〜%s", ",".join(args.steps), args.start, args.end)
    runner = Runner()
    k_store = kokkai.Store(args.kokkai_dir)
    k_client = kokkai.KokkaiClient(user_agent, log=k_store.log)
    w_fetcher = wikimedia.Fetcher(user_agent)
    w_summary: wikimedia.Summary | None = None
    aborted: str | None = None
    try:
        if "wikimedia" in args.steps:
            w_summary = run_wikimedia(
                runner,
                w_fetcher,
                wikimedia.RawStore(args.wikimedia_dir),
                wikimedia.load_topics(args.topics),
                args.start,
                args.end,
            )
        if "counts" in args.steps:
            run_counts(
                runner, k_client, k_store, args.start.year, args.end.year, date.today()
            )
        if "meeting_list" in args.steps:
            run_meeting_list(runner, k_client, k_store, args.start, args.end)
        if "keywords" in args.steps:
            words = kokkai.load_keywords(args.topics)
            run_keywords(runner, k_client, k_store, words, args.start, args.end)
        if "meetings" in args.steps:
            run_meetings(runner, k_client, k_store, args.meetings_from, args.end)
    except Aborted as exc:
        aborted = str(exc)
        log.error("中止: %s", exc)
    finally:
        k_client.close()
        w_fetcher.close()

    elapsed = time.monotonic() - began
    result = {
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "elapsed_seconds": round(elapsed),
        "steps": args.steps,
        "units_done": runner.done,
        "units_failed": runner.failed,
        "aborted": aborted,
        "kokkai": vars(k_client.stats),
        "wikimedia": {
            "requests": w_fetcher.requests,
            "retries_429": w_fetcher.retries_429,
            "retries_other": w_fetcher.retries_other,
            "fetched": w_summary.fetched if w_summary else None,
            "skipped": w_summary.skipped if w_summary else None,
            "not_found": w_summary.not_found if w_summary else None,
            "warnings": w_summary.warnings if w_summary else None,
        },
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    s = k_client.stats
    log.info(
        "%s 単位 成功 %d、失敗 %d。会議録: 送信 %d、保存 %d ページ、"
        "取得済みで省略 %d ページ、再試行 %d。%.0f 分",
        "中止" if aborted else "完了",
        runner.done,
        len(runner.failed),
        s.requests,
        s.pages_saved,
        s.pages_skipped,
        s.retries,
        elapsed / 60,
    )
    if aborted:
        return 3
    return 1 if runner.failed else 0


if __name__ == "__main__":
    sys.exit(main())
