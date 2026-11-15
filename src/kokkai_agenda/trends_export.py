"""Google Trends の手作業の書き出しを補助する。

Google Trends には公式のAPIがないので、CSV は人がブラウザでダウンロードする。
このコマンドは、論点と期間の組ごとに Trends のページを開き、ダウンロードされた
CSV を決まった名前で保存先に移し、書き出した日と条件を記録する。途中でやめても、
同じコマンドで続きから再開できる。

    python -m kokkai_agenda.trends_export

条件は全論点で同じにする。地域は日本、カテゴリはすべて、検索の種類はウェブ検索、
検索語は「検索語句」として入れる（「トピック」は使わない）。この条件は URL だけで
決まるので、同じ URL を開けば同じ条件の書き出しを再現できる。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import webbrowser
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import yaml

DEFAULT_TOPICS = Path("config/topics.yaml")
DEFAULT_OUT = Path("data/external/trends")
DEFAULT_DOWNLOADS = Path.home() / "Downloads"
LOG_NAME = "export_log.csv"
WINDOWS_NAME = "windows.json"
DOWNLOAD_PATTERN = "multiTimeline*.csv"
GEO = "JP"

# 5年以内の窓なら週次で返る。窓を1年ずつ重ね、重なる期間の比率でつなぐ。
WINDOW_STARTS = (date(2016, 1, 1), date(2020, 1, 1), date(2024, 1, 1))
WINDOW_ENDS = (
    date(2020, 12, 31),
    date(2024, 12, 31),
    None,
)  # None は書き出しを始めた日

LOG_FIELDS = (
    "topic_id",
    "term",
    "start",
    "end",
    "geo",
    "exported_at",
    "file",
    "sha256",
    "n_rows",
    "first_date",
    "last_date",
    "step_days",
    "header",
    "url",
    "note",
)


@dataclass(frozen=True)
class Window:
    start: date
    end: date

    @property
    def label(self) -> str:
        return f"{self.start.isoformat()}_{self.end.isoformat()}"


@dataclass(frozen=True)
class Job:
    topic_id: str
    term: str
    window: Window

    @property
    def filename(self) -> str:
        return f"{self.topic_id}_{self.window.label}.csv"


def load_terms(
    path: Path, validation_only: bool = False
) -> list[tuple[str, str, bool]]:
    """採用した論点の (id, 検索語, 検証用か) を、設定ファイルの順に返す。"""
    out = []
    for t in yaml.safe_load(Path(path).read_text(encoding="utf-8")):
        if t.get("status") != "approved":
            continue
        term = str(t.get("trends_term") or "").strip()
        if not term:
            raise ValueError(f"{t['id']}: trends_term がない")
        if "," in term:
            # カンマは Trends では複数の語の比較になり、1語の系列でなくなる。
            raise ValueError(f"{t['id']}: trends_term にカンマがある: {term!r}")
        validation = bool(t.get("validation"))
        if validation_only and not validation:
            continue
        out.append((t["id"], term, validation))
    return out


def load_windows(out_dir: Path, today: date) -> list[Window]:
    """期間を返す。最後の期間の終わりは、最初に実行した日に固定して保存する。

    日をまたいで再開しても、同じ論点の期間がずれないようにするためだ。
    """
    path = out_dir / WINDOWS_NAME
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [
            Window(date.fromisoformat(w["start"]), date.fromisoformat(w["end"]))
            for w in raw["windows"]
        ]
    windows = [
        Window(s, e or today) for s, e in zip(WINDOW_STARTS, WINDOW_ENDS, strict=True)
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "fixed_on": today.isoformat(),
                "windows": [
                    {"start": w.start.isoformat(), "end": w.end.isoformat()}
                    for w in windows
                ],
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    return windows


def copy_windows(src_dir: Path, out_dir: Path) -> None:
    """src_dir の windows.json を out_dir に写す。取り直しで期間をそろえるため。

    out_dir にすでに windows.json があって中身が違うときは、上書きせずに止める。
    同じ中身なら何もしない。
    """
    src = Path(src_dir) / WINDOWS_NAME
    if not src.is_file():
        raise SystemExit(f"期間の区切りがない: {src}")
    text = src.read_text(encoding="utf-8")
    dst = Path(out_dir) / WINDOWS_NAME
    if dst.is_file():
        if json.loads(dst.read_text(encoding="utf-8")) == json.loads(text):
            return
        raise SystemExit(
            f"{dst} はすでにあり、{src} と中身が違う。期間がずれた書き出しを"
            "混ぜないよう、上書きせずに止める。違う期間で書き出したファイルが"
            "あれば、それを別の場所に移してから windows.json を消して再実行する。"
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text, encoding="utf-8")


def build_url(term: str, window: Window) -> str:
    """Trends の「調べる」ページの URL。カテゴリと検索の種類は既定のまま。"""
    span = f"{window.start.isoformat()} {window.end.isoformat()}"
    return (
        "https://trends.google.com/trends/explore"
        f"?date={quote(span)}&geo={GEO}&q={quote(term, safe='')}&hl=ja"
    )


def jobs(terms: list[tuple[str, str, bool]], windows: list[Window]) -> Iterator[Job]:
    for topic_id, term, _ in terms:
        for w in windows:
            yield Job(topic_id, term, w)


def read_log(out_dir: Path) -> list[dict[str, str]]:
    path = out_dir / LOG_NAME
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def append_log(out_dir: Path, row: dict[str, object]) -> None:
    path = out_dir / LOG_NAME
    new = not path.is_file()
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_FIELDS})


def is_done(job: Job, out_dir: Path, log: list[dict[str, str]]) -> bool:
    """記録があり、ファイルもあれば済み。データなしとして飛ばした記録も済みとする。"""
    for row in log:
        if row["file"] == job.filename and row["term"] == job.term:
            if row["note"] == "skipped":
                return True
            if (out_dir / job.filename).is_file():
                return True
    return False


def newest_download(downloads: Path, not_before: float) -> Path | None:
    """ページを開いたあとに保存された multiTimeline のうち、いちばん新しいもの。"""
    found = [
        p
        for p in downloads.glob(DOWNLOAD_PATTERN)
        if p.is_file() and p.stat().st_mtime >= not_before
    ]
    return max(found, key=lambda p: (p.stat().st_mtime, p.name), default=None)


@dataclass(frozen=True)
class CsvInfo:
    header: str
    n_rows: int
    first_date: str
    last_date: str
    step_days: int | None


def inspect_csv(path: Path) -> CsvInfo:
    """Trends の CSV の見出しと、日付の範囲・間隔を読む。

    形は「カテゴリの行、空行、見出しの行（時間の単位, 検索語: (地域)）、データ」。
    """
    text = path.read_text(encoding="utf-8-sig")
    header = ""
    dates: list[date] = []
    for row in csv.reader(text.splitlines()):
        if len(row) < 2:
            continue
        try:
            dates.append(date.fromisoformat(row[0].strip()[:10]))
        except ValueError:
            if not dates:
                header = ",".join(c.strip() for c in row)
    step = None
    if len(dates) >= 2:
        gaps = sorted((b - a).days for a, b in zip(dates, dates[1:], strict=False))
        step = gaps[len(gaps) // 2]
    return CsvInfo(
        header,
        len(dates),
        dates[0].isoformat() if dates else "",
        dates[-1].isoformat() if dates else "",
        step,
    )


def problems(info: CsvInfo, job: Job) -> list[str]:
    """別の論点や別の条件の CSV を取り込まないための確認。"""
    out = []
    if job.term not in info.header:
        out.append(f"見出しに検索語「{job.term}」がない: {info.header!r}")
    if info.n_rows == 0:
        out.append("データの行がない")
        return out
    if info.step_days != 7:
        out.append(f"週次でない（日付の間隔が {info.step_days} 日）")
    first = date.fromisoformat(info.first_date)
    last = date.fromisoformat(info.last_date)
    # 週の始まりは日曜なので、期間の端から1週間までのずれは認める。
    if abs((first - job.window.start).days) > 7:
        out.append(f"始まりが期間と合わない: {info.first_date}")
    if abs((last - job.window.end).days) > 7:
        out.append(f"終わりが期間と合わない: {info.last_date}")
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(
    todo: list[Job],
    out_dir: Path,
    downloads: Path,
    *,
    ask: Callable[[str], str] = input,
    open_url: Callable[[str], object] = webbrowser.open,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    say: Callable[[str], None] = print,
) -> int:
    """残りの組を順に処理する。保存した件数を返す。"""
    saved = 0
    for i, job in enumerate(todo, 1):
        url = build_url(job.term, job.window)
        opened = now().timestamp()
        say(
            f"\n[{i}/{len(todo)}] {job.topic_id}「{job.term}」"
            f" {job.window.start}〜{job.window.end}"
        )
        say(f"  {url}")
        open_url(url)
        while True:
            answer = (
                ask(
                    "  CSV をダウンロードしたら Enter"
                    "（s: データなしとして飛ばす、o: もう一度開く、q: やめる）> "
                )
                .strip()
                .lower()
            )
            if answer == "q":
                say(f"中断した。保存 {saved} 件。同じコマンドで続きから再開できる。")
                return saved
            if answer == "o":
                open_url(url)
                continue
            if answer == "s":
                append_log(
                    out_dir,
                    {
                        "topic_id": job.topic_id,
                        "term": job.term,
                        "start": job.window.start.isoformat(),
                        "end": job.window.end.isoformat(),
                        "geo": GEO,
                        "exported_at": now().isoformat(timespec="seconds"),
                        "file": job.filename,
                        "url": url,
                        "note": "skipped",
                    },
                )
                say("  飛ばした（記録に skipped と残した）。")
                break
            # ダウンロードの時刻とページを開いた時刻が前後しないよう、少し余裕をみる。
            src = newest_download(downloads, opened - 2)
            if src is None:
                say(
                    f"  {downloads} に、このページを開いたあとの"
                    f" {DOWNLOAD_PATTERN} が見つからない。"
                )
                continue
            info = inspect_csv(src)
            found = problems(info, job)
            if found:
                for line in found:
                    say(f"  確認: {line}")
                if (
                    ask("  このまま保存するなら y、やり直すなら Enter > ")
                    .strip()
                    .lower()
                    != "y"
                ):
                    say(f"  保存しなかった。{src.name} は元の場所に残してある。")
                    continue
            dest = out_dir / job.filename
            out_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
            append_log(
                out_dir,
                {
                    "topic_id": job.topic_id,
                    "term": job.term,
                    "start": job.window.start.isoformat(),
                    "end": job.window.end.isoformat(),
                    "geo": GEO,
                    "exported_at": now().isoformat(timespec="seconds"),
                    "file": job.filename,
                    "sha256": sha256(dest),
                    "n_rows": info.n_rows,
                    "first_date": info.first_date,
                    "last_date": info.last_date,
                    "step_days": info.step_days if info.step_days is not None else "",
                    "header": info.header,
                    "url": url,
                    "note": "; ".join(found),
                },
            )
            saved += 1
            say(
                f"  保存: {dest}（{info.n_rows} 行、"
                f"{info.first_date}〜{info.last_date}）"
            )
            break
    say(f"\n残りはない。保存 {saved} 件。")
    return saved


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m kokkai_agenda.trends_export")
    p.add_argument("--topics", type=Path, default=DEFAULT_TOPICS)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--downloads", type=Path, default=DEFAULT_DOWNLOADS)
    p.add_argument(
        "--validation-only",
        action="store_true",
        help=(
            "検証用の10論点だけ。別の日の取り直しでは --out-dir を替え、"
            "--windows-from に元の書き出しのフォルダを渡して期間をそろえる"
        ),
    )
    p.add_argument(
        "--windows-from",
        type=Path,
        default=None,
        help="このフォルダの windows.json を出力先に写して、同じ期間で書き出す",
    )
    p.add_argument("--status", action="store_true", help="進み具合だけを表示する")
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    terms = load_terms(args.topics, args.validation_only)
    if args.windows_from is not None:
        copy_windows(args.windows_from, args.out_dir)
    windows = load_windows(args.out_dir, date.today())
    log = read_log(args.out_dir)
    all_jobs = list(jobs(terms, windows))
    todo = [j for j in all_jobs if not is_done(j, args.out_dir, log)]
    print(
        f"論点 {len(terms)}、期間 {len(windows)}、合計 {len(all_jobs)} 件。"
        f"済み {len(all_jobs) - len(todo)} 件、残り {len(todo)} 件。"
    )
    print("期間: " + "、".join(f"{w.start}〜{w.end}" for w in windows))
    if args.status or not todo:
        return 0
    if not args.downloads.is_dir():
        print(f"ダウンロードフォルダがない: {args.downloads}", file=sys.stderr)
        return 2
    stale = newest_download(args.downloads, 0)
    if stale is not None:
        age = timedelta(seconds=datetime.now(UTC).timestamp() - stale.stat().st_mtime)
        print(
            f"注意: {args.downloads} に前の {stale.name}"
            f"（{age.days} 日前）が残っている。"
            "ページを開いたあとに保存されたものだけを取り込む。"
        )
    run(todo, args.out_dir, args.downloads)
    return 0


if __name__ == "__main__":
    sys.exit(main())
