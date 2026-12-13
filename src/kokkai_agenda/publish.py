"""書き出したサイトを、GitHub Pages 用のブランチに送る。

    python -m kokkai_agenda.publish --site-dir site
    python -m kokkai_agenda.publish --site-dir site --dry-run

サイトの中身を一時フォルダにコピーし、そこで履歴のない1つのコミットを作って、
リモートの gh-pages ブランチを強制的に置き換える。ブランチには常に最新の1コミット
しか残らない。サイトには直近90日の発言の抜粋が入るので、古い抜粋を履歴に残さない
ためである。

コミットの作者は、このリポジトリの git の設定（user.name と user.email）から取る。
メールアドレスが GitHub の非公開用アドレス（@users.noreply.github.com）でなければ、
送らずに止める。公開のブランチに個人のアドレスを載せないためである。

Pages の設定（どのブランチを公開するか）は GitHub の画面で行う。手順は
docs/operations.md にある。
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

NOREPLY_SUFFIX = "@users.noreply.github.com"
DEFAULT_BRANCH = "gh-pages"
DEFAULT_REMOTE = "origin"

Runner = Callable[[Sequence[str], Path], str]


class PublishError(RuntimeError):
    pass


def _git(args: Sequence[str], cwd: Path) -> str:
    done = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if done.returncode != 0:
        raise PublishError(f"git {' '.join(args)} が失敗した: {done.stderr.strip()}")
    return done.stdout.strip()


@dataclass(frozen=True)
class Author:
    name: str
    email: str


def repo_author(repo: Path, git: Runner = _git) -> Author:
    """リポジトリの設定から作者を読み、非公開用アドレスかを確かめる。"""
    try:
        name = git(["config", "user.name"], repo)
        email = git(["config", "user.email"], repo)
    except PublishError as exc:
        raise PublishError("git の user.name と user.email を設定する") from exc
    if not email.endswith(NOREPLY_SUFFIX):
        raise PublishError(
            f"user.email が GitHub の非公開用アドレス（{NOREPLY_SUFFIX}）ではない。"
            "公開のブランチに個人のアドレスを載せないため、送らない"
        )
    return Author(name, email)


def remote_url(repo: Path, remote: str, git: Runner = _git) -> str:
    """リモートの名前を URL にする。URL やパスが渡されたらそのまま返す。"""
    if "/" in remote or "\\" in remote or ":" in remote:
        return remote
    return git(["remote", "get-url", remote], repo)


def _count_files(root: Path) -> tuple[int, int]:
    files = [p for p in root.rglob("*") if p.is_file() and ".git" not in p.parts]
    return len(files), sum(p.stat().st_size for p in files)


def publish(
    site_dir: Path,
    *,
    repo: Path = Path("."),
    remote: str = DEFAULT_REMOTE,
    branch: str = DEFAULT_BRANCH,
    message: str = "サイトを更新",
    dry_run: bool = False,
    git: Runner = _git,
) -> dict[str, Any]:
    """site_dir の中身を、履歴のない1コミットとして remote の branch に送る。"""
    site_dir = Path(site_dir)
    if not (site_dir / "index.html").is_file():
        raise PublishError(f"{site_dir / 'index.html'} がない。先にサイトを書き出す")
    author = repo_author(repo, git)
    url = remote_url(repo, remote, git)

    with tempfile.TemporaryDirectory(prefix="ka-pages-") as tmp:
        work = Path(tmp) / "pages"
        shutil.copytree(site_dir, work)
        # Pages の Jekyll 処理を止め、書き出したファイルをそのまま出す。
        (work / ".nojekyll").write_bytes(b"")
        n_files, n_bytes = _count_files(work)

        git(["init", "-q"], work)
        git(["checkout", "-q", "-b", branch], work)
        git(["config", "user.name", author.name], work)
        git(["config", "user.email", author.email], work)
        git(["config", "core.autocrlf", "false"], work)
        git(["add", "-A"], work)
        git(["commit", "-q", "-m", message], work)
        commit = git(["rev-parse", "HEAD"], work)
        if not dry_run:
            git(["push", "-q", "--force", url, f"HEAD:refs/heads/{branch}"], work)

    return {
        "files": n_files,
        "bytes": n_bytes,
        "commit": commit,
        "branch": branch,
        "remote": remote,
        "pushed": not dry_run,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m kokkai_agenda.publish",
        description="書き出したサイトを GitHub Pages 用のブランチに送る。",
    )
    p.add_argument("--site-dir", type=Path, default=Path("site"))
    p.add_argument("--remote", default=DEFAULT_REMOTE)
    p.add_argument("--branch", default=DEFAULT_BRANCH)
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="コミットまで作って確かめ、送らない",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        r = publish(
            args.site_dir,
            remote=args.remote,
            branch=args.branch,
            dry_run=args.dry_run,
        )
    except PublishError as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1
    done = "送った" if r["pushed"] else "作ったが、送っていない（--dry-run）"
    print(
        f"{r['files']}ファイル（{r['bytes']:,}バイト）を {r['remote']} の "
        f"{r['branch']} に{done}。"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
