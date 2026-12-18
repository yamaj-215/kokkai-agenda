"""サイトを Pages 用のブランチに送る処理のテスト。送り先は手元の裸のリポジトリ。"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from kokkai_agenda import publish as pb

NOREPLY = "1+someone@users.noreply.github.com"


def git(*args: str, cwd: Path) -> str:
    done = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return done.stdout.strip()


@pytest.fixture()
def env(tmp_path):
    remote = tmp_path / "remote.git"
    remote.mkdir()
    git("init", "-q", "--bare", cwd=remote)
    repo = tmp_path / "repo"
    repo.mkdir()
    git("init", "-q", cwd=repo)
    git("config", "user.name", "作者", cwd=repo)
    git("config", "user.email", NOREPLY, cwd=repo)
    git("remote", "add", "origin", str(remote), cwd=repo)
    site = tmp_path / "site"
    (site / "topics").mkdir(parents=True)
    (site / "index.html").write_text("<p>トップ</p>\n", encoding="utf-8")
    (site / "topics" / "a.html").write_text("<p>論点</p>\n", encoding="utf-8")
    return {"remote": remote, "repo": repo, "site": site}


def branch_files(remote: Path, branch: str = "gh-pages") -> set[str]:
    out = git("ls-tree", "-r", "--name-only", branch, cwd=remote)
    return set(out.splitlines())


def commit_count(remote: Path, branch: str = "gh-pages") -> int:
    return int(git("rev-list", "--count", branch, cwd=remote))


def test_publishes_site_as_single_commit(env):
    r = pb.publish(env["site"], repo=env["repo"], message="更新")
    assert r["pushed"] is True
    assert r["files"] == 3
    assert branch_files(env["remote"]) == {".nojekyll", "index.html", "topics/a.html"}
    assert commit_count(env["remote"]) == 1
    author = git("log", "-1", "--format=%an|%ae", "gh-pages", cwd=env["remote"])
    assert author == f"作者|{NOREPLY}"


def test_second_publish_replaces_without_history(env):
    pb.publish(env["site"], repo=env["repo"])
    (env["site"] / "topics" / "a.html").unlink()
    (env["site"] / "about.html").write_text("<p>説明</p>\n", encoding="utf-8")
    pb.publish(env["site"], repo=env["repo"])
    assert branch_files(env["remote"]) == {".nojekyll", "index.html", "about.html"}
    assert commit_count(env["remote"]) == 1


def test_refuses_personal_email(env):
    git("config", "user.email", "someone@example.com", cwd=env["repo"])
    with pytest.raises(pb.PublishError, match="非公開用アドレス"):
        pb.publish(env["site"], repo=env["repo"])
    assert git("branch", "--list", cwd=env["remote"]) == ""


def test_refuses_site_without_index(env):
    (env["site"] / "index.html").unlink()
    with pytest.raises(pb.PublishError, match="index.html"):
        pb.publish(env["site"], repo=env["repo"])


def test_dry_run_does_not_push(env):
    r = pb.publish(env["site"], repo=env["repo"], dry_run=True)
    assert r["pushed"] is False
    assert git("branch", "--list", cwd=env["remote"]) == ""
