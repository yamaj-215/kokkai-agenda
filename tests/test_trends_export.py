import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
import yaml

from kokkai_agenda import trends_export as te

W = te.Window(date(2016, 1, 1), date(2020, 12, 31))
NOW = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)


def write_topics(path: Path, topics: list[dict]) -> Path:
    path.write_text(yaml.safe_dump(topics, allow_unicode=True), encoding="utf-8")
    return path


def make_csv(path: Path, term: str, start: date, n: int, step: int = 7) -> Path:
    lines = ["カテゴリ: すべてのカテゴリ", "", f"週,{term}: (日本)"]
    lines += [f"{start + timedelta(days=step * i)},{i % 100}" for i in range(n)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def weekly(path: Path, term: str = "甲") -> Path:
    # 2016-01-03 から 2020-12-27 までの週次。
    return make_csv(path, term, date(2016, 1, 3), 261)


def answers(*items):
    it = iter(items)
    return lambda prompt: next(it)


def test_load_terms_keeps_order_and_skips_rejected(tmp_path):
    p = write_topics(
        tmp_path / "t.yaml",
        [
            {"id": "a", "status": "approved", "trends_term": "甲", "validation": True},
            {"id": "b", "status": "rejected", "trends_term": "乙"},
            {"id": "c", "status": "approved", "trends_term": "丙"},
        ],
    )
    assert te.load_terms(p) == [("a", "甲", True), ("c", "丙", False)]
    assert te.load_terms(p, validation_only=True) == [("a", "甲", True)]


@pytest.mark.parametrize("term", [None, "", "甲,乙"])
def test_load_terms_rejects_missing_or_compound_term(tmp_path, term):
    p = write_topics(
        tmp_path / "t.yaml", [{"id": "a", "status": "approved", "trends_term": term}]
    )
    with pytest.raises(ValueError):
        te.load_terms(p)


def test_windows_are_fixed_on_first_run(tmp_path):
    first = te.load_windows(tmp_path, date(2026, 11, 12))
    assert [w.label for w in first] == [
        "2016-01-01_2020-12-31",
        "2020-01-01_2024-12-31",
        "2024-01-01_2026-11-12",
    ]
    # 別の日に再開しても、最後の期間の終わりは変わらない。
    assert te.load_windows(tmp_path, date(2026, 11, 20)) == first


def test_windows_from_copies_original_windows(tmp_path):
    orig, redo = tmp_path / "orig", tmp_path / "redo"
    first = te.load_windows(orig, date(2026, 11, 12))
    te.copy_windows(orig, redo)
    # 取り直しを別の日に始めても、元と同じ期間になる。
    assert te.load_windows(redo, date(2026, 11, 15)) == first
    # 同じ中身なら、もう一度写しても止まらない。
    te.copy_windows(orig, redo)


def test_windows_from_refuses_to_overwrite_different_windows(tmp_path):
    orig, redo = tmp_path / "orig", tmp_path / "redo"
    te.load_windows(orig, date(2026, 11, 12))
    te.load_windows(redo, date(2026, 11, 15))
    before = (redo / te.WINDOWS_NAME).read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="上書きせずに止める"):
        te.copy_windows(orig, redo)
    assert (redo / te.WINDOWS_NAME).read_text(encoding="utf-8") == before


def test_windows_from_requires_source(tmp_path):
    with pytest.raises(SystemExit, match="期間の区切りがない"):
        te.copy_windows(tmp_path / "none", tmp_path / "redo")


def test_main_with_windows_from_uses_original_windows(tmp_path, capsys):
    orig, redo = tmp_path / "orig", tmp_path / "redo"
    te.load_windows(orig, date(2026, 11, 12))
    topics = write_topics(
        tmp_path / "topics.yaml",
        [{"id": "t1", "trends_term": "甲", "status": "approved", "validation": True}],
    )
    rc = te.main(
        [
            "--topics",
            str(topics),
            "--out-dir",
            str(redo),
            "--validation-only",
            "--windows-from",
            str(orig),
            "--status",
        ]
    )
    assert rc == 0
    assert "2024-01-01〜2026-11-12" in capsys.readouterr().out


def test_url_fixes_region_and_encodes_term():
    url = te.build_url("夫婦別姓", W)
    assert url.startswith("https://trends.google.com/trends/explore?")
    assert "date=2016-01-01%202020-12-31" in url
    assert "geo=JP" in url
    assert "q=%E5%A4%AB%E5%A9%A6%E5%88%A5%E5%A7%93" in url
    # トピックの指定（/m/ で始まる ID）にはならない。
    assert "%2Fm%2F" not in url


def test_newest_download_ignores_files_older_than_page_open(tmp_path):
    old = weekly(tmp_path / "multiTimeline.csv")
    new = weekly(tmp_path / "multiTimeline (1).csv")
    (tmp_path / "other.csv").write_text("x", encoding="utf-8")
    os.utime(old, (1000, 1000))
    os.utime(new, (2000, 2000))
    assert te.newest_download(tmp_path, 0) == new
    assert te.newest_download(tmp_path, 1500) == new
    assert te.newest_download(tmp_path, 2500) is None


def test_inspect_and_problems(tmp_path):
    job = te.Job("a", "甲", W)
    info = te.inspect_csv(weekly(tmp_path / "ok.csv"))
    assert (info.n_rows, info.first_date, info.last_date, info.step_days) == (
        261,
        "2016-01-03",
        "2020-12-27",
        7,
    )
    assert te.problems(info, job) == []
    wrong_term = te.inspect_csv(weekly(tmp_path / "w.csv", "乙"))
    assert any("検索語" in m for m in te.problems(wrong_term, job))
    monthly = te.inspect_csv(
        make_csv(tmp_path / "m.csv", "甲", date(2016, 1, 1), 60, 30)
    )
    assert any("週次でない" in m for m in te.problems(monthly, job))
    other_span = te.inspect_csv(
        make_csv(tmp_path / "s.csv", "甲", date(2020, 1, 5), 261)
    )
    assert any("期間と合わない" in m for m in te.problems(other_span, job))
    empty = tmp_path / "e.csv"
    empty.write_text("カテゴリ: すべてのカテゴリ\n", encoding="utf-8")
    assert any("データの行がない" in m for m in te.problems(te.inspect_csv(empty), job))


def test_run_moves_file_logs_and_resumes(tmp_path):
    downloads = tmp_path / "dl"
    downloads.mkdir()
    out = tmp_path / "out"
    w2 = te.Window(date(2020, 1, 1), date(2024, 12, 31))
    todo = [te.Job("a", "甲", W), te.Job("a", "甲", w2)]
    opened = []

    def open_url(url):
        opened.append(url)
        # 1件目だけ、開いた直後にダウンロードされたことにする。
        if len(opened) == 1:
            p = weekly(downloads / "multiTimeline.csv")
            os.utime(p, (NOW.timestamp() + 5, NOW.timestamp() + 5))

    said = []
    saved = te.run(
        todo,
        out,
        downloads,
        ask=answers("", "q"),
        open_url=open_url,
        now=lambda: NOW,
        say=said.append,
    )
    assert saved == 1
    assert (out / "a_2016-01-01_2020-12-31.csv").is_file()
    assert not (downloads / "multiTimeline.csv").exists()
    log = te.read_log(out)
    assert len(log) == 1
    row = log[0]
    assert row["topic_id"] == "a" and row["term"] == "甲" and row["geo"] == "JP"
    assert row["exported_at"].startswith("2026-11-12T12:00:00")
    assert row["n_rows"] == "261" and row["step_days"] == "7"
    assert len(row["sha256"]) == 64 and row["url"] == opened[0]
    # 再開すると、済んだ組は残りに入らない。
    assert [te.is_done(j, out, log) for j in todo] == [True, False]


def test_run_waits_when_no_new_download_and_rejects_wrong_file(tmp_path):
    downloads = tmp_path / "dl"
    downloads.mkdir()
    out = tmp_path / "out"
    stale = weekly(downloads / "multiTimeline.csv")
    os.utime(stale, (NOW.timestamp() - 3600, NOW.timestamp() - 3600))
    step = {"n": 0}

    def ask(prompt):
        step["n"] += 1
        if step["n"] == 1:
            return ""  # まだダウンロードしていない
        if step["n"] == 2:
            p = weekly(downloads / "multiTimeline (1).csv", "乙")  # 別の語の CSV
            os.utime(p, (NOW.timestamp() + 5, NOW.timestamp() + 5))
            return ""
        if step["n"] == 3:
            return ""  # 確認に対して保存しない
        return "q"

    said = []
    saved = te.run(
        [te.Job("a", "甲", W)],
        out,
        downloads,
        ask=ask,
        open_url=lambda url: None,
        now=lambda: NOW,
        say=said.append,
    )
    assert saved == 0
    assert te.read_log(out) == []
    assert stale.is_file() and (downloads / "multiTimeline (1).csv").is_file()
    assert any("見つからない" in m for m in said)
    assert any("検索語" in m for m in said)


def test_skip_is_logged_and_counts_as_done(tmp_path):
    downloads = tmp_path / "dl"
    downloads.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    job = te.Job("a", "甲", W)
    te.run(
        [job],
        out,
        downloads,
        ask=answers("s"),
        open_url=lambda url: None,
        now=lambda: NOW,
        say=lambda m: None,
    )
    log = te.read_log(out)
    assert log[0]["note"] == "skipped" and log[0]["sha256"] == ""
    assert te.is_done(job, out, log)
    # 検索語を替えたら、前の記録は済みとみなさない。
    assert not te.is_done(te.Job("a", "乙", W), out, log)


def test_real_topics_have_terms():
    terms = te.load_terms(te.DEFAULT_TOPICS)
    assert len(terms) == 55
    assert sum(v for _, _, v in terms) == 10
