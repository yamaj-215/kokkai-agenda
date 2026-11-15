"""静的サイトの書き出しのテスト。入力はすべて作り物のデータである。"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kokkai_agenda import site

D = dt.date
LATEST = D(2026, 10, 30)
OLD = LATEST - dt.timedelta(days=90)  # 90日の外
EDGE = LATEST - dt.timedelta(days=89)  # 90日の中の最古の日

TOPICS_YAML = """\
- id: alpha
  name: 論点ア
  field: 分野一
  diet_keywords: [りんご税]
  diet_exclude: [りんご税務署]
  wiki_articles: [りんご税]
  wiki_created: 2010-01-01
  status: approved
- id: beta
  name: 論点イ
  field: 分野二
  diet_keywords: [ＡＢＣ制度, みかん]
  diet_exclude: []
  wiki_articles: [みかん]
  wiki_created: 2012-01-01
  status: approved
- id: gamma
  name: 却下された論点
  field: 分野二
  diet_keywords: [ぶどう]
  diet_exclude: []
  wiki_articles: [ぶどう]
  wiki_created: 2012-01-01
  status: rejected
"""

LONG_A = "あ" * 150 + "りんご税" + "い" * 150
LONG_B = "う" * 200 + "ＡＢＣ制度" + "え" * 200  # 本文は全角、キーワードは半角の組
OLD_TEXT = "古い会議で、りんご税の話をした。OLDBODY"


def _weeks():
    w = D(2026, 8, 3)
    out = []
    while w <= D(2026, 10, 26):
        out.append(w)
        w += dt.timedelta(days=7)
    return out


def make_data(root: Path) -> Path:
    interim = root / "interim"
    interim.mkdir(parents=True)
    weeks = _weeks()
    ids = ["alpha", "beta"]
    rows = [(t, w) for t in ids for w in weeks]
    no_meeting = weeks[3]  # 会議のない週
    pq.write_table(
        pa.table(
            {
                "topic_id": [t for t, _ in rows],
                "week_start": [w for _, w in rows],
                "n_meeting_days": [0 if w == no_meeting else 2 for _, w in rows],
                "n_match": [0 if w == no_meeting else 3 for _, w in rows],
                "share_speeches_all": [
                    None if w == no_meeting else 0.01 for _, w in rows
                ],
            }
        ),
        interim / "diet_index_weekly.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "topic_id": [t for t, _ in rows] * 2,
                "week": [w for _, w in rows] * 2,
                "log_offset": [1] * len(rows) + [0] * len(rows),
                "attention": [
                    None if (t == "beta" and w == weeks[1]) else -10.0 + i * 0.01
                    for i, (t, w) in enumerate(rows)
                ]
                * 2,
                "missing_reason": [
                    "no_article" if (t == "beta" and w == weeks[1]) else None
                    for t, w in rows
                ]
                * 2,
            }
        ),
        interim / "attention_weekly.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "spec": [site.MAIN_SPEC, site.MAIN_SPEC, "other"],
                "topic_id": ["alpha", "beta", "alpha"],
                "week": [weeks[-2], weeks[2], weeks[0]],
            }
        ),
        interim / "attention_shocks.parquet",
    )
    pq.write_table(
        pa.table({"series_end": [D(2026, 10, 31)]}),
        interim / "article_first_revision.parquet",
    )
    speeches = [
        # id, date, order, text
        ("S1", LATEST, 1, "○甲山太郎君　" + LONG_A),
        ("S2", LATEST, 2, "○委員長（乙川君）　" + LONG_B),
        ("S3", OLD, 1, "○丙君　" + OLD_TEXT),
        ("S4", EDGE, 5, "○丁君　短いりんご税の発言。"),
        ("S5", LATEST, 3, "○戊君　りんご税務署の話だけをした。"),
        ("S6", LATEST, 4, "○己君　関係のない話。"),
    ]
    n = len(speeches)
    pq.write_table(
        pa.table(
            {
                "speech_id": [s[0] for s in speeches],
                "issue_id": ["I" + s[0] for s in speeches],
                "meeting_date": [s[1] for s in speeches],
                "house": ["衆議院"] * n,
                "meeting_name": ["作り物委員会"] * n,
                "issue_label": ["第1号"] * n,
                "closing": [None] * n,
                "speech_order": [s[2] for s in speeches],
                "speaker_position": ["作り物大臣"] * n,
                "speaker_role": [None] * n,
                "excluded": [False] * n,
                "speech_url": [f"https://example.test/{s[0]}" for s in speeches],
            }
        ),
        interim / "speeches.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "speech_id": [s[0] for s in speeches],
                "text": [s[3] for s in speeches],
            }
        ),
        interim / "speech_text.parquet",
    )
    return root


@pytest.fixture()
def built(tmp_path):
    data = make_data(tmp_path / "data")
    topics = tmp_path / "topics.yaml"
    topics.write_text(TOPICS_YAML, encoding="utf-8")
    out = tmp_path / "site"
    n = site.build(data, topics, out)
    return out, n, data, topics


def _read(out: Path, rel: str) -> str:
    return (out / rel).read_text(encoding="utf-8")


def _quotes(page: str) -> list[str]:
    import html

    return [
        html.unescape(q)
        for q in re.findall(r"<blockquote>(.*?)</blockquote>", page, re.S)
    ]


def test_excerpt_within_limit_and_verbatim():
    body = site.strip_header("○甲君　" + LONG_A)
    ex = site.make_excerpt(body, ("りんご税",))
    assert len(ex) <= site.EXCERPT_CHARS
    core = ex.removeprefix("…").removesuffix("…")
    assert core in body
    assert "りんご税" in core
    assert ex.startswith("…") and ex.endswith("…")


def test_excerpt_fullwidth_and_halfwidth_match():
    body = site.strip_header("○甲君　" + LONG_B)
    ex = site.make_excerpt(body, ("ABC制度",))
    core = ex.removeprefix("…").removesuffix("…")
    assert len(ex) <= 120 and core in body
    assert "ＡＢＣ制度" in core


def test_excerpt_short_text_is_unchanged():
    assert site.make_excerpt("短い本文です。", ("本文",)) == "短い本文です。"


def test_excerpt_skips_excluded_words():
    body = "りんご税務署" + "あ" * 200 + "りんご税の話"
    ex = site.make_excerpt(body, ("りんご税",), ("りんご税務署",))
    assert "りんご税の話" in ex


def test_header_is_removed_from_excerpt(built):
    out, *_ = built
    page = _read(out, "topics/alpha.html")
    assert "甲山太郎" not in page
    assert "乙川" not in _read(out, "topics/beta.html")


def test_all_topic_pages_exist(built):
    out, n, *_ = built
    assert (out / "topics/alpha.html").exists()
    assert (out / "topics/beta.html").exists()
    assert not (out / "topics/gamma.html").exists()
    for f in ["index.html", "about.html", "style.css", "fields/index.html"]:
        assert (out / f).exists()
    assert n == 3 + 2 + 2  # トップ・about・分野一覧 + 分野2 + 論点2


def test_every_quote_is_short_and_a_substring(built):
    out, _, data, _ = built
    texts = (
        pq.read_table(data / "interim" / "speech_text.parquet")
        .column("text")
        .to_pylist()
    )
    quotes = _quotes(_read(out, "topics/alpha.html")) + _quotes(
        _read(out, "topics/beta.html")
    )
    assert quotes
    for q in quotes:
        assert len(q) <= site.EXCERPT_CHARS
        core = q.removeprefix("…").removesuffix("…")
        assert any(core in t for t in texts)


def test_old_speeches_are_not_published(built):
    out, *_ = built
    for p in out.rglob("*.html"):
        assert "OLDBODY" not in p.read_text(encoding="utf-8")
    alpha = _read(out, "topics/alpha.html")
    assert "https://example.test/S3" not in alpha
    # 90日の中の最古の日は載る
    assert "https://example.test/S4" in alpha
    # 除外語だけを含む発言と、無関係な発言は載らない
    assert "https://example.test/S5" not in alpha
    assert "https://example.test/S6" not in alpha


def test_order_is_date_desc_then_speech_order(built):
    out, *_ = built
    alpha = _read(out, "topics/alpha.html")
    urls = re.findall(r"https://example\.test/(S\d)", alpha)
    assert list(dict.fromkeys(urls)) == ["S1", "S4"]


def test_no_speaker_aggregation_or_filter(built):
    out, *_ = built
    for p in out.rglob("*.html"):
        s = p.read_text(encoding="utf-8")
        assert "<input" not in s and "<select" not in s and "<script" not in s
        assert "発言者別" not in s and "議員別の順位" not in s
        assert "speaker" not in s.lower()
    assert not list(out.rglob("*.js"))


def test_missing_weeks_are_not_zero(built):
    out, *_ = built
    alpha = _read(out, "topics/alpha.html")
    no_meeting = _weeks()[3].isoformat()
    row = re.search(rf"<tr><td>{no_meeting}</td>(.*?)</tr>", alpha).group(1)
    assert "欠測（会議なし）" in row
    cells = re.findall(r"<td>(.*?)</td>", row)
    assert cells[1] == "欠測（会議なし）" and cells[2] == "欠測"
    beta = _read(out, "topics/beta.html")
    wk = _weeks()[1].isoformat()
    assert "欠測（記事なし）" in re.search(rf"<tr><td>{wk}</td>(.*?)</tr>", beta).group(
        1
    )
    # 欠測の週は線がつながらず、灰色の帯になる
    assert 'class="miss"' in alpha


def test_output_is_deterministic(built, tmp_path):
    out, _, data, topics = built
    out2 = tmp_path / "site2"
    site.build(data, topics, out2)
    a = sorted(p.relative_to(out) for p in out.rglob("*") if p.is_file())
    b = sorted(p.relative_to(out2) for p in out2.rglob("*") if p.is_file())
    assert a == b
    for rel in a:
        assert (out / rel).read_bytes() == (out2 / rel).read_bytes()


def test_no_ranking_language(built):
    out, *_ = built
    s = "".join(p.read_text(encoding="utf-8") for p in out.rglob("*.html"))
    for bad in ["怠慢", "重要な論点", "注目度が高い"]:
        assert bad not in s
