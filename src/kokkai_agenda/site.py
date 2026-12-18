"""論点ごとの注目と国会での言及の推移を見る静的サイトを書き出す。

    python -m kokkai_agenda.site --data-dir data --out site

入力は data/interim の表（国会側の週次の指標、注目の週次の表、注目ショック、発言の
メタデータ、発言の本文）と config/topics.yaml である。出力は HTML と CSS だけで、
JavaScript も外部への通信も使わない。図はこのモジュールが SVG を直接書く。

この画面は情報を集めるためのもので、効果の推定値は載せない。載せるのは系列、ショックの
印、定義、出典だけである。政党別・議員別の集計や、発言者での絞り込みは作らない。

関連発言の抜粋は、国会側のデータの最新日から数えて直近90日の発言だけに付ける。1発言
120字まで、キーワードの前後を本文のまま切り出す。本文はサイトの出力にだけ入り、
リポジトリには入れない。同じ入力からは同じ出力ができる（時刻を使わない）。
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import os
import re
import sys
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from kokkai_agenda import diet_index as di

DEFAULT_DATA = Path(os.environ.get("KA_DATA_DIR", "data"))
DEFAULT_OUT = Path("site")
DEFAULT_TOPICS = Path("config/topics.yaml")

MAIN_SPEC = "t3_b8_o1_q8"
RECENT_DAYS = 90
EXCERPT_CHARS = 120
ELLIPSIS = "…"
# 会議録の掲載には1〜2か月かかる。国会側の最後の8週は値が確定していない可能性がある。
PROVISIONAL_WEEKS = 8
# トップの一覧の設定。
RECENT_SHOCK_WEEKS = 8
INCREASE_BASE_WEEKS = 4
INCREASE_MIN_MATCH = 5
INCREASE_MAX_ITEMS = 10

KOKKAI_URL = "https://kokkai.ndl.go.jp/"
PDL_URL = "https://www.digital.go.jp/resources/open_data/public_data_license_v1.0"
WIKIMEDIA_URL = "https://wikimedia.org/api/rest_v1/"
SITE_TITLE = "国会の議題と社会の注目"

HEADER_RE = re.compile(r"^○[^　\n]*　")


# ---------------------------------------------------------------- 入力


@dataclass(frozen=True)
class Topic:
    id: str
    name: str
    field: str
    keywords: tuple[str, ...]
    exclude: tuple[str, ...]
    articles: tuple[str, ...]
    wiki_created: dt.date | None


@dataclass
class Recent:
    """直近90日の関連発言1件。"""

    date: dt.date
    issue_id: str
    order: int
    house: str
    meeting: str
    speaker: str
    excerpt: str
    url: str


@dataclass
class SiteData:
    topics: list[Topic]
    weeks: list[dt.date]
    # 論点 -> 週 -> (割合 [発言1,000件あたり] または None, 一致数, 会議のあった日数)
    diet: dict[str, dict[dt.date, tuple[float | None, int, int]]]
    # 論点 -> 週 -> (A または None, 欠測の理由)
    attention: dict[str, dict[dt.date, tuple[float | None, str | None]]]
    shocks: dict[str, list[dt.date]]
    recent: dict[str, list[Recent]]
    diet_latest_date: dt.date
    diet_latest_week: dt.date
    attention_latest_date: dt.date
    attention_latest_week: dt.date
    recent_since: dt.date
    meta: dict[str, str] = field(default_factory=dict)


def load_topics(path: Path) -> list[Topic]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    out = []
    for t in raw:
        if t.get("status") != "approved":
            continue
        created = t.get("wiki_created")
        out.append(
            Topic(
                id=t["id"],
                name=t["name"],
                field=t["field"],
                keywords=tuple(t["diet_keywords"]),
                exclude=tuple(t.get("diet_exclude") or ()),
                articles=tuple(t["wiki_articles"]),
                wiki_created=created if isinstance(created, dt.date) else None,
            )
        )
    return out


def _rules(path: Path) -> dict[str, di.TopicRule]:
    return {r.topic_id: r for r in di.load_topic_rules(path)}


# ---------------------------------------------------------------- 抜粋


def strip_header(text: str) -> str:
    """冒頭の「○氏名君」「○役職（氏名君）」とそれに続く全角空白を除く。"""
    return HEADER_RE.sub("", text, count=1)


def _normalize_with_map(text: str) -> tuple[str, list[int] | None]:
    """NFKC をかけた文字列と、各文字が元の何番目の文字に当たるかの対応を返す。

    長さが変わらない本文には対応を作らない（None）。
    """
    norm = di.normalize(text)
    if norm == text:
        return text, None
    out: list[str] = []
    idx: list[int] = []
    for i, ch in enumerate(text):
        n = unicodedata.normalize("NFKC", ch)
        out.append(n)
        idx.extend([i] * len(n))
    return "".join(out), idx


def make_excerpt(
    body: str,
    keywords: tuple[str, ...],
    exclude: tuple[str, ...] = (),
    limit: int = EXCERPT_CHARS,
) -> str:
    """キーワードが出てくる箇所の前後を、本文のまま limit 字以内で切り出す。

    切った端には「…」をつける（「…」も数えて limit 字以内）。語句は変えない。
    キーワードの位置は、照合と同じく全角・半角をそろえ、除外語を除いて探す。
    見つからないときは本文の先頭から切る。
    """
    n = len(body)
    if n <= limit:
        return body
    norm, idx = _normalize_with_map(body)
    masked = norm
    for w in sorted((di.normalize(w) for w in exclude), key=lambda w: (-len(w), w)):
        masked = masked.replace(w, di.GAP * len(w))
    best: tuple[int, int] | None = None
    for k in dict.fromkeys(di.normalize(k) for k in keywords):
        p = masked.find(k)
        if p >= 0 and (best is None or p < best[0]):
            best = (p, p + len(k))
    body_len = limit - 2
    if best is None:
        start = 0
    else:
        s, e = best
        if idx is not None:
            s, e = idx[s], idx[e - 1] + 1
        klen = e - s
        start = s if klen >= body_len else s - (body_len - klen) // 2
        start = max(0, min(start, n - body_len))
    end = start + body_len
    return (
        (ELLIPSIS if start > 0 else "")
        + body[start:end]
        + (ELLIPSIS if end < n else "")
    )


# ---------------------------------------------------------------- 読み込み


def _col(table, name):
    return table.column(name).to_pylist()


def read_series(interim: Path, topics: list[Topic]):
    ids = {t.id for t in topics}
    w = pq.read_table(
        interim / "diet_index_weekly.parquet",
        columns=[
            "topic_id",
            "week_start",
            "n_meeting_days",
            "n_match",
            "share_speeches_all",
        ],
    )
    diet: dict[str, dict[dt.date, tuple[float | None, int, int]]] = defaultdict(dict)
    for tid, wk, nd, nm, sh in zip(
        _col(w, "topic_id"),
        _col(w, "week_start"),
        _col(w, "n_meeting_days"),
        _col(w, "n_match"),
        _col(w, "share_speeches_all"),
        strict=True,
    ):
        if tid in ids:
            diet[tid][wk] = (None if sh is None else sh * 1000.0, nm, nd)
    a = pq.read_table(
        interim / "attention_weekly.parquet",
        columns=["topic_id", "week", "log_offset", "attention", "missing_reason"],
    )
    a = a.filter(pc.equal(a["log_offset"], 1))
    att: dict[str, dict[dt.date, tuple[float | None, str | None]]] = defaultdict(dict)
    for tid, wk, v, why in zip(
        _col(a, "topic_id"),
        _col(a, "week"),
        _col(a, "attention"),
        _col(a, "missing_reason"),
        strict=True,
    ):
        if tid in ids:
            att[tid][wk] = (v, why)
    s = pq.read_table(
        interim / "attention_shocks.parquet", columns=["spec", "topic_id", "week"]
    )
    s = s.filter(pc.equal(s["spec"], MAIN_SPEC))
    shocks: dict[str, list[dt.date]] = defaultdict(list)
    for tid, wk in zip(_col(s, "topic_id"), _col(s, "week"), strict=True):
        if tid in ids:
            shocks[tid].append(wk)
    for v in shocks.values():
        v.sort()
    return diet, att, shocks


def read_attention_end(interim: Path) -> dt.date:
    t = pq.read_table(
        interim / "article_first_revision.parquet", columns=["series_end"]
    )
    return max(v for v in _col(t, "series_end") if v is not None)


def _speaker(position: str | None, role: str | None) -> str:
    return role or position or ""


def collect_recent(
    interim: Path, topics: list[Topic], rules: dict[str, di.TopicRule], since: dt.date
) -> dict[str, list[Recent]]:
    """since 以降の発言のうち、論点のキーワードに一致したものを論点ごとに集める。"""
    meta = pq.read_table(
        interim / "speeches.parquet",
        columns=[
            "speech_id",
            "issue_id",
            "meeting_date",
            "house",
            "meeting_name",
            "issue_label",
            "closing",
            "speech_order",
            "speaker_position",
            "speaker_role",
            "excluded",
            "speech_url",
        ],
    )
    keep = meta.filter(
        pc.and_(
            pc.greater_equal(meta["meeting_date"], since),
            pc.invert(meta["excluded"]),
        )
    )
    rows = {}
    for r in keep.to_pylist():
        rows[r["speech_id"]] = r
    out: dict[str, list[Recent]] = {t.id: [] for t in topics}
    if not rows:
        return out
    id_set = pa.array(list(rows))
    pf = pq.ParquetFile(interim / "speech_text.parquet")
    for batch in pf.iter_batches(batch_size=20000, columns=["speech_id", "text"]):
        mask = pc.is_in(batch.column(0), value_set=id_set)
        sub = batch.filter(mask)
        for sid, text in zip(
            sub.column(0).to_pylist(), sub.column(1).to_pylist(), strict=True
        ):
            r = rows[sid]
            norm = di.normalize(text)
            body = strip_header(text)
            for t in topics:
                rule = rules[t.id]
                if not di.topic_match(norm, rule, normalized=True):
                    continue
                name = r["meeting_name"] or ""
                label = r["issue_label"] or ""
                closing = "（閉会中）" if r["closing"] else ""
                out[t.id].append(
                    Recent(
                        date=r["meeting_date"],
                        issue_id=r["issue_id"],
                        order=r["speech_order"],
                        house=r["house"] or "",
                        meeting=f"{name} {label}{closing}".strip(),
                        speaker=_speaker(r["speaker_position"], r["speaker_role"]),
                        excerpt=make_excerpt(body, rule.keywords, rule.exclude),
                        url=r["speech_url"] or "",
                    )
                )
    for v in out.values():
        v.sort(key=lambda x: (-x.date.toordinal(), x.issue_id, x.order))
    return out


def load_site_data(data_dir: Path, topics_path: Path) -> SiteData:
    interim = Path(data_dir) / "interim"
    topics = load_topics(topics_path)
    rules = _rules(topics_path)
    diet, att, shocks = read_series(interim, topics)
    weeks = sorted(
        {wk for d in diet.values() for wk in d} | {wk for d in att.values() for wk in d}
    )
    # 直近90日は、発言の表の最新日から数える（その日を含む90日）。
    meta = pq.read_table(interim / "speeches.parquet", columns=["meeting_date"])
    latest = pc.max(meta["meeting_date"]).as_py()
    since = latest - dt.timedelta(days=RECENT_DAYS - 1)
    recent = collect_recent(interim, topics, rules, since)
    meeting_weeks = sorted(
        {wk for d in diet.values() for wk, (_, _, nd) in d.items() if nd > 0}
    )
    att_end = read_attention_end(interim)
    att_weeks = sorted(
        {wk for d in att.values() for wk, (v, _) in d.items() if v is not None}
    )
    return SiteData(
        topics=topics,
        weeks=weeks,
        diet=dict(diet),
        attention=dict(att),
        shocks=dict(shocks),
        recent=recent,
        diet_latest_date=latest,
        diet_latest_week=meeting_weeks[-1],
        attention_latest_date=att_end,
        attention_latest_week=att_weeks[-1],
        recent_since=since,
    )


# ---------------------------------------------------------------- 図


def _fmt(x: float) -> str:
    return f"{x:.1f}"


def nice_ticks(lo: float, hi: float, n: int = 3) -> list[float]:
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / n
    mag = 10 ** int(f"{raw:e}".split("e")[1])
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            step = m * mag
            break
    first = int(-(-lo // step))
    out = []
    k = first
    while k * step <= hi + 1e-12:
        out.append(round(k * step, 10))
        k += 1
    return out


def _runs(points: list[tuple[float, float | None]]):
    run: list[tuple[float, float]] = []
    for x, y in points:
        if y is None:
            if run:
                yield run
            run = []
        else:
            run.append((x, y))
    if run:
        yield run


def _missing_runs(xs: list[float], miss: list[bool], half: float):
    start = None
    for i, m in enumerate(miss):
        if m and start is None:
            start = i
        if (not m or i == len(miss) - 1) and start is not None:
            end = i if m else i - 1
            yield xs[start] - half, xs[end] + half
            start = None


W, H = 480, 130
ML, MR, MT, MB = 46, 8, 8, 22


def chart_svg(
    *,
    weeks: list[dt.date],
    values: list[float | None],
    cls: str,
    label: str,
    ymin: float | None,
    ymax: float | None,
    decimals: int,
    shocks: list[dt.date],
    mark_shocks: bool,
    provisional_from: dt.date | None = None,
    desc: str = "",
) -> str:
    d0, d1 = weeks[0].toordinal(), weeks[-1].toordinal() + 6
    pw_ = W - ML - MR

    def sx(d: dt.date) -> float:
        return ML + (d.toordinal() - d0) / (d1 - d0) * pw_

    present = [v for v in values if v is not None]
    if present:
        lo = min(present) if ymin is None else ymin
        hi = max(present) if ymax is None else ymax
    else:
        lo, hi = 0.0, 1.0
    if hi <= lo:
        hi = lo + 1.0
    pad = (hi - lo) * 0.06
    lo_p = lo - pad if ymin is None else lo
    hi_p = hi + pad

    def sy(v: float) -> float:
        return MT + (hi_p - v) / (hi_p - lo_p) * (H - MT - MB)

    xs = [sx(w) for w in weeks]
    half = pw_ * 3.5 / (d1 - d0)
    parts = [
        f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" '
        f'aria-label="{html.escape(label)}">',
        f"<title>{html.escape(label)}</title>",
    ]
    if desc:
        parts.append(f"<desc>{html.escape(desc)}</desc>")
    for lo_x, hi_x in _missing_runs(xs, [v is None for v in values], half):
        parts.append(
            f'<rect class="miss" x="{_fmt(lo_x)}" y="{MT}" '
            f'width="{_fmt(hi_x - lo_x)}" height="{H - MT - MB}"/>'
        )
    if provisional_from is not None:
        x0 = sx(provisional_from) - half
        parts.append(
            f'<rect class="prov" x="{_fmt(x0)}" y="{MT}" '
            f'width="{_fmt(ML + pw_ - x0)}" height="{H - MT - MB}"/>'
        )
    for tv in nice_ticks(lo_p, hi_p):
        y = sy(tv)
        parts.append(
            f'<line class="grid" x1="{ML}" x2="{W - MR}" y1="{_fmt(y)}" y2="{_fmt(y)}"/>'
            f'<text class="tick" x="{ML - 4}" y="{_fmt(y + 4)}" text-anchor="end">'
            f"{tv:.{decimals}f}</text>"
        )
    first_year = weeks[0].year + (0 if weeks[0] <= dt.date(weeks[0].year, 1, 1) else 1)
    for yr in range(first_year, weeks[-1].year + 1):
        d = dt.date(yr, 1, 1)
        if not (weeks[0] <= d <= weeks[-1]):
            continue
        x = sx(d)
        if (yr - first_year) % 2 == 0:
            parts.append(
                f'<line class="axis" x1="{_fmt(x)}" x2="{_fmt(x)}" '
                f'y1="{H - MB}" y2="{H - MB + 4}"/>'
                f'<text class="tick" x="{_fmt(x)}" y="{H - 5}" '
                f'text-anchor="middle">{yr}</text>'
            )
    parts.append(
        f'<line class="axis" x1="{ML}" x2="{W - MR}" y1="{H - MB}" y2="{H - MB}"/>'
    )
    for sk in shocks:
        x = sx(sk) + half
        parts.append(
            f'<line class="shock" x1="{_fmt(x)}" x2="{_fmt(x)}" y1="{MT}" '
            f'y2="{H - MB}"><title>注目ショック {sk.isoformat()}の週</title></line>'
        )
    pts = list(zip(xs, [None if v is None else sy(v) for v in values], strict=True))
    for run in _runs(pts):
        if len(run) == 1:
            x, y = run[0]
            parts.append(
                f'<circle class="{cls}" cx="{_fmt(x)}" cy="{_fmt(y)}" r="1.5"/>'
            )
        else:
            d = "M" + " L".join(f"{_fmt(x)} {_fmt(y)}" for x, y in run)
            parts.append(f'<path class="line {cls}" d="{d}"/>')
    if mark_shocks:
        by_week = dict(zip(weeks, values, strict=True))
        for sk in shocks:
            v = by_week.get(sk)
            if v is not None:
                parts.append(
                    f'<circle class="dot" cx="{_fmt(sx(sk) + half)}" '
                    f'cy="{_fmt(sy(v))}" r="2.6"/>'
                )
    parts.append("</svg>")
    return "".join(parts)


def spark_svg(
    weeks: list[dt.date],
    att: list[float | None],
    diet: list[float | None],
    label: str,
) -> str:
    w, h, row = 200, 44, 20
    d0, d1 = weeks[0].toordinal(), weeks[-1].toordinal() + 6

    def build(vals: list[float | None], cls: str, top: int) -> str:
        present = [v for v in vals if v is not None]
        if not present:
            return ""
        lo, hi = min(present), max(present)
        if hi <= lo:
            hi = lo + 1.0
        pts = []
        for wk, v in zip(weeks, vals, strict=True):
            x = (wk.toordinal() - d0) / (d1 - d0) * w
            y = None if v is None else top + (hi - v) / (hi - lo) * (row - 2) + 1
            pts.append((x, y))
        out = []
        for run in _runs(pts):
            if len(run) == 1:
                out.append(
                    f'<circle class="{cls}" cx="{_fmt(run[0][0])}" '
                    f'cy="{_fmt(run[0][1])}" r="1"/>'
                )
            else:
                d = "M" + " L".join(f"{_fmt(x)} {_fmt(y)}" for x, y in run)
                out.append(f'<path class="line {cls}" d="{d}"/>')
        return "".join(out)

    return (
        f'<svg class="spark" viewBox="0 0 {w} {h}" role="img" '
        f'aria-label="{html.escape(label)}">'
        f"{build(att, 'line-a', 0)}{build(diet, 'line-d', row + 4)}</svg>"
    )


# ---------------------------------------------------------------- HTML

CSS = """\
:root {
  --bg: #ffffff; --fg: #1d2330; --sub: #566074; --line: #d6dbe4;
  --a: #1b6ca8; --d: #b8530a; --miss: #e3e6ec; --prov: #f4e6b8;
  --link: #14558a; --card: #f6f7f9;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #14171d; --fg: #e4e7ee; --sub: #9aa3b5; --line: #323847;
    --a: #6cb2ea; --d: #f0a35e; --miss: #262b36; --prov: #4a4024;
    --link: #8cc4f0; --card: #1b1f27;
  }
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body {
  margin: 0; background: var(--bg); color: var(--fg); line-height: 1.8;
  font-size: 17px;
  font-family: system-ui, "Hiragino Sans", "Yu Gothic UI", "Noto Sans JP", sans-serif;
}
.wrap { max-width: 46rem; margin: 0 auto; padding: 0 16px 64px; }
header.site { border-bottom: 1px solid var(--line); margin-bottom: 24px; }
header.site .wrap { padding-bottom: 8px; padding-top: 12px; }
header.site a.title { color: var(--fg); font-weight: 700; text-decoration: none; }
nav ul { list-style: none; margin: 4px 0 0; padding: 0; display: flex; gap: 16px; }
a { color: var(--link); overflow-wrap: anywhere; }
h1 { font-size: 1.6rem; line-height: 1.4; margin: 0 0 12px; }
h2 { font-size: 1.25rem; margin: 40px 0 8px; line-height: 1.5; }
h3 { font-size: 1.05rem; margin: 24px 0 4px; }
p { margin: 8px 0; }
.sub { color: var(--sub); font-size: 0.92rem; }
dl.facts { display: grid; grid-template-columns: max-content 1fr; gap: 4px 16px; }
dl.facts dt { color: var(--sub); }
dl.facts dd { margin: 0; overflow-wrap: anywhere; }
blockquote, .meta { overflow-wrap: anywhere; }
ul.plain { padding-left: 1.2rem; }
ul.topics { columns: 2 14rem; list-style: none; padding: 0; margin: 4px 0 0; }
ul.topics li { margin: 0; break-inside: avoid; }
svg.chart { display: block; width: 100%; max-width: 560px; height: auto; }
svg .line { fill: none; stroke-width: 1.4; stroke-linejoin: round; }
svg .line-a { stroke: var(--a); } svg circle.line-a { fill: var(--a); }
svg .line-d { stroke: var(--d); } svg circle.line-d { fill: var(--d); }
svg .grid { stroke: var(--line); stroke-width: 0.6; }
svg .axis { stroke: var(--sub); stroke-width: 0.8; }
svg .tick { fill: var(--sub); font-size: 12px; }
svg .miss { fill: var(--miss); }
svg .prov { fill: var(--prov); opacity: 0.8; }
svg .shock { stroke: var(--sub); stroke-width: 0.7; stroke-dasharray: 2 2; }
svg .dot { fill: var(--bg); stroke: var(--a); stroke-width: 1.4; }
svg.spark { width: 200px; height: 44px; display: block; }
.legend { font-size: 0.88rem; color: var(--sub); margin: 4px 0 0; }
.sw { display: inline-block; width: 0.9em; height: 0.9em; vertical-align: -0.1em;
  border: 1px solid var(--line); margin-right: 4px; }
.sw.miss { background: var(--miss); } .sw.prov { background: var(--prov); }
.fieldlist { list-style: none; padding: 0; }
.fieldlist li { padding: 12px 0; border-top: 1px solid var(--line);
  display: flex; flex-wrap: wrap; gap: 4px 16px; align-items: center; }
.fieldlist .name { flex: 1 1 12rem; }
ol.speeches { list-style: none; padding: 0; margin: 8px 0; }
ol.speeches li { border-top: 1px solid var(--line); padding: 12px 0; }
.meta { font-size: 0.9rem; color: var(--sub); line-height: 1.6; }
blockquote { margin: 4px 0; padding: 0 0 0 12px; border-left: 3px solid var(--line); }
details { margin: 16px 0; }
summary { cursor: pointer; }
table.data { border-collapse: collapse; font-size: 0.88rem; width: 100%; }
table.data th, table.data td { border-bottom: 1px solid var(--line);
  padding: 2px 6px; text-align: right; }
table.data th:first-child, table.data td:first-child { text-align: left; }
.scroll { max-height: 22rem; overflow: auto; border: 1px solid var(--line); }
table.def { border-collapse: collapse; font-size: 0.92rem; width: 100%; }
table.def th, table.def td { border-bottom: 1px solid var(--line); padding: 4px 8px;
  text-align: left; vertical-align: top; }
.tablewrap { overflow-x: auto; }
@media (max-width: 480px) {
  body { font-size: 16px; }
  dl.facts { grid-template-columns: 1fr; gap: 0; }
  dl.facts dd { margin-bottom: 8px; }
}
"""


def e(s: object) -> str:
    return html.escape(str(s), quote=True)


def page(title: str, body: str, depth: int, current: str = "") -> str:
    root = "../" * depth
    nav = [
        ("index.html", "トップ"),
        ("fields/index.html", "分野"),
        ("about.html", "このサイトについて"),
    ]
    items = "".join(f'<li><a href="{root}{h}">{e(t)}</a></li>' for h, t in nav)
    full = title if title == SITE_TITLE else f"{title} - {SITE_TITLE}"
    return (
        "<!doctype html>\n"
        '<html lang="ja">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{e(full)}</title>\n"
        f'<link rel="stylesheet" href="{root}style.css">\n</head>\n<body>\n'
        '<header class="site"><div class="wrap">'
        f'<a class="title" href="{root}index.html">{e(SITE_TITLE)}</a>'
        f"<nav><ul>{items}</ul></nav></div></header>\n"
        f'<main class="wrap">\n{body}\n</main>\n</body>\n</html>\n'
    )


def field_slugs(topics: list[Topic]) -> dict[str, str]:
    slugs: dict[str, str] = {}
    for t in topics:
        if t.field not in slugs:
            slugs[t.field] = f"f{len(slugs) + 1:02d}"
    return slugs


def _topic_link(t: Topic, depth: int) -> str:
    return f'<a href="{"../" * depth}topics/{e(t.id)}.html">{e(t.name)}</a>'


def _date_ja(d: dt.date) -> str:
    return f"{d.year}年{d.month}月{d.day}日"


def _topic_series(data: SiteData, t: Topic):
    att = data.attention.get(t.id, {})
    diet = data.diet.get(t.id, {})
    a = [att.get(w, (None, None))[0] for w in data.weeks]
    d = [diet.get(w, (None, 0, 0))[0] for w in data.weeks]
    return a, d


def recent_shock_items(data: SiteData) -> list[tuple[dt.date, Topic]]:
    first = data.attention_latest_week - dt.timedelta(weeks=RECENT_SHOCK_WEEKS - 1)
    items = []
    for i, t in enumerate(data.topics):
        for wk in data.shocks.get(t.id, []):
            if first <= wk <= data.attention_latest_week:
                items.append((wk, i, t))
    items.sort(key=lambda x: (-x[0].toordinal(), x[1]))
    return [(wk, t) for wk, _, t in items]


def increase_items(data: SiteData):
    """直近の会議のあった週の割合が、その前4週の平均より大きい論点。"""
    latest = data.diet_latest_week
    out = []
    for t in data.topics:
        d = data.diet.get(t.id, {})
        cur = d.get(latest)
        if cur is None or cur[0] is None or cur[1] < INCREASE_MIN_MATCH:
            continue
        prev = [d[w][0] for w in sorted(d) if w < latest and d[w][0] is not None][
            -INCREASE_BASE_WEEKS:
        ]
        if len(prev) < INCREASE_BASE_WEEKS:
            continue
        base = sum(prev) / len(prev)
        if cur[0] > base:
            out.append((cur[0] - base, cur[0], base, cur[1], t))
    out.sort(key=lambda x: (-x[0], x[4].id))
    return out[:INCREASE_MAX_ITEMS]


def render_index(data: SiteData) -> str:
    slugs = field_slugs(data.topics)
    lag = (data.attention_latest_date - data.diet_latest_date).days
    lag_text = (
        f"国会側の最新の開催日は注目側の最新日より{lag}日前である。"
        if lag > 0
        else "国会側の最新の開催日は注目側の最新日と同じか、それより後である。"
    )
    shocks = recent_shock_items(data)
    if shocks:
        lis = "".join(
            f"<li>{wk.isoformat()}の週　{_topic_link(t, 0)}"
            f'<span class="sub">（{e(t.field)}）</span></li>'
            for wk, t in shocks
        )
        shock_html = f'<ul class="plain">{lis}</ul>'
    else:
        shock_html = "<p>この期間に検出した注目ショックはない。</p>"
    inc = increase_items(data)
    if inc:
        lis = "".join(
            f"<li>{_topic_link(t, 0)}　発言1,000件あたり{cur:.1f}件"
            f'<span class="sub">（前{INCREASE_BASE_WEEKS}週の平均は{base:.1f}件、'
            f"一致した発言は{n}件）</span></li>"
            for _, cur, base, n, t in inc
        )
        inc_html = f'<ul class="plain">{lis}</ul>'
    else:
        inc_html = "<p>条件に当てはまる論点はない。</p>"
    fields: dict[str, list[Topic]] = defaultdict(list)
    for t in data.topics:
        fields[t.field].append(t)
    flist = ""
    for f, ts in fields.items():
        links = "".join(f"<li>{_topic_link(t, 0)}</li>" for t in ts)
        flist += (
            f'<h3><a href="fields/{slugs[f]}.html">{e(f)}</a></h3>'
            f'<ul class="topics">{links}</ul>'
        )
    body = f"""<h1>{e(SITE_TITLE)}</h1>
<p>論点ごとに、Wikipedia の閲覧数（注目）と、国会会議録でのキーワードの出現（国会での言及）の週ごとの推移を並べる。情報を集めるための画面であり、両者の関係についての結論は示さない。定義と限界は<a href="about.html">このサイトについて</a>に書いた。</p>

<h2>データの日付</h2>
<dl class="facts">
<dt>注目側の最新日</dt><dd>{e(_date_ja(data.attention_latest_date))}</dd>
<dt>国会側の最新の開催日</dt><dd>{e(_date_ja(data.diet_latest_date))}</dd>
<dt>国会側の最新の週</dt><dd>{data.diet_latest_week.isoformat()}の週（月曜始まり）</dd>
<dt>最終更新日</dt><dd>{e(_date_ja(data.attention_latest_date))}（取り込んだデータの最新日）</dd>
</dl>
<p class="sub">{e(lag_text)}会議録は、会議の開催から全文の掲載まで本会議で1〜2か月、委員会で3〜5週間ほどかかる。国会側の直近の週は、掲載がそろっておらず、値が変わることがある。</p>

<h2>最近の注目ショック</h2>
<p>{data.attention_latest_week.isoformat()}の週までの{RECENT_SHOCK_WEEKS}週に、注目が直前の水準から大きく離れた論点。週の新しい順に並べる。定義は<a href="about.html#shock">このサイトについて</a>にある。</p>
{shock_html}

<h2>国会での言及が増えた論点</h2>
<p>国会側の最新の週（{data.diet_latest_week.isoformat()}の週）の、発言1,000件あたりの一致数が、その前{INCREASE_BASE_WEEKS}週の平均より大きく、一致した発言が{INCREASE_MIN_MATCH}件以上の論点。増えた幅の大きい順に最大{INCREASE_MAX_ITEMS}件を示す。最新の週は掲載が確定していない。</p>
{inc_html}

<h2>分野と論点の一覧</h2>
{flist}
"""
    return page(SITE_TITLE, body, 0)


def legend_html(*, provisional: bool) -> str:
    bits = [
        '<span class="sw miss"></span>灰色の帯は欠測',
        "縦の破線は注目ショックの週",
    ]
    if provisional:
        bits.append(
            '<span class="sw prov"></span>黄の帯は掲載が確定していない可能性の'
            f"ある直近{PROVISIONAL_WEEKS}週"
        )
    return f'<p class="legend">{"　".join(bits)}</p>'


def render_topic(data: SiteData, t: Topic, slugs: dict[str, str]) -> str:
    a, d = _topic_series(data, t)
    shocks = data.shocks.get(t.id, [])
    prov_from = data.diet_latest_week - dt.timedelta(weeks=PROVISIONAL_WEEKS - 1)
    pa_ = [v for v in a if v is not None]
    pd_ = [v for v in d if v is not None]
    a_desc = (
        f"範囲 {min(pa_):.2f} から {max(pa_):.2f}。" if pa_ else "値のある週がない。"
    )
    d_desc = (
        f"範囲 {min(pd_):.1f} から {max(pd_):.1f}（発言1,000件あたり）。"
        if pd_
        else "値のある週がない。"
    )
    chart_a = chart_svg(
        weeks=data.weeks,
        values=a,
        cls="line-a",
        label=f"{t.name}　注目（週ごと）",
        ymin=None,
        ymax=None,
        decimals=1,
        shocks=shocks,
        mark_shocks=True,
        desc=a_desc,
    )
    chart_d = chart_svg(
        weeks=data.weeks,
        values=d,
        cls="line-d",
        label=f"{t.name}　国会での言及（週ごと）",
        ymin=0.0,
        ymax=None,
        decimals=1,
        shocks=shocks,
        mark_shocks=False,
        provisional_from=prov_from,
        desc=d_desc,
    )
    sk_list = (
        "".join(f"<li>{w.isoformat()}の週</li>" for w in reversed(shocks))
        if shocks
        else ""
    )
    sk_html = (
        f"<details><summary>注目ショックの週（{len(shocks)}週）</summary>"
        f'<ul class="plain">{sk_list}</ul></details>'
        if shocks
        else "<p>注目ショックを検出した週はない。</p>"
    )
    articles = "".join(
        f'<li><a href="https://ja.wikipedia.org/wiki/{quote(x)}">{e(x)}</a></li>'
        for x in t.articles
    )
    kw = "、".join(e(k) for k in t.keywords)
    ex = "、".join(e(k) for k in t.exclude)
    ex_html = f"<dt>除外語</dt><dd>{ex}</dd>" if ex else ""
    created = (
        f"<dt>先頭の記事の初版</dt><dd>{t.wiki_created.isoformat()}</dd>"
        if t.wiki_created
        else ""
    )
    rows = []
    att = data.attention.get(t.id, {})
    dd = data.diet.get(t.id, {})
    for w in reversed(data.weeks):
        av, why = att.get(w, (None, None))
        sh, nm, nd = dd.get(w, (None, 0, 0))
        if av is None:
            a_txt = "欠測（記事なし）" if why == "no_article" else "欠測"
        else:
            a_txt = f"{av:.3f}"
        if sh is None:
            d_txt = "欠測（会議なし）" if nd == 0 else "欠測"
            n_txt = "欠測"
        else:
            d_txt = f"{sh:.2f}"
            n_txt = str(nm)
        rows.append(
            f"<tr><td>{w.isoformat()}</td><td>{a_txt}</td><td>{d_txt}</td>"
            f"<td>{n_txt}</td></tr>"
        )
    table = (
        '<details><summary>週ごとの値</summary><div class="scroll">'
        '<table class="data"><thead><tr><th>週（月曜）</th><th>注目 A</th>'
        "<th>言及（1,000件あたり）</th><th>一致した発言数</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div></details>"
    )
    recents = data.recent.get(t.id, [])
    items = []
    for r in recents:
        sp = f"<br>発言者の肩書き・役割：{e(r.speaker)}" if r.speaker else ""
        link = (
            f'<a href="{e(r.url)}">原文（国会会議録検索システム）</a>' if r.url else ""
        )
        items.append(
            f'<li><div class="meta">{r.date.isoformat()}　{e(r.house)}　'
            f"{e(r.meeting)}{sp}</div>"
            f"<blockquote>{e(r.excerpt)}</blockquote>"
            f'<div class="meta">出典：{e(r.meeting)}（{r.date.isoformat()}）　{link}</div></li>'
        )
    if recents:
        rec_html = f'<ol class="speeches">{"".join(items)}</ol>'
    else:
        rec_html = "<p>この期間に、キーワードに一致した発言はない。</p>"
    body = f"""<p class="sub"><a href="../fields/{slugs[t.field]}.html">{e(t.field)}</a></p>
<h1>{e(t.name)}</h1>
<dl class="facts">
<dt>国会側のキーワード</dt><dd>{kw}</dd>
{ex_html}
<dt>注目の記事</dt><dd><ul class="plain">{articles}</ul></dd>
{created}
</dl>

<h2>注目の推移</h2>
<p class="sub">Wikipedia 日本語版の関連記事の閲覧数を全体の閲覧数で割り、対数をとった値（週ごと）。</p>
{chart_a}
{legend_html(provisional=False)}

<h2>国会での言及の推移</h2>
<p class="sub">会議録のうち、キーワードを含む発言の割合（発言1,000件あたりの件数、週ごと）。議論の深さは測っていない。</p>
{chart_d}
{legend_html(provisional=True)}
{sk_html}
{table}

<h2>直近90日の関連発言</h2>
<p>国会側の最新の開催日（{e(_date_ja(data.diet_latest_date))}）から数えて90日（{data.recent_since.isoformat()}以降）に開かれた会議で、この論点のキーワードに一致した発言を、開催日の新しい順、会議の中の発言順に並べる。{len(recents)}件。抜粋は本文から切り出したもので、1発言120字までである。全文は原文のリンク先で読める。</p>
{rec_html}
"""
    return page(t.name, body, 1)


def render_field(data: SiteData, name: str, slug: str, topics: list[Topic]) -> str:
    rows = []
    for t in topics:
        a, d = _topic_series(data, t)
        spark = spark_svg(data.weeks, a, d, f"{t.name}　注目と言及の推移")
        rows.append(f'<li><span class="name">{_topic_link(t, 1)}</span>{spark}</li>')
    body = f"""<h1>{e(name)}</h1>
<p>この分野の{len(topics)}論点。小さな図の上段は注目（青）、下段は国会での言及（橙）で、期間は全体、縦軸は論点ごとに最小から最大までにそろえてある。論点どうしの大きさは比べられない。</p>
<ul class="fieldlist">{"".join(rows)}</ul>
"""
    return page(name, body, 1)


def render_fields_index(data: SiteData, slugs: dict[str, str]) -> str:
    counts: dict[str, int] = defaultdict(int)
    for t in data.topics:
        counts[t.field] += 1
    lis = "".join(
        f'<li><span class="name"><a href="{slugs[f]}.html">{e(f)}</a></span>'
        f'<span class="sub">{counts[f]}論点</span></li>'
        for f in slugs
    )
    body = f'<h1>分野</h1>\n<ul class="fieldlist">{lis}</ul>'
    return page("分野", body, 1)


def render_about(data: SiteData) -> str:
    rows = "".join(
        f"<tr><td>{_topic_link(t, 0)}</td><td>{e(t.field)}</td>"
        f"<td>{'、'.join(e(k) for k in t.keywords)}</td>"
        f"<td>{'、'.join(e(x) for x in t.articles)}</td></tr>"
        for t in data.topics
    )
    body = f"""<h1>このサイトについて</h1>
<p>国会会議録と Wikipedia の閲覧数を論点ごとに並べ、社会の注目と国会の議題のずれを測る研究の、途中経過を見るための画面である。ここに載せるのは系列、注目ショックの印、定義、出典だけで、効果の推定値は載せない。出来事の評価や原因の推測も書かない。</p>

<h2 id="sources">出典</h2>
<p>国会での言及：出典：国会会議録検索システム（国立国会図書館）（<a href="{KOKKAI_URL}">{KOKKAI_URL}</a>）、PDL1.0（<a href="{PDL_URL}">{PDL_URL}</a>）。指標は筆者が会議録を加工して作成した。発言の著作権は、国立国会図書館職員の発言を除き、個々の発言者に帰属する。</p>
<p>注目：Wikimedia Pageviews API（<a href="{WIKIMEDIA_URL}">{WIKIMEDIA_URL}</a>）が返す、日本語版 Wikipedia の記事ごとの日次閲覧数（利用者によるもの、全端末）を週ごとに加工した。</p>
<p>期間は2016年1月から。国会側は2026年10月末までの会議を含み、最新の開催日は{e(_date_ja(data.diet_latest_date))}である。注目側の最新日は{e(_date_ja(data.attention_latest_date))}である。</p>

<h2 id="measures">指標の定義</h2>
<h3>国会での言及</h3>
<p>週ごとに、会議録の全発言（会議録情報を除く）のうち、論点のキーワードを含む発言の割合を求める。図と表では、発言1,000件あたりの件数で示す。発言が論点のキーワードのどれかを文字列として含めば、1件と数える。同じ発言が複数の論点に一致することもある。照合では英数字の全角と半角をそろえ、除外語がある論点は、除外語を取り除いてから照合する。議長や委員長の短い進行発言は、数える側から除く。</p>
<p>この指標は、キーワードが出てきたかどうかだけを見る。議論の深さ、賛否、発言の向きは測っていない。会議が1日もなかった週は欠測であり、0とは別に扱う。</p>
<p>2016年1月から2023年10月までは、手元にある発言がキーワード検索で返ったものに限られる。検索に返らなかった発言に語が含まれていた場合、その分は数えられていない。2023年11月以降は会議ごとの全文から数えている。</p>
<h3>注目</h3>
<p>論点に対応する記事（転送元を含む）の週の閲覧数の合計を V、日本語版全体の週の閲覧数を T として、A = log((V + 1) / T) とする（自然対数）。T で割るのは、端末の普及や検索エンジンの変更、長期休暇による全体の増減を除くためである。A は「その記事を調べた」という行動の記録であり、関心の強さや重要性を表すとは限らない。値は1より小さい比の対数なので、負の数になる。</p>
<p>記事の初版の日より前は欠測であり、0としない。記事が1つも存在しない週の A も欠測である。</p>
<h3 id="shock">注目ショック</h3>
<p>週ごとの A が、直前8週の中央値から、中央絶対偏差で測った頑健な z スコアで3以上離れた週。直前8週に同じ論点のショックがある週と、論点の合計に新しい記事名が加わった週から8週間は除く。基準にはその週より前のデータだけを使う。閾値と期間は設定ファイルにあり、このサイトには主な設定（閾値3、基準8週、V に1を足す、新しい記事の除外8週）の結果を使っている。ショックは注目が動いたことの印であり、原因は示していない。</p>
<h3>トップの一覧</h3>
<p>最近の注目ショックは、注目側の最新の週までの{RECENT_SHOCK_WEEKS}週に検出した主な設定のショックである。言及が増えた論点は、国会側の最新の週の割合が前{INCREASE_BASE_WEEKS}週の平均より大きく、一致した発言が{INCREASE_MIN_MATCH}件以上の論点である。この条件はこのサイトの一覧のために決めた単純なもので、分析で使う定義ではない。</p>

<h2 id="excerpts">関連発言の掲載条件</h2>
<p>論点ページに載せるのは、国会側の最新の開催日から数えて{RECENT_DAYS}日以内の発言の抜粋だけである。抜粋は、キーワードが出てくる箇所の前後を本文のまま切り出したもので、1発言{EXCERPT_CHARS}字までとし、切った端を「…」で示す。語句は変えず、要約もしない。並びは開催日の新しい順と会議の中の発言順だけで、発言者ごとにまとめたり、発言者で絞り込んだりする機能はない。本文のまま切り出すので、発言者の自己紹介や政党名が含まれることがある。それより古い発言の本文は載せない。</p>

<h2 id="limits">限界</h2>
<ul class="plain">
<li>報道と注目を切り分けられない。閲覧数は、報道やテレビ番組などを見て調べた行動も含む。</li>
<li>Wikipedia の利用者は人口の縮図ではない。</li>
<li>会議録の掲載が遅れるので、直近の数週間は国会側の値が確定しない。</li>
<li>2020年のように一つの話題が国会を占めた時期は、ほかの論点の割合が機械的に下がる。</li>
<li>1つの出来事が同じ分野の複数の論点を同時に動かすことがある。</li>
<li>キーワードの一致は、語を含む発言を数えるもので、その論点について論じた発言だけを選んでいるわけではない。</li>
</ul>
<p>政党別・議員別の集計は行わない。論点名は正式名称か一般的な名称を使い、どちらかの立場の呼び方に寄せない。</p>

<h2 id="topics">論点の選び方と一覧</h2>
<p>論点は、政策の論点であること、対応する記事の作成日がはっきりしていること、国会側のキーワードが多義的でないことを条件に選んだ。人物、政党、個別の不祥事は扱わない。法案名そのものの記事は、国会審議がきっかけで読まれるので、注目の指標に使わない。一覧は分析結果を見る前に確定した。{len(data.topics)}論点を採用している。</p>
<div class="tablewrap"><table class="def"><thead><tr><th>論点</th><th>分野</th><th>国会側のキーワード</th><th>注目の記事</th></tr></thead><tbody>{rows}</tbody></table></div>
"""
    return page("このサイトについて", body, 0)


# ---------------------------------------------------------------- 書き出し


def write_site(data: SiteData, out_dir: Path) -> int:
    out = Path(out_dir)
    (out / "topics").mkdir(parents=True, exist_ok=True)
    (out / "fields").mkdir(parents=True, exist_ok=True)
    slugs = field_slugs(data.topics)

    def w(rel: str, text: str) -> None:
        (out / rel).write_text(text, encoding="utf-8", newline="\n")

    w("style.css", CSS)
    w("index.html", render_index(data))
    w("about.html", render_about(data))
    w("fields/index.html", render_fields_index(data, slugs))
    n = 3
    for f, slug in slugs.items():
        w(
            f"fields/{slug}.html",
            render_field(data, f, slug, [t for t in data.topics if t.field == f]),
        )
        n += 1
    for t in data.topics:
        w(f"topics/{t.id}.html", render_topic(data, t, slugs))
        n += 1
    return n


def build(data_dir: Path, topics_path: Path, out_dir: Path) -> int:
    data = load_site_data(data_dir, topics_path)
    return write_site(data, out_dir)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="静的サイトを書き出す")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    p.add_argument("--topics", type=Path, default=DEFAULT_TOPICS)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args(argv)
    t0 = time.time()
    data = load_site_data(args.data_dir, args.topics)
    n = write_site(data, args.out)
    total = sum(len(v) for v in data.recent.values())
    print(f"{n}ページを{args.out}に書き出した（{time.time() - t0:.1f}秒）")
    print(f"直近90日の関連発言: 延べ{total}件")
    return 0


if __name__ == "__main__":
    sys.exit(main())
