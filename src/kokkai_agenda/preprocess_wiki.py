"""Wikipedia の閲覧数を、記事×日の表にする。

Pageviews API は閲覧数が0の日を応答に入れない。応答にない日が「閲覧が0だった日」
なのか「記事がまだなかった日」なのかは、応答からはわからない。そこで記事名ごとに
ページの初版の日を MediaWiki API で取り、次のように分ける（docs/design.md 2.2節）。

- 初版の日より前: 欠測（null）。その期間に閲覧の記録があっても使わない。
- 初版の日以降で応答にない日: 閲覧数0。

初版の日が取れなかった記事（ページが存在しない）は、すべての日を欠測にする。
欠測を0で埋めない。
"""

from __future__ import annotations

import datetime as dt
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from kokkai_agenda import wikimedia

FIRST_REVISION_DIR = "first-revision"
DAILY_FILE = "pageviews_daily.parquet"
FIRST_REV_FILE = "article_first_revision.parquet"
AGGREGATE_FILE = "pageviews_aggregate_daily.parquet"
REPORT_FILE = "pageviews_build_report.json"

# 閲覧数のデータは2015年7月からある。それより前の初版は、閲覧数の側の制約にならない。
PAGEVIEWS_FIRST_MONTH = dt.date(2015, 7, 1)

DAILY_SCHEMA = pa.schema(
    [
        ("article", pa.string()),
        ("date", pa.date32()),
        ("views", pa.int64()),
    ]
)
AGGREGATE_SCHEMA = pa.schema([("date", pa.date32()), ("views", pa.int64())])
FIRST_REV_SCHEMA = pa.schema(
    [
        ("article", pa.string()),
        ("first_revision_date", pa.date32()),
        ("first_revision_timestamp", pa.string()),
        ("page_exists", pa.bool_()),
        ("basis", pa.string()),
        ("history_page", pa.string()),
        ("own_page_first_revision_date", pa.date32()),
        ("override_reason", pa.string()),
        ("series_status", pa.int32()),
        ("series_start", pa.date32()),
        ("series_end", pa.date32()),
        ("days_with_views", pa.int32()),
        ("dropped_days_before_first_revision", pa.int32()),
        ("dropped_views_before_first_revision", pa.int64()),
        ("views_total", pa.int64()),
    ]
)


class PageviewsDataError(RuntimeError):
    """生データが足りない、または形が違うとき。"""


# ---------------------------------------------------------------- 上書き


@dataclass(frozen=True)
class Override:
    history_page: str
    reason: str


def load_overrides(cfg: dict[str, Any]) -> dict[str, Override]:
    out: dict[str, Override] = {}
    for article, spec in (cfg.get("first_revision_overrides") or {}).items():
        page = str((spec or {}).get("history_page", "")).strip()
        reason = " ".join(str((spec or {}).get("reason", "")).split())
        if not page or not reason:
            raise ValueError(
                f"first_revision_overrides の「{article}」に"
                " history_page と reason が要る"
            )
        out[str(article).strip()] = Override(page, reason)
    return out


def titles_to_fetch(articles: list[str], overrides: dict[str, Override]) -> list[str]:
    """初版を取るページ。記事名そのものと、上書きの分離先。重複なし、順序は固定。"""
    seen: dict[str, None] = {}
    for a in articles:
        seen.setdefault(a, None)
        if a in overrides:
            seen.setdefault(overrides[a].history_page, None)
    return list(seen)


# ---------------------------------------------------------------- 初版の取得


@dataclass(frozen=True)
class FirstRevision:
    title: str
    exists: bool
    timestamp: str | None  # 例 2004-05-05T01:23:45Z（UTC）

    @property
    def date(self) -> dt.date | None:
        return dt.date.fromisoformat(self.timestamp[:10]) if self.timestamp else None


def first_revision_params(title: str) -> dict[str, str]:
    # redirects はつけない。転送ページは、転送ページ自身の初版を見る。
    return {
        "action": "query",
        "format": "json",
        "formatversion": "2",
        "prop": "revisions",
        "rvprop": "ids|timestamp",
        "rvdir": "newer",
        "rvlimit": "1",
        "titles": title,
    }


def parse_first_revision(title: str, data: dict[str, Any]) -> FirstRevision:
    if "error" in data:
        raise wikimedia.FetchError(
            f"MediaWiki API のエラー（{title}）: {data['error']}"
        )
    pages = data.get("query", {}).get("pages", [])
    if len(pages) != 1:
        raise PageviewsDataError(f"{title}: ページが1件でない応答（{len(pages)}件）")
    page = pages[0]
    if page.get("missing") or page.get("invalid"):
        return FirstRevision(title, False, None)
    revs = page.get("revisions") or []
    if not revs or "timestamp" not in revs[0]:
        raise PageviewsDataError(f"{title}: 版の情報が応答にない")
    return FirstRevision(title, True, revs[0]["timestamp"])


def first_revision_id(title: str) -> str:
    return f"mw-firstrev-{wikimedia._short_name(title)}"


def fetch_first_revisions(
    fetcher: wikimedia.Fetcher,
    store: wikimedia.RawStore,
    titles: list[str],
    summary: wikimedia.Summary,
    *,
    now: Callable[[], dt.datetime] = wikimedia._utcnow,
) -> None:
    """ページごとに初版を1件ずつ取る。取得済みのページは取り直さない。"""
    for title in titles:
        req_id = first_revision_id(title)
        if store.done(req_id):
            summary.skipped += 1
            continue
        params = first_revision_params(title)
        resp, attempts = fetcher.get(wikimedia.MEDIAWIKI_API, params=params)
        if resp.status_code != 200:
            raise wikimedia.FetchError(
                f"MediaWiki API が {resp.status_code} を返した（{title}）"
            )
        result = parse_first_revision(title, resp.json())
        warnings = [] if result.exists else ["ページが存在しない"]
        store.save(
            req_id,
            f"{wikimedia._short_name(title)}.json",
            resp.content,
            {
                "kind": "mw-first-revision",
                "url": wikimedia.MEDIAWIKI_API,
                "condition": {"title": title, "params": params},
                "requested_at": wikimedia._now_iso(now),
                "status": resp.status_code,
                "attempts": attempts,
                "items": 1 if result.exists else 0,
                "first_date": result.date.isoformat() if result.date else None,
                "last_date": None,
                "warnings": warnings,
            },
        )
        summary.fetched += 1
        for w in warnings:
            summary.warnings.append(f"{title}: {w}")


def load_first_revision(store: wikimedia.RawStore, title: str) -> FirstRevision:
    req_id = first_revision_id(title)
    if not store.done(req_id):
        raise PageviewsDataError(
            f"「{title}」の初版の応答が保存されていない。"
            "先に first-revisions を実行する。"
        )
    return parse_first_revision(title, json.loads(store.read(req_id)))


# ---------------------------------------------------------------- 閲覧数の系列


@dataclass(frozen=True)
class Series:
    status: int
    start: dt.date
    end: dt.date
    views: dict[dt.date, int]


def _stamp_date(stamp: str) -> dt.date:
    return dt.date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:8]))


def parse_series(body: bytes, status: int, start: dt.date, end: dt.date) -> Series:
    """Pageviews API の応答を日付→閲覧数にする。404 は空の系列にする。"""
    views: dict[dt.date, int] = {}
    if status == 200:
        for item in json.loads(body).get("items", []):
            day = _stamp_date(item["timestamp"])
            if day in views:
                raise PageviewsDataError(f"同じ日が2回ある: {day}")
            views[day] = int(item["views"])
    return Series(status, start, end, views)


def merge_series(parts: list[Series]) -> Series:
    """取得期間の違う系列を1本にする。parts は取得した順に並べる。

    重なる日は後に取得したほうの値を使う。期間がつながらない（間に取っていない日が
    ある）ときは、その日を0にも欠測にもできないので止める。1つでも200があれば200、
    すべて404なら404とする。
    """
    if not parts:
        raise PageviewsDataError("系列が1つもない")
    ordered = sorted(enumerate(parts), key=lambda x: (x[1].start, x[0]))
    end = ordered[0][1].start - dt.timedelta(days=1)
    for _, s in ordered:
        if s.start > end + dt.timedelta(days=1):
            raise PageviewsDataError(
                f"取得期間がつながらない: {end + dt.timedelta(days=1)}〜"
                f"{s.start - dt.timedelta(days=1)} がない"
            )
        end = max(end, s.end)
    views: dict[dt.date, int] = {}
    for s in parts:  # 取得した順。後のものが上書きする。
        for d in calendar(s.start, s.end):
            views.pop(d, None)
        views.update(s.views)
    status = 200 if any(s.status == 200 for s in parts) else parts[-1].status
    return Series(status, ordered[0][1].start, end, dict(sorted(views.items())))


def _record_series(raw_wiki_dir: Path, rec: dict[str, Any]) -> Series:
    path = raw_wiki_dir / rec["path"]
    if not path.is_file():
        raise PageviewsDataError(f"応答ファイルがない: {path}")
    cond = rec["condition"]
    return parse_series(
        path.read_bytes(),
        rec["status"],
        dt.date.fromisoformat(cond["start"]),
        dt.date.fromisoformat(cond["end"]),
    )


def load_series_merged(raw_wiki_dir: Path, articles: list[str]) -> dict[str, Series]:
    """記事名ごとに、保存したすべての期間の応答をつないだ系列を返す。

    毎日の更新（kokkai_agenda.daily）は、前回の最新日の翌日からの分だけを取るので、
    1つの記事名に期間の違う応答が並ぶ。load_series は最後の1件しか使わないので、
    毎日の更新のあとはこちらを使う。
    """
    store = wikimedia.RawStore(raw_wiki_dir)
    recs: dict[str, list[dict[str, Any]]] = {}
    for rec in store.records.values():
        if rec.get("kind") == "per-article":
            recs.setdefault(rec["condition"]["article"].strip(), []).append(rec)
    out: dict[str, Series] = {}
    for a in articles:
        if a not in recs:
            raise PageviewsDataError(f"「{a}」の閲覧数が生データにない")
        try:
            out[a] = merge_series([_record_series(raw_wiki_dir, r) for r in recs[a]])
        except PageviewsDataError as exc:
            raise PageviewsDataError(f"「{a}」: {exc}") from exc
    return out


def load_series(raw_wiki_dir: Path, articles: list[str]) -> dict[str, Series]:
    store = wikimedia.RawStore(raw_wiki_dir)
    latest: dict[str, dict[str, Any]] = {}
    for rec in store.records.values():
        if rec.get("kind") == "per-article":
            latest[rec["condition"]["article"].strip()] = rec
    out: dict[str, Series] = {}
    for a in articles:
        rec = latest.get(a)
        if rec is None:
            raise PageviewsDataError(f"「{a}」の閲覧数が生データにない")
        path = raw_wiki_dir / rec["path"]
        if not path.is_file():
            raise PageviewsDataError(f"「{a}」の応答ファイルがない: {path}")
        cond = rec["condition"]
        out[a] = parse_series(
            path.read_bytes(),
            rec["status"],
            dt.date.fromisoformat(cond["start"]),
            dt.date.fromisoformat(cond["end"]),
        )
    return out


def daily_values(
    series: Series, first_rev: dt.date | None, days: list[dt.date]
) -> list[int | None]:
    """days の各日の閲覧数。初版より前と、取得した期間の外は欠測（None）。"""
    out: list[int | None] = []
    for d in days:
        if first_rev is None or d < first_rev or not (series.start <= d <= series.end):
            out.append(None)
        else:
            out.append(series.views.get(d, 0))
    return out


def calendar(start: dt.date, end: dt.date) -> list[dt.date]:
    return [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]


# ---------------------------------------------------------------- 表


def _write(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd", row_group_size=200_000)
    os.replace(tmp, path)


def build_pageviews(
    raw_dir: Path,
    out_dir: Path,
    articles: list[str],
    overrides: dict[str, Override],
    *,
    merge_ranges: bool = False,
) -> dict[str, Any]:
    """merge_ranges が True なら、期間の違う応答をつないで使う（毎日の更新用）。"""
    raw_wiki = Path(raw_dir) / "wikimedia"
    fr_store = wikimedia.RawStore(raw_wiki / FIRST_REVISION_DIR)
    if merge_ranges:
        series = load_series_merged(raw_wiki, articles)
    else:
        series = load_series(raw_wiki, articles)
    names = sorted(set(articles))
    start = min(s.start for s in series.values())
    end = max(s.end for s in series.values())
    days = calendar(start, end)

    d_article: list[str] = []
    d_date: list[dt.date] = []
    d_views: list[int | None] = []
    fr_rows: list[dict[str, Any]] = []
    for a in names:
        own = load_first_revision(fr_store, a)
        ov = overrides.get(a)
        basis_rev = load_first_revision(fr_store, ov.history_page) if ov else own
        first_rev = basis_rev.date
        s = series[a]
        values = daily_values(s, first_rev, days)
        dropped = [
            (d, v) for d, v in s.views.items() if first_rev is None or d < first_rev
        ]
        d_article.extend([a] * len(days))
        d_date.extend(days)
        d_views.extend(values)
        fr_rows.append(
            {
                "article": a,
                "first_revision_date": first_rev,
                "first_revision_timestamp": basis_rev.timestamp,
                "page_exists": basis_rev.exists,
                "basis": "override" if ov else "own_page",
                "history_page": ov.history_page if ov else None,
                "own_page_first_revision_date": own.date,
                "override_reason": ov.reason if ov else None,
                "series_status": s.status,
                "series_start": s.start,
                "series_end": s.end,
                "days_with_views": len(s.views),
                "dropped_days_before_first_revision": len(dropped),
                "dropped_views_before_first_revision": sum(v for _, v in dropped),
                "views_total": sum(v for v in values if v is not None),
            }
        )

    daily = pa.table(
        {"article": d_article, "date": d_date, "views": d_views}, DAILY_SCHEMA
    )
    first_rev_table = pa.table(
        {f.name: [r[f.name] for r in fr_rows] for f in FIRST_REV_SCHEMA},
        FIRST_REV_SCHEMA,
    )
    agg = _aggregate_table(raw_wiki, merge_ranges=merge_ranges)
    _write(daily, Path(out_dir) / DAILY_FILE)
    _write(first_rev_table, Path(out_dir) / FIRST_REV_FILE)
    _write(agg, Path(out_dir) / AGGREGATE_FILE)

    report = _report(fr_rows, daily, agg, start, end, overrides)
    (Path(out_dir) / REPORT_FILE).write_text(
        json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def load_aggregate_merged(raw_wiki: Path) -> Series:
    """日本語版全体の、保存したすべての期間の応答をつないだ系列。"""
    store = wikimedia.RawStore(raw_wiki)
    recs = [r for r in store.records.values() if r.get("kind") == "aggregate"]
    if not recs:
        raise PageviewsDataError("日本語版全体の閲覧数が生データにない")
    return merge_series([_record_series(raw_wiki, r) for r in recs])


def _aggregate_table(raw_wiki: Path, *, merge_ranges: bool = False) -> pa.Table:
    store = wikimedia.RawStore(raw_wiki)
    recs = [r for r in store.records.values() if r.get("kind") == "aggregate"]
    if not recs:
        raise PageviewsDataError("日本語版全体の閲覧数が生データにない")
    if merge_ranges:
        s = load_aggregate_merged(raw_wiki)
    else:
        rec = sorted(recs, key=lambda r: r["condition"]["start"])[-1]
        cond = rec["condition"]
        s = parse_series(
            (raw_wiki / rec["path"]).read_bytes(),
            rec["status"],
            dt.date.fromisoformat(cond["start"]),
            dt.date.fromisoformat(cond["end"]),
        )
    days = calendar(s.start, s.end)
    # 全体の系列は、応答にない日が「閲覧0」ではなく「データなし」なので、0で埋めない。
    return pa.table(
        {"date": days, "views": [s.views.get(d) for d in days]}, AGGREGATE_SCHEMA
    )


def _iso(d: dt.date | None) -> str | None:
    return d.isoformat() if d else None


def _report(
    fr_rows: list[dict[str, Any]],
    daily: pa.Table,
    agg: pa.Table,
    start: dt.date,
    end: dt.date,
    overrides: dict[str, Override],
) -> dict[str, Any]:
    null_views = daily.column("views").null_count
    suspicious = [
        {
            "article": r["article"],
            "first_revision_date": _iso(r["first_revision_date"]),
            "dropped_days": r["dropped_days_before_first_revision"],
            "dropped_views": r["dropped_views_before_first_revision"],
            "views_total_kept": r["views_total"],
        }
        for r in fr_rows
        if r["first_revision_date"] is not None
        and r["first_revision_date"] >= PAGEVIEWS_FIRST_MONTH
        and r["dropped_views_before_first_revision"] > 0
    ]
    suspicious.sort(key=lambda r: (-r["dropped_views"], r["article"]))
    return {
        "articles": len(fr_rows),
        "period": [start.isoformat(), end.isoformat()],
        "daily_rows": daily.num_rows,
        "daily_null_rows": null_views,
        "daily_zero_rows": sum(1 for v in daily.column("views").to_pylist() if v == 0),
        "aggregate_rows": agg.num_rows,
        "aggregate_null_rows": agg.column("views").null_count,
        "missing_page": [r["article"] for r in fr_rows if not r["page_exists"]],
        "series_404": [r["article"] for r in fr_rows if r["series_status"] != 200],
        "overrides": {
            a: {
                "history_page": o.history_page,
                "first_revision_date": _iso(
                    next(r["first_revision_date"] for r in fr_rows if r["article"] == a)
                ),
            }
            for a, o in sorted(overrides.items())
            if any(r["article"] == a for r in fr_rows)
        },
        "views_before_first_revision": suspicious,
    }
