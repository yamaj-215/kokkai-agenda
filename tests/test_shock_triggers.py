import csv
from datetime import date, timedelta

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from kokkai_agenda import shock_triggers as st

WEEK = date(2020, 3, 2)


def make_inputs(tmp_path):
    interim = tmp_path / "interim"
    interim.mkdir()
    shocks = [
        # (spec の主仕様か, 分析期間か, 論点, 週, z)
        (True, True, "a", WEEK, 9.0),
        (True, True, "b", WEEK, 20.0),
        (True, False, "a", date(2026, 10, 5), 99.0),
        (False, True, "a", date(2019, 1, 7), 50.0),
    ]
    pq.write_table(
        pa.table(
            {
                "is_main": [s[0] for s in shocks],
                "in_period": [s[1] for s in shocks],
                "topic_id": [s[2] for s in shocks],
                "week": [s[3] for s in shocks],
                "z": [s[4] for s in shocks],
                "baseline_weeks": [8] * len(shocks),
            }
        ),
        interim / "attention_shocks.parquet",
    )
    rows = []
    for k in range(-56, 7):
        d = WEEK + timedelta(days=k)
        # 甲は週の水曜に山がある。乙はずっと少ない。丙は記事ができる前で欠測。
        rows.append(("甲", d, 500 if k == 2 else 10))
        rows.append(("乙", d, 1))
        rows.append(("丙", d, None))
        rows.append(("丁", d, 7))
    pq.write_table(
        pa.table(
            {
                "article": [r[0] for r in rows],
                "date": [r[1] for r in rows],
                "views": pa.array([r[2] for r in rows], type=pa.int64()),
            }
        ),
        interim / "pageviews_daily.parquet",
    )
    topics = tmp_path / "topics.yaml"
    topics.write_text(
        yaml.safe_dump(
            [
                {
                    "id": "a",
                    "name": "論点A",
                    "status": "approved",
                    "wiki_articles": ["甲", "乙", "丙"],
                },
                {
                    "id": "b",
                    "name": "論点B",
                    "status": "approved",
                    "wiki_articles": ["丁"],
                },
            ],
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    return interim, topics


def test_only_main_in_period_shocks_sorted_by_z(tmp_path):
    interim, topics = make_inputs(tmp_path)
    rows = st.build_rows(interim, topics)
    assert [(r["rank"], r["topic_id"], r["z"]) for r in rows] == [
        (1, "b", "20.0"),
        (2, "a", "9.0"),
    ]


def test_hints_come_from_pageviews(tmp_path):
    interim, topics = make_inputs(tmp_path)
    a = st.build_rows(interim, topics)[1]
    assert a["week_start"] == "2020-03-02" and a["week_end"] == "2020-03-08"
    assert a["top_article"] == "甲"
    assert a["peak_date"] == "2020-03-04" and a["peak_views"] == 501
    # 甲 6日×10 + 500、乙 7日×1。欠測の丙は数えない。
    assert a["views_week"] == 567
    assert a["views_baseline_median"] == "77"
    assert a["top_article_share"] == "0.99"
    assert "pages=%E7%94%B2|%E4%B9%99|%E4%B8%99" in a["pageviews_url"]
    # 人が書き入れる欄は空で出す。
    assert a["category"] == "" and a["evidence_url"] == ""


def test_main_does_not_overwrite_and_check_reports(tmp_path, capsys):
    interim, topics = make_inputs(tmp_path)
    out = tmp_path / "annotation" / "t.csv"
    args = ["--interim-dir", str(interim), "--topics", str(topics), "--out", str(out)]
    assert st.main(args) == 0
    first = out.read_bytes()
    assert st.main(args) == 2
    assert out.read_bytes() == first

    assert st.main([*args, "--check"]) == 1
    with out.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    rows[0].update(
        category="災害・事故",
        evidence_url="https://example.org/x",
        classified_on="2026-11-12",
    )
    rows[1].update(category="不明", classified_on="2026-11-12")
    st.write_csv(rows, out)
    assert st.main([*args, "--check"]) == 0
    rows[1].update(category="その他")
    st.write_csv(rows, out)
    assert st.main([*args, "--check"]) == 1
    assert "6分類のどれでもない" in capsys.readouterr().out
