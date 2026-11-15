# 外部から書き出したデータ

`trends/` は、Google トレンドの画面から書き出した CSV である。55論点を3つの期間（2016-01〜2020-12、2020-01〜2024-12、2024-01〜2026-11-12）に分け、165件ある。地域は日本、カテゴリはすべて、検索の種類はウェブ検索で、検索語は「検索語句」として入れた。論点ごとの検索語は `config/topics.yaml` の `trends_term` にある。

書き出した日時、検索語、URL、ファイルのハッシュは `trends/export_log.csv` に、期間の区切りは `trends/windows.json` にある。ファイルは書き出したままで、加工していない。値は期間ごとの相対値（最大が100）で、同じ条件でも書き出すたびに少し変わる。つなぎ合わせの方法は `reports/trends_chain.md` に書いた。

`trends_recheck/` は、検証用の10論点を別の日（2026-11-15）に書き出し直したもので、30件ある。推計によるぶれの大きさを、元の書き出しとの比較で確かめるのに使う（`reports/validity.qmd`）。中身の形は `trends/` と同じで、期間の区切りも元と同じである。

3つめの期間は2回書き出した。1回目は期間の区切りを作り直したため、終わりが2026-11-15になり、元（2026-11-12）と条件が違った。この10件は比較に使わず、リポジトリにも入れていない。同じ日に、元と同じ期間で書き出し直した。`trends_recheck/export_log.csv` には、1回目の10件の記録も残っている。

取り直すときは、元の書き出しの期間の区切りをそのまま使う。

```
python -m kokkai_agenda.trends_export --validation-only --out-dir data/external/trends_recheck --windows-from data/external/trends
python -m kokkai_agenda.validity --data-dir data
```

`--windows-from` は、元のフォルダの `windows.json` を出力先に写す。出力先にすでに中身の違う `windows.json` があるときは、上書きせずに止まる。

データソース: Google トレンド（https://www.google.com/trends）
