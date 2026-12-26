# kokkai-agenda

政策の論点に社会の注目が急に集まったとき、国会でその論点に触れる発言は増えるのか。52の論点について、2016-01-04の週から2026-08-24の週までの556週を、Wikipedia 日本語版の閲覧数（注目）と国会会議録の発言（国会での言及）で調べた。

![主分析の係数と95%区間](reports/main/main_coefs.png)

- 段階B（注目ショックのあと言及が増えるか）: 増えた。ショックのあと1〜4週の言及は、ショックのなかった論点より発言1,000件あたり1.16件多い（95%信頼区間 0.22〜2.11）。ただし出来事・報道・注目をまとめた効果で、注目だけの効果ではない。Google Trends でショックを定義した版では0.75（−0.54〜2.17）で、区間がゼロを含む。
- 段階A（注目が国会より先に動くか）: 事前に決めた規則を満たさなかった。相互相関で注目が先行した論点は52論点中22で、基準の27に届かない。
- 段階C（政治の外がきっかけのショックでも増えるか）: 該当するショックは12件しかなく、判断できない。

定義、数字の出どころ、確かめていないことは [reports/report.md](reports/report.md) に書いた。

## 出典と利用条件

国会会議録は、国立国会図書館の国会会議録検索システムの検索用 API から取った。

出典：国会会議録検索システム（国立国会図書館）（https://kokkai.ndl.go.jp/ ）、PDL1.0（https://www.digital.go.jp/resources/open_data/public_data_license_v1.0 ）（2026年11月から利用）。このリポジトリの指標と図表は、筆者が会議録を加工して作成した。

発言の著作権は、国立国会図書館職員の発言を除き、発言者にある。そのためリポジトリには会議録の本文を置いていない。置いているのは集計値、発言ID、原文へのリンクである。ダッシュボードには、直近90日分に限り、1発言120字までの抜粋を載せる。

Wikipedia の閲覧数は、Wikimedia の [Pageviews API](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/) から取った。

Google トレンドの値は、画面から書き出した CSV を `data/external/trends/` に置いている。書き出しの条件は `data/external/README.md` にある。データソース: Google トレンド（https://www.google.com/trends）。

コード（`src/`、`tests/`、`Makefile`）は MIT ライセンスで公開する。条文は [LICENSE](LICENSE) にある。データと、データから作った表や図は MIT の対象に含めない。会議録から作ったものは PDL1.0、Wikipedia の閲覧数は Wikimedia の利用条件、Google トレンドの CSV は Google の利用規約に従う。

## 環境の作り方

Python 3.12 と [uv](https://docs.astral.sh/uv/) を使う。

```
python -m uv sync
```

環境変数 `KA_USER_AGENT` は、API にアクセスするときだけ要る。Wikimedia の User-Agent の方針に従って、ツールの名前と連絡先を入れる。固定パネルからの再現では使わない。

## 固定パネルからの再現

`data/frozen/` のパネル（論点×週と論点×日の集計値）だけから、RQ1、主分析、頑健性、事例、分析の報告を作り直せる。リポジトリのルートで次の順に実行する。所要時間は、2026-11-16に一時フォルダへ clone して測った値である。

1. RQ1（注目と国会のどちらが先か）。約11秒。

   ```
   python -m uv run python -m kokkai_agenda.rq1
   ```

2. 主分析（イベントスタディ）。約45秒。

   ```
   python -m uv run python -m kokkai_agenda.eventstudy
   ```

3. 頑健性（74仕様と偽の論点・偽の時点）。報告にある計算時間の合計は約21分（1,258秒）である。

   ```
   python -m uv run python -m kokkai_agenda.robustness
   ```

4. 事例（合成コントロール）。約6秒。

   ```
   python -m uv run python -m kokkai_agenda.cases
   ```

5. 分析の報告。5つの報告の出力から `reports/report.md` を書く。報告は74仕様の出力を前提にしており、clone しただけの環境で手順3を動かしたあとは、仕様が足りずに止まる（理由は下に書く）。先に、コミットしてある頑健性の出力に戻す。

   ```
   git checkout -- reports/robustness
   python -m uv run python -m kokkai_agenda.report
   ```

出力は `reports/` に上書きされる。乱数の種は固定してあり、計算時間を記録した `runtime.json` を除いて、同じパネルからは同じ結果になる。

測定の妥当性の報告（`python -m kokkai_agenda.validity`）は、このやり方では作り直せない。発言の本文と、ラベル標本の鍵の表（`data/interim/` にあり、Git の管理外）が要る。ラベルの記録そのもの（`annotation/`）は入っているが、標本の層や抽出確率は鍵の表にしかない。

頑健性（手順3）は、clone しただけで最後まで動く。ただし、74仕様のうち4仕様（埋め込みによる測定、初版の日を使う定義、Trends でショックを定義した版の2つ）は、Git 管理外の表（`data/interim/` の `embedding_matches.parquet`、`embedding_thresholds.parquet`、`speeches.parquet`、`pageviews_daily.parquet`、`pageviews_aggregate_daily.parquet`、`trends_shocks.parquet`）を読むため、推定されずに飛ばされる。作り直した出力は70仕様になり、コミットしてある74仕様の出力とは次のファイルが一致しない（2026-11-16に clone で確かめた）。

- `reports/robustness/specs.csv`、`coefs.csv`、`summary.json`（仕様の数と、それに依存する集計）
- `reports/robustness/spec_curve.png`、`spec_other_units.png`（仕様の数が違う）
- `reports/robustness/runtime.json`（計算時間）

飛ばされた仕様は `summary.json` の `info.not_run` に載る。偽の論点・偽の時点（`placebo.csv`、`placebo.png`）は、コミットしてあるものと一致する。74仕様の出力を作り直すには、生データの取り直しと前処理（次の節）が要る。

## 生データからの取り直し

生データは `data/raw`、前処理後の表は `data/interim` に置かれる。どちらも Git の管理外で、リポジトリには入っていない。

会議録の取得には時間がかかる。リクエストは直列で、会議録は応答を受け取り終えてから3秒以上、Wikimedia は1秒以上あける。2026-11-11の初回の取得（2016年以降の全期間）は、約3.6時間（12,968秒）だった。同じコマンドで途中から続けられ、取得済みのものは取り直さない。このコマンドは同時に2つ動かさない。

1. 過去分の一括取得。

   ```
   python -m uv run python -m kokkai_agenda.backfill
   ```

2. 前処理。発言の表が約50秒、初版の日の取得が約3分、閲覧数の表が約2秒である。

   ```
   python -m uv run python -m kokkai_agenda.preprocess speeches
   python -m uv run python -m kokkai_agenda.preprocess first-revisions
   python -m uv run python -m kokkai_agenda.preprocess pageviews
   ```

3. 指標。国会側の指標が約1分（73秒）である。注目とショックの表の所要時間は測っていない。

   ```
   python -m uv run python -m kokkai_agenda.diet_index index
   python -m uv run python -m kokkai_agenda.attention build
   ```

4. パネル。`data/frozen/` に書く。同じ名前のファイルがあって中身が違うときは、上書きせずに止まる。所要時間は測っていない。

   ```
   python -m uv run python -m kokkai_agenda.panel build
   ```

この手順は、実際の API では通して動かし直していない。各コマンドの引数が合っていること（`--help`）だけを確かめた。各表の形式は [docs/data_format.md](docs/data_format.md) にある。

## ダッシュボードと毎日の更新

論点ごとに注目と国会での言及を並べて見る静的サイトを作る。効果の推定値は載せない。https://yamaj-215.github.io/kokkai-agenda/ で公開している。毎日の更新のたびに作り直して送る。

```
python -m uv run python -m kokkai_agenda.site
python -m uv run python -m kokkai_agenda.daily
```

前者は `site/` を書き出す。作り方は [docs/site.md](docs/site.md) にある。後者は毎日の更新で、取得、前処理、指標、サイトを順に回し、異常があればその段階で止まる。手順と異常の扱いは [docs/operations.md](docs/operations.md) にある。実際の API では2026-11-16から動かしている。2026-12-18には記事の改名を見つけて止まり、確かめてから続きを動かした。
