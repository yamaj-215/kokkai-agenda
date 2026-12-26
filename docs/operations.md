# 毎日の更新の運用

毎朝 `python -m kokkai_agenda.daily`（または `make daily`）を1回動かす。新しいデータを取り、前処理と指標を作り直し、`site/` を書き直す。異常を見つけたらその段階で止まり、`site/` は前の日のまま残る。設定は `config/daily.yaml` にある。

実際のAPIでは、2026-11-16と2026-11-17に1回ずつ通して動かし、どちらも成功した。警告とエラーはなく、再試行もなかった。かかった時間は約23分（1,375秒と1,380秒）で、そのうち約17分は会議録の取得である。会議の一覧は毎回、直近90日を含む期間を取り直すので、2日目も時間は変わらない（会議録へのアクセスは322〜323回、Wikimedia へは168回）。2026-12-18には、記事の改名（「生成的人工知能」から「生成AI」）を `redirect_changed` で見つけて止まった。どちらの記事名も論点に入っていることを確かめ、`--accept redirect_changed` で続きを動かした。ほかの異常で止まる場合の動きは、作り物の応答（`tests/test_daily.py`）でしか確かめていない。

## 段階

段階は次の順に進む。1つが失敗するか、error の異常を見つけたら、あとの段階には進まない。

| 段階 | すること |
|---|---|
| `wikimedia` | 記事の状態（存在・転送・曖昧さ回避）、初版の日（論点に足された記事名だけ）、日本語版全体と記事ごとの閲覧数（前回の最新日の翌日から、取得できる最新日まで） |
| `kokkai` | 会議の一覧を取り直す。全文が足りない日の全文と、その月のキーワード検索を取る |
| `speeches` | 発言の表（`preprocess_speech.build_speeches`） |
| `pageviews` | 閲覧数の表（`preprocess_wiki.build_pageviews`。期間の違う応答をつなぐ） |
| `diet_index` | 国会側の指標（`diet_index.build_index`） |
| `attention` | 注目の指標とショック（`attention.build`） |
| `site` | `site.new/` に書いてから `site/` と入れ替える |
| `publish` | `site/` を GitHub Pages 用のブランチ（`gh-pages`）に送る。`config/daily.yaml` の `publish.enabled` が false なら何もしない |

取得は既存のクライアントを使う。会議録は応答を受け取り終えてから3秒以上、Wikimedia は1秒以上あけ、直列で送る。再試行の回数と間隔も既存のままである。User-Agent は環境変数 `KA_USER_AGENT` から読み、未設定なら何も送らずに止まる。同時に2つ動かさないよう、実行中は `data/ops/daily.lock` を置く。

固定パネル（`data/frozen/`）、`reports/`、`config/` には書き込まない。レポートの数値は固定パネルから作るので、毎日の更新では変わらない。

## 取り直す期間

会議録は掲載が遅れる。全文の掲載まで本会議で1〜2か月、委員会で3〜5週間かかり（`docs/api_notes.md` 8節）、本会議が開催の78日後に載った例もある。そこで、昨日から数えて90日（`kokkai.refetch_days`）を含む月の初めから昨日までの会議の一覧を、毎日取り直す。月の初めからにするのは、生データの一覧が月ごとのディレクトリなので、月ごとに丸ごと置き換えられるようにするためである。

一覧を前の取得と比べ、新しく載った会議か、発言数が変わった会議の日だけ、全文を日ごとに取る。その日のある月について、キーワード検索を取り直す。キーワード検索は語の数（153語）だけリクエストが要るので、全文を取った日のない月は取らない。

閲覧数は記事名ごとに、保存済みの最後の日の翌日から取る。取得できる最新日は、日本語版全体の応答の最後の日とする。

## 生データの置き場所

新しく取った応答は、まず `data/raw/kokkai_daily/{実行日}/` と `data/raw/wikimedia_daily/{実行日}/` に置く。異常がなければ `data/raw/kokkai/`、`data/raw/wikimedia/` へ移し、仮置き場を消す。異常で止まったときは仮置き場に残り、前処理が読む生データは前の日のままである。

会議録の一覧とキーワード検索は、同じ月に収まる古いディレクトリを `data/raw/kokkai_replaced/{実行日}/` へ移してから、新しいものを入れる。全文は日ごとのディレクトリ（`meeting/2026-11-03_2026-11-03` など）で、同じ名前のものだけを置き換える。過去分の一括取得の、複数の月にまたがるディレクトリ（検索の年ごとの結果）は動かさない。

閲覧数は、記事名ごとに期間の違う応答が並ぶ。前処理（`python -m kokkai_agenda.preprocess pageviews`）はそれらをつないで表を作る。つなぎ方は `docs/data_format.md` の閲覧数の表の節にある。

記事ごとの閲覧数は、全体より遅れて載ることがある。新しく取った日のうち、追跡している記事名（初版の日を過ぎているもの）の半分以上（`checks.articles_not_posted.min_missing_share`）が応答にない日は、まだ載っていない日とみなす。その日とそれ以降は取り込まず、前日までを取り直して使い、次の実行でその日から取り直す。載っていない日を閲覧0として取り込まないためである。この扱いをしたことは `articles_not_posted`（warning）として記録に残る。

## 異常の条件

level が error の条件は止まり、warning は記録して進む。閾値と根拠は `config/daily.yaml` に1行ずつ書いた。

| 条件 | 扱い | 内容 |
|---|---|---|
| `api_unavailable` | error | 再試行を使い切った（会議録の混雑19001・5xx・タイムアウト、Wikimedia の429・5xx・タイムアウト） |
| `request_rejected` | error | 入力誤り（400など）。再試行しない |
| `unexpected_response` | error | 応答の形が違う。件数の項目がない、配列の件数が合わない、取得の途中で総件数が変わった、`items` がない |
| `article_missing` | error | 記事が存在しない |
| `article_renamed` | error | 現在の記事名とした先頭の記事名が転送になった |
| `redirect_changed` | error | 転送先が前回と変わった、または転送先が論点の一覧にない |
| `disambiguation` | warning | 曖昧さ回避ページになった |
| `article_zero_views` | error | 直前28日の中央値が20以上の記事で、新しい日がすべて0 |
| `aggregate_views` | warning / error | 日本語版全体が直前28日の中央値の0.8倍未満か1.4倍超で warning、0.5倍未満か2倍超で error |
| `articles_not_posted` | warning | 追跡している記事名の半分以上が応答にない日がある。その日以降は取り込まず、次の実行で取り直す |
| `meeting_speech_count` | warning | 新しく載った会議の発言数が1未満か1,000超 |
| `kokkai_records_decreased` | warning / error | 取った月の会議か発言の数が減った。減った割合が5%を超えたら error |
| `wikimedia_stale` | warning / error | 閲覧数の最新日が UTC の今日から3日以上遅れたら warning、5日以上で error |
| `kokkai_stale` | warning | 会議の一覧の最新の開催日が60日より前 |
| `stage_failed` | error | 前処理・指標・サイト・送る段階が例外で止まった |

根拠が弱い閾値は、`articles_not_posted` の半分、`aggregate_views` の error の幅、`kokkai_records_decreased` の5%、`wikimedia_stale` の日数、`kokkai_stale` の60日である。`article_zero_views` と `aggregate_views` の warning の幅は、2016〜2026-10の実データの分布から決めた。

## 記録の読み方

実行ごとに `data/ops/runs/{開始時刻}.json` を1つ書く（`data/ops/` は Git の管理外）。段階が進むたびに書き直すので、途中で落ちても、そこまでの記録が残る。主な項目は次のとおり。

- `status`: `success`、`stopped`（error の異常で止まった）、`failed`（例外で止まった）、`not_started`（User-Agent がない、ほかの実行が動いている）。
- `stages`: 段階ごとの `status`（`done`、`done_earlier`、`stopped`、`failed`、`not_run`）、開始と終了の時刻、秒数、結果の件数。例外で止まった段階には `condition`（条件名）と `error` が入る。
- `anomalies`: 条件名、level、段階、内容。`--accept` で進めたものは `accepted` が true になる。
- `latest`: 閲覧数の最新日（UTC）と、会議の一覧の最新の開催日。
- `requests`: 会議録と Wikimedia に送った回数と再試行の回数。

段階の結果には、`wikimedia` は新しく取った日数・更新した記事名の数・全体の閲覧数の比、`kokkai` は取り直した期間・新しく載った会議の数・全文を取った日・キーワードを取り直した月・減った件数が入る。進み具合は `data/ops/state/{実行日}.json` に、文字の記録は `data/ops/daily.log` にある。

終了コードは、成功が0、止まったときが1、始められなかったときが2である。

## 止め方と再開の仕方

実行中に止めるときは、Ctrl+C で止める。ロックは消える。プロセスが強制終了されたときは `data/ops/daily.lock` が残るので、動いていないことを確かめてから消す。

同じ日にもう一度動かすと、終わった段階を飛ばして続きから進む。取得の途中で止まったときは、仮置き場の取り終えたディレクトリを使い、取り終えていないディレクトリだけを取り直す。日付を指定するときは `--as-of 2026-11-16` とする。

error で止まったときは、記録の `anomalies` を見て原因を確かめる。

- 記事の改名・削除・転送: `config/topics.yaml` の記事名を人が直す。直したら、変更をコミットしてから再実行する。毎日の更新は `config/` を書き換えない。
- APIの停止: 時間をおいて再実行する。
- 件数の減少や閲覧数の急変: 原因を確かめ、取り込んでよいと判断したら `--accept 条件名` をつけて再実行する。その回だけ warning として進み、記録には `accepted` が残る。

```
python -m kokkai_agenda.daily --accept aggregate_views
```

日をまたいで止まったままのときは、新しい日の実行が前回の最新日から取り直すので、取りこぼしは出ない。古い日の仮置き場（`data/raw/*_daily/{日付}/`）は残るので、確かめたあとで消してよい。

## サイトの公開（GitHub Pages）

`python -m kokkai_agenda.publish` が、`site/` の中身を履歴のない1つのコミットにして、リモートの `gh-pages` ブランチを強制的に置き換える。ブランチには常に最新の1コミットしか残らない。サイトには直近90日の発言の抜粋が入るので、古い抜粋をブランチの履歴に残さないためである。ただし、置き換えた古いコミットは、GitHub 側でしばらく取り出せることがある。

コミットの作者は、このリポジトリの `user.name` と `user.email` から取る。`user.email` が GitHub の非公開用アドレス（`@users.noreply.github.com`）でなければ、送らずに止める。

始めるときの手順は次のとおり。

1. リポジトリを公開にする。無料のプランでは、非公開のリポジトリで Pages を使えない。
2. `python -m kokkai_agenda.publish` を1回動かし、`gh-pages` ブランチを作る。送らずに確かめるときは `--dry-run` をつける。
3. GitHub の Settings → Pages で、Source を「Deploy from a branch」、ブランチを `gh-pages` の `/ (root)` にする。
4. `config/daily.yaml` の `publish.enabled` を true にする。以後は毎日の更新の最後に送られる。

送るのに失敗したときは、`publish` の段階が `stage_failed` で止まる。`site/` はその日の内容に書き換わっているので、原因を直してから同じ日にもう一度動かすと、送るところだけをやり直す。

## 毎朝動かす設定の例（Windows のタスク スケジューラ）

2026-12-18に登録した。2026-12-23の朝は自動で始まり、最後まで通った。始まってすぐに止められた日もあり、原因は確かめていない。下は登録の例で、リポジトリの場所と連絡先は書き換える。`KA_USER_AGENT` は、タスクを動かすユーザーの環境変数に入れておく。

```
setx KA_USER_AGENT "kokkai-agenda/0.1 (連絡先のURLかメールアドレス)"
schtasks /Create /TN "kokkai-agenda daily" /SC DAILY /ST 07:00 /TR "cmd /c cd /d \"C:\path\to\kokkai-agenda\" && python -m uv run python -X utf8 -m kokkai_agenda.daily >> data\ops\task.log 2>&1"
```

仮想環境（`.venv`）を有効にした端末で手で動かすときは、`python -m uv` が使えないので、`python -X utf8 -m kokkai_agenda.daily` とする。タスク スケジューラは仮想環境を有効にせずに動くので、上の登録のコマンドのままでよい。

確かめるときは `schtasks /Run /TN "kokkai-agenda daily"`、外すときは `schtasks /Delete /TN "kokkai-agenda daily"` とする。

このコマンドで作ったタスクは、7時にパソコンが動いていないとその日は始まらず、電池で動いているときも始まらない。あとから始め、電池でも動かすには、PowerShell で次の設定を足す。

```
$s = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 3)
Set-ScheduledTask -TaskName "kokkai-agenda daily" -Settings $s
```

7時は、日本時間で前日（UTC）の閲覧数がそろっている見込みの時刻として選んだ。そろう時刻は確かめていない。

## 報告の約束

毎日の更新の結果を人に伝えるとき（ダッシュボードの文言、記録の要約、Issue）は、数値と出典だけを書く。「何月何日に、論点の閲覧数が直前8週の中央値から z = 4.1 離れた（Wikimedia Pageviews API）」のように書き、出来事の評価や原因の推測（「〜の報道で関心が高まった」）は書かない。ショックのきっかけの分類は、`docs/design.md` 4章の手順で別に行う。
