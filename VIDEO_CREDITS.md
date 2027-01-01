# Video and frame credits

**[Capping machine in action](https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm)** by Work With Sounds / La Fonderie. Licensed under [Creative Commons Attribution 3.0 Unported](https://creativecommons.org/licenses/by/3.0/).

原映像の著作者は Work With Sounds / La Fonderie です。取得日は2027年1月1日（日本時間）。[原本のWebM](https://upload.wikimedia.org/wikipedia/commons/a/ae/Capping_machine_in_action.webm) は7,081,982バイトで、SHA-256 は `eb8fc5e99ef515dfbceef74e59d533b696a4d735607c32295519a567b9ab2088` です。

| 加工物 | 加工内容 |
|---|---|
| `bottle-line-counter-5kb.mp4` | 音声削除、縮小、原映像と推論結果の左右比較、検出枠・ID・信頼度・計測線・計数・性能表示の追加 |
| `bottle-line-counter-5kb-mobile.mp4` | 音声削除、1080×1920の縦配置、推論結果と原映像の上下比較 |
| `bottle-esp32p4-demo.mp4`（v0.1.0） | 5枚おきに抽出した画像を原映像の時間軸で表示。ESP Emulatorの2コア実行ログから検出枠、計測線、通過IDと時刻を合成、音声を削除 |
| `bottle-esp32p4-demo.mp4`（v0.2.0） | 104枚の映像に新しい2コアの計測結果、追跡ID、計数済みの色、旧版との速度比較を重ねて1080×1440に再構成。音声を削除 |
| `esp32p4-replay-v0.1.0.zip` と `esp32p4-replay-v0.2.0.zip` の画像部分 | 原映像から104枚を抽出。ROI切り抜き、縮小、余白付加後のRGBデータをフラッシュイメージに格納 |
| `bottle-esp32s3-demo.mp4`（v0.1.0） | 104枚の画像に2コア実行ログから検出枠・追跡ID・計測線・通過時刻と1コア、2コアの処理速度を表示。無音の1080×1440に再構成 |
| `docs/images/esp32s3.webp` | S3デモの7.00〜11.40秒を432×576、毎秒5枚のプレビューに加工 |
| `esp32s3-replay-v0.1.0.zip` の画像部分 | 104枚を抽出し、ROI切り抜き、縮小、余白付加後のRGBをフラッシュイメージに格納 |
| `bottle-dense4-vs-hl.mp4` | 同じ104枚にS3のDense4とHeuristic Learningの実行ログを重ね、上下に配置。S3とP4の平均仮想時間を追記し、音声を除いて1080×1920に再構成 |
| `docs/images/heuristic.webp` | 比較動画の7.0〜11.4秒を396×704、毎秒5枚のプレビューに加工 |
| `bottle-hl5k-esp32-v0.1.0.zip` | 原本、注釈、切り抜きと縮小を施したRGB入力104枚、比較動画を収録 |
| `docs/images/demo.jpg` | 左右比較動画の10.20秒を抽出・縮小 |
| `docs/images/crossing.jpg` | API出力の250、251、255フレームを切り抜き、時刻・中心・判定幅・本数・説明を追加 |
| 学習・評価用画像 | フレーム抽出、JPEG変換、枠と通過イベントの注釈を別途作成 |

6本のMP4はいずれも無音のH.264、25 FPS、517フレーム、20.68秒です。ファイル別のハッシュと利用条件はリポジトリの `data/manifest.json` にあります。

動画や切り抜きの再利用時は、作品名・著作者・出典URL・CC BY 3.0のリンクと加工した旨を表示してください。上記の素材と加工映像、切り抜きにはCC BY 3.0を適用します。原著作者が本プロジェクトを推奨していることを意味しません。
