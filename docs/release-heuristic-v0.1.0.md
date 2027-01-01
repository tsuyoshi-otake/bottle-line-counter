## 整数演算だけでボトルを検出・追跡・計数

**再現時のログ設定**　ZIPを使う際は、リプレイの前に `export RUST_LOG=warn` を実行してください。ESP Emulator 1.7.0の既定の情報ログでは、終了文字列がもう一度引用され、ZIP内の集計スクリプトが二重終了と判定する場合があります。[最新の再現手順](https://github.com/tsuyoshi-otake/bottle-line-counter/tree/main/firmware/heuristic/)にこの設定を追記しました。配布イメージ・計測結果に変更はありません。

[比較動画（20.68秒）](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/heuristic-v0.1.0/bottle-dense4-vs-hl.mp4) · [実行用ZIP](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/heuristic-v0.1.0/bottle-hl5k-esp32-v0.1.0.zip) · [単一Cファイル](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/heuristic-v0.1.0/bottle-hl5k.c) · [実行手順と測定記録](https://github.com/tsuyoshi-otake/bottle-line-counter/tree/heuristic-v0.1.0/firmware/heuristic)

ESP Emulator 1.7.0で、製造ラインの同じ104枚を2コアで処理しました。表の数値は画像マッピングから計数・解放までの1枚あたりの平均仮想時間です。

| 対象 | Dense4 | Heuristic Learning | 高速化倍率 |
|---|---:|---:|---:|
| ESP32-S3 | 65.978 ms | 0.2574 ms | 256.3倍 |
| ESP32-P4 | 39.504 ms | 0.1539 ms | 256.7倍 |

両方式とも通過4件を重複・漏れなく計数しました。撮影・画像整形・ログ出力は計測外で、実機の性能は未確認です。固定カメラと赤いキャップに特化しており、白黒に加工したPC試験では新方式が4本とも見逃しました。別のラインに対する精度は未検証です。

計測した分割版は学習済みデータと検出・追跡・計数・2コア制御を含めS3で1,460 B、P4で1,540 B。SDKや作業メモリは別途必要です。添付の単一Cソースは4,596 Bです。

**復元したフラッシュイメージはエミュレーター専用です。実機には書き込まないでください。** ZIPには原映像、正解、学習スクリプト、ログ、両方式の実行用データとライセンスを収録。添付3ファイルの照合には `SHA256SUMS` を使用してください。

独自コードと学習規則はMIT。映像は [Capping machine in action](https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm) by Work With Sounds / La Fonderie（[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)）。音声を除き、縮小し、検出枠・ID・計数・計測結果を重ねて上下に配置しました。
