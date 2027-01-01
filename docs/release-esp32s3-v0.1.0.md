4,422バイトのDense4モデルをESP32-S3へ移植しました。実写の製造ラインから取り出した104枚を入力し、ボトルの検出、IDによる追跡、計測線の通過判定まで実行します。

[デモ動画を開く（MP4・20.68秒）](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/esp32s3-v0.1.0/bottle-esp32s3-demo.mp4) · [ソースと再測定手順](https://github.com/tsuyoshi-otake/bottle-line-counter/tree/esp32s3-v0.1.0/firmware/esp32s3) · [計測ログ](https://github.com/tsuyoshi-otake/bottle-line-counter/tree/esp32s3-v0.1.0/firmware/esp32s3/evidence)

| ESP Emulator v1.7.0の仮想時間 | 1コア | 2コア | 2コアの平均処理時間 |
|---|---:|---:|---:|
| ESP32-S3 v0.1.0 | 7.63 FPS | **15.16 FPS** | 65.98 ms |
| ESP32-P4 v0.2.0 | 12.76 FPS | **25.31 FPS** | 39.50 ms |

どちらも読み込みから計数までを測定しました。S3は240 MHz、PSRAM 8 MiB、P4は400 MHz、PSRAM 32 MiBの設定です。全441件の検出候補、追跡ID、4件の通過時刻がログの精度で一致し、各試行で重複・漏れ・余分な計数は0件でした。

### ビルド済みイメージを試す

[ESP Emulator v1.7.0](https://github.com/tsuyoshi-otake/bottle-line-counter/tree/esp32s3-v0.1.0/firmware/esp32s3#準備) の `esp-emu` をPATHに入れてLinuxの空ディレクトリで実行します。

```bash
set -e
base=https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/esp32s3-v0.1.0
curl -fL "$base/esp32s3-replay-v0.1.0.zip" -o esp32s3-replay-v0.1.0.zip
echo '467228dfebac9d84b83d2de80de8e78752665654947454c1bef5b4447abd2947  esp32s3-replay-v0.1.0.zip' | sha256sum -c -
unzip -q esp32s3-replay-v0.1.0.zip -d s3-replay
(cd s3-replay && sha256sum -c SHA256SUMS)
esp-emu --chip esp32s3 --firmware s3-replay/replay-2.bin --psram-size 8M \
  --timeout 3600s --exit-on S3_RUN_FINISHED --fail-text 'Rebooting...'
```

`RESULT frames=104 core0_groups=1352 core1_groups=1352 count=4` と `S3_RUN_FINISHED` を確認してください。イメージは録画を埋め込んだエミュレーター専用です。実機に書き込まないでください。

実機の速度やカメラ入力は未検証です。動画は学習にも使った映像から毎秒5枚を抽出し、実行結果を元の時間軸に合わせています。評価対象は同じ4本で、別ラインへの精度は未確認です。

コードとモデルはMITです。映像は [Capping machine in action](https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm)（Work With Sounds / La Fonderie、[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)）を抽出・縮小し、追跡結果と処理速度を重ねました。画像、SDKなどの権利表示は添付文書とZIPに収録しています。
