# Bottle Line Counter

製造ラインの透明なボトルを1本ずつ検出し、IDを付けて追跡します。ボトルの中心が計測線を右から左へ通過すると、対応するIDを1回だけ数えます。モデルと映像を用意すれば、GPUもインターネット接続も不要です。

**[Heuristic Learning版](firmware/heuristic/)を追加しました。** 固定カメラで赤いキャップと透明なボトルの口を見分ける規則を学習し、整数演算だけで検出・追跡・計数します。従来の4,422バイトのCNN（Dense4）も引き続き利用できます。

[比較動画を見る](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/heuristic-v0.1.0/bottle-dense4-vs-hl.mp4) · [単一Cファイル 4,596 B](firmware/heuristic/bottle-hl5k.c) · [実行用ZIP](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/heuristic-v0.1.0/bottle-hl5k-esp32-v0.1.0.zip) · [学習方法・測定条件・再現手順](firmware/heuristic/) · [リリース](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/tag/heuristic-v0.1.0)

[実行用ZIPの再現手順](firmware/heuristic/)を使う場合は、実行前に `export RUST_LOG=warn` を設定してください。v0.1.0のログ照合に必要です。

## ESP32で2つの方式を比較する

EspressifのESP Emulator v1.7.0で、同じ実写104枚を2コアで処理しました。画像のマッピングから検出・追跡・計数、マッピング解放までの**1枚あたりの平均仮想処理時間**です。撮影、動画復号、切り出し、縮小、描画、ログ出力は含みません。実機の速度は未測定です。

| エミュレーター | Dense4 | Heuristic Learning | 処理時間の比 | 計数結果 |
|---|---:|---:|---:|---:|
| ESP32-S3・240 MHz | 65.978 ms | **0.2574 ms** | 256.3倍 | 両方式とも4/4本 |
| ESP32-P4・400 MHz | 39.504 ms | **0.1539 ms** | 256.7倍 | 両方式とも4/4本 |

[![同一のS3実行映像を比較。上がDense4、下が整数演算のHeuristic Learning。計測線を通過した2本目を両方式が加算する](docs/images/heuristic.webp)](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/heuristic-v0.1.0/bottle-dense4-vs-hl.mp4)

[比較動画の全編（縦型MP4・20.68秒）](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/heuristic-v0.1.0/bottle-dense4-vs-hl.mp4) · [1,664件の計測値](firmware/heuristic/evidence/timing.csv) · [精度の内訳](firmware/heuristic/evidence/accuracy.json) · [テストと再集計](https://github.com/tsuyoshi-otake/bottle-line-counter/actions/workflows/heuristic.yml)

上段がDense4、下段がHeuristic Learningです。同じ映像を毎秒5枚ずつ処理したため、両方式で2本目の計数が確定するのは同じ10.20秒です。映像は [Capping machine in action](https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm)（Work With Sounds / La Fonderie、[CC BY 3.0](VIDEO_CREDITS.md)）に測定結果を重ね、縮小・抜粋しました。

### 何を学習したか

[Heuristic Learningの記事](https://trinkle23897.github.io/beating-neural-nets/)を参考に、画面右の透明なボトルの口は **6,144組の候補から学習した16組の画素の明暗差** で判定します。画面左は装着後の赤いキャップを探します。この2つを別コアで処理し、検出枠を統合してIDを付けます。中心が元映像のx=652.8 pxを越えて左側の判定域まで進んだとき、1本を加算します。

- [判定表](firmware/heuristic/rules.h) は96 B。実測した分割版の機械語・定数・2コア制御は [S3で1,460 B](firmware/heuristic/evidence/s3/size.json)、[P4で1,540 B](firmware/heuristic/evidence/p4/size.json)。SDK、OS、画像入出力と作業RAMは別です。Dense4の4,422 Bは配布モデル単体です。
- [単一のCソース](firmware/heuristic/bottle-hl5k.c) はコメントと判定表込みで4,596 B。両機種向けにコンパイル済みです。解析と計測の詳細は [実験レポート](firmware/heuristic/) にあります。

### この結果を適用できる範囲

実写は同一ラインの録画1本です。4件の通過はいずれも一対一に一致し、重複と見逃しは0件でした。学習・検証区間を含む注釈16枚・44枠で、ID付き検出枠のF1はDense4が0.916、新方式が0.966。規則選択に使わなかった後半7枚・9枠に限ると0.714と0.824です。後半の通過は1本で、前半と同じ個体が映ります。

**キャップの色やカメラ位置が変わる設備では再検証が必要です。** 同じ映像を白黒に加工したPC試験ではDense4が4本、新方式が0本でした。縮小画像を下に16 pxずらすと両方式が4本すべてを見逃しました。[加工試験の結果](firmware/heuristic/evidence/host-checks/stress.json)

## Dense4のデモと使い方

以下は4,422バイトのCNNで動く従来版です。PC用ダッシュボードもこちらを使用します。

[スマホで縦動画を見る](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/v0.3.0/bottle-line-counter-5kb-mobile.mp4) · [原映像との比較動画](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/v0.3.0/bottle-line-counter-5kb.mp4) · [学習済みモデル](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/tag/v0.3.0)

[ESP32-S3版](firmware/esp32s3/) · [S3の実行動画](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/esp32s3-v0.1.0/bottle-esp32s3-demo.mp4) · [ESP32-P4版](firmware/esp32p4/) · [P4の実行動画](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/esp32p4-v0.2.0/bottle-esp32p4-demo.mp4)

[![左が工場の原映像、右がAIによる追跡結果。10.20秒で累計2本](docs/images/demo.jpg)](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/v0.3.0/bottle-line-counter-5kb.mp4)

原映像は [Capping machine in action](https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm) — Work With Sounds / La Fonderie、[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。音声を除き、比較画面と計測情報を追加しました。

> **評価の範囲**　この20.68秒の映像では正解の通過4件と推定4件がすべて一致しました。同じ録画の一部を学習と校正に使った、固定カメラ向けの適応デモです。他工場の静止画8枚では正解90枠のうち検出できたものは0枠でした。実ラインでの99%精度は未確認です。

## Dense4のPC版はどこで1本と数えるのか

下の3コマは、**同じボトル（ID 12）** を追った実際の処理済み映像です。枠の中の白い四角は判定に使う中心点、黄色が計測線、左右の細い白線が判定を保留する範囲です。ボトルの先端や枠の端が線に触れても、まだ加算しません。

![左は10.00秒の通過前。中央は10.04秒で中心が線を越えた直後。右は10.20秒で中心が保留範囲を抜けて2本目が確定](docs/images/crossing.jpg)

[原映像](https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm) © Work With Sounds / La Fonderie、[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。デモの第250・251・255フレームを切り抜き、[ログの実測座標](docs/images/crossing.json) から中心・境界・時刻・本数を追記しました。

| 動画時刻 | 枠の中心 x | 判定 | 累計 |
|---|---:|---|---:|
| 10.00秒 | 676.72 px | 計測線の右側でID 12を確認。通過を待つ | 1本 |
| 10.04秒 | 647.78 px | 中心が線を越えた直後。まだ白線の間なので保留 | 1本 |
| 10.20秒 | 618.97 px | 左の白線を越えて確定。枠が青から緑に変わる | **2本** |

原映像は1920×1080。計測線は左端から34%の **x = 652.80 px**、高さは **y = 270〜972 px** です。短辺の0.8%に当たる8.64 pxを両側に設け、中心を右側の661.44 px以上で観測したあと、左側の644.16 px以下で観測すると確定します。この幅をヒステリシスと呼びます。境界での停止や検出枠の小さな揺れによる誤計数を抑えます。

[通過ログ](docs/events.csv) の `timestamp` は、前後の中心座標から補間した通過時刻です。ID 12では **10.033秒** です。`confirmed_at` は累計を更新した **10.20秒** です。計測線の延長上での交差、逆方向の通過、開始時点で線上にあるだけのボトルは加算しません。

### 映像から通過イベントまで

1. **検出**　[対象範囲の設定](configs/v3/capping_primary.json) に沿って画面を切り出し、縦横比を保って512×192に収めます。[Dense4](src/detection/tiny5k.py) が64×24の格子で中心の確からしさ、中心のずれ、幅、高さを推定します。局所的なピークから枠を復元し、重なる候補を絞ります。
2. **追跡**　[MotionTracker](src/tracking/motion.py) が速度から予測した中心、枠の重なり、大きさを比べてIDを対応付けます。約0.35以上で新規追跡を始め、2回の検出で確定します。0.10以上で開始閾値に届かない候補は、既存の確定IDを見失ったときの再対応にだけ使います。
3. **計数**　[LineCounter](src/counting/line_counter.py) が実際に観測した確定IDごとに、計測線のどちら側にいるかを記録します。予測位置だけでは加算しません。計数済みの個体は再加算を抑え、IDが途切れた場合は時間・距離・進行方向を照合します。0.8秒を超えて観測が途切れると、通過待ちの状態を解除します。

## なぜ4,422バイトに収まるのか

ボトル1種類と固定した撮影範囲に対象を絞り、小さなCNNに教師モデルの出力を学習させました。畳み込みの重みは4ビットずつ、1バイトに2個保存します。IDの割り当てと計測線の通過判定はプログラムが担当します。

| 配布モデルの中身 | バイト数 |
|---|---:|
| 畳み込みの重み6,860個 | 3,430 |
| 出力チャネルごとのスケール123個 | 492 |
| 正規化係数とバイアス | 402 |
| ヘッダー・検出設定・チェックサム | 98 |
| **[cnn_dense4.bin](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/v0.3.0/cnn_dense4.bin)** | **4,422** |

5 KBの上限は5,000バイトで、対象は推論用モデルファイルです。PC版は重みを起動時にFP32へ展開し、パラメータだけで28,244バイトを使います。作業用メモリとプログラムは別途必要です。互換性確認用のONNXは44,365バイトです。[バイト単位の内訳](reports/v3/audit/cnn_dense4_audit.json)

[tiny-vision](https://github.com/tsuyoshi-otake/tiny-vision) を参考に、ASCII文字の累乗を64ビットで意図的にオーバーフローさせ、3×3のフィルターを生成する [Power8](src/detection/tiny5k_codec.py) も実装しました。検証区間の正解2件に対してPower8は3件、Dense4は2件と判定したため、デモにはDense4を採用しました。

## Dense4でESP32-S3とESP32-P4を比較する

**同じ4,422バイトのモデルで、ESP32-S3は15.16 FPS、ESP32-P4は25.31 FPSでした。** EspressifのESP Emulator v1.7.0で、画像の読み込みから検出・追跡・計数までの仮想時間を測りました。実機やカメラの速度は未測定です。

| 対象と設定 | 1コア | 2コア | 2コアの平均処理時間 | 通過イベント |
|---|---:|---:|---:|---:|
| S3 移植直後（240 MHz・PSRAM 8 MiB） | 6.71 FPS | 13.31 FPS | 75.12 ms | 4/4本 |
| [S3 v0.1.0](firmware/esp32s3/)（240 MHz・PSRAM 8 MiB） | 7.63 FPS | **15.16 FPS** | 65.98 ms | 4/4本 |
| [P4 v0.2.0](firmware/esp32p4/)（400 MHz・PSRAM 32 MiB） | 12.76 FPS | **25.31 FPS** | 39.50 ms | 4/4本 |

各構成で同じ512×192のRGB画像104枚を使い、推論を1→2→2→1コアの順で実行しました。S3では1×1畳み込みを12画素ずつ処理し、活性化関数の補間に使う傾きを事前計算して、2コアの処理速度を移植直後から13.8%改善しました。

**S3とP4の検出候補441件、追跡ID、通過時刻はログの出力精度で一致**しました。各回とも重複・漏れ・余分な計数は0件です。元映像から毎秒5枚を抽出しており、全試行で同じ4本を評価しています。ホストPCの実経過時間は、S3最適化後の2コアで起動・ログ出力・終了を含めて104枚あたり平均32.03秒でした。

### ESP32-S3のデモ動画

[![S3の実行結果。透明ボトルが計測線を越えるとIDの表示が緑に変わり、2本目を加算する](docs/images/esp32s3.webp)](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/esp32s3-v0.1.0/bottle-esp32s3-demo.mp4)

[全編を見る（MP4・20.68秒）](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/esp32s3-v0.1.0/bottle-esp32s3-demo.mp4) · [S3のリリース](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/tag/esp32s3-v0.1.0) · [計測ログと集計](firmware/esp32s3/evidence/) · [各通過時刻と再測定手順](firmware/esp32s3/README.md) · [GitHub Actionsで再実行](https://github.com/tsuyoshi-otake/bottle-line-counter/actions/workflows/esp32s3-replay.yml)

動画は実写に2コアでの検出結果を重ね、元の時間軸で再生しています。映像は [Capping machine in action](https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm)（Work With Sounds / La Fonderie、[CC BY 3.0](VIDEO_CREDITS.md)）を加工しました。

### ESP32-S3をビルドせずに試す

[ESP Emulator v1.7.0の導入手順](firmware/esp32s3/README.md#準備) に沿って `esp-emu` をPATHに追加し、Linuxの空の作業ディレクトリで実行します。**リプレイ用の32 MiBイメージはエミュレーター専用です。実機に書き込まないでください。**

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

`CROSS` が4行、`RESULT frames=104 core0_groups=1352 core1_groups=1352 count=4`、最後に `S3_RUN_FINISHED` が出れば完了です。[実行ログ](firmware/esp32s3/evidence/run-02-2core.txt)で通過IDと時刻を確認できます。

## ESP32-P4で動かす

**ESP32-P4版を高速化し、2コアでの処理速度が仮想時間換算で11.48 FPSから25.31 FPSに向上しました。** 4,422バイトのモデルを維持し、旧版と全104枚・441件の検出候補と通過4件が出力精度で一致しました。 1コアと2コアで各2回実行し、通過したID、推定時刻、加算したフレームが毎回一致しました。各回で重複・漏れ・その他の誤計数は0件です。

[実行イメージとデモ動画](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/tag/esp32p4-v0.2.0) · [Cソース・ビルドと再測定手順](firmware/esp32p4/) · [4回・計416枚分の測定値](firmware/esp32p4/evidence/samples.csv) · [計算量と高速化の仕組み](docs/esp32-p4.md)

### ビルドせずに試す

[ESP Emulator v1.7.0](https://github.com/espressif/esp-emulator/releases/tag/v1.7.0) の `esp-emu` をPATHに入れ、Linuxの空の作業ディレクトリで実行します。[Linux x86-64での導入手順](firmware/esp32p4/README.md#準備)もあります。ZIPはエミュレーター専用です。

```bash
base=https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/esp32p4-v0.2.0
curl -fL "$base/esp32p4-replay-v0.2.0.zip" -o esp32p4-replay-v0.2.0.zip
echo '2c0b3cd9c6b36daf0ad723d7100c38aae650b99d8fe209ecaccc0d0b747fa2c7  esp32p4-replay-v0.2.0.zip' | sha256sum -c -
unzip -q esp32p4-replay-v0.2.0.zip -d p4-replay
cd p4-replay
esp-emu --chip esp32p4 --firmware replay-2.bin --psram-size 32M \
  --timeout 3600s --exit-on P4_RUN_FINISHED --fail-text 'Rebooting...'
```

`CROSS` が4行出た後、`RESULT frames=104 core0_groups=1352 core1_groups=1352 count=4` と `P4_RUN_FINISHED` が出れば完了です。[実際の出力例](firmware/esp32p4/evidence/run-02-2core.txt) · [GitHub Actionsでの再実行](https://github.com/tsuyoshi-otake/bottle-line-counter/actions/workflows/esp32p4-replay.yml)

### エミュレーターでの測定結果

ESP Emulator 1.7.0、400 MHz設定、PSRAM 32 MiB、Dense4の重みをFP32に展開したC実装で測りました。入力512×192、バッチ1。1→2→2→1コアの順に毎回起動し直し、104枚ずつ処理しました。1コアと2コアは、推論に使うコア数です。

| 仮想時間の平均 | 旧版・2コア | 新版・1コア | 新版・2コア |
|---|---:|---:|---:|
| 推論 | 83.15 ms | 78.33 ms | **39.44 ms** |
| 画像読込から追跡・計数まで | 87.07 ms | 78.40 ms | **39.50 ms** |
| 同区間の処理速度 | 11.48 FPS | 12.76 FPS | **25.31 FPS** |
| 通過一致 | 4/4本 | 4/4本 | 4/4本 |

[旧版の測定](firmware/esp32p4/evidence/v0.1.0/summary.json)と比べ、2コアで読込から計数までの時間が54.6%短縮し、処理速度は**2.20倍**になりました。畳み込みでは隣り合う画素をまとめて計算し、入力変換も両コアで分担します。RGB画像のコピーを省き、後段の特徴マップには入力の計算領域を再利用しました。

ホストPC上の経過時間は起動・UART出力・終了を含め、新版の2コアで104枚あたり平均76.69秒（1.36 FPS）です。**実機の速度・消費電力・カメラ入力は未検証です。** 32 MiBの仮想フラッシュ用に実験的な32ビットマッピングを有効にしているため、ZIPはエミュレーター専用です。

[新しいデモ動画](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/esp32p4-v0.2.0/bottle-esp32p4-demo.mp4)は、元映像から毎秒5枚を抽出し、実際の追跡ID、計数済みの色、通過時刻と処理時間を重ねて元の時間軸で表示します。PCで切り出した画像をフラッシュに収め、検出から計数までをP4用コードで実行します。入力に正解や検出枠は含みません。同じ動画を繰り返しているため、評価対象は4本です。

## 使い方

動作確認環境はLinux x86-64、Python 3.12、FFmpeg 7.1.6です。MP4の出力には `libx264` 対応のFFmpegをPATH上に用意します。通常の推論にPyTorchやONNX Runtimeは不要です。

```bash
git clone https://github.com/tsuyoshi-otake/bottle-line-counter.git
cd bottle-line-counter
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tiny5k.txt
python scripts/setup_demo.py
python -m backend.main
```

[http://127.0.0.1:8000](http://127.0.0.1:8000) を開き、`capping.webm` を選んで「解析を開始」を押します。解析結果と映像を同期して再生できます。動画のアップロード、対象範囲・計測線・搬送方向・閾値・追跡設定の変更、計数のリセット、CSV・JSON・MP4出力に対応します。設定の変更後は再解析してください。

- 初回の取得先はWikimedia Commonsと[GitHub Releases](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/tag/v0.3.0) です。[台帳](data/manifest.json) のサイズとSHA-256を照合します。`--with-demos` で完成動画も取得できます。
- オフライン導入時は依存パッケージ、原本WebM、リリースの5個のbinとONNXを事前に準備し、`python scripts/setup_demo.py --from-dir /path/to/files` を実行します。`--verify-only` は通信せずに検証します。
- 自分の動画では全画面・中央の縦線・左から右が初期設定です。ボトルの種類や背景が異なる場合は現場の画像で再学習してください。

### コマンドラインで再現する

```bash
python scripts/run_video.py
python scripts/evaluate.py --predictions demo/run/results.json --events-gt data/annotations/capping_events_gt.json --split all --no-sampled-tracking --output demo/run/metrics.json
python scripts/run_video.py --mode opencv --output demo/opencv --no-video
```

`demo/run/` に `annotated.mp4`、`events.csv`、`results.json` と評価結果ができます。独自映像は `python scripts/run_video.py input.mp4 --output demo/custom` で指定します。[学習・校正・ONNX書き出し](docs/training.md) と [CPUテスト・動画生成](docs/verification.md) も参照してください。

## PC版の実測結果

| 同じ517フレームでの比較 | 正解 | 推定 | 重複 | 漏れ | その他の誤計数 | 通過F1 |
|---|---:|---:|---:|---:|---:|---:|
| [Dense4](reports/v3/regression/cnn_dense4_full.json) | 4 | 4 | 0 | 0 | 0 | 1.000 |
| [OpenCV背景差分](reports/v3/regression/opencv_full.json) | 4 | 10 | 0 | 2 | 8 | 0.286 |

正解は[原映像から付けた通過時刻と位置](data/annotations/capping_events_gt.json)です。時刻差±0.25秒以内、線方向と法線方向の距離差がそれぞれ80 px以内のイベントを一対一で対応付けました。単一のAIアシスタントによる目視注釈で、第三者による検収は行っていません。

| 検出を評価した画像 | 正解枠 | 検出成功 | 誤検出 | 見逃し | 検出F1 | AP50 |
|---|---:|---:|---:|---:|---:|---:|
| 同じ映像の旧テスト区間15枚 | 18 | 9 | 0 | 9 | 66.67% | 81.59% |
| 他工場などの写真8枚 | 90 | 0 | 18 | 90 | 0% | 0% |

[静止画の評価記録](reports/v3/regression/cnn_fixed_image_summary.json) では低いスコアの候補も使ってAPを計算します。整数化比較は動画内の注釈付き21フレームを運用閾値で評価しているため、対象画像と候補の範囲が異なります。

[CPU単独測定](reports/v3/cpu/cnn_dense4_1thread.json) ではIntel Xeon Platinum 8573C、1スレッド、バッチ1、512×192、FP32で、検出・追跡・計数が平均 **14.09 ms/フレーム（70.97 FPS）** でした。ウォームアップ5フレームの後に100フレームを測り、動画の復号・描画・再圧縮を除いています。デモ上のFPSは動画生成時の移動平均です。GPUの速度は未測定です。

## ライセンス

- 独自のコードと学習済みモデルは [MIT License](LICENSE) です。
- 映像と切り抜きには [CC BY 3.0](VIDEO_CREDITS.md) が適用されます。出典と加工内容を明記してください。
- [データセットの利用条件](DATASET_LICENSES.md) · [第三者ライセンス](THIRD_PARTY_LICENSES.md) · [モデル台帳](models/registry.json)
