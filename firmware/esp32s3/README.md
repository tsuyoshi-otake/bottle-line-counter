# Bottle Line Counter | ESP32-S3 動作検証

4,422バイトのDense4モデルをESP32-S3用にビルドし、EspressifのESP Emulator v1.7.0で検出、追跡、ライン通過判定まで実行しました。録画の104枚を入力した試験で、通過4本のIDと時刻はESP32-P4 v0.2.0の記録と一致しました。

**実機での速度・カメラ動作は未検証です。** 配布ZIPはエミュレーターで再生するためのものです。ZIP内の32 MiBイメージはボードに書き込まないでください。実写のRGBデータをフラッシュに埋め込み、16 MiB境界をまたぐ実験的なアドレス設定を使用しています。

[![2コアでの検出結果。7.00秒から2本目の通過までのプレビュー](../../docs/images/esp32s3.webp)](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/esp32s3-v0.1.0/bottle-esp32s3-demo.mp4)

[MP4を開く（20.68秒・音声なし）](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/esp32s3-v0.1.0/bottle-esp32s3-demo.mp4) · [リリースの全ファイル](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/tag/esp32s3-v0.1.0) · [処理ログ](evidence/run-02-2core.txt) · [全416枚の計測値](evidence/samples.csv) · [GitHub Actionsで再実行](https://github.com/tsuyoshi-otake/bottle-line-counter/actions/workflows/esp32s3-replay.yml)

### Heuristic Learningとの比較

同じ104枚を使った2コアの平均仮想処理時間は、Dense4の **65.978 ms/枚** に対し、整数演算のHeuristic Learning版は **0.257 ms/枚** でした。両方式とも4本を計数しました。新方式は固定位置と赤いキャップに依存し、白黒に加工した映像をPCで試すと4本すべてを見逃しました。以下の手順はDense4用です。

[両機種の比較と再現手順](../heuristic/) · [S3での比較動画](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/heuristic-v0.1.0/bottle-dense4-vs-hl.mp4) · [Heuristic Learning版の実行用ZIP](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/heuristic-v0.1.0/bottle-hl5k-esp32-v0.1.0.zip)

## 準備

Linux x86-64向けの例です。空の作業ディレクトリで [ESP Emulator v1.7.0](https://github.com/espressif/esp-emulator/releases/tag/v1.7.0) を取得し、公開アーカイブのハッシュを検証します。以下は同じBashのシェルで順に実行します。ほかのOSでは対応する配布ファイルを使い、`esp-emu` をPATHに追加してください。自動計測スクリプトはLinux用です。

```bash
set -e
emu=esp-emu-1.7.0-x86_64-unknown-linux-gnu
curl -fL "https://github.com/espressif/esp-emulator/releases/download/v1.7.0/$emu.tar.gz" -o "$emu.tar.gz"
echo "1f76d0a7857846cbbb5d2f0c2ab56bc1c3109097722e003b859b9c6b544dc95d  $emu.tar.gz" | sha256sum -c -
tar -xzf "$emu.tar.gz"
export PATH="$PWD/$emu:$PATH"
esp-emu --version
```

## ビルドせずに再生する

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

終端に `RESULT frames=104 core0_groups=1352 core1_groups=1352 count=4` と `S3_RUN_FINISHED` が出ます。UARTの `FRAME` は候補、`TRACK` は対応するIDと計数済みフラグ、`TIME` は各画像の処理時間です。ID 0は未採用の候補です。

## 速度と処理範囲

| 対象 | 推論のコア数 | 平均 ms/枚 | p95 ms/枚 | 仮想時間のFPS |
|---|---:|---:|---:|---:|
| S3 移植直後 | 1 | 148.967 | 149.052 | 6.71 |
| S3 移植直後 | 2 | 75.116 | 75.210 | 13.31 |
| S3 最適化後 | 1 | 130.989 | 131.073 | 7.63 |
| S3 最適化後 | 2 | 65.978 | 66.068 | 15.16 |
| P4 v0.2.0 | 1 | 78.398 | 78.417 | 12.76 |
| P4 v0.2.0 | 2 | 39.504 | 39.526 | 25.31 |

1コア、2コア、2コア、1コアの順に実行し、各条件で先頭を含む104枚×2回を集計しました。双方でデュアルコアのOSを起動し、推論に使うCPU数だけを変えています。単一バイナリ末尾4バイトの選択値のみが違います。2コアでは画素変換と13層の各出力チャネルを二分し、各段で同期します。追跡はCPU0で実行します。P4には既存の公開版の記録を使用しました。

- 仮想時間はファームウェア内の `esp_timer_get_time()` で記録しました。各画像のフラッシュマッピング、RGB正規化、推論、NMS、マッピング解放、追跡、計数を含めます。モデル初期化、UART、事前に行った動画デコードとROI切り出し・縮小、カメラ入力、描画は含みません。FPSは平均所要秒数の逆数です。p95は昇順で95%順位を切り上げました。
- S3最適化版の2コアでは1コア比1.99倍、同じ2コアで移植直後と比べて処理量が13.8%増え、1枚の平均時間は12.2%減りました。208枚のうち15 FPS相当の66.667 msを超えた画像は0枚でした。25 FPS相当の40 msは全画像で超えています。
- ホストはLinux x86_64、AMD EPYC 9V74です。起動、UART出力、終了を含むエミュレーターの実経過時間は、最適化後の2コアで104枚あたり平均32.03秒（3.25枚/秒）でした。動画は入力時刻に合わせた結果の再生です。
- この時間はエミュレーターの内部時計に基づきます。実機のキャッシュや外部メモリの帯域、カメラ転送との競合で変わり得ます。M5Stackなどに移す際はカメラからのRGB変換、縮小、フレームバッファ、実機での処理時間と発熱を測ってください。
- ESP32-S3の設定は240 MHz、2コア、Quad PSRAM 8 MiB・80 MHz、バッチ1。4ビットの畳み込み重みを起動時に展開し、FP32で計算します。モデルは4,422バイト、推論用作業領域は1,769,472バイト、入力は1枚294,912バイト、アプリ本体は175,056バイトです。2コア第1試行の最小空きヒープはPSRAM 6,616,832バイト、内部RAM 246,808バイトでした。

### 最適化

移植直後の `main/dense.c` はP4 v0.2.0と同一です。S3では1×1畳み込みを12画素ずつ処理し、内側の入力チャネルのループ展開を抑えました。畳み込みのコンパイラ設定に `-fno-schedule-insns` を追加しています。SiLUの線形補間の傾きを初期化時に計算し、32,772バイト分の静的RAMを追加しました。値域の中央では上下限の判定を簡略化し、境界付近では元の判定を行います。重み、入力、閾値、計測線に変更はありません。

## 何を数えたか

1920×1080、25 FPSの実写「Capping machine in action」全517フレームから、5フレームごとに104枚を抽出しました。映像の時間軸では毎秒5枚を処理します。`prepare.py` で元映像の列0〜1842、行238〜863を512×174に縮小し、上下9画素ずつ余白を加えた512×192 RGBを使います。ファームウェアへの入力には正解ラベルや検出結果を入れていません。

計測線は元映像のx=652.8、y=270〜972です。右側から来たボトルの中心が左へ横切り、幅±8.64画素の判定帯を抜けてから、IDごとに一度だけ確定します。横切った時刻を直前と直後の位置から補間するため、計数確定は少し後になります。

| 追跡ID | 目視の通過時刻 | 推定通過時刻 | 差の絶対値 | 計数確定時刻 |
|---:|---:|---:|---:|---:|
| 8 | 7.880秒 | 7.783秒 | 97 ms | 8.000秒 |
| 10 | 10.120秒 | 10.083秒 | 37 ms | 10.200秒 |
| 11 | 12.340秒 | 12.282秒 | 58 ms | 12.400秒 |
| 13 | 14.540秒 | 14.482秒 | 58 ms | 14.600秒 |

検出候補441件の位置・寸法（0.1画素単位）、スコア（0.0001単位）、追跡割当、計数フラグ、通過イベントをP4のログと照合しました。候補数は延べ数です。通過正解とは向き、時刻±250 ms、線に沿った距離80画素以内で1対1に対応付けました。各回で4件一致、余分な計数0、見逃し0です。

**同じ映像の一部を学習に使った環境適応デモです。** 正解は推論結果を参照せず元映像を目視した単一のAIアシスタントによる注釈で、複数の人による検収は受けていません。何回再生しても物理的な通過は4本です。未知の製造ラインでの精度や99%達成を裏付ける母数はありません。

## 検証と再計測

Python 3.12とLinuxを使った例です。以下の作業は `git clone` したリポジトリで行います。上のリプレイ用ZIPには、ビルド済みのイメージと権利表示が入っています。

### ログから集計を再現する

```bash
git clone --branch esp32s3-v0.1.0 --depth 1 https://github.com/tsuyoshi-otake/bottle-line-counter.git bottle-s3
cd bottle-s3
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tiny5k.txt
python firmware/esp32s3/verify.py firmware/esp32s3/direct
python firmware/esp32s3/verify.py
```

`direct/` が移植直後、`evidence/` が最適化後です。`runs.json` は計測環境とハッシュ、`run-*.txt` は生ログ、`samples.csv` は全画像の計測値、`summary.json` は集計値です。照合対象は [P4 v0.2.0の記録](../esp32p4/evidence/) です。

### エミュレーターで測り直す

以降の各コードブロックはリポジトリのルートから開始します。上の準備に従って `esp-emu` をPATHに入れてください。`unpack.py` はZIPのSHA-256を確認し、アプリ、モデル、104枚、1コア・2コア用イメージを復元して計測時のハッシュと照合します。1回の試走だけなら `--order 2` に変更できます。

```bash
set -e
source .venv/bin/activate
cd firmware/esp32s3
curl -fL https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/esp32s3-v0.1.0/esp32s3-replay-v0.1.0.zip -o esp32s3-replay-v0.1.0.zip
python unpack.py esp32s3-replay-v0.1.0.zip
gcc -O3 -Wall -Wextra -Werror -ffp-contract=fast host.c main/dense.c main/track.c -lm -o check
./check > host.trace
python benchmark.py --out local-results --order 1221
python verify.py local-results --host host.trace --write
python verify.py local-results --host host.trace
```

`local-results` は新規ディレクトリを指定します。Linuxの `wait4` でホスト側の時間とメモリも記録します。動画は2コアの第1試行の検出結果を元の時間軸で表示します。再生成にはFFmpeg、Noto Sans CJK、DejaVuフォントと元映像が必要です。

```bash
source .venv/bin/activate
python scripts/setup_demo.py --video-only
cd firmware/esp32s3
python render.py ../.. evidence/run-02-2core.txt demo.mp4
```

## ソースからビルドする場合

[ESP-IDF v6.1.1](https://github.com/espressif/esp-idf/tree/v6.1.1) と `xtensa-esp-elf` GCC 15.2.0（esp-15.2.0_20251204）を使用しました。上の再測定とは別の作業コピーで、SDKの環境を有効にしてから次を実行します。

```bash
set -e
cd firmware/esp32s3
curl -fL https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/esp32s3-v0.1.0/esp32s3-replay-v0.1.0.zip -o esp32s3-replay-v0.1.0.zip
python unpack.py esp32s3-replay-v0.1.0.zip
idf.py -DIDF_TARGET=esp32s3 build
bash merge.sh
esp-emu --chip esp32s3 --firmware build/replay-2.bin --psram-size 8M \
  --timeout 3600s --exit-on S3_RUN_FINISHED --fail-text 'Rebooting...'
```

比較用の移植直後の実装は、別の作業コピーで `main/dense.c` と `main/CMakeLists.txt` を `../esp32p4/main/` の同名ファイルに差し替えてビルドします。再ビルドするとビルド時刻などでバイナリのハッシュが変わり得ます。

配布ZIPを使わず元動画から抽出する場合は、リポジトリのルートで前述のPython仮想環境から `python scripts/setup_demo.py`、`python firmware/esp32s3/prepare.py .` の順に実行します。その後SDKの環境に切り替え、`firmware/esp32s3` で `idf.py` 以降を実行してください。デコーダーによる差を避けるには配布ZIPから復元した入力を使います。

## 出典とライセンス

- [Bottle Line Counter](https://github.com/tsuyoshi-otake/bottle-line-counter) のコードとモデルは© 2027 Tsuyoshi Otake、[MIT](../../LICENSE)です。[ESP32-P4 v0.2.0](https://github.com/tsuyoshi-otake/bottle-line-counter/tree/esp32p4-v0.2.0/firmware/esp32p4)を基に移植しました。
- 映像は [Capping machine in action](https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm) by Work With Sounds / La Fonderie、[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。動画・抽出画像と注釈の再利用時はクレジット、リンクと変更内容を明記してください。フレーム抽出、切り抜き、縮小、余白付加、RGB変換、検出枠・ID・計数結果の描画を行いました。
- ESP-IDFとブートローダーのライセンス・著作権一覧は `licenses/` 内のesp-idf-sbom出力にあります。複数ライセンスからApache-2.0を選べる場合はそれを選択しました。外部ツールチェーンは自動検出の対象外だったため、GCCランタイム、Picolibc、Newlibの通知を別途同梱しました。エミュレーターとコンパイラは配布していません。
