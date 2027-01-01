# ESP32-P4でボトルを数える

[実行イメージ](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/esp32p4-v0.1.0/esp32p4-replay-v0.1.0.zip) · [スマホ向け動画](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/esp32p4-v0.1.0/bottle-esp32p4-demo.mp4) · [測定結果](evidence/summary.json) · [フレーム別CSV](evidence/samples.csv) · [PC版](../../README.md)

**Espressif公式のESP EmulatorでESP32-P4向けのCコードを動かし、実写映像の通過4件をすべて照合できました。** 2コアで推論にかかった仮想時間は1枚平均83.15 ms。フラッシュ読込・追跡・計数を含めて87.07 msです。実機、カメラ入力、消費電力は未検証です。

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

## すぐに動かす

必要な画像と学習済みモデルは実行イメージに入っています。Python、ESP-IDF、カメラは不要です。**エミュレーター専用のイメージです。実機への書き込みは想定していません。**

```bash
base=https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/esp32p4-v0.1.0
curl -fL "$base/esp32p4-replay-v0.1.0.zip" -o esp32p4-replay-v0.1.0.zip
echo '5f17aee7b8acd2f531bc6db3e05babb1d40056791c18ab2dac572e83abfdbc1f  esp32p4-replay-v0.1.0.zip' | sha256sum -c -
unzip -q esp32p4-replay-v0.1.0.zip -d p4-replay
cd p4-replay
esp-emu --chip esp32p4 --firmware replay-2.bin --psram-size 32M \
  --timeout 3600s --exit-on P4_RUN_FINISHED --fail-text 'Rebooting...'
```

UARTの出力例です。一部の行を抜粋しています。

```text
DENSE4 chip=esp32p4 cores=2 primary=0 model_bytes=4422 input=512x192 frames=104 stride=5 source_fps=25 workers=2
WORKER core=1
CROSS id=8 frame=200 at_ms=7783 confirm_ms=8000 y_px=591 count=1
CROSS id=10 frame=255 at_ms=10083 confirm_ms=10200 y_px=582 count=2
CROSS id=11 frame=310 at_ms=12282 confirm_ms=12400 y_px=591 count=3
CROSS id=13 frame=365 at_ms=14482 confirm_ms=14600 y_px=565 count=4
RESULT frames=104 core0_groups=1352 core1_groups=1352 count=4
P4_RUN_FINISHED
```

最後の `P4_RUN_FINISHED` が停止条件です。途中の `TIME` は各画像の処理時間、`FRAME` は検出候補です。末尾の `count=4` と4件の `CROSS` の両方を確認してください。今回のPCでは1回あたり約2分かかりました。

## 何をどこで動かしたか

1. **事前にPCで準備**　[prepare.py](prepare.py) が原本WebMとモデルのSHA-256を検査します。1920×1080、25 FPSの原映像517枚からフレーム番号0、5、…、515の104枚を抽出します。`x=[0,1843)`、`y=[238,864)` を512×174に縮小し、上下9 pxずつ余白を付け、512×192のRGBをチャネル順に保存します。画像列には形式と時刻の情報だけを付けます。検出枠、ID、通過時刻、正解本数は入力しません。
2. **P4で検出**　[app.c](main/app.c) がフラッシュから1枚ずつ読み出します。[dense.c](main/dense.c) がモデルのCRCを検証し、4ビットの重みをFP32に展開します。バッチ1、畳み込み13層、GroupNorm、テーブル補間によるSiLU、枠の復元、重なった候補の除去を実行します。ESP-NN、ESP-DL、PIE向けの最適化は未使用です。
3. **P4で追跡・計数**　[track.c](main/track.c) が速度予測、位置差、枠の重なりと大きさを基に、高信頼度の候補から順に対応付けます。信頼度0.35以上で新しいIDを作ります。追跡は最大64件、検出は1枚32枠までです。PCのPython版とは対応付けやID統合の実装が異なるため、ID番号が異なることがあります。
4. **PCで検証と描画**　[verify.py](verify.py) がP4の出力と[同じC実装のPCビルド](host.c)を照合し、次に[目視で付けた正解](../../data/annotations/capping_events_gt.json)と比較します。[render.py](render.py) はUARTの結果を原映像の時間軸に重ねます。各サンプルを次のサンプルまで保持しています。デモの再生時間は20.68秒です。

### 1本を加算する条件

中心が原寸で `x ≥ 661.44 px` に来た追跡IDを対象にします。右から左へ `x = 652.8 px` を横切った時刻と高さを前後の中心位置から補間し、`x ≤ 644.16 px` まで進んだ時点で、交点が `270 ≤ y ≤ 972 px` なら1本を加算します。右側に戻ると未確定の通過は取り消します。確定済みのIDは再加算しません。[PC版の実写切り抜き](../../docs/images/crossing.jpg)も参照してください。

| 追跡ID | 正解の通過時刻 | 推定通過時刻 `at_ms` | 加算時刻 `confirm_ms` | 累計 |
|---|---:|---:|---:|---:|
| 8 | 7.880秒 | 7.783秒 | 8.000秒 | 1本 |
| 10 | 10.120秒 | 10.083秒 | 10.200秒 | 2本 |
| 11 | 12.340秒 | 12.282秒 | 12.400秒 | 3本 |
| 13 | 14.540秒 | 14.482秒 | 14.600秒 | 4本 |

時刻は**原映像上の時刻**です。方向が一致し、正解との差が時刻±0.25秒以内、線方向と法線方向で各80 px以内のイベントを一対一で照合しました。最大時刻差97 ms、重複0、漏れ0、その他の誤計数0、通過F1は1.000です。毎回、候補441枠すべての位置・寸法がPCのC版と最大0.05 px差、信頼度は最大0.00005差でした。UARTの丸めを含みます。`FRAME` の中心座標・幅・高さは0.1 px、信頼度は0.0001単位です。

**評価の限界**　同じ映像の一部で学習と校正を行いました。4回とも同じ4本を再生しています。独立した製品16本の試験にはなりません。実工場での99%精度、未知のラインでの汎化、長時間稼働は未確認です。

## 性能評価

Linux x86-64、AMD EPYC 9V74、ESP Emulator 1.7.0、ESP-IDF v6.1.1、RISC-V GCC 15.2.0（esp-15.2.0_20251204）、コンポーネントは `-O3 -ffp-contract=fast`。仮想P4の設定は400 MHz、PSRAM 32 MiB、フラッシュ32 MiBです。[実行コマンドとハッシュ](evidence/runs.json)を記録しました。

両条件ともP4を2コアで起動し、同一ファームウェア、モデル、画像を使用しています。フラッシュ末尾の4バイトだけで実行方式を変えました。各層の出力チャネルを2グループに分け、1コア時はCPU0が両方を順に実行します。2コア時はCPU0とCPU1に固定したFreeRTOSタスクが各1グループを分担し、層ごとに同期します。104枚当たりのグループ実行数は1コア時が2,704と0、2コア時が1,352ずつです。

### P4内の仮想時間

[esp_timer_get_time()](https://docs.espressif.com/projects/esp-idf/en/stable/esp32p4/api-reference/system/esp_timer.html) で各区間を計測しました。1→2→2→1コアの順で毎回新たに起動し、各条件2回、各回104枚です。最初の画像も含め、全208枚ずつで集計しました。同一条件の2回はUARTログのSHA-256まで一致しました。

| 1枚あたり | 1コア | 2コア |
|---|---:|---:|
| フラッシュからの読込、平均 | 3.903 ms | 3.904 ms |
| 推論、平均 | 160.086 ms | 83.146 ms |
| 推論、p95 | 160.096 ms | 83.158 ms |
| 追跡と計数、平均 | 0.021 ms | 0.021 ms |
| 読込から計数まで、平均 | 164.009 ms | 87.070 ms |
| 同区間、中央値 | 164.014 ms | 87.077 ms |
| 同区間、p95 | 164.030 ms | 87.092 ms |
| 同区間、最大 | 164.033 ms | 87.098 ms |
| 推論のみ、仮想時間換算 | 6.25 FPS | 12.03 FPS |
| 読込から計数まで、仮想時間換算 | 6.10 FPS | 11.48 FPS |
| 66.67 msを超えた枚数（15 FPS目標） | 208 / 208 | 208 / 208 |

推論には画素の変換、コア間同期、検出枠の復元とNMSを含みます。起動、重みの初期展開、UART出力、PCでの前処理と描画は仮想時間の集計外です。p95は昇順の `ceil(0.95 × N)` 番目、FPSは枚数を対象区間の合計秒数で割った値です。合計は丸め前の数値で計算しています。

2コアの仮想時間換算で推論は**1.93倍**、読込から計数までは**1.88倍**です。毎秒5枚の入力間隔200 msには全件が収まりました。15 FPSには全体で平均約20.40 ms（23.4%）の短縮が必要です。推論が区間の約95.5%を占めるため、最初の2層の積和演算とメモリ転送が次の測定候補です。[計算量と整数化の検討](../../docs/esp32-p4.md)

### ホストPCの実時間

[benchmark.py](benchmark.py) がLinuxの `perf_counter_ns` でエミュレーターのプロセス起動直前から終了までを計測しました。起動、シリアル出力、終了処理が含まれます。生成済みの入力を使用し、ビルドと動画作成は除外しています。

| ログ | 推論に使用 | 104枚の実時間 | 実時間での処理速度 | 通過 |
|---|---|---:|---:|---:|
| [1回目](evidence/run-01-1core.txt) | CPU0 | 114.792秒 | 0.906 FPS | 4/4 |
| [2回目](evidence/run-02-2core.txt) | CPU0とCPU1 | 111.370秒 | 0.934 FPS | 4/4 |
| [3回目](evidence/run-03-2core.txt) | CPU0とCPU1 | 117.768秒 | 0.883 FPS | 4/4 |
| [4回目](evidence/run-04-1core.txt) | CPU0 | 117.954秒 | 0.882 FPS | 4/4 |

PC上では1コア条件で平均116.37秒（0.894 FPS）、2コア条件で114.57秒（0.908 FPS）。差は約1.6%で試行間のばらつきより小さく、PC上での高速化は判断できません。[エミュレーターの時間の扱い](https://github.com/espressif/esp-emulator/blob/main/docs/guides/BROWSER.md)も参照してください。仮想時間とホストの経過時間のどちらからも、実機のFPSは確定できません。

### メモリとファイルサイズ

- 4,422バイトはDense4の保存サイズです。今回のアプリ本体は189,264バイト、入力画像とヘッダは30,670,864バイト、パディングを含む実行イメージは33,554,432バイトです。
- P4のRGB入力は294,912バイト、FP32の作業領域は2,144,256バイトです。PSRAMの最小空き容量は両条件で31,094,260バイトでした。内部8ビットアクセス可能ヒープの最小空き容量は1コア時477,136バイト、2コア時485,224バイトでした。いずれも実行中のヒープ統計です。
- ホスト上のエミュレータープロセスのピークRSSは両条件とも最大143,232 KiBでした。

## 再測定する

### GitHub Actionsで再実行する

[ESP32-P4 replay](https://github.com/tsuyoshi-otake/bottle-line-counter/actions/workflows/esp32p4-replay.yml) は公開ZIPと動画のハッシュを検査し、公式エミュレーターで配布イメージを実行します。実行権限がある場合は **Run workflow** から `2`（2コア1回）または `1221`（両条件各2回）を選べます。実行ログに4件の通過情報、Summaryに仮想時間とホストの実時間が出ます。配布済みのイメージを検証するため、ソースを変更した場合は下のビルド手順を使ってください。

### 公開ログだけで再集計する

リポジトリのルートから実行します。Python 3.12を使用してください。インストール後の再集計はオフラインで動きます。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-test.txt
python firmware/esp32p4/verify.py
python -m pytest -q tests/test_esp32p4_replay.py
```

[検証コード](verify.py) がUARTのSHA-256、フレームの順序、各コアの分担、終了行、検出候補、全通過イベントを検査し、[集計JSON](evidence/summary.json)と[計測CSV](evidence/samples.csv)を照合します。CPU用のテストだけではエミュレーターは起動しません。

### 配布ZIPから両条件で実行する

上のPython環境と `esp-emu` を有効にし、リポジトリのルートから実行します。ESP-IDFは不要です。ZIPをすでに取得した場合は `curl` を省略し、`unpack_release.py` にそのパスを渡してください。

```bash
cd firmware/esp32p4
curl -fL https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/esp32p4-v0.1.0/esp32p4-replay-v0.1.0.zip -o replay.zip
python unpack_release.py replay.zip
python benchmark.py --order 1221 --out local-results
python verify.py local-results --host evidence/host.txt --write
```

[unpack_release.py](unpack_release.py) はZIP内の2コア用イメージから1コア用も復元し、測定時の両方のSHA-256に一致することを確認します。異なるビルドがある場合は新しいチェックアウトを使ってください。計測を繰り返すときは `--out` に未使用のディレクトリを指定します。`--order 2` なら2コア1回だけです。

### ソースからビルドする

配布ZIPを展開していない作業ツリーを使います。Python環境でリポジトリのルートから原本とモデルを取得し、ネイティブの参照出力を作成します。

```bash
python scripts/setup_demo.py
cd firmware/esp32p4
python prepare.py ../..
gcc -O3 -Wall -Wextra -ffp-contract=fast host.c main/dense.c main/track.c -lm -o check
./check > host.trace
```

別のシェルで [ESP-IDF v6.1.1](https://github.com/espressif/esp-idf/releases/tag/v6.1.1) のESP32-P4向け環境を有効にし、`esp-emu` もPATHに入れます。リポジトリのルートから実行します。

```bash
cd firmware/esp32p4
idf.py set-target esp32p4
idf.py build
bash merge.sh
python benchmark.py --order 1221 --out local-results
```

ビルド時刻、Gitのバージョン文字列、コンパイラー、デコーダーによりバイナリや入力が変わる場合があります。入力のSHA-256は [runs.json](evidence/runs.json) の `source_tensor_sha256` で確認できます。測定時とバイト単位で同じイメージが必要な場合は配布ZIPを使ってください。

最初のシェルに戻り、`firmware/esp32p4` で次を実行します。動画の再生成にはlibx264対応FFmpeg、DejaVu Sans Mono、Noto Sans CJKが必要です。フォントのパスは[描画コード](render.py)に記載しています。

```bash
python verify.py local-results --host host.trace --write
python render.py ../.. local-results/run-02-2core.txt replay.mp4
```

## 出典とライセンス

[独自のコードと学習済みモデルはMIT](../../LICENSE)です。実写素材は [Capping machine in action](https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm)（Work With Sounds / La Fonderie、[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)）です。画像を抽出、切り抜き、縮小し、無音の動画には検出枠と計数情報を重ねました。[映像クレジット](../../VIDEO_CREDITS.md)・[第三者ライセンス](../../THIRD_PARTY_LICENSES.md)・[素材台帳](../../data/manifest.json)を参照してください。
