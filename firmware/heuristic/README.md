# ボトル計数実験　Heuristic Learning と Dense4

**同じ実写104枚で両方式が4本すべての通過を検出した。2コアでの1枚あたりの平均仮想処理時間は、ESP32-S3で65.978 msから0.257 ms、ESP32-P4で39.504 msから0.154 msに短縮した。** 固定位置とキャップ色を活用できる設備では有望だが、別ラインでの精度は未検証。白黒に加工した同じ映像では新方式が全通過を見逃した。

[スマホ用の比較動画](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/heuristic-v0.1.0/bottle-dense4-vs-hl.mp4) · [実行用ZIP](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/heuristic-v0.1.0/bottle-hl5k-esp32-v0.1.0.zip) · [単一Cファイル](https://github.com/tsuyoshi-otake/bottle-line-counter/blob/heuristic-v0.1.0/firmware/heuristic/bottle-hl5k.c) · [判定規則](https://github.com/tsuyoshi-otake/bottle-line-counter/blob/heuristic-v0.1.0/firmware/heuristic/rules.h) · [生ログと採点結果](https://github.com/tsuyoshi-otake/bottle-line-counter/tree/heuristic-v0.1.0/firmware/heuristic/evidence)

[![ESP32-S3の2コア実行。上段がDense4、下段がHeuristic Learning。2本目が確定する場面](https://raw.githubusercontent.com/tsuyoshi-otake/bottle-line-counter/heuristic-v0.1.0/docs/images/heuristic.webp)](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/heuristic-v0.1.0/bottle-dense4-vs-hl.mp4)

上段はDense4、下段はHeuristic Learning。実写の7.0〜11.4秒を抜粋した。枠とIDはESP32-S3の実行ログから描画している。[原映像](https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm) はWork With Sounds / La Fonderie、[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。音声を除き、縮小・注釈を加えた。

2027年1月2日 JST。基準は [bottle-line-counter](https://github.com/tsuyoshi-otake/bottle-line-counter) のリビジョン `2c557a6`、Dense4 の ESP32-S3 v0.1.0 と ESP32-P4 v0.2.0。ZIPはこの比較を再現するための抜粋。新方式のソース、学習記録とログは `firmware/heuristic/` にある。

**ソースをクローンした場合**　リポジトリのルートでPython 3.12の仮想環境を作り、`python -m pip install -r firmware/heuristic/requirements.txt` の後に `python firmware/heuristic/verify_results.py` を実行すれば、ダウンロード済みのログだけで再集計できる。実行用イメージを復元する場合は下記の「6　ZIPからの再現手順」に従う。

## 1　2コアの処理時間

| 対象 | Dense4 平均 | 新方式 平均 | Dense4 p95 | 新方式 p95 | 平均時間の比 |
|---|---:|---:|---:|---:|---:|
| S3・240 MHz | 65.978 ms | 0.2574 ms | 66.068 ms | 0.266 ms | 256.3 倍 |
| P4・400 MHz | 39.504 ms | 0.1539 ms | 39.526 ms | 0.159 ms | 256.7 倍 |

| 対象 | 演算ワーカー | Dense4 平均 | 新方式 平均 | Dense4 換算枚数/秒 | 新方式 換算枚数/秒 |
|---|---:|---:|---:|---:|---:|
| S3 | 1 | 130.989 ms | 0.3301 ms | 7.63 | 3,029.51 |
| S3 | 2 | 65.978 ms | 0.2574 ms | 15.16 | 3,884.66 |
| P4 | 1 | 78.398 ms | 0.2008 ms | 12.76 | 4,980.37 |
| P4 | 2 | 39.504 ms | 0.1539 ms | 25.31 | 6,498.38 |

換算枚数はエミュレーター内の平均時間の逆数。実機、実カメラ、ホストPCの実時間によるFPSはこの表からは分からない。新方式の2コア化による短縮は約22～23%。計測処理が短いため、同期やマッピングの負担も無視できない。カメラの取り込みや変換と分担する構成も実機で比較する価値がある。

- Espressif ESP Emulator 1.7.0、Linux x86-64、AMD EPYC 9V74。PSRAMはS3が8 MiB、P4が32 MiB。フラッシュはリプレイ用32 MiB。各モードともOSは2コアで起動する。
- 原映像は1920×1080、25 fps、517フレーム。5枚おきに先頭から104枚、動画時刻は200 ms間隔。原画像の行238～863、列0～1842を512×174に変換し、上下に9行ずつ114を詰めた。共通入力は512×192、RGB平面順、uint8、バッチ1。入力ファイルのSHA-256は `313b1bad7b1d8254fbd19329f74b148ecb35dec8934b3490833fe3e4f16d6657`。
- `esp_timer_get_time` でフラッシュ上の画像マッピング、検出、コア間同期、追跡、計数、マッピング解放を計測。初期化、重みの展開、UART出力、撮影、動画復号、画像切り出しと縮小、描画は含めない。Dense4は現行の浮動小数点CNNと追跡をそのまま使用。比較はそれぞれの処理全体を対象とする。
- 各機種・方式で1→2→2→1ワーカーの順に起動。1条件につき104枚を2回で208件、合計1,664件。Dense4は既存の4回分の記録を用い、今回両機種で2ワーカーを再実行してシリアル出力が計測値までバイト一致することを確認した。追加実行は平均に含めていない。同じ画像を繰り返した分は精度評価の件数に加算していない。
- `evidence/timing.csv` に全計測値、`timing.json` に平均、p95、最大、プロセス実時間、機種別のディレクトリに元ログがある。処理時間の比は丸め前の平均から計算した。

## 2　精度と計数

S3とP4で、各方式の全フレームの検出結果、ID、イベントは一致した。計数は各方式とも正解4、推定4、重複0、見逃し0、誤通過0。絶対誤差0、相対誤差0%、通過イベントの適合率・再現率・F1は各1.000。時刻±250 ms、ライン上の位置±80 pxの条件で正解と推定を一対一に対応付けた。

| 通過 | 目視正解 | Dense4 推定 | 新方式 推定 | 両方式の計数確定 |
|---:|---:|---:|---:|---:|
| 1 | 7.880 s | 7.783 s | 7.893 s | 8.000 s |
| 2 | 10.120 s | 10.083 s | 10.119 s | 10.200 s |
| 3 | 12.340 s | 12.282 s | 12.340 s | 12.400 s |
| 4 | 14.540 s | 14.482 s | 14.526 s | 14.600 s |

推定時刻は前後の座標から補間する。目視正解との差の絶対値平均は62.5 msと7.0 ms。元動画1フレームが40 msで、正解にも約40 msの不確かさがある。7 msの計測精度を保証できない。カウンターが増えたフレームは共通で、CPU処理が速くても今回の200 ms間隔の観測では確定時刻は早まらなかった。

### 検出・追跡

104枚のうち元の目視注釈とフレーム番号が一致する16枚・44枠だけを照合。検出の適合率・再現率・F1はIoU 0.50。APは単一クラス、再現率101点。ID付き枠は計数画面に出せる有効な追跡枠。全候補にはDense4がIDを付ける前の候補も含めた。

| 対象 | 方式 | TP / FP / FN | 適合率 | 再現率 | F1 | AP50 | AP50～95 |
|---|---|---|---:|---:|---:|---:|---:|
| 全区間・ID付き | Dense4 | 38 / 1 / 6 | 0.9744 | 0.8636 | 0.9157 | 0.8561 | 0.5516 |
| 全区間・ID付き | 新方式 | 42 / 1 / 2 | 0.9767 | 0.9545 | 0.9655 | 0.9452 | 0.8000 |
| 全区間・全候補 | Dense4 | 40 / 22 / 4 | 0.6452 | 0.9091 | 0.7547 | 0.8907 | 0.5698 |
| 全区間・全候補 | 新方式 | 42 / 1 / 2 | 0.9767 | 0.9545 | 0.9655 | 0.9452 | 0.8000 |
| 後半テスト・ID付き | Dense4 | 5 / 0 / 4 | 1.0000 | 0.5556 | 0.7143 | 0.5545 | 0.2313 |
| 後半テスト・ID付き | 新方式 | 7 / 1 / 2 | 0.8750 | 0.7778 | 0.8235 | 0.7587 | 0.6327 |

後半テストは13.5秒以降の7枚・9枠。新方式は見逃しを2枠減らし、誤検出が1枠増えた。両方式ともこの区間の通過1件を正しく数えた。16枚の疎な注釈上でのTrackEval診断はDense4と新方式の順でMOTA 0.5909 / 0.9318、IDF1 0.4578 / 0.9655、HOTA 0.4286 / 0.8678、ID切替11 / 0。注釈間の一時的なID切替は見逃し得る。

**適用範囲**　1本の録画内で時間分割した固定環境への適応実験。全区間の評価には学習・検証フレームが入る。テストは規則選択の対象外だが、追跡状態は連続しており、同じ個体が別の区間にも映る。元の正解はアシスタントが映像を目視で確認したもので、複数の作業者による照合は未実施。独立した別動画・別ラインで99%の計数精度を示すにはデータが不足している。

## 3　何を学習し、いつ数えるか

[Heuristic Learningの記事](https://trinkle23897.github.io/beating-neural-nets/) の考え方をこのライン用に応用した。検査する場所、ボトルの見え方、追跡の構造は人手で設計し、どの画素対をどのしきい値で比較するかを正解枠から学習する。元記事の実装の再現は目的としていない。

1. **学習**　0秒以上9秒未満の29枚・116枠で、透明な口と背景を分ける緑チャンネルの画素対を6,144組生成。誤りの多い正例・負例に整数で大きい重みを付け、差分検査を逐次選択する。乱数シードは1731。既存の学習枠はYOLOX-Sの候補を目視修正したもの。今回の規則探索・推論にはニューラルネットもDense4の予測も使わない。
2. **検証**　9.8～12.7秒の6枚・22枠で、検出漏れと誤検出を優先して選択。第1回は792通りで21/22枠、誤検出0。画面左端でほぼ隠れた赤色の扱いを追加し、共通設定を含めた第2回は2,112通りで22/22枠、誤検出0。学習区間は115/116枠、誤検出0。口の検査を外すと学習23/116、検証18/22。探索結果は `evidence/round1.json` と `round2.json`、固定時のハッシュは `frozen.sha256` に保存した。
3. **検出**　搬送は右から左。画面右のキャップ装着前は97か所で16組の明暗差を調べ、11組以上一致すると候補にする。局所最大を残し重複を抑える。左側はキャップ高さの300列×10点で `R − max(G,B)` を計算し、通常58、装置の影では8を超えた点を集計する。装置の位置と遠近に合わせて枠を推定する。2コア時は2つの検査を並列実行。画面全体への畳み込みを省いたことが速度差の主な理由と考えられる。
4. **追跡**　最大12枠・12トラック。前回の中心と平滑化した変位で対応付け、最大1秒の未検出を許容する。速度や方向の変化が大きい場合、再識別の保証はない。
5. **計数**　元映像の中心xが661.5 px以上で待機し、右から左へx=652.8 pxを横切った位置を整数で補間する。xが644.1 px以下になり、通過時のyが270～972 pxに入れば、そのIDを1回だけ加算する。開始時から計測線上にあった個体、逆走、線上の小さな揺れでの加算を抑える。時刻や既知の本数による再生用の判定は含まない。

## 4　5,000バイトの範囲

| 項目 | S3 | P4 |
|---|---:|---:|
| コード | 1,204 B | 1,424 B |
| リテラル | 144 B | 0 B |
| ルール表など読み取り専用データ | 101 B | 101 B |
| アラインメント | 11 B | 15 B |
| **推論・追跡・計数・2コア制御の合計** | **1,460 B** | **1,540 B** |
| 別途必要な静的RAM（BSS） | 2,936 B | 2,936 B |
| 計測用アプリ全体 | 148,112 B | 171,696 B |

- エミュレーターで計測したのは `core.c`、`core.h`、`rules.h`、`scheduler.c` の4ファイル版。コメント・改行・学習規則を含むソースは合計4,664 B。画素対の表は16組×3個×2 Bの96 B。`audit.py` で初期値を持つロード対象セクションをアラインメント込みで合算し、リンクマップ上の値と比べて大きい方を採用。対象の逆アセンブルと外部参照を検査し、浮動小数点命令や演算ライブラリへの参照は検出されなかった。外部参照はFreeRTOSの4関数。
- 便利用の `bottle-hl5k.c` は4ファイルを一つにまとめた4,596 Bのソース。両機種で別途コンパイル済み。単一オブジェクトでのリンク前の同じ算定はS3が1,476 B、P4が1,544 B。実行速度は4ファイル版で測定した。
- 5KBの対象外はOS、SDK、入出力、撮影・画像整形、計測・出力処理、学習・採点、作業RAM。入力は1枚294,912 B。リプレイではフラッシュを直接マッピングし、補助タスクに4,096 Bのスタックを指定した。Dense4の4,422 Bは配布モデル単体で、推論コードは別途必要。
- 単一ファイルをESP-IDFのCソースとして組み込む場合、CPU0の同じタスクから `setup_worker()` を一度だけ呼び、各画像に `step(rgb_chw, time_ms, 2)` を順次実行する。直列は `step(rgb_chw, time_ms, 1)` で初期化不要。出力は `total`、`n`、`box[0..n-1]`。中心座標と幅・高さは元画素の10倍で保持し、`q` は順位用スコア。状態は単一ストリーム用で再入不可。時刻は0から単調増加する符号付き32ビットのミリ秒。長期連続運用時は時刻の周回や再初期化の実装が必要。

## 5　壊れやすい条件

規則を固定してから、PCで両方式のC実装に対し、同じ104枚を加工してテストした。次の表は各条件の推定通過数。正解は各4本。この加工試験は同一映像のPC上での評価に限る。

| 入力条件 | Dense4 | 新方式 |
|---|---:|---:|
| 原映像 | 4 | 4 |
| 明るさ70% | 4 | 4 |
| 白黒 | 4 | 0 |
| 赤・青チャンネル入れ替え | 4 | 0 |
| 縮小後の画像を下に8 px移動 | 3 | 4 |
| 縮小後の画像を下に16 px移動 | 0 | 0 |
| 水平方向11 pxの平均化 | 4 | 4 |

色の入れ替えは感度を見る加工で、別色のキャップを撮影したものではない。固定された赤キャップのラインが第一候補。色の変更がある設備では、計測線の左右にも色に頼らない口・輪郭の検査を追加し、別日に撮った未使用映像で検証することを推奨する。

別途、同じ原映像をPCで25 fpsの全517枚処理した。目視注釈50枚・156枠のID付き枠F1はDense4が0.9742、新方式が0.9871。後半15枚・18枠では0.9091と0.9143。両方式の通過F1は1.000。`evidence/host-checks/` に全結果を収録した。

## 6　ZIPからの再現手順

[リリース](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/tag/heuristic-v0.1.0)から取得する場合は、次のコマンドで必要なファイルを検証して展開できる。

```bash
set -e
base=https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/heuristic-v0.1.0
for f in SHA256SUMS bottle-hl5k-esp32-v0.1.0.zip bottle-dense4-vs-hl.mp4 bottle-hl5k.c
do
  curl -fL --retry 3 "$base/$f" -o "$f"
done
sha256sum -c SHA256SUMS
unzip -q bottle-hl5k-esp32-v0.1.0.zip -d hl-replay
cd hl-replay
```

**リプレイ用フラッシュはエミュレーター専用。実機には書き込まないこと。** ZIPにはビルド済みの先頭部分と全方式共通の入力を分けて格納した。復元後の各32 MiBのイメージもSHA-256で検査する。エミュレーター本体とSDKは同梱しない。以下の作業はLinux x86-64で、空のディレクトリにZIPを展開した直後から実行する。Python 3.12、Cコンパイラ、Ubuntu系なら `libgl1` などOpenCVの実行環境を用意する。

### 記録済みのログから再集計

```bash
set -e
sha256sum -c SHA256SUMS
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python firmware/heuristic/restore.py
python firmware/heuristic/verify_results.py
```

最後に `PASS: 1,664 timed frames` と出る。シリアルログの全フレーム数、順序、出力一致、タイマー、入力、検出・追跡・計数、5KB判定を照合する。採点には浮動小数点を使う。実行時の整数処理はCの検出・追跡・計数と2コア制御が対象。

### エミュレーターで両方式を実行

**v0.1.0のZIPで実行する前に `export RUST_LOG=warn` を設定してください。** ESP Emulatorの既定の情報ログは終了文字列を引用するため、ZIP内の検証器が終了を二重に検出することがあります。以下は計測時と同じログレベルを使います。既に実行済みの場合は新しい出力先を使ってください。mainの検証器はシリアル出力の終了行を完全一致で識別します。

[公式配布版](https://github.com/espressif/esp-emulator/releases/tag/v1.7.0) のLinux x86-64版を導入し、同じシェルで続ける。既に導入済みなら `esp-emu --version` から実行する。ネットワーク接続が必要なのはツールやPython依存の取得時だけ。再実行時は新しい出力先を指定する。

```bash
emu=esp-emu-1.7.0-x86_64-unknown-linux-gnu
curl -fL "https://github.com/espressif/esp-emulator/releases/download/v1.7.0/$emu.tar.gz" -o "$emu.tar.gz"
echo "1f76d0a7857846cbbb5d2f0c2ab56bc1c3109097722e003b859b9c6b544dc95d  $emu.tar.gz" | sha256sum -c -
tar -xzf "$emu.tar.gz"
export PATH="$PWD/$emu:$PATH"
export RUST_LOG=warn
esp-emu --version
cd firmware/heuristic
python run.py s3 --out out/s3
python run.py p4 --out out/p4
python ../esp32s3/benchmark.py --out out/recheck-s3 --order 2
python ../esp32p4/benchmark.py --out out/recheck-p4 --order 2
cmp out/recheck-s3/run-01-2core.txt ../esp32s3/evidence/run-02-2core.txt
cmp out/recheck-p4/run-01-2core.txt ../esp32p4/evidence/run-02-2core.txt
python verify_results.py --dir out --write
python verify_results.py --dir out
cmp out/timing.csv evidence/timing.csv
```

`verify_results.py --dir out` は新方式の再実行結果とDense4の保存済み4回分を比較する。上の `cmp` が今回の2コア再実行を別途照合する。Dense4を4回ずつ再計測するには、各 `benchmark.py` を別の出力先で `--order 1221` として実行できる。

### 規則を再学習し、単体テストと加工試験を実行

`firmware/heuristic` ディレクトリで続ける。原映像と正解はZIPに同梱。`stress.py` はPCで元映像を再度読み出して、全517枚のうち5枚おきの入力がエミュレーターと画素単位で一致することも確認する。

```bash
sha256sum -c evidence/frozen.sha256
python learn.py --out out/repeat
cmp rules.h out/repeat/rules.h
cmp evidence/round2.json out/repeat/search.json
python -m unittest -q test_core
python stress.py --out out/host
cmp out/host/full.json evidence/host-checks/full.json
cmp out/host/stress.json evidence/host-checks/stress.json
```

9件の新規テストには空フレーム、単体と複数、停止・再開、逆走、振動、未検出と復帰、再通過、追跡失効を含む。元リポジトリの既存テストを含む実行でも203件が成功した。ZIPは新規テストのみを含む。比較動画の再生成にはFFmpeg（libx264）、Noto Sans CJKとDejaVuを用意し、`python movie.py out/demo.mp4` を使う。

### ソースからのビルドとサイズ検査

別の作業コピーにZIPを展開し、[ESP-IDF v6.1.1](https://github.com/espressif/esp-idf/tree/v6.1.1) とGCC 15.2.0の環境で実行する。それぞれ対応するターゲットを有効にしたシェルを使う。作業場所は `firmware/heuristic`。`build.sh` は `main/CMakeLists.txt` に従い、検出とスケジューラーを `-Os -fno-builtin -fno-stack-protector` でコンパイルする。結果は `build-s3/size.json` と `build-p4/size.json` に出力する。

```bash
# ESP32-S3
bash build.sh s3 ../../replay-data/frames.bin
# ESP32-P4
bash build.sh p4 ../../replay-data/frames.bin
```

## 7　素材とライセンス

- 独自ソース、規則表とDense4モデルはMIT。`LICENSE` に著作権表示と許諾文を収録。Dense4の比較用モデル、動画由来のデータと学習済みの規則表については出典と加工表示を保持する。既存資料は `THIRD_PARTY_LICENSES.md`、`VIDEO_CREDITS.md`、`DATASET_LICENSES.md`、`data/manifest.json` に収録した。これらは元リポジトリ全体の資料であり、別実験用の素材をすべて含むわけではない。
- 映像は Work With Sounds / La Fonderie による [Capping machine in action](https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm)、[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。原本のSHA-256は `eb8fc5e99ef515dfbceef74e59d533b696a4d735607c32295519a567b9ab2088`。比較動画 `bottle-dense4-vs-hl.mp4` は音声を外し、5枚おきに縮小して、S3の両方式の2コアログから枠・ID・計測線・計数を重ねた。縦1080×1920、H.264、25 fps出力、20.68秒。映像の更新は毎秒5回で、表示は直前の結果を保持する。
- SDKやランタイムなどのライセンス本文・ビルド別一覧は `licenses/` に含めた。配布前には利用範囲に応じて各素材の表示条件を確認する。
