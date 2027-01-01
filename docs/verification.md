# テスト、評価、デモの再生成

[READMEへ](../README.md) · [学習手順](training.md) · [ESP32-P4の実行と測定](../firmware/esp32p4/) · [計算量](esp32-p4.md)

## ESP32-P4の実行ログを検証する

次のテスト環境で `python firmware/esp32p4/verify.py` を実行します。公開済みの4回のログから416枚分の時間、検出枠、通過イベントを再集計して保存済みのCSVとJSONに照合します。旧版との比較では104枚の候補枠・信頼度と通過記録を照合し、各フレームの追跡IDと計数済みフラグをネイティブC版と比較します。エミュレーター自体を実行し直す手順は[再測定する](../firmware/esp32p4/README.md#再測定する)を参照してください。

## テスト

Python 3.12とlibx264対応FFmpegを利用します。リポジトリのルートでREADMEの初期設定を済ませてください。

```bash
python -m pip install -r requirements-test.txt
python -m pytest -q -rs
```

PyTorch・pycocotools・TrackEvalと照合するテストは、各パッケージがない場合はスキップされます。Linux x86-64で次の環境を使って追加検証しました。TrackEvalは通常版のopencv-pythonも依存に含めるため、追加テストには分離した仮想環境を推奨します。

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c requirements-tiny5k.txt pycocotools==2.0.11 trackeval==1.3.0 onnx==1.24.0 onnxruntime==1.32.0
python -m pytest -q -rs
```

[計数テスト](../tests/test_counting.py) は通過前後、密集、停止、逆走、短い消失、ID切り替えなどの座標列と、Hypothesisによる性質検証を含みます。単体テストで遮蔽時の処理が通っても、特定の映像で検出が成功する保証はありません。

## Web APIの動作確認

```bash
python scripts/validate_tiny5k_api.py
```

テストクライアントで実際の動画解析を開始し、517フレームすべてを処理して計数とモデルのハッシュを確認します。CSV、JSON、MP4は `demo/v3/primary/` に出力されます。このディレクトリがある場合は上書きせず終了します。[確認結果](../reports/v3/api_smoke.json) はAPIの検証範囲を示します。スマートフォンや実機のブラウザ操作は含みません。

## 比較動画とREADME画像の生成

前段のAPI確認を実施した環境で以下を実行します。動画の文字にDejaVu Sans、切り抜きの日本語にNoto Sans CJKを使います。Linuxの標準的なフォント配置と、drawtext対応のFFmpegを想定しています。すでに `--with-demos` でダウンロードした場合は、比較・縦動画の出力先を変更してください。

```bash
python scripts/generate_demo.py --results demo/v3/primary/results.json --output demo/v3/bottle-line-counter-5kb.mp4
python scripts/generate_mobile_demo.py --results demo/v3/primary/results.json --output demo/v3/bottle-line-counter-5kb-mobile.mp4
python scripts/illustrate.py --run demo/v3/primary --out demo/illustrations
```

計算時間の表示は実行ごとに変わるため、再生成した動画のハッシュは配布ファイルと異なります。計数の再現確認には通過時刻と確定時刻を使います。[原映像と加工クレジット](../VIDEO_CREDITS.md) を保持してください。

## 5,000バイト以内の候補をどう選んだか

校正区間の正解は2件です。選定記録は [validation_ranking.json](../configs/v3/validation_ranking.json)、計数判定は [校正ログ](../reports/v3/validation)、速度は [CPU測定記録](../reports/v3/cpu) にあります。

| 候補 | バイト | 正解通過との一致 | 余分な通過 | 検出F1 | CPU FPS |
|---|---:|---:|---:|---:|---:|
| Dense4 | 4,422 | 2 | 0 | 92.68% | 70.97 |
| HOG + 色 | 4,156 | 2 | 0 | 84.21% | 3.17 |
| DW8 | 4,408 | 2 | 0 | 84.21% | 71.59 |
| HOG | 3,772 | 2 | 0 | 56.60% | 3.02 |
| Power8 | 4,540 | 2 | 1 | 81.08% | 72.48 |

CPUはIntel Xeon Platinum 8573C。各方式を1スレッド、バッチ1、ウォームアップ5フレーム、計測100フレームで比較しました。処理時間には入力の前処理、検出、後処理、追跡、計数が含まれます。入力画像の復号、描画、動画圧縮は含みません。CNNは512×192で、HOG系の走査条件は個別ログに記録しています。各CPU測定ログでは公開時に個人環境のライブラリパスを短縮したため、選定時に記録したCPUログのハッシュとは異なります。

運用閾値での既知映像の通過4件と、校正用2件は独立した標本ではありません。正解IDの注釈は一部フレームに限られるため、全編のMOTA、IDF1、HOTAを算出していません。
