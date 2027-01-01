# 4,422バイトの検出器を学習する

[READMEに戻る](../README.md)

配布モデルを使わずに、Capping の原動画と公開した注釈から教師モデルと Dense4 を順番に学習する手順です。すべてリポジトリのルートで実行します。既存の結果と混ざらないよう、再実行時は `local_teacher` と `local_dense4` を新しい名前に置き換えてください。

## 1. 動画から50枚のJPEGを復元する

README の手順で Python 3.12 の仮想環境と推論用依存パッケージ、FFmpeg を用意し、[Capping machine in action](https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm) の原本を `data/raw/capping.webm` に置きます。再エンコードした動画では元のハッシュと一致しません。動画と抽出画像は Work With Sounds / La Fonderie の [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) 素材です。[クレジットと加工内容](../VIDEO_CREDITS.md) を参照してください。

```bash
python scripts/prepare_frames.py
```

[抽出スクリプト](../scripts/prepare_frames.py) は原本の SHA-256 を検証し、注釈にあるゼロ始まりのフレーム番号だけを FFmpeg で BGR24 に復号します。Pillow で学習用を JPEG 品質94、残りを95で保存し、全画像を注釈内の SHA-256 と照合します。既存画像も検証します。Linux の FFmpeg 7.1.6 と Pillow 13.0.0 では元の50枚すべてとバイト単位で一致しました。不一致では処理を停止します。原本の版、デコーダ、JPEG エンコーダの違いを確認してください。

| 目的 | 録画内の時間 | 画像 | 正解枠 | 注釈 |
|---|---:|---:|---:|---|
| 学習 | 0秒以上9秒未満 | 29 | 116 | [train](../data/annotations/capping_train_reviewed.json) |
| 検証・閾値校正 | 9.8〜12.7秒 | 6 | 22 | [validation](../data/annotations/capping_manual_validation.json) |
| 既知データでの回帰確認 | 13.5秒以降 | 15 | 18 | [旧test](../data/annotations/capping_manual_test.json) |

時間帯の間には未使用区間を設けました。各区間に同じ4本が映るため、これは特定環境への適応実験です。画像の変換や時間帯の分割で個体数は増えません。別ラインの性能を調べるには、撮影単位で分離した新しい動画と正解データが必要です。

## 2. 教師を学習し、Dense4 に蒸留する

下記は元の実験に合わせた Linux x86-64、CPU 版 PyTorch の例です。推論用依存パッケージを入れた環境に PyTorch を追加します。

```bash
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python scripts/train_bottlenet_v2.py --variant standard --augmentation strong --name local_teacher
python scripts/train_tiny5k.py --variant dense4 --teacher models/v2/local_teacher.pt --name local_dense4
python scripts/export_tiny5k.py models/v3/local_dense4.pt
```

両方とも入力は 512×192、バッチは6、CPU 2スレッド、乱数シードは 20270101 です。[教師](../scripts/train_bottlenet_v2.py) は初期学習率 0.0015 で180エポック、[Dense4](../scripts/train_tiny5k.py) は 0.003 で240エポック学習し、20エポック目から重みの量子化を学習に反映します。教師が見るのは学習29枚を変換した画像です。検証6枚で各チェックポイントを比較し、量子化後の検出結果を使って Dense4 を選びます。

[書き出し処理](../scripts/export_tiny5k.py) は、量子化を反映した PyTorch の出力と実際の `.bin` を読み込んだ推論器の出力を検証6枚で比較します。校正前のモデルは `models/v3/local_dense4.bin`、各段階の記録は `reports/v2/small/` と `reports/v3/cnn/` に残ります。

## 3. 通過イベントを使って閾値を決める

```bash
python scripts/run_tiny5k_validation.py --candidate-id local_dense4 --mode tiny5k --model models/v3/local_dense4.bin
```

[校正処理](../scripts/calibrate_tiny5k.py) は追跡状態を再現するため冒頭の318フレームを順番に処理し、検証区間に含まれる2件の通過と6フレームの検出を採点します。[事前に決めた閾値](../configs/v3/protocol.json) を比較し、通過イベント F1、計数の絶対誤差、検出 F1、閾値の高さの順に選びます。旧testや全編の結果を校正に使いません。

- 推論用モデルは `models/v3/calibrated/local_dense4.bin` です。更新されるのは既定の閾値とチェックサムです。
- 対応設定は `configs/v3/candidates/local_dense4.json`、選択の記録は `reports/v3/validation/local_dense4_calibration.json` です。
- 公開版は閾値約0.35、4,422バイト、SHA-256 は `39c3cba5384c40cdc51902c86a3ba7b52a10369512a088c437ce8d073f6c6150` です。異なる CPU やライブラリで再学習すると、同じシードでも結果が変わる場合があります。

## 4. 既知の動画と静止画で再確認する

```bash
python scripts/run_video.py data/raw/capping.webm --config configs/v3/candidates/local_dense4.json --output demo/local_dense4 --no-video
python scripts/evaluate.py --predictions demo/local_dense4/results.json --events-gt data/annotations/capping_events_gt.json --split all --no-sampled-tracking --output reports/local_dense4/events.json
python scripts/evaluate_v2_images.py --config configs/v3/candidates/local_dense4.json --annotations data/annotations/capping_manual_test.json --mode tiny5k --scope known_recording_regression --output reports/local_dense4/stills.json
```

公開版の全517フレームでは、[通過の正解](../data/annotations/capping_events_gt.json) 4件に対して4件が一致しました。時刻差は±0.25秒以内、ライン方向と法線方向の位置差はいずれも80画素以内を条件に一対一で対応付けます。旧testの JPEG 15枚では正解18枠中9枠を検出し、誤検出0、検出 F1 は66.67%、AP50 は81.59%です。静止画の AP50 は低い閾値から集めた候補で計算するため、動画の運用閾値で絞り込んだ後の AP と区別してください。

## 任意の ONNX 出力

```bash
python -m pip install onnx==1.24.0 onnxruntime==1.32.0
python scripts/export_tiny5k_onnx.py models/v3/calibrated/local_dense4.bin
```

`models/v3/interop/local_dense4_dequantized.onnx` に、校正済みモデルから復号した FP32 のネットワークを書き出します。検証6枚で出力を照合します。ONNX は互換性確認用で、5,000バイト以内という制約は推論用の `.bin` に適用しています。
