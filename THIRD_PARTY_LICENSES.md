# ライセンスと依存関係

本プロジェクトが作成したコード、解説文、学習済みの検出器5種とDense4のONNX出力は [MIT](LICENSE) です。各重みの由来とハッシュを [モデル台帳](models/registry.json) に記録しました。デモ映像・切り抜き・注釈・写真は [映像クレジット](VIDEO_CREDITS.md) と [データセットの条件](DATASET_LICENSES.md) に従います。

## モデル

- [tiny-vision](https://github.com/tsuyoshi-otake/tiny-vision) の整数オーバーフローを利用するアイデアを参照しました。コードや事前学習済みの重みは取り込んでいません。tiny-visionに含まれる学習済みモデルの条件は同プロジェクトのREADMEを参照してください。
- この配布版のDense4の教師モデルは、学習区間の29枚から本プロジェクトで学習しました。YOLOX、Ultralytics、Grounding DINO、SAMなどの重みは配布物に含めていません。
- 追跡・通過判定は独自実装です。ESP-DLとESP-NNは移植検討用の資料です。

## 実行環境

依存ライブラリと実行ファイルは各配布元から別途インストールします。各パッケージの付属ライセンスと同梱ライブラリの権利表示を保持してください。

| 用途 | 依存関係と主なライセンス |
|---|---|
| 数値計算・画像処理 | NumPy / SciPy はBSD系、[OpenCV](https://opencv.org/license/) はApache-2.0、opencv-pythonのパッケージングはMIT |
| Webアプリ | FastAPIはMIT、Uvicorn / psutilはBSD-3-Clause、python-multipartはApache-2.0 |
| 画像の入出力 | Pillow 13はMIT-CMU。図版出力に利用するNoto Sans CJKはSIL OFL 1.1、動画内のDejaVu SansはDejaVuの配布条件に従います。フォント本体は同梱していません |
| 学習・変換 | [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) はBSD系およびバンドル別条件、scikit-learn / threadpoolctlはBSD-3-Clause、ONNXはApache-2.0、ONNX RuntimeはMIT |
| テスト | pytestとTrackEval配布版はMIT、HypothesisはMPL-2.0、httpxはBSD-3-Clause、pycocotoolsはFreeBSD |
| 動画 | [FFmpeg](https://ffmpeg.org/legal.html) の適用条件はビルドオプションにより異なります。ここではlibx264対応の外部コマンドを利用します。FFmpegやx264の実行ファイルは再配布していません |

配布アプリに第三者の実行ファイルを組み込む場合、ライブラリ、コーデック、特許の条件は配布先と利用形態に応じて別途確認してください。

## ESP32-S3・ESP32-P4 版の配布物

[ESP32-S3 向けリリース](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/tag/esp32s3-v0.1.0) と [ESP32-P4 向けリリース](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/tag/esp32p4-v0.2.0) の独自コードとDense4モデルはMITです。フラッシュイメージに含まれる104枚のRGB画像とデモ動画には[原映像のCC BY 3.0](VIDEO_CREDITS.md)が適用されます。再配布時はZIP内のライセンス表示も保持してください。

- [ESP-IDF v6.1.1](https://github.com/espressif/esp-idf/tree/v6.1.1) のリンク済みコンポーネントはApache-2.0、FreeRTOSはMITなど、各コンポーネントの条件に従います。ブートローダーとアプリについて、esp-idf-sbomで生成した著作権表示・ライセンス一覧をZIP内の `licenses/` に収めました。複数から選択できる場合はApache-2.0を優先しました。
- ツールチェーンは今回の自動集計の対象外だったため、Picolibc、Newlib、GCCランタイムのライセンスと例外条項を別途同梱しました。ライセンス一覧はビルド時の構成に基づきます。
- [ESP Emulator v1.7.0](https://github.com/espressif/esp-emulator/releases/tag/v1.7.0) は外部の実行ツールです。エミュレーター本体、SDK一式、コンパイラーはZIPに含みません。
