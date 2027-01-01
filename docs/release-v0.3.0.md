# Bottle Line Counter 0.3.0

製造ラインの透明ボトルを検出・追跡し、計測線を指定方向に通過したときだけ加算します。

- スマートフォンから見る場合は **bottle-line-counter-5kb-mobile.mp4** を開いてください。横長の比較動画は **bottle-line-counter-5kb.mp4** です。いずれも実際の推論結果を重ねた音声なしのH.264映像です。
- 採用モデル **cnn_dense4.bin** は4,422バイトです。ほかの4つのbinは比較実験用です。**cnn_dense4_dequantized.onnx** はFP32に展開した互換性確認用です。
- [セットアップと動作原理](https://github.com/tsuyoshi-otake/bottle-line-counter#使い方) · [ESP32-P4への移植試算](https://github.com/tsuyoshi-otake/bottle-line-counter/blob/main/docs/esp32-p4.md)

既知の動画1本の通過4件が一致しました。別ラインの精度とESP32-P4での実効速度は未検証です。

コードと本プロジェクトで学習した重みはMIT。映像は [Capping machine in action](https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm) by Work With Sounds / La Fonderie, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。音声削除、リサイズ、レイアウト変更、枠・ID・計測線・計数情報の追加を行っています。素材の著作者による推奨を意味しません。
