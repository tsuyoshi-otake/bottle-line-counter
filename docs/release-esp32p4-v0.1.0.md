**ESP32-P4向けのC版と、ビルドせずに試せるエミュレーター用イメージを公開しました。** 4,422バイトのDense4モデルで工場の実写映像を解析し、ボトルの検出、ID追跡、計測線の通過判定までをP4用コードで実行します。

[実行手順とCソース](https://github.com/tsuyoshi-otake/bottle-line-counter/tree/esp32p4-v0.1.0/firmware/esp32p4) · [計測CSV](https://github.com/tsuyoshi-otake/bottle-line-counter/blob/esp32p4-v0.1.0/firmware/esp32p4/evidence/samples.csv) · [集計と正解照合](https://github.com/tsuyoshi-otake/bottle-line-counter/blob/esp32p4-v0.1.0/firmware/esp32p4/evidence/summary.json)

- **esp32p4-replay-v0.1.0.zip** を展開し、[ESP Emulator 1.7.0](https://github.com/espressif/esp-emulator/releases/tag/v1.7.0) がPATHにある状態で下のコマンドを実行してください。実機書き込み用のイメージではありません。
- **bottle-esp32p4-demo.mp4** は、2コアでの処理結果を原映像の時間軸に合わせた無音の縦動画です。スマホで確認できます。
- **SHA256SUMS** はZIPとMP4のハッシュです。コード・モデルはMIT、画像素材と動画はCC BY 3.0です。ZIPにはリンク済みライブラリの権利表示も同梱しています。

```bash
esp-emu --chip esp32p4 --firmware replay-2.bin --psram-size 32M \
  --timeout 3600s --exit-on P4_RUN_FINISHED --fail-text 'Rebooting...'
```

`RESULT frames=104 core0_groups=1352 core1_groups=1352 count=4` の後に `P4_RUN_FINISHED` が出れば完了です。

| 各104枚×2回 | 1コアで推論 | 2コアで推論 |
|---|---:|---:|
| 推論時間（仮想時間の平均） | 160.09 ms | 83.15 ms |
| 読込から計数まで（仮想時間換算） | 6.10 FPS | 11.48 FPS |
| ホストPCの実時間（起動・終了込み） | 0.89 FPS | 0.91 FPS |
| 各回の通過一致 | 4/4本 | 4/4本 |

入力は既知の録画から毎秒5枚を切り出したRGB画像です。仮想時間の推論は2コアで1.93倍になりました。15 FPSの目標は未達です。実機の性能、カメラ取り込み、別ラインでの計数精度は未検証です。

映像は [Capping machine in action](https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm)（Work With Sounds / La Fonderie、[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)）を抽出・縮小・切り抜きし、デモ動画に検出枠と通過情報を重ねました。
