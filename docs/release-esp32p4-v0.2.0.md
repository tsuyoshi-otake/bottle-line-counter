**ESP32-P4で動くボトルカウンターを高速化しました。** 2コアのESP Emulatorで、入力画像の読み込みから計数までが仮想時間換算で11.48 FPSから25.31 FPSに向上しました。モデルは4,422バイトのままです。

[新しい縦動画](https://github.com/tsuyoshi-otake/bottle-line-counter/releases/download/esp32p4-v0.2.0/bottle-esp32p4-demo.mp4) · [実行手順とソース](https://github.com/tsuyoshi-otake/bottle-line-counter/tree/esp32p4-v0.2.0/firmware/esp32p4) · [計測ログと集計](https://github.com/tsuyoshi-otake/bottle-line-counter/tree/esp32p4-v0.2.0/firmware/esp32p4/evidence)

| 2コア、1枚あたりの仮想時間 | v0.1.0 | v0.2.0 |
|---|---:|---:|
| 推論 | 83.15 ms | 39.44 ms |
| 読込から追跡・計数まで | 87.07 ms | 39.50 ms |
| 処理速度 | 11.48 FPS | **25.31 FPS** |
| 正解との通過一致 | 4/4本 | 4/4本 |

畳み込みの計算を4画素ずつまとめ、入力の変換も2コアで分担します。フラッシュにあるRGB画像を直接参照し、後段の特徴マップに入力の作業領域を再利用しました。旧版の出力と比較して、全104枚、441件の検出候補の座標・信頼度と通過イベント4件がUARTの出力精度で一致しました。

### ビルドせずに実行する

`esp32p4-replay-v0.2.0.zip` を展開し、[ESP Emulator 1.7.0](https://github.com/espressif/esp-emulator/releases/tag/v1.7.0) をPATHに入れてから次を実行します。

```bash
esp-emu --chip esp32p4 --firmware replay-2.bin --psram-size 32M \
  --timeout 3600s --exit-on P4_RUN_FINISHED --fail-text 'Rebooting...'
```

`RESULT frames=104 core0_groups=1352 core1_groups=1352 count=4` のあとに `P4_RUN_FINISHED` が出れば完了です。ZIPはエミュレーター専用です。16 MiBを超える領域を読み込むため、ESP-IDFの実験的な32ビットフラッシュマッピング設定を使っています。

**検証範囲**　学習にも使った既知の動画を毎秒5枚抽出し、処理結果を元映像の時間軸で再生します。仮想時間の値から実機のFPSは確定できません。カメラ入力、実機の速度、別のラインでの精度は未確認です。

独自コードとモデルはMITです。画像と動画には [Capping machine in action](https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm)（Work With Sounds / La Fonderie、[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)）を使用し、抽出・切り抜き・縮小後に検出枠、追跡ID、速度比較を追加しました。ZIPに第三者の権利表示を同梱しました。
