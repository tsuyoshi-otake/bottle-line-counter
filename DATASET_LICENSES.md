# データセットと注釈

[素材台帳](data/manifest.json) に取得元、原著作者、ライセンス、取得日、利用条件、バイト数とSHA-256を収録しています。コード・重みは [MIT](LICENSE) です。各原画像の条件は以下のとおりです。

## 学習・校正・デモ

[Capping machine in action](https://commons.wikimedia.org/wiki/File:Capping_machine_in_action.webm) — Work With Sounds / La Fonderie、[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。原本を抽出・JPEG化し、検出枠と通過時刻を付与しました。Cappingの画像と付随する注釈はCC BY 3.0で扱います。[映像クレジット](VIDEO_CREDITS.md) を保持してください。

29枚の学習区間、6枚の校正区間、15枚の旧テスト区間を使いました。3区間には同じ個体が登場します。時刻の正解は推論を参照せず原映像からAIアシスタントが目視した単一の注釈です。複数の人による検収は行っていません。元ファイルとJPEGの対応、ハッシュ、COCO形式のアノテーションは [data/annotations](data/annotations) にあります。過去の確認用グリッド画像や一時ファイルは配布対象外です。

## 異なる撮影条件の静止画

[8枚の出典・著作者・条件](reports/v2/data/IMAGE_CREDITS.md) と [写真別の台帳](reports/v2/data/fresh_stills_sources.json) を参照してください。各原画像とその画像に付随する注釈は、対応するCC BY-SA 3.0または4.0の条件で管理します。写真の原本はGitに含めていません。評価対象の8枚は学習にも閾値選択にも使っていません。過去に評価で参照した既知の素材です。

任意の `python scripts/download_v2_images.py` は評価8枚のほか、調査した候補6枚も取得し、各ハッシュを確認します。候補6枚は学習に使っていません。追加素材の出典は [調査台帳](reports/v2/data/acquisition_manifest.json) に記録しています。

## 選定理由

デモと同じ透明ボトル、反射、キャップ、搬送装置、カメラ位置を再現でき、原著作者と配布条件が追えるため、今回の学習にはCappingだけを使用しました。公開データセットの候補と個別の見送り理由は素材台帳の `rejected_public_datasets` を参照してください。この選択は同一設備への適応を優先したもので、新しい製造ラインでの精度保証には使えません。
