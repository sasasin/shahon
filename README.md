# shahon

`lithium0003/findtextCenterNet` の ONNX モデル（`TextDetector.onnx` / `TransformerEncoder.onnx` / `TransformerDecoder.onnx`）を Linux ネイティブの Vulkan コンピュート（`libvulkan.so.1` の動的ロードと純 Go SPIR-V 1.6 生成）で実行する日本語 OCR コマンドラインツールです。

外部 Go モジュール依存はなく、ビルド時の Vulkan SDK・ROCm SDK・ONNX Runtime も不要です。

## 動作要件

- Linux（x86-64）および動作する Vulkan 1.3 以上対応ドライバ（`libvulkan.so.1`）
- Subgroup Size 32（Wave32 / Warp 32）および Buffer Device Address / Vulkan Memory Model / Synchronization2 等に対応した GPU（非対応環境では起動時に不足機能を表示して終了）
  - `VK_KHR_cooperative_matrix`（FP16 `16×16×16 → FP32`）対応 GPU では FP16 経路を自動選択し、非対応 GPU では自動で FP32 経路へフォールバック
  - 一次検証環境：AMD Radeon AI PRO R9700（RDNA 4）＋ Mesa RADV
- ビルド時：Go 1.24 以上、C コンパイラ（`gcc` 等、`libvulkan.so.1` 動的ロード用の CGo に使用）
- モデル取得時：`uv`（`uvx hf download` を使用する場合）

対応する入力画像形式は JPEG / PNG / GIF（JPEG の EXIF Orientation に対応）です。

## セットアップ

### 1. バイナリのインストール

```bash
go install github.com/sasasin/shahon/cmd/shahon@latest
```

このリポジトリを手元でクローンしてインストールする場合は、次のように実行します。

```bash
go install ./cmd/shahon
```

### 2. モデルのダウンロード

必要なモデルファイル 3 つを `uvx hf download` で取得します。`CodeDecoder.onnx` は使用しないため不要です。

```bash
uvx hf download lithium0003/findtextCenterNet \
  TextDetector.onnx \
  TransformerEncoder.onnx \
  TransformerDecoder.onnx
```

`shahon` は Hugging Face の既定キャッシュ（`$HF_HOME/hub` または `~/.cache/huggingface/hub`）を自動探索します。任意のディレクトリに置く場合は `--local-dir ./models` 等で保存し、環境変数 `SHAHON_MODEL_DIR` または `--model-dir` で指定してください。

### 3. 環境確認

Vulkan デバイスの初期化と必須モデルファイルの存在を確認します。

```bash
shahon --doctor
```

## 画像 OCR 手順例

### 基本実行

単一画像または複数画像を引数に渡します。モデルは Hugging Face キャッシュから自動探索されます。任意のディレクトリを使う場合は `--model-dir` または環境変数 `SHAHON_MODEL_DIR` で指定してください。

```bash
shahon page001.png
```

任意のディレクトリに置いたモデルを使う場合や、複数画像をまとめて処理する場合は次のとおりです。

```bash
shahon --model-dir ./models page001.png
export SHAHON_MODEL_DIR="$PWD/models"
shahon page001.jpg page002.png page003.gif
```

### 出力先と上書きの指定

既定では入力画像と同じディレクトリに `<画像ファイル名>.json` と `<画像ファイル名>.txt` を出力します。既存ファイルがある場合は `<画像ファイル名>.1.json` のように連番を付けて保存します。

```bash
shahon --output-dir ./out --override page001.png
```

### よく使うオプションの例

```bash
# ルビを付けず、テキストファイル（.txt）も出さずに JSON だけ出力する
shahon --no-ruby --no-text --output-dir ./out page001.png

# ルビ制御文字（U+FFF9〜U+FFFB）をそのまま出力する
shahon --raw-output page001.png

# 入力画像を縮小し、検出閾値・裏写り除去閾値を調整し、処理時間の詳細を表示する
shahon --resize 0.8 --detect-cut-off 0.4 --blank-cutoff 15.0 -v page001.png

# 書籍 1 冊分を傾き補正しつつ OCR し、ノンブル・柱を自動除去して連結テキストも出力する
shahon --deskew --strip-folio --output-dir ./out --merge-text ./out/book.txt --folio-report - page*.jpg

# 既存の出力 JSON を使って GPU を起動せずにドライラン・モード切替を行う
shahon --strip-folio --dry-run ./out/*.json
shahon --strip-folio-mode folio --folio-json mark --folio-suffix .clean ./out/*.json
```

### オプション一覧

| オプション | 説明 |
| --- | --- |
| `--model-dir PATH` | ONNX モデルのあるディレクトリ（既定: `SHAHON_MODEL_DIR`、Hugging Face キャッシュ自動探索、または実行ファイルと同ディレクトリ） |
| `--engine-dir PATH` | `--model-dir` のエイリアス |
| `--config-dir PATH` | `*.config` のあるディレクトリ（既定: 解決されたモデルディレクトリ、または実行ファイルと同ディレクトリ） |
| `--gpu SPEC` | 使用する Vulkan GPU（デバイス番号または名称の部分一致。既定: `SHAHON_GPU` または自動選択） |
| `--output-dir PATH` | 出力ディレクトリ（`path.config` より優先） |
| `--override` | 既存の出力ファイルを上書き（`path.config` より優先） |
| `--resize FLOAT` | 入力画像の拡大縮小倍率（既定: `param.config` または `1.0`） |
| `--detect-cut-off FLOAT` | 文字検出の閾値（既定: `param.config` または `0.35`） |
| `--blank-cutoff FLOAT` | 裏写り除去の閾値（既定: `param.config` または `20.0`） |
| `--deskew` | OCR 前に画像の傾きを自動検知・補正する |
| `--deskew-max-angle FLOAT` | 自動傾き補正の最大検知角度（度、`0.5`〜`25.0`、既定: `10.0`） |
| `--no-ruby` | ルビ文字列を出力しない（`output_ruby:0` と同じ） |
| `--raw-output` | ルビ制御文字（`U+FFF9`〜`U+FFFB`）をそのまま出力 |
| `--no-text` | `.txt` ファイルを出力しない（`output_text:0` と同じ） |
| `--strip-folio` | 全ページ横断でノンブル・柱を自動除去する（既定モード: `both`） |
| `--strip-folio-mode MODE` | 除去対象モード（`both` / `folio` / `head` / `margin`） |
| `--strip-margin SPEC` | 強制除外マージン（% 指定。例: `top=6,bottom=8`、`6,0,8,0`） |
| `--folio-json MODE` | 除去結果の JSON 反映方法（`remove` / `mark` / `keep`、既定: `remove`） |
| `--folio-suffix STR` | 出力ファイル名の拡張子前に付けるサフィックス（例: `.clean`） |
| `--folio-min-pages N` | 自動判定の最小出現ページ数（`0` で自動） |
| `--folio-report PATH` | 除去レポートの出力先（`-` で標準出力） |
| `--merge-text PATH` | 全ページのテキストをページ順に連結して 1 ファイルに出力 |
| `--page-sep STR` | `--merge-text` のページ区切り（既定: `\n\n`、`\n`/`\t`/`\f` に対応） |
| `--dry-run` | ファイルを書き出さず、除去レポートのみ表示 |
| `-v`, `--verbose` | 各段の処理時間などの詳細ログを stderr に表示 |
| `-j N`, `--workers N` | 実行モード／CPU ワーカー数（既定: `0` 自動ストリーミング並列、`1` 逐次・省メモリ、`N>=2` CPU ワーカー上限） |
| `--restart-after N` | 互換オプション（無視） |
| `--doctor` | Vulkan デバイスと必須モデルの存在を確認 |
| `--version` | バージョン情報を表示 |

位置引数がすべて `.json` ファイルの場合は、GPU を起動せず既存の OCR 出力 JSON を直接読み込んでノンブル・柱除去およびテキスト連結を行います。隣接する同名の元画像ファイルがあれば、画像寸法を自動取得して正規化座標の計算に使用します。

### 環境変数

| 環境変数 | 説明 |
| --- | --- |
| `SHAHON_MODEL_DIR` | ONNX モデルのあるディレクトリ（`--model-dir` 未指定時に参照。未指定時は Hugging Face キャッシュを自動探索） |
| `HF_HOME` | Hugging Face キャッシュ基点ディレクトリ（`$HF_HOME/hub` を自動探索） |
| `SHAHON_GPU` | 使用する Vulkan GPU の番号または名称の部分一致（`--gpu` 未指定時に参照） |
| `SHAHON_PRECISION` | 計算精度モード（`auto`（既定） / `fp32` / `fp16_coop` / `fp8_coop`） |

## 設定ファイル（任意）

`--config-dir`（既定は `--model-dir`）に `bunkoOCR` 互換の `param.config`・`ruby.config`・`path.config` を置くと読み込みます。CLI オプションを指定した項目は CLI の値が優先されます。

`param.config` に含まれる Windows 専用キー（`use_TensorRT`、`use_CUDA`、`use_DirectML`、`DML_GPU_id`、`use_OpenVINO`、`autostart`）は無視されます（`-v` 指定時のみ stderr に表示します）。

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

Third-party source code, ABI definitions, constants, and specification-derived implementations included in or referenced by this repository are documented with their upstream revisions and license texts in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
