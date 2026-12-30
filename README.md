# ftcn-ocr

`lithium0003/findtextCenterNet` の ONNX モデル（`TextDetector.onnx` / `TransformerEncoder.onnx` / `TransformerDecoder.onnx`）を Linux ネイティブの Vulkan コンピュート（`libvulkan.so.1` の動的ロードと純 Go SPIR-V 1.6 生成）で実行する日本語 OCR コマンドラインツールです。

外部 Go モジュール依存はなく、ビルド時の Vulkan SDK・ROCm SDK・ONNX Runtime も不要です。

## 動作要件

- Linux（x86-64）および動作する Vulkan 1.3 以上対応ドライバ（`libvulkan.so.1`）
- ビルド時：Go 1.27.5 以上、C コンパイラ（`gcc` 等、`libvulkan.so.1` 動的ロード用の CGo に使用）
- モデル取得時：`uv`（`uvx hf download` を使用する場合）

対応する入力画像形式は JPEG / PNG / GIF（JPEG の EXIF Orientation に対応）です。

## セットアップ

### 1. バイナリのインストール

```bash
go install github.com/sasasin/ftcn-ocr/cmd/ftcn-ocr@latest
```

このリポジトリを手元でクローンしてインストールする場合は、次のように実行します。

```bash
go install ./cmd/ftcn-ocr
```

### 2. モデルのダウンロード

必要なモデルファイル 3 つをローカルディレクトリ（ここでは `./models`）へ取得します。`CodeDecoder.onnx` は使用しないため不要です。

```bash
uvx hf download lithium0003/findtextCenterNet \
  TextDetector.onnx \
  TransformerEncoder.onnx \
  TransformerDecoder.onnx \
  --local-dir ./models
```

### 3. 環境確認

Vulkan デバイスの初期化と必須モデルファイルの存在を確認します。

```bash
ftcn-ocr --doctor --model-dir ./models
```

## 画像 OCR 手順例

### 基本実行

単一画像または複数画像を引数に渡します。モデルは `--model-dir` で指定するほか、環境変数 `FTCN_OCR_MODEL_DIR` でも指定できます（未指定時は実行ファイルと同じディレクトリを参照します）。

```bash
ftcn-ocr --model-dir ./models page001.png
```

環境変数を使う場合や、複数画像をまとめて処理する場合は次のとおりです。

```bash
export FTCN_OCR_MODEL_DIR="$PWD/models"
ftcn-ocr page001.jpg page002.png page003.gif
```

### 出力先と上書きの指定

既定では入力画像と同じディレクトリに `<画像ファイル名>.json` と `<画像ファイル名>.txt` を出力します。既存ファイルがある場合は `<画像ファイル名>.1.json` のように連番を付けて保存します。

```bash
ftcn-ocr --output-dir ./out --override page001.png
```

### よく使うオプションの例

```bash
# ルビを付けず、テキストファイル（.txt）も出さずに JSON だけ出力する
ftcn-ocr --no-ruby --no-text --output-dir ./out page001.png

# ルビ制御文字（U+FFF9〜U+FFFB）をそのまま出力する
ftcn-ocr --raw-output page001.png

# 入力画像を縮小し、検出閾値・裏写り除去閾値を調整し、処理時間の詳細を表示する
ftcn-ocr --resize 0.8 --detect-cut-off 0.4 --blank-cutoff 15.0 -v page001.png
```

### オプション一覧

| オプション | 説明 |
| --- | --- |
| `--model-dir PATH` | ONNX モデルのあるディレクトリ（既定: `FTCN_OCR_MODEL_DIR` または実行ファイルと同ディレクトリ） |
| `--engine-dir PATH` | `--model-dir` のエイリアス |
| `--config-dir PATH` | `*.config` のあるディレクトリ（既定: `--model-dir` と同じ） |
| `--output-dir PATH` | 出力ディレクトリ（`path.config` より優先） |
| `--override` | 既存の出力ファイルを上書き（`path.config` より優先） |
| `--resize FLOAT` | 入力画像の拡大縮小倍率（既定: `param.config` または `1.0`） |
| `--detect-cut-off FLOAT` | 文字検出の閾値（既定: `param.config` または `0.35`） |
| `--blank-cutoff FLOAT` | 裏写り除去の閾値（既定: `param.config` または `20.0`） |
| `--no-ruby` | ルビ文字列を出力しない（`output_ruby:0` と同じ） |
| `--raw-output` | ルビ制御文字（`U+FFF9`〜`U+FFFB`）をそのまま出力 |
| `--no-text` | `.txt` ファイルを出力しない（`output_text:0` と同じ） |
| `-v`, `--verbose` | 各段の処理時間などの詳細ログを stderr に表示 |
| `-j N`, `--workers N` | 互換オプション（単一 GPU キューで逐次実行） |
| `--restart-after N` | 互換オプション（無視） |
| `--doctor` | Vulkan デバイスと必須モデルの存在を確認 |

## 設定ファイル（任意）

`--config-dir`（既定は `--model-dir`）に `bunkoOCR` 互換の `param.config`・`ruby.config`・`path.config` を置くと読み込みます。CLI オプションを指定した項目は CLI の値が優先されます。

`param.config` に含まれる Windows 専用キー（`use_TensorRT`、`use_CUDA`、`use_DirectML`、`DML_GPU_id`、`use_OpenVINO`、`autostart`）は無視されます（`-v` 指定時のみ stderr に表示します）。

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

Third-party source code, ABI definitions, constants, and specification-derived implementations included in or referenced by this repository are documented with their upstream revisions and license texts in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
