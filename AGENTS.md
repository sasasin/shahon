# AGENTS.md

`ftcn-ocr` で作業するエージェント向けの前提・制約・検証手順です。

## 1. プロジェクト前提と非目標

- **対象特化**: `lithium0003/findtextCenterNet` 互換の 3 ONNX モデル（`TextDetector.onnx`, `TransformerEncoder.onnx`, `TransformerDecoder.onnx`）による日本語 OCR 単一バイナリ CLI（Ubuntu 26.04 Linux ネイティブ、AMD Radeon AI PRO R9700 + Mesa RADV Vulkan を一次ターゲット）。
- **`CodeDecoder.onnx` 非使用**: 元の `OCRengine.cpp` で出力が未使用のため省略。
- **元コードのタイポ修正版を採用**: `cy - h / 2`、`log(p1097)`、`float p_code`。
- **外部 Go 依存ゼロ**: `go.mod` に外部モジュールを追加しない。
- **ビルド時 SDK 不要**: Vulkan SDK ヘッダ・glslc・ROCm SDK・ONNX Runtime を使わず、動的ロード（`dlopen("libvulkan.so.1")`）と純 Go SPIR-V 1.6 直接生成を維持する。
- **入力画像形式**: Go 標準ライブラリのみで読める `JPEG` / `PNG` / `GIF`（＋自前 EXIF Orientation 回転）を対象とし、`WebP` / `TIFF` は扱わない。
- **CLI / 設定互換**: `param.config` / `ruby.config` / `path.config` の読み込み互換と主要 CLI フラグ上書きを提供。Windows 専用キー（`use_TensorRT` 等）は無視（`-v` 時のみ表示）。モデルディレクトリは `--model-dir`（環境変数 `FTCN_OCR_MODEL_DIR`、既定は実行ファイルと同ディレクトリ）。

## 2. リポジトリ構成

- `cmd/ftcn-ocr`: 単一バイナリ CLI エントリポイント（`--doctor`、設定読み込み・上書き、画像バッチ処理）
- `internal/vk`: `libvulkan.so.1` 動的ローダ（`sinference` `27ca231~1` 由来）
- `internal/spirv`: 純 Go SPIR-V 1.6 ビルダー・IR・ONNX コンピュートカーネル群（`sinference` `27ca231~1` 由来）
- `internal/textline`: `bunkoOCR-windows/textline_detect` 由来の純 Go・ロックフリーな行グループ化・ルビ対応付け・ブロック分割実装
- `internal/onnx`: 純 Go Protobuf / ONNX パーサ・静的シェイプ推論・BN 折り込み・定数折り込み（28 オペレータ対応）
- `internal/engine`: Vulkan 静的メモリアリーナ・重みパッキング・事前記録コマンドバッファによる ONNX グラフ実行器、精度モード解決 (`precision.go`)、10 ns `GPUProfiler` と RADV 静的統計 (`gpu_profiler.go`)
- `internal/imgutil`: Go 標準ライブラリによる JPEG / PNG / GIF デコードと自前 EXIF Orientation 回転、リサイズ
- `internal/config`: `param.config` / `ruby.config` / `path.config` 互換ローダ・ルビ整形・出力パス解決
- `internal/ocr`: タイル分割検出・NMS・`textline` 連携・Transformer 反復デコード・JSON/TXT 出力、軽量ステージ別プロファイラ (`profile.go`)、ルーン単位 CER 計測 (`cer.go`)
- `internal/folio`: 全ページ横断のノンブル・柱自動検出と除去、JSON/テキスト後処理
- `tools/oracle`: CPU オラクル（PEP 723 `uv run`、推論バイナリ本体からは非依存）
- `tools/verify`: 排他ロック付き品質ゲート・ベンチマーク・差分集計ランナー（ログ保存先: `verifylogs/`）

## 3. 検証コマンド

```bash
# 高速チェック（モデル・GPU 不要）
go run ./tools/verify gate --fast

# フル品質ゲート（GPU + 実モデル + CPU オラクル差分 + testdata）
go run ./tools/verify gate

# 実データベンチマーク（既定はクリーン計測: FTCN_OCR_GPUPROF=0）
go run ./tools/verify bench --pages 20

# 10 ns GPUProfiler + RADV 静的統計プロファイル
go run ./tools/verify bench --prof --pages 3

# 集計・過去ラン比較
go run ./tools/verify report
go run ./tools/verify report --diff verifylogs/<base> verifylogs/latest

# オラクル確認（uv 使用）
uv run tools/oracle/oracle.py --help
```

モデルディレクトリは `FTCN_OCR_MODEL_DIR`（既定 `./models`）で指定可能です。`tools/verify` は起動時にリポジトリ直下の `.env`（`.gitignore` 対象）が存在すれば自動読み込みするため、ローカルのモデル・データセットパス（`FTCN_OCR_MODEL_DIR`, `FTCN_OCR_TESTDATA_DIR`, `FTCN_OCR_BENCH_DIR`, `FTCN_OCR_REAL_PAGES_DIR`, `FTCN_OCR_GOLDEN_DIR`）は `.env` に配置します。

## 4. GPU・テスト・品質ルール

- **GPU テストは直列実行し、必ず `-count=1` を付ける。**
- `power1_cap`（基準計測 `275 W`）を明示指示なく変更しない。
- 性能比較は同一 `power1_cap`・クリーン条件（`FTCN_OCR_GPUPROF=0`）同士で行い、`GPUProfiler` で `Overflow=true` が出た計測は比較に使わない。
- GPU または実モデルを必要とするテストの冒頭には `if testing.Short() { t.Skip(...) }` を入れる。
- 数値精度・品質ゲート（`go run ./tools/verify gate` 全 9 ステップ）:
  - 二段オラクル: 純 FP32 経路（`TestRealModelsMatchCPUOracleFP32`、`max_abs_diff < 1e-3`, `rmse < 1e-4`, `cos >= 0.999999`, `-inf` 位置完全一致）と既定精度経路（`TestRealModelsMatchCPUOracleDefault`）
  - 公式 `testdata` 3 件の `.txt` 完全一致・`.json` 構造/フラグ一致・座標差 `<= 3.0 px`
  - ルビ付き実ページ PNG の CPU オラクル基準テキスト完全一致（ローカルの `FTCN_OCR_REAL_PAGES_DIR` および `verifylogs/golden/real_png/` 存在時）
  - `verify bench` は `FTCN_OCR_GOLDEN_DIR`（既定 `verifylogs/golden/book`）存在時に自動 CER 照合を行い、`FTCN_OCR_MAX_CER`（既定 `0.0`）超過で即 FAIL する
- 第三者由来のコード・定数・仕様準拠実装を変更した場合は `THIRD_PARTY_NOTICES.md` を更新する。
- `README.md` には開発状況・マイルストーン番号・歴史的経緯を書かない。
- `push`・PR 作成・マージは明示指示があるときにのみ実施する。
