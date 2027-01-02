# AGENTS.md

`shahon` で作業するエージェント向けの前提・制約・検証手順です。

## 1. プロジェクト前提と非目標

- **対象特化**: `lithium0003/findtextCenterNet` 互換の 3 ONNX モデル（`TextDetector.onnx`, `TransformerEncoder.onnx`, `TransformerDecoder.onnx`）による日本語 OCR 単一バイナリ CLI（Ubuntu 26.04 Linux ネイティブ、AMD Radeon AI PRO R9700 + Mesa RADV Vulkan を一次ターゲット）。
- **`CodeDecoder.onnx` 非使用**: 元の `OCRengine.cpp` で出力が未使用のため省略。
- **元コードのタイポ修正版を採用**: `cy - h / 2`、`log(p1097)`、`float p_code`。
- **外部 Go 依存ゼロ**: `go.mod` に外部モジュールを追加しない。
- **ビルド時 SDK 不要**: Vulkan SDK ヘッダ・glslc・ROCm SDK・ONNX Runtime を使わず、動的ロード（`dlopen("libvulkan.so.1")`）と純 Go SPIR-V 1.6 直接生成を維持する。
- **入力画像形式**: Go 標準ライブラリのみで読める `JPEG` / `PNG` / `GIF`（＋自前 EXIF Orientation 回転）を対象とし、`WebP` / `TIFF` は扱わない。
- **CLI / 設定互換**: `param.config` / `ruby.config` / `path.config` の読み込み互換と主要 CLI フラグ上書きを提供。Windows 専用キー（`use_TensorRT` 等）は無視（`-v` 時のみ表示）。モデルディレクトリは `--model-dir` > `SHAHON_MODEL_DIR` > Hugging Face 既定キャッシュ（`$HF_HOME/hub` / `$XDG_CACHE_HOME/huggingface/hub` / `~/.cache/huggingface/hub`）自動探索 > 実行ファイルと同ディレクトリの順で解決する。

## 2. リポジトリ構成

- `cmd/shahon`: 単一バイナリ CLI エントリポイント（`--doctor`、設定読み込み・上書き、画像バッチ処理）
- `internal/vk`: `libvulkan.so.1` 動的ローダ（`sinference` `27ca231~1` 由来）
- `internal/spirv`: 純 Go SPIR-V 1.6 ビルダー・IR・ONNX コンピュートカーネル群（`sinference` `27ca231~1` 由来）
- `internal/textline`: `bunkoOCR-windows/textline_detect` 由来の純 Go・ロックフリーな行グループ化・ルビ対応付け・ブロック分割実装
- `internal/onnx`: 純 Go Protobuf / ONNX パーサ・静的シェイプ推論・BN 折り込み・定数折り込み（28 オペレータ対応）
- `internal/engine`: Vulkan 静的メモリアリーナ・重みパッキング・事前記録コマンドバッファによる ONNX グラフ実行器、精度モード解決 (`precision.go`)、10 ns `GPUProfiler` と RADV 静的統計 (`gpu_profiler.go`)
- `internal/imgutil`: Go 標準ライブラリによる JPEG / PNG / GIF デコードと自前 EXIF Orientation 回転、リサイズ
- `internal/modelpath`: ONNX モデルディレクトリ解決（`--model-dir` / `SHAHON_MODEL_DIR` / Hugging Face キャッシュ自動探索 / 実行ファイル親ディレクトリ）
- `internal/config`: `param.config` / `ruby.config` / `path.config` 互換ローダ・ルビ整形・出力パス解決
- `internal/ocr`: タイル分割検出・NMS・`textline` 連携・Transformer 反復デコード・JSON/TXT 出力、軽量ステージ別プロファイラ (`profile.go`)、ルーン単位 CER 計測 (`cer.go`)
- `internal/folio`: 全ページ横断のノンブル・柱自動検出と除去、JSON/テキスト後処理
- `tools/oracle`: CPU オラクル（PEP 723 `uv run`、推論バイナリ本体からは非依存）
- `tools/verify`: 排他ロック付き品質ゲート・ベンチマーク・差分集計ランナー（ログ保存先: `verifylogs/`）

## 3. 検証コマンド

```bash
# 高速チェック（モデル・GPU 不要：衛生・short ガード・3 層デッドコード・ABI 契約含む）
go run ./tools/verify gate --fast

# 環境更新後スモーク（Go / spirv-val / libvulkan 指紋 + --doctor + 二段オラクル）
go run ./tools/verify gate --env-check

# フル品質ゲート（GPU + 実モデル + CPU オラクル差分 + testdata）
go run ./tools/verify gate

# 実データベンチマーク（既定はクリーン計測: SHAHON_GPUPROF=0）
go run ./tools/verify bench --pages 20

# 10 ns GPUProfiler + RADV 静的統計プロファイル
go run ./tools/verify bench --prof --pages 3

# 集計・過去ラン比較
go run ./tools/verify report
go run ./tools/verify report --diff verifylogs/<base> verifylogs/latest

# オラクル確認（uv 使用）
uv run tools/oracle/oracle.py --help
```

モデルディレクトリは未指定時に Hugging Face 既定キャッシュ（`$HF_HOME/hub` 等）を自動探索し、明示する場合は `SHAHON_MODEL_DIR`（または `--model-dir`）で指定可能です。`tools/verify` は起動時にリポジトリ直下の `.env`（`.gitignore` 対象）が存在すれば自動読み込みするため、ローカルのモデル・データセットパス（`SHAHON_MODEL_DIR`, `SHAHON_TESTDATA_DIR`, `SHAHON_BENCH_DIR`, `SHAHON_REAL_PAGES_DIR`, `SHAHON_GOLDEN_DIR`）は `.env` に配置します。

検証モード・環境変数仕様・テスト契約分類表・検証境界・引き算手順の詳細は [docs/verification-guide.md](docs/verification-guide.md)、Go 静的品質・構造基準・分割指針は [docs/code-quality-guide.md](docs/code-quality-guide.md) を参照してください。

## 4. GPU・テスト・品質ルール

- **GPU テストは直列実行し、必ず `-count=1` を付ける。**
- `power1_cap`（基準計測 `275 W`）を明示指示なく変更しない。
- 性能比較は同一 `power1_cap`・クリーン条件（`SHAHON_GPUPROF=0`）同士で行い、`GPUProfiler` で `Overflow=true` が出た計測は比較に使わない。
- GPU または実モデルを必要とするテストの冒頭には `if testing.Short() { t.Skip(...) }` を入れる（`tools/verify/short_guard_test.go` で自動検査）。
- 衛生・3 層デッドコード・境界契約ルール（ローカル絶対パス禁止、旧名禁止、CLI フラグ↔`README.md` 同期、本番 `os.Getenv` 登録制、未使用 `Build*` / `spirv_val_test` 収録漏れ / 未ディスパッチ `Pipelines` 検知、SPIR-V PushConstant ↔ Go `*PC` レイアウト一致、`vk_abi.h` 契約検査）は `go run ./tools/verify gate --fast` で常時強制する。
- 最適化サイクルの区切りでは [docs/verification-guide.md](docs/verification-guide.md) セクション 5 の引き算・衛生チェックを実施する。
- Go 静的品質ルール（`gofmt -s`、`//nolint` 禁止、`internal/` 本番 `fmt.Print*` 禁止、例外なしの関数／ファイル構造上限、17 リンタ構成の `.golangci.yml` ハードロック検査 `TestQualityGolangciConfig`）は `tools/verify/quality_test.go` と [docs/code-quality-guide.md](docs/code-quality-guide.md) に従う。指摘を `//nolint` や本番除外ルール追加で回避しない。
- 数値精度・品質ゲート（`go run ./tools/verify gate` 全 9 ステップ）:
  - 二段オラクル: 純 FP32 経路（`TestRealModelsMatchCPUOracleFP32`、`max_abs_diff < 1e-3`, `rmse < 1e-4`, `cos >= 0.999999`, `-inf` 位置完全一致）と既定精度経路（`TestRealModelsMatchCPUOracleDefault`）
  - 公式 `testdata` 3 件の `.txt` 完全一致・`.json` 構造/フラグ一致・座標差 `<= 3.0 px`
  - ルビ付き実ページ PNG の CPU オラクル基準テキスト完全一致（ローカルの `SHAHON_REAL_PAGES_DIR` および `verifylogs/golden/real_png/` 存在時）
  - `verify bench` は `SHAHON_GOLDEN_DIR`（既定 `verifylogs/golden/book`）存在時に自動 CER 照合を行い、`SHAHON_MAX_CER`（既定 `0.0`）超過で即 FAIL する
- 第三者由来のコード・定数・仕様準拠実装を変更した場合は `THIRD_PARTY_NOTICES.md` を更新する。
- `README.md` には開発状況・マイルストーン番号・歴史的経緯を書かない。
- `push`・PR 作成・マージは明示指示があるときにのみ実施する。
