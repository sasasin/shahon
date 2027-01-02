# 品質ゲート・ベンチマーク検証ガイド

`shahon` の品質ゲートとベンチマークは、排他ロック付きランナー [`tools/verify`](../tools/verify/main.go) に統一されています。`.env` 自動読込（既存環境変数は非上書き）、衛生・`short` ガード・3 層デッドコード検知、Vulkan/SPIR-V 境界契約検証、ステップ別実行、`verifylogs/` へのログ保存、`summary.md` 自動生成・クラッシュ検知・差分比較まで 1 コマンドで完結します。

---

## 1. 検証モード一覧と所要時間目安

一次検証環境（AMD Radeon AI PRO R9700 / Mesa RADV Vulkan、`power1_cap=275 W`）での実測目安です。

| コマンド | モード | 用途 | 主なステップ | 所要時間目安 |
| --- | --- | --- | --- | ---: |
| `go run ./tools/verify gate --fast` | `gate-fast` | 実装中の確認（モデル・GPU 不要） | `vet`, `short`（全パッケージ単体・衛生・`short` ガード・3 層デッドコード・PushConstant/Vulkan ABI・`spirv-val`） | 約 `1.5 s` |
| `go run ./tools/verify gate --env-check` | `gate-env-check` | ドライバ・Go・`spirv-val` 更新後の環境確認 | `env_fingerprint`, `env_doctor`, `vet`, `short`, `vk`, `spirv`, 二段オラクル | 約 `33 s` |
| `go run ./tools/verify gate` | `gate` | PR マージ前の標準品質ゲート | `vet`, `short`, `vk`, `spirv`, `onnx`, `engine_oracle_fp32`, `engine_oracle_default`, `ocr_testdata`, `ocr_real_pages` | 約 `50 s` |
| `go run ./tools/verify bench --pages 20` | `bench` | クリーン性能計測 + ゴールデン CER 照合（`SHAHON_GPUPROF=0`） | `book_bench`（`--strip-folio` 時は `folio_prof` も追加） | 約 `12 s` |
| `go run ./tools/verify bench --prof --pages 3` | `bench-prof` | 10 ns `GPUProfiler` + RADV 静的統計プロファイル | `pipe_stats`, `model_prof`, `book_prof` + Chrome/Perfetto Trace 出力 | 約 `15 s` |
| `go run ./tools/verify report` | — | 最新ラン（`verifylogs/latest/summary.md`）表示 | — | 即時 |
| `go run ./tools/verify report --diff <base> <cur>` | — | 過去ランとの差分比較（`power1_cap` / `GPUProf` / `precision` / `Overflow` 警告付き） | — | 即時 |

### ログ規約（`verifylogs/`）

- 実行ごとに `verifylogs/<YYYYMMDD_HHMMSS>_<git-sha>_<mode>/` を作成し、`verifylogs/latest` シンボリックリンクを更新します（`/verifylogs/` は `.gitignore` 対象）。
- 同時実行による GPU 競合を防ぐため `verifylogs/.lock`（`flock`）で排他します。
- 各ランにステップ別生ログ（`01_<name>.log`, ...）・`meta.json`・`summary.md` を保存します。
- `tools/verify/report.go` は Go ランタイム致命的エラー（`fatal error:`）と OS シグナルクラッシュ（`[signal SIG...]`）＋トップフレームを自動検知し、`FatalSignals` として `summary.md` に記録します。

---

## 2. 環境変数仕様

### 本番コードで参照される環境変数（登録制）

[`tools/verify/hygiene_test.go`](../tools/verify/hygiene_test.go) の `allowedProdEnvVars` で全件登録制としています。未登録の `os.Getenv` や、本番コードから消えた古い登録キーは `deadcode_test.go` / `hygiene_test.go` で即時検出されます。

| 環境変数 | 区分 | 説明 |
| --- | --- | --- |
| `SHAHON_MODEL_DIR` | 利用者向け（`README.md` 記載） | ONNX モデルのあるディレクトリ（`--model-dir` 未指定時に参照。未指定時は Hugging Face キャッシュを自動探索） |
| `HF_HOME` | 標準互換（`README.md` 記載） | Hugging Face キャッシュ基点ディレクトリ（`$HF_HOME/hub` を自動探索） |
| `SHAHON_GPU` | 利用者向け（`README.md` 記載） | 使用する Vulkan GPU 番号または名称の部分一致（`--gpu` 未指定時） |
| `SHAHON_PRECISION` | 利用者向け（`README.md` 記載） | 計算精度モード（`auto`（既定） / `fp32` / `fp16_coop` / `fp8_coop`） |
| `SHAHON_DET_QUEUES` | 調整ノブ | `TextDetector` 並列 Vulkan キュー数の上書き |
| `SHAHON_TR_BATCH` | 調整ノブ | Transformer 動的バッチサイズの上書き |
| `SHAHON_DET_BATCH` | 調整ノブ | `TextDetector` バッチサイズの上書き |
| `SHAHON_GOLDEN_DIR` | 検証ハーネス | `tools/verify bench` 時の自動 CER 照合ゴールデンディレクトリ |

### テスト・ベンチマーク・`.env` 用環境変数

`tools/verify` は起動時にリポジトリ直下の `.env`（`.gitignore` 対象）が存在すれば自動読み込みします（既にプロセス環境に設定済みの項目は上書きしません）。

| 環境変数 | 主な利用先 | 内容 |
| --- | --- | --- |
| `SHAHON_TESTDATA_DIR` | `internal/ocr/ocr_test.go` | 公式 `testdata` 3 件（`.png` / `.txt` / `.json`）ディレクトリ |
| `SHAHON_BENCH_DIR` | `internal/ocr/bench_test.go`, `internal/folio/bench_e2e_test.go`, `internal/imgutil/image_test.go` | 実書籍データセット画像ディレクトリ |
| `SHAHON_BENCH_IMAGE` | `internal/imgutil/image_test.go` | 単体デコード確認用画像パス（任意） |
| `SHAHON_REAL_PAGES_DIR` | `internal/ocr/bench_test.go` | ルビ付き実ページ PNG ディレクトリ |
| `SHAHON_REAL_GOLDEN_DIR` | `internal/ocr/bench_test.go` | 実ページ PNG 基準テキストディレクトリ（既定 `verifylogs/golden/real_png`） |
| `SHAHON_TEXTLINE_FIXTURES` | `internal/textline/parity_test.go` | `textline` パリティフィクスチャディレクトリ |
| `SHAHON_BENCH_PAGES` / `SHAHON_BENCH_DESKEW` / `SHAHON_BENCH_FOLIO` / `SHAHON_WORKERS` / `SHAHON_MAX_CER` / `SHAHON_GPUPROF` / `SHAHON_TRACE_OUT` | `tools/verify bench` | ベンチ条件制御（通常は `tools/verify bench` フラグ経由で自動設定） |

---

## 3. テストファイルの契約分類

| パッケージ | ファイル | 分類 | 主な内容 |
| --- | --- | --- | --- |
| `cmd/shahon` | `main_test.go` | `-short` 単体 | 引数パース・ワーカーモード・deskew/folio・JSON 直接モード E2E・`--version` |
| `internal/config` | `config_test.go` | `-short` 単体 | `*.config` 読込・ルビ適用・出力パス衝突解決 |
| `internal/modelpath` | `resolve_test.go` | `-short` 単体 | モデルディレクトリ解決優先順位・HF キャッシュ/シンボリックリンク・XDG/HOME/実行ファイル親フォールバック |
| `internal/imgutil` | `image_test.go`, `deskew_test.go` | `-short` 単体 | BGR 読込・リサイズ・EXIF 回転・傾き検知/補正 |
| `internal/folio` | `folio_test.go` | `-short` 単体 | マージン解析・縦組/横組/見開きノンブル・柱除去 |
| `internal/folio` | `bench_e2e_test.go` | `bench`（`--strip-folio`） | 実書籍 E2E ノンブル・柱除去計測 |
| `internal/textline` | `textline_test.go`, `parity_test.go` | `-short` 単体 | 合成・実フィクスチャ決定論パリティ・並列競合検査 |
| `internal/onnx` | `onnx_test.go` | `-short` 単体＋実モデル | 合成/BN 折り込み単体・実モデルシェイプ推論/バッチサイズ設定 |
| `internal/vk` | `abi_test.go` | `-short` 単体（ABI 契約） | `vk_abi.h` `sizeof`/`offsetof` 検証・`sinf_vk_ctx` 関数ポインタ網羅・システムヘッダ任意突合 |
| `internal/vk` | `vk_test.go` | `gate`（GPU） | デバイス列挙・選択・制限値・CooperativeMatrix 特性取得 |
| `internal/spirv` | `spirv_val_test.go`, `pc_layout_test.go` | `-short` 単体（契約） | 全 112 バリアントの `spirv-val` 検証・SPIR-V `StoragePushConstant` ↔ Go `*PC` レイアウト一致 |
| `internal/spirv` | `smoke_test.go`, `kernels_onnx_test.go`, `vec4_kernels_test.go`, `fp8_test.go`, `kernels_flash_diff_attn_test.go` | `gate`（GPU） | 各 SPIR-V カーネルの数値精度検証 |
| `internal/engine` | `barrier_test.go`, `fuse_test.go`, `pack_f16_test.go`, `pack_fp8_test.go`, `pipeline_abi_test.go` | `-short` 単体（契約） | バリア追跡・融合パターン・FP16/FP8 パッキング・全パイプライン登録 ABI |
| `internal/engine` | `engine_test.go` | `gate`（GPU＋実モデル） | 二段オラクル（FP32 / Default）・クローン・バッチ Transformer・コンパクト検出 |
| `internal/engine` | `profile_test.go` | `bench --prof` | RADV 静的統計・モデル別 10 ns GPU プロファイル |
| `internal/engine` | `det_batch_test.go`, `det_diag_test.go`, `f16_ops_test.go`, `winograd_test.go`, `winograd_f4x4_test.go` | 個別回帰・診断プローブ | バッチ検出一致・並列診断・FP16 中間演算・Winograd F(2x2)/F(4x4) 数値検証 |
| `internal/ocr` | `cer_test.go`, `json_fast_test.go`, `softmax_test.go` | `-short` 単体 | CER 計算・高速 JSON 完全一致・Softmax TopK5 |
| `internal/ocr` | `ocr_test.go` | `gate`（GPU＋実モデル） | `TestTileStartsCoverage`（`-short`）、公式 `testdata` 3 件 E2E 完全一致 |
| `internal/ocr` | `bench_test.go` | `gate` / `bench` | `TestRealPagesExactMatch`（`gate`）、`TestBenchBookDataset`（`bench`）、並列/反復決定論 |
| `internal/ocr` | `batch_test.go` | 個別回帰 | `ProcessBatch` 決定論検証 |
| `tools/verify` | `dotenv_test.go`, `report_test.go`, `hygiene_test.go`, `short_guard_test.go`, `deadcode_test.go`, `quality_test.go` | `-short` 単体（ゲート） | `.env` 読込・メトリクス/クラッシュ検知・衛生・`short` ガード・3 層デッドコード・構造上限/`.golangci.yml` ハードロック検査 |

---

## 4. 検証境界（実機カバレッジ）

- **一次検証済み**: AMD Radeon AI PRO R9700（`gfx1201`）＋ Mesa RADV Vulkan（Ubuntu 26.04 Linux x86_64、`fp16_coop` 経路および `SHAHON_PRECISION=fp32` 強制経路）。
- **設計上対応・実機未検証**: 他社 GPU（NVIDIA / Intel 等）や CooperativeMatrix 非対応環境における FP32 自動フォールバック経路は、起動時の機能判定（`SupportsCoopF16` / `SupportsCoopFP8E4M3`）と R9700 上の `SHAHON_PRECISION=fp32` オラクル検証でカバーしていますが、実機 GPU での動作確認は未実施です。
- **非対応**: Subgroup Size 32 非対応デバイス（例: `llvmpipe`）は起動時および `--doctor` で不足理由を表示して終了します。

---

## 5. 最適化サイクル区切りの引き算・衛生チェック手順

最適化や機能追加の区切りごとに、次を実行して死蔵コード・実験ノブ・境界ズレの堆積を防ぎます。

1. `go test -short -count=1 ./tools/verify/...`
   - `TestHygiene*`（ローカルパス・旧名・CLI↔`README.md` 同期・本番 `os.Getenv` 登録制）
   - `TestShortGuardCoverage`（GPU / モデル読込 / `oracle.py` の `testing.Short()` 漏れゼロ）
   - `TestDeadcode*`（未参照 `Build*` / `spirv_val_test.go` 収録漏れ / 未ディスパッチ `Pipelines` / 未参照 `allowedProdEnvVars`）
   - `TestQuality*`（`//nolint` ゼロ、`internal/` 本番 `fmt.Print*` ゼロ、構造上限ゼロ例外、`.golangci.yml` ハードロック設定一致）
2. `go test -short -count=1 ./internal/vk/... ./internal/spirv/... ./internal/engine/...`
   - Vulkan C ABI 契約・全 112 バリアントの PushConstant レイアウト一致・パイプライン登録網羅を確認。
3. ドライバ・Go・`spirv-val` 更新後は `go run ./tools/verify gate --env-check` を実行し、環境指紋と二段オラクル結果を記録。
4. 不要になった実験用環境変数・未使用カーネルが見つかった場合は、本番コード・テスト・登録台帳・ドキュメントから同時に削除する。
