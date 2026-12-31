# Go 静的コード品質ガイド

`shahon` の Go コード品質基準・リンタ選定・リファクタリング時の検証手順を定めます。数値の正本は [`tools/verify/quality_limits.go`](../tools/verify/quality_limits.go) と [`.golangci.yml`](../.golangci.yml) に置きます。

---

## 1. 基本方針

- **除外ルール・`//nolint` を原則設けない**: リンタや構造監査の指摘は、除外設定や抑制コメントで回避せず、コードや構造を直して解消します。
- **外部 Go 依存ゼロとの両立**: `go.mod` には外部モジュールを追加しません。常設の静的検査は Go 標準ツール（`gofmt -s`, `go vet`）と [`tools/verify`](../tools/verify/quality.go) の純 Go AST 検査で `gate --fast` に組み込み、`golangci-lint` は単体 CLI として併用します。
- **Go 1.24 基準**: `go.mod` および `README.md` の動作要件は `Go 1.24` 以上とします。
- **安全ネットとセットで構造を整理する**: ホットパスや SPIR-V カーネル生成・行検出ロジックの分割は、SPIR-V SHA-256 バイナリ一致・`spirv-val`・決定論パリティ・品質ゲートで無退行を確認しながら進めます。

---

## 2. ツールと選定基準

### 常設必須ゲート（`tools/verify gate --fast`）

- `gofmt -s` 差分ゼロ（[`tools/verify/hygiene_test.go`](../tools/verify/hygiene_test.go) の `TestHygieneGofmt`）
- `go vet ./...`（Go 標準アナライザ）
- 純 Go 構造品質検査（[`tools/verify/quality_test.go`](../tools/verify/quality_test.go)）: `//nolint` ゼロ、`internal/` 本番の `fmt.Print*` ゼロ、ファイル長・関数 5 指標の上限検査、`.golangci.yml` ハードロック設定検証（`TestQualityGolangciConfig`）

### 単体 CLI リンタ（`golangci-lint` v2）

| 区分 | 対象 | 目的 |
| --- | --- | --- |
| **有効化（17 リンタ）** | `gofmt`（simplify）, `goimports`, `govet`, `staticcheck`（`SA*`/`S1*`/`QF*`）, `errcheck`, `ineffassign`, `unused`, `errorlint`, `bodyclose`, `noctx`, `nilerr`, `unconvert`, `misspell`, `gocritic`, `revive`（バグ・保守性系）, `funlen`, `gocyclo`, `gocognit`, `nestif`（構造 4 リンタは `_test.go` のみ除外） | 正確性・バグ予防・イディオム統一・構造複雑度上限を本番除外ルールゼロで強制 |

### 意図的に採用しない検査と理由

| 検査 | 採用しない理由 |
| --- | --- |
| `govet` の `fieldalignment` | GPU PushConstant（`*PC`）構造体のバイト配置契約を壊すため |
| `gosec` の `G103` (`unsafe`) / `G115`（整数幅変換） | Vulkan CGo・`unsafe.Sizeof`・SPIR-V ワードエンコードと構造的に衝突し、契約は `pc_layout_test.go` / `pipeline_abi_test.go` / `vk/abi_test.go` で直接検証しているため |
| `mnd`（マジックナンバー禁止） | SPIR-V オペコード・タイル定数・行検出の経験定数と不適合のため |
| `revive` の `exported` 全強制 / `staticcheck` の `ST*` | `internal/` 主体のコードベースに定型コメントを強制するとノイズが大きくなるため |
| `exhaustruct`, `varnamelen`, `wrapcheck`, `ireturn`, `godot` | 過度なスタイル強制により `//nolint` の温床になるため |
| `gocritic` の `commentedOutCode` | SPIR-V / 数式コメントをコメントアウトコードと誤検知するため |
| `gocritic` の `captLocal` | 行列・テンソル次元名（`T`, `M`, `N`, `K`, `D`, `C`, `H`, `W`）と衝突するため |
| `gocritic` の `dupSubExpr` / `uncheckedInlineErr` | 数値・CGo 展開コードで偽陽性を出すため |

---

## 3. 粒度別の構造・複雑度基準

### 本番コード（非 `*_test.go`）

| 粒度 | 指標 | 目標上限 | 備考 |
| --- | --- | ---: | --- |
| 関数 | 最大ネスト深度 | `4` | 早期リターン・ガード節・ヘルパ抽出で解消 |
| 関数 | 認知複雑度 | `25` | ネストと分岐の複合負荷 |
| 関数 | 循環複雑度 | `25` | Op カテゴリ別やフェーズ別のメソッド分割で解消 |
| 関数 | 関数行数 | `120` | `decl.Pos()`〜`decl.End()` の行数 |
| 関数 | 引数数 | `6` | 超過時は設定・コンテキスト構造体へ集約 |
| ファイル | ファイル行数 | `1000` | 責務単位のファイル分割で解消 |
| ディレクティブ | `//nolint` | `0` | テストコードを含む全 `.go` で禁止 |
| ログ出力 | `internal/` の `fmt.Print*` | `0` | 本番 `internal/` のみ禁止（CLI `cmd/` は可） |

### テストコード（`*_test.go`）

- フォーマット（`gofmt -s`）・正確性系（`go vet`, `staticcheck`, `errcheck`, `ineffassign` 等 13 リンタ）と `//nolint` 禁止は本番と同一基準で適用します。
- 構造 4 リンタおよび純 Go 構造上限検査（`tools/verify/quality_test.go`）は本番コードへ適用します。

---

## 4. 地層別の分割指針と安全ネット

| 地層 | 主な対象 | 分割パターン | 安全ネット |
| --- | --- | --- | --- |
| **SPIR-V カーネル生成層** | `internal/spirv` | 責務別ファイル分割、プロローグ／メインループ／エピローグのヘルパ分割 | SPIR-V `[]uint32` SHA-256 完全一致テスト + `spirv-val` + `pc_layout_test.go` |
| **基盤・周辺層** | `cmd/shahon`, `tools/verify`, `internal/onnx`, `internal/imgutil`, `internal/folio`, `internal/ocr` | 引数構造体化、責務別ファイル分割、Op カテゴリ別分解 | `go test -short`、`gate`、変更時はクリーン `bench`（CER `0.0`） |
| **行・ルビ検出層** | `internal/textline` | アルゴリズム不変のガード節・早期リターン・ヘルパ抽出 | `parity_test.go` + `testdata` 3 件 + 実ページ完全一致 + クリーン `bench`（CER `0.0`） |
| **推論エンジン層** | `internal/engine` | パイプライン構築・セッション初期化・Op カテゴリ別ノード記録・融合パターンへ分割 | `gate`（二段オラクル FP32/Default・`testdata`・実ページ）+ クリーン `bench`（`SHAHON_GPUPROF=0`, `275 W`, CER `0.0`） |

---

## 5. 確認コマンド

```bash
# フォーマット確認（差分 0 件であること）
gofmt -s -l .

# 標準静的解析・全パッケージ短時間検証（構造品質ゲート・hygiene・short_guard・deadcode・ABI 契約含む）
go vet ./...
go test -short -count=1 ./...

# 単体 CLI リンタ（設定検証＋全 17 リンタ実行、導入環境）
golangci-lint config verify
golangci-lint run ./...
```
