package main

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/sasasin/ftcn-ocr/internal/config"
	"github.com/sasasin/ftcn-ocr/internal/folio"
	"github.com/sasasin/ftcn-ocr/internal/imgutil"
	"github.com/sasasin/ftcn-ocr/internal/ocr"
	"github.com/sasasin/ftcn-ocr/internal/vk"
)

var requiredModels = []string{
	"TextDetector.onnx",
	"TransformerEncoder.onnx",
	"TransformerDecoder.onnx",
}

type cliOpts struct {
	modelDir      string
	configDir     string
	outputDir     string
	outputDirSet  bool
	override      bool
	verbose       bool
	workers       int
	restartAfter  int
	doctor        bool
	resizeSet     bool
	resize        float64
	noRuby        bool
	rawOutput     bool
	noText        bool
	detectCutSet      bool
	detectCutOff      float64
	blankCutSet       bool
	blankCutoff       float64
	deskew            bool
	deskewMaxAngleSet bool
	deskewMaxAngle    float64
	stripFolio        bool
	stripFolioModeSet bool
	stripFolioMode    folio.Mode
	stripMarginSet    bool
	stripMargin       folio.MarginSpec
	folioJSONSet      bool
	folioJSON         folio.JSONMode
	folioSuffix       string
	folioMinPages     int
	folioReport       string
	mergeText         string
	pageSepSet        bool
	pageSep           string
	dryRun            bool
	images            []string
}

func defaultModelDir() string {
	if d := os.Getenv("FTCN_OCR_MODEL_DIR"); d != "" {
		return d
	}
	exe, err := os.Executable()
	if err != nil {
		return "."
	}
	return filepath.Dir(exe)
}

func printUsage() {
	fmt.Fprintf(os.Stderr, `使い方: ftcn-ocr [オプション] [IMAGE ...]

位置引数:
  IMAGE                    処理する画像ファイル（JPEG / PNG / GIF。--doctor 使用時は不要）

オプション:
  --model-dir PATH         ONNX モデルのあるディレクトリ
                           （既定: 環境変数 FTCN_OCR_MODEL_DIR または実行ファイルと同ディレクトリ）
  --engine-dir PATH        --model-dir の互換エイリアス
  --config-dir PATH        *.config ファイルのあるディレクトリ（既定: model-dir と同じ）
  --output-dir PATH        出力ディレクトリ（path.config の設定より優先）
  --override               既存の出力ファイルを上書きする（path.config より優先）
  -v, --verbose            詳細ログを stderr に表示する
  -j N, --workers N        並列ワーカー数（既定: 1、重み共有ワーカーで CPU 前後処理と GPU 推論を重ねて並列実行）
  --restart-after N        互換オプション（無視）
  --doctor                 Vulkan デバイスおよび必須モデルの存在を確認する

設定上書きオプション:
  --resize FLOAT           入力画像の拡大縮小倍率（既定: param.config または 1.0）
  --detect-cut-off FLOAT   文字検出の閾値（既定: param.config または 0.35）
  --blank-cutoff FLOAT     裏写り除去の閾値（既定: param.config または 20.0）
  --deskew                 OCR 前に画像の傾きを自動検知・補正する
  --deskew-max-angle FLOAT 自動傾き補正の最大検知角度（度、0.5〜25.0、既定: 10.0）
  --no-ruby                ルビ文字列を出力しない（output_ruby:0 と同じ）
  --raw-output             ルビ制御文字（U+FFF9〜U+FFFB）をそのまま出力する
  --no-text                .txt ファイルを出力しない（output_text:0 と同じ）

ノンブル・柱除去 / 書籍後処理オプション:
  --strip-folio            全ページ横断でノンブル・柱を自動除去する（既定モード: both）
  --strip-folio-mode MODE  除去対象モード: both | folio | head | margin
  --strip-margin SPEC      強制除外マージン（%% 指定、例: top=6,bottom=8 または 6,0,8,0）
  --folio-json MODE        JSON 出力への反映方法: remove（既定）| mark | keep
  --folio-suffix STR       出力ファイル名の末尾（拡張子前）に付けるサフィックス（例: .clean）
  --folio-min-pages N      自動判定の最小出現ページ数（0=自動）
  --folio-report PATH      除去レポートの出力先（"-" で標準出力）
  --merge-text PATH        全ページのテキストをページ順に連結して 1 ファイルに出力する
  --page-sep STR           --merge-text のページ区切り（既定: "\n\n"、\n/\t/\f 解釈あり）
  --dry-run                ファイルを書き出さず、除去レポートのみ表示する
  （位置引数がすべて .json の場合は GPU を使わず JSON を直接再処理します）
`)
}

// parseArgs parses flags and positional arguments in any order (like Python argparse).
func parseArgs(args []string) (cliOpts, bool, error) {
	opts := cliOpts{workers: 1}
	endOfFlags := false

	needVal := func(i int, name string) (string, int, error) {
		if i+1 >= len(args) {
			return "", i, fmt.Errorf("オプション %s には値が必要です", name)
		}
		return args[i+1], i + 1, nil
	}

	for i := 0; i < len(args); i++ {
		arg := args[i]
		if endOfFlags {
			opts.images = append(opts.images, arg)
			continue
		}
		if arg == "--" {
			endOfFlags = true
			continue
		}
		if arg == "-h" || arg == "--help" {
			return opts, true, nil
		}
		if !strings.HasPrefix(arg, "-") || arg == "-" {
			opts.images = append(opts.images, arg)
			continue
		}

		name, val, hasEq := strings.Cut(arg, "=")
		getVal := func() (string, error) {
			if hasEq {
				return val, nil
			}
			v, ni, err := needVal(i, name)
			i = ni
			return v, err
		}

		switch name {
		case "--model-dir", "--engine-dir":
			v, err := getVal()
			if err != nil {
				return opts, false, err
			}
			opts.modelDir = v
		case "--config-dir":
			v, err := getVal()
			if err != nil {
				return opts, false, err
			}
			opts.configDir = v
		case "--output-dir":
			v, err := getVal()
			if err != nil {
				return opts, false, err
			}
			opts.outputDir = v
			opts.outputDirSet = true
		case "--override":
			opts.override = true
		case "-v", "--verbose":
			opts.verbose = true
		case "--doctor":
			opts.doctor = true
		case "--no-ruby":
			opts.noRuby = true
		case "--raw-output":
			opts.rawOutput = true
		case "--no-text":
			opts.noText = true
		case "-j", "--workers":
			v, err := getVal()
			if err != nil {
				return opts, false, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return opts, false, fmt.Errorf("不正な workers 値: %s", v)
			}
			opts.workers = n
		case "--restart-after":
			v, err := getVal()
			if err != nil {
				return opts, false, err
			}
			n, err := strconv.Atoi(v)
			if err != nil {
				return opts, false, fmt.Errorf("不正な restart-after 値: %s", v)
			}
			opts.restartAfter = n
		case "--resize":
			v, err := getVal()
			if err != nil {
				return opts, false, err
			}
			f, err := strconv.ParseFloat(v, 64)
			if err != nil || f <= 0 {
				return opts, false, fmt.Errorf("不正な resize 値: %s", v)
			}
			opts.resize = f
			opts.resizeSet = true
		case "--detect-cut-off":
			v, err := getVal()
			if err != nil {
				return opts, false, err
			}
			f, err := strconv.ParseFloat(v, 64)
			if err != nil {
				return opts, false, fmt.Errorf("不正な detect-cut-off 値: %s", v)
			}
			opts.detectCutOff = f
			opts.detectCutSet = true
		case "--blank-cutoff":
			v, err := getVal()
			if err != nil {
				return opts, false, err
			}
			f, err := strconv.ParseFloat(v, 64)
			if err != nil {
				return opts, false, fmt.Errorf("不正な blank-cutoff 値: %s", v)
			}
			opts.blankCutoff = f
			opts.blankCutSet = true
		case "--deskew":
			opts.deskew = true
		case "--deskew-max-angle":
			v, err := getVal()
			if err != nil {
				return opts, false, err
			}
			f, err := strconv.ParseFloat(v, 64)
			if err != nil || f < 0.5 || f > 25.0 {
				return opts, false, fmt.Errorf("不正な deskew-max-angle 値: %s (0.5〜25.0)", v)
			}
			opts.deskewMaxAngle = f
			opts.deskewMaxAngleSet = true
			opts.deskew = true
		case "--strip-folio":
			opts.stripFolio = true
		case "--strip-folio-mode":
			v, err := getVal()
			if err != nil {
				return opts, false, err
			}
			m, err := folio.ParseMode(v)
			if err != nil {
				return opts, false, err
			}
			opts.stripFolioMode = m
			opts.stripFolioModeSet = true
			opts.stripFolio = true
		case "--strip-margin":
			v, err := getVal()
			if err != nil {
				return opts, false, err
			}
			ms, err := folio.ParseMarginSpec(v)
			if err != nil {
				return opts, false, err
			}
			opts.stripMargin = ms
			opts.stripMarginSet = true
		case "--folio-json":
			v, err := getVal()
			if err != nil {
				return opts, false, err
			}
			jm, err := folio.ParseJSONMode(v)
			if err != nil {
				return opts, false, err
			}
			opts.folioJSON = jm
			opts.folioJSONSet = true
		case "--folio-suffix":
			v, err := getVal()
			if err != nil {
				return opts, false, err
			}
			opts.folioSuffix = v
		case "--folio-min-pages":
			v, err := getVal()
			if err != nil {
				return opts, false, err
			}
			n, err := strconv.Atoi(v)
			if err != nil || n < 0 {
				return opts, false, fmt.Errorf("不正な folio-min-pages 値: %s", v)
			}
			opts.folioMinPages = n
		case "--folio-report":
			v, err := getVal()
			if err != nil {
				return opts, false, err
			}
			opts.folioReport = v
		case "--merge-text":
			v, err := getVal()
			if err != nil {
				return opts, false, err
			}
			opts.mergeText = v
		case "--page-sep":
			v, err := getVal()
			if err != nil {
				return opts, false, err
			}
			opts.pageSep = v
			opts.pageSepSet = true
		case "--dry-run":
			opts.dryRun = true
		default:
			return opts, false, fmt.Errorf("不明なオプション: %s", name)
		}
	}
	return opts, false, nil
}

func runDoctor(modelDir, configDir string) int {
	fmt.Println("[doctor] 環境チェック")
	missing := 0

	fmt.Println("\nvulkan:")
	ctx, err := vk.NewContext()
	if err != nil {
		fmt.Printf("  [NG]      libvulkan.so.1 / GPU 初期化失敗: %v\n", err)
		missing++
	} else {
		fmt.Printf("  [OK]      %s (api=0x%x)\n", ctx.Info.Name, ctx.Info.APIVersion)
		ctx.Close()
	}

	fmt.Printf("\nmodel-dir: %s\n", modelDir)
	for _, f := range requiredModels {
		p := filepath.Join(modelDir, f)
		if _, err := os.Stat(p); err == nil {
			fmt.Printf("  [OK]      %s\n", f)
		} else {
			fmt.Printf("  [MISSING] %s\n", f)
			missing++
		}
	}
	if _, err := os.Stat(filepath.Join(modelDir, "CodeDecoder.onnx")); err == nil {
		fmt.Println("  [--]      CodeDecoder.onnx  (未使用・省略可)")
	}

	fmt.Printf("\nconfig-dir: %s\n", configDir)
	for _, f := range []string{"param.config", "ruby.config", "path.config"} {
		if _, err := os.Stat(filepath.Join(configDir, f)); err == nil {
			fmt.Printf("  [OK]      %s\n", f)
		} else {
			fmt.Printf("  [--]      %s  (任意: なければデフォルト値を使用)\n", f)
		}
	}

	fmt.Println()
	if missing == 0 {
		fmt.Println("結果: OK (必須環境・ファイルはすべて揃っています)")
		return 0
	}
	fmt.Printf("結果: NG (問題が %d 件あります)\n", missing)
	return 1
}

func isJSONPath(p string) bool {
	return strings.HasSuffix(strings.ToLower(p), ".json")
}

func unescapeSep(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		if s[i] == '\\' && i+1 < len(s) {
			switch s[i+1] {
			case 'n':
				b.WriteByte('\n')
				i++
				continue
			case 'r':
				b.WriteByte('\r')
				i++
				continue
			case 't':
				b.WriteByte('\t')
				i++
				continue
			case 'f':
				b.WriteByte('\f')
				i++
				continue
			case '\\':
				b.WriteByte('\\')
				i++
				continue
			}
		}
		b.WriteByte(s[i])
	}
	return b.String()
}

func writeReport(reportPath string, text string, showOnStderr bool) error {
	if reportPath == "-" {
		_, err := fmt.Fprint(os.Stdout, text)
		return err
	}
	if reportPath != "" {
		if dir := filepath.Dir(reportPath); dir != "" && dir != "." {
			if err := os.MkdirAll(dir, 0o755); err != nil {
				return err
			}
		}
		if err := os.WriteFile(reportPath, []byte(text), 0o644); err != nil {
			return err
		}
		if showOnStderr {
			fmt.Fprint(os.Stderr, text)
		}
		return nil
	}
	if showOnStderr {
		fmt.Fprint(os.Stderr, text)
	}
	return nil
}

func writeBatchOutputs(
	inputPaths []string,
	results []*ocr.Result,
	reports []folio.PageReport,
	folioEnabled bool,
	folioOpts folio.Options,
	opts cliOpts,
	outputDir string,
	override bool,
	rubyCfg config.RubyConfig,
) int {
	errCount := 0
	if folioEnabled {
		repText := folio.FormatReport(reports)
		if err := writeReport(opts.folioReport, repText, opts.dryRun || opts.verbose); err != nil {
			fmt.Fprintf(os.Stderr, "ERROR: レポート書き込み失敗: %v\n", err)
			return 1
		}
	}

	if !opts.dryRun {
		total := len(inputPaths)
		type outLog struct {
			errMsg string
			okMsg  string
			failed bool
		}
		logs := make([]outLog, total)
		writeOne := func(i int) {
			srcPath := inputPaths[i]
			res := results[i]
			if res == nil {
				logs[i].failed = true
				return
			}
			outJSON, err := config.ResolveOutputPathWithSuffix(srcPath, outputDir, opts.folioSuffix, override)
			if err != nil {
				logs[i] = outLog{errMsg: fmt.Sprintf("[%d/%d] ERROR: 出力先作成に失敗 (%s): %v\n", i+1, total, srcPath, err), failed: true}
				return
			}
			if err := ocr.WriteJSON(outJSON, res); err != nil {
				logs[i] = outLog{errMsg: fmt.Sprintf("[%d/%d] ERROR: JSON 書き込み失敗 (%s): %v\n", i+1, total, outJSON, err), failed: true}
				return
			}
			var sb strings.Builder
			fmt.Fprintf(&sb, "[%d/%d] 完了: %s\n", i+1, total, srcPath)
			if rubyCfg.OutputText {
				txt := res.Text
				if folioEnabled && folioOpts.JSONMode == folio.JSONKeep {
					txt = reports[i].CleanText
				}
				outTXT := strings.TrimSuffix(outJSON, ".json") + ".txt"
				if txtErr := os.WriteFile(outTXT, []byte(txt), 0o644); txtErr != nil {
					fmt.Fprintf(&sb, "WARNING: TXT 書き込み失敗 (%s): %v\n", outTXT, txtErr)
				} else {
					fmt.Fprintf(&sb, "  → %s\n", outTXT)
				}
			}
			fmt.Fprintf(&sb, "  → %s\n", outJSON)
			logs[i].okMsg = sb.String()
		}
		if total >= 4 {
			nw := min(runtime.GOMAXPROCS(0), total)
			jobs := make(chan int, total)
			for i := 0; i < total; i++ {
				jobs <- i
			}
			close(jobs)
			var wg sync.WaitGroup
			for w := 0; w < nw; w++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					for i := range jobs {
						writeOne(i)
					}
				}()
			}
			wg.Wait()
		} else {
			for i := 0; i < total; i++ {
				writeOne(i)
			}
		}
		for i := range logs {
			if logs[i].failed {
				errCount++
			}
			if logs[i].errMsg != "" {
				fmt.Fprint(os.Stderr, logs[i].errMsg)
			}
			if logs[i].okMsg != "" {
				fmt.Fprint(os.Stderr, logs[i].okMsg)
			}
		}

		if opts.mergeText != "" {
			sep := "\n\n"
			if opts.pageSepSet {
				sep = unescapeSep(opts.pageSep)
			}
			texts := make([]string, len(inputPaths))
			for i := range inputPaths {
				if results[i] == nil {
					continue
				}
				if folioEnabled && folioOpts.JSONMode == folio.JSONKeep {
					texts[i] = reports[i].CleanText
				} else {
					texts[i] = results[i].Text
				}
			}
			merged := folio.MergeTexts(texts, sep)
			if dir := filepath.Dir(opts.mergeText); dir != "" && dir != "." {
				if err := os.MkdirAll(dir, 0o755); err != nil {
					fmt.Fprintf(os.Stderr, "ERROR: 連結テキスト出力先作成失敗 (%s): %v\n", opts.mergeText, err)
					return errCount + 1
				}
			}
			if err := os.WriteFile(opts.mergeText, []byte(merged), 0o644); err != nil {
				fmt.Fprintf(os.Stderr, "ERROR: 連結テキスト書き込み失敗 (%s): %v\n", opts.mergeText, err)
				return errCount + 1
			}
			fmt.Fprintf(os.Stderr, "連結テキスト → %s\n", opts.mergeText)
		}
	}
	return errCount
}

func run(args []string) int {
	opts, showHelp, err := parseArgs(args)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
		printUsage()
		return 2
	}
	if showHelp {
		printUsage()
		return 0
	}

	modelDir := opts.modelDir
	if modelDir == "" {
		modelDir = defaultModelDir()
	}
	configDir := opts.configDir
	if configDir == "" {
		configDir = modelDir
	}

	if opts.doctor {
		return runDoctor(modelDir, configDir)
	}
	if len(opts.images) == 0 {
		fmt.Fprintln(os.Stderr, "ERROR: 処理する IMAGE を 1 つ以上指定してください（または --doctor で環境チェック）")
		printUsage()
		return 2
	}

	folioEnabled := opts.stripFolio || opts.stripFolioModeSet || opts.stripMarginSet
	folioOpts := folio.Options{
		Mode:     folio.ModeBoth,
		Margin:   opts.stripMargin,
		JSONMode: folio.JSONRemove,
		MinPages: opts.folioMinPages,
	}
	if opts.stripFolioModeSet {
		folioOpts.Mode = opts.stripFolioMode
	}
	if opts.folioJSONSet {
		folioOpts.JSONMode = opts.folioJSON
	}
	if opts.stripFolioMode == folio.ModeMargin && opts.stripMargin.IsZero() {
		fmt.Fprintln(os.Stderr, "ERROR: --strip-folio-mode=margin には --strip-margin の指定が必要です")
		return 2
	}

	jsonCount := 0
	for _, p := range opts.images {
		if isJSONPath(p) {
			jsonCount++
		}
	}
	if jsonCount > 0 && jsonCount < len(opts.images) {
		fmt.Fprintln(os.Stderr, "ERROR: 画像ファイルと .json ファイルを混在して指定することはできません")
		return 2
	}
	jsonInputMode := jsonCount == len(opts.images)

	if opts.workers < 1 {
		opts.workers = 1
	}
	if opts.verbose && opts.restartAfter != 0 {
		fmt.Fprintf(os.Stderr, "[config] --restart-after=%d は無視されます\n", opts.restartAfter)
	}

	params := config.LoadParamConfig(configDir)
	if opts.verbose && len(params.IgnoredKeys) > 0 {
		fmt.Fprintf(os.Stderr, "[config] Windows 専用キーを無視: %s\n", strings.Join(params.IgnoredKeys, ", "))
	}
	if opts.resizeSet {
		params.Resize = opts.resize
	}
	if opts.detectCutSet {
		params.DetectCutOff = float32(opts.detectCutOff)
	}
	if opts.blankCutSet {
		params.BlankCutoff = opts.blankCutoff
	}
	if opts.deskew {
		params.Deskew = true
	}
	if opts.deskewMaxAngleSet {
		params.DeskewMaxAngle = opts.deskewMaxAngle
	}

	rubyCfg := config.LoadRubyConfig(configDir)
	if opts.noRuby {
		rubyCfg.OutputRuby = false
	}
	if opts.rawOutput {
		rubyCfg.RawOutput = true
	}
	if opts.noText {
		rubyCfg.OutputText = false
	}

	pathCfg := config.LoadPathConfig(configDir)
	outputDir := pathCfg.OutputDir
	if opts.outputDirSet {
		outputDir = opts.outputDir
	}
	override := pathCfg.Override || opts.override

	var validInputs []string
	for _, inp := range opts.images {
		abs, err := filepath.Abs(inp)
		if err != nil {
			fmt.Fprintf(os.Stderr, "WARNING: パス解決に失敗しました、スキップします: %s (%v)\n", inp, err)
			continue
		}
		if _, err := os.Stat(abs); err != nil {
			fmt.Fprintf(os.Stderr, "WARNING: ファイルが見つかりません、スキップします: %s\n", inp)
			continue
		}
		validInputs = append(validInputs, abs)
	}
	if len(validInputs) == 0 {
		fmt.Fprintln(os.Stderr, "処理対象のファイルがありません。")
		return 1
	}

	// JSON direct reprocessing path (no GPU / ONNX initialization).
	if jsonInputMode {
		pages := make([]folio.PageInput, 0, len(validInputs))
		keptPaths := make([]string, 0, len(validInputs))
		errCount := 0
		for _, jp := range validInputs {
			res, err := ocr.ReadJSON(jp)
			if err != nil {
				fmt.Fprintf(os.Stderr, "ERROR: JSON 読み込み失敗 (%s): %v\n", jp, err)
				errCount++
				continue
			}
			var w, h float32
			imgCand := jp[:len(jp)-5] // strip trailing ".json"
			if st, err := os.Stat(imgCand); err == nil && !st.IsDir() {
				if iw, ih, err := imgutil.ReadImageSize(imgCand); err == nil {
					w, h = float32(iw), float32(ih)
				}
			}
			pages = append(pages, folio.PageInput{
				Index:  len(pages),
				Name:   filepath.Base(jp),
				Width:  w,
				Height: h,
				Result: res,
			})
			keptPaths = append(keptPaths, jp)
		}
		if len(pages) == 0 {
			return 1
		}
		var outResults []*ocr.Result
		var reports []folio.PageReport
		if folioEnabled {
			outResults, reports = folio.ProcessPages(pages, folioOpts)
		} else {
			outResults = make([]*ocr.Result, len(pages))
			reports = make([]folio.PageReport, len(pages))
			for i, pg := range pages {
				outResults[i] = pg.Result
				reports[i] = folio.PageReport{PageIndex: pg.Index, PageName: pg.Name, CleanText: pg.Result.Text}
			}
		}
		wErr := writeBatchOutputs(keptPaths, outResults, reports, folioEnabled, folioOpts, opts, outputDir, override, rubyCfg)
		errCount += wErr
		okCount := len(keptPaths) - wErr
		if okCount < 0 {
			okCount = 0
		}
		fmt.Fprintf(os.Stderr, "完了: %d 件成功、%d 件失敗\n", okCount, errCount)
		if errCount > 0 {
			return 1
		}
		return 0
	}

	batchPost := folioEnabled || opts.mergeText != "" || opts.dryRun

	fmt.Fprintln(os.Stderr, "OCR エンジンを初期化しています...")
	tInit := time.Now()
	pipe, err := ocr.NewPipeline(modelDir)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: エンジン初期化に失敗しました: %v\n", err)
		return 1
	}
	defer pipe.Close()
	if opts.verbose {
		fmt.Fprintf(os.Stderr, "[engine] GPU: %s (初期化 %.2fs)\n", pipe.GPUName(), time.Since(tInit).Seconds())
	}

	okCount, errCount := 0, 0
	total := len(validInputs)
	var batchResults []*ocr.Result
	if batchPost {
		batchResults = make([]*ocr.Result, total)
	}

	processOne := func(p *ocr.Pipeline, i int, imgPath string, mu *sync.Mutex) bool {
		if !batchPost {
			outJSON, err := config.ResolveOutputPathWithSuffix(imgPath, outputDir, opts.folioSuffix, override)
			if err != nil {
				if mu != nil {
					mu.Lock()
					defer mu.Unlock()
				}
				fmt.Fprintf(os.Stderr, "[%d/%d] ERROR: 出力先作成に失敗 (%s): %v\n", i+1, total, imgPath, err)
				return false
			}

			res, tm, err := p.ProcessImage(imgPath, params, rubyCfg, opts.verbose)
			if err != nil {
				if mu != nil {
					mu.Lock()
					defer mu.Unlock()
				}
				fmt.Fprintf(os.Stderr, "[%d/%d] ERROR: %s: %v\n", i+1, total, imgPath, err)
				return false
			}

			if err := ocr.WriteJSON(outJSON, res); err != nil {
				if mu != nil {
					mu.Lock()
					defer mu.Unlock()
				}
				fmt.Fprintf(os.Stderr, "[%d/%d] ERROR: JSON 書き込み失敗 (%s): %v\n", i+1, total, outJSON, err)
				return false
			}
			var txtErr error
			outTXT := ""
			if rubyCfg.OutputText {
				outTXT = strings.TrimSuffix(outJSON, ".json") + ".txt"
				txtErr = os.WriteFile(outTXT, []byte(res.Text), 0o644)
			}
			if mu != nil {
				mu.Lock()
			}
			fmt.Fprintf(os.Stderr, "[%d/%d] 完了: %s\n", i+1, total, imgPath)
			if opts.verbose {
				fmt.Fprintf(os.Stderr, "  timing: total=%.1fms (load=%.1f det=%.1f line=%.1f tr=%.1f) boxes=%d->%d\n",
					float64(tm.Total.Microseconds())/1000,
					float64(tm.Load.Microseconds())/1000,
					float64(tm.Detect.Microseconds())/1000,
					float64(tm.LineDetect.Microseconds())/1000,
					float64(tm.Transformer.Microseconds())/1000,
					tm.BoxesRaw, tm.BoxesLine)
			}
			if params.Deskew || (opts.verbose && tm.DeskewConf > 0) {
				if tm.DeskewApplied {
					fmt.Fprintf(os.Stderr, "  deskew=%+.2fdeg (conf=%.2f)\n", tm.DeskewAngle, tm.DeskewConf)
				} else {
					fmt.Fprintf(os.Stderr, "  deskew=%+.2fdeg(skip, conf=%.2f)\n", tm.DeskewAngle, tm.DeskewConf)
				}
			}
			if rubyCfg.OutputText {
				if txtErr != nil {
					fmt.Fprintf(os.Stderr, "WARNING: TXT 書き込み失敗 (%s): %v\n", outTXT, txtErr)
				} else {
					fmt.Fprintf(os.Stderr, "  → %s\n", outTXT)
				}
			}
			fmt.Fprintf(os.Stderr, "  → %s\n", outJSON)
			if mu != nil {
				mu.Unlock()
			}
			if params.SleepWait > 0 && i < total-1 {
				time.Sleep(time.Duration(params.SleepWait * float64(time.Second)))
			}
			return true
		}

		res, tm, err := p.ProcessImage(imgPath, params, rubyCfg, opts.verbose)
		if err != nil {
			if mu != nil {
				mu.Lock()
				defer mu.Unlock()
			}
			fmt.Fprintf(os.Stderr, "[%d/%d] ERROR: %s: %v\n", i+1, total, imgPath, err)
			return false
		}
		batchResults[i] = res
		if mu != nil {
			mu.Lock()
		}
		fmt.Fprintf(os.Stderr, "[%d/%d] OCR完了: %s\n", i+1, total, imgPath)
		if opts.verbose {
			fmt.Fprintf(os.Stderr, "  timing: total=%.1fms (load=%.1f det=%.1f line=%.1f tr=%.1f) boxes=%d->%d\n",
				float64(tm.Total.Microseconds())/1000,
				float64(tm.Load.Microseconds())/1000,
				float64(tm.Detect.Microseconds())/1000,
				float64(tm.LineDetect.Microseconds())/1000,
				float64(tm.Transformer.Microseconds())/1000,
				tm.BoxesRaw, tm.BoxesLine)
		}
		if params.Deskew || (opts.verbose && tm.DeskewConf > 0) {
			if tm.DeskewApplied {
				fmt.Fprintf(os.Stderr, "  deskew=%+.2fdeg (conf=%.2f)\n", tm.DeskewAngle, tm.DeskewConf)
			} else {
				fmt.Fprintf(os.Stderr, "  deskew=%+.2fdeg(skip, conf=%.2f)\n", tm.DeskewAngle, tm.DeskewConf)
			}
		}
		if mu != nil {
			mu.Unlock()
		}
		if params.SleepWait > 0 && i < total-1 {
			time.Sleep(time.Duration(params.SleepWait * float64(time.Second)))
		}
		return true
	}

	if opts.workers > 1 && total > 1 {
		nw := min(opts.workers, total)
		workers := make([]*ocr.Pipeline, nw)
		workers[0] = pipe
		nq := pipe.QueueCount()
		for w := 1; w < nw; w++ {
			// Distribute workers across hardware compute queues while sharing read-only model weights.
			qIdx := uint32(0)
			if nq > 1 {
				qIdx = uint32(w % nq)
			}
			cl, err := pipe.Clone(qIdx)
			if err != nil {
				fmt.Fprintf(os.Stderr, "ERROR: ワーカー %d 初期化失敗: %v\n", w, err)
				for k := 1; k < w; k++ {
					workers[k].Close()
				}
				return 1
			}
			workers[w] = cl
			defer cl.Close()
		}
		if opts.verbose {
			fmt.Fprintf(os.Stderr, "[engine] 並列実行: workers=%d (shared-weight queues=%d)\n", nw, min(nw, nq))
		}
		jobs := make(chan int, total)
		for i := 0; i < total; i++ {
			jobs <- i
		}
		close(jobs)
		var outMu, cntMu sync.Mutex
		var wg sync.WaitGroup
		for w := 0; w < nw; w++ {
			wg.Add(1)
			go func(wp *ocr.Pipeline) {
				defer wg.Done()
				for idx := range jobs {
					ok := processOne(wp, idx, validInputs[idx], &outMu)
					cntMu.Lock()
					if ok {
						okCount++
					} else {
						errCount++
					}
					cntMu.Unlock()
				}
			}(workers[w])
		}
		wg.Wait()
	} else {
		for i, imgPath := range validInputs {
			if processOne(pipe, i, imgPath, nil) {
				okCount++
			} else {
				errCount++
			}
		}
	}

	if batchPost {
		pages := make([]folio.PageInput, total)
		for i, imgPath := range validInputs {
			var w, h float32
			if batchResults[i] != nil {
				w = float32(batchResults[i].ImageWidth)
				h = float32(batchResults[i].ImageHeight)
			}
			pages[i] = folio.PageInput{
				Index:  i,
				Name:   filepath.Base(imgPath),
				Width:  w,
				Height: h,
				Result: batchResults[i],
			}
		}
		var outResults []*ocr.Result
		var reports []folio.PageReport
		if folioEnabled {
			outResults, reports = folio.ProcessPages(pages, folioOpts)
		} else {
			outResults = batchResults
			reports = make([]folio.PageReport, total)
			for i, pg := range pages {
				ct := ""
				if pg.Result != nil {
					ct = pg.Result.Text
				}
				reports[i] = folio.PageReport{PageIndex: i, PageName: pg.Name, CleanText: ct}
			}
		}
		wErr := writeBatchOutputs(validInputs, outResults, reports, folioEnabled, folioOpts, opts, outputDir, override, rubyCfg)
		errCount += wErr
		okCount = total - errCount
		if okCount < 0 {
			okCount = 0
		}
	}

	fmt.Fprintf(os.Stderr, "完了: %d 件成功、%d 件失敗\n", okCount, errCount)
	if errCount > 0 {
		return 1
	}
	return 0
}

func main() {
	os.Exit(run(os.Args[1:]))
}
