package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/sasasin/shahon/internal/config"
	"github.com/sasasin/shahon/internal/folio"
	"github.com/sasasin/shahon/internal/imgutil"
	"github.com/sasasin/shahon/internal/modelpath"
	"github.com/sasasin/shahon/internal/ocr"
)

// version is optionally set at link time via -ldflags "-X main.version=v0.1.0".
var version = ""

type cliOpts struct {
	modelDir          string
	configDir         string
	gpu               string
	outputDir         string
	outputDirSet      bool
	override          bool
	verbose           bool
	workers           int
	restartAfter      int
	doctor            bool
	version           bool
	resizeSet         bool
	resize            float64
	noRuby            bool
	rawOutput         bool
	noText            bool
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

func fallbackConfigDir() string {
	exe, err := os.Executable()
	if err != nil {
		return "."
	}
	return filepath.Dir(exe)
}

func printUsage() {
	fmt.Fprintf(os.Stderr, `使い方: shahon [オプション] [IMAGE ...]

位置引数:
  IMAGE                    処理する画像ファイル（JPEG / PNG / GIF。--doctor 使用時は不要）

オプション:
  --model-dir PATH         ONNX モデルのあるディレクトリ
                           （既定: 環境変数 SHAHON_MODEL_DIR、Hugging Face キャッシュ自動探索、または実行ファイルと同ディレクトリ）
  --engine-dir PATH        --model-dir の互換エイリアス
  --config-dir PATH        *.config ファイルのあるディレクトリ（既定: model-dir と同じ）
  --gpu SPEC               使用する Vulkan GPU（デバイス番号または名称の部分一致。既定: SHAHON_GPU または自動選択）
  --output-dir PATH        出力ディレクトリ（path.config の設定より優先）
  --override               既存の出力ファイルを上書きする（path.config より優先）
  -v, --verbose            詳細ログを stderr に表示する
  -j N, --workers N        実行モード／CPU ワーカー数（既定: 0=自動ストリーミング並列、1=逐次・省メモリ、N>=2=CPU ワーカー上限）
  --restart-after N        互換オプション（無視）
  --doctor                 Vulkan デバイスおよび必須モデルの存在を確認する
  --version                バージョン情報を表示して終了する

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

func parseNonNegInt(v, label string) (int, error) {
	n, err := strconv.Atoi(v)
	if err != nil || n < 0 {
		return 0, fmt.Errorf("不正な %s 値: %s", label, v)
	}
	return n, nil
}

func parseFloatOpt(v, label string) (float64, error) {
	f, err := strconv.ParseFloat(v, 64)
	if err != nil {
		return 0, fmt.Errorf("不正な %s 値: %s", label, v)
	}
	return f, nil
}

func applyFolioOption(opts *cliOpts, name, v string) error {
	switch name {
	case "--strip-folio-mode":
		m, err := folio.ParseMode(v)
		if err != nil {
			return err
		}
		opts.stripFolioMode, opts.stripFolioModeSet, opts.stripFolio = m, true, true
	case "--strip-margin":
		ms, err := folio.ParseMarginSpec(v)
		if err != nil {
			return err
		}
		opts.stripMargin, opts.stripMarginSet = ms, true
	case "--folio-json":
		jm, err := folio.ParseJSONMode(v)
		if err != nil {
			return err
		}
		opts.folioJSON, opts.folioJSONSet = jm, true
	case "--folio-suffix":
		opts.folioSuffix = v
	case "--folio-min-pages":
		n, err := parseNonNegInt(v, "folio-min-pages")
		if err != nil {
			return err
		}
		opts.folioMinPages = n
	case "--folio-report":
		opts.folioReport = v
	case "--merge-text":
		opts.mergeText = v
	case "--page-sep":
		opts.pageSep, opts.pageSepSet = v, true
	}
	return nil
}

func applyNumericOption(opts *cliOpts, name, v string) error {
	switch name {
	case "-j", "--workers":
		n, err := parseNonNegInt(v, "workers")
		if err != nil {
			return err
		}
		opts.workers = n
	case "--restart-after":
		n, err := parseNonNegInt(v, "restart-after")
		if err != nil {
			return err
		}
		opts.restartAfter = n
	case "--resize":
		f, err := parseFloatOpt(v, "resize")
		if err != nil || f <= 0 {
			return fmt.Errorf("不正な resize 値: %s", v)
		}
		opts.resize, opts.resizeSet = f, true
	case "--detect-cut-off":
		f, err := parseFloatOpt(v, "detect-cut-off")
		if err != nil {
			return err
		}
		opts.detectCutOff, opts.detectCutSet = f, true
	case "--blank-cutoff":
		f, err := parseFloatOpt(v, "blank-cutoff")
		if err != nil {
			return err
		}
		opts.blankCutoff, opts.blankCutSet = f, true
	case "--deskew-max-angle":
		f, err := parseFloatOpt(v, "deskew-max-angle")
		if err != nil || f < 0.5 || f > 25.0 {
			return fmt.Errorf("不正な deskew-max-angle 値: %s (0.5〜25.0)", v)
		}
		opts.deskewMaxAngle, opts.deskewMaxAngleSet, opts.deskew = f, true, true
	}
	return nil
}

func applyFlag(opts *cliOpts, name string, getVal func() (string, error)) error {
	var err error
	switch name {
	case "--model-dir", "--engine-dir":
		opts.modelDir, err = getVal()
	case "--config-dir":
		opts.configDir, err = getVal()
	case "--gpu":
		opts.gpu, err = getVal()
	case "--output-dir":
		opts.outputDir, err = getVal()
		opts.outputDirSet = err == nil
	case "--override":
		opts.override = true
	case "-v", "--verbose":
		opts.verbose = true
	case "--doctor":
		opts.doctor = true
	case "--version":
		opts.version = true
	case "--no-ruby":
		opts.noRuby = true
	case "--raw-output":
		opts.rawOutput = true
	case "--no-text":
		opts.noText = true
	case "--deskew":
		opts.deskew = true
	case "--strip-folio":
		opts.stripFolio = true
	case "--dry-run":
		opts.dryRun = true
	case "-j", "--workers", "--restart-after", "--resize", "--detect-cut-off", "--blank-cutoff", "--deskew-max-angle":
		if v, gErr := getVal(); gErr != nil {
			err = gErr
		} else {
			err = applyNumericOption(opts, name, v)
		}
	case "--strip-folio-mode", "--strip-margin", "--folio-json", "--folio-suffix", "--folio-min-pages", "--folio-report", "--merge-text", "--page-sep":
		if v, gErr := getVal(); gErr != nil {
			err = gErr
		} else {
			err = applyFolioOption(opts, name, v)
		}
	default:
		return fmt.Errorf("不明なオプション: %s", name)
	}
	return err
}

// parseArgs parses flags and positional arguments in any order (like Python argparse).
func parseArgs(args []string) (cliOpts, bool, error) {
	opts := cliOpts{workers: 0}
	endOfFlags := false
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if endOfFlags || !strings.HasPrefix(arg, "-") || arg == "-" {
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
		name, val, hasEq := strings.Cut(arg, "=")
		getVal := func() (string, error) {
			if hasEq {
				return val, nil
			}
			if i+1 >= len(args) {
				return "", fmt.Errorf("オプション %s には値が必要です", name)
			}
			i++
			return args[i], nil
		}
		if err := applyFlag(&opts, name, getVal); err != nil {
			return opts, false, err
		}
	}
	return opts, false, nil
}

type runContext struct {
	opts         cliOpts
	modelDir     string
	modelDirErr  error
	configDir    string
	gpuSpec      string
	folioEnabled bool
	folioOpts    folio.Options
	params       config.ParamConfig
	rubyCfg      config.RubyConfig
	outputDir    string
	override     bool
	validInputs  []string
	jsonMode     bool
}

func buildRunContext(opts cliOpts) (runContext, int) {
	rc := runContext{opts: opts}
	rc.modelDir, rc.modelDirErr = modelpath.ResolveDir(modelpath.Options{ModelDir: opts.modelDir})
	rc.configDir = opts.configDir
	if rc.configDir == "" {
		if explicit := modelpath.ExplicitDir(opts.modelDir); explicit != "" {
			rc.configDir = explicit
		} else if rc.modelDir != "" {
			rc.configDir = rc.modelDir
		} else {
			rc.configDir = fallbackConfigDir()
		}
	}
	rc.gpuSpec = opts.gpu
	if rc.gpuSpec == "" {
		rc.gpuSpec = os.Getenv("SHAHON_GPU")
	}
	if opts.doctor {
		return rc, 0
	}
	if len(opts.images) == 0 {
		fmt.Fprintln(os.Stderr, "ERROR: 処理する IMAGE を 1 つ以上指定してください（または --doctor で環境チェック）")
		printUsage()
		return rc, 2
	}
	rc.folioEnabled = opts.stripFolio || opts.stripFolioModeSet || opts.stripMarginSet
	rc.folioOpts = folio.Options{
		Mode:     folio.ModeBoth,
		Margin:   opts.stripMargin,
		JSONMode: folio.JSONRemove,
		MinPages: opts.folioMinPages,
	}
	if opts.stripFolioModeSet {
		rc.folioOpts.Mode = opts.stripFolioMode
	}
	if opts.folioJSONSet {
		rc.folioOpts.JSONMode = opts.folioJSON
	}
	if opts.stripFolioMode == folio.ModeMargin && opts.stripMargin.IsZero() {
		fmt.Fprintln(os.Stderr, "ERROR: --strip-folio-mode=margin には --strip-margin の指定が必要です")
		return rc, 2
	}
	jsonCount := 0
	for _, p := range opts.images {
		if isJSONPath(p) {
			jsonCount++
		}
	}
	if jsonCount > 0 && jsonCount < len(opts.images) {
		fmt.Fprintln(os.Stderr, "ERROR: 画像ファイルと .json ファイルを混在して指定することはできません")
		return rc, 2
	}
	rc.jsonMode = jsonCount == len(opts.images)
	rc.loadConfigs()
	rc.validInputs = resolveValidInputs(opts.images)
	if len(rc.validInputs) == 0 {
		fmt.Fprintln(os.Stderr, "処理対象のファイルがありません。")
		return rc, 1
	}
	return rc, -1
}

func (rc *runContext) loadConfigs() {
	if rc.opts.verbose && rc.opts.restartAfter != 0 {
		fmt.Fprintf(os.Stderr, "[config] --restart-after=%d は無視されます\n", rc.opts.restartAfter)
	}
	rc.params = config.LoadParamConfig(rc.configDir)
	if rc.opts.verbose && len(rc.params.IgnoredKeys) > 0 {
		fmt.Fprintf(os.Stderr, "[config] Windows 専用キーを無視: %s\n", strings.Join(rc.params.IgnoredKeys, ", "))
	}
	if rc.opts.resizeSet {
		rc.params.Resize = rc.opts.resize
	}
	if rc.opts.detectCutSet {
		rc.params.DetectCutOff = float32(rc.opts.detectCutOff)
	}
	if rc.opts.blankCutSet {
		rc.params.BlankCutoff = rc.opts.blankCutoff
	}
	if rc.opts.deskew {
		rc.params.Deskew = true
	}
	if rc.opts.deskewMaxAngleSet {
		rc.params.DeskewMaxAngle = rc.opts.deskewMaxAngle
	}
	rc.rubyCfg = config.LoadRubyConfig(rc.configDir)
	if rc.opts.noRuby {
		rc.rubyCfg.OutputRuby = false
	}
	if rc.opts.rawOutput {
		rc.rubyCfg.RawOutput = true
	}
	if rc.opts.noText {
		rc.rubyCfg.OutputText = false
	}
	pathCfg := config.LoadPathConfig(rc.configDir)
	rc.outputDir = pathCfg.OutputDir
	if rc.opts.outputDirSet {
		rc.outputDir = rc.opts.outputDir
	}
	rc.override = pathCfg.Override || rc.opts.override
}

func resolveValidInputs(inputs []string) []string {
	var valid []string
	for _, inp := range inputs {
		abs, err := filepath.Abs(inp)
		if err != nil {
			fmt.Fprintf(os.Stderr, "WARNING: パス解決に失敗しました、スキップします: %s (%v)\n", inp, err)
			continue
		}
		if _, err := os.Stat(abs); err != nil {
			fmt.Fprintf(os.Stderr, "WARNING: ファイルが見つかりません、スキップします: %s\n", inp)
			continue
		}
		valid = append(valid, abs)
	}
	return valid
}

func (rc runContext) applyFolioOrPassthrough(pages []folio.PageInput, raw []*ocr.Result) ([]*ocr.Result, []folio.PageReport) {
	if rc.folioEnabled {
		return folio.ProcessPages(pages, rc.folioOpts)
	}
	reports := make([]folio.PageReport, len(pages))
	for i, pg := range pages {
		ct := ""
		if pg.Result != nil {
			ct = pg.Result.Text
		}
		reports[i] = folio.PageReport{PageIndex: pg.Index, PageName: pg.Name, CleanText: ct}
	}
	return raw, reports
}

func (rc runContext) runJSONMode() int {
	pages := make([]folio.PageInput, 0, len(rc.validInputs))
	keptPaths := make([]string, 0, len(rc.validInputs))
	rawResults := make([]*ocr.Result, 0, len(rc.validInputs))
	errCount := 0
	for _, jp := range rc.validInputs {
		res, err := ocr.ReadJSON(jp)
		if err != nil {
			fmt.Fprintf(os.Stderr, "ERROR: JSON 読み込み失敗 (%s): %v\n", jp, err)
			errCount++
			continue
		}
		var w, h float32
		if st, err := os.Stat(jp[:len(jp)-5]); err == nil && !st.IsDir() {
			if iw, ih, err := imgutil.ReadImageSize(jp[:len(jp)-5]); err == nil {
				w, h = float32(iw), float32(ih)
			}
		}
		pages = append(pages, folio.PageInput{Index: len(pages), Name: filepath.Base(jp), Width: w, Height: h, Result: res})
		rawResults = append(rawResults, res)
		keptPaths = append(keptPaths, jp)
	}
	if len(pages) == 0 {
		return 1
	}
	outResults, reports := rc.applyFolioOrPassthrough(pages, rawResults)
	wErr := writeBatchOutputs(batchOutputReq{
		inputPaths: keptPaths, results: outResults, reports: reports,
		folioEnabled: rc.folioEnabled, folioOpts: rc.folioOpts, opts: rc.opts,
		outputDir: rc.outputDir, override: rc.override, rubyCfg: rc.rubyCfg,
	})
	errCount += wErr
	okCount := max(len(keptPaths)-wErr, 0)
	fmt.Fprintf(os.Stderr, "完了: %d 件成功、%d 件失敗\n", okCount, errCount)
	if errCount > 0 {
		return 1
	}
	return 0
}

type pageRunner struct {
	rc           runContext
	batchPost    bool
	batchResults []*ocr.Result
	outMu, cntMu sync.Mutex
	okCount      int
	errCount     int
}

func (pr *pageRunner) handleDone(i int, imgPath string, res *ocr.Result, tm ocr.Timing, err error) {
	total := len(pr.rc.validInputs)
	if err != nil {
		pr.recordError(fmt.Sprintf("[%d/%d] ERROR: %s: %v\n", i+1, total, imgPath, err))
		return
	}
	if pr.batchPost {
		pr.batchResults[i] = res
		pr.outMu.Lock()
		fmt.Fprintf(os.Stderr, "[%d/%d] OCR完了: %s\n%s", i+1, total, imgPath, formatPageMeta(tm, pr.rc.params, pr.rc.opts.verbose))
		pr.outMu.Unlock()
		pr.addOK()
		return
	}
	outJSON, pathErr := config.ResolveOutputPathWithSuffix(imgPath, pr.rc.outputDir, pr.rc.opts.folioSuffix, pr.rc.override)
	if pathErr != nil {
		pr.recordError(fmt.Sprintf("[%d/%d] ERROR: 出力先作成に失敗 (%s): %v\n", i+1, total, imgPath, pathErr))
		return
	}
	if wErr := ocr.WriteJSON(outJSON, res); wErr != nil {
		pr.recordError(fmt.Sprintf("[%d/%d] ERROR: JSON 書き込み失敗 (%s): %v\n", i+1, total, outJSON, wErr))
		return
	}
	var txtErr error
	outTXT := ""
	if pr.rc.rubyCfg.OutputText {
		outTXT = strings.TrimSuffix(outJSON, ".json") + ".txt"
		txtErr = os.WriteFile(outTXT, []byte(res.Text), 0o644)
	}
	pr.outMu.Lock()
	fmt.Fprintf(os.Stderr, "[%d/%d] 完了: %s\n%s", i+1, total, imgPath, formatPageMeta(tm, pr.rc.params, pr.rc.opts.verbose))
	if pr.rc.rubyCfg.OutputText {
		if txtErr != nil {
			fmt.Fprintf(os.Stderr, "WARNING: TXT 書き込み失敗 (%s): %v\n", outTXT, txtErr)
		} else {
			fmt.Fprintf(os.Stderr, "  → %s\n", outTXT)
		}
	}
	fmt.Fprintf(os.Stderr, "  → %s\n", outJSON)
	pr.outMu.Unlock()
	pr.addOK()
}

func (pr *pageRunner) recordError(msg string) {
	pr.outMu.Lock()
	fmt.Fprint(os.Stderr, msg)
	pr.outMu.Unlock()
	pr.cntMu.Lock()
	pr.errCount++
	pr.cntMu.Unlock()
}

func (pr *pageRunner) addOK() {
	pr.cntMu.Lock()
	pr.okCount++
	pr.cntMu.Unlock()
}

func (rc runContext) runImageMode() int {
	if rc.modelDirErr != nil {
		fmt.Fprintf(os.Stderr, "ERROR: %v\n", rc.modelDirErr)
		return 1
	}
	if rc.opts.verbose {
		fmt.Fprintf(os.Stderr, "[engine] model-dir: %s\n", rc.modelDir)
	}
	fmt.Fprintln(os.Stderr, "OCR エンジンを初期化しています...")
	tInit := time.Now()
	pipe, err := ocr.NewPipelineWithGPU(rc.modelDir, rc.gpuSpec, false)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: エンジン初期化に失敗しました: %v\n", err)
		return 1
	}
	defer pipe.Close()
	if rc.opts.verbose {
		fmt.Fprintf(os.Stderr, "[engine] GPU: %s (初期化 %.2fs)\n", pipe.GPUName(), time.Since(tInit).Seconds())
	}

	total := len(rc.validInputs)
	batchPost := rc.folioEnabled || rc.opts.mergeText != "" || rc.opts.dryRun
	pr := &pageRunner{rc: rc, batchPost: batchPost}
	if batchPost {
		pr.batchResults = make([]*ocr.Result, total)
	}
	rc.runPages(pipe, pr)
	if batchPost {
		pages := make([]folio.PageInput, total)
		for i, imgPath := range rc.validInputs {
			var w, h float32
			if pr.batchResults[i] != nil {
				w, h = float32(pr.batchResults[i].ImageWidth), float32(pr.batchResults[i].ImageHeight)
			}
			pages[i] = folio.PageInput{Index: i, Name: filepath.Base(imgPath), Width: w, Height: h, Result: pr.batchResults[i]}
		}
		outResults, reports := rc.applyFolioOrPassthrough(pages, pr.batchResults)
		wErr := writeBatchOutputs(batchOutputReq{
			inputPaths: rc.validInputs, results: outResults, reports: reports,
			folioEnabled: rc.folioEnabled, folioOpts: rc.folioOpts, opts: rc.opts,
			outputDir: rc.outputDir, override: rc.override, rubyCfg: rc.rubyCfg,
		})
		pr.errCount += wErr
		pr.okCount = max(total-pr.errCount, 0)
	}
	fmt.Fprintf(os.Stderr, "完了: %d 件成功、%d 件失敗\n", pr.okCount, pr.errCount)
	if pr.errCount > 0 {
		return 1
	}
	return 0
}

func (rc runContext) runPages(pipe *ocr.Pipeline, pr *pageRunner) {
	total := len(rc.validInputs)
	if rc.params.SleepWait > 0 || rc.opts.workers == 1 || total == 1 {
		for i, imgPath := range rc.validInputs {
			res, tm, err := pipe.ProcessImage(imgPath, rc.params, rc.rubyCfg, rc.opts.verbose)
			pr.handleDone(i, imgPath, res, tm, err)
			if rc.params.SleepWait > 0 && i < total-1 {
				time.Sleep(time.Duration(rc.params.SleepWait * float64(time.Second)))
			}
		}
		return
	}
	if rc.opts.verbose {
		mode := "auto"
		if rc.opts.workers > 1 {
			mode = fmt.Sprintf("workers=%d", rc.opts.workers)
		}
		fmt.Fprintf(os.Stderr, "[engine] ストリーミング並列実行: %s (hardware queues=%d)\n", mode, pipe.QueueCount())
	}
	pipe.ProcessBatch(rc.validInputs, rc.params, rc.rubyCfg, ocr.BatchOptions{
		Workers: rc.opts.workers, Verbose: rc.opts.verbose, OnPageDone: pr.handleDone,
	})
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
	if opts.version {
		fmt.Println(versionString())
		return 0
	}
	rc, exitCode := buildRunContext(opts)
	if opts.doctor {
		return runDoctor(opts.modelDir, rc.configDir, rc.gpuSpec)
	}
	if exitCode >= 0 {
		return exitCode
	}
	if rc.jsonMode {
		return rc.runJSONMode()
	}
	return rc.runImageMode()
}

func main() {
	os.Exit(run(os.Args[1:]))
}
