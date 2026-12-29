package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/sasasin/ftcn-ocr/internal/config"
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
	detectCutSet  bool
	detectCutOff  float64
	blankCutSet   bool
	blankCutoff   float64
	images        []string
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
  --no-ruby                ルビ文字列を出力しない（output_ruby:0 と同じ）
  --raw-output             ルビ制御文字（U+FFF9〜U+FFFB）をそのまま出力する
  --no-text                .txt ファイルを出力しない（output_text:0 と同じ）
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

	var validImages []string
	for _, img := range opts.images {
		abs, err := filepath.Abs(img)
		if err != nil {
			fmt.Fprintf(os.Stderr, "WARNING: パス解決に失敗しました、スキップします: %s (%v)\n", img, err)
			continue
		}
		if _, err := os.Stat(abs); err != nil {
			fmt.Fprintf(os.Stderr, "WARNING: ファイルが見つかりません、スキップします: %s\n", img)
			continue
		}
		validImages = append(validImages, abs)
	}
	if len(validImages) == 0 {
		fmt.Fprintln(os.Stderr, "処理対象の画像ファイルがありません。")
		return 1
	}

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
	total := len(validImages)
	processOne := func(p *ocr.Pipeline, i int, imgPath string, mu *sync.Mutex) bool {
		outJSON, err := config.ResolveOutputPath(imgPath, outputDir, override)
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

	if opts.workers > 1 && total > 1 {
		nw := min(opts.workers, total)
		workers := make([]*ocr.Pipeline, nw)
		workers[0] = pipe
		for w := 1; w < nw; w++ {
			// Bind all workers to queue 0 so GPU submits serialize via queueMu[0] while CPU stages overlap.
			// Concurrent submissions across separate compute queues trigger non-deterministic corruption on Mesa RADV 26.2.4 (gfx1201).
			cl, err := pipe.Clone(0)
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
			fmt.Fprintf(os.Stderr, "[engine] 並列実行: workers=%d (shared-weight queue=0)\n", nw)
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
					ok := processOne(wp, idx, validImages[idx], &outMu)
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
		for i, imgPath := range validImages {
			if processOne(pipe, i, imgPath, nil) {
				okCount++
			} else {
				errCount++
			}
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
