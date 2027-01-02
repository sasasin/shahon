package main

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"strings"
	"sync"

	"github.com/sasasin/shahon/internal/config"
	"github.com/sasasin/shahon/internal/engine"
	"github.com/sasasin/shahon/internal/folio"
	"github.com/sasasin/shahon/internal/modelpath"
	"github.com/sasasin/shahon/internal/ocr"
	"github.com/sasasin/shahon/internal/vk"
)

func formatVCSRev(settings []debug.BuildSetting) string {
	var rev, modified string
	for _, s := range settings {
		switch s.Key {
		case "vcs.revision":
			rev = s.Value
		case "vcs.modified":
			modified = s.Value
		}
	}
	if rev == "" {
		return ""
	}
	if len(rev) > 7 {
		rev = rev[:7]
	}
	if modified == "true" {
		rev += "+dirty"
	}
	return rev
}

func formatVersion(explicit string, bi *debug.BuildInfo, goos, goarch string) string {
	goVer := runtime.Version()
	if bi != nil && bi.GoVersion != "" {
		goVer = bi.GoVersion
	}
	if v := strings.TrimSpace(explicit); v != "" {
		return fmt.Sprintf("shahon %s (%s %s/%s)", v, goVer, goos, goarch)
	}
	if bi != nil && bi.Main.Version != "" && bi.Main.Version != "(devel)" {
		return fmt.Sprintf("shahon %s (%s %s/%s)", bi.Main.Version, goVer, goos, goarch)
	}
	if bi != nil {
		if rev := formatVCSRev(bi.Settings); rev != "" {
			return fmt.Sprintf("shahon dev (%s, %s %s/%s)", rev, goVer, goos, goarch)
		}
	}
	return fmt.Sprintf("shahon dev (%s %s/%s)", goVer, goos, goarch)
}

func versionString() string {
	bi, _ := debug.ReadBuildInfo()
	return formatVersion(version, bi, runtime.GOOS, runtime.GOARCH)
}

func doctorCheckModels(explicitOpt string) int {
	explicit := modelpath.ExplicitDir(explicitOpt)
	resolved, resolveErr := modelpath.ResolveDir(modelpath.Options{ModelDir: explicitOpt})
	if resolveErr == nil {
		fmt.Printf("\nmodel-dir: %s\n", resolved)
		for _, f := range modelpath.RequiredFiles {
			fmt.Printf("  [OK]      %s\n", f)
		}
		if _, err := os.Stat(filepath.Join(resolved, "CodeDecoder.onnx")); err == nil {
			fmt.Println("  [--]      CodeDecoder.onnx  (未使用・省略可)")
		}
		return 0
	}
	if explicit == "" {
		fmt.Println("\nmodel-dir: (not found)")
		for _, f := range modelpath.RequiredFiles {
			fmt.Printf("  [MISSING] %s\n", f)
		}
		fmt.Printf("  hint: %s\n", modelpath.DownloadHint)
		return len(modelpath.RequiredFiles)
	}
	fmt.Printf("\nmodel-dir: %s\n", explicit)
	missing := 0
	for _, f := range modelpath.RequiredFiles {
		if st, err := os.Stat(filepath.Join(explicit, f)); err == nil && !st.IsDir() {
			fmt.Printf("  [OK]      %s\n", f)
		} else {
			fmt.Printf("  [MISSING] %s\n", f)
			missing++
		}
	}
	if _, err := os.Stat(filepath.Join(explicit, "CodeDecoder.onnx")); err == nil {
		fmt.Println("  [--]      CodeDecoder.onnx  (未使用・省略可)")
	}
	if missing > 0 {
		fmt.Printf("  hint: %s\n", modelpath.DownloadHint)
	}
	return missing
}

func runDoctor(explicitModelDir, configDir, gpuSpec string) int {
	fmt.Println("[doctor] 環境チェック")
	missing := 0

	fmt.Println("\nvulkan:")
	devs, listErr := vk.ListDevices()
	ctx, err := vk.NewContextWithGPU(gpuSpec)
	if listErr == nil && len(devs) > 0 {
		fmt.Println("  devices:")
		for _, d := range devs {
			tag := ""
			if ctx != nil && d.Index == ctx.Info.DeviceIndex {
				tag = " *selected"
			} else if !d.Supported {
				tag = fmt.Sprintf(" (unsupported: %s)", d.Reason)
			}
			fmt.Printf("    [%d] %s [%s, Vulkan %s]%s\n",
				d.Index, d.Name, vk.DeviceTypeName(d.DeviceType), vk.FormatAPIVersion(d.APIVersion), tag)
		}
	}
	if err != nil {
		fmt.Printf("  [NG]      libvulkan.so.1 / GPU 初期化失敗: %v\n", err)
		missing++
	} else {
		fmt.Printf("  [OK]      %s (Vulkan %s)\n", ctx.Info.Name, vk.FormatAPIVersion(ctx.Info.APIVersion))
		fmt.Printf("            subgroup:  native=%d (sizeControl32=%v, range=%d..%d)\n",
			ctx.Info.SubgroupSize, ctx.Info.HasSubgroupSizeControl,
			ctx.Info.MinSubgroupSize, ctx.Info.MaxSubgroupSize)
		precMode, precErr := engine.ResolvePrecisionMode(ctx)
		if precErr != nil {
			fmt.Printf("  [NG]      precision: %v\n", precErr)
			missing++
		} else {
			fmt.Printf("            precision: %s (CoopMat F16=%v, FP8=%v)\n",
				precMode, engine.SupportsCoopF16(ctx), engine.SupportsCoopFP8E4M3(ctx))
		}
		ctx.Close()
	}

	missing += doctorCheckModels(explicitModelDir)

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
		if err := writeReportFile(reportPath, text); err != nil {
			return err
		}
	}
	if showOnStderr {
		fmt.Fprint(os.Stderr, text)
	}
	return nil
}

func writeReportFile(reportPath, text string) error {
	if dir := filepath.Dir(reportPath); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	return os.WriteFile(reportPath, []byte(text), 0o644)
}

type batchOutputReq struct {
	inputPaths   []string
	results      []*ocr.Result
	reports      []folio.PageReport
	folioEnabled bool
	folioOpts    folio.Options
	opts         cliOpts
	outputDir    string
	override     bool
	rubyCfg      config.RubyConfig
}

type batchOutLog struct {
	errMsg string
	okMsg  string
	failed bool
}

func (r batchOutputReq) writeOne(i int) batchOutLog {
	total := len(r.inputPaths)
	srcPath := r.inputPaths[i]
	res := r.results[i]
	if res == nil {
		return batchOutLog{failed: true}
	}
	outJSON, err := config.ResolveOutputPathWithSuffix(srcPath, r.outputDir, r.opts.folioSuffix, r.override)
	if err != nil {
		return batchOutLog{errMsg: fmt.Sprintf("[%d/%d] ERROR: 出力先作成に失敗 (%s): %v\n", i+1, total, srcPath, err), failed: true}
	}
	if err := ocr.WriteJSON(outJSON, res); err != nil {
		return batchOutLog{errMsg: fmt.Sprintf("[%d/%d] ERROR: JSON 書き込み失敗 (%s): %v\n", i+1, total, outJSON, err), failed: true}
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "[%d/%d] 完了: %s\n", i+1, total, srcPath)
	if r.rubyCfg.OutputText {
		txt := res.Text
		if r.folioEnabled && r.folioOpts.JSONMode == folio.JSONKeep {
			txt = r.reports[i].CleanText
		}
		outTXT := strings.TrimSuffix(outJSON, ".json") + ".txt"
		if txtErr := os.WriteFile(outTXT, []byte(txt), 0o644); txtErr != nil {
			fmt.Fprintf(&sb, "WARNING: TXT 書き込み失敗 (%s): %v\n", outTXT, txtErr)
		} else {
			fmt.Fprintf(&sb, "  → %s\n", outTXT)
		}
	}
	fmt.Fprintf(&sb, "  → %s\n", outJSON)
	return batchOutLog{okMsg: sb.String()}
}

func (r batchOutputReq) writeAllLogs() int {
	total := len(r.inputPaths)
	logs := make([]batchOutLog, total)
	if total >= 4 {
		nw := min(runtime.GOMAXPROCS(0), total)
		jobs := make(chan int, total)
		for i := range total {
			jobs <- i
		}
		close(jobs)
		var wg sync.WaitGroup
		for range nw {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for i := range jobs {
					logs[i] = r.writeOne(i)
				}
			}()
		}
		wg.Wait()
	} else {
		for i := range total {
			logs[i] = r.writeOne(i)
		}
	}
	errCount := 0
	for _, lg := range logs {
		if lg.failed {
			errCount++
		}
		if lg.errMsg != "" {
			fmt.Fprint(os.Stderr, lg.errMsg)
		}
		if lg.okMsg != "" {
			fmt.Fprint(os.Stderr, lg.okMsg)
		}
	}
	return errCount
}

func (r batchOutputReq) writeMergedText() error {
	if r.opts.mergeText == "" {
		return nil
	}
	sep := "\n\n"
	if r.opts.pageSepSet {
		sep = unescapeSep(r.opts.pageSep)
	}
	texts := make([]string, len(r.inputPaths))
	for i := range r.inputPaths {
		if r.results[i] == nil {
			continue
		}
		if r.folioEnabled && r.folioOpts.JSONMode == folio.JSONKeep {
			texts[i] = r.reports[i].CleanText
		} else {
			texts[i] = r.results[i].Text
		}
	}
	merged := folio.MergeTexts(texts, sep)
	if dir := filepath.Dir(r.opts.mergeText); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return fmt.Errorf("連結テキスト出力先作成失敗 (%s): %w", r.opts.mergeText, err)
		}
	}
	if err := os.WriteFile(r.opts.mergeText, []byte(merged), 0o644); err != nil {
		return fmt.Errorf("連結テキスト書き込み失敗 (%s): %w", r.opts.mergeText, err)
	}
	fmt.Fprintf(os.Stderr, "連結テキスト → %s\n", r.opts.mergeText)
	return nil
}

func writeBatchOutputs(r batchOutputReq) int {
	if r.folioEnabled {
		repText := folio.FormatReport(r.reports)
		if err := writeReport(r.opts.folioReport, repText, r.opts.dryRun || r.opts.verbose); err != nil {
			fmt.Fprintf(os.Stderr, "ERROR: レポート書き込み失敗: %v\n", err)
			return 1
		}
	}
	if r.opts.dryRun {
		return 0
	}
	errCount := r.writeAllLogs()
	if err := r.writeMergedText(); err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
		return errCount + 1
	}
	return errCount
}

func formatPageMeta(tm ocr.Timing, params config.ParamConfig, verbose bool) string {
	var sb strings.Builder
	if verbose {
		fmt.Fprintf(&sb, "  timing: total=%.1fms (load=%.1f det=%.1f line=%.1f tr=%.1f) boxes=%d->%d\n",
			float64(tm.Total.Microseconds())/1000,
			float64(tm.Load.Microseconds())/1000,
			float64(tm.Detect.Microseconds())/1000,
			float64(tm.LineDetect.Microseconds())/1000,
			float64(tm.Transformer.Microseconds())/1000,
			tm.BoxesRaw, tm.BoxesLine)
	}
	if params.Deskew || (verbose && tm.DeskewConf > 0) {
		if tm.DeskewApplied {
			fmt.Fprintf(&sb, "  deskew=%+.2fdeg (conf=%.2f)\n", tm.DeskewAngle, tm.DeskewConf)
		} else {
			fmt.Fprintf(&sb, "  deskew=%+.2fdeg(skip, conf=%.2f)\n", tm.DeskewAngle, tm.DeskewConf)
		}
	}
	return sb.String()
}
