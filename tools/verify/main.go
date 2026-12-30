package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"
)

type stepMeta struct {
	Name       string  `json:"name"`
	Cmd        string  `json:"cmd"`
	Status     string  `json:"status"`
	DurationMS float64 `json:"duration_ms"`
	LogFile    string  `json:"log_file"`
}

type runMeta struct {
	Timestamp     string     `json:"timestamp"`
	Mode          string     `json:"mode"`
	GitCommit     string     `json:"git_commit"`
	GitDirty      bool       `json:"git_dirty"`
	GPUName       string     `json:"gpu_name"`
	CPUModel      string     `json:"cpu_model"`
	PowerCapW     float64    `json:"power_cap_w"`
	PrecisionMode string     `json:"precision_mode"`
	GPUProf       bool       `json:"gpu_prof"`
	Steps         []stepMeta `json:"steps"`
}

type goldenMetrics struct {
	Wrote      int
	Checked    int
	Matched    int
	Mismatched int
	TotalEdits int
	RefRunes   int
	CER        float64
	MaxPageCER float64
	MaxAllowed float64
}

type benchMetrics struct {
	PowerCapW     float64
	PrecisionMode string
	Pages         int
	WallMS        float64
	PagesPerMin   float64
	MSPerPage     float64
	DetMS         float64
	TrMS          float64
	LineMS        float64
	LoadMS        float64
	Tiles         int
	Boxes         int
	Overflow      bool
	ModelMS       map[string]float64
	Golden        *goldenMetrics
	RealPages     []string
	OracleChecks  []string
}

var (
	reBenchResult   = regexp.MustCompile(`\[BENCH_RESULT\]\s+(.+)`)
	reGoldenSummary = regexp.MustCompile(`\[GOLDEN_SUMMARY\]\s+(.+)`)
	reRealPage      = regexp.MustCompile(`\[REAL_PAGE\]\s+(.+)`)
	reOracleCheck   = regexp.MustCompile(`\[ORACLE_CHECK\]\s+(.+)`)
	reModelClean    = regexp.MustCompile(`\[MODEL_CLEAN\]\s+model=(\S+)\s+avg_ms=([0-9.]+)`)
	reOverflow      = regexp.MustCompile(`Overflow=(true|false)`)
)

const defaultBookGoldenDir = "verifylogs/golden/book"

func loadDotEnv(path string) {
	data, err := os.ReadFile(path)
	if err != nil {
		return
	}
	for _, rawLine := range strings.Split(string(data), "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		line = strings.TrimPrefix(line, "export ")
		key, val, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		key = strings.TrimSpace(key)
		val = strings.TrimSpace(val)
		if key == "" {
			continue
		}
		if len(val) >= 2 && ((val[0] == '"' && val[len(val)-1] == '"') || (val[0] == '\'' && val[len(val)-1] == '\'')) {
			val = val[1 : len(val)-1]
		}
		if _, exists := os.LookupEnv(key); !exists {
			_ = os.Setenv(key, val)
		}
	}
}

func resolvePrecisionEnv() string {
	raw := strings.ToLower(strings.TrimSpace(os.Getenv("FTCN_OCR_PRECISION")))
	if raw == "" {
		return "auto"
	}
	return raw
}

func readTrim(path string) string {
	b, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

func detectPowerCapW() float64 {
	matches, _ := filepath.Glob("/sys/class/drm/card*/device")
	for _, d := range matches {
		if readTrim(filepath.Join(d, "vendor")) != "0x1002" {
			continue
		}
		hwmons, _ := filepath.Glob(filepath.Join(d, "hwmon", "hwmon*"))
		for _, h := range hwmons {
			if s := readTrim(filepath.Join(h, "power1_cap")); s != "" {
				if uw, err := strconv.ParseFloat(s, 64); err == nil {
					return uw / 1e6
				}
			}
		}
	}
	return 0
}

func detectCPUModel() string {
	b, err := os.ReadFile("/proc/cpuinfo")
	if err != nil {
		return "unknown"
	}
	for _, line := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(line, "model name") {
			if _, val, ok := strings.Cut(line, ":"); ok {
				return strings.TrimSpace(val)
			}
		}
	}
	return "unknown"
}

func gitInfo() (sha string, dirty bool) {
	out, err := exec.Command("git", "rev-parse", "--short", "HEAD").Output()
	if err == nil {
		sha = strings.TrimSpace(string(out))
	} else {
		sha = "nogit"
	}
	st, err := exec.Command("git", "status", "--porcelain").Output()
	if err == nil && len(bytes.TrimSpace(st)) > 0 {
		dirty = true
	}
	return sha, dirty
}

func acquireLock(logsRoot string) (*os.File, error) {
	if err := os.MkdirAll(logsRoot, 0o755); err != nil {
		return nil, err
	}
	lockPath := filepath.Join(logsRoot, ".lock")
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return nil, err
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX); err != nil {
		_ = f.Close()
		return nil, err
	}
	return f, nil
}

func updateLatestLink(logsRoot, runDir string) {
	latest := filepath.Join(logsRoot, "latest")
	_ = os.Remove(latest)
	_ = os.Symlink(filepath.Base(runDir), latest)
}

type stepSpec struct {
	name string
	args []string
	env  []string
}

func runSteps(mode string, prof bool, precisionMode string, steps []stepSpec) int {
	logsRoot := "verifylogs"
	lock, err := acquireLock(logsRoot)
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: lock failed: %v\n", err)
		return 1
	}
	defer func() {
		_ = syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
		_ = lock.Close()
	}()

	now := time.Now()
	sha, dirty := gitInfo()
	runDir := filepath.Join(logsRoot, fmt.Sprintf("%s_%s_%s", now.Format("20060102_150405"), sha, mode))
	if err := os.MkdirAll(runDir, 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: mkdir %s: %v\n", runDir, err)
		return 1
	}

	if precisionMode == "" {
		precisionMode = resolvePrecisionEnv()
	}
	meta := runMeta{
		Timestamp:     now.Format(time.RFC3339),
		Mode:          mode,
		GitCommit:     sha,
		GitDirty:      dirty,
		GPUName:       "AMD Radeon AI PRO R9700 (gfx1201)",
		CPUModel:      detectCPUModel(),
		PowerCapW:     detectPowerCapW(),
		PrecisionMode: precisionMode,
		GPUProf:       prof,
	}

	failed := 0
	for i, st := range steps {
		logName := fmt.Sprintf("%02d_%s.log", i+1, st.name)
		logPath := filepath.Join(runDir, logName)
		lf, err := os.Create(logPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "ERROR: create log %s: %v\n", logPath, err)
			return 1
		}

		cmd := exec.Command(st.args[0], st.args[1:]...)
		cmd.Env = append(os.Environ(), st.env...)
		mw := io.MultiWriter(os.Stdout, lf)
		cmd.Stdout = mw
		cmd.Stderr = mw

		fmt.Printf("\n[%d/%d] === %s ===\n", i+1, len(steps), st.name)
		t0 := time.Now()
		err = cmd.Run()
		dt := time.Since(t0)
		_ = lf.Close()

		status := "PASS"
		if err != nil {
			status = "FAIL"
			failed++
		}
		meta.Steps = append(meta.Steps, stepMeta{
			Name:       st.name,
			Cmd:        strings.Join(st.args, " "),
			Status:     status,
			DurationMS: float64(dt.Microseconds()) / 1000.0,
			LogFile:    logName,
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "STEP FAILED: %s (%v)\n", st.name, err)
			break
		}
	}

	mb, _ := json.MarshalIndent(meta, "", "  ")
	_ = os.WriteFile(filepath.Join(runDir, "meta.json"), append(mb, '\n'), 0o644)

	summary := buildSummary(runDir, meta)
	_ = os.WriteFile(filepath.Join(runDir, "summary.md"), []byte(summary), 0o644)
	updateLatestLink(logsRoot, runDir)

	fmt.Printf("\n%s\nSaved logs: %s\n", summary, runDir)
	if failed > 0 {
		return 1
	}
	return 0
}

func parseKV(s string) map[string]string {
	out := make(map[string]string)
	for _, tok := range strings.Fields(s) {
		k, v, ok := strings.Cut(tok, "=")
		if ok {
			out[k] = v
		}
	}
	return out
}

func parseMetrics(runDir string) (benchMetrics, runMeta, error) {
	m := benchMetrics{ModelMS: make(map[string]float64)}
	var meta runMeta
	mb, err := os.ReadFile(filepath.Join(runDir, "meta.json"))
	if err != nil {
		return m, meta, err
	}
	if err := json.Unmarshal(mb, &meta); err != nil {
		return m, meta, err
	}
	m.PowerCapW = meta.PowerCapW
	m.PrecisionMode = meta.PrecisionMode

	for _, st := range meta.Steps {
		data, err := os.ReadFile(filepath.Join(runDir, st.LogFile))
		if err != nil {
			continue
		}
		text := string(data)
		for _, match := range reOverflow.FindAllStringSubmatch(text, -1) {
			if match[1] == "true" {
				m.Overflow = true
			}
		}
		for _, match := range reModelClean.FindAllStringSubmatch(text, -1) {
			if v, err := strconv.ParseFloat(match[2], 64); err == nil {
				m.ModelMS[match[1]] = v
			}
		}
		for _, match := range reRealPage.FindAllStringSubmatch(text, -1) {
			m.RealPages = append(m.RealPages, match[1])
		}
		for _, match := range reOracleCheck.FindAllStringSubmatch(text, -1) {
			m.OracleChecks = append(m.OracleChecks, match[1])
		}
		if match := reGoldenSummary.FindStringSubmatch(text); match != nil {
			kv := parseKV(match[1])
			g := &goldenMetrics{}
			g.Wrote, _ = strconv.Atoi(kv["wrote"])
			g.Checked, _ = strconv.Atoi(kv["checked"])
			g.Matched, _ = strconv.Atoi(kv["matched"])
			g.Mismatched, _ = strconv.Atoi(kv["mismatched"])
			g.TotalEdits, _ = strconv.Atoi(kv["total_edits"])
			g.RefRunes, _ = strconv.Atoi(kv["ref_runes"])
			g.CER, _ = strconv.ParseFloat(kv["cer"], 64)
			g.MaxPageCER, _ = strconv.ParseFloat(kv["max_page_cer"], 64)
			g.MaxAllowed, _ = strconv.ParseFloat(kv["max_allowed_cer"], 64)
			m.Golden = g
		}
		if match := reBenchResult.FindStringSubmatch(text); match != nil {
			kv := parseKV(match[1])
			m.Pages, _ = strconv.Atoi(kv["pages"])
			m.WallMS, _ = strconv.ParseFloat(kv["wall_ms"], 64)
			m.PagesPerMin, _ = strconv.ParseFloat(kv["pages_per_min"], 64)
			m.MSPerPage, _ = strconv.ParseFloat(kv["ms_per_page"], 64)
			m.DetMS, _ = strconv.ParseFloat(kv["det_ms"], 64)
			m.TrMS, _ = strconv.ParseFloat(kv["tr_ms"], 64)
			m.LineMS, _ = strconv.ParseFloat(kv["line_ms"], 64)
			m.LoadMS, _ = strconv.ParseFloat(kv["load_ms"], 64)
			m.Tiles, _ = strconv.Atoi(kv["tiles"])
			m.Boxes, _ = strconv.Atoi(kv["boxes"])
		}
	}
	return m, meta, nil
}

func buildSummary(runDir string, meta runMeta) string {
	m, _, _ := parseMetrics(runDir)
	var b strings.Builder
	fmt.Fprintf(&b, "# verify summary (%s)\n\n", meta.Mode)
	fmt.Fprintf(&b, "- Commit: `%s` (dirty=%v)\n", meta.GitCommit, meta.GitDirty)
	fmt.Fprintf(&b, "- CPU: %s\n", meta.CPUModel)
	fmt.Fprintf(&b, "- GPU: %s | power1_cap: `%.0f W` | precision: `%s` | GPUProf: `%v`\n",
		meta.GPUName, meta.PowerCapW, meta.PrecisionMode, meta.GPUProf)
	fmt.Fprintf(&b, "- Overflow: `%v`\n\n", m.Overflow)

	fmt.Fprintf(&b, "| Step | Status | Time (s) |\n| --- | --- | ---: |\n")
	for _, st := range meta.Steps {
		fmt.Fprintf(&b, "| `%s` | %s | %.2f |\n", st.Name, st.Status, st.DurationMS/1000.0)
	}
	if len(m.ModelMS) > 0 {
		fmt.Fprintf(&b, "\n## Model Clean Latency\n\n")
		keys := make([]string, 0, len(m.ModelMS))
		for k := range m.ModelMS {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			fmt.Fprintf(&b, "- `%s`: **%.2f ms**\n", k, m.ModelMS[k])
		}
	}
	if len(m.OracleChecks) > 0 {
		fmt.Fprintf(&b, "\n## Oracle Checks\n\n")
		for _, oc := range m.OracleChecks {
			fmt.Fprintf(&b, "- `%s`\n", oc)
		}
	}
	if len(m.RealPages) > 0 {
		fmt.Fprintf(&b, "\n## Real-Page Exact Match\n\n")
		for _, rp := range m.RealPages {
			fmt.Fprintf(&b, "- `%s`\n", rp)
		}
	}
	if m.Pages > 0 {
		fmt.Fprintf(&b, "\n## Book Dataset Benchmark\n\n")
		fmt.Fprintf(&b, "- Throughput: **%.2f pages/min** (`%.2f ms/page`, `%d` pages, `%d` tiles, `%d` boxes)\n",
			m.PagesPerMin, m.MSPerPage, m.Pages, m.Tiles, m.Boxes)
		fmt.Fprintf(&b, "- Breakdown: `det=%.2f ms`, `tr=%.2f ms`, `line=%.2f ms`, `load=%.2f ms` (wall `%.2f ms`)\n",
			m.DetMS, m.TrMS, m.LineMS, m.LoadMS, m.WallMS)
	}
	if m.Golden != nil {
		g := m.Golden
		fmt.Fprintf(&b, "\n## Golden CER Gate\n\n")
		fmt.Fprintf(&b, "- Matched: `%d/%d` (wrote=`%d`, mismatched=`%d`)\n", g.Matched, g.Checked, g.Wrote, g.Mismatched)
		fmt.Fprintf(&b, "- CER: `%.6f` (edits=`%d`, ref_runes=`%d`, max_page_cer=`%.6f`, max_allowed=`%.6f`)\n",
			g.CER, g.TotalEdits, g.RefRunes, g.MaxPageCER, g.MaxAllowed)
	}
	return b.String()
}

func cmdGate(args []string) int {
	fast := false
	precision := ""
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--fast":
			fast = true
		case "--precision":
			if i+1 < len(args) {
				precision = args[i+1]
				i++
			}
		}
	}
	var env []string
	if precision != "" {
		env = append(env, "FTCN_OCR_PRECISION="+precision)
	} else {
		precision = resolvePrecisionEnv()
	}

	steps := []stepSpec{
		{name: "vet", args: []string{"go", "vet", "./..."}},
		{name: "short", args: []string{"go", "test", "-short", "-count=1", "./..."}},
	}
	if !fast {
		steps = append(steps,
			stepSpec{name: "vk", args: []string{"go", "test", "-v", "-count=1", "./internal/vk/..."}},
			stepSpec{name: "spirv", args: []string{"go", "test", "-v", "-count=1", "./internal/spirv/..."}},
			stepSpec{name: "onnx", args: []string{"go", "test", "-v", "-count=1", "./internal/onnx/..."}},
			stepSpec{name: "engine_oracle_fp32", args: []string{"go", "test", "-v", "-count=1", "-run", "TestRealModelsMatchCPUOracleFP32", "./internal/engine/..."}},
			stepSpec{name: "engine_oracle_default", args: []string{"go", "test", "-v", "-count=1", "-run", "TestRealModelsMatchCPUOracleDefault", "./internal/engine/..."}, env: env},
			stepSpec{name: "ocr_testdata", args: []string{"go", "test", "-v", "-count=1", "-run", "TestEndToEndTestdata", "./internal/ocr/..."}, env: env},
			stepSpec{name: "ocr_real_pages", args: []string{"go", "test", "-v", "-count=1", "-run", "TestRealPagesExactMatch", "./internal/ocr/..."}, env: env},
		)
	}
	mode := "gate"
	if fast {
		mode = "gate-fast"
	}
	return runSteps(mode, false, precision, steps)
}

func cmdBench(args []string) int {
	prof := false
	noGolden := false
	deskew := false
	stripFolio := false
	pages := 0
	workers := 0
	golden := ""
	traceOut := ""
	maxCER := ""
	precision := ""
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--prof":
			prof = true
		case "--no-golden":
			noGolden = true
		case "--deskew":
			deskew = true
		case "--strip-folio":
			stripFolio = true
		case "--pages":
			if i+1 < len(args) {
				pages, _ = strconv.Atoi(args[i+1])
				i++
			}
		case "--workers", "-j":
			if i+1 < len(args) {
				workers, _ = strconv.Atoi(args[i+1])
				i++
			}
		case "--golden":
			if i+1 < len(args) {
				golden = args[i+1]
				i++
			}
		case "--trace":
			if i+1 < len(args) {
				traceOut = args[i+1]
				i++
			}
		case "--max-cer":
			if i+1 < len(args) {
				maxCER = args[i+1]
				i++
			}
		case "--precision":
			if i+1 < len(args) {
				precision = args[i+1]
				i++
			}
		}
	}
	if pages <= 0 {
		if prof {
			pages = 3
		} else {
			pages = 20
		}
	}
	if golden == "" && !noGolden && !deskew {
		if envG := strings.TrimSpace(os.Getenv("FTCN_OCR_GOLDEN_DIR")); envG != "" {
			if info, err := os.Stat(envG); err == nil && info.IsDir() {
				golden = envG
			}
		} else if info, err := os.Stat(defaultBookGoldenDir); err == nil && info.IsDir() {
			golden = defaultBookGoldenDir
		}
	}

	env := []string{
		fmt.Sprintf("FTCN_OCR_BENCH_PAGES=%d", pages),
	}
	if deskew {
		env = append(env, "FTCN_OCR_BENCH_DESKEW=1")
	}
	if stripFolio {
		env = append(env, "FTCN_OCR_BENCH_FOLIO=1")
	}
	if workers > 0 {
		env = append(env, fmt.Sprintf("FTCN_OCR_WORKERS=%d", workers))
	}
	if precision != "" {
		env = append(env, "FTCN_OCR_PRECISION="+precision)
	} else {
		precision = resolvePrecisionEnv()
	}
	if golden != "" {
		abs, err := filepath.Abs(golden)
		if err == nil {
			golden = abs
		}
		env = append(env, "FTCN_OCR_GOLDEN_DIR="+golden)
	}
	if maxCER != "" {
		env = append(env, "FTCN_OCR_MAX_CER="+maxCER)
	}
	if traceOut == "" && prof {
		traceOut = filepath.Join("verifylogs", "latest_trace.json")
	}
	if traceOut != "" {
		abs, err := filepath.Abs(traceOut)
		if err == nil {
			traceOut = abs
		}
		env = append(env, "FTCN_OCR_TRACE_OUT="+traceOut)
	}

	var steps []stepSpec
	mode := "bench"
	if prof {
		mode = "bench-prof"
		env = append(env, "FTCN_OCR_GPUPROF=1")
		steps = []stepSpec{
			{name: "pipe_stats", args: []string{"go", "test", "-v", "-count=1", "-run", "TestPipelineStaticStats", "./internal/engine/..."}, env: env},
			{name: "model_prof", args: []string{"go", "test", "-v", "-count=1", "-run", "TestProfileModelsGPU", "./internal/engine/..."}, env: env},
			{name: "book_prof", args: []string{"go", "test", "-v", "-count=1", "-run", "TestBenchBookDataset", "./internal/ocr/..."}, env: env},
		}
	} else {
		env = append(env, "FTCN_OCR_GPUPROF=0")
		steps = []stepSpec{
			{name: "book_bench", args: []string{"go", "test", "-v", "-count=1", "-run", "TestBenchBookDataset", "./internal/ocr/..."}, env: env},
		}
	}
	if stripFolio {
		steps = append(steps, stepSpec{
			name: "folio_prof",
			args: []string{"go", "test", "-v", "-count=1", "-run", "TestBenchBookFolioE2E", "./internal/folio/..."},
			env:  env,
		})
	}
	return runSteps(mode, prof, precision, steps)
}

func cmdReport(args []string) int {
	if len(args) == 3 && args[0] == "--diff" {
		baseDir, curDir := args[1], args[2]
		bm, bMeta, err := parseMetrics(baseDir)
		if err != nil {
			fmt.Fprintf(os.Stderr, "ERROR reading %s: %v\n", baseDir, err)
			return 1
		}
		cm, cMeta, err := parseMetrics(curDir)
		if err != nil {
			fmt.Fprintf(os.Stderr, "ERROR reading %s: %v\n", curDir, err)
			return 1
		}
		if bm.PowerCapW != cm.PowerCapW {
			fmt.Fprintf(os.Stderr, "WARNING: power1_cap mismatch: base=%.0fW vs cur=%.0fW\n", bm.PowerCapW, cm.PowerCapW)
		}
		if bMeta.GPUProf != cMeta.GPUProf {
			fmt.Fprintf(os.Stderr, "WARNING: GPUProf mismatch: base=%v vs cur=%v\n", bMeta.GPUProf, cMeta.GPUProf)
		}
		if bm.PrecisionMode != cm.PrecisionMode {
			fmt.Fprintf(os.Stderr, "WARNING: precision_mode changed: base=%q vs cur=%q\n", bm.PrecisionMode, cm.PrecisionMode)
		}
		if bm.Overflow || cm.Overflow {
			fmt.Fprintf(os.Stderr, "WARNING: Overflow detected (base=%v cur=%v); do not trust diff\n", bm.Overflow, cm.Overflow)
		}
		fmt.Printf("Diff: %s (%s) -> %s (%s)\n", filepath.Base(baseDir), bMeta.GitCommit, filepath.Base(curDir), cMeta.GitCommit)
		if bm.PagesPerMin > 0 && cm.PagesPerMin > 0 {
			pct := 100.0 * (cm.PagesPerMin - bm.PagesPerMin) / bm.PagesPerMin
			fmt.Printf("  pages/min: %.2f -> %.2f (%+.1f%%)\n", bm.PagesPerMin, cm.PagesPerMin, pct)
			fmt.Printf("  ms/page:   %.2f -> %.2f (%.2fx)\n", bm.MSPerPage, cm.MSPerPage, bm.MSPerPage/cm.MSPerPage)
		}
		if cm.Golden != nil {
			fmt.Printf("  golden:    %d/%d matched, CER=%.6f (edits=%d, max_allowed=%.6f)\n",
				cm.Golden.Matched, cm.Golden.Checked, cm.Golden.CER, cm.Golden.TotalEdits, cm.Golden.MaxAllowed)
		}
		for _, k := range []string{"TextDetector.onnx", "TransformerEncoder.onnx", "TransformerDecoder.onnx"} {
			bv, bok := bm.ModelMS[k]
			cv, cok := cm.ModelMS[k]
			if bok && cok && cv > 0 {
				fmt.Printf("  %-26s %.2f ms -> %.2f ms (%.2fx)\n", k+":", bv, cv, bv/cv)
			}
		}
		return 0
	}
	latest := filepath.Join("verifylogs", "latest")
	data, err := os.ReadFile(filepath.Join(latest, "summary.md"))
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR reading %s/summary.md: %v\n", latest, err)
		return 1
	}
	fmt.Print(string(data))
	return 0
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: go run ./tools/verify <gate [--fast] [--precision MODE] | bench [--prof] [--deskew] [--strip-folio] [--pages N] [--golden DIR] [--no-golden] [--max-cer F] [--precision MODE] [--trace FILE] | report [--diff BASE CUR]>")
}

func main() {
	loadDotEnv(".env")
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	switch os.Args[1] {
	case "gate":
		os.Exit(cmdGate(os.Args[2:]))
	case "bench":
		os.Exit(cmdBench(os.Args[2:]))
	case "report":
		os.Exit(cmdReport(os.Args[2:]))
	default:
		usage()
		os.Exit(2)
	}
}
