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
	Timestamp string     `json:"timestamp"`
	Mode      string     `json:"mode"`
	GitCommit string     `json:"git_commit"`
	GitDirty  bool       `json:"git_dirty"`
	GPUName   string     `json:"gpu_name"`
	CPUModel  string     `json:"cpu_model"`
	PowerCapW float64    `json:"power_cap_w"`
	GPUProf   bool       `json:"gpu_prof"`
	Steps     []stepMeta `json:"steps"`
}

type benchMetrics struct {
	PowerCapW   float64
	Pages       int
	WallMS      float64
	PagesPerMin float64
	MSPerPage   float64
	DetMS       float64
	TrMS        float64
	LineMS      float64
	LoadMS      float64
	Tiles       int
	Boxes       int
	Overflow    bool
	ModelMS     map[string]float64
}

var (
	reBenchResult = regexp.MustCompile(`\[BENCH_RESULT\]\s+(.+)`)
	reModelClean  = regexp.MustCompile(`\[MODEL_CLEAN\]\s+model=(\S+)\s+avg_ms=([0-9.]+)`)
	reOverflow    = regexp.MustCompile(`Overflow=(true|false)`)
)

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

func runSteps(mode string, prof bool, steps []stepSpec) int {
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

	meta := runMeta{
		Timestamp: now.Format(time.RFC3339),
		Mode:      mode,
		GitCommit: sha,
		GitDirty:  dirty,
		GPUName:   "AMD Radeon AI PRO R9700 (gfx1201)",
		CPUModel:  detectCPUModel(),
		PowerCapW: detectPowerCapW(),
		GPUProf:   prof,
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
		if match := reBenchResult.FindStringSubmatch(text); match != nil {
			for _, tok := range strings.Fields(match[1]) {
				k, v, ok := strings.Cut(tok, "=")
				if !ok {
					continue
				}
				switch k {
				case "pages":
					m.Pages, _ = strconv.Atoi(v)
				case "wall_ms":
					m.WallMS, _ = strconv.ParseFloat(v, 64)
				case "pages_per_min":
					m.PagesPerMin, _ = strconv.ParseFloat(v, 64)
				case "ms_per_page":
					m.MSPerPage, _ = strconv.ParseFloat(v, 64)
				case "det_ms":
					m.DetMS, _ = strconv.ParseFloat(v, 64)
				case "tr_ms":
					m.TrMS, _ = strconv.ParseFloat(v, 64)
				case "line_ms":
					m.LineMS, _ = strconv.ParseFloat(v, 64)
				case "load_ms":
					m.LoadMS, _ = strconv.ParseFloat(v, 64)
				case "tiles":
					m.Tiles, _ = strconv.Atoi(v)
				case "boxes":
					m.Boxes, _ = strconv.Atoi(v)
				}
			}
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
	fmt.Fprintf(&b, "- GPU: %s | power1_cap: `%.0f W` | GPUProf: `%v`\n", meta.GPUName, meta.PowerCapW, meta.GPUProf)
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
	if m.Pages > 0 {
		fmt.Fprintf(&b, "\n## Book Dataset Benchmark\n\n")
		fmt.Fprintf(&b, "- Throughput: **%.2f pages/min** (`%.2f ms/page`, `%d` pages, `%d` tiles, `%d` boxes)\n",
			m.PagesPerMin, m.MSPerPage, m.Pages, m.Tiles, m.Boxes)
		fmt.Fprintf(&b, "- Breakdown: `det=%.2f ms`, `tr=%.2f ms`, `line=%.2f ms`, `load=%.2f ms` (wall `%.2f ms`)\n",
			m.DetMS, m.TrMS, m.LineMS, m.LoadMS, m.WallMS)
	}
	return b.String()
}

func cmdGate(args []string) int {
	fast := false
	for _, a := range args {
		if a == "--fast" {
			fast = true
		}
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
			stepSpec{name: "engine_oracle", args: []string{"go", "test", "-v", "-count=1", "-run", "TestRealModelsMatchCPUOracle", "./internal/engine/..."}},
			stepSpec{name: "ocr_testdata", args: []string{"go", "test", "-v", "-count=1", "-run", "TestEndToEndTestdata", "./internal/ocr/..."}},
		)
	}
	mode := "gate"
	if fast {
		mode = "gate-fast"
	}
	return runSteps(mode, false, steps)
}

func cmdBench(args []string) int {
	prof := false
	pages := 0
	golden := ""
	traceOut := ""
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--prof":
			prof = true
		case "--pages":
			if i+1 < len(args) {
				pages, _ = strconv.Atoi(args[i+1])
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
		}
	}
	if pages <= 0 {
		if prof {
			pages = 3
		} else {
			pages = 20
		}
	}
	env := []string{
		fmt.Sprintf("FTCN_OCR_BENCH_PAGES=%d", pages),
	}
	if golden != "" {
		abs, err := filepath.Abs(golden)
		if err == nil {
			golden = abs
		}
		env = append(env, "FTCN_OCR_GOLDEN_DIR="+golden)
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
			{name: "pipe_stats", args: []string{"go", "test", "-v", "-count=1", "-run", "TestPipelineStaticStats", "./internal/engine/..."}},
			{name: "model_prof", args: []string{"go", "test", "-v", "-count=1", "-run", "TestProfileModelsGPU", "./internal/engine/..."}},
			{name: "book_prof", args: []string{"go", "test", "-v", "-count=1", "-run", "TestBenchBookDataset", "./internal/ocr/..."}, env: env},
		}
	} else {
		env = append(env, "FTCN_OCR_GPUPROF=0")
		steps = []stepSpec{
			{name: "book_bench", args: []string{"go", "test", "-v", "-count=1", "-run", "TestBenchBookDataset", "./internal/ocr/..."}, env: env},
		}
	}
	return runSteps(mode, prof, steps)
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
		if bm.Overflow || cm.Overflow {
			fmt.Fprintf(os.Stderr, "WARNING: Overflow detected (base=%v cur=%v); do not trust diff\n", bm.Overflow, cm.Overflow)
		}
		fmt.Printf("Diff: %s (%s) -> %s (%s)\n", filepath.Base(baseDir), bMeta.GitCommit, filepath.Base(curDir), cMeta.GitCommit)
		if bm.PagesPerMin > 0 && cm.PagesPerMin > 0 {
			pct := 100.0 * (cm.PagesPerMin - bm.PagesPerMin) / bm.PagesPerMin
			fmt.Printf("  pages/min: %.2f -> %.2f (%+.1f%%)\n", bm.PagesPerMin, cm.PagesPerMin, pct)
			fmt.Printf("  ms/page:   %.2f -> %.2f (%.2fx)\n", bm.MSPerPage, cm.MSPerPage, bm.MSPerPage/cm.MSPerPage)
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
	fmt.Fprintln(os.Stderr, "usage: go run ./tools/verify <gate [--fast] | bench [--prof] [--pages N] [--golden DIR] [--trace FILE] | report [--diff BASE CUR]>")
}

func main() {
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
