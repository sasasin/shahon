package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

const defaultBookGoldenDir = "verifylogs/golden/book"

func cmdGate(args []string) int {
	fast := false
	envCheck := false
	precision := ""
	for i := 0; i < len(args); i++ {
		switch args[i] {
		case "--fast":
			fast = true
		case "--env-check":
			envCheck = true
		case "--precision":
			if i+1 < len(args) {
				precision = args[i+1]
				i++
			}
		}
	}
	var env []string
	if precision != "" {
		env = append(env, "SHAHON_PRECISION="+precision)
	} else {
		precision = resolvePrecisionEnv()
	}

	steps := []stepSpec{
		{name: "vet", args: []string{"go", "vet", "./..."}},
		{name: "short", args: []string{"go", "test", "-short", "-count=1", "./..."}},
	}
	if envCheck {
		steps = append([]stepSpec{
			{name: "env_fingerprint", args: []string{"sh", "-c", "go version && (command -v spirv-val >/dev/null 2>&1 && spirv-val --version | head -n 1 || echo spirv-val=missing) && (ldconfig -p 2>/dev/null | grep -m1 libvulkan.so.1 || echo libvulkan=unknown)"}},
			{name: "env_doctor", args: buildDoctorArgs()},
		}, steps...)
		steps = append(steps,
			stepSpec{name: "vk", args: []string{"go", "test", "-v", "-count=1", "./internal/vk/..."}},
			stepSpec{name: "spirv", args: []string{"go", "test", "-v", "-count=1", "./internal/spirv/..."}},
			stepSpec{name: "engine_oracle_fp32", args: []string{"go", "test", "-v", "-count=1", "-run", "TestRealModelsMatchCPUOracleFP32", "./internal/engine/..."}},
			stepSpec{name: "engine_oracle_default", args: []string{"go", "test", "-v", "-count=1", "-run", "TestRealModelsMatchCPUOracleDefault", "./internal/engine/..."}, env: env},
		)
		return runSteps("gate-env-check", false, precision, steps)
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

func buildDoctorArgs() []string {
	args := []string{"go", "run", "./cmd/shahon", "--doctor"}
	if d := strings.TrimSpace(os.Getenv("SHAHON_MODEL_DIR")); d != "" {
		args = append(args, "--model-dir", d)
	}
	return args
}

type benchOptions struct {
	prof       bool
	noGolden   bool
	deskew     bool
	stripFolio bool
	pages      int
	workers    int
	golden     string
	traceOut   string
	maxCER     string
	precision  string
}

func parseBenchOptions(args []string) benchOptions {
	var o benchOptions
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if applyBenchBoolFlag(&o, arg) {
			continue
		}
		if i+1 < len(args) && applyBenchValueFlag(&o, arg, args[i+1]) {
			i++
		}
	}
	finalizeBenchOptions(&o)
	return o
}

func applyBenchBoolFlag(o *benchOptions, arg string) bool {
	switch arg {
	case "--prof":
		o.prof = true
	case "--no-golden":
		o.noGolden = true
	case "--deskew":
		o.deskew = true
	case "--strip-folio":
		o.stripFolio = true
	default:
		return false
	}
	return true
}

func applyBenchValueFlag(o *benchOptions, arg, val string) bool {
	switch arg {
	case "--pages":
		o.pages, _ = strconv.Atoi(val)
	case "--workers", "-j":
		o.workers, _ = strconv.Atoi(val)
	case "--golden":
		o.golden = val
	case "--trace":
		o.traceOut = val
	case "--max-cer":
		o.maxCER = val
	case "--precision":
		o.precision = val
	default:
		return false
	}
	return true
}

func finalizeBenchOptions(o *benchOptions) {
	if o.pages <= 0 {
		if o.prof {
			o.pages = 3
		} else {
			o.pages = 20
		}
	}
	if o.golden != "" || o.noGolden || o.deskew {
		return
	}
	if envG := strings.TrimSpace(os.Getenv("SHAHON_GOLDEN_DIR")); envG != "" {
		if info, err := os.Stat(envG); err == nil && info.IsDir() {
			o.golden = envG
		}
		return
	}
	if info, err := os.Stat(defaultBookGoldenDir); err == nil && info.IsDir() {
		o.golden = defaultBookGoldenDir
	}
}

func buildBenchEnv(o *benchOptions) []string {
	env := []string{fmt.Sprintf("SHAHON_BENCH_PAGES=%d", o.pages)}
	if o.deskew {
		env = append(env, "SHAHON_BENCH_DESKEW=1")
	}
	if o.stripFolio {
		env = append(env, "SHAHON_BENCH_FOLIO=1")
	}
	if o.workers > 0 {
		env = append(env, fmt.Sprintf("SHAHON_WORKERS=%d", o.workers))
	}
	if o.precision != "" {
		env = append(env, "SHAHON_PRECISION="+o.precision)
	} else {
		o.precision = resolvePrecisionEnv()
	}
	if o.golden != "" {
		if abs, err := filepath.Abs(o.golden); err == nil {
			o.golden = abs
		}
		env = append(env, "SHAHON_GOLDEN_DIR="+o.golden)
	}
	if o.maxCER != "" {
		env = append(env, "SHAHON_MAX_CER="+o.maxCER)
	}
	if o.traceOut == "" && o.prof {
		o.traceOut = filepath.Join("verifylogs", "latest_trace.json")
	}
	if o.traceOut != "" {
		if abs, err := filepath.Abs(o.traceOut); err == nil {
			o.traceOut = abs
		}
		env = append(env, "SHAHON_TRACE_OUT="+o.traceOut)
	}
	return env
}

func cmdBench(args []string) int {
	o := parseBenchOptions(args)
	env := buildBenchEnv(&o)

	var steps []stepSpec
	mode := "bench"
	if o.prof {
		mode = "bench-prof"
		env = append(env, "SHAHON_GPUPROF=1")
		steps = []stepSpec{
			{name: "pipe_stats", args: []string{"go", "test", "-v", "-count=1", "-run", "TestPipelineStaticStats", "./internal/engine/..."}, env: env},
			{name: "model_prof", args: []string{"go", "test", "-v", "-count=1", "-run", "TestProfileModelsGPU", "./internal/engine/..."}, env: env},
			{name: "book_prof", args: []string{"go", "test", "-v", "-count=1", "-run", "TestBenchBookDataset", "./internal/ocr/..."}, env: env},
		}
	} else {
		env = append(env, "SHAHON_GPUPROF=0")
		steps = []stepSpec{
			{name: "book_bench", args: []string{"go", "test", "-v", "-count=1", "-run", "TestBenchBookDataset", "./internal/ocr/..."}, env: env},
		}
	}
	if o.stripFolio {
		steps = append(steps, stepSpec{
			name: "folio_prof",
			args: []string{"go", "test", "-v", "-count=1", "-run", "TestBenchBookFolioE2E", "./internal/folio/..."},
			env:  env,
		})
	}
	return runSteps(mode, o.prof, o.precision, steps)
}

func cmdReport(args []string) int {
	if len(args) == 3 && args[0] == "--diff" {
		out, err := formatDiff(args[1], args[2])
		if err != nil {
			fmt.Fprintf(os.Stderr, "ERROR %v\n", err)
			return 1
		}
		fmt.Print(out)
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
	fmt.Fprintln(os.Stderr, "usage: go run ./tools/verify <gate [--fast | --env-check] [--precision MODE] | bench [--prof] [--deskew] [--strip-folio] [--pages N] [--golden DIR] [--no-golden] [--max-cer F] [--precision MODE] [--trace FILE] | report [--diff BASE CUR]>")
}

func main() {
	_ = loadDotEnv(".env")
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
