package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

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

// FatalSignalHit records a Go runtime fatal error or OS crash signal in a step log.
type FatalSignalHit struct {
	StepName string
	Reason   string
	Signal   string
	Frame    string
	Summary  string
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
	FatalSignals  []FatalSignalHit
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
	reFatalError    = regexp.MustCompile(`^fatal error:\s*(.+)$`)
	reSignalCrash   = regexp.MustCompile(`^\[signal\s+(SIG[A-Z0-9]+):[^\]]*\]`)
)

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

func parseGoldenMetrics(line string) *goldenMetrics {
	kv := parseKV(line)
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
	return g
}

func applyBenchResult(m *benchMetrics, line string) {
	kv := parseKV(line)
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

func isRuntimeNoiseFrame(line string) bool {
	return strings.HasPrefix(line, "runtime.throw(") ||
		strings.HasPrefix(line, "runtime.sigpanic(") ||
		strings.HasPrefix(line, "internal/runtime/atomic.") ||
		strings.HasPrefix(line, "runtime.(*atomicMSpanPointer).")
}

func stripFrameArgs(line string) string {
	if !strings.HasSuffix(line, ")") {
		return line
	}
	depth := 0
	for i := len(line) - 1; i >= 0; i-- {
		switch line[i] {
		case ')':
			depth++
		case '(':
			depth--
			if depth == 0 {
				return line[:i]
			}
		}
	}
	return line
}

func findCrashTopFrame(lines []string, startIdx int) string {
	limit := startIdx + 25
	if limit > len(lines) {
		limit = len(lines)
	}
	inGoroutine := false
	for i := startIdx; i < limit; i++ {
		trim := strings.TrimSpace(lines[i])
		if strings.HasPrefix(trim, "goroutine ") {
			inGoroutine = true
			continue
		}
		if !inGoroutine || trim == "" || strings.HasPrefix(trim, "/") || strings.HasPrefix(trim, "created by ") {
			continue
		}
		if isRuntimeNoiseFrame(trim) {
			continue
		}
		return stripFrameArgs(trim)
	}
	return ""
}

func formatFatalSummary(hit FatalSignalHit) string {
	var parts []string
	if hit.Reason != "" {
		parts = append(parts, "fatal error: "+hit.Reason)
	}
	if hit.Signal != "" {
		parts = append(parts, hit.Signal)
	}
	if hit.Frame != "" {
		parts = append(parts, hit.Frame)
	}
	if len(parts) == 0 {
		return "runtime crash"
	}
	return strings.Join(parts, " / ")
}

func extractFatalSignals(stepName, text string) []FatalSignalHit {
	lines := strings.Split(text, "\n")
	var hits []FatalSignalHit
	for i := 0; i < len(lines); i++ {
		trim := strings.TrimSpace(lines[i])
		if m := reFatalError.FindStringSubmatch(trim); m != nil {
			hit := FatalSignalHit{StepName: stepName, Reason: strings.TrimSpace(m[1])}
			if i+1 < len(lines) {
				nextTrim := strings.TrimSpace(lines[i+1])
				if reSignalCrash.MatchString(nextTrim) {
					hit.Signal = nextTrim
					i++
				}
			}
			hit.Frame = findCrashTopFrame(lines, i+1)
			hit.Summary = formatFatalSummary(hit)
			hits = append(hits, hit)
			continue
		}
		if reSignalCrash.MatchString(trim) {
			hit := FatalSignalHit{
				StepName: stepName,
				Signal:   trim,
				Frame:    findCrashTopFrame(lines, i+1),
			}
			hit.Summary = formatFatalSummary(hit)
			hits = append(hits, hit)
		}
	}
	return hits
}

func scanStepLog(stepName string, m *benchMetrics, text string) {
	for _, match := range reOverflow.FindAllStringSubmatch(text, -1) {
		if match[1] == "true" {
			m.Overflow = true
		}
	}
	if hits := extractFatalSignals(stepName, text); len(hits) > 0 {
		m.FatalSignals = append(m.FatalSignals, hits...)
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
		m.Golden = parseGoldenMetrics(match[1])
	}
	if match := reBenchResult.FindStringSubmatch(text); match != nil {
		applyBenchResult(m, match[1])
	}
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
		scanStepLog(st.Name, &m, string(data))
	}
	return m, meta, nil
}

func writeModelCleanSection(b *strings.Builder, modelMS map[string]float64) {
	if len(modelMS) == 0 {
		return
	}
	fmt.Fprintf(b, "\n## Model Clean Latency\n\n")
	keys := make([]string, 0, len(modelMS))
	for k := range modelMS {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		fmt.Fprintf(b, "- `%s`: **%.2f ms**\n", k, modelMS[k])
	}
}

func writeListSection(b *strings.Builder, title string, items []string) {
	if len(items) == 0 {
		return
	}
	fmt.Fprintf(b, "\n## %s\n\n", title)
	for _, it := range items {
		fmt.Fprintf(b, "- `%s`\n", it)
	}
}

func buildSummary(runDir string, meta runMeta) string {
	m, _, _ := parseMetrics(runDir)
	var b strings.Builder
	fmt.Fprintf(&b, "# verify summary (%s)\n\n", meta.Mode)
	fmt.Fprintf(&b, "- Commit: `%s` (dirty=%v)\n", meta.GitCommit, meta.GitDirty)
	fmt.Fprintf(&b, "- CPU: %s\n", meta.CPUModel)
	fmt.Fprintf(&b, "- GPU: %s | power1_cap: `%.0f W` | precision: `%s` | GPUProf: `%v`\n",
		meta.GPUName, meta.PowerCapW, meta.PrecisionMode, meta.GPUProf)
	fmt.Fprintf(&b, "- Overflow: `%v`\n", m.Overflow)
	fmt.Fprintf(&b, "- FatalSignals: `%d`\n\n", len(m.FatalSignals))

	fmt.Fprintf(&b, "| Step | Status | Time (s) |\n| --- | --- | ---: |\n")
	for _, st := range meta.Steps {
		fmt.Fprintf(&b, "| `%s` | %s | %.2f |\n", st.Name, st.Status, st.DurationMS/1000.0)
	}
	if len(m.FatalSignals) > 0 {
		fmt.Fprintf(&b, "\n## Fatal Signals / Crashes\n\n")
		for _, h := range m.FatalSignals {
			fmt.Fprintf(&b, "- `%s`: %s\n", h.StepName, h.Summary)
		}
	}
	writeModelCleanSection(&b, m.ModelMS)
	writeListSection(&b, "Oracle Checks", m.OracleChecks)
	writeListSection(&b, "Real-Page Exact Match", m.RealPages)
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

func formatDiff(baseDir, curDir string) (string, error) {
	bm, bMeta, err := parseMetrics(baseDir)
	if err != nil {
		return "", fmt.Errorf("reading %s: %w", baseDir, err)
	}
	cm, cMeta, err := parseMetrics(curDir)
	if err != nil {
		return "", fmt.Errorf("reading %s: %w", curDir, err)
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

	var b strings.Builder
	fmt.Fprintf(&b, "Diff: %s (%s) -> %s (%s)\n", filepath.Base(baseDir), bMeta.GitCommit, filepath.Base(curDir), cMeta.GitCommit)
	if bm.PagesPerMin > 0 && cm.PagesPerMin > 0 {
		pct := 100.0 * (cm.PagesPerMin - bm.PagesPerMin) / bm.PagesPerMin
		fmt.Fprintf(&b, "  pages/min: %.2f -> %.2f (%+.1f%%)\n", bm.PagesPerMin, cm.PagesPerMin, pct)
		fmt.Fprintf(&b, "  ms/page:   %.2f -> %.2f (%.2fx)\n", bm.MSPerPage, cm.MSPerPage, bm.MSPerPage/cm.MSPerPage)
	}
	if cm.Golden != nil {
		fmt.Fprintf(&b, "  golden:    %d/%d matched, CER=%.6f (edits=%d, max_allowed=%.6f)\n",
			cm.Golden.Matched, cm.Golden.Checked, cm.Golden.CER, cm.Golden.TotalEdits, cm.Golden.MaxAllowed)
	}
	for _, k := range []string{"TextDetector.onnx", "TransformerEncoder.onnx", "TransformerDecoder.onnx"} {
		bv, bok := bm.ModelMS[k]
		cv, cok := cm.ModelMS[k]
		if bok && cok && cv > 0 {
			fmt.Fprintf(&b, "  %-26s %.2f ms -> %.2f ms (%.2fx)\n", k+":", bv, cv, bv/cv)
		}
	}
	return b.String(), nil
}
