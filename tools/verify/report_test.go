package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseMetricsAndSummary(t *testing.T) {
	dir := t.TempDir()
	meta := runMeta{
		Timestamp:     "2026-12-31T00:00:00Z",
		Mode:          "bench",
		GitCommit:     "abc1234",
		GPUName:       "AMD Radeon AI PRO R9700 (gfx1201)",
		CPUModel:      "Test CPU",
		PowerCapW:     275,
		PrecisionMode: "auto",
		Steps: []stepMeta{
			{Name: "book_bench", Cmd: "go test", Status: "PASS", DurationMS: 1234.5, LogFile: "01_book_bench.log"},
		},
	}
	mb, err := json.Marshal(meta)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "meta.json"), mb, 0o600); err != nil {
		t.Fatal(err)
	}
	logBody := strings.Join([]string{
		"[BENCH_RESULT] pages=20 wall_ms=2000.0 pages_per_min=600.0 ms_per_page=100.0 det_ms=800.0 tr_ms=700.0 line_ms=10.0 load_ms=50.0 tiles=120 boxes=1000",
		"[GOLDEN_SUMMARY] wrote=0 checked=20 matched=20 mismatched=0 total_edits=0 ref_runes=5000 cer=0.000000 max_page_cer=0.000000 max_allowed_cer=0.000000",
		"[MODEL_CLEAN] model=TextDetector.onnx avg_ms=42.50",
		"[ORACLE_CHECK] mode=fp32 model=TextDetector.onnx out=heatmap max_abs_diff=0.0001 rmse=0.00001 cos=1.00000000",
		"[REAL_PAGE] name=p1.png edits=0 ref=100 cer=0.000000",
		"Overflow=false",
	}, "\n")
	if err := os.WriteFile(filepath.Join(dir, "01_book_bench.log"), []byte(logBody), 0o600); err != nil {
		t.Fatal(err)
	}

	m, _, err := parseMetrics(dir)
	if err != nil {
		t.Fatalf("parseMetrics: %v", err)
	}
	if m.Pages != 20 || m.PagesPerMin != 600.0 || m.Overflow {
		t.Fatalf("unexpected benchMetrics: %+v", m)
	}
	if m.Golden == nil || m.Golden.Matched != 20 || m.Golden.CER != 0.0 {
		t.Fatalf("unexpected goldenMetrics: %+v", m.Golden)
	}
	if m.ModelMS["TextDetector.onnx"] != 42.50 {
		t.Fatalf("unexpected ModelMS: %+v", m.ModelMS)
	}

	sum := buildSummary(dir, meta)
	for _, want := range []string{"# verify summary (bench)", "600.00 pages/min", "Matched: `20/20`", "TextDetector.onnx"} {
		if !strings.Contains(sum, want) {
			t.Errorf("summary missing %q:\n%s", want, sum)
		}
	}

	diff, err := formatDiff(dir, dir)
	if err != nil {
		t.Fatalf("formatDiff: %v", err)
	}
	if !strings.Contains(diff, "pages/min: 600.00 -> 600.00 (+0.0%)") {
		t.Errorf("unexpected diff output:\n%s", diff)
	}
}

func TestExtractFatalSignals(t *testing.T) {
	logText := strings.Join([]string{
		"unexpected fault address 0x0",
		"fatal error: fault",
		"[signal SIGSEGV: segmentation violation code=0x1 addr=0x0 pc=0x1234]",
		"",
		"goroutine 1 [running]:",
		"runtime.throw({0x1, 0x2})",
		"runtime.sigpanic()",
		"runtime.(*spanSet).pop(0x10)",
		"/usr/local/go/src/runtime/mspanset.go:120 +0x40",
	}, "\n")
	hits := extractFatalSignals("engine_oracle_fp32", logText)
	if len(hits) != 1 {
		t.Fatalf("got %d hits, want 1: %+v", len(hits), hits)
	}
	h := hits[0]
	if h.StepName != "engine_oracle_fp32" || h.Reason != "fault" || !strings.Contains(h.Signal, "SIGSEGV") || h.Frame != "runtime.(*spanSet).pop" {
		t.Fatalf("unexpected hit: %+v", h)
	}
	if !strings.Contains(h.Summary, "runtime.(*spanSet).pop") {
		t.Fatalf("summary missing frame: %q", h.Summary)
	}
}
