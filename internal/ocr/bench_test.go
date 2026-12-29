package ocr

import (
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/sasasin/ftcn-ocr/internal/config"
	"github.com/sasasin/ftcn-ocr/internal/engine"
)

const (
	defaultBenchDir      = "/home/sasasin/src/github.com/sasasin/bunkoOCR-models/9784480093523"
	defaultModelsDir     = "/home/sasasin/src/github.com/sasasin/bunkoOCR-models"
	defaultRealGoldenDir = "../../verifylogs/golden/real_png"
)

func envTrue(name string) bool {
	v := strings.ToLower(strings.TrimSpace(os.Getenv(name)))
	return v == "1" || v == "true" || v == "yes" || v == "on"
}

func envFloat(t *testing.T, name string, def float64) float64 {
	t.Helper()
	raw := strings.TrimSpace(os.Getenv(name))
	if raw == "" {
		return def
	}
	v, err := strconv.ParseFloat(raw, 64)
	if err != nil || v < 0 {
		t.Fatalf("invalid %s=%q", name, raw)
	}
	return v
}

func listBenchImages(dir string) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		ext := strings.ToLower(filepath.Ext(e.Name()))
		if ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".gif" {
			out = append(out, filepath.Join(dir, e.Name()))
		}
	}
	sort.Strings(out)
	return out, nil
}

func TestBenchBookDataset(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU book benchmark in -short mode")
	}
	benchDir := os.Getenv("FTCN_OCR_BENCH_DIR")
	if benchDir == "" {
		benchDir = defaultBenchDir
	}
	imgs, err := listBenchImages(benchDir)
	if err != nil || len(imgs) == 0 {
		t.Skipf("benchmark dataset not present at %s: %v", benchDir, err)
	}

	pages := 20
	if v := strings.TrimSpace(os.Getenv("FTCN_OCR_BENCH_PAGES")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			pages = n
		}
	}
	useGPUProf := envTrue("FTCN_OCR_GPUPROF")
	goldenDir := strings.TrimSpace(os.Getenv("FTCN_OCR_GOLDEN_DIR"))
	maxAllowedCER := envFloat(t, "FTCN_OCR_MAX_CER", 0.0)
	traceOut := strings.TrimSpace(os.Getenv("FTCN_OCR_TRACE_OUT"))

	pipe, err := NewPipeline(modelDir())
	if err != nil {
		t.Fatalf("NewPipeline: %v", err)
	}
	defer pipe.Close()

	params := config.DefaultParamConfig()
	rubyCfg := config.DefaultRubyConfig()

	// Warmup on first page so GPU clocks and caches settle.
	if _, _, err := pipe.ProcessImage(imgs[0], params, rubyCfg, false); err != nil {
		t.Fatalf("warmup ProcessImage(%s): %v", imgs[0], err)
	}

	startIdx := 1
	if len(imgs) < pages+1 {
		startIdx = 0
	}
	endIdx := min(startIdx+pages, len(imgs))
	targets := imgs[startIdx:endIdx]

	stageProf := &OCRProfile{}
	pipe.SetStageProfiler(stageProf)
	defer pipe.SetStageProfiler(nil)

	var gp *engine.GPUProfiler
	if useGPUProf {
		gp, err = engine.NewGPUProfiler(pipe.Context(), 32768)
		if err != nil {
			t.Fatalf("NewGPUProfiler: %v", err)
		}
		defer gp.Close()
		if traceOut != "" {
			gp.EnableTrace(true)
		}
		pipe.SetProfiler(gp)
		defer pipe.SetProfiler(nil)
	}

	if goldenDir != "" {
		if err := os.MkdirAll(goldenDir, 0o755); err != nil {
			t.Fatalf("MkdirAll goldenDir: %v", err)
		}
	}

	var sumLoad, sumDet, sumLine, sumTr time.Duration
	var totalTiles, totalBoxes, totalChars int
	var goldenChecked, goldenMatched, goldenWrote int
	var totalEdits, totalRefRunes int
	var maxPageCER float64

	tWall0 := time.Now()
	for _, imgPath := range targets {
		res, tm, err := pipe.ProcessImage(imgPath, params, rubyCfg, false)
		if err != nil {
			t.Fatalf("ProcessImage(%s): %v", imgPath, err)
		}
		sumLoad += tm.Load
		sumDet += tm.Detect
		sumLine += tm.LineDetect
		sumTr += tm.Transformer
		totalTiles += tm.Tiles
		totalBoxes += tm.BoxesLine
		totalChars += utf8.RuneCountInString(res.Text)

		if goldenDir != "" {
			gpPath := filepath.Join(goldenDir, filepath.Base(imgPath)+".txt")
			if wantBytes, err := os.ReadFile(gpPath); err == nil {
				goldenChecked++
				edits, refRunes, cer := ComputeCER(res.Text, string(wantBytes))
				totalEdits += edits
				totalRefRunes += refRunes
				if cer > maxPageCER {
					maxPageCER = cer
				}
				if edits == 0 {
					goldenMatched++
				} else {
					t.Logf("[GOLDEN_DIFF] %s: edits=%d ref=%d cer=%.6f (got=%d want=%d runes)",
						filepath.Base(imgPath), edits, refRunes, cer,
						utf8.RuneCountInString(NormalizeOCRText(res.Text)), refRunes)
				}
			} else if os.IsNotExist(err) {
				if err := os.WriteFile(gpPath, []byte(res.Text), 0o644); err != nil {
					t.Fatalf("write golden %s: %v", gpPath, err)
				}
				goldenWrote++
			}
		}
	}
	wall := time.Since(tWall0)
	n := len(targets)
	wallMS := float64(wall.Microseconds()) / 1000.0
	msPerPage := wallMS / float64(n)
	pagesPerMin := float64(n) * 60000.0 / wallMS

	t.Logf("[BENCH_RESULT] pages=%d wall_ms=%.2f pages_per_min=%.2f ms_per_page=%.2f det_ms=%.2f tr_ms=%.2f line_ms=%.2f load_ms=%.2f tiles=%d boxes=%d chars=%d prof=%v",
		n, wallMS, pagesPerMin, msPerPage,
		float64(sumDet.Microseconds())/1000.0,
		float64(sumTr.Microseconds())/1000.0,
		float64(sumLine.Microseconds())/1000.0,
		float64(sumLoad.Microseconds())/1000.0,
		totalTiles, totalBoxes, totalChars, useGPUProf)

	t.Logf("\n%s", stageProf.FormatSummary())

	if gp != nil {
		gp.SetWallMS(wallMS)
		if gp.Overflowed() {
			t.Fatalf("GPUProfiler overflowed during TestBenchBookDataset")
		}
		t.Logf("\n%s", gp.FormatSummary("BookDataset", 25))
		if traceOut != "" {
			if err := gp.WriteChromeTrace(traceOut); err != nil {
				t.Fatalf("WriteChromeTrace(%s): %v", traceOut, err)
			}
			t.Logf("Wrote Chrome Trace to %s", traceOut)
		}
	}

	if goldenDir != "" {
		overallCER := 0.0
		if totalRefRunes > 0 {
			overallCER = float64(totalEdits) / float64(totalRefRunes)
		} else if totalEdits > 0 {
			overallCER = 1.0
		}
		mismatched := goldenChecked - goldenMatched
		t.Logf("[GOLDEN_SUMMARY] wrote=%d checked=%d matched=%d mismatched=%d total_edits=%d ref_runes=%d cer=%.6f max_page_cer=%.6f max_allowed_cer=%.6f",
			goldenWrote, goldenChecked, goldenMatched, mismatched, totalEdits, totalRefRunes, overallCER, maxPageCER, maxAllowedCER)
		if goldenChecked > 0 && (overallCER > maxAllowedCER || (maxAllowedCER == 0 && mismatched > 0)) {
			t.Fatalf("golden CER gate failed: matched=%d/%d total_edits=%d cer=%.6f > max_allowed_cer=%.6f",
				goldenMatched, goldenChecked, totalEdits, overallCER, maxAllowedCER)
		}
	}
}

// TestRealPagesExactMatch checks the two 12-tile ruby-heavy PNG pages against CPU ORT golden outputs.
func TestRealPagesExactMatch(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU real-page golden test in -short mode")
	}
	paths := []string{
		filepath.Join(defaultModelsDir, "貼り付けられた画像.png"),
		filepath.Join(defaultModelsDir, "貼り付けられた画像 (2).png"),
	}
	var existing []string
	for _, p := range paths {
		if _, err := os.Stat(p); err == nil {
			existing = append(existing, p)
		}
	}
	if len(existing) == 0 {
		t.Skip("real page PNGs not present")
	}

	goldenDir := strings.TrimSpace(os.Getenv("FTCN_OCR_REAL_GOLDEN_DIR"))
	if goldenDir == "" {
		goldenDir = defaultRealGoldenDir
	}
	maxCER := envFloat(t, "FTCN_OCR_REAL_MAX_CER", 0.0)

	pipe, err := NewPipeline(modelDir())
	if err != nil {
		t.Fatalf("NewPipeline: %v", err)
	}
	defer pipe.Close()

	params := config.DefaultParamConfig()
	rubyCfg := config.DefaultRubyConfig()

	for _, p := range existing {
		base := filepath.Base(p)
		goldenPath := filepath.Join(goldenDir, base+".txt")
		wantBytes, err := os.ReadFile(goldenPath)
		if err != nil {
			t.Fatalf("missing real-page golden %s: %v", goldenPath, err)
		}
		res, tm, err := pipe.ProcessImage(p, params, rubyCfg, false)
		if err != nil {
			t.Fatalf("ProcessImage(%s): %v", p, err)
		}
		edits, refRunes, cer := ComputeCER(res.Text, string(wantBytes))
		t.Logf("[REAL_PAGE] name=%s edits=%d ref=%d cer=%.6f tiles=%d boxes=%d total_ms=%.1f",
			base, edits, refRunes, cer, tm.Tiles, tm.BoxesLine, float64(tm.Total.Microseconds())/1000.0)
		if cer > maxCER || (maxCER == 0 && edits > 0) {
			t.Fatalf("%s CER gate failed: edits=%d ref=%d cer=%.6f > %.6f", base, edits, refRunes, cer, maxCER)
		}
	}
}
