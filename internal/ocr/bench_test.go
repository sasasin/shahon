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
	defaultBenchDir  = "/home/sasasin/src/github.com/sasasin/bunkoOCR-models/9784480093523"
	defaultModelsDir = "/home/sasasin/src/github.com/sasasin/bunkoOCR-models"
)

func envTrue(name string) bool {
	v := strings.ToLower(strings.TrimSpace(os.Getenv(name)))
	return v == "1" || v == "true" || v == "yes" || v == "on"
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
				want := strings.TrimSpace(string(wantBytes))
				got := strings.TrimSpace(res.Text)
				if got == want {
					goldenMatched++
				} else {
					t.Logf("[GOLDEN_DIFF] %s: got=%d runes want=%d runes",
						filepath.Base(imgPath), utf8.RuneCountInString(got), utf8.RuneCountInString(want))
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

	if goldenDir != "" {
		t.Logf("[GOLDEN_SUMMARY] wrote=%d checked=%d matched=%d mismatched=%d",
			goldenWrote, goldenChecked, goldenMatched, goldenChecked-goldenMatched)
	}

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
}

func TestRealPagesSmoke(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU real-page smoke test in -short mode")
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

	pipe, err := NewPipeline(modelDir())
	if err != nil {
		t.Fatalf("NewPipeline: %v", err)
	}
	defer pipe.Close()

	params := config.DefaultParamConfig()
	rubyCfg := config.DefaultRubyConfig()

	for _, p := range existing {
		res, tm, err := pipe.ProcessImage(p, params, rubyCfg, false)
		if err != nil {
			t.Fatalf("ProcessImage(%s): %v", p, err)
		}
		if strings.TrimSpace(res.Text) == "" {
			t.Fatalf("%s: empty OCR output", p)
		}
		if !strings.Contains(res.Text, "｜") || !strings.Contains(res.Text, "《") {
			t.Fatalf("%s: expected ruby annotations in output", p)
		}
		t.Logf("OK %s: tiles=%d boxes=%d chars=%d total=%.1fms (det=%.1f line=%.1f tr=%.1f)",
			filepath.Base(p), tm.Tiles, tm.BoxesLine, utf8.RuneCountInString(res.Text),
			float64(tm.Total.Microseconds())/1000.0,
			float64(tm.Detect.Microseconds())/1000.0,
			float64(tm.LineDetect.Microseconds())/1000.0,
			float64(tm.Transformer.Microseconds())/1000.0)
	}
}
