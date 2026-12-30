package ocr

import (
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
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
	workers := 1
	if v := strings.TrimSpace(os.Getenv("FTCN_OCR_WORKERS")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			workers = n
		}
	}
	useGPUProf := envTrue("FTCN_OCR_GPUPROF")
	if useGPUProf {
		workers = 1
	}
	useDeskew := envTrue("FTCN_OCR_BENCH_DESKEW")
	goldenDir := strings.TrimSpace(os.Getenv("FTCN_OCR_GOLDEN_DIR"))
	if useDeskew {
		goldenDir = ""
	}
	maxAllowedCER := envFloat(t, "FTCN_OCR_MAX_CER", 0.0)
	traceOut := strings.TrimSpace(os.Getenv("FTCN_OCR_TRACE_OUT"))

	pipe, err := NewPipeline(modelDir())
	if err != nil {
		t.Fatalf("NewPipeline: %v", err)
	}
	defer pipe.Close()

	params := config.DefaultParamConfig()
	params.Deskew = useDeskew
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

	type pageOut struct {
		res *Result
		tm  Timing
		err error
	}
	results := make([]pageOut, len(targets))

	tWall0 := time.Now()
	singleQueue := envTrue("FTCN_OCR_SINGLE_QUEUE")
	if workers > 1 && len(targets) > 1 {
		nw := min(workers, len(targets))
		pipes := make([]*Pipeline, nw)
		profs := make([]*OCRProfile, nw)
		pipes[0] = pipe
		profs[0] = stageProf
		nq := pipe.QueueCount()
		for w := 1; w < nw; w++ {
			// Distribute workers across hardware compute queues via w % nq (override with FTCN_OCR_SINGLE_QUEUE=1).
			qIdx := uint32(0)
			if !singleQueue && nq > 1 {
				qIdx = uint32(w % nq)
			}
			cl, err := pipe.Clone(qIdx)
			if err != nil {
				for k := 1; k < w; k++ {
					pipes[k].Close()
				}
				t.Fatalf("Clone worker %d: %v", w, err)
			}
			wp := &OCRProfile{}
			cl.SetStageProfiler(wp)
			pipes[w] = cl
			profs[w] = wp
		}
		// Re-anchor wall start after clone setup so we measure steady-state OCR throughput.
		tWall0 = time.Now()
		jobs := make(chan int, len(targets))
		for i := range targets {
			jobs <- i
		}
		close(jobs)
		var wg sync.WaitGroup
		for w := 0; w < nw; w++ {
			wg.Add(1)
			go func(wp *Pipeline) {
				defer wg.Done()
				for i := range jobs {
					r, tm, err := wp.ProcessImage(targets[i], params, rubyCfg, false)
					results[i] = pageOut{res: r, tm: tm, err: err}
				}
			}(pipes[w])
		}
		wg.Wait()
		for w := 1; w < nw; w++ {
			stageProf.Merge(profs[w])
			pipes[w].Close()
		}
	} else {
		for i, imgPath := range targets {
			r, tm, err := pipe.ProcessImage(imgPath, params, rubyCfg, false)
			results[i] = pageOut{res: r, tm: tm, err: err}
		}
	}
	wall := time.Since(tWall0)
	stageProf.TotalWallMS = float64(wall.Microseconds()) / 1000.0

	for i, imgPath := range targets {
		if results[i].err != nil {
			t.Fatalf("ProcessImage(%s): %v", imgPath, results[i].err)
		}
		res, tm := results[i].res, results[i].tm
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
					t.Logf("[GOLDEN_DIFF] %s: edits=%d ref=%d cer=%.6f (got=%d want=%d runes) raw=%d line=%d tiles=%d",
						filepath.Base(imgPath), edits, refRunes, cer,
						utf8.RuneCountInString(NormalizeOCRText(res.Text)), refRunes,
						tm.BoxesRaw, tm.BoxesLine, tm.Tiles)
				}
			} else if os.IsNotExist(err) {
				if err := os.WriteFile(gpPath, []byte(res.Text), 0o644); err != nil {
					t.Fatalf("write golden %s: %v", gpPath, err)
				}
				goldenWrote++
			}
		}
	}
	n := len(targets)
	wallMS := float64(wall.Microseconds()) / 1000.0
	msPerPage := wallMS / float64(n)
	pagesPerMin := float64(n) * 60000.0 / wallMS

	t.Logf("[BENCH_RESULT] pages=%d workers=%d wall_ms=%.2f pages_per_min=%.2f ms_per_page=%.2f det_ms=%.2f tr_ms=%.2f line_ms=%.2f load_ms=%.2f tiles=%d boxes=%d chars=%d deskew=%v prof=%v",
		n, workers, wallMS, pagesPerMin, msPerPage,
		float64(sumDet.Microseconds())/1000.0,
		float64(sumTr.Microseconds())/1000.0,
		float64(sumLine.Microseconds())/1000.0,
		float64(sumLoad.Microseconds())/1000.0,
		totalTiles, totalBoxes, totalChars, useDeskew, useGPUProf)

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

// TestMultiQueueConcurrentDeterminism verifies concurrent execution of shared-weight workers
// across distinct hardware compute queues produces byte-for-byte identical OCR text compared to
// single-worker sequential execution.
func TestMultiQueueConcurrentDeterminism(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping multi-queue concurrency test in -short mode")
	}
	paths := []string{
		filepath.Join(defaultModelsDir, "貼り付けられた画像.png"),
		filepath.Join(defaultModelsDir, "貼り付けられた画像 (2).png"),
	}
	for _, p := range paths {
		if _, err := os.Stat(p); err != nil {
			t.Skipf("real page PNG missing: %s", p)
		}
	}
	pipe, err := NewPipeline(modelDir())
	if err != nil {
		t.Fatalf("NewPipeline: %v", err)
	}
	defer pipe.Close()
	testQ := uint32(0)
	if pipe.QueueCount() > 1 {
		testQ = 1
	}
	if raw := strings.TrimSpace(os.Getenv("FTCN_OCR_TEST_QUEUE")); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil || v < 0 || v >= pipe.QueueCount() {
			t.Fatalf("invalid FTCN_OCR_TEST_QUEUE=%q (queue_count=%d)", raw, pipe.QueueCount())
		}
		testQ = uint32(v)
	}
	cl, err := pipe.Clone(testQ)
	if err != nil {
		t.Fatalf("Clone(%d): %v", testQ, err)
	}
	defer cl.Close()
	t.Logf("testing concurrent determinism with Clone(%d) (queue_count=%d)", testQ, pipe.QueueCount())

	params := config.DefaultParamConfig()
	rubyCfg := config.DefaultRubyConfig()

	seq := make([]string, len(paths))
	seqBoxes := make([]int, len(paths))
	for i, p := range paths {
		res, tm, err := pipe.ProcessImage(p, params, rubyCfg, false)
		if err != nil {
			t.Fatalf("seq ProcessImage(%s): %v", p, err)
		}
		seq[i] = res.Text
		seqBoxes[i] = tm.BoxesLine
		t.Logf("seq[%d] %s boxes=%d->%d runes=%d", i, filepath.Base(p), tm.BoxesRaw, tm.BoxesLine, utf8.RuneCountInString(res.Text))
	}

	// Check Clone(1) sequentially first.
	for i, p := range paths {
		res, tm, err := cl.ProcessImage(p, params, rubyCfg, false)
		if err != nil {
			t.Fatalf("cl seq ProcessImage(%s): %v", p, err)
		}
		if res.Text != seq[i] {
			edits, ref, cer := ComputeCER(res.Text, seq[i])
			t.Fatalf("cl sequential mismatch on %s: boxes=%d vs %d edits=%d ref=%d cer=%.6f",
				filepath.Base(p), tm.BoxesLine, seqBoxes[i], edits, ref, cer)
		}
	}
	t.Log("cl sequential: EXACT MATCH on both pages")

	par := make([]string, len(paths))
	parBoxes := make([]int, len(paths))
	errs := make([]error, len(paths))
	var wg sync.WaitGroup
	workers := []*Pipeline{pipe, cl}
	for i, p := range paths {
		wg.Add(1)
		go func(idx int, wp *Pipeline, path string) {
			defer wg.Done()
			res, tm, err := wp.ProcessImage(path, params, rubyCfg, false)
			if err != nil {
				errs[idx] = err
				return
			}
			par[idx] = res.Text
			parBoxes[idx] = tm.BoxesLine
		}(i, workers[i], p)
	}
	wg.Wait()
	for i := range paths {
		if errs[i] != nil {
			t.Fatalf("par ProcessImage(%s): %v", paths[i], errs[i])
		}
		if par[i] != seq[i] {
			edits, ref, cer := ComputeCER(par[i], seq[i])
			t.Errorf("concurrent mismatch on %s: boxes=%d vs %d edits=%d ref=%d cer=%.6f\nGOT:\n%.400s\nWANT:\n%.400s",
				filepath.Base(paths[i]), parBoxes[i], seqBoxes[i], edits, ref, cer, par[i], seq[i])
		}
	}
}

// TestDetectorRepeatDeterminism verifies 10 consecutive runs on 9784480093523-011.jpg
// produce identical box counts and byte-for-byte identical OCR text.
func TestDetectorRepeatDeterminism(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping repeat determinism test in -short mode")
	}
	imgPath := filepath.Join(defaultBenchDir, "9784480093523-011.jpg")
	if _, err := os.Stat(imgPath); err != nil {
		t.Skipf("target image missing: %s", imgPath)
	}
	pipe, err := NewPipeline(modelDir())
	if err != nil {
		t.Fatalf("NewPipeline: %v", err)
	}
	defer pipe.Close()

	params := config.DefaultParamConfig()
	rubyCfg := config.DefaultRubyConfig()

	var baseText string
	var baseRaw, baseLine int
	for iter := 0; iter < 10; iter++ {
		res, tm, err := pipe.ProcessImage(imgPath, params, rubyCfg, false)
		if err != nil {
			t.Fatalf("iter %d ProcessImage: %v", iter, err)
		}
		if iter == 0 {
			baseText = res.Text
			baseRaw = tm.BoxesRaw
			baseLine = tm.BoxesLine
			t.Logf("baseline iter=0 raw=%d line=%d runes=%d", baseRaw, baseLine, utf8.RuneCountInString(baseText))
			continue
		}
		if tm.BoxesRaw != baseRaw || tm.BoxesLine != baseLine || res.Text != baseText {
			edits, ref, cer := ComputeCER(res.Text, baseText)
			t.Fatalf("iter %d drift: raw=%d (want %d) line=%d (want %d) edits=%d ref=%d cer=%.6f",
				iter, tm.BoxesRaw, baseRaw, tm.BoxesLine, baseLine, edits, ref, cer)
		}
	}
	t.Logf("10/10 runs EXACT MATCH (raw=%d line=%d)", baseRaw, baseLine)
}
