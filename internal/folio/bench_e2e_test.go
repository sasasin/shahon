package folio

import (
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/sasasin/ftcn-ocr/internal/ocr"
)

func TestBenchBookFolioE2E(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping book folio benchmark in -short mode")
	}
	dir := strings.TrimSpace(os.Getenv("FTCN_OCR_BENCH_DIR"))
	if dir == "" {
		t.Skip("set FTCN_OCR_BENCH_DIR to run book folio benchmark")
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Skipf("book dir not present: %v", err)
	}
	var jsons []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".jpg.json") {
			jsons = append(jsons, filepath.Join(dir, e.Name()))
		}
	}
	sort.Strings(jsons)
	if len(jsons) == 0 {
		t.Skip("no .jpg.json files in book dir")
	}
	pages := make([]PageInput, 0, len(jsons))
	for i, jp := range jsons {
		res, err := ocr.ReadJSON(jp)
		if err != nil {
			t.Fatalf("ReadJSON(%s): %v", jp, err)
		}
		pages = append(pages, PageInput{Index: i, Name: filepath.Base(jp), Width: 1190, Height: 1767, Result: res})
	}
	opts := Options{Mode: ModeBoth, JSONMode: JSONRemove}
	t0 := time.Now()
	out, reports := ProcessPages(pages, opts)
	folioMS := float64(time.Since(t0).Nanoseconds()) / 1e6
	removals := 0
	for _, rep := range reports {
		removals += len(rep.Removals)
	}
	tmpDir := t.TempDir()
	t1 := time.Now()
	for i, res := range out {
		if res == nil {
			continue
		}
		if err := ocr.WriteJSON(filepath.Join(tmpDir, pages[i].Name), res); err != nil {
			t.Fatal(err)
		}
	}
	writeMS := float64(time.Since(t1).Nanoseconds()) / 1e6
	t.Logf("[FOLIO_PROF] pages=%d removals=%d process_ms=%.2f (%.3f ms/page) write_json_ms=%.2f (%.3f ms/page)",
		len(pages), removals, folioMS, folioMS/float64(len(pages)), writeMS, writeMS/float64(len(pages)))
}
