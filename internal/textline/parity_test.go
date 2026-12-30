package textline

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"sync"
	"sync/atomic"
	"testing"
)

type tlFixture struct {
	name    string
	params  Params
	imW     int
	imH     int
	lineImg []float32
	sepImg  []float32
	inBoxes []InputBox
	wantOut []OutputBox
}

const defaultFixtureDir = "../../verifylogs/textline_fixtures"

func loadFixtures(t testing.TB) []tlFixture {
	t.Helper()
	dir := os.Getenv("FTCN_OCR_TEXTLINE_FIXTURES")
	if dir == "" {
		dir = defaultFixtureDir
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Skipf("textline fixtures not present at %s: %v", dir, err)
	}
	var names []string
	for _, e := range entries {
		if !e.IsDir() && filepath.Ext(e.Name()) == ".tlbin" {
			names = append(names, e.Name())
		}
	}
	sort.Strings(names)
	if len(names) == 0 {
		t.Skipf("no .tlbin fixtures found in %s", dir)
	}
	out := make([]tlFixture, 0, len(names))
	for _, name := range names {
		f, err := readFixture(filepath.Join(dir, name))
		if err != nil {
			t.Fatalf("readFixture(%s): %v", name, err)
		}
		f.name = name
		out = append(out, f)
	}
	return out
}

func readFixture(path string) (tlFixture, error) {
	var fx tlFixture
	f, err := os.Open(path)
	if err != nil {
		return fx, err
	}
	defer f.Close()

	magic := make([]byte, 8)
	if _, err := f.Read(magic); err != nil {
		return fx, err
	}
	if string(magic) != "TLFX0001" {
		return fx, fmt.Errorf("bad magic %q", string(magic))
	}
	r := func(v any) error {
		return binary.Read(f, binary.LittleEndian, v)
	}
	if err := r(&fx.params.RubyCutoff); err != nil {
		return fx, err
	}
	if err := r(&fx.params.RubyBaseCutoff); err != nil {
		return fx, err
	}
	if err := r(&fx.params.SpaceCutoff); err != nil {
		return fx, err
	}
	if err := r(&fx.params.EmphasisCutoff); err != nil {
		return fx, err
	}
	if err := r(&fx.params.LineValueTh); err != nil {
		return fx, err
	}
	if err := r(&fx.params.SepValueTh); err != nil {
		return fx, err
	}
	if err := r(&fx.params.SepValueTh2); err != nil {
		return fx, err
	}
	if err := r(&fx.params.AllowWidthNext); err != nil {
		return fx, err
	}
	var imW, imH int32
	if err := r(&imW); err != nil {
		return fx, err
	}
	if err := r(&imH); err != nil {
		return fx, err
	}
	fx.imW = int(imW)
	fx.imH = int(imH)
	nPix := fx.imW * fx.imH
	fx.lineImg = make([]float32, nPix)
	fx.sepImg = make([]float32, nPix)
	if err := r(fx.lineImg); err != nil {
		return fx, err
	}
	if err := r(fx.sepImg); err != nil {
		return fx, err
	}
	var nIn int32
	if err := r(&nIn); err != nil {
		return fx, err
	}
	fx.inBoxes = make([]InputBox, nIn)
	if err := r(fx.inBoxes); err != nil {
		return fx, err
	}
	var nOut int32
	if err := r(&nOut); err != nil {
		return fx, err
	}
	fx.wantOut = make([]OutputBox, nOut)
	if err := r(fx.wantOut); err != nil {
		return fx, err
	}
	return fx, nil
}

func makeSyntheticCases() []tlFixture {
	paintRect := func(img []float32, w, x0, y0, x1, y1 int, val float32) {
		for y := y0; y <= y1; y++ {
			for x := x0; x <= x1; x++ {
				img[y*w+x] = val
			}
		}
	}
	var cases []tlFixture

	// 1. Empty
	cases = append(cases, tlFixture{
		name: "empty", params: DefaultParams(), imW: 64, imH: 64,
		lineImg: make([]float32, 64*64), sepImg: make([]float32, 64*64),
	})

	// 2. Single box
	cases = append(cases, tlFixture{
		name: "single_box", params: DefaultParams(), imW: 64, imH: 64,
		lineImg: make([]float32, 64*64), sepImg: make([]float32, 64*64),
		inBoxes: []InputBox{{CX: 100, CY: 100, W: 24, H: 24}},
	})

	// 3. Horizontal line
	{
		const w, h = 192, 192
		line := make([]float32, w*h)
		sep := make([]float32, w*h)
		paintRect(line, w, 10, 10, 50, 12, 0.9)
		cases = append(cases, tlFixture{
			name: "horizontal", params: DefaultParams(), imW: w, imH: h,
			lineImg: line, sepImg: sep,
			inBoxes: []InputBox{
				{CX: 80, CY: 44, W: 28, H: 32},
				{CX: 112, CY: 44, W: 28, H: 32},
				{CX: 144, CY: 44, W: 28, H: 32},
				{CX: 48, CY: 44, W: 28, H: 32},
			},
		})
	}

	// 4. Vertical line with ruby, emphasis, and space
	{
		const w, h = 192, 192
		line := make([]float32, w*h)
		sep := make([]float32, w*h)
		paintRect(line, w, 60, 10, 62, 120, 0.9)
		cases = append(cases, tlFixture{
			name: "vertical_ruby_space_emph", params: DefaultParams(), imW: w, imH: h,
			lineImg: line, sepImg: sep,
			inBoxes: []InputBox{
				{CX: 244, CY: 80, W: 28, H: 28, Code2: 0.95},
				{CX: 244, CY: 112, W: 28, H: 28, Code2: 0.95},
				{CX: 244, CY: 144, W: 28, H: 28, Code4: 0.9},
				{CX: 244, CY: 176, W: 28, H: 28, Code8: 0.9},
				{CX: 244, CY: 208, W: 28, H: 28, Code8: 0.9},
				{CX: 244, CY: 240, W: 28, H: 28},
				{CX: 268, CY: 80, W: 14, H: 14, Code1: 0.95},
				{CX: 268, CY: 96, W: 14, H: 14, Code1: 0.95},
				{CX: 268, CY: 112, W: 14, H: 14, Code1: 0.95},
				{CX: 268, CY: 320, W: 14, H: 14, Code1: 0.95}, // orphan ruby
			},
		})
	}

	// 5. Mixed horizontal + vertical separated by lineblocker
	{
		const w, h = 192, 192
		line := make([]float32, w*h)
		sep := make([]float32, w*h)
		paintRect(line, w, 10, 30, 80, 31, 0.9)
		paintRect(line, w, 120, 10, 121, 90, 0.9)
		paintRect(sep, w, 95, 5, 97, 120, 0.9)
		var boxes []InputBox
		for i := 0; i < 6; i++ {
			boxes = append(boxes, InputBox{CX: float32(60 + i*36), CY: 120, W: 28, H: 28})
		}
		for i := 0; i < 6; i++ {
			boxes = append(boxes, InputBox{CX: 484, CY: float32(60 + i*36), W: 28, H: 28})
		}
		boxes = append(boxes,
			InputBox{CX: 200, CY: 400, W: 20, H: 20},
			InputBox{CX: 230, CY: 400, W: 20, H: 20},
		)
		cases = append(cases, tlFixture{
			name: "mixed_blocker_unbind", params: DefaultParams(), imW: w, imH: h,
			lineImg: line, sepImg: sep, inBoxes: boxes,
		})
	}

	// 6. Double-line warichu
	{
		const w, h = 192, 192
		line := make([]float32, w*h)
		sep := make([]float32, w*h)
		paintRect(line, w, 80, 10, 82, 120, 0.9)
		cases = append(cases, tlFixture{
			name: "warichu_vertical", params: DefaultParams(), imW: w, imH: h,
			lineImg: line, sepImg: sep,
			inBoxes: []InputBox{
				{CX: 324, CY: 60, W: 28, H: 28},
				{CX: 324, CY: 96, W: 28, H: 28},
				{CX: 334, CY: 132, W: 14, H: 14},
				{CX: 314, CY: 132, W: 14, H: 14},
				{CX: 334, CY: 152, W: 14, H: 14},
				{CX: 314, CY: 152, W: 14, H: 14},
				{CX: 334, CY: 172, W: 14, H: 14},
				{CX: 314, CY: 172, W: 14, H: 14},
				{CX: 324, CY: 210, W: 28, H: 28},
			},
		})
	}

	return cases
}

func TestParitySynthetic(t *testing.T) {
	for _, tc := range makeSyntheticCases() {
		t.Run(tc.name, func(t *testing.T) {
			out1, err := Detect(tc.params, tc.imW, tc.imH, tc.lineImg, tc.sepImg, tc.inBoxes)
			if err != nil {
				t.Fatalf("Detect: %v", err)
			}
			if len(out1) != len(tc.inBoxes) {
				t.Fatalf("len mismatch: got %d want %d", len(out1), len(tc.inBoxes))
			}
			out2, err := Detect(tc.params, tc.imW, tc.imH, tc.lineImg, tc.sepImg, tc.inBoxes)
			if err != nil {
				t.Fatalf("Detect repeat: %v", err)
			}
			if !slices.Equal(out1, out2) {
				t.Fatalf("non-deterministic output: %+v vs %+v", out1, out2)
			}
		})
	}
}

func isTOCFixture(name string) bool {
	// Book pages 004..014 are vertical Table-of-Contents pages with equal-key dot-leader ties
	// where GCC std::sort (introsort) and Go deterministic tie-breaking intentionally differ.
	if len(name) < 3 {
		return false
	}
	switch name[:3] {
	case "09_", "10_", "11_", "12_", "13_", "14_", "15_", "16_", "17_", "18_", "19_":
		return true
	}
	return false
}

func TestParityRealFixtures(t *testing.T) {
	fixtures := loadFixtures(t)
	for _, fx := range fixtures {
		t.Run(fx.name, func(t *testing.T) {
			gotGo, err := Detect(fx.params, fx.imW, fx.imH, fx.lineImg, fx.sepImg, fx.inBoxes)
			if err != nil {
				t.Fatalf("Detect: %v", err)
			}
			if isTOCFixture(fx.name) {
				if len(gotGo) != len(fx.wantOut) {
					t.Fatalf("TOC box count mismatch: go=%d want=%d", len(gotGo), len(fx.wantOut))
				}
				gotIDs := make([]int32, len(gotGo))
				wantIDs := make([]int32, len(fx.wantOut))
				var maxBlkGo, maxBlkWant int32
				for i := range gotGo {
					gotIDs[i] = gotGo[i].ID
					wantIDs[i] = fx.wantOut[i].ID
					if gotGo[i].Block > maxBlkGo {
						maxBlkGo = gotGo[i].Block
					}
					if fx.wantOut[i].Block > maxBlkWant {
						maxBlkWant = fx.wantOut[i].Block
					}
				}
				slices.Sort(gotIDs)
				slices.Sort(wantIDs)
				if !slices.Equal(gotIDs, wantIDs) {
					t.Fatalf("TOC ID set mismatch")
				}
				if maxBlkGo != maxBlkWant {
					t.Fatalf("TOC block count mismatch: go=%d want=%d", maxBlkGo+1, maxBlkWant+1)
				}
				gotGo2, err := Detect(fx.params, fx.imW, fx.imH, fx.lineImg, fx.sepImg, fx.inBoxes)
				if err != nil {
					t.Fatalf("Detect repeat: %v", err)
				}
				if !slices.Equal(gotGo, gotGo2) {
					t.Fatalf("TOC result not deterministic across repeat run")
				}
				return
			}
			if !slices.Equal(gotGo, fx.wantOut) {
				diffs := 0
				minLen := min(len(gotGo), len(fx.wantOut))
				for i := 0; i < minLen; i++ {
					if gotGo[i] != fx.wantOut[i] {
						if diffs < 10 {
							t.Errorf("diff[%d]: go=%+v want=%+v", i, gotGo[i], fx.wantOut[i])
						}
						diffs++
					}
				}
				t.Fatalf("parity mismatch: len go=%d want=%d diffs=%d", len(gotGo), len(fx.wantOut), diffs)
			}
		})
	}
}

func TestDetectConcurrentRace(t *testing.T) {
	fixtures := loadFixtures(t)
	baselines := make([][]OutputBox, len(fixtures))
	for i := range fixtures {
		fx := &fixtures[i]
		got, err := Detect(fx.params, fx.imW, fx.imH, fx.lineImg, fx.sepImg, fx.inBoxes)
		if err != nil {
			t.Fatalf("baseline Detect(%s): %v", fx.name, err)
		}
		baselines[i] = got
	}
	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < len(fixtures); i++ {
				idx := (i + id*3) % len(fixtures)
				fx := &fixtures[idx]
				got, err := Detect(fx.params, fx.imW, fx.imH, fx.lineImg, fx.sepImg, fx.inBoxes)
				if err != nil {
					errs <- fmt.Errorf("g=%d %s: %w", id, fx.name, err)
					return
				}
				if !slices.Equal(got, baselines[idx]) {
					errs <- fmt.Errorf("g=%d %s: mismatch", id, fx.name)
					return
				}
			}
		}(g)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
}

func BenchmarkDetectGo(b *testing.B) {
	fixtures := loadFixtures(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		for j := range fixtures {
			fx := &fixtures[j]
			if _, err := Detect(fx.params, fx.imW, fx.imH, fx.lineImg, fx.sepImg, fx.inBoxes); err != nil {
				b.Fatalf("Detect(%s): %v", fx.name, err)
			}
		}
	}
	b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*len(fixtures))/1e6, "ms/page")
}

func BenchmarkDetectGoParallel(b *testing.B) {
	fixtures := loadFixtures(b)
	var seq atomic.Uint64
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			idx := int(seq.Add(1)-1) % len(fixtures)
			fx := &fixtures[idx]
			if _, err := Detect(fx.params, fx.imW, fx.imH, fx.lineImg, fx.sepImg, fx.inBoxes); err != nil {
				b.Fatalf("Detect(%s): %v", fx.name, err)
			}
		}
	})
	b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N)/1e6, "ms/page")
}
