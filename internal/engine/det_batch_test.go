package engine

import (
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sasasin/ftcn-ocr/internal/vk"
)

func TestDetectorBatch2MatchesBatch1(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in short mode")
	}
	path := filepath.Join(requireModelDir(t), "TextDetector.onnx")
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()

	pipes, err := NewPipelines(ctx)
	if err != nil {
		t.Fatalf("NewPipelines: %v", err)
	}
	defer pipes.Close()

	s1, err := LoadSessionWithBatch(ctx, pipes, path, 1)
	if err != nil {
		t.Fatalf("LoadSession B=1: %v", err)
	}
	defer s1.Close()
	if err := s1.EnableDetectorCompact(1024); err != nil {
		t.Fatalf("EnableDetectorCompact B=1: %v", err)
	}

	s2, err := LoadSessionWithBatch(ctx, pipes, path, 2)
	if err != nil {
		t.Fatalf("LoadSession B=2: %v", err)
	}
	defer s2.Close()
	if err := s2.EnableDetectorCompact(1024); err != nil {
		t.Fatalf("EnableDetectorCompact B=2: %v", err)
	}

	tile0 := makeSyntheticTile(11)
	tile1 := makeSyntheticTile(77)
	const cutOff = float32(0.3)

	// Reference: B=1 run twice.
	r0, err := s1.RunDetectorCompactView(tile0, cutOff)
	if err != nil {
		t.Fatalf("B=1 tile0: %v", err)
	}
	hm0 := append([]float32(nil), r0.LineSep...)
	pk0Idx := append([]uint32(nil), r0.PeakIdx...)
	pk0Feat := append([]float32(nil), r0.PeakFeat...)
	pk0HM := append([]float32(nil), r0.PeakHM...)

	r1, err := s1.RunDetectorCompactView(tile1, cutOff)
	if err != nil {
		t.Fatalf("B=1 tile1: %v", err)
	}
	hm1 := append([]float32(nil), r1.LineSep...)
	pk1Idx := append([]uint32(nil), r1.PeakIdx...)
	pk1Feat := append([]float32(nil), r1.PeakFeat...)
	pk1HM := append([]float32(nil), r1.PeakHM...)

	// Warmup + timed B=1 vs B=2.
	_, _ = s2.RunDetectorCompactBatchView([][]byte{tile0, tile1}, cutOff)
	t0 := time.Now()
	const iters = 10
	for i := 0; i < iters; i++ {
		if _, err := s1.RunDetectorCompactView(tile0, cutOff); err != nil {
			t.Fatal(err)
		}
		if _, err := s1.RunDetectorCompactView(tile1, cutOff); err != nil {
			t.Fatal(err)
		}
	}
	d1 := float64(time.Since(t0).Nanoseconds()) / float64(iters*2) / 1e6

	t0 = time.Now()
	var got []DetectorCompactResult
	for i := 0; i < iters; i++ {
		got, err = s2.RunDetectorCompactBatchView([][]byte{tile0, tile1}, cutOff)
		if err != nil {
			t.Fatal(err)
		}
	}
	d2 := float64(time.Since(t0).Nanoseconds()) / float64(iters*2) / 1e6
	t.Logf("[DET_BATCH_CMP] B=1: %.2f ms/tile | B=2: %.2f ms/tile (%.2fx speedup) | act=%dMB scr=%dMB",
		d1, d2, d1/d2, s2.ActBytes>>20, s2.ScratchBytes>>20)

	if os.Getenv("FTCN_OCR_TEST_PROF") == "1" {
		if prof, err := NewGPUProfiler(ctx, 1<<18); err == nil {
			defer prof.Close()
			_, _ = s2.RunDetectorCompactBatchViewProfiled(prof, "TextDetectorB2", [][]byte{tile0, tile1}, cutOff)
			t.Log(prof.FormatSummary("TextDetector B=2", 25))
		}
	}

	wantHM := [][]float32{hm0, hm1}
	wantIdx := [][]uint32{pk0Idx, pk1Idx}
	wantFeat := [][]float32{pk0Feat, pk1Feat}
	wantPeakHM := [][]float32{pk0HM, pk1HM}
	for b := 0; b < 2; b++ {
		maxDiff := 0.0
		mismatches := 0
		for i := range wantHM[b] {
			w := wantHM[b][i]
			g := got[b].LineSep[i]
			if math.IsInf(float64(w), 0) || math.IsInf(float64(g), 0) {
				if w != g {
					mismatches++
				}
				continue
			}
			d := math.Abs(float64(g - w))
			if d > maxDiff {
				maxDiff = d
			}
			if d > 0 {
				mismatches++
			}
		}
		t.Logf("batch[%d]: max_diff=%g mismatches=%d peaks=%d/%d", b, maxDiff, mismatches, len(got[b].PeakIdx), len(wantIdx[b]))
		if maxDiff > 1e-4 || len(got[b].PeakIdx) != len(wantIdx[b]) {
			t.Fatalf("batch[%d] mismatch: max_diff=%g mismatches=%d peaks=%d/%d", b, maxDiff, mismatches, len(got[b].PeakIdx), len(wantIdx[b]))
		}
		maxFeat := 0.0
		for i := range wantFeat[b] {
			d := math.Abs(float64(got[b].PeakFeat[i] - wantFeat[b][i]))
			if d > maxFeat {
				maxFeat = d
			}
		}
		if maxFeat > 1e-4 {
			t.Fatalf("batch[%d] peak feat max_diff=%g", b, maxFeat)
		}
		maxPHM := 0.0
		for i := range wantPeakHM[b] {
			d := math.Abs(float64(got[b].PeakHM[i] - wantPeakHM[b][i]))
			if d > maxPHM {
				maxPHM = d
			}
		}
		if maxPHM > 1e-4 {
			t.Fatalf("batch[%d] peak hm max_diff=%g", b, maxPHM)
		}
	}
}
