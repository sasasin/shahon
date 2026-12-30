package engine

import (
	"fmt"
	"math"
	"path/filepath"
	"sync"
	"testing"

	"github.com/sasasin/ftcn-ocr/internal/onnx"
	"github.com/sasasin/ftcn-ocr/internal/vk"
)

func makeSyntheticTile(seed int) []byte {
	const tile = 768
	const plane = tile * tile
	bgr := make([]byte, plane*3)
	step := 36 + seed*8
	barW := 8 + seed*2
	barH := 16 + seed*4
	for y := 0; y < tile; y++ {
		for x := 0; x < tile; x++ {
			pix := y*tile + x
			b, g, r := byte(248-seed*5), byte(245-seed*3), byte(240-seed*4)
			if ((x+seed*11)%step >= 6 && (x+seed*11)%step < 6+barW) &&
				((y+seed*7)%step >= 6 && (y+seed*7)%step < 6+barH) {
				b = byte(15 + seed*10)
				g = byte(20 + seed*5)
				r = byte(25 + seed*8)
			}
			bgr[pix*3] = b
			bgr[pix*3+1] = g
			bgr[pix*3+2] = r
		}
	}
	return bgr
}

func diffHeatmap(tileIdx, iter int, got, want []float32, others [][]float32) (int, string) {
	const mapPlane = 192 * 192
	diffs := 0
	zeros := 0
	nans := 0
	infs := 0
	otherExact := make([]int, len(others))
	maxAbs := 0.0
	var samples []string
	for i := range want {
		gb := math.Float32bits(got[i])
		wb := math.Float32bits(want[i])
		if gb == wb {
			continue
		}
		diffs++
		g := float64(got[i])
		w := float64(want[i])
		if math.IsNaN(g) {
			nans++
		} else if math.IsInf(g, 0) {
			infs++
		} else if got[i] == 0 && want[i] != 0 {
			zeros++
		}
		d := math.Abs(g - w)
		if !math.IsNaN(d) && d > maxAbs {
			maxAbs = d
		}
		for oi, oh := range others {
			if oi != tileIdx && gb == math.Float32bits(oh[i]) {
				otherExact[oi]++
			}
		}
		if len(samples) < 8 {
			ch := i / mapPlane
			rem := i % mapPlane
			y := rem / 192
			x := rem % 192
			otherVal := float32(0)
			oi := (tileIdx + 1) % len(others)
			otherVal = others[oi][i]
			samples = append(samples, fmt.Sprintf("(ch=%d,y=%d,x=%d got=%.6g want=%.6g other[%d]=%.6g)", ch, y, x, got[i], want[i], oi, otherVal))
		}
	}
	if diffs == 0 {
		return 0, ""
	}
	msg := fmt.Sprintf("tile=%d iter=%d diffs=%d/%d maxAbs=%.6g zeros=%d nans=%d infs=%d otherExact=%v samples=%v",
		tileIdx, iter, diffs, len(want), maxAbs, zeros, nans, infs, otherExact, samples)
	return diffs, msg
}

func TestDetectorConcurrentDiag(t *testing.T) {
	if got := dtypeBytes(onnx.DTypeBool); got != 4 {
		t.Fatalf("dtypeBytes(DTypeBool) = %d, want 4", got)
	}
	if testing.Short() {
		t.Skip("skipping GPU diagnostic test in -short mode")
	}
	mDir := requireModelDir(t)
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
	det0, err := LoadSession(ctx, pipes, filepath.Join(mDir, "TextDetector.onnx"))
	if err != nil {
		t.Fatalf("LoadSession: %v", err)
	}
	defer det0.Close()
	if err := det0.EnableDetectorCompact(1024); err != nil {
		t.Fatalf("EnableDetectorCompact: %v", err)
	}

	t.Logf("GPU=%s queueCount=%d", ctx.Info.Name, ctx.Info.QueueCount)

	var tiles [4][]byte
	var refHM [4][]float32
	for i := 0; i < 4; i++ {
		tiles[i] = makeSyntheticTile(i)
		res, err := det0.RunDetectorCompactView(tiles[i], 0.35)
		if err != nil {
			t.Fatalf("ref tile %d: %v", i, err)
		}
		cp := make([]float32, len(res.LineSep))
		copy(cp, res.LineSep)
		refHM[i] = cp
		t.Logf("ref tile %d: totalPeaks=%d", i, res.TotalPeaks)
	}
	others := refHM[:]

	// Mode 1: Clone(1) 2-queue concurrent, 10 iters each.
	if ctx.Info.QueueCount > 1 {
		det1, err := det0.Clone(1)
		if err != nil {
			t.Fatalf("Clone(1): %v", err)
		}
		var wg sync.WaitGroup
		var mu sync.Mutex
		var m1Fails []string
		m1Total := 20
		m1OK := 0
		for w := 0; w < 2; w++ {
			wg.Add(1)
			go func(worker int, sess *Session) {
				defer wg.Done()
				for iter := 0; iter < 10; iter++ {
					res, err := sess.RunDetectorCompactView(tiles[worker], 0.35)
					if err != nil {
						mu.Lock()
						m1Fails = append(m1Fails, fmt.Sprintf("w=%d iter=%d err=%v", worker, iter, err))
						mu.Unlock()
						return
					}
					d, msg := diffHeatmap(worker, iter, res.LineSep, refHM[worker], others)
					mu.Lock()
					if d == 0 {
						m1OK++
					} else if len(m1Fails) < 4 {
						m1Fails = append(m1Fails, msg)
					}
					mu.Unlock()
				}
			}(w, []*Session{det0, det1}[w])
		}
		wg.Wait()
		det1.Close()
		t.Logf("[MODE1 Clone(1) 2q] %d/%d BIT-EXACT", m1OK, m1Total)
		for _, f := range m1Fails {
			t.Logf("  [MODE1_DIFF] %s", f)
		}
		if m1OK != m1Total {
			t.Fatalf("[MODE1 Clone(1) 2q] failed: %d/%d BIT-EXACT", m1OK, m1Total)
		}
	} else {
		t.Log("[MODE1] skipped (queueCount <= 1)")
	}

	// Mode 2: Clone(0) 4-worker serialized on queueMu[0], 20 iters each = 80 tiles.
	sessions := []*Session{det0}
	for w := 1; w < 4; w++ {
		cl, err := det0.Clone(0)
		if err != nil {
			for k := 1; k < len(sessions); k++ {
				sessions[k].Close()
			}
			t.Fatalf("Clone(0) w=%d: %v", w, err)
		}
		sessions = append(sessions, cl)
	}
	var wg sync.WaitGroup
	var mu sync.Mutex
	var m2Fails []string
	m2Total := 80
	m2OK := 0
	for w := 0; w < 4; w++ {
		wg.Add(1)
		go func(worker int, sess *Session) {
			defer wg.Done()
			for iter := 0; iter < 20; iter++ {
				res, err := sess.RunDetectorCompactView(tiles[worker], 0.35)
				if err != nil {
					mu.Lock()
					m2Fails = append(m2Fails, fmt.Sprintf("w=%d iter=%d err=%v", worker, iter, err))
					mu.Unlock()
					return
				}
				d, msg := diffHeatmap(worker, iter, res.LineSep, refHM[worker], others)
				mu.Lock()
				if d == 0 {
					m2OK++
				} else if len(m2Fails) < 4 {
					m2Fails = append(m2Fails, msg)
				}
				mu.Unlock()
			}
		}(w, sessions[w])
	}
	wg.Wait()
	for w := 1; w < 4; w++ {
		sessions[w].Close()
	}
	t.Logf("[MODE2 Clone(0) 4w] %d/%d BIT-EXACT", m2OK, m2Total)
	for _, f := range m2Fails {
		t.Logf("  [MODE2_DIFF] %s", f)
	}
	if m2OK != m2Total {
		t.Fatalf("[MODE2 Clone(0) 4w] failed: %d/%d BIT-EXACT", m2OK, m2Total)
	}
}
