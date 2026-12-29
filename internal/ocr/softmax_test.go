package ocr

import (
	"math"
	"math/rand"
	"testing"
)

func TestSoftmaxTopK5MatchesReference(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	const rows = 100
	const dim = 1097
	logits := make([]float32, rows*dim)
	for i := range logits {
		logits[i] = float32(rng.NormFloat64() * 8.0)
	}
	// Inject sharp peaks and large negative tails.
	logits[0*dim+500] = 45.0
	logits[1*dim+123] = 30.0
	logits[1*dim+456] = 29.5
	for j := 0; j < dim; j++ {
		if j != 7 {
			logits[2*dim+j] = -100.0
		}
	}
	logits[2*dim+7] = 10.0

	want := topKRows(softmaxRows(logits, dim), dim, 5)
	got := make([]idxProb, rows*5)
	softmaxTopK5(logits, dim, got)

	maxDiff := 0.0
	for i := range want {
		d := math.Abs(float64(got[i].p - want[i].p))
		if d > maxDiff {
			maxDiff = d
		}
		if want[i].p > 1e-7 && got[i].idx != want[i].idx {
			t.Fatalf("entry[%d] idx mismatch: got %d (p=%g), want %d (p=%g)",
				i, got[i].idx, got[i].p, want[i].idx, want[i].p)
		}
	}
	if maxDiff >= 1e-6 {
		t.Fatalf("maxDiff=%g >= 1e-6", maxDiff)
	}
	t.Logf("softmaxTopK5 OK (max_diff=%.3g)", maxDiff)
}
