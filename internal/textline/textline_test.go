package textline

import "testing"

func TestDetectEmpty(t *testing.T) {
	out, err := Detect(DefaultParams(), 192, 192, make([]float32, 192*192), make([]float32, 192*192), nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(out) != 0 {
		t.Fatalf("expected 0 outputs, got %d", len(out))
	}
}

func TestDetectHorizontalLine(t *testing.T) {
	const w, h = 192, 192
	line := make([]float32, w*h)
	sep := make([]float32, w*h)
	// Paint a horizontal line ridge at y=10..12 across x=10..50.
	for y := 10; y <= 12; y++ {
		for x := 10; x <= 50; x++ {
			line[y*w+x] = 0.9
		}
	}

	boxes := []InputBox{
		{CX: 80, CY: 44, W: 28, H: 32},
		{CX: 112, CY: 44, W: 28, H: 32},
		{CX: 144, CY: 44, W: 28, H: 32},
		{CX: 48, CY: 44, W: 28, H: 32},
	}

	out, err := Detect(DefaultParams(), w, h, line, sep, boxes)
	if err != nil {
		t.Fatalf("Detect failed: %v", err)
	}
	if len(out) != len(boxes) {
		t.Fatalf("got %d outputs, want %d", len(out), len(boxes))
	}
	// Verify output is sorted by (Block, Idx, SubIdx, ID).
	for i := 1; i < len(out); i++ {
		a, b := out[i-1], out[i]
		less := a.Block < b.Block ||
			(a.Block == b.Block && a.Idx < b.Idx) ||
			(a.Block == b.Block && a.Idx == b.Idx && a.SubIdx < b.SubIdx) ||
			(a.Block == b.Block && a.Idx == b.Idx && a.SubIdx == b.SubIdx && a.ID <= b.ID)
		if !less {
			t.Fatalf("output not sorted at %d: %+v > %+v", i, a, b)
		}
	}
	t.Logf("output: %+v", out)
}
