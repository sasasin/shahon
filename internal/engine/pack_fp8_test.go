package engine

import (
	"math"
	"testing"
)

func TestFP8E4M3RoundTrip(t *testing.T) {
	// Verify all finite encodings round-trip cleanly.
	for i := 0; i < 256; i++ {
		b := uint8(i)
		if b == 0x7F || b == 0xFF {
			continue // NaN
		}
		f := fp8E4M3ToFloat32(b)
		got := float32ToFP8E4M3(f)
		// Allow +0 and -0 mismatch only when checking sign.
		if got != b {
			t.Fatalf("byte 0x%02x -> %g -> 0x%02x", b, f, got)
		}
	}
	// Clamping checks.
	if g := float32ToFP8E4M3(1000.0); g != 0x7E {
		t.Fatalf("overflow +1000 -> 0x%02x want 0x7E", g)
	}
	if g := float32ToFP8E4M3(-1000.0); g != 0xFE {
		t.Fatalf("overflow -1000 -> 0x%02x want 0xFE", g)
	}
	if math.Abs(float64(fp8E4M3ToFloat32(0x7E)-448.0)) > 0 {
		t.Fatalf("0x7E should be 448.0")
	}
}

func TestPackMatrixFP8PerCol(t *testing.T) {
	src := []float32{
		1, -2, 100,
		-3, 4, -200,
	}
	raw, sc := packMatrixFP8PerCol(src, 2, 3, 4, 4)
	if len(raw) != 16 || len(sc) != 4 {
		t.Fatalf("unexpected lens raw=%d sc=%d", len(raw), len(sc))
	}
	for r := 0; r < 2; r++ {
		for c := 0; c < 3; c++ {
			got := fp8E4M3ToFloat32(raw[r*4+c]) * sc[c]
			want := src[r*3+c]
			if math.Abs(float64(got-want)) > math.Abs(float64(want))*0.07+1e-5 {
				t.Fatalf("(%d,%d) got=%g want=%g sc=%g", r, c, got, want, sc[c])
			}
		}
	}
}
