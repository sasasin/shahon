package engine

import (
	"encoding/binary"
	"math"
	"testing"
)

func float16ToFloat32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := int((h >> 10) & 0x1F)
	mant := uint32(h & 0x3FF)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		exp = -14
		for (mant & 0x400) == 0 {
			mant <<= 1
			exp--
		}
		mant &= 0x3FF
		return math.Float32frombits(sign | uint32(exp+127)<<23 | (mant << 13))
	case 31:
		return math.Float32frombits(sign | 0x7F800000 | (mant << 13))
	default:
		return math.Float32frombits(sign | uint32(exp-15+127)<<23 | (mant << 13))
	}
}

func TestFloat32ToFloat16(t *testing.T) {
	vals := []float32{0, -0, 1, -1, 0.5, 1.5, 3.1415926, 65504, -65504, 1e-5, 5.96e-8, 100000}
	for _, v := range vals {
		h := float32ToFloat16(v)
		rt := float16ToFloat32(h)
		if v == 100000 {
			if rt != 65504 {
				t.Fatalf("clamp %g -> %g, want 65504", v, rt)
			}
			continue
		}
		if v == 0 {
			if math.Float32bits(rt) != math.Float32bits(v) {
				t.Fatalf("zero sign %x -> %x", math.Float32bits(v), math.Float32bits(rt))
			}
			continue
		}
		rel := math.Abs(float64(rt-v)) / math.Max(math.Abs(float64(v)), 1e-7)
		if math.Abs(float64(v)) >= 1e-4 && rel > 1e-3 {
			t.Fatalf("roundtrip %g -> %g (rel=%g)", v, rt, rel)
		}
	}

	// Verify packMatrixF16 zero-padding.
	src := []float32{1, 2, 3, 4, 5, 6}
	packed := packMatrixF16(src, 2, 3, 4, 8)
	if len(packed) != 4*8*2 {
		t.Fatalf("packed len=%d want %d", len(packed), 4*8*2)
	}
	for r := 0; r < 4; r++ {
		for c := 0; c < 8; c++ {
			off := (r*8 + c) * 2
			got := float16ToFloat32(binary.LittleEndian.Uint16(packed[off : off+2]))
			want := float32(0)
			if r < 2 && c < 3 {
				want = src[r*3+c]
			}
			if got != want {
				t.Fatalf("(%d,%d): got %g want %g", r, c, got, want)
			}
		}
	}
}

func TestPackConv3x3WeightF16(t *testing.T) {
	const cout, cin = 2, 3
	cinPad := alignUpInt(cin, 32)
	src := make([]float32, cout*cin*9)
	for i := range src {
		src[i] = float32(i+1) * 0.25
	}
	packed := packConv3x3WeightF16(src, cout, cin, cinPad)
	if len(packed) != cout*9*cinPad*2 {
		t.Fatalf("packed len=%d want %d", len(packed), cout*9*cinPad*2)
	}
	for m := 0; m < cout; m++ {
		for kIdx := 0; kIdx < 9; kIdx++ {
			for ic := 0; ic < cinPad; ic++ {
				off := ((m*9+kIdx)*cinPad + ic) * 2
				got := float16ToFloat32(binary.LittleEndian.Uint16(packed[off : off+2]))
				want := float32(0)
				if ic < cin {
					want = src[(m*cin+ic)*9+kIdx]
				}
				if got != want {
					t.Fatalf("(m=%d,k=%d,ic=%d): got %g want %g", m, kIdx, ic, got, want)
				}
			}
		}
	}
}
