package spirv

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/sasasin/ftcn-ocr/internal/vk"
)

func refFP8ToF32(b uint8) float32 {
	sign := float32(1.0)
	if (b & 0x80) != 0 {
		sign = -1.0
	}
	exp := int((b >> 3) & 0x0F)
	mant := int(b & 0x07)
	if exp == 0 {
		return sign * float32(mant) * float32(1.0/512.0)
	}
	if exp == 15 && mant == 7 {
		return float32(math.NaN())
	}
	return sign * float32(math.Ldexp(1.0+float64(mant)/8.0, exp-7))
}

func refF32ToFP8(f float32) uint8 {
	if math.IsNaN(float64(f)) {
		return 0x7F
	}
	bits := math.Float32bits(f)
	sign := uint8((bits >> 24) & 0x80)
	if f > 448.0 {
		return 0x7E
	}
	if f < -448.0 {
		return 0xFE
	}
	a := math.Abs(float64(f))
	if a == 0 {
		return sign
	}
	if a < 0.015625 {
		s := a * 512.0
		lo := math.Floor(s)
		frac := s - lo
		m := uint8(lo)
		if frac > 0.5 || (frac == 0.5 && (m&1) == 1) {
			m++
		}
		if m >= 8 {
			return sign | 0x08
		}
		return sign | m
	}
	mant, exp2 := math.Frexp(a)
	biased := exp2 - 1 + 7
	s := (mant*2.0 - 1.0) * 8.0
	lo := math.Floor(s)
	frac := s - lo
	m := uint8(lo)
	if frac > 0.5 || (frac == 0.5 && (m&1) == 1) {
		m++
		if m == 8 {
			m = 0
			biased++
		}
	}
	if biased > 15 || (biased == 15 && m > 6) {
		return sign | 0x7E
	}
	return sign | (uint8(biased) << 3) | m
}

func TestFP8CoopGEMMGPU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in short mode")
	}
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()
	if !ctx.Info.HasFloat8 || !ctx.Info.HasFloat8CoopMatrix {
		t.Skip("no FP8 CoopMatrix")
	}

	rng := rand.New(rand.NewSource(777))

	// 1. Test BuildCastF32ToFP8PerRow (aligned K=512 and unaligned K=106).
	castSPV := BuildCastF32ToFP8PerRow()
	for _, tc := range []struct {
		name           string
		M, K, KPad     int
	}{
		{"aligned_512", 16, 512, 512},
		{"unaligned_106", 8, 106, 128},
	} {
		t.Run("cast_"+tc.name, func(t *testing.T) {
			src := make([]float32, tc.M*tc.K)
			for i := range src {
				src[i] = float32(rng.NormFloat64() * 2.5)
			}
			srcBuf, _ := allocHostF32(t, ctx, src)
			defer ctx.DestroyBuffer(srcBuf)
			dstU32Buf, dstU32 := allocHostU32(t, ctx, make([]uint32, tc.M*tc.KPad/4))
			defer ctx.DestroyBuffer(dstU32Buf)
			scBuf, gotSc := allocHostF32(t, ctx, make([]float32, tc.M))
			defer ctx.DestroyBuffer(scBuf)

			pc := CastFP8RowPC{
				AddrSrc: srcBuf.BDA, AddrDst: dstU32Buf.BDA, AddrScale: scBuf.BDA,
				Rows: uint32(tc.M), Cols: uint32(tc.K), ColsPad: uint32(tc.KPad),
			}
			runKernelTestSubgroup(t, ctx, castSPV, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)),
				32, uint32(tc.M), 1, 1)

			maxRel := 0.0
			for r := 0; r < tc.M; r++ {
				sc := gotSc[r]
				if sc <= 0 {
					t.Fatalf("row %d invalid scale %g", r, sc)
				}
				for c := 0; c < tc.K; c++ {
					w := dstU32[(r*tc.KPad+c)/4]
					b := uint8((w >> uint((c&3)*8)) & 0xFF)
					got := refFP8ToF32(b) * sc
					want := src[r*tc.K+c]
					errAbs := math.Abs(float64(got - want))
					if math.Abs(float64(want)) > 1e-1 {
						rel := errAbs / math.Abs(float64(want))
						if rel > maxRel {
							maxRel = rel
						}
					}
				}
			}
			t.Logf("cast_%s max_rel=%.4f", tc.name, maxRel)
			if maxRel > 0.15 {
				t.Fatalf("max_rel=%g > 0.15", maxRel)
			}
		})
	}

	// 2. Test all 3 FP8 CoopMat GEMM tiles with per-row A scale + per-col B scale + bias + SiLU + Res.
	for _, tile := range []struct {
		name     string
		build    func() []uint32
		tileM    int
		tileN    int
		M, N, K  int
	}{
		{"64x64", BuildCoopGEMMFP8xFP8_64x64, 64, 64, 100, 130, 128},
		{"128x64", BuildCoopGEMMFP8xFP8_128x64, 128, 64, 132, 70, 128},
		{"64x128", BuildCoopGEMMFP8xFP8_64x128, 64, 128, 70, 134, 128},
	} {
		t.Run("gemm_"+tile.name, func(t *testing.T) {
			kPad := (tile.K + 63) &^ 63
			nPad := (tile.N + 15) &^ 15
			aFP8 := make([]uint8, tile.M*kPad)
			bFP8 := make([]uint8, kPad*nPad)
			scA := make([]float32, tile.M)
			scB := make([]float32, tile.N)
			bias := make([]float32, tile.N)
			res := make([]float32, tile.M*tile.N)
			for i := range scA {
				scA[i] = float32(0.01 + rng.Float64()*0.05)
			}
			for i := range scB {
				scB[i] = float32(0.01 + rng.Float64()*0.05)
				bias[i] = float32(rng.NormFloat64() * 0.1)
			}
			for i := range res {
				res[i] = float32(rng.NormFloat64() * 0.2)
			}
			for r := 0; r < tile.M; r++ {
				for k := 0; k < tile.K; k++ {
					aFP8[r*kPad+k] = refF32ToFP8(float32(rng.NormFloat64() * 4.0))
				}
			}
			for k := 0; k < tile.K; k++ {
				for n := 0; n < tile.N; n++ {
					bFP8[k*nPad+n] = refF32ToFP8(float32(rng.NormFloat64() * 4.0))
				}
			}

			packBytes := func(bs []uint8) []uint32 {
				out := make([]uint32, len(bs)/4)
				for i := range out {
					out[i] = uint32(bs[i*4]) | uint32(bs[i*4+1])<<8 | uint32(bs[i*4+2])<<16 | uint32(bs[i*4+3])<<24
				}
				return out
			}
			aBuf, _ := allocHostU32(t, ctx, packBytes(aFP8))
			defer ctx.DestroyBuffer(aBuf)
			bBuf, _ := allocHostU32(t, ctx, packBytes(bFP8))
			defer ctx.DestroyBuffer(bBuf)
			biasBuf, _ := allocHostF32(t, ctx, bias)
			defer ctx.DestroyBuffer(biasBuf)
			resBuf, _ := allocHostF32(t, ctx, res)
			defer ctx.DestroyBuffer(resBuf)
			scABuf, _ := allocHostF32(t, ctx, scA)
			defer ctx.DestroyBuffer(scABuf)
			scBBuf, _ := allocHostF32(t, ctx, scB)
			defer ctx.DestroyBuffer(scBBuf)
			cBuf, got := allocHostF32(t, ctx, make([]float32, tile.M*tile.N))
			defer ctx.DestroyBuffer(cBuf)

			pc := CoopGEMMFP8PC{
				AddrA: aBuf.BDA, AddrB: bBuf.BDA, AddrBias: biasBuf.BDA, AddrC: cBuf.BDA,
				M: uint32(tile.M), N: uint32(tile.N), KPad: uint32(kPad), NPad: uint32(nPad),
				StrideC: uint32(tile.M * tile.N), BiasMode: 2, ActMode: ActSiLU,
				AddrRes: resBuf.BDA, AddrScaleA: scABuf.BDA, AddrScaleB: scBBuf.BDA, ScaleScalar: 1.0,
			}
			runKernelTestSubgroup(t, ctx, tile.build(), unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)),
				32, uint32((tile.N+tile.tileN-1)/tile.tileN), uint32((tile.M+tile.tileM-1)/tile.tileM), 1)

			maxDiff := 0.0
			for m := 0; m < tile.M; m++ {
				for n := 0; n < tile.N; n++ {
					sum := 0.0
					for k := 0; k < tile.K; k++ {
						sum += float64(refFP8ToF32(aFP8[m*kPad+k])) * float64(refFP8ToF32(bFP8[k*nPad+n]))
					}
					v := sum*float64(scA[m])*float64(scB[n]) + float64(bias[n])
					v = refAct(v, ActSiLU) + float64(res[m*tile.N+n])
					d := math.Abs(float64(got[m*tile.N+n]) - v)
					if d > maxDiff {
						maxDiff = d
					}
				}
			}
			t.Logf("gemm_%s max_abs_diff=%.6g", tile.name, maxDiff)
			if maxDiff > 1e-4 {
				t.Fatalf("max_abs_diff=%g > 1e-4", maxDiff)
			}
		})
	}
}
