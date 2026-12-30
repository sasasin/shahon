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

func refF32ToF16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x7FFFFF
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7BFF
	}
	m := (mant + 0x1000) >> 13
	if m == 0x400 {
		m = 0
		exp++
		if exp >= 31 {
			return sign | 0x7BFF
		}
	}
	return sign | (uint16(exp) << 10) | uint16(m)
}

func refF16ToF32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32((h >> 10) & 0x1F)
	mant := uint32(h & 0x3FF)
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		exp = 1
		for (mant & 0x400) == 0 {
			mant <<= 1
			exp--
		}
		mant &= 0x3FF
	} else if exp == 31 {
		return math.Float32frombits(sign | 0x7F800000 | (mant << 13))
	}
	return math.Float32frombits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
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

	// 3. Test BuildCastF16MulToFP8PerCol (with B=2, optional scaleK, and padding).
	t.Run("cast_f16_mul_col_b2", func(t *testing.T) {
		const B, K, N, KPad, NPad = 2, 70, 36, 128, 48
		src := make([]float32, B*K*N)
		sk := make([]float32, B*K)
		for i := range src {
			src[i] = float32(rng.NormFloat64() * 2.0)
		}
		for i := range sk {
			sk[i] = float32(0.5 + rng.Float64()*1.5)
		}
		srcU32 := make([]uint32, B*K*N/2)
		for i := 0; i < len(srcU32); i++ {
			srcU32[i] = uint32(refF32ToF16(src[i*2])) | uint32(refF32ToF16(src[i*2+1]))<<16
		}
		srcBuf, _ := allocHostU32(t, ctx, srcU32)
		defer ctx.DestroyBuffer(srcBuf)
		skBuf, _ := allocHostF32(t, ctx, sk)
		defer ctx.DestroyBuffer(skBuf)
		dstBuf, gotU32 := allocHostU32(t, ctx, make([]uint32, B*KPad*NPad/4))
		defer ctx.DestroyBuffer(dstBuf)
		scBuf, gotSc := allocHostF32(t, ctx, make([]float32, B*N))
		defer ctx.DestroyBuffer(scBuf)

		pc := CastFP8ColPC{
			AddrSrc: srcBuf.BDA, AddrDst: dstBuf.BDA, AddrScale: scBuf.BDA, AddrScaleK: skBuf.BDA,
			Rows: K, Cols: N, RowsPad: KPad, ColsPad: NPad,
		}
		runKernelTestSubgroup(t, ctx, BuildCastF16MulToFP8PerCol(), unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)),
			32, uint32((N+15)/16), B, 1)

		maxRel := 0.0
		for b := 0; b < B; b++ {
			for n := 0; n < N; n++ {
				sc := gotSc[b*N+n]
				if sc <= 0 {
					t.Fatalf("bad scale[%d,%d]=%g", b, n, sc)
				}
				for r := 0; r < K; r++ {
					want := float32(refF16ToF32(refF32ToF16(src[b*K*N+r*N+n]))) * sk[b*K+r]
					wIdx := (b*KPad+r)*(NPad/4) + n/4
					qByte := byte((gotU32[wIdx] >> uint((n%4)*8)) & 0xFF)
					got := refFP8ToF32(qByte) * sc
					denom := math.Max(float64(sc)*1.0, math.Abs(float64(want)))
					if denom > 1e-6 {
						rel := math.Abs(float64(got-want)) / denom
						if rel > maxRel {
							maxRel = rel
						}
					}
				}
				for r := K; r < KPad; r++ {
					wIdx := (b*KPad+r)*(NPad/4) + n/4
					qByte := byte((gotU32[wIdx] >> uint((n%4)*8)) & 0xFF)
					if qByte != 0 {
						t.Fatalf("expected zero pad at b=%d r=%d n=%d got=%d", b, r, n, qByte)
					}
				}
			}
		}
		t.Logf("cast_f16_mul_col_b2 max_rel=%.4f", maxRel)
		if maxRel > 0.07 {
			t.Fatalf("max_rel=%.4f > 0.07", maxRel)
		}
	})

	// 4. Test FP8 OutF16Epi + SplitK (with B=2 encoded in SplitK high 16 bits).
	t.Run("gemm_splitk_b2_and_f16epi", func(t *testing.T) {
		const B, M, N, K, SK = 2, 64, 80, 128, 2
		const kPad, nPad = 128, 80
		aFP8 := make([]uint8, M*kPad)
		bFP8 := make([]uint8, B*kPad*nPad)
		scA := make([]float32, M)
		scB := make([]float32, B*N)
		bias := make([]float32, M)
		resF32 := make([]float32, B*M*N)
		resU32 := make([]uint32, B*M*(nPad/2))
		for i := range scA {
			scA[i] = float32(0.01 + rng.Float64()*0.05)
			bias[i] = float32(rng.NormFloat64() * 0.1)
		}
		for i := range scB {
			scB[i] = float32(0.01 + rng.Float64()*0.05)
		}
		for m := 0; m < M; m++ {
			for k := 0; k < K; k++ {
				aFP8[m*kPad+k] = refF32ToFP8(float32(rng.NormFloat64() * 3.0))
			}
		}
		for b := 0; b < B; b++ {
			for k := 0; k < K; k++ {
				for n := 0; n < N; n++ {
					bFP8[(b*kPad+k)*nPad+n] = refF32ToFP8(float32(rng.NormFloat64() * 3.0))
				}
			}
			for m := 0; m < M; m++ {
				for n := 0; n < N; n += 2 {
					r0 := float32(rng.NormFloat64() * 0.2)
					r1 := float32(rng.NormFloat64() * 0.2)
					h0, h1 := refF32ToF16(r0), refF32ToF16(r1)
					resF32[(b*M+m)*N+n] = refF16ToF32(h0)
					resF32[(b*M+m)*N+n+1] = refF16ToF32(h1)
					resU32[(b*M+m)*(nPad/2)+n/2] = uint32(h0) | uint32(h1)<<16
				}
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
		biBuf, _ := allocHostF32(t, ctx, bias)
		defer ctx.DestroyBuffer(biBuf)
		resBuf, _ := allocHostU32(t, ctx, resU32)
		defer ctx.DestroyBuffer(resBuf)
		scABuf, _ := allocHostF32(t, ctx, scA)
		defer ctx.DestroyBuffer(scABuf)
		scBBuf, _ := allocHostF32(t, ctx, scB)
		defer ctx.DestroyBuffer(scBBuf)

		// OutF16Epi check (B=2, StrideA=0 shared weight, StrideB=kPad*nPad bytes)
		c16Buf, c16Got := allocHostU32(t, ctx, make([]uint32, B*M*(nPad/2)))
		defer ctx.DestroyBuffer(c16Buf)
		pc16 := CoopGEMMFP8PC{
			AddrA: aBuf.BDA, AddrB: bBuf.BDA, AddrBias: biBuf.BDA, AddrC: c16Buf.BDA,
			M: M, N: N, KPad: kPad, NPad: nPad,
			StrideA: 0, StrideB: kPad * nPad, StrideC: M * nPad,
			BiasMode: 1, ActMode: ActSiLU, AddrRes: resBuf.BDA,
			AddrScaleA: scABuf.BDA, AddrScaleB: scBBuf.BDA, ScaleScalar: 1.0,
		}
		runKernelTestSubgroup(t, ctx, BuildCoopGEMMFP8xFP8_64x64_OutF16Epi(), unsafe.Pointer(&pc16), uint32(unsafe.Sizeof(pc16)),
			32, (N+63)/64, (M+63)/64, B)

		// SplitK check (B=2, SplitK=(B<<16)|SK)
		partBuf, partGot := allocHostF32(t, ctx, make([]float32, B*SK*M*N))
		defer ctx.DestroyBuffer(partBuf)
		pcSK := CoopGEMMFP8PC{
			AddrA: aBuf.BDA, AddrB: bBuf.BDA, AddrBias: biBuf.BDA, AddrC: partBuf.BDA,
			M: M, N: N, KPad: kPad, NPad: nPad,
			StrideA: 0, StrideB: kPad * nPad, StrideC: SK * M * N,
			SplitK: (B << 16) | SK,
			AddrScaleA: scABuf.BDA, AddrScaleB: scBBuf.BDA, ScaleScalar: 1.0,
		}
		runKernelTestSubgroup(t, ctx, BuildCoopGEMMFP8xFP8SplitK_64x64(), unsafe.Pointer(&pcSK), uint32(unsafe.Sizeof(pcSK)),
			32, (N+63)/64, (M+63)/64, SK*B)

		maxDiff16, maxDiffSK := 0.0, 0.0
		for b := 0; b < B; b++ {
			for m := 0; m < M; m++ {
				for n := 0; n < N; n++ {
					sum := 0.0
					for k := 0; k < K; k++ {
						sum += float64(refFP8ToF32(aFP8[m*kPad+k])) * float64(refFP8ToF32(bFP8[(b*kPad+k)*nPad+n]))
					}
					scaled := sum * float64(scA[m]) * float64(scB[b*N+n])
					skSum := float64(partGot[(b*SK)*M*N+m*N+n]) + float64(partGot[(b*SK+1)*M*N+m*N+n])
					if d := math.Abs(skSum - scaled); d > maxDiffSK {
						maxDiffSK = d
					}
					want16 := float64(refF16ToF32(refF32ToF16(float32(refAct(scaled+float64(bias[m]), ActSiLU) + float64(resF32[(b*M+m)*N+n])))))
					w := c16Got[(b*M+m)*(nPad/2)+n/2]
					got16 := float64(refF16ToF32(uint16((w >> uint((n%2)*16)) & 0xFFFF)))
					if d := math.Abs(got16 - want16); d > maxDiff16 {
						maxDiff16 = d
					}
				}
			}
		}
		t.Logf("gemm_f16epi max_diff=%.6g | gemm_sk_b2 max_diff=%.6g", maxDiff16, maxDiffSK)
		if maxDiffSK > 1e-4 || maxDiff16 > 2e-3 {
			t.Fatalf("mismatch: sk=%g f16epi=%g", maxDiffSK, maxDiff16)
		}
	})
}
