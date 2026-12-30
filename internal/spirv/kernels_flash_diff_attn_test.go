package spirv

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/sasasin/ftcn-ocr/internal/vk"
)

func refFlashDiffAttn(q, k, v, mask, gamma, beta []float32, B, S, H int, lambda, eps, qScale float32, hasMask bool) []float32 {
	C := H * 32
	out := make([]float32, B*S*C)
	for b := 0; b < B; b++ {
		for h := 0; h < H; h++ {
			for qi := 0; qi < S; qi++ {
				s1 := make([]float64, S)
				s2 := make([]float64, S)
				m1, m2 := math.Inf(-1), math.Inf(-1)
				for ki := 0; ki < S; ki++ {
					mv := 0.0
					if hasMask {
						mv = float64(mask[b*S+ki])
					}
					var a1, a2 float64
					for d := 0; d < 16; d++ {
						qv1 := float64(q[(b*S+qi)*C+h*32+d] * qScale)
						kv1 := float64(k[(b*S+ki)*C+h*32+d])
						qv2 := float64(q[(b*S+qi)*C+h*32+16+d] * qScale)
						kv2 := float64(k[(b*S+ki)*C+h*32+16+d])
						a1 += qv1 * kv1
						a2 += qv2 * kv2
					}
					s1[ki] = a1 + mv
					s2[ki] = a2 + mv
					if s1[ki] > m1 {
						m1 = s1[ki]
					}
					if s2[ki] > m2 {
						m2 = s2[ki]
					}
				}
				var sum1, sum2 float64
				p1 := make([]float64, S)
				p2 := make([]float64, S)
				if !math.IsInf(m1, -1) {
					for ki := 0; ki < S; ki++ {
						p1[ki] = math.Exp(s1[ki] - m1)
						sum1 += p1[ki]
					}
				}
				if !math.IsInf(m2, -1) {
					for ki := 0; ki < S; ki++ {
						p2[ki] = math.Exp(s2[ki] - m2)
						sum2 += p2[ki]
					}
				}
				a := make([]float64, 32)
				for ki := 0; ki < S; ki++ {
					var x1, x2 float64
					if sum1 > 0 {
						x1 = p1[ki] / sum1
					}
					if sum2 > 0 {
						x2 = p2[ki] / sum2
					}
					w := x1 - float64(lambda)*x2
					for d := 0; d < 32; d++ {
						a[d] += w * float64(v[(b*S+ki)*C+h*32+d])
					}
				}
				var mean float64
				for d := 0; d < 32; d++ {
					mean += a[d]
				}
				mean /= 32.0
				var vs float64
				for d := 0; d < 32; d++ {
					diff := a[d] - mean
					vs += diff * diff
				}
				invStd := 1.0 / math.Sqrt(vs/32.0+float64(eps))
				for d := 0; d < 32; d++ {
					out[(b*S+qi)*C+h*32+d] = float32((a[d]-mean)*invStd*float64(gamma[d]) + float64(beta[d]))
				}
			}
		}
	}
	return out
}

func TestFlashDiffAttn(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in short mode")
	}
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()

	spv := BuildFlashDiffAttn()

	rng := rand.New(rand.NewSource(123))
	for _, tc := range []struct {
		name    string
		B, S, H int
		hasMask bool
		allMask bool
	}{
		{"unmasked_S100", 2, 100, 16, false, false},
		{"masked_S100", 2, 100, 16, true, false},
		{"all_masked_row", 1, 16, 4, true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			C := tc.H * 32
			n := tc.B * tc.S * C
			q := make([]float32, n)
			k := make([]float32, n)
			v := make([]float32, n)
			for i := range q {
				q[i] = float32(rng.NormFloat64() * 0.25)
				k[i] = float32(rng.NormFloat64() * 0.5)
				v[i] = float32(rng.NormFloat64() * 0.5)
			}
			mask := make([]float32, tc.B*tc.S)
			if tc.hasMask {
				for b := 0; b < tc.B; b++ {
					for s := 0; s < tc.S; s++ {
						if tc.allMask || s >= tc.S-17-(b*9) {
							mask[b*tc.S+s] = float32(math.Inf(-1))
						}
					}
				}
			}
			gamma := make([]float32, 32)
			beta := make([]float32, 32)
			for d := 0; d < 32; d++ {
				gamma[d] = float32(0.5 + rng.Float64())
				beta[d] = float32(rng.NormFloat64() * 0.1)
			}
			lambda := float32(0.273)
			eps := float32(1e-5)
			qScale := float32(1.0)

			want := refFlashDiffAttn(q, k, v, mask, gamma, beta, tc.B, tc.S, tc.H, lambda, eps, qScale, tc.hasMask)

			qBuf, _ := allocHostF32(t, ctx, q)
			defer ctx.DestroyBuffer(qBuf)
			kBuf, _ := allocHostF32(t, ctx, k)
			defer ctx.DestroyBuffer(kBuf)
			vBuf, _ := allocHostF32(t, ctx, v)
			defer ctx.DestroyBuffer(vBuf)
			mBuf, _ := allocHostF32(t, ctx, mask)
			defer ctx.DestroyBuffer(mBuf)
			gBuf, _ := allocHostF32(t, ctx, gamma)
			defer ctx.DestroyBuffer(gBuf)
			bBuf, _ := allocHostF32(t, ctx, beta)
			defer ctx.DestroyBuffer(bBuf)
			oBuf, got := allocHostF32(t, ctx, make([]float32, n))
			defer ctx.DestroyBuffer(oBuf)

			useMaskAddr := uint64(0)
			if tc.hasMask {
				useMaskAddr = mBuf.BDA
			}
			pc := FlashDiffAttnPC{
				AddrQ: qBuf.BDA, AddrK: kBuf.BDA, AddrV: vBuf.BDA, AddrMask: useMaskAddr,
				AddrGamma: gBuf.BDA, AddrBeta: bBuf.BDA, AddrOut: oBuf.BDA,
				S: uint32(tc.S), H: uint32(tc.H), Lambda: lambda, Eps: eps, QScale: qScale,
			}
			runKernelTestSubgroup(t, ctx, spv, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)),
				32, uint32((tc.S+7)/8), uint32(tc.H), uint32(tc.B))

			maxDiff := 0.0
			for i := range want {
				if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
					t.Fatalf("non-finite at %d: got=%g want=%g", i, got[i], want[i])
				}
				d := math.Abs(float64(got[i] - want[i]))
				if d > maxDiff {
					maxDiff = d
				}
			}
			t.Logf("%s max_abs_diff=%.6g", tc.name, maxDiff)
			if maxDiff > 1e-4 {
				t.Fatalf("max_abs_diff=%g > 1e-4", maxDiff)
			}
		})
	}
}

func TestFlashDiffAttnCoopF16(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in short mode")
	}
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()
	if !ctx.Info.HasCoopMatrix {
		t.Skip("no CoopMatrix")
	}

	spv := BuildFlashDiffAttnCoopF16()
	rng := rand.New(rand.NewSource(456))

	for _, tc := range []struct {
		name    string
		B, S, H int
		hasMask bool
		allMask bool
	}{
		{"unmasked_S100", 2, 100, 16, false, false},
		{"masked_S100", 2, 100, 16, true, false},
		{"all_masked_row", 1, 16, 4, true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			C := tc.H * 32
			n := tc.B * tc.S * C
			q := make([]float32, n)
			k := make([]float32, n)
			v := make([]float32, n)
			for i := range q {
				q[i] = float32(rng.NormFloat64() * 0.25)
				k[i] = float32(rng.NormFloat64() * 0.5)
				v[i] = float32(rng.NormFloat64() * 0.5)
			}
			mask := make([]float32, tc.B*tc.S)
			if tc.hasMask {
				for b := 0; b < tc.B; b++ {
					for s := 0; s < tc.S; s++ {
						if tc.allMask || s >= tc.S-17-(b*9) {
							mask[b*tc.S+s] = float32(math.Inf(-1))
						}
					}
				}
			}
			gamma := make([]float32, 32)
			beta := make([]float32, 32)
			for d := 0; d < 32; d++ {
				gamma[d] = float32(0.5 + rng.Float64())
				beta[d] = float32(rng.NormFloat64() * 0.1)
			}
			lambda := float32(0.273)
			eps := float32(1e-5)
			qScale := float32(1.0)

			want := refFlashDiffAttn(q, k, v, mask, gamma, beta, tc.B, tc.S, tc.H, lambda, eps, qScale, tc.hasMask)

			qBuf, _ := allocHostF32(t, ctx, q)
			defer ctx.DestroyBuffer(qBuf)
			kBuf, _ := allocHostF32(t, ctx, k)
			defer ctx.DestroyBuffer(kBuf)
			vBuf, _ := allocHostF32(t, ctx, v)
			defer ctx.DestroyBuffer(vBuf)
			mBuf, _ := allocHostF32(t, ctx, mask)
			defer ctx.DestroyBuffer(mBuf)
			gBuf, _ := allocHostF32(t, ctx, gamma)
			defer ctx.DestroyBuffer(gBuf)
			bBuf, _ := allocHostF32(t, ctx, beta)
			defer ctx.DestroyBuffer(bBuf)
			oBuf, got := allocHostF32(t, ctx, make([]float32, n))
			defer ctx.DestroyBuffer(oBuf)

			useMaskAddr := uint64(0)
			if tc.hasMask {
				useMaskAddr = mBuf.BDA
			}
			pc := FlashDiffAttnPC{
				AddrQ: qBuf.BDA, AddrK: kBuf.BDA, AddrV: vBuf.BDA, AddrMask: useMaskAddr,
				AddrGamma: gBuf.BDA, AddrBeta: bBuf.BDA, AddrOut: oBuf.BDA,
				S: uint32(tc.S), H: uint32(tc.H), Lambda: lambda, Eps: eps, QScale: qScale,
			}
			runKernelTestSubgroup(t, ctx, spv, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)),
				32, uint32((tc.S+31)/32), uint32(tc.H), uint32(tc.B))

			maxDiff := 0.0
			for i := range want {
				if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
					t.Fatalf("non-finite at %d: got=%g want=%g", i, got[i], want[i])
				}
				d := math.Abs(float64(got[i] - want[i]))
				if d > maxDiff {
					maxDiff = d
				}
			}
			t.Logf("coop_f16 %s max_abs_diff=%.6g", tc.name, maxDiff)
			if maxDiff > 1e-2 {
				t.Fatalf("max_abs_diff=%g > 1e-2", maxDiff)
			}
		})
	}
}
