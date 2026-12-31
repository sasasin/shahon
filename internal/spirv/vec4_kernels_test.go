package spirv

import (
	"math"
	"testing"
	"unsafe"

	"github.com/sasasin/shahon/internal/vk"
)

func TestVec4AndTiledKernelsGPU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short mode")
	}
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()

	t.Run("CastF16PadVec4", func(t *testing.T) {
		for _, tc := range []struct {
			batch, rows, cols, rowsPad, colsPad uint32
		}{
			{2, 13, 28, 16, 32},
			{1, 16, 576, 16, 576},
		} {
			func() {
				src := make([]float32, tc.batch*tc.rows*tc.cols)
				for i := range src {
					src[i] = float32(((i*31)%201)-100) * 0.05
				}
				srcB, _ := allocHostF32(t, ctx, src)
				defer ctx.DestroyBuffer(srcB)
				dstScalarB, dstScalarU := allocHostU32(t, ctx, make([]uint32, tc.batch*tc.rowsPad*tc.colsPad/2))
				defer ctx.DestroyBuffer(dstScalarB)
				dstV4B, dstV4U := allocHostU32(t, ctx, make([]uint32, tc.batch*tc.rowsPad*tc.colsPad/2))
				defer ctx.DestroyBuffer(dstV4B)

				pcS := CastF16PadPC{AddrSrc: srcB.BDA, AddrDst: dstScalarB.BDA, Rows: tc.rows, Cols: tc.cols, RowsPad: tc.rowsPad, ColsPad: tc.colsPad, Batch: tc.batch}
				runKernelTest(t, ctx, BuildCastF32ToF16Pad(), unsafe.Pointer(&pcS), uint32(unsafe.Sizeof(pcS)), (tc.rowsPad*(tc.colsPad/2)+255)/256, tc.batch, 1)

				pcV := CastF16PadPC{AddrSrc: srcB.BDA, AddrDst: dstV4B.BDA, Rows: tc.rows, Cols: tc.cols, RowsPad: tc.rowsPad, ColsPad: tc.colsPad, Batch: tc.batch}
				runKernelTest(t, ctx, BuildCastF32ToF16PadVec4(), unsafe.Pointer(&pcV), uint32(unsafe.Sizeof(pcV)), (tc.rowsPad*(tc.colsPad/4)+255)/256, tc.batch, 1)

				for i := range dstScalarU {
					if dstV4U[i] != dstScalarU[i] {
						t.Fatalf("b=%d r=%d c=%d word[%d]: got=0x%08x want=0x%08x", tc.batch, tc.rows, tc.cols, i, dstV4U[i], dstScalarU[i])
					}
				}
			}()
		}
	})

	t.Run("DepthwiseConv3x3Tile24", func(t *testing.T) {
		for _, hw := range []int{24, 48, 53} {
			func() {
				const C = 5
				x := make([]float32, C*hw*hw)
				w := make([]float32, C*9)
				b := make([]float32, C)
				for i := range x {
					x[i] = float32(((i*17)%101)-50) * 0.03
				}
				for i := range w {
					w[i] = float32(((i*13)%41)-20) * 0.04
				}
				for i := range b {
					b[i] = float32(i-2) * 0.1
				}
				xB, _ := allocHostF32(t, ctx, x)
				defer ctx.DestroyBuffer(xB)
				wB, _ := allocHostF32(t, ctx, w)
				defer ctx.DestroyBuffer(wB)
				bB, _ := allocHostF32(t, ctx, b)
				defer ctx.DestroyBuffer(bB)
				y16B, y16S := allocHostF32(t, ctx, make([]float32, C*hw*hw))
				defer ctx.DestroyBuffer(y16B)
				y24B, y24S := allocHostF32(t, ctx, make([]float32, C*hw*hw))
				defer ctx.DestroyBuffer(y24B)

				pc16 := DepthwiseConv3x3PC{AddrX: xB.BDA, AddrW: wB.BDA, AddrBias: bB.BDA, AddrY: y16B.BDA, C: C, IH: uint32(hw), IW: uint32(hw), OH: uint32(hw), OW: uint32(hw), Stride: 1, Pad: 1, HasBias: 1, ActMode: ActSiLU}
				runKernelTest(t, ctx, BuildDepthwiseConv3x3Tile16(), unsafe.Pointer(&pc16), uint32(unsafe.Sizeof(pc16)), uint32((hw+15)/16), uint32((hw+15)/16), C)

				pc24 := pc16
				pc24.AddrY = y24B.BDA
				runKernelTest(t, ctx, BuildDepthwiseConv3x3Tile24(), unsafe.Pointer(&pc24), uint32(unsafe.Sizeof(pc24)), uint32((hw+23)/24), uint32((hw+23)/24), C)

				maxDiff := 0.0
				for i := range y16S {
					d := math.Abs(float64(y24S[i] - y16S[i]))
					if d > maxDiff {
						maxDiff = d
					}
				}
				if maxDiff > 1e-6 {
					t.Fatalf("hw=%d max_diff=%g > 1e-6", hw, maxDiff)
				}
			}()
		}
	})

	t.Run("GEMVVec4", func(t *testing.T) {
		const M, K = 37, 1536
		a := make([]float32, M*K)
		x := make([]float32, K)
		b := make([]float32, M)
		for i := range a {
			a[i] = float32(((i*23)%97)-48) * 0.01
		}
		for i := range x {
			x[i] = float32(((i*11)%71)-35) * 0.02
		}
		for i := range b {
			b[i] = float32(i%9-4) * 0.05
		}
		aB, _ := allocHostF32(t, ctx, a)
		defer ctx.DestroyBuffer(aB)
		xB, _ := allocHostF32(t, ctx, x)
		defer ctx.DestroyBuffer(xB)
		bB, _ := allocHostF32(t, ctx, b)
		defer ctx.DestroyBuffer(bB)
		yB, yS := allocHostF32(t, ctx, make([]float32, M))
		defer ctx.DestroyBuffer(yB)

		pc := GEMVPC{AddrA: aB.BDA, AddrX: xB.BDA, AddrBias: bB.BDA, AddrY: yB.BDA, M: M, K: K, HasBias: 1, ActMode: ActSigmoid}
		runKernelTestSubgroup(t, ctx, BuildGEMVVec4(), unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 32, M, 1, 1)

		maxDiff := 0.0
		for m := range M {
			acc := float64(b[m])
			for k := range K {
				acc += float64(a[m*K+k]) * float64(x[k])
			}
			want := refAct(acc, ActSigmoid)
			if d := math.Abs(float64(yS[m]) - want); d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 1e-5 {
			t.Fatalf("GEMVVec4 max_diff=%g > 1e-5", maxDiff)
		}
	})

	t.Run("FastCopyAddMulChanMulAffineReduceMeanVec4", func(t *testing.T) {
		const C, HW = 12, 1028
		const N = C * HW
		a := make([]float32, N)
		b := make([]float32, N)
		sc := make([]float32, C)
		bi := make([]float32, C)
		for i := range a {
			a[i] = float32(((i*13)%89)-44) * 0.03
			b[i] = float32(((i*7)%67)-33) * 0.02
		}
		for c := range C {
			sc[c] = 0.5 + float32(c)*0.1
			bi[c] = float32(c-6) * 0.05
		}
		aB, _ := allocHostF32(t, ctx, a)
		defer ctx.DestroyBuffer(aB)
		bB, _ := allocHostF32(t, ctx, b)
		defer ctx.DestroyBuffer(bB)
		scB, _ := allocHostF32(t, ctx, sc)
		defer ctx.DestroyBuffer(scB)
		biB, _ := allocHostF32(t, ctx, bi)
		defer ctx.DestroyBuffer(biB)
		oB, oS := allocHostF32(t, ctx, make([]float32, N))
		defer ctx.DestroyBuffer(oB)
		rB, rS := allocHostF32(t, ctx, make([]float32, C))
		defer ctx.DestroyBuffer(rB)

		// FastCopyVec4 (bit-exact)
		fpc := FastCopyPC{AddrSrc: aB.BDA, AddrDst: oB.BDA, CountU32: N}
		runKernelTest(t, ctx, BuildFastCopyVec4(), unsafe.Pointer(&fpc), uint32(unsafe.Sizeof(fpc)), (N/4+255)/256, 1, 1)
		for i := range a {
			if math.Float32bits(oS[i]) != math.Float32bits(a[i]) {
				t.Fatalf("FastCopyVec4[%d]: got=%g want=%g", i, oS[i], a[i])
			}
		}

		// AddVec4
		bpc := ContigBinPC{AddrA: aB.BDA, AddrB: bB.BDA, AddrOut: oB.BDA, N: N}
		runKernelTest(t, ctx, BuildContiguousBinOpVec4("add"), unsafe.Pointer(&bpc), uint32(unsafe.Sizeof(bpc)), (N/4+255)/256, 1, 1)
		for i := range a {
			if math.Abs(float64(oS[i]-(a[i]+b[i]))) > 1e-6 {
				t.Fatalf("AddVec4[%d]: got=%g want=%g", i, oS[i], a[i]+b[i])
			}
		}

		// MulVec4
		runKernelTest(t, ctx, BuildContiguousBinOpVec4("mul"), unsafe.Pointer(&bpc), uint32(unsafe.Sizeof(bpc)), (N/4+255)/256, 1, 1)
		for i := range a {
			if math.Abs(float64(oS[i]-(a[i]*b[i]))) > 1e-6 {
				t.Fatalf("MulVec4[%d]: got=%g want=%g", i, oS[i], a[i]*b[i])
			}
		}

		// ChannelMulVec4
		cmpc := ChannelMulPC{AddrX: aB.BDA, AddrScale: scB.BDA, AddrY: oB.BDA, C: C, HW: HW}
		runKernelTest(t, ctx, BuildChannelMulVec4(), unsafe.Pointer(&cmpc), uint32(unsafe.Sizeof(cmpc)), (HW/4+255)/256, C, 1)
		for c := range C {
			for j := range HW {
				want := a[c*HW+j] * sc[c]
				if math.Abs(float64(oS[c*HW+j]-want)) > 1e-6 {
					t.Fatalf("ChannelMulVec4[c=%d,j=%d]: got=%g want=%g", c, j, oS[c*HW+j], want)
				}
			}
		}

		// ChannelAffineVec4
		capc := ChannelAffinePC{AddrX: aB.BDA, AddrScale: scB.BDA, AddrBias: biB.BDA, AddrY: oB.BDA, C: C, HW: HW, ActMode: ActSiLU}
		runKernelTest(t, ctx, BuildChannelAffineVec4(), unsafe.Pointer(&capc), uint32(unsafe.Sizeof(capc)), (HW/4+255)/256, C, 1)
		for c := range C {
			for j := range HW {
				want := refAct(float64(a[c*HW+j]*sc[c]+bi[c]), ActSiLU)
				if math.Abs(float64(oS[c*HW+j])-want) > 1e-6 {
					t.Fatalf("ChannelAffineVec4[c=%d,j=%d]: got=%g want=%g", c, j, oS[c*HW+j], want)
				}
			}
		}

		// ReduceMeanHWVec4
		rmpc := ReduceMeanHWPC{AddrX: aB.BDA, AddrY: rB.BDA, C: C, HW: HW}
		runKernelTestSubgroup(t, ctx, BuildReduceMeanHWVec4(), unsafe.Pointer(&rmpc), uint32(unsafe.Sizeof(rmpc)), 32, C, 1, 1)
		for c := range C {
			sum := 0.0
			for j := range HW {
				sum += float64(a[c*HW+j])
			}
			want := sum / float64(HW)
			if math.Abs(float64(rS[c])-want) > 1e-5 {
				t.Fatalf("ReduceMeanHWVec4[c=%d]: got=%g want=%g", c, rS[c], want)
			}
		}
	})

	t.Run("ReduceSplitKVec4", func(t *testing.T) {
		const cout, oHW, splitK = 64, 576, 4
		part := make([]float32, splitK*cout*oHW)
		bias := make([]float32, cout)
		for i := range part {
			part[i] = float32(((i*29)%199)-99) * 0.02
		}
		for m := range bias {
			bias[m] = float32((m%17)-8) * 0.05
		}
		partB, _ := allocHostF32(t, ctx, part)
		defer ctx.DestroyBuffer(partB)
		biasB, _ := allocHostF32(t, ctx, bias)
		defer ctx.DestroyBuffer(biasB)
		yScalarB, yScalarS := allocHostF32(t, ctx, make([]float32, cout*oHW))
		defer ctx.DestroyBuffer(yScalarB)
		yV4B, yV4S := allocHostF32(t, ctx, make([]float32, cout*oHW))
		defer ctx.DestroyBuffer(yV4B)

		pcS := ReduceSplitKPC{AddrPartial: partB.BDA, AddrBias: biasB.BDA, AddrY: yScalarB.BDA, Cout: cout, OHW: oHW, SplitK: splitK, HasBias: 1, ActMode: ActSiLU}
		runKernelTest(t, ctx, BuildReduceSplitK(), unsafe.Pointer(&pcS), uint32(unsafe.Sizeof(pcS)), (cout*oHW+255)/256, 1, 1)

		pcV := pcS
		pcV.AddrY = yV4B.BDA
		runKernelTest(t, ctx, BuildReduceSplitKVec4(), unsafe.Pointer(&pcV), uint32(unsafe.Sizeof(pcV)), (cout*(oHW/4)+255)/256, 1, 1)

		maxDiff := 0.0
		for i := range yScalarS {
			d := math.Abs(float64(yV4S[i] - yScalarS[i]))
			if d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 1e-6 {
			t.Fatalf("ReduceSplitKVec4 max_diff=%g > 1e-6", maxDiff)
		}
	})

	t.Run("GEMVVec4Wave32", func(t *testing.T) {
		const M, K = 3072, 128
		a := make([]float32, M*K)
		x := make([]float32, K)
		b := make([]float32, M)
		for i := range a {
			a[i] = float32(((i*19)%83)-41) * 0.015
		}
		for i := range x {
			x[i] = float32(((i*13)%61)-30) * 0.025
		}
		for i := range b {
			b[i] = float32(i%11-5) * 0.04
		}
		aB, _ := allocHostF32(t, ctx, a)
		defer ctx.DestroyBuffer(aB)
		xB, _ := allocHostF32(t, ctx, x)
		defer ctx.DestroyBuffer(xB)
		bB, _ := allocHostF32(t, ctx, b)
		defer ctx.DestroyBuffer(bB)
		yB, yS := allocHostF32(t, ctx, make([]float32, M))
		defer ctx.DestroyBuffer(yB)

		pc := GEMVPC{AddrA: aB.BDA, AddrX: xB.BDA, AddrBias: bB.BDA, AddrY: yB.BDA, M: M, K: K, HasBias: 1, ActMode: ActSigmoid}
		runKernelTestSubgroup(t, ctx, BuildGEMVVec4Wave32(), unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 32, M, 1, 1)

		maxDiff := 0.0
		for m := range M {
			acc := float64(b[m])
			for k := range K {
				acc += float64(a[m*K+k]) * float64(x[k])
			}
			want := refAct(acc, ActSigmoid)
			if d := math.Abs(float64(yS[m]) - want); d > maxDiff {
				maxDiff = d
			}
		}
		if maxDiff > 1e-5 {
			t.Fatalf("GEMVVec4Wave32 max_diff=%g > 1e-5", maxDiff)
		}
	})

	t.Run("CoopGEMMF16SplitK_64x64", func(t *testing.T) {
		hasCoopF16 := false
		if ctx.Info.HasCoopMatrix {
			if props, err := ctx.QueryCoopMatrixProps(); err == nil {
				for _, pr := range props {
					if pr.M == 16 && pr.N == 16 && pr.K == 16 &&
						pr.AType == vk.CompFloat16 && pr.BType == vk.CompFloat16 &&
						pr.CType == vk.CompFloat32 && pr.ResultType == vk.CompFloat32 &&
						pr.Scope == vk.ScopeSubgroup {
						hasCoopF16 = true
						break
					}
				}
			}
		}
		if !hasCoopF16 {
			t.Skip("CoopF16 unavailable")
		}
		const M, N, K, splitK = 192, 144, 512, 4
		kPad := uint32((K + 31) &^ 31)
		nPad := uint32((N + 7) &^ 7)
		a := make([]float32, M*K)
		b := make([]float32, K*N)
		bias := make([]float32, M)
		for i := range a {
			a[i] = float32(((i*17+3)%37)-18) * 0.02
		}
		for i := range b {
			b[i] = float32(((i*13+7)%31)-15) * 0.02
		}
		for i := range bias {
			bias[i] = float32((i%13)-6) * 0.05
		}
		want := make([]float32, M*N)
		for m := range M {
			for n := range N {
				acc := float64(bias[m])
				for k := range K {
					acc += float64(a[m*K+k]) * float64(b[k*N+n])
				}
				want[m*N+n] = float32(refAct(acc, ActSiLU))
			}
		}
		aB, _ := allocHostF32(t, ctx, a)
		defer ctx.DestroyBuffer(aB)
		bB, _ := allocHostF32(t, ctx, b)
		defer ctx.DestroyBuffer(bB)
		a16B, _ := allocHostU32(t, ctx, make([]uint32, M*int(kPad)/2))
		defer ctx.DestroyBuffer(a16B)
		b16B, _ := allocHostU32(t, ctx, make([]uint32, int(kPad)*int(nPad)/2))
		defer ctx.DestroyBuffer(b16B)
		biB, _ := allocHostF32(t, ctx, bias)
		defer ctx.DestroyBuffer(biB)
		partB, _ := allocHostF32(t, ctx, make([]float32, splitK*M*N))
		defer ctx.DestroyBuffer(partB)
		cB, cS := allocHostF32(t, ctx, make([]float32, M*N))
		defer ctx.DestroyBuffer(cB)

		castSPV := BuildCastF32ToF16Pad()
		caPC := CastF16PadPC{AddrSrc: aB.BDA, AddrDst: a16B.BDA, Rows: M, Cols: K, RowsPad: M, ColsPad: kPad, Batch: 1}
		runKernelTest(t, ctx, castSPV, unsafe.Pointer(&caPC), uint32(unsafe.Sizeof(caPC)), (M*(kPad/2)+255)/256, 1, 1)
		cbPC := CastF16PadPC{AddrSrc: bB.BDA, AddrDst: b16B.BDA, Rows: K, Cols: N, RowsPad: kPad, ColsPad: nPad, Batch: 1}
		runKernelTest(t, ctx, castSPV, unsafe.Pointer(&cbPC), uint32(unsafe.Sizeof(cbPC)), (kPad*(nPad/2)+255)/256, 1, 1)

		gPC := CoopGEMMF16PC{
			AddrA: a16B.BDA, AddrB: b16B.BDA, AddrBias: biB.BDA, AddrC: partB.BDA,
			M: M, N: N, KPad: kPad, NPad: nPad,
			StrideA: M * kPad, StrideB: kPad * nPad, StrideC: M * N,
			BiasMode: 1, ActMode: ActSiLU, SplitK: splitK,
		}
		runKernelTestSubgroup(t, ctx, BuildCoopGEMMF16xF16SplitK_64x64(), unsafe.Pointer(&gPC), uint32(unsafe.Sizeof(gPC)), 32, (N+63)/64, (M+63)/64, splitK)

		rPC := ReduceSplitKPC{AddrPartial: partB.BDA, AddrBias: biB.BDA, AddrY: cB.BDA, Cout: M, OHW: N, SplitK: splitK, HasBias: 1, ActMode: ActSiLU}
		runKernelTest(t, ctx, BuildReduceSplitK(), unsafe.Pointer(&rPC), uint32(unsafe.Sizeof(rPC)), (M*N+255)/256, 1, 1)
		assertClose(t, "coop_gemm_f16_sk_64", cS, want, 2e-2)
	})

	t.Run("CoopGEMMF16_128x64", func(t *testing.T) {
		hasCoopF16 := false
		if ctx.Info.HasCoopMatrix {
			if props, err := ctx.QueryCoopMatrixProps(); err == nil {
				for _, pr := range props {
					if pr.M == 16 && pr.N == 16 && pr.K == 16 &&
						pr.AType == vk.CompFloat16 && pr.BType == vk.CompFloat16 &&
						pr.CType == vk.CompFloat32 && pr.ResultType == vk.CompFloat32 &&
						pr.Scope == vk.ScopeSubgroup {
						hasCoopF16 = true
						break
					}
				}
			}
		}
		if !hasCoopF16 {
			t.Skip("CoopF16 unavailable")
		}
		castSPV := BuildCastF32ToF16Pad()
		spv := BuildCoopGEMMF16xF16_128x64()
		for _, tc := range []struct {
			name              string
			M, N, K           uint32
			biasMode, actMode uint32
		}{
			{"256x576x128_biasM_silu", 256, 576, 128, 1, ActSiLU},
			{"133x193x77_biasN_gelu", 133, 193, 77, 2, ActGELU},
		} {
			func() {
				kPad := (tc.K + 31) &^ 31
				nPad := (tc.N + 7) &^ 7
				a := make([]float32, tc.M*tc.K)
				b := make([]float32, tc.K*tc.N)
				bias := make([]float32, max(int(tc.M), int(tc.N)))
				for i := range a {
					a[i] = float32(((i*17+3)%41)-20) * 0.03
				}
				for i := range b {
					b[i] = float32(((i*13+7)%37)-18) * 0.03
				}
				for i := range bias {
					bias[i] = float32((i%19)-9) * 0.04
				}
				want := make([]float32, tc.M*tc.N)
				for m := uint32(0); m < tc.M; m++ {
					for n := uint32(0); n < tc.N; n++ {
						acc := 0.0
						for k := uint32(0); k < tc.K; k++ {
							acc += float64(a[m*tc.K+k]) * float64(b[k*tc.N+n])
						}
						switch tc.biasMode {
						case 1:
							acc += float64(bias[m])
						case 2:
							acc += float64(bias[n])
						}
						want[m*tc.N+n] = float32(refAct(acc, tc.actMode))
					}
				}
				aB, _ := allocHostF32(t, ctx, a)
				defer ctx.DestroyBuffer(aB)
				bB, _ := allocHostF32(t, ctx, b)
				defer ctx.DestroyBuffer(bB)
				a16B, _ := allocHostU32(t, ctx, make([]uint32, tc.M*kPad/2))
				defer ctx.DestroyBuffer(a16B)
				b16B, _ := allocHostU32(t, ctx, make([]uint32, kPad*nPad/2))
				defer ctx.DestroyBuffer(b16B)
				biB, _ := allocHostF32(t, ctx, bias)
				defer ctx.DestroyBuffer(biB)
				cB, cS := allocHostF32(t, ctx, make([]float32, tc.M*tc.N))
				defer ctx.DestroyBuffer(cB)

				caPC := CastF16PadPC{AddrSrc: aB.BDA, AddrDst: a16B.BDA, Rows: tc.M, Cols: tc.K, RowsPad: tc.M, ColsPad: kPad, Batch: 1}
				runKernelTest(t, ctx, castSPV, unsafe.Pointer(&caPC), uint32(unsafe.Sizeof(caPC)), (tc.M*(kPad/2)+255)/256, 1, 1)
				cbPC := CastF16PadPC{AddrSrc: bB.BDA, AddrDst: b16B.BDA, Rows: tc.K, Cols: tc.N, RowsPad: kPad, ColsPad: nPad, Batch: 1}
				runKernelTest(t, ctx, castSPV, unsafe.Pointer(&cbPC), uint32(unsafe.Sizeof(cbPC)), (kPad*(nPad/2)+255)/256, 1, 1)

				pc := CoopGEMMF16PC{
					AddrA: a16B.BDA, AddrB: b16B.BDA, AddrBias: biB.BDA, AddrC: cB.BDA,
					M: tc.M, N: tc.N, KPad: kPad, NPad: nPad,
					StrideA: tc.M * kPad, StrideB: kPad * nPad, StrideC: tc.M * tc.N,
					BiasMode: tc.biasMode, ActMode: tc.actMode,
				}
				runKernelTestSubgroup(t, ctx, spv, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 32, (tc.N+63)/64, (tc.M+127)/128, 1)
				assertClose(t, tc.name, cS, want, 2e-2)
			}()
		}
	})
}
