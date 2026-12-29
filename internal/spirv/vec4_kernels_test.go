package spirv

import (
	"math"
	"testing"
	"unsafe"

	"github.com/sasasin/ftcn-ocr/internal/vk"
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
		const batch, rows, cols, rowsPad, colsPad = 2, 13, 28, 16, 32
		src := make([]float32, batch*rows*cols)
		for i := range src {
			src[i] = float32(((i*31)%201)-100) * 0.05
		}
		srcB, _ := allocHostF32(t, ctx, src)
		defer ctx.DestroyBuffer(srcB)
		dstScalarB, dstScalarU := allocHostU32(t, ctx, make([]uint32, batch*rowsPad*colsPad/2))
		defer ctx.DestroyBuffer(dstScalarB)
		dstV4B, dstV4U := allocHostU32(t, ctx, make([]uint32, batch*rowsPad*colsPad/2))
		defer ctx.DestroyBuffer(dstV4B)

		pcS := CastF16PadPC{AddrSrc: srcB.BDA, AddrDst: dstScalarB.BDA, Rows: rows, Cols: cols, RowsPad: rowsPad, ColsPad: colsPad, Batch: batch}
		runKernelTest(t, ctx, BuildCastF32ToF16Pad(), unsafe.Pointer(&pcS), uint32(unsafe.Sizeof(pcS)), (rowsPad*(colsPad/2)+255)/256, batch, 1)

		pcV := CastF16PadPC{AddrSrc: srcB.BDA, AddrDst: dstV4B.BDA, Rows: rows, Cols: cols, RowsPad: rowsPad, ColsPad: colsPad, Batch: batch}
		runKernelTest(t, ctx, BuildCastF32ToF16PadVec4(), unsafe.Pointer(&pcV), uint32(unsafe.Sizeof(pcV)), (colsPad/4+255)/256, rowsPad, batch)

		for i := range dstScalarU {
			if dstV4U[i] != dstScalarU[i] {
				t.Fatalf("word[%d]: got=0x%08x want=0x%08x", i, dstV4U[i], dstScalarU[i])
			}
		}
	})

	t.Run("DepthwiseConv3x3Tile24", func(t *testing.T) {
		for _, hw := range []int{24, 48, 53} {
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
		for m := 0; m < M; m++ {
			acc := float64(b[m])
			for k := 0; k < K; k++ {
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
		for c := 0; c < C; c++ {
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
		for c := 0; c < C; c++ {
			for j := 0; j < HW; j++ {
				want := a[c*HW+j] * sc[c]
				if math.Abs(float64(oS[c*HW+j]-want)) > 1e-6 {
					t.Fatalf("ChannelMulVec4[c=%d,j=%d]: got=%g want=%g", c, j, oS[c*HW+j], want)
				}
			}
		}

		// ChannelAffineVec4
		capc := ChannelAffinePC{AddrX: aB.BDA, AddrScale: scB.BDA, AddrBias: biB.BDA, AddrY: oB.BDA, C: C, HW: HW, ActMode: ActSiLU}
		runKernelTest(t, ctx, BuildChannelAffineVec4(), unsafe.Pointer(&capc), uint32(unsafe.Sizeof(capc)), (HW/4+255)/256, C, 1)
		for c := 0; c < C; c++ {
			for j := 0; j < HW; j++ {
				want := refAct(float64(a[c*HW+j]*sc[c]+bi[c]), ActSiLU)
				if math.Abs(float64(oS[c*HW+j])-want) > 1e-6 {
					t.Fatalf("ChannelAffineVec4[c=%d,j=%d]: got=%g want=%g", c, j, oS[c*HW+j], want)
				}
			}
		}

		// ReduceMeanHWVec4
		rmpc := ReduceMeanHWPC{AddrX: aB.BDA, AddrY: rB.BDA, C: C, HW: HW}
		runKernelTestSubgroup(t, ctx, BuildReduceMeanHWVec4(), unsafe.Pointer(&rmpc), uint32(unsafe.Sizeof(rmpc)), 32, C, 1, 1)
		for c := 0; c < C; c++ {
			sum := 0.0
			for j := 0; j < HW; j++ {
				sum += float64(a[c*HW+j])
			}
			want := sum / float64(HW)
			if math.Abs(float64(rS[c])-want) > 1e-5 {
				t.Fatalf("ReduceMeanHWVec4[c=%d]: got=%g want=%g", c, rS[c], want)
			}
		}
	})
}
