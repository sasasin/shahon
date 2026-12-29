package spirv

import (
	"math"
	"testing"
	"unsafe"

	"github.com/sasasin/ftcn-ocr/internal/vk"
)

func runKernelTest(t *testing.T, ctx *vk.Context, spv []uint32, pc unsafe.Pointer, pcSize uint32, gx, gy, gz uint32) {
	t.Helper()
	pipe, err := ctx.CreateComputePipeline(spv, pcSize, 0)
	if err != nil {
		t.Fatalf("CreateComputePipeline: %v", err)
	}
	defer ctx.DestroyComputePipeline(pipe)

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatalf("CreateCommandPool: %v", err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatalf("AllocCommandBuffer: %v", err)
	}
	if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
		t.Fatalf("BeginCmd: %v", err)
	}
	ctx.CmdBindDispatch(cb, pipe, pc, pcSize, gx, gy, gz)
	if err := ctx.EndCmd(cb); err != nil {
		t.Fatalf("EndCmd: %v", err)
	}
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatalf("SubmitAndWait: %v", err)
	}
}

func allocHostF32(t *testing.T, ctx *vk.Context, vals []float32) (*vk.Buffer, []float32) {
	t.Helper()
	sz := uint64(max(len(vals), 1) * 4)
	b, err := ctx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		t.Fatalf("CreateBuffer: %v", err)
	}
	p, err := ctx.MapBuffer(b)
	if err != nil {
		t.Fatalf("MapBuffer: %v", err)
	}
	sl := unsafe.Slice((*float32)(p), len(vals))
	copy(sl, vals)
	return b, sl
}

func allocHostU32(t *testing.T, ctx *vk.Context, vals []uint32) (*vk.Buffer, []uint32) {
	t.Helper()
	sz := uint64(max(len(vals), 1) * 4)
	b, err := ctx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		t.Fatalf("CreateBuffer: %v", err)
	}
	p, err := ctx.MapBuffer(b)
	if err != nil {
		t.Fatalf("MapBuffer: %v", err)
	}
	sl := unsafe.Slice((*uint32)(p), len(vals))
	copy(sl, vals)
	return b, sl
}

func allocHostI64(t *testing.T, ctx *vk.Context, vals []int64) (*vk.Buffer, []int64) {
	t.Helper()
	sz := uint64(max(len(vals), 1) * 8)
	b, err := ctx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		t.Fatalf("CreateBuffer: %v", err)
	}
	p, err := ctx.MapBuffer(b)
	if err != nil {
		t.Fatalf("MapBuffer: %v", err)
	}
	sl := unsafe.Slice((*int64)(p), len(vals))
	copy(sl, vals)
	return b, sl
}

func assertClose(t *testing.T, label string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len %d != %d", label, len(got), len(want))
	}
	maxDiff := 0.0
	for i := range want {
		if math.IsInf(float64(want[i]), 0) {
			if got[i] != want[i] {
				t.Fatalf("%s[%d]: got %g, want %g", label, i, got[i], want[i])
			}
			continue
		}
		d := math.Abs(float64(got[i] - want[i]))
		if math.IsNaN(d) || d > maxDiff {
			maxDiff = d
		}
		if math.IsNaN(d) || d > tol {
			t.Fatalf("%s[%d]: got %g, want %g (diff=%g > %g)", label, i, got[i], want[i], d, tol)
		}
	}
	t.Logf("%s OK (max_diff=%.3g)", label, maxDiff)
}

func TestONNXKernelsGPU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short mode")
	}
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()

	t.Run("UnaryErfSigmoidExp", func(t *testing.T) {
		xs := []float32{-5, -2, -1, -0.5, 0, 0.5, 1, 2, 5}
		inB, _ := allocHostF32(t, ctx, xs)
		defer ctx.DestroyBuffer(inB)
		outB, outS := allocHostF32(t, ctx, make([]float32, len(xs)))
		defer ctx.DestroyBuffer(outB)
		pc := UnaryPC{AddrIn: inB.BDA, AddrOut: outB.BDA, N: uint32(len(xs))}

		for _, op := range []string{"sigmoid", "exp", "erf"} {
			runKernelTest(t, ctx, BuildUnaryOp(op), unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 1, 1, 1)
			want := make([]float32, len(xs))
			for i, x := range xs {
				switch op {
				case "sigmoid":
					want[i] = float32(1.0 / (1.0 + math.Exp(-float64(x))))
				case "exp":
					want[i] = float32(math.Exp(float64(x)))
				case "erf":
					want[i] = float32(math.Erf(float64(x)))
				}
			}
			assertClose(t, op, outS, want, 1e-5)
		}
	})

	t.Run("BroadcastAddAndLessWhere", func(t *testing.T) {
		a := []float32{1, 2, 3, 4, 5, 6}
		b := []float32{10, 20}
		aB, _ := allocHostF32(t, ctx, a)
		defer ctx.DestroyBuffer(aB)
		bB, _ := allocHostF32(t, ctx, b)
		defer ctx.DestroyBuffer(bB)
		oB, oS := allocHostF32(t, ctx, make([]float32, 6))
		defer ctx.DestroyBuffer(oB)
		// shape [1, 2, 1, 3] + [1, 2, 1, 1]
		pc := BroadcastBinPC{
			AddrA: aB.BDA, AddrB: bB.BDA, AddrOut: oB.BDA, Total: 6,
			D:  [4]uint32{1, 2, 1, 3},
			SA: [4]uint32{6, 3, 3, 1},
			SB: [4]uint32{2, 1, 1, 0},
		}
		runKernelTest(t, ctx, BuildBroadcastBinOp("add"), unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 1, 1, 1)
		assertClose(t, "bcast_add", oS, []float32{11, 12, 13, 24, 25, 26}, 1e-6)

		cB, cS := allocHostU32(t, ctx, make([]uint32, 6))
		defer ctx.DestroyBuffer(cB)
		pcLess := pc
		pcLess.AddrOut = cB.BDA
		// compare a < 3.5 using broadcast scalar
		thB, _ := allocHostF32(t, ctx, []float32{3.5})
		defer ctx.DestroyBuffer(thB)
		pcLess.AddrB = thB.BDA
		pcLess.SB = [4]uint32{0, 0, 0, 0}
		runKernelTest(t, ctx, BuildBroadcastBinOp("less"), unsafe.Pointer(&pcLess), uint32(unsafe.Sizeof(pcLess)), 1, 1, 1)
		wantC := []uint32{1, 1, 1, 0, 0, 0}
		for i := range wantC {
			if cS[i] != wantC[i] {
				t.Fatalf("less[%d]: got %d, want %d", i, cS[i], wantC[i])
			}
		}

		// Where(cond, -inf, a)
		negInfB, _ := allocHostF32(t, ctx, []float32{float32(math.Inf(-1))})
		defer ctx.DestroyBuffer(negInfB)
		wPC := WherePC{
			AddrCond: cB.BDA, AddrX: negInfB.BDA, AddrY: aB.BDA, AddrOut: oB.BDA, Total: 6,
			D:  [4]uint32{1, 2, 1, 3},
			SC: [4]uint32{6, 3, 3, 1},
			SX: [4]uint32{0, 0, 0, 0},
			SY: [4]uint32{6, 3, 3, 1},
		}
		runKernelTest(t, ctx, BuildWhereF32(), unsafe.Pointer(&wPC), uint32(unsafe.Sizeof(wPC)), 1, 1, 1)
		inf := float32(math.Inf(-1))
		assertClose(t, "where", oS, []float32{inf, inf, inf, 4, 5, 6}, 1e-6)
	})

	t.Run("BatchedGEMM", func(t *testing.T) {
		const batch, M, K, N = 2, 19, 37, 23
		a := make([]float32, batch*M*K)
		b := make([]float32, batch*K*N)
		bias := make([]float32, M)
		for i := range a {
			a[i] = float32((i%13)-6) * 0.1
		}
		for i := range b {
			b[i] = float32((i%11)-5) * 0.1
		}
		for i := range bias {
			bias[i] = float32(i) * 0.05
		}
		want := make([]float32, batch*M*N)
		for ba := 0; ba < batch; ba++ {
			for m := 0; m < M; m++ {
				for n := 0; n < N; n++ {
					sum := bias[m]
					for k := 0; k < K; k++ {
						sum += a[ba*M*K+m*K+k] * b[ba*K*N+k*N+n]
					}
					want[ba*M*N+m*N+n] = sum
				}
			}
		}
		aB, _ := allocHostF32(t, ctx, a)
		defer ctx.DestroyBuffer(aB)
		bB, _ := allocHostF32(t, ctx, b)
		defer ctx.DestroyBuffer(bB)
		biB, _ := allocHostF32(t, ctx, bias)
		defer ctx.DestroyBuffer(biB)
		cB, cS := allocHostF32(t, ctx, make([]float32, len(want)))
		defer ctx.DestroyBuffer(cB)
		pc := BatchedGEMMPC{
			AddrA: aB.BDA, AddrB: bB.BDA, AddrBias: biB.BDA, AddrC: cB.BDA,
			M: M, N: N, K: K, StrideA: M * K, StrideB: K * N, StrideC: M * N, BiasMode: 1,
		}
		runKernelTest(t, ctx, BuildBatchedGEMM(), unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+15)/16, (M+15)/16, batch)
		assertClose(t, "batched_gemm", cS, want, 1e-5)
	})

	t.Run("Im2ColAndDepthwiseConv3x3", func(t *testing.T) {
		const C, iH, iW = 3, 5, 5
		const stride, pad = 2, 1
		const oH, oW = (iH+2*pad-3)/stride + 1, (iW+2*pad-3)/stride + 1
		x := make([]float32, C*iH*iW)
		for i := range x {
			x[i] = float32(i + 1)
		}
		w := make([]float32, C*9)
		for i := range w {
			w[i] = float32((i%5)-2) * 0.25
		}
		bias := []float32{0.5, -1.0, 2.0}
		xB, _ := allocHostF32(t, ctx, x)
		defer ctx.DestroyBuffer(xB)
		wB, _ := allocHostF32(t, ctx, w)
		defer ctx.DestroyBuffer(wB)
		bB, _ := allocHostF32(t, ctx, bias)
		defer ctx.DestroyBuffer(bB)
		yB, yS := allocHostF32(t, ctx, make([]float32, C*oH*oW))
		defer ctx.DestroyBuffer(yB)

		dwPC := DepthwiseConv3x3PC{
			AddrX: xB.BDA, AddrW: wB.BDA, AddrBias: bB.BDA, AddrY: yB.BDA,
			C: C, IH: iH, IW: iW, OH: oH, OW: oW, Stride: stride, Pad: pad, HasBias: 1,
		}
		runKernelTest(t, ctx, BuildDepthwiseConv3x3(), unsafe.Pointer(&dwPC), uint32(unsafe.Sizeof(dwPC)), (C*oH*oW+255)/256, 1, 1)
		want := make([]float32, C*oH*oW)
		for c := 0; c < C; c++ {
			for oh := 0; oh < oH; oh++ {
				for ow := 0; ow < oW; ow++ {
					s := bias[c]
					for kh := 0; kh < 3; kh++ {
						for kw := 0; kw < 3; kw++ {
							ih := oh*stride + kh - pad
							iw := ow*stride + kw - pad
							if ih >= 0 && ih < iH && iw >= 0 && iw < iW {
								s += x[(c*iH+ih)*iW+iw] * w[c*9+kh*3+kw]
							}
						}
					}
					want[(c*oH+oh)*oW+ow] = s
				}
			}
		}
		assertClose(t, "dw_conv3x3", yS, want, 1e-5)

		colB, colS := allocHostF32(t, ctx, make([]float32, C*9*oH*oW))
		defer ctx.DestroyBuffer(colB)
		colPC := Im2Col3x3PC{AddrX: xB.BDA, AddrCol: colB.BDA, Cin: C, IH: iH, IW: iW, OH: oH, OW: oW, Stride: stride, Pad: pad}
		runKernelTest(t, ctx, BuildIm2Col3x3(), unsafe.Pointer(&colPC), uint32(unsafe.Sizeof(colPC)), (C*9*oH*oW+255)/256, 1, 1)
		wantCol := make([]float32, C*9*oH*oW)
		for c := 0; c < C; c++ {
			for kh := 0; kh < 3; kh++ {
				for kw := 0; kw < 3; kw++ {
					row := c*9 + kh*3 + kw
					for oh := 0; oh < oH; oh++ {
						for ow := 0; ow < oW; ow++ {
							ih := oh*stride + kh - pad
							iw := ow*stride + kw - pad
							if ih >= 0 && ih < iH && iw >= 0 && iw < iW {
								wantCol[row*oH*oW+oh*oW+ow] = x[(c*iH+ih)*iW+iw]
							}
						}
					}
				}
			}
		}
		assertClose(t, "im2col3x3", colS, wantCol, 1e-6)
	})

	t.Run("LayerNormAndSoftmax", func(t *testing.T) {
		const rows, D = 3, 100
		x := make([]float32, rows*D)
		g := make([]float32, D)
		b := make([]float32, D)
		for i := range x {
			x[i] = float32((i%17)-8) * 0.2
		}
		for i := range g {
			g[i] = 1.0 + float32(i)*0.01
			b[i] = -0.1 + float32(i)*0.002
		}
		xB, _ := allocHostF32(t, ctx, x)
		defer ctx.DestroyBuffer(xB)
		gB, _ := allocHostF32(t, ctx, g)
		defer ctx.DestroyBuffer(gB)
		bB, _ := allocHostF32(t, ctx, b)
		defer ctx.DestroyBuffer(bB)
		yB, yS := allocHostF32(t, ctx, make([]float32, rows*D))
		defer ctx.DestroyBuffer(yB)

		const eps = float32(1e-5)
		lnPC := LayerNormPC{AddrX: xB.BDA, AddrGamma: gB.BDA, AddrBeta: bB.BDA, AddrY: yB.BDA, Rows: rows, D: D, Eps: eps}
		runKernelTest(t, ctx, BuildLayerNorm(), unsafe.Pointer(&lnPC), uint32(unsafe.Sizeof(lnPC)), rows, 1, 1)
		wantLN := make([]float32, rows*D)
		for r := 0; r < rows; r++ {
			mean := 0.0
			for d := 0; d < D; d++ {
				mean += float64(x[r*D+d])
			}
			mean /= D
			v := 0.0
			for d := 0; d < D; d++ {
				diff := float64(x[r*D+d]) - mean
				v += diff * diff
			}
			inv := 1.0 / math.Sqrt(v/D+float64(eps))
			for d := 0; d < D; d++ {
				wantLN[r*D+d] = float32((float64(x[r*D+d])-mean)*inv*float64(g[d]) + float64(b[d]))
			}
		}
		assertClose(t, "layernorm", yS, wantLN, 1e-5)

		// Put all -inf in last row to test softmax zero-guard.
		for d := 0; d < D; d++ {
			x[2*D+d] = float32(math.Inf(-1))
		}
		x2B, _ := allocHostF32(t, ctx, x)
		defer ctx.DestroyBuffer(x2B)
		smPC := SoftmaxPC{AddrX: x2B.BDA, AddrY: yB.BDA, Rows: rows, D: D}
		runKernelTest(t, ctx, BuildSoftmaxLastAxis(), unsafe.Pointer(&smPC), uint32(unsafe.Sizeof(smPC)), rows, 1, 1)
		wantSM := make([]float32, rows*D)
		for r := 0; r < 2; r++ {
			mx := math.Inf(-1)
			for d := 0; d < D; d++ {
				mx = math.Max(mx, float64(x[r*D+d]))
			}
			s := 0.0
			for d := 0; d < D; d++ {
				s += math.Exp(float64(x[r*D+d]) - mx)
			}
			for d := 0; d < D; d++ {
				wantSM[r*D+d] = float32(math.Exp(float64(x[r*D+d])-mx) / s)
			}
		}
		assertClose(t, "softmax", yS, wantSM, 1e-5)
	})

	t.Run("ModI64AndGather", func(t *testing.T) {
		vals := []int64{0, 1, 1091, 1092, -1, -1092, 0x3FFFF}
		inB, _ := allocHostI64(t, ctx, vals)
		defer ctx.DestroyBuffer(inB)
		outB, outS := allocHostI64(t, ctx, make([]int64, len(vals)))
		defer ctx.DestroyBuffer(outB)
		pc := ModI64PC{AddrIn: inB.BDA, AddrOut: outB.BDA, N: uint32(len(vals)), ModVal: 1091}
		runKernelTest(t, ctx, BuildModI64(), unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 1, 1, 1)
		for i, x := range vals {
			want := x % 1091
			if want < 0 {
				want += 1091
			}
			if outS[i] != want {
				t.Fatalf("mod[%d] (%d %% 1091): got %d, want %d", i, x, outS[i], want)
			}
		}

		// GatherAxis0I64
		tbl := []float32{10, 11, 20, 21, 30, 31}
		idx := []int64{2, 0, -1}
		tblB, _ := allocHostF32(t, ctx, tbl)
		defer ctx.DestroyBuffer(tblB)
		idxB, _ := allocHostI64(t, ctx, idx)
		defer ctx.DestroyBuffer(idxB)
		gOutB, gOutS := allocHostF32(t, ctx, make([]float32, 6))
		defer ctx.DestroyBuffer(gOutB)
		gPC := GatherAxis0I64PC{AddrTable: tblB.BDA, AddrIndices: idxB.BDA, AddrOut: gOutB.BDA, N: 3, D: 2, M: 3}
		runKernelTest(t, ctx, BuildGatherAxis0I64(), unsafe.Pointer(&gPC), uint32(unsafe.Sizeof(gPC)), 1, 1, 1)
		assertClose(t, "gather_axis0", gOutS, []float32{30, 31, 10, 11, 30, 31}, 1e-6)
	})

	t.Run("ResizePadMaxPoolReduceMeanTranspose", func(t *testing.T) {
		// Resize [1, 1, 2, 2] -> [1, 1, 3, 3] align_corners
		rIn := []float32{0, 2, 4, 6}
		rInB, _ := allocHostF32(t, ctx, rIn)
		defer ctx.DestroyBuffer(rInB)
		rOutB, rOutS := allocHostF32(t, ctx, make([]float32, 9))
		defer ctx.DestroyBuffer(rOutB)
		rPC := ResizePC{AddrX: rInB.BDA, AddrY: rOutB.BDA, C: 1, IH: 2, IW: 2, OH: 3, OW: 3}
		runKernelTest(t, ctx, BuildResizeBilinearAlignCorners(), unsafe.Pointer(&rPC), uint32(unsafe.Sizeof(rPC)), 1, 1, 1)
		assertClose(t, "resize", rOutS, []float32{0, 1, 2, 2, 3, 4, 4, 5, 6}, 1e-5)

		// Pad [1,1,2,2] with -inf -> [1,1,4,4]
		pOutB, pOutS := allocHostF32(t, ctx, make([]float32, 16))
		defer ctx.DestroyBuffer(pOutB)
		inf := float32(math.Inf(-1))
		pPC := Pad2DPC{AddrX: rInB.BDA, AddrY: pOutB.BDA, C: 1, IH: 2, IW: 2, OH: 4, OW: 4, PT: 1, PL: 1, PadVal: inf}
		runKernelTest(t, ctx, BuildPad2DConstant(), unsafe.Pointer(&pPC), uint32(unsafe.Sizeof(pPC)), 1, 1, 1)
		// MaxPool3x3 over padded [1,1,4,4] -> [1,1,2,2]
		mOutB, mOutS := allocHostF32(t, ctx, make([]float32, 4))
		defer ctx.DestroyBuffer(mOutB)
		mPC := MaxPool3x3PC{AddrX: pOutB.BDA, AddrY: mOutB.BDA, C: 1, IH: 4, IW: 4, OH: 2, OW: 2}
		runKernelTest(t, ctx, BuildMaxPool3x3(), unsafe.Pointer(&mPC), uint32(unsafe.Sizeof(mPC)), 1, 1, 1)
		assertClose(t, "maxpool3x3", mOutS, []float32{6, 6, 6, 6}, 1e-6)
		_ = pOutS

		// ReduceMeanHW [1, 2, 2, 2] -> [1, 2]
		rmIn := []float32{1, 2, 3, 4, 10, 20, 30, 40}
		rmInB, _ := allocHostF32(t, ctx, rmIn)
		defer ctx.DestroyBuffer(rmInB)
		rmOutB, rmOutS := allocHostF32(t, ctx, make([]float32, 2))
		defer ctx.DestroyBuffer(rmOutB)
		rmPC := ReduceMeanHWPC{AddrX: rmInB.BDA, AddrY: rmOutB.BDA, C: 2, HW: 4}
		runKernelTest(t, ctx, BuildReduceMeanHW(), unsafe.Pointer(&rmPC), uint32(unsafe.Sizeof(rmPC)), 2, 1, 1)
		assertClose(t, "reduce_mean_hw", rmOutS, []float32{2.5, 25}, 1e-6)

		// Transpose [1, 2, 2, 2] perm (0, 2, 1, 3)
		tOutB, tOutS := allocHostF32(t, ctx, make([]float32, 8))
		defer ctx.DestroyBuffer(tOutB)
		tPC := Transpose4DPC{AddrIn: rmInB.BDA, AddrOut: tOutB.BDA, Total: 8, OD: [4]uint32{1, 2, 2, 2}, IS: [4]uint32{8, 2, 4, 1}}
		runKernelTest(t, ctx, BuildTranspose4D(), unsafe.Pointer(&tPC), uint32(unsafe.Sizeof(tPC)), 1, 1, 1)
		assertClose(t, "transpose4d", tOutS, []float32{1, 2, 10, 20, 3, 4, 30, 40}, 1e-6)
	})
}
