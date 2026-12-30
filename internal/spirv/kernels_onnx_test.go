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

func runKernelTestSubgroup(t *testing.T, ctx *vk.Context, spv []uint32, pc unsafe.Pointer, pcSize uint32, reqSG, gx, gy, gz uint32) {
	t.Helper()
	pipe, err := ctx.CreateComputePipeline(spv, pcSize, reqSG)
	if err != nil {
		t.Fatalf("CreateComputePipeline(sg=%d): %v", reqSG, err)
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

func refAct(x float64, mode uint32) float64 {
	switch mode {
	case ActSiLU:
		return x / (1.0 + math.Exp(-x))
	case ActGELU:
		return 0.5 * x * (1.0 + math.Erf(x*0.7071067811865475))
	case ActSigmoid:
		return 1.0 / (1.0 + math.Exp(-x))
	default:
		return x
	}
}

func TestCoopGEMMAndGEMVGPU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU CoopMat GEMM/GEMV test in -short mode")
	}
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()

	hasCoopF16 := false
	if ctx.Info.HasCoopMatrix {
		props, err := ctx.QueryCoopMatrixProps()
		if err == nil {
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

	if hasCoopF16 {
		spv64 := BuildCoopGEMMF16xF16_64x64()
		spv128 := BuildCoopGEMMF16xF16_128x128()
		castSPV := BuildCastF32ToF16Pad()
		im2colSPV := BuildIm2Col3x3F16()
		rowSPV := BuildRowGEMVF16()

		cases := []struct {
			name       string
			B, M, N, K uint32
			biasMode   uint32
			actMode    uint32
			use128     bool
			tol        float64
		}{
			{"64_1x37x64_biasM", 1, 1, 37, 64, 1, 0, false, 1e-2},
			{"64_17x33x45_biasN_silu", 1, 17, 33, 45, 2, 1, false, 1e-2},
			{"64_100x128x106_biasN_gelu", 1, 100, 128, 106, 2, 2, false, 1e-2},
			{"64_B4_35x29x31_nobias", 4, 35, 29, 31, 0, 0, false, 1e-2},
			{"128_192x256x128_biasM_silu", 1, 192, 256, 128, 1, 1, true, 2e-2},
			{"128_133x193x77_biasN_gelu", 1, 133, 193, 77, 2, 2, true, 2e-2},
		}
		for _, tc := range cases {
			t.Run("CoopF16/"+tc.name, func(t *testing.T) {
				kPad := (tc.K + 31) &^ 31
				nPad := (tc.N + 7) &^ 7
				szA := tc.B * tc.M * tc.K
				szB := tc.B * tc.K * tc.N
				szC := tc.B * tc.M * tc.N
				a := make([]float32, szA)
				b := make([]float32, szB)
				bias := make([]float32, max(int(tc.M), int(tc.N)))
				for i := range a {
					a[i] = float32(((i*17+3)%41)-20) * 0.04
				}
				for i := range b {
					b[i] = float32(((i*13+7)%37)-18) * 0.04
				}
				for i := range bias {
					bias[i] = float32((i%19)-9) * 0.05
				}
				want := make([]float32, szC)
				for bi := uint32(0); bi < tc.B; bi++ {
					for m := uint32(0); m < tc.M; m++ {
						for n := uint32(0); n < tc.N; n++ {
							acc := 0.0
							for k := uint32(0); k < tc.K; k++ {
								acc += float64(a[bi*tc.M*tc.K+m*tc.K+k]) * float64(b[bi*tc.K*tc.N+k*tc.N+n])
							}
							if tc.biasMode == 1 {
								acc += float64(bias[m])
							} else if tc.biasMode == 2 {
								acc += float64(bias[n])
							}
							want[bi*tc.M*tc.N+m*tc.N+n] = float32(refAct(acc, tc.actMode))
						}
					}
				}
				aBuf, _ := allocHostF32(t, ctx, a)
				defer ctx.DestroyBuffer(aBuf)
				bBuf, _ := allocHostF32(t, ctx, b)
				defer ctx.DestroyBuffer(bBuf)
				a16Buf, _ := allocHostU32(t, ctx, make([]uint32, tc.B*tc.M*(kPad/2)))
				defer ctx.DestroyBuffer(a16Buf)
				b16Buf, _ := allocHostU32(t, ctx, make([]uint32, tc.B*kPad*(nPad/2)))
				defer ctx.DestroyBuffer(b16Buf)
				biBuf, _ := allocHostF32(t, ctx, bias)
				defer ctx.DestroyBuffer(biBuf)
				cBuf, cSl := allocHostF32(t, ctx, make([]float32, szC))
				defer ctx.DestroyBuffer(cBuf)

				caPC := CastF16PadPC{AddrSrc: aBuf.BDA, AddrDst: a16Buf.BDA, Rows: tc.M, Cols: tc.K, RowsPad: tc.M, ColsPad: kPad, Batch: tc.B}
				runKernelTest(t, ctx, castSPV, unsafe.Pointer(&caPC), uint32(unsafe.Sizeof(caPC)), (tc.M*(kPad/2)+255)/256, tc.B, 1)
				cbPC := CastF16PadPC{AddrSrc: bBuf.BDA, AddrDst: b16Buf.BDA, Rows: tc.K, Cols: tc.N, RowsPad: kPad, ColsPad: nPad, Batch: tc.B}
				runKernelTest(t, ctx, castSPV, unsafe.Pointer(&cbPC), uint32(unsafe.Sizeof(cbPC)), (kPad*(nPad/2)+255)/256, tc.B, 1)

				pc := CoopGEMMF16PC{
					AddrA: a16Buf.BDA, AddrB: b16Buf.BDA, AddrBias: biBuf.BDA, AddrC: cBuf.BDA,
					M: tc.M, N: tc.N, KPad: kPad, NPad: nPad,
					StrideA: tc.M * kPad, StrideB: kPad * nPad, StrideC: tc.M * tc.N,
					BiasMode: tc.biasMode, ActMode: tc.actMode,
				}
				if tc.use128 {
					runKernelTestSubgroup(t, ctx, spv128, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 32,
						(tc.N+127)/128, (tc.M+127)/128, tc.B)
				} else {
					runKernelTestSubgroup(t, ctx, spv64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 32,
						(tc.N+63)/64, (tc.M+63)/64, tc.B)
				}
				assertClose(t, tc.name, cSl, want, tc.tol)
			})
		}

		// Test Im2Col3x3F16 + RowGEMVF16 end-to-end against CPU 3x3 conv reference.
		t.Run("Im2Col3x3F16_RowGEMVF16", func(t *testing.T) {
			const cin, ih, iw, oh, ow, pad, stride = 4, 5, 5, 5, 5, 1, 1
			kReal := uint32(cin * 9)
			kPad := (kReal + 31) &^ 31
			nReal := uint32(oh * ow)
			nPad := (nReal + 7) &^ 7
			x := make([]float32, cin*ih*iw)
			w := make([]float32, kReal)
			bias := []float32{0.25}
			for i := range x {
				x[i] = float32((i%17)-8) * 0.05
			}
			for i := range w {
				w[i] = float32((i%13)-6) * 0.04
			}
			want := make([]float32, nReal)
			for y := 0; y < oh; y++ {
				for x0 := 0; x0 < ow; x0++ {
					acc := float64(bias[0])
					for c := 0; c < cin; c++ {
						for kh := 0; kh < 3; kh++ {
							for kw := 0; kw < 3; kw++ {
								iy, ix := y*stride+kh-pad, x0*stride+kw-pad
								if iy >= 0 && iy < ih && ix >= 0 && ix < iw {
									acc += float64(w[c*9+kh*3+kw]) * float64(x[(c*ih+iy)*iw+ix])
								}
							}
						}
					}
					want[y*ow+x0] = float32(refAct(acc, 1))
				}
			}
			xB, _ := allocHostF32(t, ctx, x)
			defer ctx.DestroyBuffer(xB)
			wB, _ := allocHostF32(t, ctx, w)
			defer ctx.DestroyBuffer(wB)
			w16B, _ := allocHostU32(t, ctx, make([]uint32, kPad/2))
			defer ctx.DestroyBuffer(w16B)
			col16B, _ := allocHostU32(t, ctx, make([]uint32, kPad*(nPad/2)))
			defer ctx.DestroyBuffer(col16B)
			biB, _ := allocHostF32(t, ctx, bias)
			defer ctx.DestroyBuffer(biB)
			cB, cSl := allocHostF32(t, ctx, make([]float32, nReal))
			defer ctx.DestroyBuffer(cB)

			cwPC := CastF16PadPC{AddrSrc: wB.BDA, AddrDst: w16B.BDA, Rows: 1, Cols: kReal, RowsPad: 1, ColsPad: kPad, Batch: 1}
			runKernelTest(t, ctx, castSPV, unsafe.Pointer(&cwPC), uint32(unsafe.Sizeof(cwPC)), (kPad/2+255)/256, 1, 1)
			iPC := Im2Col3x3F16PC{
				AddrX: xB.BDA, AddrCol: col16B.BDA,
				Cin: cin, IH: ih, IW: iw, OH: oh, OW: ow, Stride: stride, Pad: pad, KPad: kPad, NPad: nPad,
			}
			runKernelTest(t, ctx, im2colSPV, unsafe.Pointer(&iPC), uint32(unsafe.Sizeof(iPC)), (kPad*(nPad/2)+255)/256, 1, 1)
			rPC := RowGEMVF16PC{
				AddrA: w16B.BDA, AddrB: col16B.BDA, AddrBias: biB.BDA, AddrC: cB.BDA,
				N: nReal, KPad: kPad, NPad: nPad, HasBias: 1, ActMode: 1,
			}
			runKernelTest(t, ctx, rowSPV, unsafe.Pointer(&rPC), uint32(unsafe.Sizeof(rPC)), (nReal+255)/256, 1, 1)
			assertClose(t, "im2col_rowgemv_f16", cSl, want, 1e-2)
		})
	} else {
		t.Log("skipping CoopF16 tests (16x16x16 F16->F32 Subgroup unavailable)")
	}

	gemvSPV := BuildGEMV()
	for _, tc := range []struct {
		name    string
		M, K    uint32
		hasBias uint32
		actMode uint32
	}{
		{"128x3072_bias_silu", 128, 3072, 1, 1},
		{"3072x128_bias_none", 3072, 128, 1, 0},
	} {
		t.Run("GEMV/"+tc.name, func(t *testing.T) {
			a := make([]float32, tc.M*tc.K)
			x := make([]float32, tc.K)
			bias := make([]float32, tc.M)
			for i := range a {
				a[i] = float32(((i*7+1)%29)-14) * 0.02
			}
			for i := range x {
				x[i] = float32(((i*11+5)%23)-11) * 0.03
			}
			for i := range bias {
				bias[i] = float32((i%13)-6) * 0.05
			}
			want := make([]float32, tc.M)
			for m := uint32(0); m < tc.M; m++ {
				acc := 0.0
				for k := uint32(0); k < tc.K; k++ {
					acc += float64(a[m*tc.K+k]) * float64(x[k])
				}
				if tc.hasBias != 0 {
					acc += float64(bias[m])
				}
				want[m] = float32(refAct(acc, tc.actMode))
			}
			aBuf, _ := allocHostF32(t, ctx, a)
			defer ctx.DestroyBuffer(aBuf)
			xBuf, _ := allocHostF32(t, ctx, x)
			defer ctx.DestroyBuffer(xBuf)
			biBuf, _ := allocHostF32(t, ctx, bias)
			defer ctx.DestroyBuffer(biBuf)
			yBuf, ySl := allocHostF32(t, ctx, make([]float32, tc.M))
			defer ctx.DestroyBuffer(yBuf)

			pc := GEMVPC{
				AddrA: aBuf.BDA, AddrX: xBuf.BDA, AddrBias: biBuf.BDA, AddrY: yBuf.BDA,
				M: tc.M, K: tc.K, HasBias: tc.hasBias, ActMode: tc.actMode,
			}
			runKernelTestSubgroup(t, ctx, gemvSPV, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 32, tc.M, 1, 1)
			assertClose(t, tc.name, ySl, want, 1e-4)
		})
	}
}

func TestFusedKernelsGPU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU fused kernel test in -short mode")
	}
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()

	t.Run("UnarySiLUAndGELU", func(t *testing.T) {
		in := []float32{-4, -1.5, -0.5, 0, 0.5, 1.5, 4, 10}
		inB, _ := allocHostF32(t, ctx, in)
		defer ctx.DestroyBuffer(inB)
		outB, outS := allocHostF32(t, ctx, make([]float32, len(in)))
		defer ctx.DestroyBuffer(outB)
		pc := UnaryPC{AddrIn: inB.BDA, AddrOut: outB.BDA, N: uint32(len(in))}

		runKernelTest(t, ctx, BuildUnaryOp("silu"), unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 1, 1, 1)
		want := make([]float32, len(in))
		for i, x := range in {
			want[i] = float32(refAct(float64(x), ActSiLU))
		}
		assertClose(t, "silu", outS, want, 1e-5)

		runKernelTest(t, ctx, BuildUnaryOp("gelu"), unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 1, 1, 1)
		for i, x := range in {
			want[i] = float32(refAct(float64(x), ActGELU))
		}
		assertClose(t, "gelu", outS, want, 1e-5)
	})

	t.Run("ContigBinOp", func(t *testing.T) {
		a := []float32{1, 2, 3, 4, -5, 6}
		b := []float32{2, -4, 1.5, 8, 2.5, -3}
		aB, _ := allocHostF32(t, ctx, a)
		defer ctx.DestroyBuffer(aB)
		bB, _ := allocHostF32(t, ctx, b)
		defer ctx.DestroyBuffer(bB)
		oB, oS := allocHostF32(t, ctx, make([]float32, len(a)))
		defer ctx.DestroyBuffer(oB)
		pc := ContigBinPC{AddrA: aB.BDA, AddrB: bB.BDA, AddrOut: oB.BDA, N: uint32(len(a))}
		for _, op := range []string{"add", "sub", "mul", "div"} {
			runKernelTest(t, ctx, BuildContiguousBinOp(op), unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 1, 1, 1)
			want := make([]float32, len(a))
			for i := range a {
				switch op {
				case "add":
					want[i] = a[i] + b[i]
				case "sub":
					want[i] = a[i] - b[i]
				case "mul":
					want[i] = a[i] * b[i]
				case "div":
					want[i] = a[i] / b[i]
				}
			}
			assertClose(t, "contig_"+op, oS, want, 1e-6)
		}
	})

	t.Run("ChannelMulAndFastCopy", func(t *testing.T) {
		const C, HW = 5, 300
		x := make([]float32, C*HW)
		s := make([]float32, C)
		for i := range x {
			x[i] = float32((i%23)-11) * 0.1
		}
		for c := range s {
			s[c] = 0.5 + float32(c)*0.25
		}
		xB, _ := allocHostF32(t, ctx, x)
		defer ctx.DestroyBuffer(xB)
		sB, _ := allocHostF32(t, ctx, s)
		defer ctx.DestroyBuffer(sB)
		yB, yS := allocHostF32(t, ctx, make([]float32, C*HW))
		defer ctx.DestroyBuffer(yB)
		pc := ChannelMulPC{AddrX: xB.BDA, AddrScale: sB.BDA, AddrY: yB.BDA, C: C, HW: HW}
		runKernelTest(t, ctx, BuildChannelMul(), unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (HW+255)/256, C, 1)
		want := make([]float32, C*HW)
		for c := 0; c < C; c++ {
			for hw := 0; hw < HW; hw++ {
				want[c*HW+hw] = x[c*HW+hw] * s[c]
			}
		}
		assertClose(t, "chan_mul", yS, want, 1e-6)

		cpB, cpS := allocHostF32(t, ctx, make([]float32, C*HW))
		defer ctx.DestroyBuffer(cpB)
		cpc := FastCopyPC{AddrSrc: xB.BDA, AddrDst: cpB.BDA, CountU32: C * HW}
		runKernelTest(t, ctx, BuildFastCopy(), unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), (C*HW+255)/256, 1, 1)
		assertClose(t, "fast_copy", cpS, x, 0)
	})

	t.Run("FusedActModes", func(t *testing.T) {
		// DepthwiseConv3x3 with SiLU, GELU, Sigmoid
		const C, iH, iW, oH, oW = 4, 5, 5, 5, 5
		x := make([]float32, C*iH*iW)
		w := make([]float32, C*9)
		b := make([]float32, C)
		for i := range x {
			x[i] = float32((i%13)-6) * 0.15
		}
		for i := range w {
			w[i] = float32((i%7)-3) * 0.2
		}
		for i := range b {
			b[i] = float32(i) * 0.1
		}
		xB, _ := allocHostF32(t, ctx, x)
		defer ctx.DestroyBuffer(xB)
		wB, _ := allocHostF32(t, ctx, w)
		defer ctx.DestroyBuffer(wB)
		bB, _ := allocHostF32(t, ctx, b)
		defer ctx.DestroyBuffer(bB)
		yB, yS := allocHostF32(t, ctx, make([]float32, C*oH*oW))
		defer ctx.DestroyBuffer(yB)
		dwSPV := BuildDepthwiseConv3x3()
		for _, act := range []uint32{ActSiLU, ActGELU, ActSigmoid} {
			dwPC := DepthwiseConv3x3PC{
				AddrX: xB.BDA, AddrW: wB.BDA, AddrBias: bB.BDA, AddrY: yB.BDA,
				C: C, IH: iH, IW: iW, OH: oH, OW: oW, Stride: 1, Pad: 1, HasBias: 1, ActMode: act,
			}
			runKernelTest(t, ctx, dwSPV, unsafe.Pointer(&dwPC), uint32(unsafe.Sizeof(dwPC)), (C*oH*oW+255)/256, 1, 1)
			want := make([]float32, C*oH*oW)
			for c := 0; c < C; c++ {
				for oh := 0; oh < oH; oh++ {
					for ow := 0; ow < oW; ow++ {
						s := float64(b[c])
						for kh := 0; kh < 3; kh++ {
							for kw := 0; kw < 3; kw++ {
								ih := oh + kh - 1
								iw := ow + kw - 1
								if ih >= 0 && ih < iH && iw >= 0 && iw < iW {
									s += float64(x[(c*iH+ih)*iW+iw]) * float64(w[c*9+kh*3+kw])
								}
							}
						}
						want[(c*oH+oh)*oW+ow] = float32(refAct(s, act))
					}
				}
			}
			assertClose(t, "dw_act", yS, want, 1e-5)
		}

		// ChannelAffine with SiLU, GELU, Sigmoid
		caSPV := BuildChannelAffine()
		for _, act := range []uint32{ActSiLU, ActGELU, ActSigmoid} {
			caPC := ChannelAffinePC{
				AddrX: xB.BDA, AddrScale: bB.BDA, AddrBias: bB.BDA, AddrY: yB.BDA,
				C: C, HW: iH * iW, ActMode: act,
			}
			runKernelTest(t, ctx, caSPV, unsafe.Pointer(&caPC), uint32(unsafe.Sizeof(caPC)), (C*iH*iW+255)/256, 1, 1)
			want := make([]float32, C*iH*iW)
			for c := 0; c < C; c++ {
				for hw := 0; hw < iH*iW; hw++ {
					want[c*iH*iW+hw] = float32(refAct(float64(x[c*iH*iW+hw])*float64(b[c])+float64(b[c]), act))
				}
			}
			assertClose(t, "chan_affine_act", yS, want, 1e-5)
		}

		// BatchedGEMM with bias[n] + SiLU/GELU/Sigmoid
		const M, N, K = 7, 9, 11
		a := make([]float32, M*K)
		matB := make([]float32, K*N)
		bn := make([]float32, N)
		for i := range a {
			a[i] = float32((i%9)-4) * 0.1
		}
		for i := range matB {
			matB[i] = float32((i%11)-5) * 0.1
		}
		for i := range bn {
			bn[i] = float32(i-4) * 0.05
		}
		aB, _ := allocHostF32(t, ctx, a)
		defer ctx.DestroyBuffer(aB)
		matBB, _ := allocHostF32(t, ctx, matB)
		defer ctx.DestroyBuffer(matBB)
		bnB, _ := allocHostF32(t, ctx, bn)
		defer ctx.DestroyBuffer(bnB)
		cB, cS := allocHostF32(t, ctx, make([]float32, M*N))
		defer ctx.DestroyBuffer(cB)
		gmSPV := BuildBatchedGEMM()
		for _, act := range []uint32{ActSiLU, ActGELU, ActSigmoid} {
			gmPC := BatchedGEMMPC{
				AddrA: aB.BDA, AddrB: matBB.BDA, AddrBias: bnB.BDA, AddrC: cB.BDA,
				M: M, N: N, K: K, BiasMode: 2, ActMode: act,
			}
			runKernelTest(t, ctx, gmSPV, unsafe.Pointer(&gmPC), uint32(unsafe.Sizeof(gmPC)), 1, 1, 1)
			want := make([]float32, M*N)
			for m := 0; m < M; m++ {
				for n := 0; n < N; n++ {
					s := float64(bn[n])
					for k := 0; k < K; k++ {
						s += float64(a[m*K+k]) * float64(matB[k*N+n])
					}
					want[m*N+n] = float32(refAct(s, act))
				}
			}
			assertClose(t, "gemm_act", cS, want, 1e-5)
		}

		// GEMV with Sigmoid
		gvSPV := BuildGEMV()
		xVec := make([]float32, K)
		for i := range xVec {
			xVec[i] = float32(i-5) * 0.1
		}
		xvB, _ := allocHostF32(t, ctx, xVec)
		defer ctx.DestroyBuffer(xvB)
		bm := make([]float32, M)
		for i := range bm {
			bm[i] = float32(i-3) * 0.1
		}
		bmB, _ := allocHostF32(t, ctx, bm)
		defer ctx.DestroyBuffer(bmB)
		gvOutB, gvOutS := allocHostF32(t, ctx, make([]float32, M))
		defer ctx.DestroyBuffer(gvOutB)
		gvPC := GEMVPC{AddrA: aB.BDA, AddrX: xvB.BDA, AddrBias: bmB.BDA, AddrY: gvOutB.BDA, M: M, K: K, HasBias: 1, ActMode: ActSigmoid}
		runKernelTestSubgroup(t, ctx, gvSPV, unsafe.Pointer(&gvPC), uint32(unsafe.Sizeof(gvPC)), 32, M, 1, 1)
		wantGV := make([]float32, M)
		for m := 0; m < M; m++ {
			s := float64(bm[m])
			for k := 0; k < K; k++ {
				s += float64(a[m*K+k]) * float64(xVec[k])
			}
			wantGV[m] = float32(refAct(s, ActSigmoid))
		}
		assertClose(t, "gemv_sigmoid", gvOutS, wantGV, 1e-5)
	})
}

func TestConv3x3OptimizedGPU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU optimized Conv3x3 test in -short mode")
	}
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()

	// Always test DepthwiseConv3x3Tile16 (does not require CoopMat).
	dwT16SPV := BuildDepthwiseConv3x3Tile16()
	for _, tc := range []struct {
		name    string
		C, H, W uint32
		act     uint32
	}{
		{"19x19_silu", 7, 19, 19, ActSiLU},
		{"24x24_gelu", 16, 24, 24, ActGELU},
		{"48x48_none", 8, 48, 48, ActNone},
	} {
		t.Run("DW16/"+tc.name, func(t *testing.T) {
			x := make([]float32, tc.C*tc.H*tc.W)
			w := make([]float32, tc.C*9)
			b := make([]float32, tc.C)
			for i := range x {
				x[i] = float32((i%19)-9) * 0.1
			}
			for i := range w {
				w[i] = float32((i%7)-3) * 0.15
			}
			for i := range b {
				b[i] = float32((i%5)-2) * 0.05
			}
			want := make([]float32, len(x))
			for c := uint32(0); c < tc.C; c++ {
				for oh := uint32(0); oh < tc.H; oh++ {
					for ow := uint32(0); ow < tc.W; ow++ {
						s := float64(b[c])
						for kh := 0; kh < 3; kh++ {
							for kw := 0; kw < 3; kw++ {
								ih := int(oh) + kh - 1
								iw := int(ow) + kw - 1
								if ih >= 0 && ih < int(tc.H) && iw >= 0 && iw < int(tc.W) {
									s += float64(x[(c*tc.H+uint32(ih))*tc.W+uint32(iw)]) * float64(w[c*9+uint32(kh*3+kw)])
								}
							}
						}
						want[(c*tc.H+oh)*tc.W+ow] = float32(refAct(s, tc.act))
					}
				}
			}
			xB, _ := allocHostF32(t, ctx, x)
			defer ctx.DestroyBuffer(xB)
			wB, _ := allocHostF32(t, ctx, w)
			defer ctx.DestroyBuffer(wB)
			bB, _ := allocHostF32(t, ctx, b)
			defer ctx.DestroyBuffer(bB)
			yB, yS := allocHostF32(t, ctx, make([]float32, len(x)))
			defer ctx.DestroyBuffer(yB)
			pc := DepthwiseConv3x3PC{
				AddrX: xB.BDA, AddrW: wB.BDA, AddrBias: bB.BDA, AddrY: yB.BDA,
				C: tc.C, IH: tc.H, IW: tc.W, OH: tc.H, OW: tc.W, Stride: 1, Pad: 1, HasBias: 1, ActMode: tc.act,
			}
			runKernelTest(t, ctx, dwT16SPV, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (tc.W+15)/16, (tc.H+15)/16, tc.C)
			assertClose(t, tc.name, yS, want, 1e-5)
		})
	}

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
		t.Log("skipping implicit Conv3x3 CoopF16 tests (unavailable)")
		return
	}

	packW := func(src []float32, cout, cin, cinPad int) []uint32 {
		u16 := make([]uint16, cout*9*cinPad)
		f32ToF16 := func(f float32) uint16 {
			bits := math.Float32bits(f)
			sign := uint16((bits >> 16) & 0x8000)
			exp := int((bits>>23)&0xFF) - 127 + 15
			mant := bits & 0x007FFFFF
			if exp <= 0 {
				return sign
			}
			if exp >= 31 {
				return sign | 0x7BFF
			}
			val := mant >> 13
			rem := mant & 0x1FFF
			if rem > 0x1000 || (rem == 0x1000 && (val&1) == 1) {
				val++
				if val == 0x400 {
					val = 0
					exp++
				}
			}
			return sign | uint16(exp<<10) | uint16(val)
		}
		for m := 0; m < cout; m++ {
			for kIdx := 0; kIdx < 9; kIdx++ {
				for ic := 0; ic < cin; ic++ {
					u16[(m*9+kIdx)*cinPad+ic] = f32ToF16(src[(m*cin+ic)*9+kIdx])
				}
			}
		}
		out := make([]uint32, len(u16)/2)
		for i := range out {
			out[i] = uint32(u16[2*i]) | (uint32(u16[2*i+1]) << 16)
		}
		return out
	}

	spv64 := BuildImplicitConv3x3F16_64()
	spv128 := BuildImplicitConv3x3F16_128()
	spv64x128 := BuildImplicitConv3x3F16_64x128()
	spv96x128 := BuildImplicitConv3x3F16_96x128()
	spvSmall := BuildDirectConv3x3SmallM()
	spvSmallT16 := BuildDirectConv3x3SmallMTile16()

	for _, tc := range []struct {
		name              string
		cout, cin, ih, iw uint32
		stride, pad       uint32
		act               uint32
		kind              string // "64", "128", "64x128", "96x128", "small", "small_t16"
	}{
		{"small_M1_cin3_s2_none", 1, 3, 17, 19, 2, 1, ActNone, "small"},
		{"small_M4_cin35_s1_silu", 4, 35, 13, 15, 1, 1, ActSiLU, "small"},
		{"small_t16_M1_cin192_32x32_none", 1, 192, 32, 32, 1, 1, ActNone, "small_t16"},
		{"small_t16_M3_cin5_19x19_silu", 3, 5, 19, 19, 1, 1, ActSiLU, "small_t16"},
		{"64_M32_cin3_s2_silu", 32, 3, 17, 19, 2, 1, ActSiLU, "64"},
		{"64_M65_cin37_s1_gelu", 65, 37, 11, 13, 1, 1, ActGELU, "64"},
		{"128_M192_cin35_s1_silu", 192, 35, 13, 15, 1, 1, ActSiLU, "128"},
		{"64x128_M192_cin35_s1_silu", 192, 35, 13, 15, 1, 1, ActSiLU, "64x128"},
		{"96x128_M192_cin35_s1_silu", 192, 35, 13, 15, 1, 1, ActSiLU, "96x128"},
		{"96x128_M192_cin64_24x24_none", 192, 64, 24, 24, 1, 1, ActNone, "96x128"},
	} {
		t.Run("Conv3x3/"+tc.name, func(t *testing.T) {
			oh := (tc.ih+2*tc.pad-3)/tc.stride + 1
			ow := (tc.iw+2*tc.pad-3)/tc.stride + 1
			cinPad := (tc.cin + 31) &^ 31

			x := make([]float32, tc.cin*tc.ih*tc.iw)
			w := make([]float32, tc.cout*tc.cin*9)
			b := make([]float32, tc.cout)
			for i := range x {
				x[i] = float32(((i*7+3)%19)-9) * 0.08
			}
			for i := range w {
				w[i] = float32(((i*11+5)%17)-8) * 0.05
			}
			for i := range b {
				b[i] = float32((i%9)-4) * 0.04
			}

			want := make([]float32, tc.cout*oh*ow)
			for m := uint32(0); m < tc.cout; m++ {
				for oy := uint32(0); oy < oh; oy++ {
					for ox := uint32(0); ox < ow; ox++ {
						acc := float64(b[m])
						for ic := uint32(0); ic < tc.cin; ic++ {
							for kh := uint32(0); kh < 3; kh++ {
								ih := int(oy*tc.stride+kh) - int(tc.pad)
								if ih < 0 || ih >= int(tc.ih) {
									continue
								}
								for kw := uint32(0); kw < 3; kw++ {
									iw := int(ox*tc.stride+kw) - int(tc.pad)
									if iw < 0 || iw >= int(tc.iw) {
										continue
									}
									acc += float64(x[(ic*tc.ih+uint32(ih))*tc.iw+uint32(iw)]) * float64(w[(m*tc.cin+ic)*9+kh*3+kw])
								}
							}
						}
						want[(m*oh+oy)*ow+ox] = float32(refAct(acc, tc.act))
					}
				}
			}

			wB, _ := allocHostU32(t, ctx, packW(w, int(tc.cout), int(tc.cin), int(cinPad)))
			defer ctx.DestroyBuffer(wB)
			xB, _ := allocHostF32(t, ctx, x)
			defer ctx.DestroyBuffer(xB)
			bB, _ := allocHostF32(t, ctx, b)
			defer ctx.DestroyBuffer(bB)
			yB, yS := allocHostF32(t, ctx, make([]float32, len(want)))
			defer ctx.DestroyBuffer(yB)

			pc := ImplicitConv3x3F16PC{
				AddrW: wB.BDA, AddrX: xB.BDA, AddrBias: bB.BDA, AddrY: yB.BDA,
				Cout: tc.cout, Cin: tc.cin, CinPad: cinPad,
				IH: tc.ih, IW: tc.iw, OH: oh, OW: ow, Stride: tc.stride, Pad: tc.pad,
				HasBias: 1, ActMode: tc.act,
			}
			oHW := oh * ow
			switch tc.kind {
			case "small":
				runKernelTest(t, ctx, spvSmall, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (oHW+255)/256, tc.cout, 1)
			case "small_t16":
				runKernelTest(t, ctx, spvSmallT16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (ow+15)/16, (oh+15)/16, tc.cout)
			case "64":
				runKernelTestSubgroup(t, ctx, spv64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 32, (oHW+63)/64, (tc.cout+63)/64, 1)
			case "128":
				runKernelTestSubgroup(t, ctx, spv128, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 32, (oHW+127)/128, (tc.cout+127)/128, 1)
			case "64x128":
				runKernelTestSubgroup(t, ctx, spv64x128, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 32, (oHW+127)/128, (tc.cout+63)/64, 1)
			case "96x128":
				runKernelTestSubgroup(t, ctx, spv96x128, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 32, (oHW+127)/128, (tc.cout+95)/96, 1)
			}
			assertClose(t, tc.name, yS, want, 2e-2)
		})
	}

	// Split-K implicit Conv3x3 + ReduceSplitK tests.
	spvSK64 := BuildImplicitConv3x3F16SplitK_64()
	spvSK128 := BuildImplicitConv3x3F16SplitK_128()
	spvSK64x128 := BuildImplicitConv3x3F16SplitK_64x128()
	spvRedSK := BuildReduceSplitK()
	for _, tc := range []struct {
		name              string
		cout, cin, ih, iw uint32
		stride, pad       uint32
		splitK            uint32
		act               uint32
		tileMode          int
	}{
		{"sk64_M65_cin160_s1_silu_k3", 65, 160, 12, 12, 1, 1, 3, ActSiLU, 0},
		{"sk128_M192_cin256_s1_none_k4", 192, 256, 12, 16, 1, 1, 4, ActNone, 1},
		{"sk64x128_M192_cin256_s1_silu_k4", 192, 256, 12, 16, 1, 1, 4, ActSiLU, 2},
	} {
		t.Run("Conv3x3SplitK/"+tc.name, func(t *testing.T) {
			oh := (tc.ih+2*tc.pad-3)/tc.stride + 1
			ow := (tc.iw+2*tc.pad-3)/tc.stride + 1
			oHW := oh * ow
			cinPad := (tc.cin + 31) &^ 31

			x := make([]float32, tc.cin*tc.ih*tc.iw)
			w := make([]float32, tc.cout*tc.cin*9)
			b := make([]float32, tc.cout)
			for i := range x {
				x[i] = float32(((i*7+3)%17)-8) * 0.05
			}
			for i := range w {
				w[i] = float32(((i*11+5)%15)-7) * 0.04
			}
			for i := range b {
				b[i] = float32((i%9)-4) * 0.03
			}
			want := make([]float32, tc.cout*oHW)
			for m := uint32(0); m < tc.cout; m++ {
				for oy := uint32(0); oy < oh; oy++ {
					for ox := uint32(0); ox < ow; ox++ {
						acc := float64(b[m])
						for ic := uint32(0); ic < tc.cin; ic++ {
							for kh := uint32(0); kh < 3; kh++ {
								ih := int(oy*tc.stride+kh) - int(tc.pad)
								if ih < 0 || ih >= int(tc.ih) {
									continue
								}
								for kw := uint32(0); kw < 3; kw++ {
									iw := int(ox*tc.stride+kw) - int(tc.pad)
									if iw < 0 || iw >= int(tc.iw) {
										continue
									}
									acc += float64(x[(ic*tc.ih+uint32(ih))*tc.iw+uint32(iw)]) * float64(w[(m*tc.cin+ic)*9+kh*3+kw])
								}
							}
						}
						want[(m*oh+oy)*ow+ox] = float32(refAct(acc, tc.act))
					}
				}
			}

			wB, _ := allocHostU32(t, ctx, packW(w, int(tc.cout), int(tc.cin), int(cinPad)))
			defer ctx.DestroyBuffer(wB)
			xB, _ := allocHostF32(t, ctx, x)
			defer ctx.DestroyBuffer(xB)
			bB, _ := allocHostF32(t, ctx, b)
			defer ctx.DestroyBuffer(bB)
			partB, _ := allocHostF32(t, ctx, make([]float32, tc.splitK*tc.cout*oHW))
			defer ctx.DestroyBuffer(partB)
			yB, yS := allocHostF32(t, ctx, make([]float32, len(want)))
			defer ctx.DestroyBuffer(yB)

			ipc := ImplicitConv3x3F16PC{
				AddrW: wB.BDA, AddrX: xB.BDA, AddrBias: bB.BDA, AddrY: partB.BDA,
				Cout: tc.cout, Cin: tc.cin, CinPad: cinPad,
				IH: tc.ih, IW: tc.iw, OH: oh, OW: ow, Stride: tc.stride, Pad: tc.pad,
				HasBias: 1, ActMode: tc.act, SplitK: tc.splitK,
			}
			switch tc.tileMode {
			case 1:
				runKernelTestSubgroup(t, ctx, spvSK128, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), 32, (oHW+127)/128, (tc.cout+127)/128, tc.splitK)
			case 2:
				runKernelTestSubgroup(t, ctx, spvSK64x128, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), 32, (oHW+127)/128, (tc.cout+63)/64, tc.splitK)
			default:
				runKernelTestSubgroup(t, ctx, spvSK64, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), 32, (oHW+63)/64, (tc.cout+63)/64, tc.splitK)
			}
			rpc := ReduceSplitKPC{
				AddrPartial: partB.BDA, AddrBias: bB.BDA, AddrY: yB.BDA,
				Cout: tc.cout, OHW: oHW, SplitK: tc.splitK, HasBias: 1, ActMode: tc.act,
			}
			runKernelTest(t, ctx, spvRedSK, unsafe.Pointer(&rpc), uint32(unsafe.Sizeof(rpc)), (tc.cout*oHW+255)/256, 1, 1)
			assertClose(t, tc.name, yS, want, 2e-2)
		})
	}
}

func TestSoftmaxTopK5GPU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU SoftmaxTopK5 test in -short mode")
	}
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()

	spv := BuildSoftmaxTopK5()
	for _, D := range []int{1091, 1097} {
		const rows = 100
		logits := make([]float32, rows*D)
		for r := 0; r < rows; r++ {
			for j := 0; j < D; j++ {
				logits[r*D+j] = float32(((r*37+j*13)%97)-48) * 0.25
			}
		}
		// Row 1: exact ties at indices 5, 19, 100, 500, 1000, 1050.
		for j := 0; j < D; j++ {
			logits[1*D+j] = -50.0
		}
		for _, idx := range []int{5, 19, 100, 500, 1000, 1050} {
			logits[1*D+idx] = 7.5
		}
		// Row 2: large negative logits.
		for j := 0; j < D; j++ {
			logits[2*D+j] = -1000.0
		}
		logits[2*D+42] = -120.0
		logits[2*D+7] = -121.0
		// Row 3: all -Inf.
		for j := 0; j < D; j++ {
			logits[3*D+j] = float32(math.Inf(-1))
		}

		inB, _ := allocHostF32(t, ctx, logits)
		defer ctx.DestroyBuffer(inB)
		idxB, idxS := allocHostU32(t, ctx, make([]uint32, rows*5))
		defer ctx.DestroyBuffer(idxB)
		probB, probS := allocHostF32(t, ctx, make([]float32, rows*5))
		defer ctx.DestroyBuffer(probB)

		pc := SoftmaxTopK5PC{
			AddrIn: inB.BDA, AddrOutIdx: idxB.BDA, AddrOutProb: probB.BDA,
			Rows: rows, D: uint32(D),
		}
		runKernelTestSubgroup(t, ctx, spv, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 32, rows, 1, 1)

		for r := 0; r < rows; r++ {
			row := logits[r*D : (r+1)*D]
			mx := float32(math.Inf(-1))
			for _, v := range row {
				if v > mx {
					mx = v
				}
			}
			var wantIdx [5]int
			var wantProb [5]float32
			if !math.IsInf(float64(mx), -1) {
				cut := mx - 25.0
				sum := 0.0
				for _, v := range row {
					if v > cut {
						sum += math.Exp(float64(v - mx))
					}
				}
				inv := 1.0 / sum
				var used [5]int
				for k := 0; k < 5; k++ {
					bestV := float32(math.Inf(-1))
					bestJ := -1
					for j, v := range row {
						skip := false
						for p := 0; p < k; p++ {
							if used[p] == j {
								skip = true
								break
							}
						}
						if !skip && v > bestV {
							bestV = v
							bestJ = j
						}
					}
					used[k] = bestJ
					wantIdx[k] = bestJ
					wantProb[k] = float32(math.Exp(float64(bestV-mx)) * inv)
				}
			}
			for k := 0; k < 5; k++ {
				gp := probS[r*5+k]
				wp := wantProb[k]
				if math.Abs(float64(gp-wp)) > 1e-6 {
					t.Fatalf("D=%d row=%d k=%d prob: got=%g want=%g", D, r, k, gp, wp)
				}
				if wp > 1e-7 && int(idxS[r*5+k]) != wantIdx[k] {
					t.Fatalf("D=%d row=%d k=%d idx: got=%d want=%d (wp=%g)", D, r, k, idxS[r*5+k], wantIdx[k], wp)
				}
				if r == 3 && (idxS[r*5+k] != 0 || gp != 0) {
					t.Fatalf("D=%d all-neg-inf row k=%d: got idx=%d prob=%g", D, k, idxS[r*5+k], gp)
				}
			}
		}
	}
}

func TestDetectorCompactKernelsGPU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU detector compact kernel tests in -short mode")
	}
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()

	// 1. UnpackBGRU8ToCHWF32 bit-exact test.
	t.Run("UnpackBGRU8ToCHWF32", func(t *testing.T) {
		const numPix = 4096
		rawBytes := make([]byte, numPix*3)
		for i := range rawBytes {
			rawBytes[i] = byte((i*37 + 13) & 0xFF)
		}
		rawU32 := make([]uint32, len(rawBytes)/4)
		for i := range rawU32 {
			rawU32[i] = uint32(rawBytes[4*i]) |
				(uint32(rawBytes[4*i+1]) << 8) |
				(uint32(rawBytes[4*i+2]) << 16) |
				(uint32(rawBytes[4*i+3]) << 24)
		}
		lut := make([]float32, 256)
		for i := range lut {
			lut[i] = float32(i) / 255.0
		}
		lutB, _ := allocHostF32(t, ctx, lut)
		defer ctx.DestroyBuffer(lutB)
		srcB, _ := allocHostU32(t, ctx, rawU32)
		defer ctx.DestroyBuffer(srcB)
		dstB, dstS := allocHostF32(t, ctx, make([]float32, 3*numPix))
		defer ctx.DestroyBuffer(dstB)

		pc := UnpackBGRU8PC{
			AddrSrcU8: srcB.BDA, AddrDstF32: dstB.BDA, AddrLUT: lutB.BDA, NumPix: numPix,
		}
		runKernelTest(t, ctx, BuildUnpackBGRU8ToCHWF32(), unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (numPix+255)/256, 1, 1)
		for pix := 0; pix < numPix; pix++ {
			for c := 0; c < 3; c++ {
				want := float32(rawBytes[pix*3+c]) / 255.0
				got := dstS[c*numPix+pix]
				if math.Float32bits(got) != math.Float32bits(want) {
					t.Fatalf("unpack c=%d pix=%d: got=%g (0x%08x) want=%g (0x%08x)",
						c, pix, got, math.Float32bits(got), want, math.Float32bits(want))
				}
			}
		}
	})

	// 2. PackDetectorPeaks normal and overflow clamping bit-exact test.
	spvPack := BuildPackDetectorPeaks()
	for _, tc := range []struct {
		name     string
		mapPlane int
		featDim  int
		maxPeaks int
		wantCnt  int
	}{
		{"Normal_120_Peaks", 36864, 100, 1024, 120},
		{"Overflow_120_Clamp64", 4096, 100, 64, 120},
	} {
		t.Run("PackDetPeaks/"+tc.name, func(t *testing.T) {
			hm := make([]float32, 10*tc.mapPlane)
			for j := 0; j < tc.mapPlane; j++ {
				hm[tc.mapPlane+j] = -10.0
			}
			var wantIdx []uint32
			step := tc.mapPlane / tc.wantCnt
			for k := 0; k < tc.wantCnt; k++ {
				j := k*step + (k % 7)
				if j >= tc.mapPlane {
					j = tc.mapPlane - 1 - k
				}
				hm[tc.mapPlane+j] = 1.0 + float32(k%5)*0.5
				wantIdx = append(wantIdx, uint32(j))
			}
			feat := make([]float32, tc.featDim*tc.mapPlane)
			for i := range feat {
				feat[i] = float32((i*17+3)%997) * 0.01
			}
			cut := []float32{0.35}

			hmB, _ := allocHostF32(t, ctx, hm)
			defer ctx.DestroyBuffer(hmB)
			featB, _ := allocHostF32(t, ctx, feat)
			defer ctx.DestroyBuffer(featB)
			cutB, _ := allocHostF32(t, ctx, cut)
			defer ctx.DestroyBuffer(cutB)
			metaB, metaS := allocHostU32(t, ctx, make([]uint32, 2))
			defer ctx.DestroyBuffer(metaB)
			idxB, idxS := allocHostU32(t, ctx, make([]uint32, tc.maxPeaks))
			defer ctx.DestroyBuffer(idxB)
			outFeatB, outFeatS := allocHostF32(t, ctx, make([]float32, tc.maxPeaks*tc.featDim))
			defer ctx.DestroyBuffer(outFeatB)
			outRegB, outRegS := allocHostF32(t, ctx, make([]float32, tc.maxPeaks*10))
			defer ctx.DestroyBuffer(outRegB)

			pc := PackDetPeaksPC{
				AddrHeatmap: hmB.BDA, AddrFeature: featB.BDA, AddrCutOff: cutB.BDA,
				AddrOutMeta: metaB.BDA, AddrOutIdx: idxB.BDA, AddrOutFeat: outFeatB.BDA, AddrOutReg: outRegB.BDA,
				MapPlane: uint32(tc.mapPlane), FeatDim: uint32(tc.featDim), MaxPeaks: uint32(tc.maxPeaks),
			}
			runKernelTestSubgroup(t, ctx, spvPack, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 32, 1, 1, 1)

			wantStored := min(len(wantIdx), tc.maxPeaks)
			if int(metaS[0]) != len(wantIdx) || int(metaS[1]) != wantStored {
				t.Fatalf("meta: got=(total=%d,stored=%d) want=(%d,%d)", metaS[0], metaS[1], len(wantIdx), wantStored)
			}
			for p := 0; p < wantStored; p++ {
				if idxS[p] != wantIdx[p] {
					t.Fatalf("idx[%d]: got=%d want=%d", p, idxS[p], wantIdx[p])
				}
				j := int(wantIdx[p])
				for c := 0; c < tc.featDim; c++ {
					want := feat[c*tc.mapPlane+j]
					got := outFeatS[p*tc.featDim+c]
					if math.Float32bits(got) != math.Float32bits(want) {
						t.Fatalf("feat[p=%d,c=%d]: got=%g want=%g", p, c, got, want)
					}
				}
				for c := 0; c < 10; c++ {
					want := hm[c*tc.mapPlane+j]
					got := outRegS[p*10+c]
					if math.Float32bits(got) != math.Float32bits(want) {
						t.Fatalf("reg[p=%d,c=%d]: got=%g want=%g", p, c, got, want)
					}
				}
			}
		})
	}
}
