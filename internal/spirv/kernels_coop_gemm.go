package spirv

// Activation modes supported by fused kernels.
const (
	ActNone    uint32 = 0
	ActSiLU    uint32 = 1
	ActGELU    uint32 = 2
	ActSigmoid uint32 = 3
)

// CastF16PadPC is the push-constant layout for BuildCastF32ToF16Pad (40 bytes).
// Converts [Batch, Rows, Cols] FP32 -> [Batch, RowsPad, ColsPad] FP16 (ColsPad must be even).
type CastF16PadPC struct {
	AddrSrc uint64
	AddrDst uint64
	Rows    uint32
	Cols    uint32
	RowsPad uint32
	ColsPad uint32
	Batch   uint32
	Pad0    uint32
}

// Im2Col3x3F16PC is the push-constant layout for BuildIm2Col3x3F16 (52 bytes).
// Outputs [KPad, NPad] FP16 (KPad % 32 == 0, NPad % 8 == 0).
type Im2Col3x3F16PC struct {
	AddrX   uint64
	AddrCol uint64
	Cin     uint32
	IH      uint32
	IW      uint32
	OH      uint32
	OW      uint32
	Stride  uint32
	Pad     uint32
	KPad    uint32
	NPad    uint32
}

// CoopGEMMF16PC is the push-constant layout for BuildCoopGEMMF16xF16_{64x64,128x128} (80 bytes).
// A: [B, M, KPad] FP16 (KPad % 32 == 0)
// B: [B, KPad, NPad] FP16 (NPad % 8 == 0)
// C: [B, M, N] FP32
// StrideA/StrideB are in FP16 elements (multiples of 8); StrideC is in FP32 elements.
type CoopGEMMF16PC struct {
	AddrA    uint64
	AddrB    uint64
	AddrBias uint64
	AddrC    uint64
	M        uint32
	N        uint32
	KPad     uint32
	NPad     uint32
	StrideA  uint32
	StrideB  uint32
	StrideC  uint32
	BiasMode uint32
	ActMode  uint32
	SplitK   uint32
	AddrRes  uint64
}

// RowGEMVF16PC is the push-constant layout for BuildRowGEMVF16 (48 bytes).
// Computes C[0, n] = sum_k A[0, k] * B[k, n] (+ bias[0]) with FP16 A/B and FP32 C.
type RowGEMVF16PC struct {
	AddrA    uint64
	AddrB    uint64
	AddrBias uint64
	AddrC    uint64
	N        uint32
	KPad     uint32
	NPad     uint32
	HasBias  uint32
	ActMode  uint32
	Pad0     uint32
}

// GEMVPC is the push-constant layout for BuildGEMV (48 bytes).
type GEMVPC struct {
	AddrA    uint64
	AddrX    uint64
	AddrBias uint64
	AddrY    uint64
	M        uint32
	K        uint32
	HasBias  uint32
	ActMode  uint32
}

func (kb *KernelBuilder) u64NonZero(v uint32) uint32 {
	hi := kb.U64ToU32(kb.ShrU64(v, kb.M.ConstantU64(kb.TU64, 32)))
	lo := kb.U64ToU32(v)
	return kb.INe(kb.BitOr(lo, hi), kb.C0)
}

func (kb *KernelBuilder) unpackHalf2(u32Bits uint32) (uint32, uint32) {
	v2 := kb.M.NewID()
	kb.M.Op(OpExtInst, kb.TVec2F32, v2, kb.GLSL, GLSLUnpackHalf2x16, u32Bits)
	return kb.Extract(kb.TF32, v2, 0), kb.Extract(kb.TF32, v2, 1)
}

func (kb *KernelBuilder) applyActivation(val, actMode uint32) uint32 {
	out := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(out, val)
	kb.If(kb.IEq(actMode, kb.C1), func() {
		lo := kb.M.ConstantF32(kb.TF32, -80.0)
		hi := kb.M.ConstantF32(kb.TF32, 80.0)
		xc := kb.FClamp(val, lo, hi)
		kb.StoreLocal(out, kb.FDiv(val, kb.FAdd(kb.CF1, kb.Exp(kb.FNeg(xc)))))
	})
	kb.If(kb.IEq(actMode, kb.C2), func() {
		invSqrt2 := kb.M.ConstantF32(kb.TF32, 0.7071067811865475)
		half := kb.M.ConstantF32(kb.TF32, 0.5)
		p := kb.M.ConstantF32(kb.TF32, 0.3275911)
		a1 := kb.M.ConstantF32(kb.TF32, 0.254829592)
		a2 := kb.M.ConstantF32(kb.TF32, -0.284496736)
		a3 := kb.M.ConstantF32(kb.TF32, 1.421413741)
		a4 := kb.M.ConstantF32(kb.TF32, -1.453152027)
		a5 := kb.M.ConstantF32(kb.TF32, 1.061405429)
		z := kb.FMul(val, invSqrt2)
		az := kb.FAbs(z)
		t := kb.FDiv(kb.CF1, kb.FAdd(kb.CF1, kb.FMul(p, az)))
		poly := kb.FMA(a5, t, a4)
		poly = kb.FMA(poly, t, a3)
		poly = kb.FMA(poly, t, a2)
		poly = kb.FMA(poly, t, a1)
		poly = kb.FMul(poly, t)
		mag := kb.FSub(kb.CF1, kb.FMul(poly, kb.Exp(kb.FNeg(kb.FMul(az, az)))))
		erfv := kb.Select(kb.TF32, kb.FLt(z, kb.CF0), kb.FNeg(mag), mag)
		kb.StoreLocal(out, kb.FMul(half, kb.FMul(val, kb.FAdd(kb.CF1, erfv))))
	})
	kb.If(kb.IEq(actMode, kb.C3), func() {
		lo := kb.M.ConstantF32(kb.TF32, -80.0)
		hi := kb.M.ConstantF32(kb.TF32, 80.0)
		xc := kb.FClamp(val, lo, hi)
		kb.StoreLocal(out, kb.FDiv(kb.CF1, kb.FAdd(kb.CF1, kb.Exp(kb.FNeg(xc)))))
	})
	return kb.LoadLocal(kb.TF32, out)
}

func (kb *KernelBuilder) storeV4U32ToLDS(arr, ptrT, smBase, uv4 uint32) {
	for wi := uint32(0); wi < 4; wi++ {
		kb.StoreSharedU32(arr, ptrT, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, uv4, wi))
	}
}

// BuildCastF32ToF16Pad converts [Batch, Rows, Cols] FP32 -> [Batch, RowsPad, ColsPad] FP16.
// Dispatch: gx = (RowsPad*(ColsPad/2) + 255) / 256, gy = Batch, gz = 1.
func BuildCastF32ToF16Pad() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 20, 24, 28, 32, 36}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	srcBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	dstBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
	rows := kb.LoadPC(2, kb.TU32)
	cols := kb.LoadPC(3, kb.TU32)
	rowsPad := kb.LoadPC(4, kb.TU32)
	colsPad := kb.LoadPC(5, kb.TU32)
	b := kb.WGIdY()

	colsPadHalf := kb.Shr(colsPad, kb.C1)
	totalPairs := kb.IMul(rowsPad, colsPadHalf)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, totalPairs), func() {
		r := kb.UDiv(gid, colsPadHalf)
		cPair := kb.UMod(gid, colsPadHalf)
		c0 := kb.Shl(cPair, kb.C1)
		c1 := kb.IAdd(c0, kb.C1)

		v0 := kb.DeclareLocal(kb.TF32)
		v1 := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(v0, kb.CF0)
		kb.StoreLocal(v1, kb.CF0)
		kb.If(kb.ULt(r, rows), func() {
			rowBase := kb.IAdd(kb.IMul(b, kb.IMul(rows, cols)), kb.IMul(r, cols))
			kb.If(kb.ULt(c0, cols), func() {
				kb.StoreLocal(v0, kb.LoadF32(srcBuf, kb.IAdd(rowBase, c0)))
			})
			kb.If(kb.ULt(c1, cols), func() {
				kb.StoreLocal(v1, kb.LoadF32(srcBuf, kb.IAdd(rowBase, c1)))
			})
		})
		dstIdx := kb.IAdd(kb.IMul(b, totalPairs), gid)
		kb.StoreU32(dstBuf, dstIdx, kb.PackHalf2x16(kb.LoadLocal(kb.TF32, v0), kb.LoadLocal(kb.TF32, v1)))
	})
	return kb.EndMain()
}

// BuildCastF32ToF16PadVec4 converts [Batch, Rows, Cols] FP32 -> [Batch, RowsPad, ColsPad] FP16
// using 128-bit LoadVec4F32 and 64-bit StoreU64 in a 1D flat grid (zero wasted threads for small ColsPad).
// Requires Cols%4==0, ColsPad%8==0, 16B-aligned src, 8B-aligned dst.
// Dispatch: gx = (RowsPad*(ColsPad/4) + 255)/256, gy = Batch, gz = 1, local_size_x = 256.
func BuildCastF32ToF16PadVec4() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 20, 24, 28, 32, 36}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	srcV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	dstU64 := kb.U64ToBuf(kb.PtrBufU64, kb.LoadPC(1, kb.TU64))
	rows := kb.LoadPC(2, kb.TU32)
	cols := kb.LoadPC(3, kb.TU32)
	rowsPad := kb.LoadPC(4, kb.TU32)
	colsPad := kb.LoadPC(5, kb.TU32)

	gid := kb.GIdX()
	b := kb.WGIdY()
	colsPadQ := kb.Shr(colsPad, kb.C2)
	colsQ := kb.Shr(cols, kb.C2)
	totalQ := kb.IMul(rowsPad, colsPadQ)
	c32U64 := kb.M.ConstantU64(kb.TU64, 32)
	c0U64 := kb.M.ConstantU64(kb.TU64, 0)

	kb.If(kb.ULt(gid, totalQ), func() {
		r := kb.UDiv(gid, colsPadQ)
		cQuad := kb.UMod(gid, colsPadQ)
		outIdx := kb.IAdd(kb.IMul(b, totalQ), gid)
		packed := kb.DeclareLocal(kb.TU64)
		kb.StoreLocal(packed, c0U64)
		kb.If(kb.LogAnd(kb.ULt(r, rows), kb.ULt(cQuad, colsQ)), func() {
			inIdx := kb.IAdd(kb.IMul(kb.IAdd(kb.IMul(b, rows), r), colsQ), cQuad)
			v4 := kb.LoadVec4F32(srcV4, inIdx)
			lo := kb.PackHalf2x16(kb.Extract(kb.TF32, v4, 0), kb.Extract(kb.TF32, v4, 1))
			hi := kb.PackHalf2x16(kb.Extract(kb.TF32, v4, 2), kb.Extract(kb.TF32, v4, 3))
			kb.StoreLocal(packed, kb.BinOp(OpBitwiseOr, kb.TU64, kb.U32ToU64(lo), kb.ShlU64(kb.U32ToU64(hi), c32U64)))
		})
		kb.StoreU64(dstU64, outIdx, kb.LoadLocal(kb.TU64, packed))
	})
	return kb.EndMain()
}

// BuildIm2Col3x3F16 generates an NCHW 3x3 im2col kernel outputting [KPad, NPad] FP16 (u32 packed).
// Dispatch: gx = (KPad*(NPad/2) + 255) / 256, gy = 1, gz = 1.
func BuildIm2Col3x3F16() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 20, 24, 28, 32, 36, 40, 44, 48}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	colBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
	Cin := kb.LoadPC(2, kb.TU32)
	iH := kb.LoadPC(3, kb.TU32)
	iW := kb.LoadPC(4, kb.TU32)
	oH := kb.LoadPC(5, kb.TU32)
	oW := kb.LoadPC(6, kb.TU32)
	stride := kb.LoadPC(7, kb.TU32)
	pad := kb.LoadPC(8, kb.TU32)
	kPad := kb.LoadPC(9, kb.TU32)
	nPad := kb.LoadPC(10, kb.TU32)

	oHW := kb.IMul(oH, oW)
	kReal := kb.IMul(Cin, kb.M.ConstantU32(kb.TU32, 9))
	nPadHalf := kb.Shr(nPad, kb.C1)
	totalPairs := kb.IMul(kPad, nPadHalf)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, totalPairs), func() {
		rowIdx := kb.UDiv(gid, nPadHalf)
		cPair := kb.UMod(gid, nPadHalf)
		n0 := kb.Shl(cPair, kb.C1)

		v0 := kb.DeclareLocal(kb.TF32)
		v1 := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(v0, kb.CF0)
		kb.StoreLocal(v1, kb.CF0)

		kb.If(kb.ULt(rowIdx, kReal), func() {
			c9 := kb.M.ConstantU32(kb.TU32, 9)
			kIdx := kb.UMod(rowIdx, c9)
			ic := kb.UDiv(rowIdx, c9)
			kh := kb.UDiv(kIdx, kb.C3)
			kw := kb.UMod(kIdx, kb.C3)
			iHS := kb.S32ToS32(iH)
			iWS := kb.S32ToS32(iW)
			padS := kb.S32ToS32(pad)
			c0s := kb.M.ConstantS32(kb.TS32, 0)
			xChanBase := kb.IMul(ic, kb.IMul(iH, iW))

			loadOne := func(nIdx, dstVar uint32) {
				kb.If(kb.ULt(nIdx, oHW), func() {
					oh := kb.UDiv(nIdx, oW)
					ow := kb.UMod(nIdx, oW)
					ihS := kb.SSub(kb.S32ToS32(kb.IAdd(kb.IMul(oh, stride), kh)), padS)
					iwS := kb.SSub(kb.S32ToS32(kb.IAdd(kb.IMul(ow, stride), kw)), padS)
					inB := kb.LogAnd(
						kb.LogAnd(kb.SGe(ihS, c0s), kb.SLt(ihS, iHS)),
						kb.LogAnd(kb.SGe(iwS, c0s), kb.SLt(iwS, iWS)),
					)
					kb.If(inB, func() {
						ih := kb.S32ToU32(ihS)
						iw := kb.S32ToU32(iwS)
						kb.StoreLocal(dstVar, kb.LoadF32(xBuf, kb.IAdd(xChanBase, kb.IAdd(kb.IMul(ih, iW), iw))))
					})
				})
			}
			loadOne(n0, v0)
			loadOne(kb.IAdd(n0, kb.C1), v1)
		})
		kb.StoreU32(colBuf, gid, kb.PackHalf2x16(kb.LoadLocal(kb.TF32, v0), kb.LoadLocal(kb.TF32, v1)))
	})
	return kb.EndMain()
}

// buildCoopGEMMF16xF16 generates an FP16 CoopMat GEMM kernel.
// tileMode: 0 = 64x64 (localX=128), 1 = 128x128 (localX=256), 2 = 128x64 (localX=256), 3 = 64x128 (localX=256).
// When outF16 is true, writes packed FP16 [B, M, NPad]. When outEpi is also true, applies bias, activation,
// and optional FP16 residual add (requires N % 2 == 0).
func buildCoopGEMMF16xF16(tileMode int, splitK bool, outF16 bool, outEpi bool, inScale bool) []uint32 {
	var localX, tileMSize, tileNSize, subCount, hmCount, hnCount, smBStride, bLoads uint32
	switch tileMode {
	case 1: // 128x128
		localX = 256
		tileMSize = 128
		tileNSize = 128
		subCount = 8
		hmCount = 4
		hnCount = 2
		smBStride = 68 // 64 u32 (=128 fp16) + 4 u32 padding
		bLoads = 2
	case 2: // 128x64
		localX = 256
		tileMSize = 128
		tileNSize = 64
		subCount = 8
		hmCount = 2
		hnCount = 2
		smBStride = 36 // 32 u32 (=64 fp16) + 4 u32 padding
		bLoads = 1     // 32x64 fp16 = 256 uvec4 = 1 load/thread
	case 3: // 64x128 (4 accumulators/wave -> <=96 VGPR -> 16 W/SM!)
		localX = 256
		tileMSize = 64
		tileNSize = 128
		subCount = 8
		hmCount = 2
		hnCount = 2
		smBStride = 68 // 64 u32 (=128 fp16) + 4 u32 padding
		bLoads = 2     // 32x128 fp16 = 512 uvec4 = 2 loads/thread
	default: // 0: 64x64
		localX = 128
		tileMSize = 64
		tileNSize = 64
		subCount = 4
		hmCount = 2
		hnCount = 2
		smBStride = 36 // 32 u32 (=64 fp16) + 4 u32 padding
		bLoads = 2
	}

	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72}
	kb := NewKernelBuilder(localX, types, offsets, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapFloat16)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c16 := kb.C16
	c20 := kb.M.ConstantU32(kb.TU32, 20) // A stride in u32 (32 fp16 + 8 fp16 pad)
	c32 := kb.C32
	cTileM := kb.M.ConstantU32(kb.TU32, tileMSize)
	cTileN := kb.M.ConstantU32(kb.TU32, tileNSize)
	cSmBStride := kb.M.ConstantU32(kb.TU32, smBStride)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c16U64 := kb.M.ConstantU64(kb.TU64, 16)

	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)

	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)

	smALen := tileMSize * 20
	smBLen := 32 * smBStride
	smLen := max(smALen+smBLen, subCount*256)
	smem, ptrS := kb.DeclareWorkgroupU32(smLen)
	smBOff := kb.M.ConstantU32(kb.TU32, smALen)

	kb.BeginMain(localX)

	numAcc := hmCount * hnCount
	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	vC := make([]uint32, numAcc)
	for i := range vC {
		vC[i] = kb.DeclareFunctionVar(tPtrFnMatC)
		kb.M.Op(OpStore, vC[i], cNullC)
	}

	aAddr := kb.LoadPC(0, kb.TU64)
	bAddr := kb.LoadPC(1, kb.TU64)
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	cBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	M := kb.LoadPC(4, kb.TU32)
	N := kb.LoadPC(5, kb.TU32)
	KPad := kb.LoadPC(6, kb.TU32)
	NPad := kb.LoadPC(7, kb.TU32)
	strideA := kb.LoadPC(8, kb.TU32)
	strideB := kb.LoadPC(9, kb.TU32)
	strideC := kb.LoadPC(10, kb.TU32)
	biasMode := kb.LoadPC(11, kb.TU32)
	actMode := kb.LoadPC(12, kb.TU32)
	pcSplitK := kb.LoadPC(13, kb.TU32)
	resAddr := kb.LoadPC(14, kb.TU64)
	hasRes := kb.u64NonZero(resAddr)
	resBuf := kb.U64ToBuf(kb.PtrBufF32, resAddr)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	var subM, subN, subMInWG, subNInWG uint32
	switch tileMode {
	case 1: // 128x128: 2x4 subgroups of 64x32
		subM = kb.Shr(subID, kb.C2)
		subN = kb.BitAnd(subID, kb.C3)
		subMInWG = kb.Shl(subM, kb.C6)
		subNInWG = kb.Shl(subN, kb.C5)
	case 2: // 128x64: 4x2 subgroups of 32x32
		subM = kb.Shr(subID, kb.C1)
		subN = kb.BitAnd(subID, kb.C1)
		subMInWG = kb.Shl(subM, kb.C5)
		subNInWG = kb.Shl(subN, kb.C5)
	case 3: // 64x128: 2x4 subgroups of 32x32
		subM = kb.Shr(subID, kb.C2)
		subN = kb.BitAnd(subID, kb.C3)
		subMInWG = kb.Shl(subM, kb.C5)
		subNInWG = kb.Shl(subN, kb.C5)
	default: // 64x64: 2x2 subgroups of 32x32
		subM = kb.Shr(subID, kb.C1)
		subN = kb.BitAnd(subID, kb.C1)
		subMInWG = kb.Shl(subM, kb.C5)
		subNInWG = kb.Shl(subN, kb.C5)
	}

	// L2-friendly WG tile swizzling only on 128x128 (keeps 128x64 / 64x128 at <=96 VGPR / 16 W/SM).
	var tileM, tileN uint32
	if tileMode == 1 {
		wgXRaw := kb.WGIdX()
		wgYRaw := kb.WGIdY()
		numWGX := kb.UDiv(kb.IAdd(N, kb.ISub(cTileN, kb.C1)), cTileN)
		numWGY := kb.UDiv(kb.IAdd(M, kb.ISub(cTileM, kb.C1)), cTileM)
		linWG := kb.IAdd(kb.IMul(wgYRaw, numWGX), wgXRaw)
		const groupM = 4
		cGroupM := kb.M.ConstantU32(kb.TU32, groupM)
		wgPerGroup := kb.IMul(cGroupM, numWGX)
		groupIdx := kb.UDiv(linWG, wgPerGroup)
		firstWGY := kb.IMul(groupIdx, cGroupM)
		remY := kb.ISub(numWGY, firstWGY)
		curGroupM := kb.UMin(remY, cGroupM)
		inGroup := kb.UMod(linWG, wgPerGroup)
		swzY := kb.IAdd(firstWGY, kb.UMod(inGroup, curGroupM))
		swzX := kb.UDiv(inGroup, curGroupM)
		tileM = kb.IMul(swzY, cTileM)
		tileN = kb.IMul(swzX, cTileN)
	} else {
		tileM = kb.IMul(kb.WGIdY(), cTileM)
		tileN = kb.IMul(kb.WGIdX(), cTileN)
	}
	var batch, baseAV4, baseBV4, baseC, sk uint32
	if splitK {
		// SplitK encodes optional batch count in upper 16 bits: SplitK = (B<<16) | sk (B=0 means 1).
		// Output partial sums have layout [B, sk, M, N] with per-batch stride StrideC.
		wgZ := kb.WGIdZ()
		skCount := kb.BitAnd(pcSplitK, kb.M.ConstantU32(kb.TU32, 0xFFFF))
		bRaw := kb.Shr(pcSplitK, kb.C16)
		bCnt := kb.Select(kb.TU32, kb.INe(bRaw, kb.C0), bRaw, kb.C1)
		sk = kb.UDiv(wgZ, bCnt)
		batch = kb.UMod(wgZ, bCnt)
		baseAV4 = kb.C0
		baseBV4 = kb.IMul(batch, kb.Shr(strideB, kb.C3))
		baseC = kb.IAdd(kb.IMul(batch, strideC), kb.IMul(sk, kb.IMul(M, N)))
		pcSplitK = skCount
	} else {
		batch = kb.WGIdZ()
		baseAV4 = kb.IMul(batch, kb.Shr(strideA, kb.C3))
		baseBV4 = kb.IMul(batch, kb.Shr(strideB, kb.C3))
		baseC = kb.IMul(batch, strideC)
	}

	kPadDiv8 := kb.Shr(KPad, kb.C3)
	nPadDiv8 := kb.Shr(NPad, kb.C3)
	mMax := kb.ISub(M, kb.C1)
	nV4Max := kb.ISub(nPadDiv8, kb.C1)
	tileNV4 := kb.Shr(tileN, kb.C3)

	// Precompute branchless 128-bit LoadVec4U32 pointers outside K-loop.
	// A tile: tileMN x 32 FP16 = tileMN*4 uvec4 -> for 64x128 (tileM=64, localX=256) only 1 load/thread!
	aLoads := uint32(2)
	if tileMode == 3 {
		aLoads = 1
	}
	ldARow0 := kb.Shr(lid, kb.C2)        // 0..31 (64/128th) or 0..63 (128/256th)
	ldAColV4 := kb.BitAnd(lid, kb.C3)    // 0..3
	ldAColU32 := kb.Shl(ldAColV4, kb.C2) // 0, 4, 8, 12 u32
	var aRowBuf [2]uint32
	var smABase [2]uint32
	aStepRows := tileMSize / aLoads
	for r := uint32(0); r < aLoads; r++ {
		rLoc := kb.IAdd(ldARow0, kb.M.ConstantU32(kb.TU32, r*aStepRows))
		smABase[r] = kb.IAdd(kb.IMul(rLoc, c20), ldAColU32)
		safeM := kb.UMin(kb.IAdd(tileM, rLoc), mMax)
		offV4 := kb.IAdd(baseAV4, kb.IAdd(kb.IMul(safeM, kPadDiv8), ldAColV4))
		aRowBuf[r] = kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(aAddr, kb.IMulU64(kb.U32ToU64(offV4), c16U64)))
	}

	// B tile: 32 x tileNSize FP16 = 32*(tileNSize/8) uvec4 -> localX threads x bLoads loads!
	var bShift, bMask uint32
	if tileNSize == 128 {
		bShift, bMask = kb.C4, 15 // 16 uvec4/row -> 256/16 = 16 rows/step
	} else {
		bShift, bMask = kb.C3, 7 // 8 uvec4/row -> 128/8 = 16 rows/step or 256/8 = 32 rows/step
	}
	ldBRow0 := kb.Shr(lid, bShift)
	ldBColV4 := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, bMask))
	ldBColU32 := kb.Shl(ldBColV4, kb.C2)
	safeBNV4 := kb.UMin(kb.IAdd(tileNV4, ldBColV4), nV4Max)
	bBaseAddr := kb.IAddU64(bAddr, kb.IMulU64(kb.U32ToU64(kb.IAdd(baseBV4, safeBNV4)), c16U64))
	bColBuf := kb.U64ToBuf(kb.PtrBufVec4U32, bBaseAddr)
	var smBBase [2]uint32
	for r := uint32(0); r < bLoads; r++ {
		rLoc := kb.IAdd(ldBRow0, kb.M.ConstantU32(kb.TU32, r*16))
		smBBase[r] = kb.IAdd(smBOff, kb.IAdd(kb.IMul(rLoc, cSmBStride), ldBColU32))
	}
	bRow0OffV4 := kb.IMul(ldBRow0, nPadDiv8)
	bStep16V4 := kb.Shl(nPadDiv8, kb.C4)

	// Shared memory base pointers for CoopMat loads.
	ptrA := make([][2]uint32, hmCount)
	for hm := uint32(0); hm < hmCount; hm++ {
		mOff := kb.IMul(kb.IAdd(subMInWG, kb.M.ConstantU32(kb.TU32, hm*16)), c20)
		for ks := uint32(0); ks < 2; ks++ {
			ptrA[hm][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrS, ptrA[hm][ks], smem, kb.IAdd(mOff, kb.M.ConstantU32(kb.TU32, ks*8)))
		}
	}
	ptrB := make([][2]uint32, hnCount)
	for hn := uint32(0); hn < hnCount; hn++ {
		nColU32 := kb.IAdd(kb.Shr(subNInWG, kb.C1), kb.M.ConstantU32(kb.TU32, hn*8))
		for ks := uint32(0); ks < 2; ks++ {
			ptrB[hn][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrS, ptrB[hn][ks], smem, kb.IAdd(smBOff, kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, ks*16), cSmBStride), nColU32)))
		}
	}

	emitWMMA := func() {
		cReg := make([]uint32, numAcc)
		for i := range cReg {
			cReg[i] = kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, cReg[i], vC[i])
		}
		// Stream a[hm] one row-tile at a time to lower VGPR pressure and raise occupancy.
		for ks := uint32(0); ks < 2; ks++ {
			b0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b0, ptrB[0][ks], cRowMajor, cSmBStride, MemAccessNonPrivatePointer)
			b1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b1, ptrB[1][ks], cRowMajor, cSmBStride, MemAccessNonPrivatePointer)
			for hm := uint32(0); hm < hmCount; hm++ {
				a := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a, ptrA[hm][ks], cRowMajor, c20, MemAccessNonPrivatePointer)
				n0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n0, a, b0, cReg[hm*2])
				n1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n1, a, b1, cReg[hm*2+1])
				cReg[hm*2], cReg[hm*2+1] = n0, n1
			}
		}
		for i := range cReg {
			kb.M.Op(OpStore, vC[i], cReg[i])
		}
	}

	var kStart, kEnd uint32
	if splitK {
		nBlocks := kb.Shr(KPad, kb.C5)
		bStart := kb.UDiv(kb.IMul(sk, nBlocks), pcSplitK)
		bEnd := kb.UDiv(kb.IMul(kb.IAdd(sk, kb.C1), nBlocks), pcSplitK)
		kStart = kb.Shl(bStart, kb.C5)
		kEnd = kb.Shl(bEnd, kb.C5)
	} else {
		kStart = kb.C0
		kEnd = KPad
	}

	storeBV4 := func(slot uint32, kBase, v4 uint32) {
		if !inScale {
			kb.storeV4U32ToLDS(smem, ptrS, smBBase[slot], v4)
			return
		}
		// Fuse SE ChanMul: resBuf holds [B, KPad] FP32 channel scale when splitK && inScale.
		kRow := kb.IAdd(kBase, kb.IAdd(ldBRow0, kb.M.ConstantU32(kb.TU32, slot*16)))
		sK := kb.LoadF32(resBuf, kb.IAdd(kb.IMul(batch, KPad), kRow))
		for w := uint32(0); w < 4; w++ {
			lo, hi := kb.unpackHalf2(kb.Extract(kb.TU32, v4, w))
			packed := kb.PackHalf2x16(kb.FMul(lo, sK), kb.FMul(hi, sK))
			kb.StoreSharedU32(smem, ptrS, kb.IAdd(smBBase[slot], kb.M.ConstantU32(kb.TU32, w)), packed)
		}
	}

	kb.If(kb.ULt(kStart, kEnd), func() {
		// Prologue: load first K=32 tile into LDS.
		kStartV4 := kb.Shr(kStart, kb.C3)
		bBaseStart := kb.IAdd(kb.IMul(kStart, nPadDiv8), bRow0OffV4)
		for r := uint32(0); r < aLoads; r++ {
			kb.storeV4U32ToLDS(smem, ptrS, smABase[r], kb.LoadVec4U32(aRowBuf[r], kStartV4))
		}
		storeBV4(0, kStart, kb.LoadVec4U32(bColBuf, bBaseStart))
		if bLoads == 2 {
			storeBV4(1, kStart, kb.LoadVec4U32(bColBuf, kb.IAdd(bBaseStart, bStep16V4)))
		}
		kb.WorkgroupBarrier()

		// VGPR double-buffered K-loop: prefetch next tile overlapped with current WMMAs.
		kb.ForU32(kb.IAdd(kStart, c32), kEnd, c32, func(kNext uint32) {
			kNextV4 := kb.Shr(kNext, kb.C3)
			bBaseNext := kb.IAdd(kb.IMul(kNext, nPadDiv8), bRow0OffV4)
			pA0 := kb.LoadVec4U32(aRowBuf[0], kNextV4)
			var pA1 uint32
			if aLoads == 2 {
				pA1 = kb.LoadVec4U32(aRowBuf[1], kNextV4)
			}
			pB0 := kb.LoadVec4U32(bColBuf, bBaseNext)
			var pB1 uint32
			if bLoads == 2 {
				pB1 = kb.LoadVec4U32(bColBuf, kb.IAdd(bBaseNext, bStep16V4))
			}
			emitWMMA()
			kb.WorkgroupBarrier()
			kb.storeV4U32ToLDS(smem, ptrS, smABase[0], pA0)
			if aLoads == 2 {
				kb.storeV4U32ToLDS(smem, ptrS, smABase[1], pA1)
			}
			storeBV4(0, kNext, pB0)
			if bLoads == 2 {
				storeBV4(1, kNext, pB1)
			}
			kb.WorkgroupBarrier()
		})
		emitWMMA()
	})
	kb.WorkgroupBarrier()

	// Epilogue aliasing smemC onto smem[0 .. subCount*256) via per-subgroup slice.
	subCBase := kb.IMul(subID, c256)
	ptrSubC := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrS, ptrSubC, smem, subCBase)

	cU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
	for hm := uint32(0); hm < hmCount; hm++ {
		for hn := uint32(0); hn < hnCount; hn++ {
			ci := hm*hnCount + hn
			mat := kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, mat, vC[ci])
			kb.M.Op(OpCooperativeMatrixStoreKHR, ptrSubC, mat, cRowMajor, c16, MemAccessNonPrivatePointer)
			kb.SubgroupBarrier()

			if outF16 {
				// Coalesced FP16 pair stores into [B, M, NPad] FP16 (u32 packed).
				nPadHalf := kb.Shr(NPad, kb.C1)
				baseCU32 := kb.Shr(baseC, kb.C1)
				resU32Buf := kb.U64ToBuf(kb.PtrBufU32, resAddr)
				kb.ForU32DontUnroll(kb.C0, kb.M.ConstantU32(kb.TU32, 4), kb.C1, func(e uint32) {
					pairIdx := kb.IAdd(kb.Shl(e, kb.C5), lane) // 0..127 pairs in 16x16 tile
					lr := kb.Shr(pairIdx, kb.C3)               // 0..15
					lcPair := kb.BitAnd(pairIdx, kb.C7)        // 0..7
					lc0 := kb.Shl(lcPair, kb.C1)               // 0,2,4,...,14
					mGlob := kb.IAdd(tileM, kb.IAdd(subMInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), lr)))
					nGlob := kb.IAdd(tileN, kb.IAdd(subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), lc0)))
					nLimit := NPad
					if outEpi {
						nLimit = N
					}
					kb.If(kb.LogAnd(kb.ULt(mGlob, M), kb.ULt(nGlob, nLimit)), func() {
						smOff0 := kb.IAdd(subCBase, kb.IAdd(kb.Shl(lr, kb.C4), lc0))
						v0 := kb.U32BitsToF32(kb.LoadSharedU32(smem, ptrS, smOff0))
						v1 := kb.U32BitsToF32(kb.LoadSharedU32(smem, ptrS, kb.IAdd(smOff0, kb.C1)))
						dstIdx := kb.IAdd(baseCU32, kb.IAdd(kb.IMul(mGlob, nPadHalf), kb.Shr(nGlob, kb.C1)))
						if outEpi {
							a0 := kb.DeclareLocal(kb.TF32)
							a1 := kb.DeclareLocal(kb.TF32)
							kb.StoreLocal(a0, v0)
							kb.StoreLocal(a1, v1)
							kb.If(kb.IEq(biasMode, kb.C1), func() {
								bv := kb.LoadF32(biasBuf, mGlob)
								kb.StoreLocal(a0, kb.FAdd(kb.LoadLocal(kb.TF32, a0), bv))
								kb.StoreLocal(a1, kb.FAdd(kb.LoadLocal(kb.TF32, a1), bv))
							})
							kb.If(kb.IEq(biasMode, kb.C2), func() {
								kb.StoreLocal(a0, kb.FAdd(kb.LoadLocal(kb.TF32, a0), kb.LoadF32(biasBuf, nGlob)))
								kb.StoreLocal(a1, kb.FAdd(kb.LoadLocal(kb.TF32, a1), kb.LoadF32(biasBuf, kb.IAdd(nGlob, kb.C1))))
							})
							o0 := kb.DeclareLocal(kb.TF32)
							o1 := kb.DeclareLocal(kb.TF32)
							kb.StoreLocal(o0, kb.applyActivation(kb.LoadLocal(kb.TF32, a0), actMode))
							kb.StoreLocal(o1, kb.applyActivation(kb.LoadLocal(kb.TF32, a1), actMode))
							kb.If(hasRes, func() {
								r0, r1 := kb.unpackHalf2(kb.LoadU32(resU32Buf, dstIdx))
								kb.StoreLocal(o0, kb.FAdd(kb.LoadLocal(kb.TF32, o0), r0))
								kb.StoreLocal(o1, kb.FAdd(kb.LoadLocal(kb.TF32, o1), r1))
							})
							v0 = kb.LoadLocal(kb.TF32, o0)
							v1 = kb.LoadLocal(kb.TF32, o1)
						}
						packed := kb.PackHalf2x16(v0, v1)
						kb.StoreU32(cU32Buf, dstIdx, packed)
					})
				})
			} else {
				kb.ForU32DontUnroll(kb.C0, kb.M.ConstantU32(kb.TU32, 8), kb.C1, func(e uint32) {
					idx256 := kb.IAdd(kb.Shl(e, kb.C5), lane)
					lr := kb.Shr(idx256, kb.C4)
					lc := kb.BitAnd(idx256, c15)
					mGlob := kb.IAdd(tileM, kb.IAdd(subMInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), lr)))
					nGlob := kb.IAdd(tileN, kb.IAdd(subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), lc)))
					kb.If(kb.LogAnd(kb.ULt(mGlob, M), kb.ULt(nGlob, N)), func() {
						v := kb.U32BitsToF32(kb.LoadSharedU32(smem, ptrS, kb.IAdd(subCBase, idx256)))
						if splitK {
							kb.StoreF32(cBuf, kb.IAdd(baseC, kb.IAdd(kb.IMul(mGlob, N), nGlob)), v)
						} else {
							acc := kb.DeclareLocal(kb.TF32)
							kb.StoreLocal(acc, v)
							kb.If(kb.IEq(biasMode, kb.C1), func() {
								kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(biasBuf, mGlob)))
							})
							kb.If(kb.IEq(biasMode, kb.C2), func() {
								kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(biasBuf, nGlob)))
							})
							outV := kb.DeclareLocal(kb.TF32)
							kb.StoreLocal(outV, kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
							cIdx := kb.IAdd(baseC, kb.IAdd(kb.IMul(mGlob, N), nGlob))
							kb.If(hasRes, func() {
								kb.StoreLocal(outV, kb.FAdd(kb.LoadLocal(kb.TF32, outV), kb.LoadF32(resBuf, cIdx)))
							})
							kb.StoreF32(cBuf, cIdx, kb.LoadLocal(kb.TF32, outV))
						}
					})
				})
			}
			if ci < numAcc-1 {
				kb.SubgroupBarrier()
			}
		}
	}
	return kb.EndMain()
}

// BuildCoopGEMMF16xF16_64x64 generates a 64x64x32 Wave32 FP16 CoopMat GEMM with 128-bit loads.
func BuildCoopGEMMF16xF16_64x64() []uint32 {
	return buildCoopGEMMF16xF16(0, false, false, false, false)
}

// BuildCoopGEMMF16xF16_128x128 generates a 128x128x32 Wave32 FP16 CoopMat GEMM with 128-bit loads.
func BuildCoopGEMMF16xF16_128x128() []uint32 {
	return buildCoopGEMMF16xF16(1, false, false, false, false)
}

// BuildCoopGEMMF16xF16_128x64 generates a 128x64x32 Wave32 FP16 CoopMat GEMM with 128-bit loads.
func BuildCoopGEMMF16xF16_128x64() []uint32 {
	return buildCoopGEMMF16xF16(2, false, false, false, false)
}

// BuildCoopGEMMF16xF16_64x128 generates a 64x128x32 Wave32 FP16 CoopMat GEMM.
func BuildCoopGEMMF16xF16_64x128() []uint32 {
	return buildCoopGEMMF16xF16(3, false, false, false, false)
}

// BuildCoopGEMMF16xF16_64x64_OutF16 outputs packed FP16 [B, M, NPad] without bias/act.
func BuildCoopGEMMF16xF16_64x64_OutF16() []uint32 {
	return buildCoopGEMMF16xF16(0, false, true, false, false)
}

// BuildCoopGEMMF16xF16_64x128_OutF16 outputs packed FP16 [B, M, NPad] without bias/act.
func BuildCoopGEMMF16xF16_64x128_OutF16() []uint32 {
	return buildCoopGEMMF16xF16(3, false, true, false, false)
}

// BuildCoopGEMMF16xF16_128x128_OutF16 outputs packed FP16 [B, M, NPad] without bias/act.
func BuildCoopGEMMF16xF16_128x128_OutF16() []uint32 {
	return buildCoopGEMMF16xF16(1, false, true, false, false)
}

// BuildCoopGEMMF16xF16_64x64_OutF16Epi outputs packed FP16 [B, M, NPad] with bias/act/FP16 residual.
func BuildCoopGEMMF16xF16_64x64_OutF16Epi() []uint32 {
	return buildCoopGEMMF16xF16(0, false, true, true, false)
}

// BuildCoopGEMMF16xF16_128x128_OutF16Epi outputs packed FP16 [B, M, NPad] with bias/act/FP16 residual.
func BuildCoopGEMMF16xF16_128x128_OutF16Epi() []uint32 {
	return buildCoopGEMMF16xF16(1, false, true, true, false)
}

// BuildCoopGEMMF16xF16_128x64_OutF16Epi outputs packed FP16 [B, M, NPad] with bias/act/FP16 residual.
func BuildCoopGEMMF16xF16_128x64_OutF16Epi() []uint32 {
	return buildCoopGEMMF16xF16(2, false, true, true, false)
}

// BuildCoopGEMMF16xF16_64x128_OutF16Epi outputs packed FP16 [B, M, NPad] with bias/act/FP16 residual.
func BuildCoopGEMMF16xF16_64x128_OutF16Epi() []uint32 {
	return buildCoopGEMMF16xF16(3, false, true, true, false)
}

// BuildCoopGEMMF16xF16SplitK_64x64 generates a 64x64x32 Split-K Wave32 FP16 CoopMat GEMM.
// Writes raw FP32 partial outputs [SplitK, M, N] without bias or activation.
func BuildCoopGEMMF16xF16SplitK_64x64() []uint32 {
	return buildCoopGEMMF16xF16(0, true, false, false, false)
}

// BuildCoopGEMMF16xF16SplitK_64x64_InScale fuses SE channel scale B[k,n] *= scale[batch*K+k]
// (passed via AddrRes) into the Split-K FP16 CoopMat GEMM prologue and K-loop.
func BuildCoopGEMMF16xF16SplitK_64x64_InScale() []uint32 {
	return buildCoopGEMMF16xF16(0, true, false, false, true)
}

// BuildRowGEMVF16 generates a coalesced M == 1 row-vector-matrix product over FP16 A/B -> FP32 C.
// Dispatch: gx = (N+255)/256, gy = 1, gz = 1, local_size_x = 256.
func BuildRowGEMVF16() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	aBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	cBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	N := kb.LoadPC(4, kb.TU32)
	KPad := kb.LoadPC(5, kb.TU32)
	NPad := kb.LoadPC(6, kb.TU32)
	hasBias := kb.LoadPC(7, kb.TU32)
	actMode := kb.LoadPC(8, kb.TU32)

	n := kb.GIdX()
	kb.If(kb.ULt(n, N), func() {
		nPair := kb.Shr(n, kb.C1)
		isHi := kb.INe(kb.BitAnd(n, kb.C1), kb.C0)
		nPadHalf := kb.Shr(NPad, kb.C1)
		kPadHalf := kb.Shr(KPad, kb.C1)

		sum := kb.ForU32Accum(kb.C0, kPadHalf, kb.C1, kb.CF0, func(kp, acc uint32) uint32 {
			a0, a1 := kb.unpackHalf2(kb.LoadU32(aBuf, kp))
			k0 := kb.Shl(kp, kb.C1)
			r0 := kb.IAdd(kb.IMul(k0, nPadHalf), nPair)
			r1 := kb.IAdd(r0, nPadHalf)
			b0l, b0h := kb.unpackHalf2(kb.LoadU32(bBuf, r0))
			b1l, b1h := kb.unpackHalf2(kb.LoadU32(bBuf, r1))
			b0 := kb.Select(kb.TF32, isHi, b0h, b0l)
			b1 := kb.Select(kb.TF32, isHi, b1h, b1l)
			return kb.FMA(a1, b1, kb.FMA(a0, b0, acc))
		})
		accV := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(accV, sum)
		kb.If(kb.INe(hasBias, kb.C0), func() {
			kb.StoreLocal(accV, kb.FAdd(kb.LoadLocal(kb.TF32, accV), kb.LoadF32(biasBuf, kb.C0)))
		})
		kb.StoreF32(cBuf, n, kb.applyActivation(kb.LoadLocal(kb.TF32, accV), actMode))
	})
	return kb.EndMain()
}

// BuildGEMV generates a Wave32 subgroup-reduction FP32 GEMV kernel for N == 1 (e.g. SE blocks).
// Dispatch: gx = M, gy = 1, gz = 1, local_size_x = 64 (reqSubgroupSize = 32).
func BuildGEMV() []uint32 {
	const localX = 64
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(localX, types, offsets, true)
	smem, ptrS := kb.DeclareWorkgroupF32(2)
	kb.BeginMain(localX)

	aBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	M := kb.LoadPC(4, kb.TU32)
	K := kb.LoadPC(5, kb.TU32)
	hasBias := kb.LoadPC(6, kb.TU32)
	actMode := kb.LoadPC(7, kb.TU32)

	m := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	c64 := kb.M.ConstantU32(kb.TU32, 64)

	kb.If(kb.ULt(m, M), func() {
		rowBase := kb.IMul(m, K)
		part := kb.ForU32Accum(lid, K, c64, kb.CF0, func(k, acc uint32) uint32 {
			return kb.FMA(kb.LoadF32(aBuf, kb.IAdd(rowBase, k)), kb.LoadF32(xBuf, k), acc)
		})
		sSum := kb.SubgroupFAdd(part)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedF32(smem, ptrS, subID, sSum)
		})
	})
	kb.WorkgroupBarrier()
	kb.If(kb.LogAnd(kb.ULt(m, M), kb.IEq(lid, kb.C0)), func() {
		total := kb.FAdd(kb.LoadSharedF32(smem, ptrS, kb.C0), kb.LoadSharedF32(smem, ptrS, kb.C1))
		acc := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(acc, total)
		kb.If(kb.INe(hasBias, kb.C0), func() {
			kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(biasBuf, m)))
		})
		outV := kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode)
		kb.StoreF32(yBuf, m, outV)
	})
	return kb.EndMain()
}

// BuildGEMVVec4 generates a 128-bit LoadVec4F32 Wave32 subgroup-reduction GEMV kernel
// for N == 1 and K % 4 == 0 (16B-aligned A and X).
// Dispatch: gx = M, gy = 1, gz = 1, local_size_x = 256, reqSubgroupSize = 32.
func BuildGEMVVec4() []uint32 {
	const localX = 256
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(localX, types, offsets, true)
	smem, ptrS := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	aV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	M := kb.LoadPC(4, kb.TU32)
	K := kb.LoadPC(5, kb.TU32)
	hasBias := kb.LoadPC(6, kb.TU32)
	actMode := kb.LoadPC(7, kb.TU32)

	m := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	k4 := kb.Shr(K, kb.C2)

	kb.If(kb.ULt(m, M), func() {
		rowBase := kb.IMul(m, k4)
		part := kb.ForU32Accum(lid, k4, c256, kb.CF0, func(i, acc uint32) uint32 {
			av := kb.LoadVec4F32(aV4, kb.IAdd(rowBase, i))
			xv := kb.LoadVec4F32(xV4, i)
			a := kb.FMA(kb.Extract(kb.TF32, av, 0), kb.Extract(kb.TF32, xv, 0), acc)
			a = kb.FMA(kb.Extract(kb.TF32, av, 1), kb.Extract(kb.TF32, xv, 1), a)
			a = kb.FMA(kb.Extract(kb.TF32, av, 2), kb.Extract(kb.TF32, xv, 2), a)
			return kb.FMA(kb.Extract(kb.TF32, av, 3), kb.Extract(kb.TF32, xv, 3), a)
		})
		sSum := kb.SubgroupFAdd(part)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedF32(smem, ptrS, subID, sSum)
		})
	})
	kb.WorkgroupBarrier()
	kb.If(kb.LogAnd(kb.ULt(m, M), kb.IEq(lid, kb.C0)), func() {
		total := kb.LoadSharedF32(smem, ptrS, kb.C0)
		for k := uint32(1); k < 8; k++ {
			total = kb.FAdd(total, kb.LoadSharedF32(smem, ptrS, kb.M.ConstantU32(kb.TU32, k)))
		}
		acc := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(acc, total)
		kb.If(kb.INe(hasBias, kb.C0), func() {
			kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(biasBuf, m)))
		})
		kb.StoreF32(yBuf, m, kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
	})
	return kb.EndMain()
}

// BuildGEMVVec4Wave32 generates a single-wave 128-bit LoadVec4F32 GEMV kernel with
// zero LDS and zero barriers (ideal for N == 1 and small K <= 256, K % 4 == 0).
// Dispatch: gx = M, gy = 1, gz = 1, local_size_x = 32, reqSubgroupSize = 32.
func BuildGEMVVec4Wave32() []uint32 {
	const localX = 32
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(localX, types, offsets, true)
	kb.BeginMain(localX)

	aV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	M := kb.LoadPC(4, kb.TU32)
	K := kb.LoadPC(5, kb.TU32)
	hasBias := kb.LoadPC(6, kb.TU32)
	actMode := kb.LoadPC(7, kb.TU32)

	m := kb.WGIdX()
	lane := kb.SubLane()
	c32 := kb.C32
	k4 := kb.Shr(K, kb.C2)

	kb.If(kb.ULt(m, M), func() {
		rowBase := kb.IMul(m, k4)
		part := kb.ForU32Accum(lane, k4, c32, kb.CF0, func(i, acc uint32) uint32 {
			av := kb.LoadVec4F32(aV4, kb.IAdd(rowBase, i))
			xv := kb.LoadVec4F32(xV4, i)
			a := kb.FMA(kb.Extract(kb.TF32, av, 0), kb.Extract(kb.TF32, xv, 0), acc)
			a = kb.FMA(kb.Extract(kb.TF32, av, 1), kb.Extract(kb.TF32, xv, 1), a)
			a = kb.FMA(kb.Extract(kb.TF32, av, 2), kb.Extract(kb.TF32, xv, 2), a)
			return kb.FMA(kb.Extract(kb.TF32, av, 3), kb.Extract(kb.TF32, xv, 3), a)
		})
		total := kb.SubgroupFAdd(part)
		kb.If(kb.IEq(lane, kb.C0), func() {
			acc := kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(acc, total)
			kb.If(kb.INe(hasBias, kb.C0), func() {
				kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(biasBuf, m)))
			})
			kb.StoreF32(yBuf, m, kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
		})
	})
	return kb.EndMain()
}

// buildGEMVVec4F16 generates a 128-bit LoadVec4U32 (8 FP16 weights per load) GEMV kernel
// with FP32 activations and FP32 accumulation for N == 1 and K % 8 == 0.
// Uses LDS tree reduction without subgroup ops (avoids RADV's 96-VGPR subgroup floor -> W/SM=32).
//   - multiRow=false: 1 row/WG, local_size_x = 128 (for K > 256). Dispatch: gx = M.
//   - multiRow=true:  4 rows/WG (32 threads/row), local_size_x = 128 (for K <= 256). Dispatch: gx = (M+3)/4.
func buildGEMVVec4F16(multiRow bool) []uint32 {
	const localX = uint32(128)
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(localX, types, offsets, false)
	smem, ptrS := kb.DeclareWorkgroupF32(localX)
	kb.BeginMain(localX)

	aV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64))
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	M := kb.LoadPC(4, kb.TU32)
	K := kb.LoadPC(5, kb.TU32)
	hasBias := kb.LoadPC(6, kb.TU32)
	actMode := kb.LoadPC(7, kb.TU32)

	lid := kb.LocalIdx()
	k8 := kb.Shr(K, kb.C3)

	var m, start, step, lane uint32
	if multiRow {
		rowInWG := kb.Shr(lid, kb.C5) // 0..3
		lane = kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 31))
		m = kb.IAdd(kb.Shl(kb.WGIdX(), kb.C2), rowInWG)
		start = lane
		step = kb.C32
	} else {
		lane = lid
		m = kb.WGIdX()
		start = lid
		step = kb.M.ConstantU32(kb.TU32, localX)
	}

	part := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(part, kb.CF0)
	kb.If(kb.ULt(m, M), func() {
		rowBase := kb.IMul(m, k8)
		s := kb.ForU32Accum(start, k8, step, kb.CF0, func(i, acc uint32) uint32 {
			av := kb.LoadVec4U32(aV4, kb.IAdd(rowBase, i))
			i2 := kb.Shl(i, kb.C1)
			xv0 := kb.LoadVec4F32(xV4, i2)
			xv1 := kb.LoadVec4F32(xV4, kb.IAdd(i2, kb.C1))
			w0, w1 := kb.unpackHalf2(kb.Extract(kb.TU32, av, 0))
			w2, w3 := kb.unpackHalf2(kb.Extract(kb.TU32, av, 1))
			w4, w5 := kb.unpackHalf2(kb.Extract(kb.TU32, av, 2))
			w6, w7 := kb.unpackHalf2(kb.Extract(kb.TU32, av, 3))
			a := kb.FMA(w0, kb.Extract(kb.TF32, xv0, 0), acc)
			a = kb.FMA(w1, kb.Extract(kb.TF32, xv0, 1), a)
			a = kb.FMA(w2, kb.Extract(kb.TF32, xv0, 2), a)
			a = kb.FMA(w3, kb.Extract(kb.TF32, xv0, 3), a)
			a = kb.FMA(w4, kb.Extract(kb.TF32, xv1, 0), a)
			a = kb.FMA(w5, kb.Extract(kb.TF32, xv1, 1), a)
			a = kb.FMA(w6, kb.Extract(kb.TF32, xv1, 2), a)
			return kb.FMA(w7, kb.Extract(kb.TF32, xv1, 3), a)
		})
		kb.StoreLocal(part, s)
	})
	kb.StoreSharedF32(smem, ptrS, lid, kb.LoadLocal(kb.TF32, part))
	kb.WorkgroupBarrier()

	initStride := uint32(localX / 2)
	if multiRow {
		initStride = 16
	}
	for stride := initStride; stride >= 1; stride >>= 1 {
		cs := kb.M.ConstantU32(kb.TU32, stride)
		kb.If(kb.ULt(lane, cs), func() {
			s := kb.FAdd(kb.LoadSharedF32(smem, ptrS, lid), kb.LoadSharedF32(smem, ptrS, kb.IAdd(lid, cs)))
			kb.StoreSharedF32(smem, ptrS, lid, s)
		})
		if stride > 1 {
			kb.WorkgroupBarrier()
		}
	}
	kb.If(kb.LogAnd(kb.ULt(m, M), kb.IEq(lane, kb.C0)), func() {
		acc := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(acc, kb.LoadSharedF32(smem, ptrS, lid))
		kb.If(kb.INe(hasBias, kb.C0), func() {
			kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(biasBuf, m)))
		})
		kb.StoreF32(yBuf, m, kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
	})
	return kb.EndMain()
}

// BuildGEMVVec4F16 uses 256 threads/row with 8 FP16 weights per LoadVec4U32 (for K > 256, K % 8 == 0).
func BuildGEMVVec4F16() []uint32 {
	const localX = uint32(256)
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(localX, types, offsets, true)
	smem, ptrS := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	aV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64))
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	M := kb.LoadPC(4, kb.TU32)
	K := kb.LoadPC(5, kb.TU32)
	hasBias := kb.LoadPC(6, kb.TU32)
	actMode := kb.LoadPC(7, kb.TU32)

	m := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	k8 := kb.Shr(K, kb.C3)
	step := kb.M.ConstantU32(kb.TU32, localX)

	kb.If(kb.ULt(m, M), func() {
		rowBase := kb.IMul(m, k8)
		s := kb.ForU32Accum(lid, k8, step, kb.CF0, func(i, acc uint32) uint32 {
			av := kb.LoadVec4U32(aV4, kb.IAdd(rowBase, i))
			i2 := kb.Shl(i, kb.C1)
			xv0 := kb.LoadVec4F32(xV4, i2)
			xv1 := kb.LoadVec4F32(xV4, kb.IAdd(i2, kb.C1))
			w0, w1 := kb.unpackHalf2(kb.Extract(kb.TU32, av, 0))
			w2, w3 := kb.unpackHalf2(kb.Extract(kb.TU32, av, 1))
			w4, w5 := kb.unpackHalf2(kb.Extract(kb.TU32, av, 2))
			w6, w7 := kb.unpackHalf2(kb.Extract(kb.TU32, av, 3))
			a := kb.FMA(w0, kb.Extract(kb.TF32, xv0, 0), acc)
			a = kb.FMA(w1, kb.Extract(kb.TF32, xv0, 1), a)
			a = kb.FMA(w2, kb.Extract(kb.TF32, xv0, 2), a)
			a = kb.FMA(w3, kb.Extract(kb.TF32, xv0, 3), a)
			a = kb.FMA(w4, kb.Extract(kb.TF32, xv1, 0), a)
			a = kb.FMA(w5, kb.Extract(kb.TF32, xv1, 1), a)
			a = kb.FMA(w6, kb.Extract(kb.TF32, xv1, 2), a)
			return kb.FMA(w7, kb.Extract(kb.TF32, xv1, 3), a)
		})
		sSum := kb.SubgroupFAdd(s)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedF32(smem, ptrS, subID, sSum)
		})
	})
	kb.WorkgroupBarrier()
	kb.If(kb.LogAnd(kb.ULt(m, M), kb.IEq(lid, kb.C0)), func() {
		total := kb.LoadSharedF32(smem, ptrS, kb.C0)
		for k := uint32(1); k < 8; k++ {
			total = kb.FAdd(total, kb.LoadSharedF32(smem, ptrS, kb.M.ConstantU32(kb.TU32, k)))
		}
		acc := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(acc, total)
		kb.If(kb.INe(hasBias, kb.C0), func() {
			kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(biasBuf, m)))
		})
		kb.StoreF32(yBuf, m, kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
	})
	return kb.EndMain()
}

// BuildGEMVVec4Wave32F16 packs 4 rows per 128-thread WG (32 threads/row) without subgroup ops (for K <= 256, K % 8 == 0).
// Dispatch: gx = (M+3)/4, gy = 1, gz = 1, local_size_x = 128.
func BuildGEMVVec4Wave32F16() []uint32 {
	return buildGEMVVec4F16(true)
}
