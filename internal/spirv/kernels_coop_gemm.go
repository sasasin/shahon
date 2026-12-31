package spirv

// Activation modes supported by fused kernels.
const (
	ActNone    uint32 = 0
	ActSiLU    uint32 = 1
	ActGELU    uint32 = 2
	ActSigmoid uint32 = 3
)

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
	for wi := range uint32(4) {
		kb.StoreSharedU32(arr, ptrT, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, wi)), kb.Extract(kb.TU32, uv4, wi))
	}
}

type coopGEMMF16Cfg struct {
	tileMode                                                            int
	splitK, outF16, outEpi, inScale                                     bool
	localX, tileMSize, tileNSize, subCount, hmCount, hnCount, smBStride uint32
	bLoads, aLoads                                                      uint32
}

func newCoopGEMMF16Cfg(tileMode int, splitK, outF16, outEpi, inScale bool) coopGEMMF16Cfg {
	cfg := coopGEMMF16Cfg{tileMode: tileMode, splitK: splitK, outF16: outF16, outEpi: outEpi, inScale: inScale}
	switch tileMode {
	case 1:
		cfg.localX, cfg.tileMSize, cfg.tileNSize, cfg.subCount = 256, 128, 128, 8
		cfg.hmCount, cfg.hnCount, cfg.smBStride, cfg.bLoads = 4, 2, 68, 2
	case 2:
		cfg.localX, cfg.tileMSize, cfg.tileNSize, cfg.subCount = 256, 128, 64, 8
		cfg.hmCount, cfg.hnCount, cfg.smBStride, cfg.bLoads = 2, 2, 36, 1
	case 3:
		cfg.localX, cfg.tileMSize, cfg.tileNSize, cfg.subCount = 256, 64, 128, 8
		cfg.hmCount, cfg.hnCount, cfg.smBStride, cfg.bLoads = 2, 2, 68, 2
	default:
		cfg.localX, cfg.tileMSize, cfg.tileNSize, cfg.subCount = 128, 64, 64, 4
		cfg.hmCount, cfg.hnCount, cfg.smBStride, cfg.bLoads = 2, 2, 36, 2
	}
	cfg.aLoads = 2
	if tileMode == 3 {
		cfg.aLoads = 1
	}
	return cfg
}

type coopGEMMF16State struct {
	cfg                                                  coopGEMMF16Cfg
	kb                                                   *KernelBuilder
	c15, c16, c20, c32, cTileM, cTileN, cSmBStride, c256 uint32
	c16U64, cRowMajor, tMatA, tMatB, tMatC               uint32
	smem, ptrS, smBOff                                   uint32
	numAcc                                               uint32
	vC                                                   []uint32
	aAddr, bAddr, biasBuf, cBuf                          uint32
	M, N, KPad, NPad, strideA, strideB, strideC          uint32
	biasMode, actMode, pcSplitK, resAddr, hasRes, resBuf uint32
	lid, lane, subID, subMInWG, subNInWG, tileM, tileN   uint32
	batch, baseAV4, baseBV4, baseC, sk                   uint32
	nPadDiv8, ldBRow0, bRow0OffV4, bStep16V4             uint32
	aRowBuf, smABase, smBBase                            [2]uint32
	bColBuf                                              uint32
	ptrA, ptrB                                           [][2]uint32
}

func newCoopGEMMF16State(cfg coopGEMMF16Cfg) *coopGEMMF16State {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72}
	kb := NewKernelBuilder(cfg.localX, types, offsets, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapFloat16)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c16 := kb.C16
	c20 := kb.M.ConstantU32(kb.TU32, 20)
	c32 := kb.C32
	cTileM := kb.M.ConstantU32(kb.TU32, cfg.tileMSize)
	cTileN := kb.M.ConstantU32(kb.TU32, cfg.tileNSize)
	cSmBStride := kb.M.ConstantU32(kb.TU32, cfg.smBStride)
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

	smALen := cfg.tileMSize * 20
	smBLen := 32 * cfg.smBStride
	smem, ptrS := kb.DeclareWorkgroupU32(max(smALen+smBLen, cfg.subCount*256))
	smBOff := kb.M.ConstantU32(kb.TU32, smALen)

	kb.BeginMain(cfg.localX)
	numAcc := cfg.hmCount * cfg.hnCount
	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	vC := make([]uint32, numAcc)
	for i := range vC {
		vC[i] = kb.DeclareFunctionVar(tPtrFnMatC)
		kb.M.Op(OpStore, vC[i], cNullC)
	}

	st := &coopGEMMF16State{
		cfg: cfg, kb: kb,
		c15: c15, c16: c16, c20: c20, c32: c32,
		cTileM: cTileM, cTileN: cTileN, cSmBStride: cSmBStride, c256: c256,
		c16U64: c16U64, cRowMajor: cRowMajor,
		tMatA: tMatA, tMatB: tMatB, tMatC: tMatC,
		smem: smem, ptrS: ptrS, smBOff: smBOff,
		numAcc: numAcc, vC: vC,
	}
	st.initCoords()
	st.initLoaders()
	return st
}

func (st *coopGEMMF16State) initCoords() {
	kb := st.kb
	st.aAddr = kb.LoadPC(0, kb.TU64)
	st.bAddr = kb.LoadPC(1, kb.TU64)
	st.biasBuf = kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	st.cBuf = kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	st.M = kb.LoadPC(4, kb.TU32)
	st.N = kb.LoadPC(5, kb.TU32)
	st.KPad = kb.LoadPC(6, kb.TU32)
	st.NPad = kb.LoadPC(7, kb.TU32)
	st.strideA = kb.LoadPC(8, kb.TU32)
	st.strideB = kb.LoadPC(9, kb.TU32)
	st.strideC = kb.LoadPC(10, kb.TU32)
	st.biasMode = kb.LoadPC(11, kb.TU32)
	st.actMode = kb.LoadPC(12, kb.TU32)
	st.pcSplitK = kb.LoadPC(13, kb.TU32)
	st.resAddr = kb.LoadPC(14, kb.TU64)
	st.hasRes = kb.u64NonZero(st.resAddr)
	st.resBuf = kb.U64ToBuf(kb.PtrBufF32, st.resAddr)

	st.lid = kb.LocalIdx()
	st.lane = kb.SubLane()
	st.subID = kb.Shr(st.lid, kb.C5)
	st.initSubgroupTileCoords()
	st.initBatchCoords()
}

func (st *coopGEMMF16State) initSubgroupTileCoords() {
	kb := st.kb
	switch st.cfg.tileMode {
	case 1:
		subM := kb.Shr(st.subID, kb.C2)
		subN := kb.BitAnd(st.subID, kb.C3)
		st.subMInWG = kb.Shl(subM, kb.C6)
		st.subNInWG = kb.Shl(subN, kb.C5)
	case 3:
		subM := kb.Shr(st.subID, kb.C2)
		subN := kb.BitAnd(st.subID, kb.C3)
		st.subMInWG = kb.Shl(subM, kb.C5)
		st.subNInWG = kb.Shl(subN, kb.C5)
	default:
		subM := kb.Shr(st.subID, kb.C1)
		subN := kb.BitAnd(st.subID, kb.C1)
		st.subMInWG = kb.Shl(subM, kb.C5)
		st.subNInWG = kb.Shl(subN, kb.C5)
	}
	if st.cfg.tileMode == 1 {
		wgXRaw, wgYRaw := kb.WGIdX(), kb.WGIdY()
		numWGX := kb.UDiv(kb.IAdd(st.N, kb.ISub(st.cTileN, kb.C1)), st.cTileN)
		numWGY := kb.UDiv(kb.IAdd(st.M, kb.ISub(st.cTileM, kb.C1)), st.cTileM)
		linWG := kb.IAdd(kb.IMul(wgYRaw, numWGX), wgXRaw)
		cGroupM := kb.M.ConstantU32(kb.TU32, 4)
		wgPerGroup := kb.IMul(cGroupM, numWGX)
		firstWGY := kb.IMul(kb.UDiv(linWG, wgPerGroup), cGroupM)
		curGroupM := kb.UMin(kb.ISub(numWGY, firstWGY), cGroupM)
		inGroup := kb.UMod(linWG, wgPerGroup)
		swzY := kb.IAdd(firstWGY, kb.UMod(inGroup, curGroupM))
		swzX := kb.UDiv(inGroup, curGroupM)
		st.tileM = kb.IMul(swzY, st.cTileM)
		st.tileN = kb.IMul(swzX, st.cTileN)
		return
	}
	st.tileM = kb.IMul(kb.WGIdY(), st.cTileM)
	st.tileN = kb.IMul(kb.WGIdX(), st.cTileN)
}

func (st *coopGEMMF16State) initBatchCoords() {
	kb := st.kb
	if st.cfg.splitK {
		wgZ := kb.WGIdZ()
		skCount := kb.BitAnd(st.pcSplitK, kb.M.ConstantU32(kb.TU32, 0xFFFF))
		bRaw := kb.Shr(st.pcSplitK, kb.C16)
		bCnt := kb.Select(kb.TU32, kb.INe(bRaw, kb.C0), bRaw, kb.C1)
		st.sk = kb.UDiv(wgZ, bCnt)
		st.batch = kb.UMod(wgZ, bCnt)
		st.baseAV4 = kb.C0
		st.baseBV4 = kb.IMul(st.batch, kb.Shr(st.strideB, kb.C3))
		st.baseC = kb.IAdd(kb.IMul(st.batch, st.strideC), kb.IMul(st.sk, kb.IMul(st.M, st.N)))
		st.pcSplitK = skCount
		return
	}
	st.batch = kb.WGIdZ()
	st.baseAV4 = kb.IMul(st.batch, kb.Shr(st.strideA, kb.C3))
	st.baseBV4 = kb.IMul(st.batch, kb.Shr(st.strideB, kb.C3))
	st.baseC = kb.IMul(st.batch, st.strideC)
}

func (st *coopGEMMF16State) initLoaders() {
	kb := st.kb
	kPadDiv8 := kb.Shr(st.KPad, kb.C3)
	st.nPadDiv8 = kb.Shr(st.NPad, kb.C3)
	mMax := kb.ISub(st.M, kb.C1)
	nV4Max := kb.ISub(st.nPadDiv8, kb.C1)
	tileNV4 := kb.Shr(st.tileN, kb.C3)

	ldARow0 := kb.Shr(st.lid, kb.C2)
	ldAColV4 := kb.BitAnd(st.lid, kb.C3)
	ldAColU32 := kb.Shl(ldAColV4, kb.C2)
	aStepRows := st.cfg.tileMSize / st.cfg.aLoads
	for r := uint32(0); r < st.cfg.aLoads; r++ {
		rLoc := kb.IAdd(ldARow0, kb.M.ConstantU32(kb.TU32, r*aStepRows))
		st.smABase[r] = kb.IAdd(kb.IMul(rLoc, st.c20), ldAColU32)
		safeM := kb.UMin(kb.IAdd(st.tileM, rLoc), mMax)
		offV4 := kb.IAdd(st.baseAV4, kb.IAdd(kb.IMul(safeM, kPadDiv8), ldAColV4))
		st.aRowBuf[r] = kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(st.aAddr, kb.IMulU64(kb.U32ToU64(offV4), st.c16U64)))
	}

	bShift, bMask := kb.C3, uint32(7)
	if st.cfg.tileNSize == 128 {
		bShift, bMask = kb.C4, 15
	}
	st.ldBRow0 = kb.Shr(st.lid, bShift)
	ldBColV4 := kb.BitAnd(st.lid, kb.M.ConstantU32(kb.TU32, bMask))
	ldBColU32 := kb.Shl(ldBColV4, kb.C2)
	safeBNV4 := kb.UMin(kb.IAdd(tileNV4, ldBColV4), nV4Max)
	bBaseAddr := kb.IAddU64(st.bAddr, kb.IMulU64(kb.U32ToU64(kb.IAdd(st.baseBV4, safeBNV4)), st.c16U64))
	st.bColBuf = kb.U64ToBuf(kb.PtrBufVec4U32, bBaseAddr)
	for r := uint32(0); r < st.cfg.bLoads; r++ {
		rLoc := kb.IAdd(st.ldBRow0, kb.M.ConstantU32(kb.TU32, r*16))
		st.smBBase[r] = kb.IAdd(st.smBOff, kb.IAdd(kb.IMul(rLoc, st.cSmBStride), ldBColU32))
	}
	st.bRow0OffV4 = kb.IMul(st.ldBRow0, st.nPadDiv8)
	st.bStep16V4 = kb.Shl(st.nPadDiv8, kb.C4)

	st.ptrA = make([][2]uint32, st.cfg.hmCount)
	for hm := uint32(0); hm < st.cfg.hmCount; hm++ {
		mOff := kb.IMul(kb.IAdd(st.subMInWG, kb.M.ConstantU32(kb.TU32, hm*16)), st.c20)
		for ks := range uint32(2) {
			st.ptrA[hm][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, st.ptrS, st.ptrA[hm][ks], st.smem, kb.IAdd(mOff, kb.M.ConstantU32(kb.TU32, ks*8)))
		}
	}
	st.ptrB = make([][2]uint32, st.cfg.hnCount)
	for hn := uint32(0); hn < st.cfg.hnCount; hn++ {
		nColU32 := kb.IAdd(kb.Shr(st.subNInWG, kb.C1), kb.M.ConstantU32(kb.TU32, hn*8))
		for ks := range uint32(2) {
			st.ptrB[hn][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, st.ptrS, st.ptrB[hn][ks], st.smem, kb.IAdd(st.smBOff, kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, ks*16), st.cSmBStride), nColU32)))
		}
	}
}

func (st *coopGEMMF16State) emitWMMA() {
	kb := st.kb
	cReg := make([]uint32, st.numAcc)
	for i := range cReg {
		cReg[i] = kb.M.NewID()
		kb.M.Op(OpLoad, st.tMatC, cReg[i], st.vC[i])
	}
	for ks := range uint32(2) {
		b0 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatB, b0, st.ptrB[0][ks], st.cRowMajor, st.cSmBStride, MemAccessNonPrivatePointer)
		b1 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatB, b1, st.ptrB[1][ks], st.cRowMajor, st.cSmBStride, MemAccessNonPrivatePointer)
		for hm := uint32(0); hm < st.cfg.hmCount; hm++ {
			a := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatA, a, st.ptrA[hm][ks], st.cRowMajor, st.c20, MemAccessNonPrivatePointer)
			n0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, st.tMatC, n0, a, b0, cReg[hm*2])
			n1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, st.tMatC, n1, a, b1, cReg[hm*2+1])
			cReg[hm*2], cReg[hm*2+1] = n0, n1
		}
	}
	for i := range cReg {
		kb.M.Op(OpStore, st.vC[i], cReg[i])
	}
}

func (st *coopGEMMF16State) storeBV4(slot, kBase, v4 uint32) {
	kb := st.kb
	if !st.cfg.inScale {
		kb.storeV4U32ToLDS(st.smem, st.ptrS, st.smBBase[slot], v4)
		return
	}
	kRow := kb.IAdd(kBase, kb.IAdd(st.ldBRow0, kb.M.ConstantU32(kb.TU32, slot*16)))
	sK := kb.LoadF32(st.resBuf, kb.IAdd(kb.IMul(st.batch, st.KPad), kRow))
	for w := range uint32(4) {
		lo, hi := kb.unpackHalf2(kb.Extract(kb.TU32, v4, w))
		packed := kb.PackHalf2x16(kb.FMul(lo, sK), kb.FMul(hi, sK))
		kb.StoreSharedU32(st.smem, st.ptrS, kb.IAdd(st.smBBase[slot], kb.M.ConstantU32(kb.TU32, w)), packed)
	}
}

func (st *coopGEMMF16State) emitKLoop() {
	kb := st.kb
	kStart, kEnd := kb.C0, st.KPad
	if st.cfg.splitK {
		nBlocks := kb.Shr(st.KPad, kb.C5)
		bStart := kb.UDiv(kb.IMul(st.sk, nBlocks), st.pcSplitK)
		bEnd := kb.UDiv(kb.IMul(kb.IAdd(st.sk, kb.C1), nBlocks), st.pcSplitK)
		kStart, kEnd = kb.Shl(bStart, kb.C5), kb.Shl(bEnd, kb.C5)
	}
	kb.If(kb.ULt(kStart, kEnd), func() {
		kStartV4 := kb.Shr(kStart, kb.C3)
		bBaseStart := kb.IAdd(kb.IMul(kStart, st.nPadDiv8), st.bRow0OffV4)
		for r := uint32(0); r < st.cfg.aLoads; r++ {
			kb.storeV4U32ToLDS(st.smem, st.ptrS, st.smABase[r], kb.LoadVec4U32(st.aRowBuf[r], kStartV4))
		}
		st.storeBV4(0, kStart, kb.LoadVec4U32(st.bColBuf, bBaseStart))
		if st.cfg.bLoads == 2 {
			st.storeBV4(1, kStart, kb.LoadVec4U32(st.bColBuf, kb.IAdd(bBaseStart, st.bStep16V4)))
		}
		kb.WorkgroupBarrier()
		kb.ForU32(kb.IAdd(kStart, st.c32), kEnd, st.c32, func(kNext uint32) {
			kNextV4 := kb.Shr(kNext, kb.C3)
			bBaseNext := kb.IAdd(kb.IMul(kNext, st.nPadDiv8), st.bRow0OffV4)
			pA0 := kb.LoadVec4U32(st.aRowBuf[0], kNextV4)
			var pA1 uint32
			if st.cfg.aLoads == 2 {
				pA1 = kb.LoadVec4U32(st.aRowBuf[1], kNextV4)
			}
			pB0 := kb.LoadVec4U32(st.bColBuf, bBaseNext)
			var pB1 uint32
			if st.cfg.bLoads == 2 {
				pB1 = kb.LoadVec4U32(st.bColBuf, kb.IAdd(bBaseNext, st.bStep16V4))
			}
			st.emitWMMA()
			kb.WorkgroupBarrier()
			kb.storeV4U32ToLDS(st.smem, st.ptrS, st.smABase[0], pA0)
			if st.cfg.aLoads == 2 {
				kb.storeV4U32ToLDS(st.smem, st.ptrS, st.smABase[1], pA1)
			}
			st.storeBV4(0, kNext, pB0)
			if st.cfg.bLoads == 2 {
				st.storeBV4(1, kNext, pB1)
			}
			kb.WorkgroupBarrier()
		})
		st.emitWMMA()
	})
	kb.WorkgroupBarrier()
}

func (st *coopGEMMF16State) emitEpilogueF16(subCBase, cU32Buf, hm, hn uint32) {
	kb := st.kb
	nPadHalf := kb.Shr(st.NPad, kb.C1)
	baseCU32 := kb.Shr(st.baseC, kb.C1)
	resU32Buf := kb.U64ToBuf(kb.PtrBufU32, st.resAddr)
	kb.ForU32DontUnroll(kb.C0, kb.M.ConstantU32(kb.TU32, 4), kb.C1, func(e uint32) {
		pairIdx := kb.IAdd(kb.Shl(e, kb.C5), st.lane)
		lr, lc0 := kb.Shr(pairIdx, kb.C3), kb.Shl(kb.BitAnd(pairIdx, kb.C7), kb.C1)
		mGlob := kb.IAdd(st.tileM, kb.IAdd(st.subMInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), lr)))
		nGlob := kb.IAdd(st.tileN, kb.IAdd(st.subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), lc0)))
		nLimit := st.NPad
		if st.cfg.outEpi {
			nLimit = st.N
		}
		kb.If(kb.LogAnd(kb.ULt(mGlob, st.M), kb.ULt(nGlob, nLimit)), func() {
			smOff0 := kb.IAdd(subCBase, kb.IAdd(kb.Shl(lr, kb.C4), lc0))
			v0 := kb.U32BitsToF32(kb.LoadSharedU32(st.smem, st.ptrS, smOff0))
			v1 := kb.U32BitsToF32(kb.LoadSharedU32(st.smem, st.ptrS, kb.IAdd(smOff0, kb.C1)))
			dstIdx := kb.IAdd(baseCU32, kb.IAdd(kb.IMul(mGlob, nPadHalf), kb.Shr(nGlob, kb.C1)))
			if st.cfg.outEpi {
				v0, v1 = st.applyF16Epilogue(mGlob, nGlob, dstIdx, resU32Buf, v0, v1)
			}
			kb.StoreU32(cU32Buf, dstIdx, kb.PackHalf2x16(v0, v1))
		})
	})
}

func (st *coopGEMMF16State) applyF16Epilogue(mGlob, nGlob, dstIdx, resU32Buf, v0, v1 uint32) (uint32, uint32) {
	kb := st.kb
	a0, a1 := kb.DeclareLocal(kb.TF32), kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(a0, v0)
	kb.StoreLocal(a1, v1)
	kb.If(kb.IEq(st.biasMode, kb.C1), func() {
		bv := kb.LoadF32(st.biasBuf, mGlob)
		kb.StoreLocal(a0, kb.FAdd(kb.LoadLocal(kb.TF32, a0), bv))
		kb.StoreLocal(a1, kb.FAdd(kb.LoadLocal(kb.TF32, a1), bv))
	})
	kb.If(kb.IEq(st.biasMode, kb.C2), func() {
		kb.StoreLocal(a0, kb.FAdd(kb.LoadLocal(kb.TF32, a0), kb.LoadF32(st.biasBuf, nGlob)))
		kb.StoreLocal(a1, kb.FAdd(kb.LoadLocal(kb.TF32, a1), kb.LoadF32(st.biasBuf, kb.IAdd(nGlob, kb.C1))))
	})
	o0, o1 := kb.DeclareLocal(kb.TF32), kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(o0, kb.applyActivation(kb.LoadLocal(kb.TF32, a0), st.actMode))
	kb.StoreLocal(o1, kb.applyActivation(kb.LoadLocal(kb.TF32, a1), st.actMode))
	kb.If(st.hasRes, func() {
		r0, r1 := kb.unpackHalf2(kb.LoadU32(resU32Buf, dstIdx))
		kb.StoreLocal(o0, kb.FAdd(kb.LoadLocal(kb.TF32, o0), r0))
		kb.StoreLocal(o1, kb.FAdd(kb.LoadLocal(kb.TF32, o1), r1))
	})
	return kb.LoadLocal(kb.TF32, o0), kb.LoadLocal(kb.TF32, o1)
}

func (st *coopGEMMF16State) emitEpilogueF32(subCBase, hm, hn uint32) {
	kb := st.kb
	kb.ForU32DontUnroll(kb.C0, kb.M.ConstantU32(kb.TU32, 8), kb.C1, func(e uint32) {
		idx256 := kb.IAdd(kb.Shl(e, kb.C5), st.lane)
		lr, lc := kb.Shr(idx256, kb.C4), kb.BitAnd(idx256, st.c15)
		mGlob := kb.IAdd(st.tileM, kb.IAdd(st.subMInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), lr)))
		nGlob := kb.IAdd(st.tileN, kb.IAdd(st.subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), lc)))
		kb.If(kb.LogAnd(kb.ULt(mGlob, st.M), kb.ULt(nGlob, st.N)), func() {
			v := kb.U32BitsToF32(kb.LoadSharedU32(st.smem, st.ptrS, kb.IAdd(subCBase, idx256)))
			if st.cfg.splitK {
				kb.StoreF32(st.cBuf, kb.IAdd(st.baseC, kb.IAdd(kb.IMul(mGlob, st.N), nGlob)), v)
				return
			}
			acc := kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(acc, v)
			kb.If(kb.IEq(st.biasMode, kb.C1), func() {
				kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(st.biasBuf, mGlob)))
			})
			kb.If(kb.IEq(st.biasMode, kb.C2), func() {
				kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(st.biasBuf, nGlob)))
			})
			outV := kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(outV, kb.applyActivation(kb.LoadLocal(kb.TF32, acc), st.actMode))
			cIdx := kb.IAdd(st.baseC, kb.IAdd(kb.IMul(mGlob, st.N), nGlob))
			kb.If(st.hasRes, func() {
				kb.StoreLocal(outV, kb.FAdd(kb.LoadLocal(kb.TF32, outV), kb.LoadF32(st.resBuf, cIdx)))
			})
			kb.StoreF32(st.cBuf, cIdx, kb.LoadLocal(kb.TF32, outV))
		})
	})
}

func (st *coopGEMMF16State) emitEpilogue() {
	kb := st.kb
	subCBase := kb.IMul(st.subID, st.c256)
	ptrSubC := kb.M.NewID()
	kb.M.Op(OpAccessChain, st.ptrS, ptrSubC, st.smem, subCBase)
	cU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
	for hm := uint32(0); hm < st.cfg.hmCount; hm++ {
		for hn := uint32(0); hn < st.cfg.hnCount; hn++ {
			ci := hm*st.cfg.hnCount + hn
			mat := kb.M.NewID()
			kb.M.Op(OpLoad, st.tMatC, mat, st.vC[ci])
			kb.M.Op(OpCooperativeMatrixStoreKHR, ptrSubC, mat, st.cRowMajor, st.c16, MemAccessNonPrivatePointer)
			kb.SubgroupBarrier()
			if st.cfg.outF16 {
				st.emitEpilogueF16(subCBase, cU32Buf, hm, hn)
			} else {
				st.emitEpilogueF32(subCBase, hm, hn)
			}
			if ci < st.numAcc-1 {
				kb.SubgroupBarrier()
			}
		}
	}
}

// buildCoopGEMMF16xF16 generates an FP16 CoopMat GEMM kernel.
// tileMode: 0 = 64x64 (localX=128), 1 = 128x128 (localX=256), 2 = 128x64 (localX=256), 3 = 64x128 (localX=256).
func buildCoopGEMMF16xF16(tileMode int, splitK, outF16, outEpi, inScale bool) []uint32 {
	st := newCoopGEMMF16State(newCoopGEMMF16Cfg(tileMode, splitK, outF16, outEpi, inScale))
	st.emitKLoop()
	st.emitEpilogue()
	return st.kb.EndMain()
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
