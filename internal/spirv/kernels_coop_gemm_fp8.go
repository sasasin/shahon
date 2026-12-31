package spirv

// CoopGEMMFP8PC is the push-constant layout for BuildCoopGEMMFP8xFP8_* (96 bytes).
type CoopGEMMFP8PC struct {
	AddrA       uint64
	AddrB       uint64
	AddrBias    uint64
	AddrC       uint64
	M           uint32
	N           uint32
	KPad        uint32
	NPad        uint32
	StrideA     uint32
	StrideB     uint32
	StrideC     uint32
	BiasMode    uint32
	ActMode     uint32
	SplitK      uint32
	AddrRes     uint64
	AddrScaleA  uint64
	AddrScaleB  uint64
	ScaleScalar float32
	Pad1        uint32
}

type fp8GEMMCfg struct {
	localX, tileM, tileN, subCount, hmCount, hnCount, smBStride, aLoads, bLoads uint32
}

func resolveFP8GEMMCfg(tileMode int) fp8GEMMCfg {
	switch tileMode {
	case 2: // 128x64: 4x2 subgroups of 32x32, K_TILE=64
		return fp8GEMMCfg{256, 128, 64, 8, 2, 2, 20, 2, 1}
	case 3: // 64x128: 2x4 subgroups of 32x32, K_TILE=64
		return fp8GEMMCfg{256, 64, 128, 8, 2, 2, 36, 1, 2}
	default: // 0: 64x64: 2x2 subgroups of 32x32, K_TILE=64
		return fp8GEMMCfg{128, 64, 64, 4, 2, 2, 20, 2, 2}
	}
}

type fp8GEMMState struct {
	cfg                  fp8GEMMCfg
	tileMode             int
	splitK, outF16Epi    bool
	kb                   *KernelBuilder
	c15, c16, c20, c64   uint32
	cTileM, cTileN       uint32
	cSmBStride, c256     uint32
	c16U64, cRowMajor    uint32
	tMatA, tMatB, tMatC  uint32
	cNullC               uint32
	smem, ptrS, smBOff   uint32
	vC                   []uint32
	aAddr, bAddr         uint32
	biasBuf, cBuf, cU32  uint32
	M, N, KPad, NPad     uint32
	strideA, strideB     uint32
	strideC              uint32
	biasMode, actMode    uint32
	pcSplitK             uint32
	hasRes, resBuf       uint32
	resU32Buf            uint32
	hasScaleA, scaleABuf uint32
	hasScaleB, scaleBBuf uint32
	scaleScalar          uint32
	lid, lane, subID     uint32
	subMInWG, subNInWG   uint32
	tileM, tileN         uint32
	batch, baseAV4       uint32
	baseBV4, baseC, sk   uint32
	skHasBatch           uint32
	nPadDiv16            uint32
	aRowBuf, smABase     [2]uint32
	bColBuf, smBBase     [2]uint32
	bRow0OffV4, bStepV4  uint32
	ptrA, ptrB           [][4]uint32
	kStart, kEnd         uint32
	subCBase, ptrSubC    uint32
}

func newFP8GEMMState(tileMode int, splitK, outF16Epi bool) *fp8GEMMState {
	cfg := resolveFP8GEMMCfg(tileMode)
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeF32, PCTypeU32,
	}
	offsets := []uint32{
		0, 8, 16, 24,
		32, 36, 40, 44,
		48, 52, 56, 60, 64, 68,
		72, 80, 88, 96, 100,
	}
	kb := NewKernelBuilder(cfg.localX, types, offsets, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")
	tFP8 := kb.enableFP8E4M3(true)

	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c16 := kb.C16
	c20 := kb.M.ConstantU32(kb.TU32, 20)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	cTileM := kb.M.ConstantU32(kb.TU32, cfg.tileM)
	cTileN := kb.M.ConstantU32(kb.TU32, cfg.tileN)
	cSmBStride := kb.M.ConstantU32(kb.TU32, cfg.smBStride)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c16U64 := kb.M.ConstantU64(kb.TU64, 16)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	tMatA := kb.M.TypeCoopMatrix(tFP8, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tFP8, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)

	smALen := cfg.tileM * 20
	smBLen := 64 * cfg.smBStride
	smem, ptrS := kb.DeclareWorkgroupU32(max(smALen+smBLen, cfg.subCount*256))
	smBOff := kb.M.ConstantU32(kb.TU32, smALen)

	kb.BeginMain(cfg.localX)
	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	vC := make([]uint32, cfg.hmCount*cfg.hnCount)
	for i := range vC {
		vC[i] = kb.DeclareFunctionVar(tPtrFnMatC)
		kb.M.Op(OpStore, vC[i], cNullC)
	}
	return &fp8GEMMState{
		cfg: cfg, tileMode: tileMode, splitK: splitK, outF16Epi: outF16Epi, kb: kb,
		c15: c15, c16: c16, c20: c20, c64: c64, cTileM: cTileM, cTileN: cTileN,
		cSmBStride: cSmBStride, c256: c256, c16U64: c16U64, cRowMajor: cRowMajor,
		tMatA: tMatA, tMatB: tMatB, tMatC: tMatC, cNullC: cNullC,
		smem: smem, ptrS: ptrS, smBOff: smBOff, vC: vC,
	}
}

func (st *fp8GEMMState) loadPCAndCoords() {
	kb := st.kb
	st.aAddr = kb.LoadPC(0, kb.TU64)
	st.bAddr = kb.LoadPC(1, kb.TU64)
	st.biasBuf = kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	st.cBuf = kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	st.M, st.N = kb.LoadPC(4, kb.TU32), kb.LoadPC(5, kb.TU32)
	st.KPad, st.NPad = kb.LoadPC(6, kb.TU32), kb.LoadPC(7, kb.TU32)
	st.strideA, st.strideB, st.strideC = kb.LoadPC(8, kb.TU32), kb.LoadPC(9, kb.TU32), kb.LoadPC(10, kb.TU32)
	st.biasMode, st.actMode, st.pcSplitK = kb.LoadPC(11, kb.TU32), kb.LoadPC(12, kb.TU32), kb.LoadPC(13, kb.TU32)
	resAddr := kb.LoadPC(14, kb.TU64)
	st.hasRes = kb.u64NonZero(resAddr)
	st.resBuf = kb.U64ToBuf(kb.PtrBufF32, resAddr)
	st.resU32Buf = kb.U64ToBuf(kb.PtrBufU32, resAddr)
	st.cU32 = kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
	scaleAAddr := kb.LoadPC(15, kb.TU64)
	st.hasScaleA = kb.u64NonZero(scaleAAddr)
	st.scaleABuf = kb.U64ToBuf(kb.PtrBufF32, scaleAAddr)
	scaleBAddr := kb.LoadPC(16, kb.TU64)
	st.hasScaleB = kb.u64NonZero(scaleBAddr)
	st.scaleBBuf = kb.U64ToBuf(kb.PtrBufF32, scaleBAddr)
	st.scaleScalar = kb.LoadPC(17, kb.TF32)

	st.lid = kb.LocalIdx()
	st.lane = kb.SubLane()
	st.subID = kb.Shr(st.lid, kb.C5)
	var subM, subN uint32
	if st.tileMode == 3 {
		subM = kb.Shr(st.subID, kb.C2)
		subN = kb.BitAnd(st.subID, kb.C3)
	} else {
		subM = kb.Shr(st.subID, kb.C1)
		subN = kb.BitAnd(st.subID, kb.C1)
	}
	st.subMInWG = kb.Shl(subM, kb.C5)
	st.subNInWG = kb.Shl(subN, kb.C5)
	st.tileM = kb.IMul(kb.WGIdY(), st.cTileM)
	st.tileN = kb.IMul(kb.WGIdX(), st.cTileN)
	if st.splitK {
		wgZ := kb.WGIdZ()
		skCount := kb.BitAnd(st.pcSplitK, kb.M.ConstantU32(kb.TU32, 0xFFFF))
		bRaw := kb.Shr(st.pcSplitK, kb.C16)
		st.skHasBatch = kb.INe(bRaw, kb.C0)
		bCnt := kb.Select(kb.TU32, st.skHasBatch, bRaw, kb.C1)
		st.sk = kb.UDiv(wgZ, bCnt)
		st.batch = kb.UMod(wgZ, bCnt)
		st.baseAV4 = kb.C0
		st.baseBV4 = kb.IMul(st.batch, kb.Shr(st.strideB, kb.C4))
		st.baseC = kb.IAdd(kb.IMul(st.batch, st.strideC), kb.IMul(st.sk, kb.IMul(st.M, st.N)))
		st.pcSplitK = skCount
	} else {
		st.batch = kb.WGIdZ()
		st.baseAV4 = kb.IMul(st.batch, kb.Shr(st.strideA, kb.C4))
		st.baseBV4 = kb.IMul(st.batch, kb.Shr(st.strideB, kb.C4))
		st.baseC = kb.IMul(st.batch, st.strideC)
	}
}

func (st *fp8GEMMState) setupTilePointers() {
	kb := st.kb
	kPadDiv16 := kb.Shr(st.KPad, kb.C4)
	st.nPadDiv16 = kb.Shr(st.NPad, kb.C4)
	mMax := kb.ISub(st.M, kb.C1)
	nV4Max := kb.ISub(st.nPadDiv16, kb.C1)
	tileNV4 := kb.Shr(st.tileN, kb.C4)

	ldARow0 := kb.Shr(st.lid, kb.C2)
	ldAColV4 := kb.BitAnd(st.lid, kb.C3)
	ldAColU32 := kb.Shl(ldAColV4, kb.C2)
	aStepRows := st.cfg.tileM / st.cfg.aLoads
	for r := uint32(0); r < st.cfg.aLoads; r++ {
		rLoc := kb.IAdd(ldARow0, kb.M.ConstantU32(kb.TU32, r*aStepRows))
		st.smABase[r] = kb.IAdd(kb.IMul(rLoc, st.c20), ldAColU32)
		safeM := kb.UMin(kb.IAdd(st.tileM, rLoc), mMax)
		offV4 := kb.IAdd(st.baseAV4, kb.IAdd(kb.IMul(safeM, kPadDiv16), ldAColV4))
		st.aRowBuf[r] = kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(st.aAddr, kb.IMulU64(kb.U32ToU64(offV4), st.c16U64)))
	}

	bShift, bMask, bStepRows := kb.C2, uint32(3), st.cfg.localX/4
	if st.cfg.tileN == 128 {
		bShift, bMask, bStepRows = kb.C3, 7, 32
	}
	ldBRow0 := kb.Shr(st.lid, bShift)
	ldBColV4 := kb.BitAnd(st.lid, kb.M.ConstantU32(kb.TU32, bMask))
	ldBColU32 := kb.Shl(ldBColV4, kb.C2)
	safeBNV4 := kb.UMin(kb.IAdd(tileNV4, ldBColV4), nV4Max)
	bBaseAddr := kb.IAddU64(st.bAddr, kb.IMulU64(kb.U32ToU64(kb.IAdd(st.baseBV4, safeBNV4)), st.c16U64))
	st.bColBuf[0] = kb.U64ToBuf(kb.PtrBufVec4U32, bBaseAddr)
	for r := uint32(0); r < st.cfg.bLoads; r++ {
		rLoc := kb.IAdd(ldBRow0, kb.M.ConstantU32(kb.TU32, r*bStepRows))
		st.smBBase[r] = kb.IAdd(st.smBOff, kb.IAdd(kb.IMul(rLoc, st.cSmBStride), ldBColU32))
	}
	st.bRow0OffV4 = kb.IMul(ldBRow0, st.nPadDiv16)
	st.bStepV4 = kb.IMul(kb.M.ConstantU32(kb.TU32, bStepRows), st.nPadDiv16)

	st.ptrA = make([][4]uint32, st.cfg.hmCount)
	for hm := uint32(0); hm < st.cfg.hmCount; hm++ {
		mOff := kb.IMul(kb.IAdd(st.subMInWG, kb.M.ConstantU32(kb.TU32, hm*16)), st.c20)
		for ks := range uint32(4) {
			st.ptrA[hm][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, st.ptrS, st.ptrA[hm][ks], st.smem, kb.IAdd(mOff, kb.M.ConstantU32(kb.TU32, ks*4)))
		}
	}
	st.ptrB = make([][4]uint32, st.cfg.hnCount)
	for hn := uint32(0); hn < st.cfg.hnCount; hn++ {
		nColU32 := kb.IAdd(kb.Shr(st.subNInWG, kb.C2), kb.M.ConstantU32(kb.TU32, hn*4))
		for ks := range uint32(4) {
			st.ptrB[hn][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, st.ptrS, st.ptrB[hn][ks], st.smem, kb.IAdd(st.smBOff, kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, ks*16), st.cSmBStride), nColU32)))
		}
	}
}

func (st *fp8GEMMState) emitWMMA() {
	kb := st.kb
	numAcc := st.cfg.hmCount * st.cfg.hnCount
	cReg := make([]uint32, numAcc)
	for i := range cReg {
		cReg[i] = kb.M.NewID()
		kb.M.Op(OpLoad, st.tMatC, cReg[i], st.vC[i])
	}
	for ks := range uint32(4) {
		b0, b1 := kb.M.NewID(), kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatB, b0, st.ptrB[0][ks], st.cRowMajor, st.cSmBStride, MemAccessNonPrivatePointer)
		kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatB, b1, st.ptrB[1][ks], st.cRowMajor, st.cSmBStride, MemAccessNonPrivatePointer)
		for hm := uint32(0); hm < st.cfg.hmCount; hm++ {
			a := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatA, a, st.ptrA[hm][ks], st.cRowMajor, st.c20, MemAccessNonPrivatePointer)
			n0, n1 := kb.M.NewID(), kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, st.tMatC, n0, a, b0, cReg[hm*2])
			kb.M.Op(OpCooperativeMatrixMulAddKHR, st.tMatC, n1, a, b1, cReg[hm*2+1])
			cReg[hm*2], cReg[hm*2+1] = n0, n1
		}
	}
	for i := range cReg {
		kb.M.Op(OpStore, st.vC[i], cReg[i])
	}
}

func (st *fp8GEMMState) emitKLoop() {
	kb := st.kb
	if st.splitK {
		nBlocks := kb.Shr(st.KPad, kb.C6)
		bStart := kb.UDiv(kb.IMul(st.sk, nBlocks), st.pcSplitK)
		bEnd := kb.UDiv(kb.IMul(kb.IAdd(st.sk, kb.C1), nBlocks), st.pcSplitK)
		st.kStart = kb.Shl(bStart, kb.C6)
		st.kEnd = kb.Shl(bEnd, kb.C6)
	} else {
		st.kStart, st.kEnd = kb.C0, st.KPad
	}
	kb.If(kb.ULt(st.kStart, st.kEnd), func() {
		kStartV4 := kb.Shr(st.kStart, kb.C4)
		bBaseStart := kb.IAdd(kb.IMul(st.kStart, st.nPadDiv16), st.bRow0OffV4)
		for r := uint32(0); r < st.cfg.aLoads; r++ {
			kb.storeV4U32ToLDS(st.smem, st.ptrS, st.smABase[r], kb.LoadVec4U32(st.aRowBuf[r], kStartV4))
		}
		kb.storeV4U32ToLDS(st.smem, st.ptrS, st.smBBase[0], kb.LoadVec4U32(st.bColBuf[0], bBaseStart))
		if st.cfg.bLoads == 2 {
			kb.storeV4U32ToLDS(st.smem, st.ptrS, st.smBBase[1], kb.LoadVec4U32(st.bColBuf[0], kb.IAdd(bBaseStart, st.bStepV4)))
		}
		kb.WorkgroupBarrier()
		kb.ForU32(kb.IAdd(st.kStart, st.c64), st.kEnd, st.c64, func(kNext uint32) {
			kNextV4 := kb.Shr(kNext, kb.C4)
			bBaseNext := kb.IAdd(kb.IMul(kNext, st.nPadDiv16), st.bRow0OffV4)
			pA0 := kb.LoadVec4U32(st.aRowBuf[0], kNextV4)
			var pA1, pB1 uint32
			if st.cfg.aLoads == 2 {
				pA1 = kb.LoadVec4U32(st.aRowBuf[1], kNextV4)
			}
			pB0 := kb.LoadVec4U32(st.bColBuf[0], bBaseNext)
			if st.cfg.bLoads == 2 {
				pB1 = kb.LoadVec4U32(st.bColBuf[0], kb.IAdd(bBaseNext, st.bStepV4))
			}
			st.emitWMMA()
			kb.WorkgroupBarrier()
			kb.storeV4U32ToLDS(st.smem, st.ptrS, st.smABase[0], pA0)
			if st.cfg.aLoads == 2 {
				kb.storeV4U32ToLDS(st.smem, st.ptrS, st.smABase[1], pA1)
			}
			kb.storeV4U32ToLDS(st.smem, st.ptrS, st.smBBase[0], pB0)
			if st.cfg.bLoads == 2 {
				kb.storeV4U32ToLDS(st.smem, st.ptrS, st.smBBase[1], pB1)
			}
			kb.WorkgroupBarrier()
		})
		st.emitWMMA()
	})
	kb.WorkgroupBarrier()
}

func (st *fp8GEMMState) emitEpilogueTileF16(hm, hn uint32) {
	kb := st.kb
	nPadHalf := kb.Shr(st.NPad, kb.C1)
	baseCU32 := kb.IMul(st.batch, kb.Shr(st.strideC, kb.C1))
	if st.splitK {
		baseCU32 = kb.C0
	}
	kb.ForU32DontUnroll(kb.C0, kb.M.ConstantU32(kb.TU32, 4), kb.C1, func(e uint32) {
		pairIdx := kb.IAdd(kb.Shl(e, kb.C5), st.lane)
		lr := kb.Shr(pairIdx, kb.C3)
		lc0 := kb.Shl(kb.BitAnd(pairIdx, kb.M.ConstantU32(kb.TU32, 7)), kb.C1)
		mGlob := kb.IAdd(st.tileM, kb.IAdd(st.subMInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), lr)))
		nGlob0 := kb.IAdd(st.tileN, kb.IAdd(st.subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), lc0)))
		nGlob1 := kb.IAdd(nGlob0, kb.C1)
		kb.If(kb.LogAnd(kb.ULt(mGlob, st.M), kb.ULt(nGlob0, st.NPad)), func() {
			ldsIdx := kb.IAdd(st.subCBase, kb.Shl(pairIdx, kb.C1))
			a0 := kb.U32BitsToF32(kb.LoadSharedU32(st.smem, st.ptrS, ldsIdx))
			a1 := kb.U32BitsToF32(kb.LoadSharedU32(st.smem, st.ptrS, kb.IAdd(ldsIdx, kb.C1)))
			sA := kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(sA, st.scaleScalar)
			kb.If(st.hasScaleA, func() {
				aScIdx := kb.Select(kb.TU32, kb.INe(st.strideA, kb.C0), kb.IAdd(kb.IMul(st.batch, st.M), mGlob), mGlob)
				kb.StoreLocal(sA, kb.LoadF32(st.scaleABuf, aScIdx))
			})
			s0, s1 := kb.DeclareLocal(kb.TF32), kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(s0, kb.LoadLocal(kb.TF32, sA))
			kb.StoreLocal(s1, kb.LoadLocal(kb.TF32, sA))
			kb.If(st.hasScaleB, func() {
				bBaseSc := kb.Select(kb.TU32, kb.INe(st.strideB, kb.C0), kb.IMul(st.batch, st.N), kb.C0)
				kb.If(kb.ULt(nGlob0, st.N), func() {
					kb.StoreLocal(s0, kb.FMul(kb.LoadLocal(kb.TF32, s0), kb.LoadF32(st.scaleBBuf, kb.IAdd(bBaseSc, nGlob0))))
				})
				kb.If(kb.ULt(nGlob1, st.N), func() {
					kb.StoreLocal(s1, kb.FMul(kb.LoadLocal(kb.TF32, s1), kb.LoadF32(st.scaleBBuf, kb.IAdd(bBaseSc, nGlob1))))
				})
			})
			acc0, acc1 := kb.DeclareLocal(kb.TF32), kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(acc0, kb.FMul(a0, kb.LoadLocal(kb.TF32, s0)))
			kb.StoreLocal(acc1, kb.FMul(a1, kb.LoadLocal(kb.TF32, s1)))
			kb.If(kb.IEq(st.biasMode, kb.C1), func() {
				bv := kb.LoadF32(st.biasBuf, mGlob)
				kb.StoreLocal(acc0, kb.FAdd(kb.LoadLocal(kb.TF32, acc0), bv))
				kb.StoreLocal(acc1, kb.FAdd(kb.LoadLocal(kb.TF32, acc1), bv))
			})
			kb.If(kb.IEq(st.biasMode, kb.C2), func() {
				kb.If(kb.ULt(nGlob0, st.N), func() {
					kb.StoreLocal(acc0, kb.FAdd(kb.LoadLocal(kb.TF32, acc0), kb.LoadF32(st.biasBuf, nGlob0)))
				})
				kb.If(kb.ULt(nGlob1, st.N), func() {
					kb.StoreLocal(acc1, kb.FAdd(kb.LoadLocal(kb.TF32, acc1), kb.LoadF32(st.biasBuf, nGlob1)))
				})
			})
			o0, o1 := kb.DeclareLocal(kb.TF32), kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(o0, kb.applyActivation(kb.LoadLocal(kb.TF32, acc0), st.actMode))
			kb.StoreLocal(o1, kb.applyActivation(kb.LoadLocal(kb.TF32, acc1), st.actMode))
			dstIdx := kb.IAdd(baseCU32, kb.IAdd(kb.IMul(mGlob, nPadHalf), kb.Shr(nGlob0, kb.C1)))
			kb.If(st.hasRes, func() {
				r0, r1 := kb.unpackHalf2(kb.LoadU32(st.resU32Buf, dstIdx))
				kb.StoreLocal(o0, kb.FAdd(kb.LoadLocal(kb.TF32, o0), r0))
				kb.StoreLocal(o1, kb.FAdd(kb.LoadLocal(kb.TF32, o1), r1))
			})
			v0 := kb.Select(kb.TF32, kb.ULt(nGlob0, st.N), kb.LoadLocal(kb.TF32, o0), kb.CF0)
			v1 := kb.Select(kb.TF32, kb.ULt(nGlob1, st.N), kb.LoadLocal(kb.TF32, o1), kb.CF0)
			kb.StoreU32(st.cU32, dstIdx, kb.PackHalf2x16(v0, v1))
		})
	})
}

func (st *fp8GEMMState) emitEpilogueTileF32(hm, hn uint32) {
	kb := st.kb
	kb.ForU32DontUnroll(kb.C0, kb.M.ConstantU32(kb.TU32, 8), kb.C1, func(e uint32) {
		idx256 := kb.IAdd(kb.Shl(e, kb.C5), st.lane)
		lr, lc := kb.Shr(idx256, kb.C4), kb.BitAnd(idx256, st.c15)
		mGlob := kb.IAdd(st.tileM, kb.IAdd(st.subMInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), lr)))
		nGlob := kb.IAdd(st.tileN, kb.IAdd(st.subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), lc)))
		kb.If(kb.LogAnd(kb.ULt(mGlob, st.M), kb.ULt(nGlob, st.N)), func() {
			acc := kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(acc, kb.U32BitsToF32(kb.LoadSharedU32(st.smem, st.ptrS, kb.IAdd(st.subCBase, idx256))))
			sVal := kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(sVal, st.scaleScalar)
			kb.If(st.hasScaleA, func() {
				aScIdx := mGlob
				if !st.splitK {
					aScIdx = kb.Select(kb.TU32, kb.INe(st.strideA, kb.C0), kb.IAdd(kb.IMul(st.batch, st.M), mGlob), mGlob)
				}
				kb.StoreLocal(sVal, kb.LoadF32(st.scaleABuf, aScIdx))
			})
			kb.If(st.hasScaleB, func() {
				bCond := kb.INe(st.strideB, kb.C0)
				if st.splitK {
					bCond = st.skHasBatch
				}
				bScIdx := kb.Select(kb.TU32, bCond, kb.IAdd(kb.IMul(st.batch, st.N), nGlob), nGlob)
				kb.StoreLocal(sVal, kb.FMul(kb.LoadLocal(kb.TF32, sVal), kb.LoadF32(st.scaleBBuf, bScIdx)))
			})
			kb.StoreLocal(acc, kb.FMul(kb.LoadLocal(kb.TF32, acc), kb.LoadLocal(kb.TF32, sVal)))
			cIdx := kb.IAdd(st.baseC, kb.IAdd(kb.IMul(mGlob, st.N), nGlob))
			if st.splitK {
				kb.StoreF32(st.cBuf, cIdx, kb.LoadLocal(kb.TF32, acc))
				return
			}
			kb.If(kb.IEq(st.biasMode, kb.C1), func() {
				kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(st.biasBuf, mGlob)))
			})
			kb.If(kb.IEq(st.biasMode, kb.C2), func() {
				kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(st.biasBuf, nGlob)))
			})
			outV := kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(outV, kb.applyActivation(kb.LoadLocal(kb.TF32, acc), st.actMode))
			kb.If(st.hasRes, func() {
				kb.StoreLocal(outV, kb.FAdd(kb.LoadLocal(kb.TF32, outV), kb.LoadF32(st.resBuf, cIdx)))
			})
			kb.StoreF32(st.cBuf, cIdx, kb.LoadLocal(kb.TF32, outV))
		})
	})
}

func (st *fp8GEMMState) emitEpilogue() {
	kb := st.kb
	st.subCBase = kb.IMul(st.subID, st.c256)
	st.ptrSubC = kb.M.NewID()
	kb.M.Op(OpAccessChain, st.ptrS, st.ptrSubC, st.smem, st.subCBase)
	numAcc := st.cfg.hmCount * st.cfg.hnCount
	for hm := uint32(0); hm < st.cfg.hmCount; hm++ {
		for hn := uint32(0); hn < st.cfg.hnCount; hn++ {
			ci := hm*st.cfg.hnCount + hn
			mat := kb.M.NewID()
			kb.M.Op(OpLoad, st.tMatC, mat, st.vC[ci])
			kb.M.Op(OpCooperativeMatrixStoreKHR, st.ptrSubC, mat, st.cRowMajor, st.c16, MemAccessNonPrivatePointer)
			kb.SubgroupBarrier()
			if st.outF16Epi {
				st.emitEpilogueTileF16(hm, hn)
			} else {
				st.emitEpilogueTileF32(hm, hn)
			}
			if ci < numAcc-1 {
				kb.SubgroupBarrier()
			}
		}
	}
}

func buildCoopGEMMFP8xFP8(tileMode int, splitK, outF16Epi bool) []uint32 {
	st := newFP8GEMMState(tileMode, splitK, outF16Epi)
	st.loadPCAndCoords()
	st.setupTilePointers()
	st.emitKLoop()
	st.emitEpilogue()
	return st.kb.EndMain()
}

// BuildCoopGEMMFP8xFP8_64x64 generates a 64x64x64 Wave32 FP8_E4M3 CoopMat GEMM.
func BuildCoopGEMMFP8xFP8_64x64() []uint32 {
	return buildCoopGEMMFP8xFP8(0, false, false)
}

// BuildCoopGEMMFP8xFP8_128x64 generates a 128x64x64 Wave32 FP8_E4M3 CoopMat GEMM.
func BuildCoopGEMMFP8xFP8_128x64() []uint32 {
	return buildCoopGEMMFP8xFP8(2, false, false)
}

// BuildCoopGEMMFP8xFP8_64x128 generates a 64x128x64 Wave32 FP8_E4M3 CoopMat GEMM.
func BuildCoopGEMMFP8xFP8_64x128() []uint32 {
	return buildCoopGEMMFP8xFP8(3, false, false)
}
