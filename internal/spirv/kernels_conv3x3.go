package spirv

// ImplicitConv3x3F16PC is the push-constant layout for implicit/direct 3x3 FP16 Conv kernels (88 bytes).
type ImplicitConv3x3F16PC struct {
	AddrW    uint64 // [Cout, 9, CinPad] FP16
	AddrX    uint64 // [Cin, IH, IW] FP32
	AddrBias uint64 // [Cout] FP32
	AddrY    uint64 // [Cout, OH, OW] FP32
	Cout     uint32
	Cin      uint32
	CinPad   uint32 // multiple of 32
	IH       uint32
	IW       uint32
	OH       uint32
	OW       uint32
	Stride   uint32
	Pad      uint32
	HasBias  uint32
	ActMode  uint32
	SplitK   uint32
	AddrRes  uint64 // optional [Cout, OH, OW] FP32 residual (0 = disabled)
}

type implicitConv3x3Cfg struct {
	tileMode                                                 int
	splitK, inF16, outF16                                    bool
	localX, tileMSize, tileNSize, subCount, hmCount, hnCount uint32
	smBStride, aLoads, pairMask, pairShift, bSteps, bRowStep uint32
}

func newImplicitConv3x3Cfg(tileMode int, splitK, inF16, outF16 bool) implicitConv3x3Cfg {
	cfg := implicitConv3x3Cfg{
		tileMode: tileMode, splitK: splitK, inF16: inF16, outF16: outF16,
		bSteps: 8, bRowStep: 4,
	}
	switch tileMode {
	case 4:
		cfg.localX, cfg.tileMSize, cfg.tileNSize, cfg.subCount = 128, 32, 128, 4
		cfg.hmCount, cfg.hnCount, cfg.smBStride, cfg.aLoads = 2, 2, 68, 1
		cfg.pairMask, cfg.pairShift, cfg.bSteps, cfg.bRowStep = 63, 6, 16, 2
	case 1:
		cfg.localX, cfg.tileMSize, cfg.tileNSize, cfg.subCount = 256, 128, 128, 8
		cfg.hmCount, cfg.hnCount, cfg.smBStride, cfg.aLoads = 4, 2, 68, 2
		cfg.pairMask, cfg.pairShift = 63, 6
	case 2:
		cfg.localX, cfg.tileMSize, cfg.tileNSize, cfg.subCount = 256, 64, 128, 8
		cfg.hmCount, cfg.hnCount, cfg.smBStride, cfg.aLoads = 2, 2, 68, 1
		cfg.pairMask, cfg.pairShift = 63, 6
	case 3:
		cfg.localX, cfg.tileMSize, cfg.tileNSize, cfg.subCount = 256, 96, 128, 8
		cfg.hmCount, cfg.hnCount, cfg.smBStride, cfg.aLoads = 3, 2, 68, 2
		cfg.pairMask, cfg.pairShift = 63, 6
	default:
		cfg.localX, cfg.tileMSize, cfg.tileNSize, cfg.subCount = 128, 64, 64, 4
		cfg.hmCount, cfg.hnCount, cfg.smBStride, cfg.aLoads = 2, 2, 36, 2
		cfg.pairMask, cfg.pairShift = 31, 5
	}
	return cfg
}

type implicitConv3x3State struct {
	cfg                                                   implicitConv3x3Cfg
	kb                                                    *KernelBuilder
	c8, c9, c15, c16, c20, c32, cTileM, cTileN            uint32
	cSmBStride, c256, c16U64, c0s, cRowMajor              uint32
	tMatA, tMatB, tMatC                                   uint32
	smemA, ptrSA, smBOff                                  uint32
	numAcc                                                uint32
	vC                                                    []uint32
	wAddr, xBuf, xBufU16, biasBuf, yBuf, yBufU32          uint32
	Cout, Cin, CinPad, iH, iW, oH, oW, stride, pad        uint32
	hasBias, actMode, pcSplitK, hasRes, resBuf, resBufU32 uint32
	lid, lane, subID, subMInWG, subNInWG, tileM, tileN    uint32
	oHW, iHW, iHS, iWS, padS, cinMax, coutMax             uint32
	aRowBuf, smABase                                      [2]uint32
	hasA1, vPA1                                           uint32
	tRow, inN0, inN1, baseIH0, baseIW0, baseIH1, baseIW1  uint32
	ptrA, ptrB                                            [][2]uint32
	smBBase0, sk                                          uint32
}

func newImplicitConv3x3State(cfg implicitConv3x3Cfg) *implicitConv3x3State {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80}
	kb := NewKernelBuilder(cfg.localX, types, offsets, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapFloat16)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	c8 := kb.M.ConstantU32(kb.TU32, 8)
	c9 := kb.M.ConstantU32(kb.TU32, 9)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c16 := kb.C16
	c20 := kb.M.ConstantU32(kb.TU32, 20)
	c32 := kb.C32
	cTileM := kb.M.ConstantU32(kb.TU32, cfg.tileMSize)
	cTileN := kb.M.ConstantU32(kb.TU32, cfg.tileNSize)
	cSmBStride := kb.M.ConstantU32(kb.TU32, cfg.smBStride)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c16U64 := kb.M.ConstantU64(kb.TU64, 16)
	c0s := kb.M.ConstantS32(kb.TS32, 0)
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
	smemA, ptrSA := kb.DeclareWorkgroupU32(max(smALen+smBLen, cfg.subCount*256))
	smBOff := kb.M.ConstantU32(kb.TU32, smALen)

	kb.BeginMain(cfg.localX)
	numAcc := cfg.hmCount * cfg.hnCount
	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	vC := make([]uint32, numAcc)
	for i := range vC {
		vC[i] = kb.DeclareFunctionVar(tPtrFnMatC)
		kb.M.Op(OpStore, vC[i], cNullC)
	}

	st := &implicitConv3x3State{
		cfg: cfg, kb: kb,
		c8: c8, c9: c9, c15: c15, c16: c16, c20: c20, c32: c32,
		cTileM: cTileM, cTileN: cTileN, cSmBStride: cSmBStride, c256: c256,
		c16U64: c16U64, c0s: c0s, cRowMajor: cRowMajor,
		tMatA: tMatA, tMatB: tMatB, tMatC: tMatC,
		smemA: smemA, ptrSA: ptrSA, smBOff: smBOff,
		numAcc: numAcc, vC: vC,
	}
	st.initCoords()
	st.initLoaders()
	return st
}

func (st *implicitConv3x3State) initCoords() {
	kb := st.kb
	st.wAddr = kb.LoadPC(0, kb.TU64)
	xAddr := kb.LoadPC(1, kb.TU64)
	st.xBuf = kb.U64ToBuf(kb.PtrBufF32, xAddr)
	st.xBufU16 = kb.U64ToBuf(kb.PtrBufU16, xAddr)
	st.biasBuf = kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yAddr := kb.LoadPC(3, kb.TU64)
	st.yBuf = kb.U64ToBuf(kb.PtrBufF32, yAddr)
	st.yBufU32 = kb.U64ToBuf(kb.PtrBufU32, yAddr)
	st.Cout = kb.LoadPC(4, kb.TU32)
	st.Cin = kb.LoadPC(5, kb.TU32)
	st.CinPad = kb.LoadPC(6, kb.TU32)
	st.iH = kb.LoadPC(7, kb.TU32)
	st.iW = kb.LoadPC(8, kb.TU32)
	st.oH = kb.LoadPC(9, kb.TU32)
	st.oW = kb.LoadPC(10, kb.TU32)
	st.stride = kb.LoadPC(11, kb.TU32)
	st.pad = kb.LoadPC(12, kb.TU32)
	st.hasBias = kb.LoadPC(13, kb.TU32)
	st.actMode = kb.LoadPC(14, kb.TU32)
	st.pcSplitK = kb.LoadPC(15, kb.TU32)
	resAddr := kb.LoadPC(16, kb.TU64)
	st.hasRes = kb.u64NonZero(resAddr)
	st.resBuf = kb.U64ToBuf(kb.PtrBufF32, resAddr)
	st.resBufU32 = kb.U64ToBuf(kb.PtrBufU32, resAddr)

	st.lid = kb.LocalIdx()
	st.lane = kb.SubLane()
	st.subID = kb.Shr(st.lid, kb.C5)
	st.initSubgroupTileCoords()

	st.tileM = kb.IMul(kb.WGIdY(), st.cTileM)
	st.tileN = kb.IMul(kb.WGIdX(), st.cTileN)
	st.oHW = kb.IMul(st.oH, st.oW)
	st.iHW = kb.IMul(st.iH, st.iW)
	st.iHS = kb.S32ToS32(st.iH)
	st.iWS = kb.S32ToS32(st.iW)
	st.padS = kb.S32ToS32(st.pad)
	st.cinMax = kb.ISub(st.Cin, kb.C1)
	st.coutMax = kb.ISub(st.Cout, kb.C1)
}

func (st *implicitConv3x3State) initSubgroupTileCoords() {
	kb := st.kb
	switch st.cfg.tileMode {
	case 4:
		st.subMInWG = kb.C0
		st.subNInWG = kb.Shl(st.subID, kb.C5)
	case 1:
		subM := kb.Shr(st.subID, kb.C2)
		subN := kb.BitAnd(st.subID, kb.C3)
		st.subMInWG = kb.Shl(subM, kb.C6)
		st.subNInWG = kb.Shl(subN, kb.C5)
	case 2:
		subM := kb.Shr(st.subID, kb.C2)
		subN := kb.BitAnd(st.subID, kb.C3)
		st.subMInWG = kb.Shl(subM, kb.C5)
		st.subNInWG = kb.Shl(subN, kb.C5)
	case 3:
		subM := kb.Shr(st.subID, kb.C2)
		subN := kb.BitAnd(st.subID, kb.C3)
		st.subMInWG = kb.IMul(subM, kb.M.ConstantU32(kb.TU32, 48))
		st.subNInWG = kb.Shl(subN, kb.C5)
	default:
		subM := kb.Shr(st.subID, kb.C1)
		subN := kb.BitAnd(st.subID, kb.C1)
		st.subMInWG = kb.Shl(subM, kb.C5)
		st.subNInWG = kb.Shl(subN, kb.C5)
	}
}

func (st *implicitConv3x3State) initLoaders() {
	kb := st.kb
	cinPadDiv8 := kb.Shr(st.CinPad, kb.C3)
	wRowStrideV4 := kb.IMul(st.c9, cinPadDiv8)
	ldARow0 := kb.Shr(st.lid, kb.C2)
	ldAColV4 := kb.BitAnd(st.lid, kb.C3)
	ldAColU32 := kb.Shl(ldAColV4, kb.C2)
	if st.cfg.tileMode == 3 {
		c64 := kb.M.ConstantU32(kb.TU32, 64)
		c95 := kb.M.ConstantU32(kb.TU32, 95)
		c128 := kb.M.ConstantU32(kb.TU32, 128)
		st.hasA1 = kb.ULt(st.lid, c128)
		st.vPA1 = kb.DeclareFunctionVar(kb.M.TypePointer(StorageFunction, kb.TVec4U32))
		for r := range uint32(2) {
			rLoc := ldARow0
			if r == 1 {
				rLoc = kb.UMin(kb.IAdd(ldARow0, c64), c95)
			}
			st.smABase[r] = kb.IAdd(kb.IMul(rLoc, st.c20), ldAColU32)
			safeM := kb.UMin(kb.IAdd(st.tileM, rLoc), st.coutMax)
			offV4 := kb.IAdd(kb.IMul(safeM, wRowStrideV4), ldAColV4)
			st.aRowBuf[r] = kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(st.wAddr, kb.IMulU64(kb.U32ToU64(offV4), st.c16U64)))
		}
	} else {
		aStepRows := st.cfg.tileMSize / st.cfg.aLoads
		for r := uint32(0); r < st.cfg.aLoads; r++ {
			rLoc := kb.IAdd(ldARow0, kb.M.ConstantU32(kb.TU32, r*aStepRows))
			st.smABase[r] = kb.IAdd(kb.IMul(rLoc, st.c20), ldAColU32)
			safeM := kb.UMin(kb.IAdd(st.tileM, rLoc), st.coutMax)
			offV4 := kb.IAdd(kb.IMul(safeM, wRowStrideV4), ldAColV4)
			st.aRowBuf[r] = kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(st.wAddr, kb.IMulU64(kb.U32ToU64(offV4), st.c16U64)))
		}
	}

	tPair := kb.BitAnd(st.lid, kb.M.ConstantU32(kb.TU32, st.cfg.pairMask))
	st.tRow = kb.Shr(st.lid, kb.M.ConstantU32(kb.TU32, st.cfg.pairShift))
	n0 := kb.IAdd(st.tileN, kb.Shl(tPair, kb.C1))
	n1 := kb.IAdd(n0, kb.C1)
	st.inN0, st.inN1 = kb.ULt(n0, st.oHW), kb.ULt(n1, st.oHW)
	safeN0 := kb.Select(kb.TU32, st.inN0, n0, kb.C0)
	safeN1 := kb.Select(kb.TU32, st.inN1, n1, kb.C0)
	oh0, ow0 := kb.UDiv(safeN0, st.oW), kb.UMod(safeN0, st.oW)
	oh1, ow1 := kb.UDiv(safeN1, st.oW), kb.UMod(safeN1, st.oW)
	st.baseIH0 = kb.SSub(kb.S32ToS32(kb.IMul(oh0, st.stride)), st.padS)
	st.baseIW0 = kb.SSub(kb.S32ToS32(kb.IMul(ow0, st.stride)), st.padS)
	st.baseIH1 = kb.SSub(kb.S32ToS32(kb.IMul(oh1, st.stride)), st.padS)
	st.baseIW1 = kb.SSub(kb.S32ToS32(kb.IMul(ow1, st.stride)), st.padS)

	st.ptrA = make([][2]uint32, st.cfg.hmCount)
	for hm := uint32(0); hm < st.cfg.hmCount; hm++ {
		mOff := kb.IMul(kb.IAdd(st.subMInWG, kb.M.ConstantU32(kb.TU32, hm*16)), st.c20)
		for ks := range uint32(2) {
			st.ptrA[hm][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, st.ptrSA, st.ptrA[hm][ks], st.smemA, kb.IAdd(mOff, kb.M.ConstantU32(kb.TU32, ks*8)))
		}
	}
	st.ptrB = make([][2]uint32, st.cfg.hnCount)
	for hn := uint32(0); hn < st.cfg.hnCount; hn++ {
		nColU32 := kb.IAdd(kb.Shr(st.subNInWG, kb.C1), kb.M.ConstantU32(kb.TU32, hn*8))
		for ks := range uint32(2) {
			st.ptrB[hn][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, st.ptrSA, st.ptrB[hn][ks], st.smemA, kb.IAdd(st.smBOff, kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, ks*16), st.cSmBStride), nColU32)))
		}
	}
	st.smBBase0 = kb.IAdd(st.smBOff, kb.IAdd(kb.IMul(st.tRow, st.cSmBStride), tPair))
}

func (st *implicitConv3x3State) emitWMMA() {
	kb := st.kb
	cReg := make([]uint32, st.numAcc)
	for i := range cReg {
		cReg[i] = kb.M.NewID()
		kb.M.Op(OpLoad, st.tMatC, cReg[i], st.vC[i])
	}
	for ks := range uint32(2) {
		a := make([]uint32, st.cfg.hmCount)
		for hm := uint32(0); hm < st.cfg.hmCount; hm++ {
			a[hm] = kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatA, a[hm], st.ptrA[hm][ks], st.cRowMajor, st.c20, MemAccessNonPrivatePointer)
		}
		b0 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatB, b0, st.ptrB[0][ks], st.cRowMajor, st.cSmBStride, MemAccessNonPrivatePointer)
		b1 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatB, b1, st.ptrB[1][ks], st.cRowMajor, st.cSmBStride, MemAccessNonPrivatePointer)
		for hm := uint32(0); hm < st.cfg.hmCount; hm++ {
			n0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, st.tMatC, n0, a[hm], b0, cReg[hm*2])
			n1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixMulAddKHR, st.tMatC, n1, a[hm], b1, cReg[hm*2+1])
			cReg[hm*2], cReg[hm*2+1] = n0, n1
		}
	}
	for i := range cReg {
		kb.M.Op(OpStore, st.vC[i], cReg[i])
	}
}

func (st *implicitConv3x3State) loadATile(wOff uint32) [2]uint32 {
	kb := st.kb
	var pA [2]uint32
	pA[0] = kb.LoadVec4U32(st.aRowBuf[0], wOff)
	if st.cfg.tileMode == 3 {
		kb.If(st.hasA1, func() {
			kb.M.Op(OpStore, st.vPA1, kb.LoadVec4U32(st.aRowBuf[1], wOff))
		})
	} else if st.cfg.aLoads == 2 {
		pA[1] = kb.LoadVec4U32(st.aRowBuf[1], wOff)
	}
	return pA
}

func (st *implicitConv3x3State) storeATile(pA [2]uint32) {
	kb := st.kb
	kb.storeV4U32ToLDS(st.smemA, st.ptrSA, st.smABase[0], pA[0])
	if st.cfg.tileMode == 3 {
		kb.If(st.hasA1, func() {
			v := kb.M.NewID()
			kb.M.Op(OpLoad, kb.TVec4U32, v, st.vPA1)
			kb.storeV4U32ToLDS(st.smemA, st.ptrSA, st.smABase[1], v)
		})
	} else if st.cfg.aLoads == 2 {
		kb.storeV4U32ToLDS(st.smemA, st.ptrSA, st.smABase[1], pA[1])
	}
}

func (st *implicitConv3x3State) storeB(pB []uint32) {
	kb := st.kb
	for s := uint32(0); s < st.cfg.bSteps; s++ {
		kb.StoreSharedU32(st.smemA, st.ptrSA, kb.IAdd(st.smBBase0, kb.M.ConstantU32(kb.TU32, s*st.cfg.bRowStep*st.cfg.smBStride)), pB[s])
	}
}

func (st *implicitConv3x3State) prefetchBTap(icVal, valid0, valid1, safePix0, safePix1 uint32) []uint32 {
	kb := st.kb
	packed := make([]uint32, st.cfg.bSteps)
	for s := uint32(0); s < st.cfg.bSteps; s++ {
		rLoc := kb.IAdd(kb.M.ConstantU32(kb.TU32, s*st.cfg.bRowStep), st.tRow)
		icCur := kb.IAdd(icVal, rLoc)
		inC := kb.ULt(icCur, st.Cin)
		cBase := kb.IMul(kb.UMin(icCur, st.cinMax), st.iHW)
		var xv0, xv1 uint32
		if st.cfg.inF16 {
			xv0 = kb.UnpackFP16Low(kb.LoadU16AsU32(st.xBufU16, kb.IAdd(cBase, safePix0)))
			xv1 = kb.UnpackFP16Low(kb.LoadU16AsU32(st.xBufU16, kb.IAdd(cBase, safePix1)))
		} else {
			xv0 = kb.LoadF32(st.xBuf, kb.IAdd(cBase, safePix0))
			xv1 = kb.LoadF32(st.xBuf, kb.IAdd(cBase, safePix1))
		}
		v0 := kb.Select(kb.TF32, kb.LogAnd(valid0, inC), xv0, kb.CF0)
		v1 := kb.Select(kb.TF32, kb.LogAnd(valid1, inC), xv1, kb.CF0)
		packed[s] = kb.PackHalf2x16(v0, v1)
	}
	return packed
}

func (st *implicitConv3x3State) emitKLoop() {
	kb := st.kb
	icStart, icEnd := kb.C0, st.CinPad
	if st.cfg.splitK {
		st.sk = kb.WGIdZ()
		nBlocks := kb.Shr(st.CinPad, kb.C5)
		bStart := kb.UDiv(kb.IMul(st.sk, nBlocks), st.pcSplitK)
		bEnd := kb.UDiv(kb.IMul(kb.IAdd(st.sk, kb.C1), nBlocks), st.pcSplitK)
		icStart, icEnd = kb.Shl(bStart, kb.C5), kb.Shl(bEnd, kb.C5)
	}
	kb.If(kb.ULt(icStart, icEnd), func() {
		kb.ForU32(kb.C0, st.c9, kb.C1, func(kIdx uint32) {
			st.emitTapLoop(kIdx, icStart, icEnd)
		})
	})
}

func (st *implicitConv3x3State) emitTapLoop(kIdx, icStart, icEnd uint32) {
	kb := st.kb
	khS, kwS := kb.S32ToS32(kb.UDiv(kIdx, kb.C3)), kb.S32ToS32(kb.UMod(kIdx, kb.C3))
	ih0S, iw0S := kb.SAdd(st.baseIH0, khS), kb.SAdd(st.baseIW0, kwS)
	ih1S, iw1S := kb.SAdd(st.baseIH1, khS), kb.SAdd(st.baseIW1, kwS)
	valid0 := kb.LogAnd(st.inN0, kb.LogAnd(kb.LogAnd(kb.SGe(ih0S, st.c0s), kb.SLt(ih0S, st.iHS)), kb.LogAnd(kb.SGe(iw0S, st.c0s), kb.SLt(iw0S, st.iWS))))
	valid1 := kb.LogAnd(st.inN1, kb.LogAnd(kb.LogAnd(kb.SGe(ih1S, st.c0s), kb.SLt(ih1S, st.iHS)), kb.LogAnd(kb.SGe(iw1S, st.c0s), kb.SLt(iw1S, st.iWS))))
	pix0 := kb.IAdd(kb.IMul(kb.S32ToU32(ih0S), st.iW), kb.S32ToU32(iw0S))
	pix1 := kb.IAdd(kb.IMul(kb.S32ToU32(ih1S), st.iW), kb.S32ToU32(iw1S))
	safePix0 := kb.Select(kb.TU32, valid0, pix0, kb.C0)
	safePix1 := kb.Select(kb.TU32, valid1, pix1, kb.C0)
	kOff := kb.IMul(kIdx, st.CinPad)

	wOffStart := kb.Shr(kb.IAdd(kOff, icStart), kb.C3)
	pAInit := st.loadATile(wOffStart)
	pBInit := st.prefetchBTap(icStart, valid0, valid1, safePix0, safePix1)
	st.storeATile(pAInit)
	st.storeB(pBInit)
	kb.WorkgroupBarrier()

	kb.ForU32(kb.IAdd(icStart, st.c32), icEnd, st.c32, func(icNext uint32) {
		wOffNext := kb.Shr(kb.IAdd(kOff, icNext), kb.C3)
		pA := st.loadATile(wOffNext)
		pB := st.prefetchBTap(icNext, valid0, valid1, safePix0, safePix1)
		st.emitWMMA()
		kb.WorkgroupBarrier()
		st.storeATile(pA)
		st.storeB(pB)
		kb.WorkgroupBarrier()
	})
	st.emitWMMA()
	kb.WorkgroupBarrier()
}

func (st *implicitConv3x3State) emitEpilogueF16(subCBase, hm, hn uint32) {
	kb := st.kb
	oHWHalf := kb.Shr(st.oHW, kb.C1)
	kb.ForU32DontUnroll(kb.C0, kb.C4, kb.C1, func(e uint32) {
		pairIdx := kb.IAdd(kb.Shl(e, kb.C5), st.lane)
		lr, lc0 := kb.Shr(pairIdx, kb.C3), kb.Shl(kb.BitAnd(pairIdx, kb.C7), kb.C1)
		mGlob := kb.IAdd(st.tileM, kb.IAdd(st.subMInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), lr)))
		nGlob := kb.IAdd(st.tileN, kb.IAdd(st.subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), lc0)))
		kb.If(kb.LogAnd(kb.ULt(mGlob, st.Cout), kb.ULt(nGlob, st.oHW)), func() {
			smOff0 := kb.IAdd(subCBase, kb.IAdd(kb.Shl(lr, kb.C4), lc0))
			a0, a1 := kb.DeclareLocal(kb.TF32), kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(a0, kb.U32BitsToF32(kb.LoadSharedU32(st.smemA, st.ptrSA, smOff0)))
			kb.StoreLocal(a1, kb.U32BitsToF32(kb.LoadSharedU32(st.smemA, st.ptrSA, kb.IAdd(smOff0, kb.C1))))
			kb.If(kb.INe(st.hasBias, kb.C0), func() {
				bv := kb.LoadF32(st.biasBuf, mGlob)
				kb.StoreLocal(a0, kb.FAdd(kb.LoadLocal(kb.TF32, a0), bv))
				kb.StoreLocal(a1, kb.FAdd(kb.LoadLocal(kb.TF32, a1), bv))
			})
			o0, o1 := kb.DeclareLocal(kb.TF32), kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(o0, kb.applyActivation(kb.LoadLocal(kb.TF32, a0), st.actMode))
			kb.StoreLocal(o1, kb.applyActivation(kb.LoadLocal(kb.TF32, a1), st.actMode))
			yIdx := kb.IAdd(kb.IMul(mGlob, oHWHalf), kb.Shr(nGlob, kb.C1))
			kb.If(st.hasRes, func() {
				r0, r1 := kb.unpackHalf2(kb.LoadU32(st.resBufU32, yIdx))
				kb.StoreLocal(o0, kb.FAdd(kb.LoadLocal(kb.TF32, o0), r0))
				kb.StoreLocal(o1, kb.FAdd(kb.LoadLocal(kb.TF32, o1), r1))
			})
			kb.StoreU32(st.yBufU32, yIdx, kb.PackHalf2x16(kb.LoadLocal(kb.TF32, o0), kb.LoadLocal(kb.TF32, o1)))
		})
	})
}

func (st *implicitConv3x3State) emitEpilogueF32(subCBase, skOutBase, hm, hn uint32) {
	kb := st.kb
	kb.ForU32DontUnroll(kb.C0, st.c8, kb.C1, func(e uint32) {
		idx256 := kb.IAdd(kb.Shl(e, kb.C5), st.lane)
		lr, lc := kb.Shr(idx256, kb.C4), kb.BitAnd(idx256, st.c15)
		mGlob := kb.IAdd(st.tileM, kb.IAdd(st.subMInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), lr)))
		nGlob := kb.IAdd(st.tileN, kb.IAdd(st.subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), lc)))
		kb.If(kb.LogAnd(kb.ULt(mGlob, st.Cout), kb.ULt(nGlob, st.oHW)), func() {
			v := kb.U32BitsToF32(kb.LoadSharedU32(st.smemA, st.ptrSA, kb.IAdd(subCBase, idx256)))
			if st.cfg.splitK {
				kb.StoreF32(st.yBuf, kb.IAdd(skOutBase, kb.IAdd(kb.IMul(mGlob, st.oHW), nGlob)), v)
				return
			}
			acc := kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(acc, v)
			kb.If(kb.INe(st.hasBias, kb.C0), func() {
				kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(st.biasBuf, mGlob)))
			})
			outV := kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(outV, kb.applyActivation(kb.LoadLocal(kb.TF32, acc), st.actMode))
			yIdx := kb.IAdd(kb.IMul(mGlob, st.oHW), nGlob)
			kb.If(st.hasRes, func() {
				kb.StoreLocal(outV, kb.FAdd(kb.LoadLocal(kb.TF32, outV), kb.LoadF32(st.resBuf, yIdx)))
			})
			kb.StoreF32(st.yBuf, yIdx, kb.LoadLocal(kb.TF32, outV))
		})
	})
}

func (st *implicitConv3x3State) emitEpilogue() {
	kb := st.kb
	subCBase := kb.IMul(st.subID, st.c256)
	ptrSubC := kb.M.NewID()
	kb.M.Op(OpAccessChain, st.ptrSA, ptrSubC, st.smemA, subCBase)
	var skOutBase uint32
	if st.cfg.splitK {
		skOutBase = kb.IMul(st.sk, kb.IMul(st.Cout, st.oHW))
	}
	for hm := uint32(0); hm < st.cfg.hmCount; hm++ {
		for hn := uint32(0); hn < st.cfg.hnCount; hn++ {
			ci := hm*st.cfg.hnCount + hn
			mat := kb.M.NewID()
			kb.M.Op(OpLoad, st.tMatC, mat, st.vC[ci])
			kb.M.Op(OpCooperativeMatrixStoreKHR, ptrSubC, mat, st.cRowMajor, st.c16, MemAccessNonPrivatePointer)
			kb.SubgroupBarrier()
			if st.cfg.outF16 && !st.cfg.splitK {
				st.emitEpilogueF16(subCBase, hm, hn)
			} else {
				st.emitEpilogueF32(subCBase, skOutBase, hm, hn)
			}
			if ci < st.numAcc-1 {
				kb.SubgroupBarrier()
			}
		}
	}
}

// buildImplicitConv3x3F16 builds an implicit 3x3 FP16 CoopMat Conv kernel reading FP32 or FP16 X directly.
// tileMode: 0 = 64x64 (localX=128), 1 = 128x128 (localX=256), 2 = 64x128 (localX=256), 3 = 96x128 (localX=256), 4 = 32x128 (localX=128).
func buildImplicitConv3x3F16(tileMode int, splitK, inF16, outF16 bool) []uint32 {
	st := newImplicitConv3x3State(newImplicitConv3x3Cfg(tileMode, splitK, inF16, outF16))
	st.emitKLoop()
	st.emitEpilogue()
	return st.kb.EndMain()
}

// BuildImplicitConv3x3F16_32x128 generates a 32x128 implicit 3x3 Wave32 FP16 CoopMat Conv kernel.
func BuildImplicitConv3x3F16_32x128() []uint32 {
	return buildImplicitConv3x3F16(4, false, false, false)
}

// BuildImplicitConv3x3F16_32x128_F16 reads FP16 X and writes FP16 Y.
func BuildImplicitConv3x3F16_32x128_F16() []uint32 {
	return buildImplicitConv3x3F16(4, false, true, true)
}

// BuildImplicitConv3x3F16_64 generates a 64x64 implicit 3x3 Wave32 FP16 CoopMat Conv kernel.
func BuildImplicitConv3x3F16_64() []uint32 {
	return buildImplicitConv3x3F16(0, false, false, false)
}

// BuildImplicitConv3x3F16_128 generates a 128x128 implicit 3x3 Wave32 FP16 CoopMat Conv kernel.
func BuildImplicitConv3x3F16_128() []uint32 {
	return buildImplicitConv3x3F16(1, false, false, false)
}

// BuildImplicitConv3x3F16_64x128 generates a 64x128 implicit 3x3 Wave32 FP16 CoopMat Conv kernel.
func BuildImplicitConv3x3F16_64x128() []uint32 {
	return buildImplicitConv3x3F16(2, false, false, false)
}

// BuildImplicitConv3x3F16_96x128 generates a 96x128 implicit 3x3 Wave32 FP16 CoopMat Conv kernel.
func BuildImplicitConv3x3F16_96x128() []uint32 {
	return buildImplicitConv3x3F16(3, false, false, false)
}

// BuildImplicitConv3x3F16_64_OutF16 reads FP32 X and writes packed FP16 Y (with optional FP16 residual).
func BuildImplicitConv3x3F16_64_OutF16() []uint32 {
	return buildImplicitConv3x3F16(0, false, false, true)
}

// BuildImplicitConv3x3F16_64_F16 reads FP16 X and writes packed FP16 Y (with optional FP16 residual).
func BuildImplicitConv3x3F16_64_F16() []uint32 {
	return buildImplicitConv3x3F16(0, false, true, true)
}

// BuildImplicitConv3x3F16_128_F16 reads FP16 X and writes packed FP16 Y (with optional FP16 residual).
func BuildImplicitConv3x3F16_128_F16() []uint32 {
	return buildImplicitConv3x3F16(1, false, true, true)
}

// BuildImplicitConv3x3F16_64x128_F16 reads FP16 X and writes packed FP16 Y (with optional FP16 residual).
func BuildImplicitConv3x3F16_64x128_F16() []uint32 {
	return buildImplicitConv3x3F16(2, false, true, true)
}

// BuildImplicitConv3x3F16_96x128_F16 reads FP16 X and writes packed FP16 Y (with optional FP16 residual).
func BuildImplicitConv3x3F16_96x128_F16() []uint32 {
	return buildImplicitConv3x3F16(3, false, true, true)
}

// BuildImplicitConv3x3F16SplitK_64 generates a 64x64 Split-K implicit 3x3 FP16 CoopMat Conv kernel.
func BuildImplicitConv3x3F16SplitK_64() []uint32 {
	return buildImplicitConv3x3F16(0, true, false, false)
}

// BuildImplicitConv3x3F16SplitK_128 generates a 128x128 Split-K implicit 3x3 FP16 CoopMat Conv kernel.
func BuildImplicitConv3x3F16SplitK_128() []uint32 {
	return buildImplicitConv3x3F16(1, true, false, false)
}

// BuildImplicitConv3x3F16SplitK_64x128 generates a 64x128 Split-K implicit 3x3 FP16 CoopMat Conv kernel.
func BuildImplicitConv3x3F16SplitK_64x128() []uint32 {
	return buildImplicitConv3x3F16(2, true, false, false)
}

// BuildImplicitConv3x3F16SplitK_64_InF16 reads FP16 X and writes FP32 partial outputs.
func BuildImplicitConv3x3F16SplitK_64_InF16() []uint32 {
	return buildImplicitConv3x3F16(0, true, true, false)
}

// BuildImplicitConv3x3F16SplitK_128_InF16 reads FP16 X and writes FP32 partial outputs.
func BuildImplicitConv3x3F16SplitK_128_InF16() []uint32 {
	return buildImplicitConv3x3F16(1, true, true, false)
}

// BuildImplicitConv3x3F16SplitK_64x128_InF16 reads FP16 X and writes FP32 partial outputs.
func BuildImplicitConv3x3F16SplitK_64x128_InF16() []uint32 {
	return buildImplicitConv3x3F16(2, true, true, false)
}
