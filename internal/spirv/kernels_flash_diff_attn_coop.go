package spirv

import "math"

type fdaCoopState struct {
	kb                         *KernelBuilder
	c12, c15, c16, c20, c31    uint32
	c64, c128, c192, c256      uint32
	cRowMajor, cColMajor       uint32
	tMatA, tMatB, tMatC        uint32
	cNullC                     uint32
	stageU32, ptrStageU32      uint32
	sLDS, ptrS                 uint32
	kLDS, ptrK                 uint32
	vLDS, ptrV                 uint32
	mTile, ptrMT               uint32
	rowM, ptrRM                uint32
	rowL, ptrRL                uint32
	vO0, vO1                   uint32
	qBufV4, kBufV4, vBufV4     uint32
	hasMask, maskBuf           uint32
	gBuf, bBuf, oBuf           uint32
	S, C, lambda, eps, qScale  uint32
	wgX, h, b, lid, wave, lane uint32
	qt, br                     uint32
	qCV4, kCV4, vCV4           uint32
	bhBase                     uint32
	qBHV4, kBHV4, vBHV4        uint32
	q0, negInf                 uint32
	stWaveOff, brOff, sWaveOff uint32
	pq, pk, pv0, pv1, pp, ps   uint32
	qMat                       uint32
	rLoc, cHalf, rmIdx         uint32
	sRowBase, pRowBase         uint32
}

func newFDACoopState() *fdaCoopState {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeF32, PCTypeF32,
		PCTypeF32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{
		0, 8, 16, 24,
		32, 40, 48,
		56, 60, 64, 68,
		72, 76, 80, 84, 88,
	}
	kb := NewKernelBuilder(128, types, offsets, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapFloat16)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	c16 := kb.C16
	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c20 := kb.M.ConstantU32(kb.TU32, 20)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c31 := kb.M.ConstantU32(kb.TU32, 31)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)
	cColMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutColMajor)
	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)
	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)

	st := &fdaCoopState{
		kb:        kb,
		c12:       c12,
		c20:       c20,
		c15:       c15,
		c16:       c16,
		c31:       c31,
		c64:       c64,
		c128:      c128,
		c256:      c256,
		cRowMajor: cRowMajor,
		cColMajor: cColMajor,
		tMatA:     tMatA,
		tMatB:     tMatB,
		tMatC:     tMatC,
		cNullC:    cNullC,
	}
	st.stageU32, st.ptrStageU32 = kb.DeclareWorkgroupU32(4 * 16 * 12)
	st.sLDS, st.ptrS = kb.DeclareWorkgroupF32(4 * 16 * 16)
	st.kLDS, st.ptrK = kb.DeclareWorkgroupU32(2 * 16 * 12)
	st.vLDS, st.ptrV = kb.DeclareWorkgroupU32(16 * 20)
	st.mTile, st.ptrMT = kb.DeclareWorkgroupF32(16)
	st.rowM, st.ptrRM = kb.DeclareWorkgroupF32(4 * 16)
	st.rowL, st.ptrRL = kb.DeclareWorkgroupF32(4 * 16)

	kb.BeginMain(128)
	st.vO0 = kb.DeclareFunctionVar(tPtrFnMatC)
	st.vO1 = kb.DeclareFunctionVar(tPtrFnMatC)
	kb.M.Op(OpStore, st.vO0, st.cNullC)
	kb.M.Op(OpStore, st.vO1, st.cNullC)
	st.initCoordsAndPC()
	return st
}

func (st *fdaCoopState) initCoordsAndPC() {
	kb := st.kb
	st.qBufV4 = kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	st.kBufV4 = kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	st.vBufV4 = kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(2, kb.TU64))
	maskAddr := kb.LoadPC(3, kb.TU64)
	st.hasMask = kb.u64NonZero(maskAddr)
	st.maskBuf = kb.U64ToBuf(kb.PtrBufF32, maskAddr)
	st.gBuf = kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	st.bBuf = kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(5, kb.TU64))
	st.oBuf = kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(6, kb.TU64))

	st.S = kb.LoadPC(7, kb.TU32)
	H := kb.LoadPC(8, kb.TU32)
	st.lambda = kb.LoadPC(9, kb.TF32)
	st.eps = kb.LoadPC(10, kb.TF32)
	st.qScale = kb.LoadPC(11, kb.TF32)
	qStridePC, kStridePC, vStridePC := kb.LoadPC(12, kb.TU32), kb.LoadPC(13, kb.TU32), kb.LoadPC(14, kb.TU32)

	st.wgX, st.h, st.b = kb.WGIdX(), kb.WGIdY(), kb.WGIdZ()
	st.lid = kb.LocalIdx()
	st.wave = kb.Shr(st.lid, kb.C5)
	st.lane = kb.BitAnd(st.lid, st.c31)
	st.qt = kb.Shr(st.wave, kb.C1)
	st.br = kb.BitAnd(st.wave, kb.C1)

	st.C = kb.Shl(H, kb.C5)
	qC := kb.Select(kb.TU32, kb.INe(qStridePC, kb.C0), qStridePC, st.C)
	kC := kb.Select(kb.TU32, kb.INe(kStridePC, kb.C0), kStridePC, st.C)
	vC := kb.Select(kb.TU32, kb.INe(vStridePC, kb.C0), vStridePC, st.C)
	hOff := kb.Shl(st.h, kb.C5)
	st.bhBase = kb.IAdd(kb.IMul(kb.IMul(st.b, st.S), st.C), hOff)

	st.qCV4, st.kCV4, st.vCV4 = kb.Shr(qC, kb.C2), kb.Shr(kC, kb.C2), kb.Shr(vC, kb.C2)
	hOffV4 := kb.Shl(st.h, kb.C3)
	st.qBHV4 = kb.IAdd(kb.IMul(kb.IMul(st.b, st.S), st.qCV4), hOffV4)
	st.kBHV4 = kb.IAdd(kb.IMul(kb.IMul(st.b, st.S), st.kCV4), hOffV4)
	st.vBHV4 = kb.IAdd(kb.IMul(kb.IMul(st.b, st.S), st.vCV4), hOffV4)
	st.q0 = kb.Shl(st.wgX, kb.C5)
	st.negInf = kb.M.ConstantF32(kb.TF32, float32(math.Inf(-1)))
	st.c192 = kb.M.ConstantU32(kb.TU32, 16*12)
}

func (st *fdaCoopState) emitPrologue() {
	kb := st.kb
	kb.ForU32(st.lid, st.c256, st.c128, func(idx uint32) {
		rAll := kb.Shr(idx, kb.C3)
		v4Idx := kb.BitAnd(idx, kb.C7)
		qHalf := kb.Shr(rAll, kb.C4)
		r := kb.BitAnd(rAll, st.c15)
		qBr := kb.Shr(v4Idx, kb.C2)
		wIdx := kb.IAdd(kb.Shl(qHalf, kb.C1), qBr)
		dPair0 := kb.Shl(kb.BitAnd(v4Idx, kb.C3), kb.C1)
		qRow := kb.IAdd(st.q0, rAll)
		p0, p1 := kb.DeclareLocal(kb.TU32), kb.DeclareLocal(kb.TU32)
		kb.StoreLocal(p0, kb.C0)
		kb.StoreLocal(p1, kb.C0)
		kb.If(kb.ULt(qRow, st.S), func() {
			qv := kb.LoadVec4F32(st.qBufV4, kb.IAdd(st.qBHV4, kb.IAdd(kb.IMul(qRow, st.qCV4), v4Idx)))
			x0 := kb.FMul(kb.Extract(kb.TF32, qv, 0), st.qScale)
			x1 := kb.FMul(kb.Extract(kb.TF32, qv, 1), st.qScale)
			x2 := kb.FMul(kb.Extract(kb.TF32, qv, 2), st.qScale)
			x3 := kb.FMul(kb.Extract(kb.TF32, qv, 3), st.qScale)
			kb.StoreLocal(p0, kb.PackHalf2x16(x0, x1))
			kb.StoreLocal(p1, kb.PackHalf2x16(x2, x3))
		})
		off := kb.IAdd(kb.IMul(wIdx, st.c192), kb.IAdd(kb.IMul(r, st.c12), dPair0))
		kb.StoreSharedU32(st.stageU32, st.ptrStageU32, off, kb.LoadLocal(kb.TU32, p0))
		kb.StoreSharedU32(st.stageU32, st.ptrStageU32, kb.IAdd(off, kb.C1), kb.LoadLocal(kb.TU32, p1))
	})

	kb.If(kb.ULt(st.lid, st.c64), func() {
		kb.StoreSharedF32(st.rowM, st.ptrRM, st.lid, st.negInf)
		kb.StoreSharedF32(st.rowL, st.ptrRL, st.lid, kb.CF0)
	})
	kb.WorkgroupBarrier()

	st.stWaveOff = kb.IMul(st.wave, st.c192)
	st.brOff = kb.IMul(st.br, st.c192)
	st.sWaveOff = kb.Shl(st.wave, kb.C8)
	acPtr := func(ptrT, arr, idx uint32) uint32 {
		id := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrT, id, arr, idx)
		return id
	}
	st.pq = acPtr(st.ptrStageU32, st.stageU32, st.stWaveOff)
	st.pk = acPtr(st.ptrK, st.kLDS, st.brOff)
	st.pv0 = acPtr(st.ptrV, st.vLDS, kb.C0)
	st.pv1 = acPtr(st.ptrV, st.vLDS, kb.C8)
	st.pp = st.pq
	st.ps = acPtr(st.ptrS, st.sLDS, st.sWaveOff)

	st.qMat = kb.M.NewID()
	kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatA, st.qMat, st.pq, st.cRowMajor, st.c12, MemAccessNonPrivatePointer)

	st.rLoc = kb.BitAnd(st.lane, st.c15)
	st.cHalf = kb.Shl(kb.Shr(st.lane, kb.C4), kb.C3)
	st.rmIdx = kb.IAdd(kb.Shl(st.wave, kb.C4), st.rLoc)
	st.sRowBase = kb.IAdd(st.sWaveOff, kb.Shl(st.rLoc, kb.C4))
	st.pRowBase = kb.IAdd(st.stWaveOff, kb.IAdd(kb.IMul(st.rLoc, st.c12), kb.Shr(st.cHalf, kb.C1)))
}

func (st *fdaCoopState) emitKVTileLoad(k0 uint32) {
	kb := st.kb
	kb.If(kb.ULt(st.lid, st.c16), func() {
		k := kb.IAdd(k0, st.lid)
		mv := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(mv, st.negInf)
		kb.If(kb.ULt(k, st.S), func() {
			kb.StoreLocal(mv, kb.CF0)
			kb.If(st.hasMask, func() {
				kb.StoreLocal(mv, kb.LoadF32(st.maskBuf, kb.IAdd(kb.IMul(st.b, st.S), k)))
			})
		})
		kb.StoreSharedF32(st.mTile, st.ptrMT, st.lid, kb.LoadLocal(kb.TF32, mv))
	})

	kLoc := kb.Shr(st.lid, kb.C3)
	v4Idx := kb.BitAnd(st.lid, kb.C7)
	kRow := kb.IAdd(k0, kLoc)
	inK := kb.ULt(kRow, st.S)
	kp0, kp1 := kb.DeclareLocal(kb.TU32), kb.DeclareLocal(kb.TU32)
	kb.StoreLocal(kp0, kb.C0)
	kb.StoreLocal(kp1, kb.C0)
	vp0, vp1 := kb.DeclareLocal(kb.TU32), kb.DeclareLocal(kb.TU32)
	kb.StoreLocal(vp0, kb.C0)
	kb.StoreLocal(vp1, kb.C0)
	kb.If(inK, func() {
		kv := kb.LoadVec4F32(st.kBufV4, kb.IAdd(st.kBHV4, kb.IAdd(kb.IMul(kRow, st.kCV4), v4Idx)))
		kb.StoreLocal(kp0, kb.PackHalf2x16(kb.Extract(kb.TF32, kv, 0), kb.Extract(kb.TF32, kv, 1)))
		kb.StoreLocal(kp1, kb.PackHalf2x16(kb.Extract(kb.TF32, kv, 2), kb.Extract(kb.TF32, kv, 3)))
		vv := kb.LoadVec4F32(st.vBufV4, kb.IAdd(st.vBHV4, kb.IAdd(kb.IMul(kRow, st.vCV4), v4Idx)))
		kb.StoreLocal(vp0, kb.PackHalf2x16(kb.Extract(kb.TF32, vv, 0), kb.Extract(kb.TF32, vv, 1)))
		kb.StoreLocal(vp1, kb.PackHalf2x16(kb.Extract(kb.TF32, vv, 2), kb.Extract(kb.TF32, vv, 3)))
	})
	kBr := kb.Shr(v4Idx, kb.C2)
	dPair0 := kb.Shl(kb.BitAnd(v4Idx, kb.C3), kb.C1)
	kOff := kb.IAdd(kb.IMul(kBr, st.c192), kb.IAdd(kb.IMul(kLoc, st.c12), dPair0))
	kb.StoreSharedU32(st.kLDS, st.ptrK, kOff, kb.LoadLocal(kb.TU32, kp0))
	kb.StoreSharedU32(st.kLDS, st.ptrK, kb.IAdd(kOff, kb.C1), kb.LoadLocal(kb.TU32, kp1))
	vOff := kb.IAdd(kb.IMul(kLoc, st.c20), kb.Shl(v4Idx, kb.C1))
	kb.StoreSharedU32(st.vLDS, st.ptrV, vOff, kb.LoadLocal(kb.TU32, vp0))
	kb.StoreSharedU32(st.vLDS, st.ptrV, kb.IAdd(vOff, kb.C1), kb.LoadLocal(kb.TU32, vp1))
	kb.WorkgroupBarrier()
}

func (st *fdaCoopState) emitSoftmaxAndAccum(k0 uint32) {
	kb := st.kb
	kMat := kb.M.NewID()
	kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatB, kMat, st.pk, st.cColMajor, st.c12, MemAccessNonPrivatePointer)
	sMat := kb.M.NewID()
	kb.M.Op(OpCooperativeMatrixMulAddKHR, st.tMatC, sMat, st.qMat, kMat, st.cNullC)
	kb.M.Op(OpCooperativeMatrixStoreKHR, st.ps, sMat, st.cRowMajor, st.c16, MemAccessNonPrivatePointer)
	kb.SubgroupBarrier()

	var sv [8]uint32
	lMax := st.negInf
	for j := range uint32(8) {
		col := kb.IAdd(st.cHalf, kb.M.ConstantU32(kb.TU32, j))
		mv := kb.LoadSharedF32(st.mTile, st.ptrMT, col)
		val := kb.FAdd(kb.LoadSharedF32(st.sLDS, st.ptrS, kb.IAdd(st.sRowBase, col)), mv)
		sv[j] = val
		lMax = kb.FMax(lMax, val)
	}
	mTileVal := kb.FMax(lMax, kb.SubgroupShuffleXorF32(lMax, st.c16))
	mOld := kb.LoadSharedF32(st.rowM, st.ptrRM, st.rmIdx)
	mNew := kb.FMax(mOld, mTileVal)
	mNewNI, mOldNI := kb.FEq(mNew, st.negInf), kb.FEq(mOld, st.negInf)
	safeNew := kb.Select(kb.TF32, mNewNI, kb.CF0, mNew)
	alpha := kb.Select(kb.TF32, kb.LogOr(mOldNI, mNewNI), kb.CF0, kb.Exp(kb.FSub(mOld, safeNew)))

	var pv [8]uint32
	lSum, notNI := kb.CF0, kb.LogNot(mNewNI)
	for j := range uint32(8) {
		ev := kb.Select(kb.TF32, notNI, kb.Exp(kb.FSub(sv[j], safeNew)), kb.CF0)
		pv[j] = ev
		lSum = kb.FAdd(lSum, ev)
	}
	tileSum := kb.FAdd(lSum, kb.SubgroupShuffleXorF32(lSum, st.c16))
	lNew := kb.FMA(kb.LoadSharedF32(st.rowL, st.ptrRL, st.rmIdx), alpha, tileSum)
	kb.If(kb.IEq(kb.Shr(st.lane, kb.C4), kb.C0), func() {
		kb.StoreSharedF32(st.rowM, st.ptrRM, st.rmIdx, mNew)
		kb.StoreSharedF32(st.rowL, st.ptrRL, st.rmIdx, lNew)
	})
	for j := range uint32(4) {
		kb.StoreSharedU32(st.stageU32, st.ptrStageU32, kb.IAdd(st.pRowBase, kb.M.ConstantU32(kb.TU32, j)), kb.PackHalf2x16(pv[j*2], pv[j*2+1]))
	}
	kb.SubgroupBarrier()

	rescaleOne := func(vO uint32) {
		oCur := kb.M.NewID()
		kb.M.Op(OpLoad, st.tMatC, oCur, vO)
		kb.M.Op(OpCooperativeMatrixStoreKHR, st.ps, oCur, st.cRowMajor, st.c16, MemAccessNonPrivatePointer)
		kb.SubgroupBarrier()
		for j := range uint32(8) {
			oi := kb.IAdd(st.sRowBase, kb.IAdd(st.cHalf, kb.M.ConstantU32(kb.TU32, j)))
			kb.StoreSharedF32(st.sLDS, st.ptrS, oi, kb.FMul(kb.LoadSharedF32(st.sLDS, st.ptrS, oi), alpha))
		}
		kb.SubgroupBarrier()
		oScaled := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatC, oScaled, st.ps, st.cRowMajor, st.c16, MemAccessNonPrivatePointer)
		kb.M.Op(OpStore, vO, oScaled)
	}
	kb.If(kb.INe(k0, kb.C0), func() {
		rescaleOne(st.vO0)
		rescaleOne(st.vO1)
	})

	pMat := kb.M.NewID()
	kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatA, pMat, st.pp, st.cRowMajor, st.c12, MemAccessNonPrivatePointer)
	st.accumPV(pMat, st.pv0, st.vO0)
	st.accumPV(pMat, st.pv1, st.vO1)
	kb.WorkgroupBarrier()
}

func (st *fdaCoopState) accumPV(pMat, pv, vO uint32) {
	kb := st.kb
	vMat := kb.M.NewID()
	kb.M.Op(OpCooperativeMatrixLoadKHR, st.tMatB, vMat, pv, st.cRowMajor, st.c20, MemAccessNonPrivatePointer)
	oCur := kb.M.NewID()
	kb.M.Op(OpLoad, st.tMatC, oCur, vO)
	oNew := kb.M.NewID()
	kb.M.Op(OpCooperativeMatrixMulAddKHR, st.tMatC, oNew, pMat, vMat, oCur)
	kb.M.Op(OpStore, vO, oNew)
}

func (st *fdaCoopState) emitEpilogue() {
	kb := st.kb
	inv32 := kb.M.ConstantF32(kb.TF32, 1.0/32.0)
	gammaVal, betaVal := kb.LoadF32(st.gBuf, st.lane), kb.LoadF32(st.bBuf, st.lane)
	dHalf := kb.Shr(st.lane, kb.C4)
	dLoc := kb.BitAnd(st.lane, st.c15)
	qtRowBase := kb.Shl(st.qt, kb.C4)
	qtRMBase := kb.Shl(st.qt, kb.C5)
	qtSBase := kb.Shl(st.qt, kb.M.ConstantU32(kb.TU32, 9))
	rStart := kb.Shl(st.br, kb.C3)
	_ = kb.IAdd(rStart, kb.C8)

	var aReg [8]uint32
	for r := range uint32(8) {
		aReg[r] = kb.DeclareLocal(kb.TF32)
	}
	storeAndReadHalf := func(vO, activeHalf uint32) {
		oCur := kb.M.NewID()
		kb.M.Op(OpLoad, st.tMatC, oCur, vO)
		kb.M.Op(OpCooperativeMatrixStoreKHR, st.ps, oCur, st.cRowMajor, st.c16, MemAccessNonPrivatePointer)
		kb.WorkgroupBarrier()
		kb.If(kb.IEq(dHalf, activeHalf), func() {
			for r := range uint32(8) {
				rLocIdx := kb.IAdd(rStart, kb.M.ConstantU32(kb.TU32, r))
				l1 := kb.LoadSharedF32(st.rowL, st.ptrRL, kb.IAdd(qtRMBase, rLocIdx))
				l2 := kb.LoadSharedF32(st.rowL, st.ptrRL, kb.IAdd(qtRMBase, kb.IAdd(st.c16, rLocIdx)))
				inv1 := kb.Select(kb.TF32, kb.FGt(l1, kb.CF0), kb.FDiv(kb.CF1, l1), kb.CF0)
				inv2 := kb.Select(kb.TF32, kb.FGt(l2, kb.CF0), kb.FDiv(kb.CF1, l2), kb.CF0)
				off1 := kb.IAdd(qtSBase, kb.IAdd(kb.Shl(rLocIdx, kb.C4), dLoc))
				off2 := kb.IAdd(st.c256, off1)
				val := kb.FSub(kb.FMul(kb.LoadSharedF32(st.sLDS, st.ptrS, off1), inv1),
					kb.FMul(st.lambda, kb.FMul(kb.LoadSharedF32(st.sLDS, st.ptrS, off2), inv2)))
				kb.StoreLocal(aReg[r], val)
			}
		})
		kb.WorkgroupBarrier()
	}
	storeAndReadHalf(st.vO0, kb.C0)
	storeAndReadHalf(st.vO1, kb.C1)

	for r := range uint32(8) {
		rLocIdx := kb.IAdd(rStart, kb.M.ConstantU32(kb.TU32, r))
		qRow := kb.IAdd(st.q0, kb.IAdd(qtRowBase, rLocIdx))
		a := kb.LoadLocal(kb.TF32, aReg[r])
		mean := kb.FMul(kb.SubgroupFAdd(a), inv32)
		diff := kb.FSub(a, mean)
		varSum := kb.SubgroupFAdd(kb.FMul(diff, diff))
		invStd := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(varSum, inv32), st.eps)))
		kb.If(kb.ULt(qRow, st.S), func() {
			out := kb.FMA(kb.FMul(diff, invStd), gammaVal, betaVal)
			kb.StoreF32(st.oBuf, kb.IAdd(st.bhBase, kb.IAdd(kb.IMul(qRow, st.C), st.lane)), out)
		})
	}
}

// BuildFlashDiffAttnCoopF16 builds an FP16 CoopMat online-softmax Flash Differential Attention
// + subln LayerNorm kernel for S <= 128, D_qk = 16, D_v = 32, arbitrary H and B.
// Dispatch: gx = (S + 31) / 32, gy = H, gz = B, local_size_x = 128, reqSubgroupSize = 32.
func BuildFlashDiffAttnCoopF16() []uint32 {
	st := newFDACoopState()
	st.emitPrologue()
	st.kb.ForU32DontUnroll(st.kb.C0, st.S, st.c16, func(k0 uint32) {
		st.emitKVTileLoad(k0)
		st.emitSoftmaxAndAccum(k0)
	})
	st.emitEpilogue()
	return st.kb.EndMain()
}
