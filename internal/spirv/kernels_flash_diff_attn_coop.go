package spirv

import "math"

// BuildFlashDiffAttnCoopF16 builds an FP16 CoopMat online-softmax Flash Differential Attention
// + subln LayerNorm kernel for S <= 128, D_qk = 16, D_v = 32, arbitrary H and B.
// Uses Q_TILE = 32 with 4 Wave32s (local_size_x = 128, reqSubgroupSize = 32):
//   - wave 0: q0..15,  branch 1
//   - wave 1: q0..15,  branch 2
//   - wave 2: q16..31, branch 1
//   - wave 3: q16..31, branch 2
// Keeps o0/o1 CoopMat accumulators resident in VGPRs across the K-loop (rescaling via sLDS
// bounce buffer only when k0 > 0) so LDS drops from 20 KiB -> ~10.2 KiB (10-12 W/SM on gfx1201,
// up from 3 W/SM previously) while sharing kLDS/vLDS/mTile across all 4 waves.
// Dispatch: gx = (S + 31) / 32, gy = H, gz = B, local_size_x = 128, reqSubgroupSize = 32.
func BuildFlashDiffAttnCoopF16() []uint32 {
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
	c12 := kb.M.ConstantU32(kb.TU32, 12) // 16 F16 + 8 F16 pad = 12 u32
	c20 := kb.M.ConstantU32(kb.TU32, 20) // 32 F16 + 8 F16 pad = 20 u32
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

	// LDS budget: ~10.3 KiB total (6 WGs/CU x 4 waves/WG = 24 waves/CU -> 12 W/SM on gfx1201!).
	// stageU32 aliases Q (prologue) and P (softmax probs); sLDS aliases S scores, O rescale bounce,
	// and epilogue O1/O2 differential combine exchange (16 columns at a time).
	stageU32, ptrStageU32 := kb.DeclareWorkgroupU32(4 * 16 * 12) // 3.0 KiB
	sLDS, ptrS := kb.DeclareWorkgroupF32(4 * 16 * 16)           // 4.0 KiB
	kLDS, ptrK := kb.DeclareWorkgroupU32(2 * 16 * 12)           // 1.5 KiB ([kLoc, d] F16 pairs, ColMajor)
	vLDS, ptrV := kb.DeclareWorkgroupU32(16 * 20)               // 1.25 KiB ([kLoc, d] F16 pairs)
	mTile, ptrMT := kb.DeclareWorkgroupF32(16)                  // 64 B
	rowM, ptrRM := kb.DeclareWorkgroupF32(4 * 16)               // 256 B
	rowL, ptrRL := kb.DeclareWorkgroupF32(4 * 16)               // 256 B

	kb.BeginMain(128)

	vO0 := kb.DeclareFunctionVar(tPtrFnMatC)
	vO1 := kb.DeclareFunctionVar(tPtrFnMatC)
	kb.M.Op(OpStore, vO0, cNullC)
	kb.M.Op(OpStore, vO1, cNullC)

	qBufV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	kBufV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	vBufV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(2, kb.TU64))
	maskAddr := kb.LoadPC(3, kb.TU64)
	hasMask := kb.u64NonZero(maskAddr)
	maskBuf := kb.U64ToBuf(kb.PtrBufF32, maskAddr)
	gBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(5, kb.TU64))
	oBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(6, kb.TU64))

	S := kb.LoadPC(7, kb.TU32)
	H := kb.LoadPC(8, kb.TU32)
	lambda := kb.LoadPC(9, kb.TF32)
	eps := kb.LoadPC(10, kb.TF32)
	qScale := kb.LoadPC(11, kb.TF32)
	qStridePC := kb.LoadPC(12, kb.TU32)
	kStridePC := kb.LoadPC(13, kb.TU32)
	vStridePC := kb.LoadPC(14, kb.TU32)

	wgX := kb.WGIdX()
	h := kb.WGIdY()
	b := kb.WGIdZ()
	lid := kb.LocalIdx()
	wave := kb.Shr(lid, kb.C5) // 0..3: (qt = wave>>1, br = wave&1)
	lane := kb.BitAnd(lid, c31)
	qt := kb.Shr(wave, kb.C1) // 0 or 1
	br := kb.BitAnd(wave, kb.C1)

	C := kb.Shl(H, kb.C5)
	qC := kb.Select(kb.TU32, kb.INe(qStridePC, kb.C0), qStridePC, C)
	kC := kb.Select(kb.TU32, kb.INe(kStridePC, kb.C0), kStridePC, C)
	vC := kb.Select(kb.TU32, kb.INe(vStridePC, kb.C0), vStridePC, C)
	hOff := kb.Shl(h, kb.C5)
	bhBase := kb.IAdd(kb.IMul(kb.IMul(b, S), C), hOff)

	qCV4 := kb.Shr(qC, kb.C2)
	kCV4 := kb.Shr(kC, kb.C2)
	vCV4 := kb.Shr(vC, kb.C2)
	hOffV4 := kb.Shl(h, kb.C3) // h * 8
	qBHV4 := kb.IAdd(kb.IMul(kb.IMul(b, S), qCV4), hOffV4)
	kBHV4 := kb.IAdd(kb.IMul(kb.IMul(b, S), kCV4), hOffV4)
	vBHV4 := kb.IAdd(kb.IMul(kb.IMul(b, S), vCV4), hOffV4)

	q0 := kb.Shl(wgX, kb.C5) // wgX * 32
	negInf := kb.M.ConstantF32(kb.TF32, float32(math.Inf(-1)))
	c192 := kb.M.ConstantU32(kb.TU32, 16*12)

	// 1. Load Q[q0..q0+31, 0..31] via 128-bit LoadVec4F32 (2 loads/thread) into stageU32.
	kb.ForU32(lid, c256, c128, func(idx uint32) {
		rAll := kb.Shr(idx, kb.C3)     // 0..31
		v4Idx := kb.BitAnd(idx, kb.C7) // 0..7
		qHalf := kb.Shr(rAll, kb.C4)   // 0 or 1
		r := kb.BitAnd(rAll, c15)      // 0..15
		qBr := kb.Shr(v4Idx, kb.C2)    // 0 or 1
		wIdx := kb.IAdd(kb.Shl(qHalf, kb.C1), qBr)
		dPair0 := kb.Shl(kb.BitAnd(v4Idx, kb.C3), kb.C1)
		qRow := kb.IAdd(q0, rAll)
		p0 := kb.DeclareLocal(kb.TU32)
		p1 := kb.DeclareLocal(kb.TU32)
		kb.StoreLocal(p0, kb.C0)
		kb.StoreLocal(p1, kb.C0)
		kb.If(kb.ULt(qRow, S), func() {
			qv := kb.LoadVec4F32(qBufV4, kb.IAdd(qBHV4, kb.IAdd(kb.IMul(qRow, qCV4), v4Idx)))
			x0 := kb.FMul(kb.Extract(kb.TF32, qv, 0), qScale)
			x1 := kb.FMul(kb.Extract(kb.TF32, qv, 1), qScale)
			x2 := kb.FMul(kb.Extract(kb.TF32, qv, 2), qScale)
			x3 := kb.FMul(kb.Extract(kb.TF32, qv, 3), qScale)
			kb.StoreLocal(p0, kb.PackHalf2x16(x0, x1))
			kb.StoreLocal(p1, kb.PackHalf2x16(x2, x3))
		})
		off := kb.IAdd(kb.IMul(wIdx, c192), kb.IAdd(kb.IMul(r, c12), dPair0))
		kb.StoreSharedU32(stageU32, ptrStageU32, off, kb.LoadLocal(kb.TU32, p0))
		kb.StoreSharedU32(stageU32, ptrStageU32, kb.IAdd(off, kb.C1), kb.LoadLocal(kb.TU32, p1))
	})

	kb.If(kb.ULt(lid, c64), func() {
		kb.StoreSharedF32(rowM, ptrRM, lid, negInf)
		kb.StoreSharedF32(rowL, ptrRL, lid, kb.CF0)
	})
	kb.WorkgroupBarrier()

	// Precompute per-wave LDS pointers.
	stWaveOff := kb.IMul(wave, c192)
	brOff := kb.IMul(br, c192)
	sWaveOff := kb.Shl(wave, kb.C8) // wave * 256

	acPtr := func(ptrT, arr, idx uint32) uint32 {
		id := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrT, id, arr, idx)
		return id
	}
	pq := acPtr(ptrStageU32, stageU32, stWaveOff)
	pk := acPtr(ptrK, kLDS, brOff)
	pv0 := acPtr(ptrV, vLDS, kb.C0)
	pv1 := acPtr(ptrV, vLDS, kb.C8)
	pp := pq
	ps := acPtr(ptrS, sLDS, sWaveOff)

	qMat := kb.M.NewID()
	kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, qMat, pq, cRowMajor, c12, MemAccessNonPrivatePointer)

	rLoc := kb.BitAnd(lane, c15)
	cHalf := kb.Shl(kb.Shr(lane, kb.C4), kb.C3) // 0 or 8
	rmIdx := kb.IAdd(kb.Shl(wave, kb.C4), rLoc)
	sRowBase := kb.IAdd(sWaveOff, kb.Shl(rLoc, kb.C4))
	pRowBase := kb.IAdd(stWaveOff, kb.IAdd(kb.IMul(rLoc, c12), kb.Shr(cHalf, kb.C1)))

	// 2. Loop over K/V tiles of 16 keys (4 waves share K/V loads!).
	kb.ForU32DontUnroll(kb.C0, S, c16, func(k0 uint32) {
		kb.If(kb.ULt(lid, c16), func() {
			k := kb.IAdd(k0, lid)
			mv := kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(mv, negInf)
			kb.If(kb.ULt(k, S), func() {
				kb.StoreLocal(mv, kb.CF0)
				kb.If(hasMask, func() {
					kb.StoreLocal(mv, kb.LoadF32(maskBuf, kb.IAdd(kb.IMul(b, S), k)))
				})
			})
			kb.StoreSharedF32(mTile, ptrMT, lid, kb.LoadLocal(kb.TF32, mv))
		})

		// 128 threads load 128 vec4 of K (1 load/thread) and 128 vec4 of V (1 load/thread).
		kLoc := kb.Shr(lid, kb.C3)
		v4Idx := kb.BitAnd(lid, kb.C7)
		kRow := kb.IAdd(k0, kLoc)
		inK := kb.ULt(kRow, S)

		kp0 := kb.DeclareLocal(kb.TU32)
		kp1 := kb.DeclareLocal(kb.TU32)
		kb.StoreLocal(kp0, kb.C0)
		kb.StoreLocal(kp1, kb.C0)
		vp0 := kb.DeclareLocal(kb.TU32)
		vp1 := kb.DeclareLocal(kb.TU32)
		kb.StoreLocal(vp0, kb.C0)
		kb.StoreLocal(vp1, kb.C0)
		kb.If(inK, func() {
			kv := kb.LoadVec4F32(kBufV4, kb.IAdd(kBHV4, kb.IAdd(kb.IMul(kRow, kCV4), v4Idx)))
			kb.StoreLocal(kp0, kb.PackHalf2x16(kb.Extract(kb.TF32, kv, 0), kb.Extract(kb.TF32, kv, 1)))
			kb.StoreLocal(kp1, kb.PackHalf2x16(kb.Extract(kb.TF32, kv, 2), kb.Extract(kb.TF32, kv, 3)))
			vv := kb.LoadVec4F32(vBufV4, kb.IAdd(vBHV4, kb.IAdd(kb.IMul(kRow, vCV4), v4Idx)))
			kb.StoreLocal(vp0, kb.PackHalf2x16(kb.Extract(kb.TF32, vv, 0), kb.Extract(kb.TF32, vv, 1)))
			kb.StoreLocal(vp1, kb.PackHalf2x16(kb.Extract(kb.TF32, vv, 2), kb.Extract(kb.TF32, vv, 3)))
		})
		kBr := kb.Shr(v4Idx, kb.C2)
		dPair0 := kb.Shl(kb.BitAnd(v4Idx, kb.C3), kb.C1)
		kOff := kb.IAdd(kb.IMul(kBr, c192), kb.IAdd(kb.IMul(kLoc, c12), dPair0))
		kb.StoreSharedU32(kLDS, ptrK, kOff, kb.LoadLocal(kb.TU32, kp0))
		kb.StoreSharedU32(kLDS, ptrK, kb.IAdd(kOff, kb.C1), kb.LoadLocal(kb.TU32, kp1))
		vOff := kb.IAdd(kb.IMul(kLoc, c20), kb.Shl(v4Idx, kb.C1))
		kb.StoreSharedU32(vLDS, ptrV, vOff, kb.LoadLocal(kb.TU32, vp0))
		kb.StoreSharedU32(vLDS, ptrV, kb.IAdd(vOff, kb.C1), kb.LoadLocal(kb.TU32, vp1))

		kb.WorkgroupBarrier()

		// S = Q * K^T.
		kMat := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, kMat, pk, cColMajor, c12, MemAccessNonPrivatePointer)
		sMat := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, sMat, qMat, kMat, cNullC)
		kb.M.Op(OpCooperativeMatrixStoreKHR, ps, sMat, cRowMajor, c16, MemAccessNonPrivatePointer)
		kb.SubgroupBarrier()

		// Online softmax.
		var sv [8]uint32
		lMax := negInf
		for j := uint32(0); j < 8; j++ {
			col := kb.IAdd(cHalf, kb.M.ConstantU32(kb.TU32, j))
			mv := kb.LoadSharedF32(mTile, ptrMT, col)
			val := kb.FAdd(kb.LoadSharedF32(sLDS, ptrS, kb.IAdd(sRowBase, col)), mv)
			sv[j] = val
			lMax = kb.FMax(lMax, val)
		}
		mTileVal := kb.FMax(lMax, kb.SubgroupShuffleXorF32(lMax, c16))
		mOld := kb.LoadSharedF32(rowM, ptrRM, rmIdx)
		mNew := kb.FMax(mOld, mTileVal)
		mNewNI := kb.FEq(mNew, negInf)
		mOldNI := kb.FEq(mOld, negInf)
		safeNew := kb.Select(kb.TF32, mNewNI, kb.CF0, mNew)
		alpha := kb.Select(kb.TF32, kb.LogOr(mOldNI, mNewNI), kb.CF0, kb.Exp(kb.FSub(mOld, safeNew)))

		var pv [8]uint32
		lSum := kb.CF0
		notNI := kb.LogNot(mNewNI)
		for j := uint32(0); j < 8; j++ {
			ev := kb.Select(kb.TF32, notNI, kb.Exp(kb.FSub(sv[j], safeNew)), kb.CF0)
			pv[j] = ev
			lSum = kb.FAdd(lSum, ev)
		}
		tileSum := kb.FAdd(lSum, kb.SubgroupShuffleXorF32(lSum, c16))
		lOld := kb.LoadSharedF32(rowL, ptrRL, rmIdx)
		lNew := kb.FMA(lOld, alpha, tileSum)

		kb.If(kb.IEq(kb.Shr(lane, kb.C4), kb.C0), func() {
			kb.StoreSharedF32(rowM, ptrRM, rmIdx, mNew)
			kb.StoreSharedF32(rowL, ptrRL, rmIdx, lNew)
		})

		for j := uint32(0); j < 4; j++ {
			kb.StoreSharedU32(stageU32, ptrStageU32, kb.IAdd(pRowBase, kb.M.ConstantU32(kb.TU32, j)), kb.PackHalf2x16(pv[j*2], pv[j*2+1]))
		}
		kb.SubgroupBarrier()

		// Rescale register-resident o0/o1 via sLDS bounce buffer (skip on first K-tile k0 == 0).
		rescaleOne := func(vO uint32) {
			oCur := kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, oCur, vO)
			kb.M.Op(OpCooperativeMatrixStoreKHR, ps, oCur, cRowMajor, c16, MemAccessNonPrivatePointer)
			kb.SubgroupBarrier()
			for j := uint32(0); j < 8; j++ {
				oi := kb.IAdd(sRowBase, kb.IAdd(cHalf, kb.M.ConstantU32(kb.TU32, j)))
				kb.StoreSharedF32(sLDS, ptrS, oi, kb.FMul(kb.LoadSharedF32(sLDS, ptrS, oi), alpha))
			}
			kb.SubgroupBarrier()
			oScaled := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatC, oScaled, ps, cRowMajor, c16, MemAccessNonPrivatePointer)
			kb.M.Op(OpStore, vO, oScaled)
		}
		kb.If(kb.INe(k0, kb.C0), func() {
			rescaleOne(vO0)
			rescaleOne(vO1)
		})

		// Accumulate o0/o1 += P * V in VGPRs.
		pMat := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, pMat, pp, cRowMajor, c12, MemAccessNonPrivatePointer)

		v0Mat := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, v0Mat, pv0, cRowMajor, c20, MemAccessNonPrivatePointer)
		o0Cur := kb.M.NewID()
		kb.M.Op(OpLoad, tMatC, o0Cur, vO0)
		o0New := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, o0New, pMat, v0Mat, o0Cur)
		kb.M.Op(OpStore, vO0, o0New)

		v1Mat := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, v1Mat, pv1, cRowMajor, c20, MemAccessNonPrivatePointer)
		o1Cur := kb.M.NewID()
		kb.M.Op(OpLoad, tMatC, o1Cur, vO1)
		o1New := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, o1New, pMat, v1Mat, o1Cur)
		kb.M.Op(OpStore, vO1, o1New)

		kb.WorkgroupBarrier()
	})

	// 3. Epilogue: reuse sLDS for O1/O2 differential combine, 16 columns per half-pass.
	// Each half-pass puts O[wave, 16, 16] into sLDS[wave*256..wave*256+255].
	// Wave 2*qt+0 processes rows 0..7, wave 2*qt+1 processes rows 8..15;
	// lane 0..15 reads d=0..15, lane 16..31 reads d=16..31 (one SubgroupFAdd per row!).
	inv32 := kb.M.ConstantF32(kb.TF32, 1.0/32.0)
	gammaVal := kb.LoadF32(gBuf, lane)
	betaVal := kb.LoadF32(bBuf, lane)
	dHalf := kb.Shr(lane, kb.C4) // 0 for d=0..15, 1 for d=16..31
	dLoc := kb.BitAnd(lane, c15)
	qtRowBase := kb.Shl(qt, kb.C4)
	qtRMBase := kb.Shl(qt, kb.C5)
	qtSBase := kb.Shl(qt, kb.M.ConstantU32(kb.TU32, 9)) // (qt*2) * 256
	rStart := kb.Shl(br, kb.C3)
	rEnd := kb.IAdd(rStart, kb.C8)

	// Store half 0 (d=0..15) into sLDS via o0, then read each lane's d=0..15 slice into register array?
	// Better: keep per-lane a0..a7 in local array via two loops!
	// Even cleaner: 8 rows, store o0 -> sLDS, barrier, compute a[0..7] for lane 0..15;
	// store o1 -> sLDS, barrier, compute a[0..7] for lane 16..31; then LayerNorm!
	var aReg [8]uint32
	for r := uint32(0); r < 8; r++ {
		aReg[r] = kb.DeclareLocal(kb.TF32)
	}
	storeAndReadHalf := func(vO uint32, activeHalf uint32) {
		oCur := kb.M.NewID()
		kb.M.Op(OpLoad, tMatC, oCur, vO)
		kb.M.Op(OpCooperativeMatrixStoreKHR, ps, oCur, cRowMajor, c16, MemAccessNonPrivatePointer)
		kb.WorkgroupBarrier()
		kb.If(kb.IEq(dHalf, activeHalf), func() {
			for r := uint32(0); r < 8; r++ {
				rLocIdx := kb.IAdd(rStart, kb.M.ConstantU32(kb.TU32, r))
				l1 := kb.LoadSharedF32(rowL, ptrRL, kb.IAdd(qtRMBase, rLocIdx))
				l2 := kb.LoadSharedF32(rowL, ptrRL, kb.IAdd(qtRMBase, kb.IAdd(c16, rLocIdx)))
				inv1 := kb.Select(kb.TF32, kb.FGt(l1, kb.CF0), kb.FDiv(kb.CF1, l1), kb.CF0)
				inv2 := kb.Select(kb.TF32, kb.FGt(l2, kb.CF0), kb.FDiv(kb.CF1, l2), kb.CF0)
				off1 := kb.IAdd(qtSBase, kb.IAdd(kb.Shl(rLocIdx, kb.C4), dLoc))
				off2 := kb.IAdd(c256, off1)
				val := kb.FSub(kb.FMul(kb.LoadSharedF32(sLDS, ptrS, off1), inv1),
					kb.FMul(lambda, kb.FMul(kb.LoadSharedF32(sLDS, ptrS, off2), inv2)))
				kb.StoreLocal(aReg[r], val)
			}
		})
		kb.WorkgroupBarrier()
	}
	storeAndReadHalf(vO0, kb.C0)
	storeAndReadHalf(vO1, kb.C1)

	for r := uint32(0); r < 8; r++ {
		rLocIdx := kb.IAdd(rStart, kb.M.ConstantU32(kb.TU32, r))
		qRow := kb.IAdd(q0, kb.IAdd(qtRowBase, rLocIdx))
		a := kb.LoadLocal(kb.TF32, aReg[r])
		mean := kb.FMul(kb.SubgroupFAdd(a), inv32)
		diff := kb.FSub(a, mean)
		varSum := kb.SubgroupFAdd(kb.FMul(diff, diff))
		invStd := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(varSum, inv32), eps)))
		kb.If(kb.ULt(qRow, S), func() {
			out := kb.FMA(kb.FMul(diff, invStd), gammaVal, betaVal)
			kb.StoreF32(oBuf, kb.IAdd(bhBase, kb.IAdd(kb.IMul(qRow, C), lane)), out)
		})
	}
	_ = rEnd
	return kb.EndMain()
}
