package spirv

import "math"

// BuildFlashDiffAttnCoopF16 builds an FP16 CoopMat online-softmax Flash Differential Attention
// + subln LayerNorm kernel for S <= 128, D_qk = 16, D_v = 32, arbitrary H and B.
// Uses Q_TILE = 32 (2 Wave32s, local_size_x = 64, 16 queries/wave) with 16x16x16 F16->F32 WMMA.
// Dispatch: gx = (S + 31) / 32, gy = H, gz = B, local_size_x = 64, reqSubgroupSize = 32.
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
	kb := NewKernelBuilder(64, types, offsets, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapFloat16)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	c16 := kb.C16
	c12 := kb.M.ConstantU32(kb.TU32, 12) // 16 F16 + 8 F16 pad = 12 u32
	c20 := kb.M.ConstantU32(kb.TU32, 20) // 32 F16 + 8 F16 pad = 20 u32
	c32 := kb.C32
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c31 := kb.M.ConstantU32(kb.TU32, 31)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)

	cUseA := kb.M.ConstantU32(kb.TU32, CoopUseMatrixA)
	cUseB := kb.M.ConstantU32(kb.TU32, CoopUseMatrixB)
	cUseC := kb.M.ConstantU32(kb.TU32, CoopUseAccumulator)
	cRowMajor := kb.M.ConstantU32(kb.TU32, CoopLayoutRowMajor)

	tMatA := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseA)
	tMatB := kb.M.TypeCoopMatrix(tF16, kb.CScopeSub, c16, c16, cUseB)
	tMatC := kb.M.TypeCoopMatrix(kb.TF32, kb.CScopeSub, c16, c16, cUseC)
	cNullC := kb.M.ConstantNull(tMatC)

	// LDS budget: ~17.3 KiB (fits 3 WGs/CU on gfx1201).
	q1LDS, ptrQ1 := kb.DeclareWorkgroupU32(2 * 16 * 12) // 1.5 KiB
	q2LDS, ptrQ2 := kb.DeclareWorkgroupU32(2 * 16 * 12) // 1.5 KiB
	k1LDS, ptrK1 := kb.DeclareWorkgroupU32(16 * 12)     // 0.75 KiB (transposed [d, k])
	k2LDS, ptrK2 := kb.DeclareWorkgroupU32(16 * 12)     // 0.75 KiB (transposed [d, k])
	vLDS, ptrV := kb.DeclareWorkgroupU32(16 * 20)       // 1.25 KiB ([k, d])
	p1LDS, ptrP1 := kb.DeclareWorkgroupU32(2 * 16 * 12) // 1.5 KiB
	p2LDS, ptrP2 := kb.DeclareWorkgroupU32(2 * 16 * 12) // 1.5 KiB
	sLDS, ptrS := kb.DeclareWorkgroupF32(2 * 16 * 16)   // 2.0 KiB
	o1LDS, ptrO1 := kb.DeclareWorkgroupF32(2 * 16 * 32) // 4.0 KiB
	o2LDS, ptrO2 := kb.DeclareWorkgroupF32(2 * 16 * 32) // 4.0 KiB
	mTile, ptrMT := kb.DeclareWorkgroupF32(16)          // 64 B
	rowM1, ptrM1 := kb.DeclareWorkgroupF32(2 * 16)      // 128 B
	rowL1, ptrL1 := kb.DeclareWorkgroupF32(2 * 16)      // 128 B
	rowM2, ptrM2 := kb.DeclareWorkgroupF32(2 * 16)      // 128 B
	rowL2, ptrL2 := kb.DeclareWorkgroupF32(2 * 16)      // 128 B

	kb.BeginMain(64)

	qBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	kBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	vBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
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
	wave := kb.Shr(lid, kb.C5)
	lane := kb.BitAnd(lid, c31)

	C := kb.Shl(H, kb.C5)
	qC := kb.Select(kb.TU32, kb.INe(qStridePC, kb.C0), qStridePC, C)
	kC := kb.Select(kb.TU32, kb.INe(kStridePC, kb.C0), kStridePC, C)
	vC := kb.Select(kb.TU32, kb.INe(vStridePC, kb.C0), vStridePC, C)
	hOff := kb.Shl(h, kb.C5)
	bhBase := kb.IAdd(kb.IMul(kb.IMul(b, S), C), hOff)
	qBHBase := kb.IAdd(kb.IMul(kb.IMul(b, S), qC), hOff)
	kBHBase := kb.IAdd(kb.IMul(kb.IMul(b, S), kC), hOff)
	vBHBase := kb.IAdd(kb.IMul(kb.IMul(b, S), vC), hOff)
	q0 := kb.Shl(wgX, kb.C5) // wgX * 32
	negInf := kb.M.ConstantF32(kb.TF32, float32(math.Inf(-1)))

	// 1. Load Q[q0..q0+31, 0..31] packed as F16 pairs into q1LDS/q2LDS (2*16*8 = 256 u32, 4/thread).
	loadQVal := func(qRow, d uint32) uint32 {
		v := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(v, kb.CF0)
		kb.If(kb.ULt(qRow, S), func() {
			gIdx := kb.IAdd(qBHBase, kb.IAdd(kb.IMul(qRow, qC), d))
			kb.StoreLocal(v, kb.FMul(kb.LoadF32(qBuf, gIdx), qScale))
		})
		return kb.LoadLocal(kb.TF32, v)
	}
	kb.ForU32(lid, c256, kb.M.ConstantU32(kb.TU32, 64), func(idx uint32) {
		rAll := kb.Shr(idx, kb.C3)     // 0..31
		dPair := kb.BitAnd(idx, kb.C7) // 0..7
		w := kb.Shr(rAll, kb.C4)
		r := kb.BitAnd(rAll, c15)
		d0 := kb.Shl(dPair, kb.C1)
		d1 := kb.IAdd(d0, kb.C1)
		qRow := kb.IAdd(q0, rAll)
		off := kb.IAdd(kb.IMul(kb.IAdd(kb.Shl(w, kb.C4), r), c12), dPair)
		kb.StoreSharedU32(q1LDS, ptrQ1, off, kb.PackHalf2x16(loadQVal(qRow, d0), loadQVal(qRow, d1)))
		kb.StoreSharedU32(q2LDS, ptrQ2, off, kb.PackHalf2x16(loadQVal(qRow, kb.IAdd(d0, c16)), loadQVal(qRow, kb.IAdd(d1, c16))))
	})

	// Init online softmax state and output accumulators in LDS.
	kb.If(kb.ULt(lid, c32), func() {
		kb.StoreSharedF32(rowM1, ptrM1, lid, negInf)
		kb.StoreSharedF32(rowL1, ptrL1, lid, kb.CF0)
		kb.StoreSharedF32(rowM2, ptrM2, lid, negInf)
		kb.StoreSharedF32(rowL2, ptrL2, lid, kb.CF0)
	})
	kb.ForU32(lid, kb.M.ConstantU32(kb.TU32, 1024), kb.M.ConstantU32(kb.TU32, 64), func(idx uint32) {
		kb.StoreSharedF32(o1LDS, ptrO1, idx, kb.CF0)
		kb.StoreSharedF32(o2LDS, ptrO2, idx, kb.CF0)
	})
	kb.WorkgroupBarrier()

	// Precompute per-wave LDS pointers for CoopMat loads/stores.
	qWaveOff := kb.IMul(wave, kb.M.ConstantU32(kb.TU32, 16*12))
	pWaveOff := qWaveOff
	sWaveOff := kb.Shl(wave, kb.M.ConstantU32(kb.TU32, 8)) // wave * 256
	oWaveOff := kb.Shl(wave, kb.M.ConstantU32(kb.TU32, 9)) // wave * 512

	acPtr := func(ptrT, arr, idx uint32) uint32 {
		id := kb.M.NewID()
		kb.M.Op(OpAccessChain, ptrT, id, arr, idx)
		return id
	}
	pq1 := acPtr(ptrQ1, q1LDS, qWaveOff)
	pq2 := acPtr(ptrQ2, q2LDS, qWaveOff)
	pk1 := acPtr(ptrK1, k1LDS, kb.C0)
	pk2 := acPtr(ptrK2, k2LDS, kb.C0)
	pv0 := acPtr(ptrV, vLDS, kb.C0)
	pv1 := acPtr(ptrV, vLDS, kb.C8) // +16 F16 = +8 u32
	pp1 := acPtr(ptrP1, p1LDS, pWaveOff)
	pp2 := acPtr(ptrP2, p2LDS, pWaveOff)
	ps := acPtr(ptrS, sLDS, sWaveOff)
	po1_0 := acPtr(ptrO1, o1LDS, oWaveOff)
	po1_1 := acPtr(ptrO1, o1LDS, kb.IAdd(oWaveOff, c16))
	po2_0 := acPtr(ptrO2, o2LDS, oWaveOff)
	po2_1 := acPtr(ptrO2, o2LDS, kb.IAdd(oWaveOff, c16))

	q1Mat := kb.M.NewID()
	kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, q1Mat, pq1, cRowMajor, c12, MemAccessNonPrivatePointer)
	q2Mat := kb.M.NewID()
	kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, q2Mat, pq2, cRowMajor, c12, MemAccessNonPrivatePointer)

	// Per-lane online softmax geometry: 2 lanes per row (r = lane & 15, col0 = (lane >> 4) * 8).
	rLoc := kb.BitAnd(lane, c15)
	cHalf := kb.Shl(kb.Shr(lane, kb.C4), kb.C3) // 0 or 8
	rmIdx := kb.IAdd(kb.Shl(wave, kb.C4), rLoc)

	// Helper: online softmax update for one 16x16 score matrix in sLDS[wave], writing F16 probs to pLDS
	// and rescaling oLDS[wave, 0..15, 0..31] by alpha.
	onlineSoftmaxAndRescale := func(pLDS, ptrP, rowM, ptrRM, rowL, ptrRL, oLDS, ptrO uint32) {
		var sv [8]uint32
		lMax := negInf
		sRowBase := kb.IAdd(sWaveOff, kb.Shl(rLoc, kb.C4))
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

		// Pack 8 F32 probs -> 4 u32 FP16 pairs into pLDS[wave, rLoc, col0..col0+7].
		pRowBase := kb.IAdd(pWaveOff, kb.IAdd(kb.IMul(rLoc, c12), kb.Shr(cHalf, kb.C1)))
		for j := uint32(0); j < 4; j++ {
			kb.StoreSharedU32(pLDS, ptrP, kb.IAdd(pRowBase, kb.M.ConstantU32(kb.TU32, j)), kb.PackHalf2x16(pv[j*2], pv[j*2+1]))
		}

		// Rescale running O[wave, rLoc, 0..31] in oLDS (16 floats per lane: cHalf*2 .. cHalf*2+15).
		oRowBase := kb.IAdd(oWaveOff, kb.Shl(rLoc, kb.C5))
		dStart := kb.Shl(cHalf, kb.C1) // 0 or 16
		for j := uint32(0); j < 16; j++ {
			oi := kb.IAdd(oRowBase, kb.IAdd(dStart, kb.M.ConstantU32(kb.TU32, j)))
			kb.StoreSharedF32(oLDS, ptrO, oi, kb.FMul(kb.LoadSharedF32(oLDS, ptrO, oi), alpha))
		}
	}

	// 2. Loop over K/V tiles of 16 keys.
	kb.ForU32DontUnroll(kb.C0, S, c16, func(k0 uint32) {
		// Load mask[k0..k0+15] (-inf for k >= S).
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

		// Load transposed K1/K2 [16, 16] F16 (128 u32 each, 2/thread) into k1LDS/k2LDS.
		loadKVal := func(kRow, d uint32) uint32 {
			v := kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(v, kb.CF0)
			kb.If(kb.ULt(kRow, S), func() {
				gIdx := kb.IAdd(kBHBase, kb.IAdd(kb.IMul(kRow, kC), d))
				kb.StoreLocal(v, kb.LoadF32(kBuf, gIdx))
			})
			return kb.LoadLocal(kb.TF32, v)
		}
		kb.ForU32(lid, kb.M.ConstantU32(kb.TU32, 128), kb.M.ConstantU32(kb.TU32, 64), func(idx uint32) {
			d := kb.Shr(idx, kb.C3)        // 0..15
			kPair := kb.BitAnd(idx, kb.C7) // 0..7
			kA := kb.IAdd(k0, kb.Shl(kPair, kb.C1))
			kB := kb.IAdd(kA, kb.C1)
			off := kb.IAdd(kb.IMul(d, c12), kPair)
			kb.StoreSharedU32(k1LDS, ptrK1, off, kb.PackHalf2x16(loadKVal(kA, d), loadKVal(kB, d)))
			kb.StoreSharedU32(k2LDS, ptrK2, off, kb.PackHalf2x16(loadKVal(kA, kb.IAdd(d, c16)), loadKVal(kB, kb.IAdd(d, c16))))
		})

		// Load V [16, 32] F16 (256 u32, 4/thread) into vLDS.
		loadVVal := func(kRow, d uint32) uint32 {
			v := kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(v, kb.CF0)
			kb.If(kb.ULt(kRow, S), func() {
				gIdx := kb.IAdd(vBHBase, kb.IAdd(kb.IMul(kRow, vC), d))
				kb.StoreLocal(v, kb.LoadF32(vBuf, gIdx))
			})
			return kb.LoadLocal(kb.TF32, v)
		}
		kb.ForU32(lid, c256, kb.M.ConstantU32(kb.TU32, 64), func(idx uint32) {
			kLoc := kb.Shr(idx, kb.C4) // 0..15
			dPair := kb.BitAnd(idx, c15)
			d0 := kb.Shl(dPair, kb.C1)
			d1 := kb.IAdd(d0, kb.C1)
			kRow := kb.IAdd(k0, kLoc)
			off := kb.IAdd(kb.IMul(kLoc, c20), dPair)
			kb.StoreSharedU32(vLDS, ptrV, off, kb.PackHalf2x16(loadVVal(kRow, d0), loadVVal(kRow, d1)))
		})

		kb.WorkgroupBarrier()

		// Load K1/K2/V CoopMat B matrices (hoisted to overlap LDS latency).
		k1Mat := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, k1Mat, pk1, cRowMajor, c12, MemAccessNonPrivatePointer)
		k2Mat := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, k2Mat, pk2, cRowMajor, c12, MemAccessNonPrivatePointer)
		v0Mat := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, v0Mat, pv0, cRowMajor, c20, MemAccessNonPrivatePointer)
		v1Mat := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, v1Mat, pv1, cRowMajor, c20, MemAccessNonPrivatePointer)

		// Branch 1: S1 = Q1 * K1^T -> online softmax -> rescale O1.
		s1Mat := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, s1Mat, q1Mat, k1Mat, cNullC)
		kb.M.Op(OpCooperativeMatrixStoreKHR, ps, s1Mat, cRowMajor, c16, MemAccessNonPrivatePointer)
		kb.SubgroupBarrier()
		onlineSoftmaxAndRescale(p1LDS, ptrP1, rowM1, ptrM1, rowL1, ptrL1, o1LDS, ptrO1)
		kb.SubgroupBarrier()

		// Accumulate O1 += P1 * V.
		p1Mat := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, p1Mat, pp1, cRowMajor, c12, MemAccessNonPrivatePointer)
		o1_0 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatC, o1_0, po1_0, cRowMajor, c32, MemAccessNonPrivatePointer)
		o1_0n := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, o1_0n, p1Mat, v0Mat, o1_0)
		kb.M.Op(OpCooperativeMatrixStoreKHR, po1_0, o1_0n, cRowMajor, c32, MemAccessNonPrivatePointer)
		o1_1 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatC, o1_1, po1_1, cRowMajor, c32, MemAccessNonPrivatePointer)
		o1_1n := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, o1_1n, p1Mat, v1Mat, o1_1)
		kb.M.Op(OpCooperativeMatrixStoreKHR, po1_1, o1_1n, cRowMajor, c32, MemAccessNonPrivatePointer)
		kb.SubgroupBarrier()

		// Branch 2: S2 = Q2 * K2^T -> online softmax -> rescale O2.
		s2Mat := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, s2Mat, q2Mat, k2Mat, cNullC)
		kb.M.Op(OpCooperativeMatrixStoreKHR, ps, s2Mat, cRowMajor, c16, MemAccessNonPrivatePointer)
		kb.SubgroupBarrier()
		onlineSoftmaxAndRescale(p2LDS, ptrP2, rowM2, ptrM2, rowL2, ptrL2, o2LDS, ptrO2)
		kb.SubgroupBarrier()

		// Accumulate O2 += P2 * V.
		p2Mat := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, p2Mat, pp2, cRowMajor, c12, MemAccessNonPrivatePointer)
		o2_0 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatC, o2_0, po2_0, cRowMajor, c32, MemAccessNonPrivatePointer)
		o2_0n := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, o2_0n, p2Mat, v0Mat, o2_0)
		kb.M.Op(OpCooperativeMatrixStoreKHR, po2_0, o2_0n, cRowMajor, c32, MemAccessNonPrivatePointer)
		o2_1 := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixLoadKHR, tMatC, o2_1, po2_1, cRowMajor, c32, MemAccessNonPrivatePointer)
		o2_1n := kb.M.NewID()
		kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, o2_1n, p2Mat, v1Mat, o2_1)
		kb.M.Op(OpCooperativeMatrixStoreKHR, po2_1, o2_1n, cRowMajor, c32, MemAccessNonPrivatePointer)

		kb.WorkgroupBarrier()
	})

	// 3. Final differential combine + Wave32 subln LayerNorm (16 rows per wave, 1 lane = 1 dim d).
	inv32 := kb.M.ConstantF32(kb.TF32, 1.0/32.0)
	gammaVal := kb.LoadF32(gBuf, lane)
	betaVal := kb.LoadF32(bBuf, lane)
	kb.ForU32DontUnroll(kb.C0, c16, kb.C1, func(r uint32) {
		qRow := kb.IAdd(q0, kb.IAdd(kb.Shl(wave, kb.C4), r))
		rm := kb.IAdd(kb.Shl(wave, kb.C4), r)
		l1 := kb.LoadSharedF32(rowL1, ptrL1, rm)
		l2 := kb.LoadSharedF32(rowL2, ptrL2, rm)
		inv1 := kb.Select(kb.TF32, kb.FGt(l1, kb.CF0), kb.FDiv(kb.CF1, l1), kb.CF0)
		inv2 := kb.Select(kb.TF32, kb.FGt(l2, kb.CF0), kb.FDiv(kb.CF1, l2), kb.CF0)
		oIdxL := kb.IAdd(oWaveOff, kb.IAdd(kb.Shl(r, kb.C5), lane))
		a := kb.FSub(kb.FMul(kb.LoadSharedF32(o1LDS, ptrO1, oIdxL), inv1),
			kb.FMul(lambda, kb.FMul(kb.LoadSharedF32(o2LDS, ptrO2, oIdxL), inv2)))
		mean := kb.FMul(kb.SubgroupFAdd(a), inv32)
		diff := kb.FSub(a, mean)
		varSum := kb.SubgroupFAdd(kb.FMul(diff, diff))
		invStd := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(varSum, inv32), eps)))
		kb.If(kb.ULt(qRow, S), func() {
			out := kb.FMA(kb.FMul(diff, invStd), gammaVal, betaVal)
			kb.StoreF32(oBuf, kb.IAdd(bhBase, kb.IAdd(kb.IMul(qRow, C), lane)), out)
		})
	})

	_ = c512
	return kb.EndMain()
}
