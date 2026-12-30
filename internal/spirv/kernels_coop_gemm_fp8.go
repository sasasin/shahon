package spirv

// CoopGEMMFP8PC is the push-constant layout for BuildCoopGEMMFP8xFP8_* (96 bytes).
// A: [B, M, KPad] FP8_E4M3 (KPad % 64 == 0, 16B aligned)
// B: [B, KPad, NPad] FP8_E4M3 (NPad % 16 == 0, 16B aligned)
// C: [B, M, N] FP32
// ScaleA: optional [B, M] FP32 per-row scale (0 = use 1.0 or ScaleScalar)
// ScaleB: optional [N] FP32 per-col scale (0 = use 1.0)
// StrideA/StrideB are in FP8 bytes (multiples of 16); StrideC is in FP32 elements.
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

// buildCoopGEMMFP8xFP8 generates a K_TILE=64 FP8_E4M3 CoopMat GEMM kernel (accumulating into FP32).
// tileMode: 0 = 64x64 (localX=128), 2 = 128x64 (localX=256), 3 = 64x128 (localX=256).
// 128x128 is intentionally omitted (VGPR=192, lower occupancy on gfx1201).
// When splitK is true, writes scaled FP32 partial outputs [B, SplitK, M, N] (StrideA encodes B when StrideB>0).
// When outF16Epi is true, applies scales, bias, activation, optional FP16 residual, and stores packed FP16 [B, M, NPad].
func buildCoopGEMMFP8xFP8(tileMode int, splitK, outF16Epi bool) []uint32 {
	var localX, tileMSize, tileNSize, subCount, hmCount, hnCount, smBStride, aLoads, bLoads uint32
	switch tileMode {
	case 2: // 128x64: 4x2 subgroups of 32x32, K_TILE=64
		localX = 256
		tileMSize = 128
		tileNSize = 64
		subCount = 8
		hmCount = 2
		hnCount = 2
		smBStride = 20 // 16 u32 (=64 fp8) + 4 u32 pad
		aLoads = 2     // 128 * 4 uvec4 / 256 = 2
		bLoads = 1     // 64 * 4 uvec4 / 256 = 1
	case 3: // 64x128: 2x4 subgroups of 32x32, K_TILE=64
		localX = 256
		tileMSize = 64
		tileNSize = 128
		subCount = 8
		hmCount = 2
		hnCount = 2
		smBStride = 36 // 32 u32 (=128 fp8) + 4 u32 pad
		aLoads = 1     // 64 * 4 uvec4 / 256 = 1
		bLoads = 2     // 64 * 8 uvec4 / 256 = 2
	default: // 0: 64x64: 2x2 subgroups of 32x32, K_TILE=64
		localX = 128
		tileMSize = 64
		tileNSize = 64
		subCount = 4
		hmCount = 2
		hnCount = 2
		smBStride = 20 // 16 u32 (=64 fp8) + 4 u32 pad
		aLoads = 2     // 64 * 4 uvec4 / 128 = 2
		bLoads = 2     // 64 * 4 uvec4 / 128 = 2
	}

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
	kb := NewKernelBuilder(localX, types, offsets, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Extension("SPV_KHR_cooperative_matrix")
	tFP8 := kb.enableFP8E4M3(true)

	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c16 := kb.C16
	c20 := kb.M.ConstantU32(kb.TU32, 20) // A stride in u32 (64 fp8 = 16 u32 + 4 pad)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	cTileM := kb.M.ConstantU32(kb.TU32, tileMSize)
	cTileN := kb.M.ConstantU32(kb.TU32, tileNSize)
	cSmBStride := kb.M.ConstantU32(kb.TU32, smBStride)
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

	smALen := tileMSize * 20
	smBLen := 64 * smBStride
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
	resU32Buf := kb.U64ToBuf(kb.PtrBufU32, resAddr)
	cU32Buf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
	scaleAAddr := kb.LoadPC(15, kb.TU64)
	hasScaleA := kb.u64NonZero(scaleAAddr)
	scaleABuf := kb.U64ToBuf(kb.PtrBufF32, scaleAAddr)
	scaleBAddr := kb.LoadPC(16, kb.TU64)
	hasScaleB := kb.u64NonZero(scaleBAddr)
	scaleBBuf := kb.U64ToBuf(kb.PtrBufF32, scaleBAddr)
	scaleScalar := kb.LoadPC(17, kb.TF32)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	var subM, subN, subMInWG, subNInWG uint32
	switch tileMode {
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

	tileM := kb.IMul(kb.WGIdY(), cTileM)
	tileN := kb.IMul(kb.WGIdX(), cTileN)
	var batch, baseAV4, baseBV4, baseC, sk uint32
	var skHasBatch uint32
	if splitK {
		// SplitK encodes optional batch count in upper 16 bits: SplitK = (B<<16) | sk (B=0 means 1).
		wgZ := kb.WGIdZ()
		skCount := kb.BitAnd(pcSplitK, kb.M.ConstantU32(kb.TU32, 0xFFFF))
		bRaw := kb.Shr(pcSplitK, kb.C16)
		skHasBatch = kb.INe(bRaw, kb.C0)
		bCnt := kb.Select(kb.TU32, skHasBatch, bRaw, kb.C1)
		sk = kb.UDiv(wgZ, bCnt)
		batch = kb.UMod(wgZ, bCnt)
		baseAV4 = kb.C0
		baseBV4 = kb.IMul(batch, kb.Shr(strideB, kb.C4)) // bytes / 16
		baseC = kb.IAdd(kb.IMul(batch, strideC), kb.IMul(sk, kb.IMul(M, N)))
		pcSplitK = skCount
	} else {
		batch = kb.WGIdZ()
		baseAV4 = kb.IMul(batch, kb.Shr(strideA, kb.C4)) // bytes / 16
		baseBV4 = kb.IMul(batch, kb.Shr(strideB, kb.C4)) // bytes / 16
		baseC = kb.IMul(batch, strideC)
	}

	kPadDiv16 := kb.Shr(KPad, kb.C4)
	nPadDiv16 := kb.Shr(NPad, kb.C4)
	mMax := kb.ISub(M, kb.C1)
	nV4Max := kb.ISub(nPadDiv16, kb.C1)
	tileNV4 := kb.Shr(tileN, kb.C4)

	// A tile: tileMSize x 64 FP8 = tileMSize * 4 uvec4.
	ldARow0 := kb.Shr(lid, kb.C2)
	ldAColV4 := kb.BitAnd(lid, kb.C3)
	ldAColU32 := kb.Shl(ldAColV4, kb.C2)
	var aRowBuf [2]uint32
	var smABase [2]uint32
	aStepRows := tileMSize / aLoads
	for r := uint32(0); r < aLoads; r++ {
		rLoc := kb.IAdd(ldARow0, kb.M.ConstantU32(kb.TU32, r*aStepRows))
		smABase[r] = kb.IAdd(kb.IMul(rLoc, c20), ldAColU32)
		safeM := kb.UMin(kb.IAdd(tileM, rLoc), mMax)
		offV4 := kb.IAdd(baseAV4, kb.IAdd(kb.IMul(safeM, kPadDiv16), ldAColV4))
		aRowBuf[r] = kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(aAddr, kb.IMulU64(kb.U32ToU64(offV4), c16U64)))
	}

	// B tile: 64 x tileNSize FP8 = 64 * (tileNSize/16) uvec4.
	var bShift, bMask, bStepRows uint32
	if tileNSize == 128 {
		bShift, bMask, bStepRows = kb.C3, 7, 32 // 8 uvec4/row -> 256/8 = 32 rows/step
	} else {
		bShift, bMask, bStepRows = kb.C2, 3, localX / 4 // 4 uvec4/row -> 32 (64x64) or 64 (128x64) rows/step
	}
	ldBRow0 := kb.Shr(lid, bShift)
	ldBColV4 := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, bMask))
	ldBColU32 := kb.Shl(ldBColV4, kb.C2)
	safeBNV4 := kb.UMin(kb.IAdd(tileNV4, ldBColV4), nV4Max)
	bBaseAddr := kb.IAddU64(bAddr, kb.IMulU64(kb.U32ToU64(kb.IAdd(baseBV4, safeBNV4)), c16U64))
	bColBuf := kb.U64ToBuf(kb.PtrBufVec4U32, bBaseAddr)
	var smBBase [2]uint32
	for r := uint32(0); r < bLoads; r++ {
		rLoc := kb.IAdd(ldBRow0, kb.M.ConstantU32(kb.TU32, r*bStepRows))
		smBBase[r] = kb.IAdd(smBOff, kb.IAdd(kb.IMul(rLoc, cSmBStride), ldBColU32))
	}
	bRow0OffV4 := kb.IMul(ldBRow0, nPadDiv16)
	bStepV4 := kb.IMul(kb.M.ConstantU32(kb.TU32, bStepRows), nPadDiv16)

	// Shared memory base pointers for 4 K-steps (64 / 16 = 4).
	ptrA := make([][4]uint32, hmCount)
	for hm := uint32(0); hm < hmCount; hm++ {
		mOff := kb.IMul(kb.IAdd(subMInWG, kb.M.ConstantU32(kb.TU32, hm*16)), c20)
		for ks := uint32(0); ks < 4; ks++ {
			ptrA[hm][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrS, ptrA[hm][ks], smem, kb.IAdd(mOff, kb.M.ConstantU32(kb.TU32, ks*4)))
		}
	}
	ptrB := make([][4]uint32, hnCount)
	for hn := uint32(0); hn < hnCount; hn++ {
		nColU32 := kb.IAdd(kb.Shr(subNInWG, kb.C2), kb.M.ConstantU32(kb.TU32, hn*4)) // 16 fp8 = 4 u32
		for ks := uint32(0); ks < 4; ks++ {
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
		for ks := uint32(0); ks < 4; ks++ {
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
		nBlocks := kb.Shr(KPad, kb.C6)
		bStart := kb.UDiv(kb.IMul(sk, nBlocks), pcSplitK)
		bEnd := kb.UDiv(kb.IMul(kb.IAdd(sk, kb.C1), nBlocks), pcSplitK)
		kStart = kb.Shl(bStart, kb.C6)
		kEnd = kb.Shl(bEnd, kb.C6)
	} else {
		kStart = kb.C0
		kEnd = KPad
	}

	kb.If(kb.ULt(kStart, kEnd), func() {
		// Prologue: load first K=64 tile.
		kStartV4 := kb.Shr(kStart, kb.C4)
		bBaseStart := kb.IAdd(kb.IMul(kStart, nPadDiv16), bRow0OffV4)
		for r := uint32(0); r < aLoads; r++ {
			kb.storeV4U32ToLDS(smem, ptrS, smABase[r], kb.LoadVec4U32(aRowBuf[r], kStartV4))
		}
		kb.storeV4U32ToLDS(smem, ptrS, smBBase[0], kb.LoadVec4U32(bColBuf, bBaseStart))
		if bLoads == 2 {
			kb.storeV4U32ToLDS(smem, ptrS, smBBase[1], kb.LoadVec4U32(bColBuf, kb.IAdd(bBaseStart, bStepV4)))
		}
		kb.WorkgroupBarrier()

		// VGPR double-buffered K=64 loop.
		kb.ForU32(kb.IAdd(kStart, c64), kEnd, c64, func(kNext uint32) {
			kNextV4 := kb.Shr(kNext, kb.C4)
			bBaseNext := kb.IAdd(kb.IMul(kNext, nPadDiv16), bRow0OffV4)
			pA0 := kb.LoadVec4U32(aRowBuf[0], kNextV4)
			var pA1 uint32
			if aLoads == 2 {
				pA1 = kb.LoadVec4U32(aRowBuf[1], kNextV4)
			}
			pB0 := kb.LoadVec4U32(bColBuf, bBaseNext)
			var pB1 uint32
			if bLoads == 2 {
				pB1 = kb.LoadVec4U32(bColBuf, kb.IAdd(bBaseNext, bStepV4))
			}
			emitWMMA()
			kb.WorkgroupBarrier()
			kb.storeV4U32ToLDS(smem, ptrS, smABase[0], pA0)
			if aLoads == 2 {
				kb.storeV4U32ToLDS(smem, ptrS, smABase[1], pA1)
			}
			kb.storeV4U32ToLDS(smem, ptrS, smBBase[0], pB0)
			if bLoads == 2 {
				kb.storeV4U32ToLDS(smem, ptrS, smBBase[1], pB1)
			}
			kb.WorkgroupBarrier()
		})
		emitWMMA()
	})
	kb.WorkgroupBarrier()

	// Epilogue aliasing smemC onto smem[0 .. subCount*256).
	subCBase := kb.IMul(subID, c256)
	ptrSubC := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrS, ptrSubC, smem, subCBase)

	for hm := uint32(0); hm < hmCount; hm++ {
		for hn := uint32(0); hn < hnCount; hn++ {
			ci := hm*hnCount + hn
			mat := kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, mat, vC[ci])
			kb.M.Op(OpCooperativeMatrixStoreKHR, ptrSubC, mat, cRowMajor, c16, MemAccessNonPrivatePointer)
			kb.SubgroupBarrier()

			if outF16Epi {
				nPadHalf := kb.Shr(NPad, kb.C1)
				baseCU32 := kb.IMul(batch, kb.Shr(strideC, kb.C1))
				if splitK {
					baseCU32 = kb.C0
				}
				kb.ForU32DontUnroll(kb.C0, kb.M.ConstantU32(kb.TU32, 4), kb.C1, func(e uint32) {
					pairIdx := kb.IAdd(kb.Shl(e, kb.C5), lane)
					lr := kb.Shr(pairIdx, kb.C3)                // 0..15
					lcPair := kb.BitAnd(pairIdx, kb.M.ConstantU32(kb.TU32, 7)) // 0..7
					lc0 := kb.Shl(lcPair, kb.C1)                // 0,2,...,14
					mGlob := kb.IAdd(tileM, kb.IAdd(subMInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), lr)))
					nGlob0 := kb.IAdd(tileN, kb.IAdd(subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), lc0)))
					nGlob1 := kb.IAdd(nGlob0, kb.C1)
					kb.If(kb.LogAnd(kb.ULt(mGlob, M), kb.ULt(nGlob0, NPad)), func() {
						ldsIdx := kb.IAdd(subCBase, kb.Shl(pairIdx, kb.C1))
						a0 := kb.U32BitsToF32(kb.LoadSharedU32(smem, ptrS, ldsIdx))
						a1 := kb.U32BitsToF32(kb.LoadSharedU32(smem, ptrS, kb.IAdd(ldsIdx, kb.C1)))
						sA := kb.DeclareLocal(kb.TF32)
						kb.StoreLocal(sA, scaleScalar)
						kb.If(hasScaleA, func() {
							aScIdx := kb.Select(kb.TU32, kb.INe(strideA, kb.C0), kb.IAdd(kb.IMul(batch, M), mGlob), mGlob)
							kb.StoreLocal(sA, kb.LoadF32(scaleABuf, aScIdx))
						})
						s0 := kb.DeclareLocal(kb.TF32)
						s1 := kb.DeclareLocal(kb.TF32)
						kb.StoreLocal(s0, kb.LoadLocal(kb.TF32, sA))
						kb.StoreLocal(s1, kb.LoadLocal(kb.TF32, sA))
						kb.If(hasScaleB, func() {
							bBaseSc := kb.Select(kb.TU32, kb.INe(strideB, kb.C0), kb.IMul(batch, N), kb.C0)
							kb.If(kb.ULt(nGlob0, N), func() {
								kb.StoreLocal(s0, kb.FMul(kb.LoadLocal(kb.TF32, s0), kb.LoadF32(scaleBBuf, kb.IAdd(bBaseSc, nGlob0))))
							})
							kb.If(kb.ULt(nGlob1, N), func() {
								kb.StoreLocal(s1, kb.FMul(kb.LoadLocal(kb.TF32, s1), kb.LoadF32(scaleBBuf, kb.IAdd(bBaseSc, nGlob1))))
							})
						})
						acc0 := kb.DeclareLocal(kb.TF32)
						acc1 := kb.DeclareLocal(kb.TF32)
						kb.StoreLocal(acc0, kb.FMul(a0, kb.LoadLocal(kb.TF32, s0)))
						kb.StoreLocal(acc1, kb.FMul(a1, kb.LoadLocal(kb.TF32, s1)))
						kb.If(kb.IEq(biasMode, kb.C1), func() {
							bv := kb.LoadF32(biasBuf, mGlob)
							kb.StoreLocal(acc0, kb.FAdd(kb.LoadLocal(kb.TF32, acc0), bv))
							kb.StoreLocal(acc1, kb.FAdd(kb.LoadLocal(kb.TF32, acc1), bv))
						})
						kb.If(kb.IEq(biasMode, kb.C2), func() {
							kb.If(kb.ULt(nGlob0, N), func() {
								kb.StoreLocal(acc0, kb.FAdd(kb.LoadLocal(kb.TF32, acc0), kb.LoadF32(biasBuf, nGlob0)))
							})
							kb.If(kb.ULt(nGlob1, N), func() {
								kb.StoreLocal(acc1, kb.FAdd(kb.LoadLocal(kb.TF32, acc1), kb.LoadF32(biasBuf, nGlob1)))
							})
						})
						o0 := kb.DeclareLocal(kb.TF32)
						o1 := kb.DeclareLocal(kb.TF32)
						kb.StoreLocal(o0, kb.applyActivation(kb.LoadLocal(kb.TF32, acc0), actMode))
						kb.StoreLocal(o1, kb.applyActivation(kb.LoadLocal(kb.TF32, acc1), actMode))
						dstIdx := kb.IAdd(baseCU32, kb.IAdd(kb.IMul(mGlob, nPadHalf), kb.Shr(nGlob0, kb.C1)))
						kb.If(hasRes, func() {
							r0, r1 := kb.unpackHalf2(kb.LoadU32(resU32Buf, dstIdx))
							kb.StoreLocal(o0, kb.FAdd(kb.LoadLocal(kb.TF32, o0), r0))
							kb.StoreLocal(o1, kb.FAdd(kb.LoadLocal(kb.TF32, o1), r1))
						})
						v0 := kb.Select(kb.TF32, kb.ULt(nGlob0, N), kb.LoadLocal(kb.TF32, o0), kb.CF0)
						v1 := kb.Select(kb.TF32, kb.ULt(nGlob1, N), kb.LoadLocal(kb.TF32, o1), kb.CF0)
						kb.StoreU32(cU32Buf, dstIdx, kb.PackHalf2x16(v0, v1))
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
						acc := kb.DeclareLocal(kb.TF32)
						kb.StoreLocal(acc, kb.U32BitsToF32(kb.LoadSharedU32(smem, ptrS, kb.IAdd(subCBase, idx256))))
						sVal := kb.DeclareLocal(kb.TF32)
						kb.StoreLocal(sVal, scaleScalar)
						kb.If(hasScaleA, func() {
							aScIdx := mGlob
							if !splitK {
								aScIdx = kb.Select(kb.TU32, kb.INe(strideA, kb.C0), kb.IAdd(kb.IMul(batch, M), mGlob), mGlob)
							}
							kb.StoreLocal(sVal, kb.LoadF32(scaleABuf, aScIdx))
						})
						kb.If(hasScaleB, func() {
							var bScIdx uint32
							if splitK {
								bScIdx = kb.Select(kb.TU32, skHasBatch, kb.IAdd(kb.IMul(batch, N), nGlob), nGlob)
							} else {
								bScIdx = kb.Select(kb.TU32, kb.INe(strideB, kb.C0), kb.IAdd(kb.IMul(batch, N), nGlob), nGlob)
							}
							kb.StoreLocal(sVal, kb.FMul(kb.LoadLocal(kb.TF32, sVal), kb.LoadF32(scaleBBuf, bScIdx)))
						})
						kb.StoreLocal(acc, kb.FMul(kb.LoadLocal(kb.TF32, acc), kb.LoadLocal(kb.TF32, sVal)))
						cIdx := kb.IAdd(baseC, kb.IAdd(kb.IMul(mGlob, N), nGlob))
						if splitK {
							kb.StoreF32(cBuf, cIdx, kb.LoadLocal(kb.TF32, acc))
						} else {
							kb.If(kb.IEq(biasMode, kb.C1), func() {
								kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(biasBuf, mGlob)))
							})
							kb.If(kb.IEq(biasMode, kb.C2), func() {
								kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(biasBuf, nGlob)))
							})
							outV := kb.DeclareLocal(kb.TF32)
							kb.StoreLocal(outV, kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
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

// BuildCoopGEMMFP8xFP8_64x64_OutF16Epi writes packed FP16 [B, M, NPad] with scales, bias, activation, and optional FP16 residual.
func BuildCoopGEMMFP8xFP8_64x64_OutF16Epi() []uint32 {
	return buildCoopGEMMFP8xFP8(0, false, true)
}

// BuildCoopGEMMFP8xFP8_128x64_OutF16Epi writes packed FP16 [B, M, NPad] with scales, bias, activation, and optional FP16 residual.
func BuildCoopGEMMFP8xFP8_128x64_OutF16Epi() []uint32 {
	return buildCoopGEMMFP8xFP8(2, false, true)
}

// BuildCoopGEMMFP8xFP8_64x128_OutF16Epi writes packed FP16 [B, M, NPad] with scales, bias, activation, and optional FP16 residual.
func BuildCoopGEMMFP8xFP8_64x128_OutF16Epi() []uint32 {
	return buildCoopGEMMFP8xFP8(3, false, true)
}

// BuildCoopGEMMFP8xFP8SplitK_64x64 writes scaled FP32 partial outputs [B, SplitK, M, N].
func BuildCoopGEMMFP8xFP8SplitK_64x64() []uint32 {
	return buildCoopGEMMFP8xFP8(0, true, false)
}
