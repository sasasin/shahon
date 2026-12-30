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

// buildImplicitConv3x3F16 builds an implicit 3x3 FP16 CoopMat Conv kernel reading FP32 or FP16 X directly.
// tileMode: 0 = 64x64 (localX=128), 1 = 128x128 (localX=256), 2 = 64x128 (localX=256), 3 = 96x128 (localX=256), 4 = 32x128 (localX=128).
func buildImplicitConv3x3F16(tileMode int, splitK, inF16, outF16 bool) []uint32 {
	var localX, tileMSize, tileNSize, subCount, hmCount, hnCount, smBStride, aLoads uint32
	var pairMask, pairShift uint32
	bSteps := uint32(8)
	bRowStep := uint32(4)
	switch tileMode {
	case 4: // 32x128: 1x4 subgroups of 32x32, localX=128, zero wasted M-lanes for Cout<=32
		localX = 128
		tileMSize = 32
		tileNSize = 128
		subCount = 4
		hmCount = 2
		hnCount = 2
		smBStride = 68 // 64 u32 (=128 fp16) + 4 u32 pad
		aLoads = 1     // 32 rows x 4 uvec4 = 128 threads x 1 load
		pairMask = 63
		pairShift = 6
		bSteps = 16
		bRowStep = 2
	case 1: // 128x128
		localX = 256
		tileMSize = 128
		tileNSize = 128
		subCount = 8
		hmCount = 4
		hnCount = 2
		smBStride = 68 // 64 u32 (=128 fp16) + 4 u32 pad
		aLoads = 2
		pairMask = 63
		pairShift = 6
	case 2: // 64x128
		localX = 256
		tileMSize = 64
		tileNSize = 128
		subCount = 8
		hmCount = 2
		hnCount = 2
		smBStride = 68 // 64 u32 (=128 fp16) + 4 u32 pad
		aLoads = 1     // 64 rows x 4 uvec4 = 256 threads x 1 load
		pairMask = 63
		pairShift = 6
	case 3: // 96x128
		localX = 256
		tileMSize = 96
		tileNSize = 128
		subCount = 8
		hmCount = 3
		hnCount = 2
		smBStride = 68 // 64 u32 (=128 fp16) + 4 u32 pad
		aLoads = 2     // load 0: all 256 threads (rows 0..63), load 1: waves 0..3 (rows 64..95)
		pairMask = 63
		pairShift = 6
	default: // 0: 64x64
		localX = 128
		tileMSize = 64
		tileNSize = 64
		subCount = 4
		hmCount = 2
		hnCount = 2
		smBStride = 36 // 32 u32 (=64 fp16) + 4 u32 pad
		aLoads = 2
		pairMask = 31
		pairShift = 5
	}

	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80}
	kb := NewKernelBuilder(localX, types, offsets, true)
	kb.M.Capability(CapCooperativeMatrixKHR)
	kb.M.Capability(CapFloat16)
	kb.M.Extension("SPV_KHR_cooperative_matrix")

	tF16 := kb.M.TypeFloat(16)
	c8 := kb.M.ConstantU32(kb.TU32, 8)
	c9 := kb.M.ConstantU32(kb.TU32, 9)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c16 := kb.C16
	c20 := kb.M.ConstantU32(kb.TU32, 20) // A LDS stride in u32 (32 fp16 + 8 fp16 pad)
	c32 := kb.C32
	cTileM := kb.M.ConstantU32(kb.TU32, tileMSize)
	cTileN := kb.M.ConstantU32(kb.TU32, tileNSize)
	cSmBStride := kb.M.ConstantU32(kb.TU32, smBStride)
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

	smALen := tileMSize * 20
	smBLen := 32 * smBStride
	smemA, ptrSA := kb.DeclareWorkgroupU32(max(smALen+smBLen, subCount*256))
	smemB, ptrSB := smemA, ptrSA
	smBOff := kb.M.ConstantU32(kb.TU32, smALen)

	kb.BeginMain(localX)

	numAcc := hmCount * hnCount
	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	vC := make([]uint32, numAcc)
	for i := range vC {
		vC[i] = kb.DeclareFunctionVar(tPtrFnMatC)
		kb.M.Op(OpStore, vC[i], cNullC)
	}

	wAddr := kb.LoadPC(0, kb.TU64)
	xAddr := kb.LoadPC(1, kb.TU64)
	xBuf := kb.U64ToBuf(kb.PtrBufF32, xAddr)
	xBufU16 := kb.U64ToBuf(kb.PtrBufU16, xAddr)
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yAddr := kb.LoadPC(3, kb.TU64)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)
	yBufU32 := kb.U64ToBuf(kb.PtrBufU32, yAddr)
	Cout := kb.LoadPC(4, kb.TU32)
	Cin := kb.LoadPC(5, kb.TU32)
	CinPad := kb.LoadPC(6, kb.TU32)
	iH := kb.LoadPC(7, kb.TU32)
	iW := kb.LoadPC(8, kb.TU32)
	oH := kb.LoadPC(9, kb.TU32)
	oW := kb.LoadPC(10, kb.TU32)
	stride := kb.LoadPC(11, kb.TU32)
	pad := kb.LoadPC(12, kb.TU32)
	hasBias := kb.LoadPC(13, kb.TU32)
	actMode := kb.LoadPC(14, kb.TU32)
	pcSplitK := kb.LoadPC(15, kb.TU32)
	resAddr := kb.LoadPC(16, kb.TU64)
	hasRes := kb.u64NonZero(resAddr)
	resBuf := kb.U64ToBuf(kb.PtrBufF32, resAddr)
	resBufU32 := kb.U64ToBuf(kb.PtrBufU32, resAddr)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	var subM, subN, subMInWG, subNInWG uint32
	switch tileMode {
	case 4: // 32x128: 1x4 subgroups of 32x32
		subM = kb.C0
		subN = subID
		subMInWG = kb.C0
		subNInWG = kb.Shl(subN, kb.C5)
	case 1: // 128x128: 2x4 subgroups of 64x32
		subM = kb.Shr(subID, kb.C2)
		subN = kb.BitAnd(subID, kb.C3)
		subMInWG = kb.Shl(subM, kb.C6)
		subNInWG = kb.Shl(subN, kb.C5)
	case 2: // 64x128: 2x4 subgroups of 32x32
		subM = kb.Shr(subID, kb.C2)
		subN = kb.BitAnd(subID, kb.C3)
		subMInWG = kb.Shl(subM, kb.C5)
		subNInWG = kb.Shl(subN, kb.C5)
	case 3: // 96x128: 2x4 subgroups of 48x32
		subM = kb.Shr(subID, kb.C2)
		subN = kb.BitAnd(subID, kb.C3)
		subMInWG = kb.IMul(subM, kb.M.ConstantU32(kb.TU32, 48))
		subNInWG = kb.Shl(subN, kb.C5)
	default: // 64x64: 2x2 subgroups of 32x32
		subM = kb.Shr(subID, kb.C1)
		subN = kb.BitAnd(subID, kb.C1)
		subMInWG = kb.Shl(subM, kb.C5)
		subNInWG = kb.Shl(subN, kb.C5)
	}

	tileM := kb.IMul(kb.WGIdY(), cTileM)
	tileN := kb.IMul(kb.WGIdX(), cTileN)
	oHW := kb.IMul(oH, oW)
	iHW := kb.IMul(iH, iW)
	iHS := kb.S32ToS32(iH)
	iWS := kb.S32ToS32(iW)
	padS := kb.S32ToS32(pad)
	cinMax := kb.ISub(Cin, kb.C1)
	coutMax := kb.ISub(Cout, kb.C1)

	// Precompute 128-bit LoadVec4U32 row pointers for W[Cout, 9, CinPad].
	cinPadDiv8 := kb.Shr(CinPad, kb.C3)
	wRowStrideV4 := kb.IMul(c9, cinPadDiv8)
	ldARow0 := kb.Shr(lid, kb.C2)
	ldAColV4 := kb.BitAnd(lid, kb.C3)
	ldAColU32 := kb.Shl(ldAColV4, kb.C2)
	var aRowBuf [2]uint32
	var smABase [2]uint32
	var hasA1, vPA1 uint32
	if tileMode == 3 {
		// 96 rows x 4 uvec4 = 384 uvec4 across 256 threads:
		// load 0 covers rows 0..63 unconditionally; load 1 covers rows 64..95 on waves 0..3 only.
		c64 := kb.M.ConstantU32(kb.TU32, 64)
		c95 := kb.M.ConstantU32(kb.TU32, 95)
		c128 := kb.M.ConstantU32(kb.TU32, 128)
		hasA1 = kb.ULt(lid, c128)
		tPtrFnVec4U32 := kb.M.TypePointer(StorageFunction, kb.TVec4U32)
		vPA1 = kb.DeclareFunctionVar(tPtrFnVec4U32)
		for r := uint32(0); r < 2; r++ {
			rLoc := ldARow0
			if r == 1 {
				rLoc = kb.UMin(kb.IAdd(ldARow0, c64), c95)
			}
			smABase[r] = kb.IAdd(kb.IMul(rLoc, c20), ldAColU32)
			safeM := kb.UMin(kb.IAdd(tileM, rLoc), coutMax)
			offV4 := kb.IAdd(kb.IMul(safeM, wRowStrideV4), ldAColV4)
			aRowBuf[r] = kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(offV4), c16U64)))
		}
	} else {
		aStepRows := tileMSize / aLoads
		for r := uint32(0); r < aLoads; r++ {
			rLoc := kb.IAdd(ldARow0, kb.M.ConstantU32(kb.TU32, r*aStepRows))
			smABase[r] = kb.IAdd(kb.IMul(rLoc, c20), ldAColU32)
			safeM := kb.UMin(kb.IAdd(tileM, rLoc), coutMax)
			offV4 := kb.IAdd(kb.IMul(safeM, wRowStrideV4), ldAColV4)
			aRowBuf[r] = kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(offV4), c16U64)))
		}
	}

	// Precompute spatial output coordinates for B-tile loader (2 FP16 columns per thread).
	tPair := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, pairMask))
	tRow := kb.Shr(lid, kb.M.ConstantU32(kb.TU32, pairShift))
	n0 := kb.IAdd(tileN, kb.Shl(tPair, kb.C1))
	n1 := kb.IAdd(n0, kb.C1)
	inN0 := kb.ULt(n0, oHW)
	inN1 := kb.ULt(n1, oHW)
	safeN0 := kb.Select(kb.TU32, inN0, n0, kb.C0)
	safeN1 := kb.Select(kb.TU32, inN1, n1, kb.C0)
	oh0 := kb.UDiv(safeN0, oW)
	ow0 := kb.UMod(safeN0, oW)
	oh1 := kb.UDiv(safeN1, oW)
	ow1 := kb.UMod(safeN1, oW)
	baseIH0 := kb.SSub(kb.S32ToS32(kb.IMul(oh0, stride)), padS)
	baseIW0 := kb.SSub(kb.S32ToS32(kb.IMul(ow0, stride)), padS)
	baseIH1 := kb.SSub(kb.S32ToS32(kb.IMul(oh1, stride)), padS)
	baseIW1 := kb.SSub(kb.S32ToS32(kb.IMul(ow1, stride)), padS)

	// Shared memory base pointers for CoopMat loads.
	ptrA := make([][2]uint32, hmCount)
	for hm := uint32(0); hm < hmCount; hm++ {
		mOff := kb.IMul(kb.IAdd(subMInWG, kb.M.ConstantU32(kb.TU32, hm*16)), c20)
		for ks := uint32(0); ks < 2; ks++ {
			ptrA[hm][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSA, ptrA[hm][ks], smemA, kb.IAdd(mOff, kb.M.ConstantU32(kb.TU32, ks*8)))
		}
	}
	ptrB := make([][2]uint32, hnCount)
	for hn := uint32(0); hn < hnCount; hn++ {
		nColU32 := kb.IAdd(kb.Shr(subNInWG, kb.C1), kb.M.ConstantU32(kb.TU32, hn*8))
		for ks := uint32(0); ks < 2; ks++ {
			ptrB[hn][ks] = kb.M.NewID()
			kb.M.Op(OpAccessChain, ptrSB, ptrB[hn][ks], smemB, kb.IAdd(smBOff, kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, ks*16), cSmBStride), nColU32)))
		}
	}

	emitWMMA := func() {
		cReg := make([]uint32, numAcc)
		for i := range cReg {
			cReg[i] = kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, cReg[i], vC[i])
		}
		for ks := uint32(0); ks < 2; ks++ {
			a := make([]uint32, hmCount)
			for hm := uint32(0); hm < hmCount; hm++ {
				a[hm] = kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixLoadKHR, tMatA, a[hm], ptrA[hm][ks], cRowMajor, c20, MemAccessNonPrivatePointer)
			}
			b0 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b0, ptrB[0][ks], cRowMajor, cSmBStride, MemAccessNonPrivatePointer)
			b1 := kb.M.NewID()
			kb.M.Op(OpCooperativeMatrixLoadKHR, tMatB, b1, ptrB[1][ks], cRowMajor, cSmBStride, MemAccessNonPrivatePointer)
			for hm := uint32(0); hm < hmCount; hm++ {
				n0 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n0, a[hm], b0, cReg[hm*2])
				n1 := kb.M.NewID()
				kb.M.Op(OpCooperativeMatrixMulAddKHR, tMatC, n1, a[hm], b1, cReg[hm*2+1])
				cReg[hm*2], cReg[hm*2+1] = n0, n1
			}
		}
		for i := range cReg {
			kb.M.Op(OpStore, vC[i], cReg[i])
		}
	}

	smBBase0 := kb.IAdd(smBOff, kb.IAdd(kb.IMul(tRow, cSmBStride), tPair))

	var icStart, icEnd, sk uint32
	if splitK {
		sk = kb.WGIdZ()
		nBlocks := kb.Shr(CinPad, kb.C5)
		bStart := kb.UDiv(kb.IMul(sk, nBlocks), pcSplitK)
		bEnd := kb.UDiv(kb.IMul(kb.IAdd(sk, kb.C1), nBlocks), pcSplitK)
		icStart = kb.Shl(bStart, kb.C5)
		icEnd = kb.Shl(bEnd, kb.C5)
	} else {
		icStart = kb.C0
		icEnd = CinPad
	}

	storeB := func(pB []uint32) {
		for s := uint32(0); s < bSteps; s++ {
			kb.StoreSharedU32(smemB, ptrSB, kb.IAdd(smBBase0, kb.M.ConstantU32(kb.TU32, s*bRowStep*smBStride)), pB[s])
		}
	}

	kb.If(kb.ULt(icStart, icEnd), func() {
		kb.ForU32(kb.C0, c9, kb.C1, func(kIdx uint32) {
			khS := kb.S32ToS32(kb.UDiv(kIdx, kb.C3))
			kwS := kb.S32ToS32(kb.UMod(kIdx, kb.C3))
			ih0S := kb.SAdd(baseIH0, khS)
			iw0S := kb.SAdd(baseIW0, kwS)
			ih1S := kb.SAdd(baseIH1, khS)
			iw1S := kb.SAdd(baseIW1, kwS)
			valid0 := kb.LogAnd(inN0, kb.LogAnd(
				kb.LogAnd(kb.SGe(ih0S, c0s), kb.SLt(ih0S, iHS)),
				kb.LogAnd(kb.SGe(iw0S, c0s), kb.SLt(iw0S, iWS)),
			))
			valid1 := kb.LogAnd(inN1, kb.LogAnd(
				kb.LogAnd(kb.SGe(ih1S, c0s), kb.SLt(ih1S, iHS)),
				kb.LogAnd(kb.SGe(iw1S, c0s), kb.SLt(iw1S, iWS)),
			))
			pix0 := kb.IAdd(kb.IMul(kb.S32ToU32(ih0S), iW), kb.S32ToU32(iw0S))
			pix1 := kb.IAdd(kb.IMul(kb.S32ToU32(ih1S), iW), kb.S32ToU32(iw1S))
			safePix0 := kb.Select(kb.TU32, valid0, pix0, kb.C0)
			safePix1 := kb.Select(kb.TU32, valid1, pix1, kb.C0)
			kOff := kb.IMul(kIdx, CinPad)

			prefetchBTap := func(icVal uint32) []uint32 {
				packed := make([]uint32, bSteps)
				for s := uint32(0); s < bSteps; s++ {
					rLoc := kb.IAdd(kb.M.ConstantU32(kb.TU32, s*bRowStep), tRow)
					icCur := kb.IAdd(icVal, rLoc)
					inC := kb.ULt(icCur, Cin)
					safeIC := kb.UMin(icCur, cinMax)
					cBase := kb.IMul(safeIC, iHW)
					var xv0, xv1 uint32
					if inF16 {
						xv0 = kb.UnpackFP16Low(kb.LoadU16AsU32(xBufU16, kb.IAdd(cBase, safePix0)))
						xv1 = kb.UnpackFP16Low(kb.LoadU16AsU32(xBufU16, kb.IAdd(cBase, safePix1)))
					} else {
						xv0 = kb.LoadF32(xBuf, kb.IAdd(cBase, safePix0))
						xv1 = kb.LoadF32(xBuf, kb.IAdd(cBase, safePix1))
					}
					v0 := kb.Select(kb.TF32, kb.LogAnd(valid0, inC), xv0, kb.CF0)
					v1 := kb.Select(kb.TF32, kb.LogAnd(valid1, inC), xv1, kb.CF0)
					packed[s] = kb.PackHalf2x16(v0, v1)
				}
				return packed
			}

			// Prologue: load first K=32 tile into LDS.
			wOffStart := kb.Shr(kb.IAdd(kOff, icStart), kb.C3)
			var pAInit [2]uint32
			pAInit[0] = kb.LoadVec4U32(aRowBuf[0], wOffStart)
			if tileMode == 3 {
				kb.If(hasA1, func() {
					kb.M.Op(OpStore, vPA1, kb.LoadVec4U32(aRowBuf[1], wOffStart))
				})
			} else if aLoads == 2 {
				pAInit[1] = kb.LoadVec4U32(aRowBuf[1], wOffStart)
			}
			pBInit := prefetchBTap(icStart)
			kb.storeV4U32ToLDS(smemA, ptrSA, smABase[0], pAInit[0])
			if tileMode == 3 {
				kb.If(hasA1, func() {
					v := kb.M.NewID()
					kb.M.Op(OpLoad, kb.TVec4U32, v, vPA1)
					kb.storeV4U32ToLDS(smemA, ptrSA, smABase[1], v)
				})
			} else if aLoads == 2 {
				kb.storeV4U32ToLDS(smemA, ptrSA, smABase[1], pAInit[1])
			}
			storeB(pBInit)
			kb.WorkgroupBarrier()

			// VGPR double-buffered loop: prefetch next K=32 tile overlapped with WMMAs.
			kb.ForU32(kb.IAdd(icStart, c32), icEnd, c32, func(icNext uint32) {
				wOffNext := kb.Shr(kb.IAdd(kOff, icNext), kb.C3)
				var pA [2]uint32
				pA[0] = kb.LoadVec4U32(aRowBuf[0], wOffNext)
				if tileMode == 3 {
					kb.If(hasA1, func() {
						kb.M.Op(OpStore, vPA1, kb.LoadVec4U32(aRowBuf[1], wOffNext))
					})
				} else if aLoads == 2 {
					pA[1] = kb.LoadVec4U32(aRowBuf[1], wOffNext)
				}
				pB := prefetchBTap(icNext)
				emitWMMA()
				kb.WorkgroupBarrier()
				kb.storeV4U32ToLDS(smemA, ptrSA, smABase[0], pA[0])
				if tileMode == 3 {
					kb.If(hasA1, func() {
						v := kb.M.NewID()
						kb.M.Op(OpLoad, kb.TVec4U32, v, vPA1)
						kb.storeV4U32ToLDS(smemA, ptrSA, smABase[1], v)
					})
				} else if aLoads == 2 {
					kb.storeV4U32ToLDS(smemA, ptrSA, smABase[1], pA[1])
				}
				storeB(pB)
				kb.WorkgroupBarrier()
			})

			// Final tile WMMA + barrier before next kIdx prologue or aliased epilogue overwrites LDS.
			emitWMMA()
			kb.WorkgroupBarrier()
		})
	})

	// Epilogue aliasing smemC onto smemA via per-subgroup slice with DontUnroll loop over e=0..7.
	subCBase := kb.IMul(subID, c256)
	ptrSubC := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSA, ptrSubC, smemA, subCBase)
	var skOutBase uint32
	if splitK {
		skOutBase = kb.IMul(sk, kb.IMul(Cout, oHW))
	}

	for hm := uint32(0); hm < hmCount; hm++ {
		for hn := uint32(0); hn < hnCount; hn++ {
			ci := hm*hnCount + hn
			mat := kb.M.NewID()
			kb.M.Op(OpLoad, tMatC, mat, vC[ci])
			kb.M.Op(OpCooperativeMatrixStoreKHR, ptrSubC, mat, cRowMajor, c16, MemAccessNonPrivatePointer)
			kb.SubgroupBarrier()

			if outF16 && !splitK {
				oHWHalf := kb.Shr(oHW, kb.C1)
				kb.ForU32DontUnroll(kb.C0, kb.C4, kb.C1, func(e uint32) {
					pairIdx := kb.IAdd(kb.Shl(e, kb.C5), lane)
					lr := kb.Shr(pairIdx, kb.C3)
					lc0 := kb.Shl(kb.BitAnd(pairIdx, kb.C7), kb.C1)
					mGlob := kb.IAdd(tileM, kb.IAdd(subMInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), lr)))
					nGlob := kb.IAdd(tileN, kb.IAdd(subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), lc0)))
					kb.If(kb.LogAnd(kb.ULt(mGlob, Cout), kb.ULt(nGlob, oHW)), func() {
						smOff0 := kb.IAdd(subCBase, kb.IAdd(kb.Shl(lr, kb.C4), lc0))
						a0 := kb.DeclareLocal(kb.TF32)
						a1 := kb.DeclareLocal(kb.TF32)
						kb.StoreLocal(a0, kb.U32BitsToF32(kb.LoadSharedU32(smemA, ptrSA, smOff0)))
						kb.StoreLocal(a1, kb.U32BitsToF32(kb.LoadSharedU32(smemA, ptrSA, kb.IAdd(smOff0, kb.C1))))
						kb.If(kb.INe(hasBias, kb.C0), func() {
							bv := kb.LoadF32(biasBuf, mGlob)
							kb.StoreLocal(a0, kb.FAdd(kb.LoadLocal(kb.TF32, a0), bv))
							kb.StoreLocal(a1, kb.FAdd(kb.LoadLocal(kb.TF32, a1), bv))
						})
						o0 := kb.DeclareLocal(kb.TF32)
						o1 := kb.DeclareLocal(kb.TF32)
						kb.StoreLocal(o0, kb.applyActivation(kb.LoadLocal(kb.TF32, a0), actMode))
						kb.StoreLocal(o1, kb.applyActivation(kb.LoadLocal(kb.TF32, a1), actMode))
						yIdx := kb.IAdd(kb.IMul(mGlob, oHWHalf), kb.Shr(nGlob, kb.C1))
						kb.If(hasRes, func() {
							r0, r1 := kb.unpackHalf2(kb.LoadU32(resBufU32, yIdx))
							kb.StoreLocal(o0, kb.FAdd(kb.LoadLocal(kb.TF32, o0), r0))
							kb.StoreLocal(o1, kb.FAdd(kb.LoadLocal(kb.TF32, o1), r1))
						})
						kb.StoreU32(yBufU32, yIdx, kb.PackHalf2x16(kb.LoadLocal(kb.TF32, o0), kb.LoadLocal(kb.TF32, o1)))
					})
				})
			} else {
				kb.ForU32DontUnroll(kb.C0, c8, kb.C1, func(e uint32) {
					idx256 := kb.IAdd(kb.Shl(e, kb.C5), lane)
					lr := kb.Shr(idx256, kb.C4)
					lc := kb.BitAnd(idx256, c15)
					mGlob := kb.IAdd(tileM, kb.IAdd(subMInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), lr)))
					nGlob := kb.IAdd(tileN, kb.IAdd(subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), lc)))
					kb.If(kb.LogAnd(kb.ULt(mGlob, Cout), kb.ULt(nGlob, oHW)), func() {
						v := kb.U32BitsToF32(kb.LoadSharedU32(smemA, ptrSA, kb.IAdd(subCBase, idx256)))
						if splitK {
							kb.StoreF32(yBuf, kb.IAdd(skOutBase, kb.IAdd(kb.IMul(mGlob, oHW), nGlob)), v)
						} else {
							acc := kb.DeclareLocal(kb.TF32)
							kb.StoreLocal(acc, v)
							kb.If(kb.INe(hasBias, kb.C0), func() {
								kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(biasBuf, mGlob)))
							})
							outV := kb.DeclareLocal(kb.TF32)
							kb.StoreLocal(outV, kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
							yIdx := kb.IAdd(kb.IMul(mGlob, oHW), nGlob)
							kb.If(hasRes, func() {
								kb.StoreLocal(outV, kb.FAdd(kb.LoadLocal(kb.TF32, outV), kb.LoadF32(resBuf, yIdx)))
							})
							kb.StoreF32(yBuf, yIdx, kb.LoadLocal(kb.TF32, outV))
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

// ReduceSplitKPC is the push-constant layout for BuildReduceSplitK (56 bytes).
type ReduceSplitKPC struct {
	AddrPartial uint64 // [SplitK, Cout, OHW] FP32
	AddrBias    uint64 // [Cout] FP32
	AddrY       uint64 // [Cout, OHW] FP32
	Cout        uint32
	OHW         uint32
	SplitK      uint32
	HasBias     uint32
	ActMode     uint32
	Pad0        uint32
	AddrRes     uint64 // optional [Cout, OHW] FP32 residual (0 = disabled)
}

// BuildReduceSplitK sums Split-K partial FP32 outputs, applies optional bias and activation.
// Dispatch: gx = (Cout*OHW+255)/256, gy = 1, gz = 1, local_size_x = 256.
func BuildReduceSplitK() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64,
	}
	offsets := []uint32{0, 8, 16, 24, 28, 32, 36, 40, 44, 48}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	pBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	cout := kb.LoadPC(3, kb.TU32)
	oHW := kb.LoadPC(4, kb.TU32)
	splitK := kb.LoadPC(5, kb.TU32)
	hasBias := kb.LoadPC(6, kb.TU32)
	actMode := kb.LoadPC(7, kb.TU32)
	resAddr := kb.LoadPC(9, kb.TU64)
	hasRes := kb.u64NonZero(resAddr)
	resBuf := kb.U64ToBuf(kb.PtrBufF32, resAddr)

	total := kb.IMul(cout, oHW)
	gid := kb.GIdX()
	kb.If(kb.ULt(gid, total), func() {
		sum := kb.ForU32Accum(kb.C0, splitK, kb.C1, kb.CF0, func(sk, acc uint32) uint32 {
			return kb.FAdd(acc, kb.LoadF32(pBuf, kb.IAdd(kb.IMul(sk, total), gid)))
		})
		acc := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(acc, sum)
		kb.If(kb.INe(hasBias, kb.C0), func() {
			m := kb.UDiv(gid, oHW)
			kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(bBuf, m)))
		})
		outV := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(outV, kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
		kb.If(hasRes, func() {
			kb.StoreLocal(outV, kb.FAdd(kb.LoadLocal(kb.TF32, outV), kb.LoadF32(resBuf, gid)))
		})
		kb.StoreF32(yBuf, gid, kb.LoadLocal(kb.TF32, outV))
	})
	return kb.EndMain()
}

// BuildReduceSplitKVec4 sums Split-K partial FP32 outputs using 128-bit LoadVec4F32/StoreVec4F32
// (requires OHW%4==0 and 16B-aligned AddrPartial/AddrY/AddrRes).
// Dispatch: gx = (Cout*(OHW/4)+255)/256, gy = 1, gz = 1, local_size_x = 256.
func BuildReduceSplitKVec4() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64,
	}
	offsets := []uint32{0, 8, 16, 24, 28, 32, 36, 40, 44, 48}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	pV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	yV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(2, kb.TU64))
	cout := kb.LoadPC(3, kb.TU32)
	oHW := kb.LoadPC(4, kb.TU32)
	splitK := kb.LoadPC(5, kb.TU32)
	hasBias := kb.LoadPC(6, kb.TU32)
	actMode := kb.LoadPC(7, kb.TU32)
	resAddr := kb.LoadPC(9, kb.TU64)
	hasRes := kb.u64NonZero(resAddr)
	resV4 := kb.U64ToBuf(kb.PtrBufVec4F32, resAddr)

	oHW4 := kb.Shr(oHW, kb.C2)
	total4 := kb.IMul(cout, oHW4)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, total4), func() {
		var acc [4]uint32
		for i := 0; i < 4; i++ {
			acc[i] = kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(acc[i], kb.CF0)
		}
		kb.ForU32(kb.C0, splitK, kb.C1, func(sk uint32) {
			v4 := kb.LoadVec4F32(pV4, kb.IAdd(kb.IMul(sk, total4), gid))
			for i := 0; i < 4; i++ {
				kb.StoreLocal(acc[i], kb.FAdd(kb.LoadLocal(kb.TF32, acc[i]), kb.Extract(kb.TF32, v4, uint32(i))))
			}
		})
		kb.If(kb.INe(hasBias, kb.C0), func() {
			m := kb.UDiv(gid, oHW4)
			bias := kb.LoadF32(bBuf, m)
			for i := 0; i < 4; i++ {
				kb.StoreLocal(acc[i], kb.FAdd(kb.LoadLocal(kb.TF32, acc[i]), bias))
			}
		})
		var out [4]uint32
		for i := 0; i < 4; i++ {
			out[i] = kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(out[i], kb.applyActivation(kb.LoadLocal(kb.TF32, acc[i]), actMode))
		}
		kb.If(hasRes, func() {
			rv4 := kb.LoadVec4F32(resV4, gid)
			for i := 0; i < 4; i++ {
				kb.StoreLocal(out[i], kb.FAdd(kb.LoadLocal(kb.TF32, out[i]), kb.Extract(kb.TF32, rv4, uint32(i))))
			}
		})
		outV4 := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, kb.TVec4F32, outV4,
			kb.LoadLocal(kb.TF32, out[0]),
			kb.LoadLocal(kb.TF32, out[1]),
			kb.LoadLocal(kb.TF32, out[2]),
			kb.LoadLocal(kb.TF32, out[3]))
		kb.StoreVec4F32(yV4, gid, outV4)
	})
	return kb.EndMain()
}

// BuildReduceSplitKVec4F16 sums Split-K partial FP32 outputs and writes packed FP16 output
// (with optional FP16 residual add). Requires OHW%4==0, 16B-aligned AddrPartial, 8B-aligned AddrY/AddrRes.
// Dispatch: gx = (Cout*(OHW/4)+255)/256, gy = 1, gz = 1, local_size_x = 256.
func BuildReduceSplitKVec4F16() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64,
	}
	offsets := []uint32{0, 8, 16, 24, 28, 32, 36, 40, 44, 48}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	pV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	yU64 := kb.U64ToBuf(kb.PtrBufU64, kb.LoadPC(2, kb.TU64))
	cout := kb.LoadPC(3, kb.TU32)
	oHW := kb.LoadPC(4, kb.TU32)
	splitK := kb.LoadPC(5, kb.TU32)
	hasBias := kb.LoadPC(6, kb.TU32)
	actMode := kb.LoadPC(7, kb.TU32)
	resAddr := kb.LoadPC(9, kb.TU64)
	hasRes := kb.u64NonZero(resAddr)
	resU64 := kb.U64ToBuf(kb.PtrBufU64, resAddr)

	oHW4 := kb.Shr(oHW, kb.C2)
	total4 := kb.IMul(cout, oHW4)
	gid := kb.GIdX()
	c32U64 := kb.M.ConstantU64(kb.TU64, 32)

	kb.If(kb.ULt(gid, total4), func() {
		var acc [4]uint32
		for i := 0; i < 4; i++ {
			acc[i] = kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(acc[i], kb.CF0)
		}
		kb.ForU32(kb.C0, splitK, kb.C1, func(sk uint32) {
			v4 := kb.LoadVec4F32(pV4, kb.IAdd(kb.IMul(sk, total4), gid))
			for i := 0; i < 4; i++ {
				kb.StoreLocal(acc[i], kb.FAdd(kb.LoadLocal(kb.TF32, acc[i]), kb.Extract(kb.TF32, v4, uint32(i))))
			}
		})
		kb.If(kb.INe(hasBias, kb.C0), func() {
			m := kb.UDiv(gid, oHW4)
			bias := kb.LoadF32(bBuf, m)
			for i := 0; i < 4; i++ {
				kb.StoreLocal(acc[i], kb.FAdd(kb.LoadLocal(kb.TF32, acc[i]), bias))
			}
		})
		var out [4]uint32
		for i := 0; i < 4; i++ {
			out[i] = kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(out[i], kb.applyActivation(kb.LoadLocal(kb.TF32, acc[i]), actMode))
		}
		kb.If(hasRes, func() {
			rv := kb.LoadU64(resU64, gid)
			r0, r1 := kb.unpackHalf2(kb.U64ToU32(rv))
			r2, r3 := kb.unpackHalf2(kb.U64ToU32(kb.ShrU64(rv, c32U64)))
			kb.StoreLocal(out[0], kb.FAdd(kb.LoadLocal(kb.TF32, out[0]), r0))
			kb.StoreLocal(out[1], kb.FAdd(kb.LoadLocal(kb.TF32, out[1]), r1))
			kb.StoreLocal(out[2], kb.FAdd(kb.LoadLocal(kb.TF32, out[2]), r2))
			kb.StoreLocal(out[3], kb.FAdd(kb.LoadLocal(kb.TF32, out[3]), r3))
		})
		lo := kb.PackHalf2x16(kb.LoadLocal(kb.TF32, out[0]), kb.LoadLocal(kb.TF32, out[1]))
		hi := kb.PackHalf2x16(kb.LoadLocal(kb.TF32, out[2]), kb.LoadLocal(kb.TF32, out[3]))
		packed := kb.BinOp(OpBitwiseOr, kb.TU64, kb.U32ToU64(lo), kb.ShlU64(kb.U32ToU64(hi), c32U64))
		kb.StoreU64(yU64, gid, packed)
	})
	return kb.EndMain()
}

// DepthwiseConv3x3MeanPC extends DepthwiseConv3x3PC with an optional [C] FP32 ReduceMean output buffer (80 bytes).
type DepthwiseConv3x3MeanPC struct {
	DepthwiseConv3x3PC
	AddrMean uint64
}

// BuildDepthwiseConv3x3Tile24F16 is the FP16 I/O variant of BuildDepthwiseConv3x3Tile24.
// Requires even OW and 4B-aligned X/Y. Loads interior 24x24 pairs with LoadU32 and computes 2 horizontal pixels/thread.
// Dispatch: gx = (OW+23)/24, gy = (OH+23)/24, gz = C, local_size_x = 256.
func BuildDepthwiseConv3x3Tile24F16() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68}
	kb := NewKernelBuilder(256, types, offsets, false)
	smemX, ptrSX := kb.DeclareWorkgroupF32(26 * 26)
	kb.BeginMain(256)

	xAddr := kb.LoadPC(0, kb.TU64)
	xBufU16 := kb.U64ToBuf(kb.PtrBufU16, xAddr)
	xBufU32 := kb.U64ToBuf(kb.PtrBufU32, xAddr)
	wBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBufU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
	iH := kb.LoadPC(5, kb.TU32)
	iW := kb.LoadPC(6, kb.TU32)
	hasBias := kb.LoadPC(11, kb.TU32)
	actMode := kb.LoadPC(12, kb.TU32)

	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c25 := kb.M.ConstantU32(kb.TU32, 25)
	c26 := kb.M.ConstantU32(kb.TU32, 26)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c288 := kb.M.ConstantU32(kb.TU32, 288)
	c100 := kb.M.ConstantU32(kb.TU32, 100)
	c0s := kb.M.ConstantS32(kb.TS32, 0)
	c1s := kb.M.ConstantS32(kb.TS32, 1)
	iHS := kb.S32ToS32(iH)
	iWS := kb.S32ToS32(iW)

	c := kb.WGIdZ()
	tileX := kb.IMul(kb.WGIdX(), c24)
	tileY := kb.IMul(kb.WGIdY(), c24)
	lid := kb.LocalIdx()
	iHW := kb.IMul(iH, iW)
	iWHalf := kb.Shr(iW, kb.C1)
	xBase := kb.IMul(c, iHW)
	xBaseU32 := kb.IMul(c, kb.IMul(iH, iWHalf))
	yBase := xBaseU32
	wBase := kb.IMul(c, kb.M.ConstantU32(kb.TU32, 9))

	// Vectorized LoadU32 for 288 interior FP16 pairs (tileX is always even, IW is even).
	loadInterior := func(p uint32) {
		iy := kb.UDiv(p, c12)
		ixPair := kb.UMod(p, c12)
		ih := kb.IAdd(tileY, iy)
		iw0 := kb.IAdd(tileX, kb.Shl(ixPair, kb.C1))
		v0 := kb.DeclareLocal(kb.TF32)
		v1 := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(v0, kb.CF0)
		kb.StoreLocal(v1, kb.CF0)
		kb.If(kb.LogAnd(kb.ULt(ih, iH), kb.ULt(iw0, iW)), func() {
			word := kb.LoadU32(xBufU32, kb.IAdd(xBaseU32, kb.IAdd(kb.IMul(ih, iWHalf), kb.Shr(iw0, kb.C1))))
			lo, hi := kb.unpackHalf2(word)
			kb.StoreLocal(v0, lo)
			kb.StoreLocal(v1, hi)
		})
		dstBase := kb.IAdd(kb.IMul(kb.IAdd(iy, kb.C1), c26), kb.IAdd(kb.Shl(ixPair, kb.C1), kb.C1))
		kb.StoreSharedF32(smemX, ptrSX, dstBase, kb.LoadLocal(kb.TF32, v0))
		kb.StoreSharedF32(smemX, ptrSX, kb.IAdd(dstBase, kb.C1), kb.LoadLocal(kb.TF32, v1))
	}
	loadInterior(lid)
	p2i := kb.IAdd(lid, c256)
	kb.If(kb.ULt(p2i, c288), func() {
		loadInterior(p2i)
	})

	// 100 halo border elements: 0..25 top, 26..51 bottom, 52..75 left, 76..99 right.
	kb.If(kb.ULt(lid, c100), func() {
		sy := kb.DeclareLocal(kb.TU32)
		sx := kb.DeclareLocal(kb.TU32)
		kb.If(kb.ULt(lid, c26), func() {
			kb.StoreLocal(sy, kb.C0)
			kb.StoreLocal(sx, lid)
		})
		kb.If(kb.LogAnd(kb.UGe(lid, c26), kb.ULt(lid, kb.M.ConstantU32(kb.TU32, 52))), func() {
			kb.StoreLocal(sy, c25)
			kb.StoreLocal(sx, kb.ISub(lid, c26))
		})
		kb.If(kb.LogAnd(kb.UGe(lid, kb.M.ConstantU32(kb.TU32, 52)), kb.ULt(lid, kb.M.ConstantU32(kb.TU32, 76))), func() {
			kb.StoreLocal(sy, kb.IAdd(kb.ISub(lid, kb.M.ConstantU32(kb.TU32, 52)), kb.C1))
			kb.StoreLocal(sx, kb.C0)
		})
		kb.If(kb.UGe(lid, kb.M.ConstantU32(kb.TU32, 76)), func() {
			kb.StoreLocal(sy, kb.IAdd(kb.ISub(lid, kb.M.ConstantU32(kb.TU32, 76)), kb.C1))
			kb.StoreLocal(sx, c25)
		})
		syV := kb.LoadLocal(kb.TU32, sy)
		sxV := kb.LoadLocal(kb.TU32, sx)
		ihS := kb.SSub(kb.S32ToS32(kb.IAdd(tileY, syV)), c1s)
		iwS := kb.SSub(kb.S32ToS32(kb.IAdd(tileX, sxV)), c1s)
		inB := kb.LogAnd(
			kb.LogAnd(kb.SGe(ihS, c0s), kb.SLt(ihS, iHS)),
			kb.LogAnd(kb.SGe(iwS, c0s), kb.SLt(iwS, iWS)),
		)
		val := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(val, kb.CF0)
		kb.If(inB, func() {
			u16 := kb.LoadU16AsU32(xBufU16, kb.IAdd(xBase, kb.IAdd(kb.IMul(kb.S32ToU32(ihS), iW), kb.S32ToU32(iwS))))
			kb.StoreLocal(val, kb.UnpackFP16Low(u16))
		})
		kb.StoreSharedF32(smemX, ptrSX, kb.IAdd(kb.IMul(syV, c26), sxV), kb.LoadLocal(kb.TF32, val))
	})
	kb.WorkgroupBarrier()

	var w [9]uint32
	for k := uint32(0); k < 9; k++ {
		w[k] = kb.LoadF32(wBuf, kb.IAdd(wBase, kb.M.ConstantU32(kb.TU32, k)))
	}
	biasVal := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(biasVal, kb.CF0)
	kb.If(kb.INe(hasBias, kb.C0), func() {
		kb.StoreLocal(biasVal, kb.LoadF32(bBuf, c))
	})
	bLoaded := kb.LoadLocal(kb.TF32, biasVal)

	evalPair := func(p uint32) {
		ty := kb.UDiv(p, c12)
		txPair := kb.UMod(p, c12)
		tx0 := kb.Shl(txPair, kb.C1)
		oy := kb.IAdd(tileY, ty)
		ox0 := kb.IAdd(tileX, tx0)
		kb.If(kb.LogAnd(kb.ULt(oy, iH), kb.ULt(ox0, iW)), func() {
			acc0 := bLoaded
			acc1 := bLoaded
			for kh := uint32(0); kh < 3; kh++ {
				sRow := kb.IMul(kb.IAdd(ty, kb.M.ConstantU32(kb.TU32, kh)), c26)
				xv0 := kb.LoadSharedF32(smemX, ptrSX, kb.IAdd(sRow, tx0))
				xv1 := kb.LoadSharedF32(smemX, ptrSX, kb.IAdd(sRow, kb.IAdd(tx0, kb.C1)))
				xv2 := kb.LoadSharedF32(smemX, ptrSX, kb.IAdd(sRow, kb.IAdd(tx0, kb.C2)))
				xv3 := kb.LoadSharedF32(smemX, ptrSX, kb.IAdd(sRow, kb.IAdd(tx0, kb.C3)))
				acc0 = kb.FMA(xv0, w[kh*3+0], acc0)
				acc0 = kb.FMA(xv1, w[kh*3+1], acc0)
				acc0 = kb.FMA(xv2, w[kh*3+2], acc0)
				acc1 = kb.FMA(xv1, w[kh*3+0], acc1)
				acc1 = kb.FMA(xv2, w[kh*3+1], acc1)
				acc1 = kb.FMA(xv3, w[kh*3+2], acc1)
			}
			o0 := kb.applyActivation(acc0, actMode)
			o1 := kb.applyActivation(acc1, actMode)
			dstIdx := kb.IAdd(yBase, kb.IAdd(kb.IMul(oy, iWHalf), kb.Shr(ox0, kb.C1)))
			kb.StoreU32(yBufU32, dstIdx, kb.PackHalf2x16(o0, o1))
		})
	}

	evalPair(lid)
	p2 := kb.IAdd(lid, c256)
	kb.If(kb.ULt(p2, c288), func() {
		evalPair(p2)
	})
	return kb.EndMain()
}

// BuildDepthwiseConv3x3Tile24F16Mean computes 3x3 depthwise conv (FP16 I/O, Stride=1, Pad=1)
// specialized for 24x24 feature maps AND fuses ReduceMean(HW) -> AddrMean[c] (FP32) in 1 pass.
// Dispatch: gx = 1, gy = 1, gz = C, local_size_x = 256, reqSubgroupSize = 32.
func BuildDepthwiseConv3x3Tile24F16Mean() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72}
	kb := NewKernelBuilder(256, types, offsets, true)
	smemX, ptrSX := kb.DeclareWorkgroupF32(26 * 26)
	smSum, ptrSum := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(256)

	xBufU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	wBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBufU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
	hasBias := kb.LoadPC(11, kb.TU32)
	actMode := kb.LoadPC(12, kb.TU32)
	meanBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(14, kb.TU64))

	c12 := kb.M.ConstantU32(kb.TU32, 12)
	c25 := kb.M.ConstantU32(kb.TU32, 25)
	c26 := kb.M.ConstantU32(kb.TU32, 26)
	c100 := kb.M.ConstantU32(kb.TU32, 100)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c288 := kb.M.ConstantU32(kb.TU32, 288)
	inv576 := kb.M.ConstantF32(kb.TF32, 1.0/576.0)

	c := kb.WGIdZ()
	lid := kb.LocalIdx()
	planeU32 := kb.IMul(c, c288)
	wBase := kb.IMul(c, kb.M.ConstantU32(kb.TU32, 9))

	// Load all 288 interior FP16 pairs (24x24) with LoadU32 directly into smemX[1..24, 1..24].
	loadPair := func(p uint32) {
		iy := kb.UDiv(p, c12)
		ixPair := kb.UMod(p, c12)
		word := kb.LoadU32(xBufU32, kb.IAdd(planeU32, p))
		lo, hi := kb.unpackHalf2(word)
		dstBase := kb.IAdd(kb.IMul(kb.IAdd(iy, kb.C1), c26), kb.IAdd(kb.Shl(ixPair, kb.C1), kb.C1))
		kb.StoreSharedF32(smemX, ptrSX, dstBase, lo)
		kb.StoreSharedF32(smemX, ptrSX, kb.IAdd(dstBase, kb.C1), hi)
	}
	loadPair(lid)
	p2i := kb.IAdd(lid, c256)
	kb.If(kb.ULt(p2i, c288), func() {
		loadPair(p2i)
	})
	// Zero the 100 halo border slots.
	kb.If(kb.ULt(lid, c100), func() {
		sy := kb.DeclareLocal(kb.TU32)
		sx := kb.DeclareLocal(kb.TU32)
		kb.If(kb.ULt(lid, c26), func() {
			kb.StoreLocal(sy, kb.C0)
			kb.StoreLocal(sx, lid)
		})
		kb.If(kb.LogAnd(kb.UGe(lid, c26), kb.ULt(lid, kb.M.ConstantU32(kb.TU32, 52))), func() {
			kb.StoreLocal(sy, c25)
			kb.StoreLocal(sx, kb.ISub(lid, c26))
		})
		kb.If(kb.LogAnd(kb.UGe(lid, kb.M.ConstantU32(kb.TU32, 52)), kb.ULt(lid, kb.M.ConstantU32(kb.TU32, 76))), func() {
			kb.StoreLocal(sy, kb.IAdd(kb.ISub(lid, kb.M.ConstantU32(kb.TU32, 52)), kb.C1))
			kb.StoreLocal(sx, kb.C0)
		})
		kb.If(kb.UGe(lid, kb.M.ConstantU32(kb.TU32, 76)), func() {
			kb.StoreLocal(sy, kb.IAdd(kb.ISub(lid, kb.M.ConstantU32(kb.TU32, 76)), kb.C1))
			kb.StoreLocal(sx, c25)
		})
		kb.StoreSharedF32(smemX, ptrSX, kb.IAdd(kb.IMul(kb.LoadLocal(kb.TU32, sy), c26), kb.LoadLocal(kb.TU32, sx)), kb.CF0)
	})
	kb.WorkgroupBarrier()

	var w [9]uint32
	for k := uint32(0); k < 9; k++ {
		w[k] = kb.LoadF32(wBuf, kb.IAdd(wBase, kb.M.ConstantU32(kb.TU32, k)))
	}
	biasVal := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(biasVal, kb.CF0)
	kb.If(kb.INe(hasBias, kb.C0), func() {
		kb.StoreLocal(biasVal, kb.LoadF32(bBuf, c))
	})
	bLoaded := kb.LoadLocal(kb.TF32, biasVal)

	threadSum := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(threadSum, kb.CF0)
	evalPair := func(p uint32) {
		ty := kb.UDiv(p, c12)
		txPair := kb.UMod(p, c12)
		tx0 := kb.Shl(txPair, kb.C1)
		acc0 := bLoaded
		acc1 := bLoaded
		for kh := uint32(0); kh < 3; kh++ {
			sRow := kb.IMul(kb.IAdd(ty, kb.M.ConstantU32(kb.TU32, kh)), c26)
			xv0 := kb.LoadSharedF32(smemX, ptrSX, kb.IAdd(sRow, tx0))
			xv1 := kb.LoadSharedF32(smemX, ptrSX, kb.IAdd(sRow, kb.IAdd(tx0, kb.C1)))
			xv2 := kb.LoadSharedF32(smemX, ptrSX, kb.IAdd(sRow, kb.IAdd(tx0, kb.C2)))
			xv3 := kb.LoadSharedF32(smemX, ptrSX, kb.IAdd(sRow, kb.IAdd(tx0, kb.C3)))
			acc0 = kb.FMA(xv0, w[kh*3+0], acc0)
			acc0 = kb.FMA(xv1, w[kh*3+1], acc0)
			acc0 = kb.FMA(xv2, w[kh*3+2], acc0)
			acc1 = kb.FMA(xv1, w[kh*3+0], acc1)
			acc1 = kb.FMA(xv2, w[kh*3+1], acc1)
			acc1 = kb.FMA(xv3, w[kh*3+2], acc1)
		}
		o0 := kb.applyActivation(acc0, actMode)
		o1 := kb.applyActivation(acc1, actMode)
		kb.StoreU32(yBufU32, kb.IAdd(planeU32, p), kb.PackHalf2x16(o0, o1))
		kb.StoreLocal(threadSum, kb.FAdd(kb.LoadLocal(kb.TF32, threadSum), kb.FAdd(o0, o1)))
	}
	evalPair(lid)
	p2 := kb.IAdd(lid, c256)
	kb.If(kb.ULt(p2, c288), func() {
		evalPair(p2)
	})

	waveSum := kb.SubgroupFAdd(kb.LoadLocal(kb.TF32, threadSum))
	waveID := kb.Shr(lid, kb.C5)
	lane := kb.SubLane()
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreSharedF32(smSum, ptrSum, waveID, waveSum)
	})
	kb.WorkgroupBarrier()
	kb.If(kb.IEq(lid, kb.C0), func() {
		tot := kb.ForU32Accum(kb.C0, kb.C8, kb.C1, kb.CF0, func(i, acc uint32) uint32 {
			return kb.FAdd(acc, kb.LoadSharedF32(smSum, ptrSum, i))
		})
		kb.StoreF32(meanBuf, c, kb.FMul(tot, inv576))
	})
	return kb.EndMain()
}

// BuildDirectConv3x3SmallMTile8InF16 generates an 8x8 shared-memory halo-tiled direct 3x3 Conv
// kernel (FP16 in, FP32 out) for small Cout (M <= 8), specialized for Stride==1, Pad==1, OH==IH, OW==IW.
// Uses 64 threads/WG and 800 B LDS/WG so 192x192 launches 576 WGs (vs 144 WGs for 16x16).
// Dispatch: gx = (OW+7)/8, gy = (OH+7)/8, gz = Cout, local_size_x = 64.
func BuildDirectConv3x3SmallMTile8InF16() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80}
	kb := NewKernelBuilder(64, types, offsets, false)
	smemX0, ptrSX0 := kb.DeclareWorkgroupF32(10 * 10)
	smemX1, ptrSX1 := kb.DeclareWorkgroupF32(10 * 10)
	kb.BeginMain(64)

	wBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	xAddr := kb.LoadPC(1, kb.TU64)
	xBufU16 := kb.U64ToBuf(kb.PtrBufU16, xAddr)
	xBufU32 := kb.U64ToBuf(kb.PtrBufU32, xAddr)
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	Cin := kb.LoadPC(5, kb.TU32)
	CinPad := kb.LoadPC(6, kb.TU32)
	iH := kb.LoadPC(7, kb.TU32)
	iW := kb.LoadPC(8, kb.TU32)
	hasBias := kb.LoadPC(13, kb.TU32)
	actMode := kb.LoadPC(14, kb.TU32)

	c7 := kb.M.ConstantU32(kb.TU32, 7)
	c8 := kb.M.ConstantU32(kb.TU32, 8)
	c9 := kb.M.ConstantU32(kb.TU32, 9)
	c10 := kb.M.ConstantU32(kb.TU32, 10)
	c20 := kb.M.ConstantU32(kb.TU32, 20)
	c28 := kb.M.ConstantU32(kb.TU32, 28)
	c36 := kb.M.ConstantU32(kb.TU32, 36)
	c0s := kb.M.ConstantS32(kb.TS32, 0)
	c1s := kb.M.ConstantS32(kb.TS32, 1)
	iHS := kb.S32ToS32(iH)
	iWS := kb.S32ToS32(iW)

	m := kb.WGIdZ()
	tileX := kb.IMul(kb.WGIdX(), c8)
	tileY := kb.IMul(kb.WGIdY(), c8)
	lid := kb.LocalIdx()
	tx := kb.BitAnd(lid, c7)
	ty := kb.Shr(lid, kb.C3)
	oy := kb.IAdd(tileY, ty)
	ox := kb.IAdd(tileX, tx)
	inOut := kb.LogAnd(kb.ULt(oy, iH), kb.ULt(ox, iW))

	iHW := kb.IMul(iH, iW)
	iWHalf := kb.Shr(iW, kb.C1)
	iHWU32 := kb.IMul(iH, iWHalf)
	cinPadHalf := kb.Shr(CinPad, kb.C1)
	wMBase := kb.IMul(m, kb.IMul(c9, cinPadHalf))

	intIsC1 := kb.UGe(lid, kb.C32)
	intPair := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 31))
	intY := kb.Shr(intPair, kb.C2)       // 0..7
	intXPair := kb.BitAnd(intPair, kb.C3) // 0..3
	intIH := kb.IAdd(tileY, intY)
	intIW0 := kb.IAdd(tileX, kb.Shl(intXPair, kb.C1))
	intInB := kb.LogAnd(kb.ULt(intIH, iH), kb.ULt(intIW0, iW))
	intPixU32 := kb.IAdd(kb.IMul(intIH, iWHalf), kb.Shr(intIW0, kb.C1))
	intSIdx := kb.IAdd(kb.IMul(kb.IAdd(intY, kb.C1), c10), kb.IAdd(kb.Shl(intXPair, kb.C1), kb.C1))

	isBorder := kb.ULt(lid, c36)
	bSy := kb.DeclareLocal(kb.TU32)
	bSx := kb.DeclareLocal(kb.TU32)
	kb.If(isBorder, func() {
		kb.If(kb.ULt(lid, c10), func() {
			kb.StoreLocal(bSy, kb.C0)
			kb.StoreLocal(bSx, lid)
		})
		kb.If(kb.LogAnd(kb.UGe(lid, c10), kb.ULt(lid, c20)), func() {
			kb.StoreLocal(bSy, c9)
			kb.StoreLocal(bSx, kb.ISub(lid, c10))
		})
		kb.If(kb.LogAnd(kb.UGe(lid, c20), kb.ULt(lid, c28)), func() {
			kb.StoreLocal(bSy, kb.IAdd(kb.ISub(lid, c20), kb.C1))
			kb.StoreLocal(bSx, kb.C0)
		})
		kb.If(kb.UGe(lid, c28), func() {
			kb.StoreLocal(bSy, kb.IAdd(kb.ISub(lid, c28), kb.C1))
			kb.StoreLocal(bSx, c9)
		})
	})
	bSyV := kb.LoadLocal(kb.TU32, bSy)
	bSxV := kb.LoadLocal(kb.TU32, bSx)
	bIHS := kb.SSub(kb.S32ToS32(kb.IAdd(tileY, bSyV)), c1s)
	bIWS := kb.SSub(kb.S32ToS32(kb.IAdd(tileX, bSxV)), c1s)
	bInB := kb.LogAnd(
		kb.LogAnd(kb.SGe(bIHS, c0s), kb.SLt(bIHS, iHS)),
		kb.LogAnd(kb.SGe(bIWS, c0s), kb.SLt(bIWS, iWS)),
	)
	bPix := kb.IAdd(kb.IMul(kb.S32ToU32(bIHS), iW), kb.S32ToU32(bIWS))
	bSIdx := kb.IAdd(kb.IMul(bSyV, c10), bSxV)

	acc := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(acc, kb.CF0)
	kb.If(kb.INe(hasBias, kb.C0), func() {
		kb.StoreLocal(acc, kb.LoadF32(biasBuf, m))
	})

	kb.ForU32(kb.C0, Cin, kb.C2, func(ic uint32) {
		ic1 := kb.IAdd(ic, kb.C1)
		hasC1 := kb.ULt(ic1, Cin)
		xBase0 := kb.IMul(ic, iHW)
		xBase1 := kb.IMul(ic1, iHW)
		iv0 := kb.DeclareLocal(kb.TF32)
		iv1 := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(iv0, kb.CF0)
		kb.StoreLocal(iv1, kb.CF0)
		kb.If(kb.LogAnd(intInB, kb.LogOr(kb.LogNot(intIsC1), hasC1)), func() {
			cBaseU32 := kb.Select(kb.TU32, intIsC1, kb.IMul(ic1, iHWU32), kb.IMul(ic, iHWU32))
			word := kb.LoadU32(xBufU32, kb.IAdd(cBaseU32, intPixU32))
			lo, hi := kb.unpackHalf2(word)
			kb.StoreLocal(iv0, lo)
			kb.StoreLocal(iv1, hi)
		})
		kb.If(kb.LogNot(intIsC1), func() {
			kb.StoreSharedF32(smemX0, ptrSX0, intSIdx, kb.LoadLocal(kb.TF32, iv0))
			kb.StoreSharedF32(smemX0, ptrSX0, kb.IAdd(intSIdx, kb.C1), kb.LoadLocal(kb.TF32, iv1))
		})
		kb.If(intIsC1, func() {
			kb.StoreSharedF32(smemX1, ptrSX1, intSIdx, kb.LoadLocal(kb.TF32, iv0))
			kb.StoreSharedF32(smemX1, ptrSX1, kb.IAdd(intSIdx, kb.C1), kb.LoadLocal(kb.TF32, iv1))
		})
		kb.If(isBorder, func() {
			bv0 := kb.DeclareLocal(kb.TF32)
			bv1 := kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(bv0, kb.CF0)
			kb.StoreLocal(bv1, kb.CF0)
			kb.If(bInB, func() {
				kb.StoreLocal(bv0, kb.UnpackFP16Low(kb.LoadU16AsU32(xBufU16, kb.IAdd(xBase0, bPix))))
				kb.If(hasC1, func() {
					kb.StoreLocal(bv1, kb.UnpackFP16Low(kb.LoadU16AsU32(xBufU16, kb.IAdd(xBase1, bPix))))
				})
			})
			kb.StoreSharedF32(smemX0, ptrSX0, bSIdx, kb.LoadLocal(kb.TF32, bv0))
			kb.StoreSharedF32(smemX1, ptrSX1, bSIdx, kb.LoadLocal(kb.TF32, bv1))
		})
		kb.WorkgroupBarrier()

		kb.If(inOut, func() {
			icHalf := kb.Shr(ic, kb.C1)
			wColBase := kb.IAdd(wMBase, icHalf)
			for kh := uint32(0); kh < 3; kh++ {
				sRow := kb.IMul(kb.IAdd(ty, kb.M.ConstantU32(kb.TU32, kh)), c10)
				for kw := uint32(0); kw < 3; kw++ {
					kIdx := kh*3 + kw
					wOff := kb.IAdd(wColBase, kb.IMul(kb.M.ConstantU32(kb.TU32, kIdx), cinPadHalf))
					w0, w1 := kb.unpackHalf2(kb.LoadU32(wBuf, wOff))
					sIdx := kb.IAdd(sRow, kb.IAdd(tx, kb.M.ConstantU32(kb.TU32, kw)))
					x0 := kb.LoadSharedF32(smemX0, ptrSX0, sIdx)
					x1 := kb.LoadSharedF32(smemX1, ptrSX1, sIdx)
					cur := kb.FMA(x0, w0, kb.LoadLocal(kb.TF32, acc))
					kb.StoreLocal(acc, kb.FMA(x1, w1, cur))
				}
			}
		})
		kb.WorkgroupBarrier()
	})

	kb.If(inOut, func() {
		kb.StoreF32(yBuf, kb.IAdd(kb.IMul(m, iHW), kb.IAdd(kb.IMul(oy, iW), ox)), kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
	})
	return kb.EndMain()
}

// BuildDirectConv3x3SmallMTile16InF16 is the FP16-input, FP32-output variant of BuildDirectConv3x3SmallMTile16.
// Dispatch: gx = (OW+15)/16, gy = (OH+15)/16, gz = Cout, local_size_x = 256.
func BuildDirectConv3x3SmallMTile16InF16() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76}
	kb := NewKernelBuilder(256, types, offsets, false)
	smemX0, ptrSX0 := kb.DeclareWorkgroupF32(18 * 18)
	smemX1, ptrSX1 := kb.DeclareWorkgroupF32(18 * 18)
	kb.BeginMain(256)

	wBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	xBufU16 := kb.U64ToBuf(kb.PtrBufU16, kb.LoadPC(1, kb.TU64))
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	Cin := kb.LoadPC(5, kb.TU32)
	CinPad := kb.LoadPC(6, kb.TU32)
	iH := kb.LoadPC(7, kb.TU32)
	iW := kb.LoadPC(8, kb.TU32)
	hasBias := kb.LoadPC(13, kb.TU32)
	actMode := kb.LoadPC(14, kb.TU32)

	c9 := kb.M.ConstantU32(kb.TU32, 9)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c18 := kb.M.ConstantU32(kb.TU32, 18)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c324 := kb.M.ConstantU32(kb.TU32, 324)
	c0s := kb.M.ConstantS32(kb.TS32, 0)
	c1s := kb.M.ConstantS32(kb.TS32, 1)
	iHS := kb.S32ToS32(iH)
	iWS := kb.S32ToS32(iW)

	m := kb.WGIdZ()
	tileX := kb.IMul(kb.WGIdX(), kb.C16)
	tileY := kb.IMul(kb.WGIdY(), kb.C16)
	lid := kb.LocalIdx()
	tx := kb.BitAnd(lid, c15)
	ty := kb.Shr(lid, kb.C4)
	oy := kb.IAdd(tileY, ty)
	ox := kb.IAdd(tileX, tx)
	inOut := kb.LogAnd(kb.ULt(oy, iH), kb.ULt(ox, iW))

	iHW := kb.IMul(iH, iW)
	cinPadHalf := kb.Shr(CinPad, kb.C1)
	wMBase := kb.IMul(m, kb.IMul(c9, cinPadHalf))

	acc := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(acc, kb.CF0)
	kb.If(kb.INe(hasBias, kb.C0), func() {
		kb.StoreLocal(acc, kb.LoadF32(biasBuf, m))
	})

	loadHaloPair := func(idx, ic, hasC1, xBase0, xBase1 uint32) {
		sy := kb.UDiv(idx, c18)
		sx := kb.UMod(idx, c18)
		ihS := kb.SSub(kb.S32ToS32(kb.IAdd(tileY, sy)), c1s)
		iwS := kb.SSub(kb.S32ToS32(kb.IAdd(tileX, sx)), c1s)
		inB := kb.LogAnd(
			kb.LogAnd(kb.SGe(ihS, c0s), kb.SLt(ihS, iHS)),
			kb.LogAnd(kb.SGe(iwS, c0s), kb.SLt(iwS, iWS)),
		)
		v0 := kb.DeclareLocal(kb.TF32)
		v1 := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(v0, kb.CF0)
		kb.StoreLocal(v1, kb.CF0)
		kb.If(inB, func() {
			pix := kb.IAdd(kb.IMul(kb.S32ToU32(ihS), iW), kb.S32ToU32(iwS))
			kb.StoreLocal(v0, kb.UnpackFP16Low(kb.LoadU16AsU32(xBufU16, kb.IAdd(xBase0, pix))))
			kb.If(hasC1, func() {
				kb.StoreLocal(v1, kb.UnpackFP16Low(kb.LoadU16AsU32(xBufU16, kb.IAdd(xBase1, pix))))
			})
		})
		kb.StoreSharedF32(smemX0, ptrSX0, idx, kb.LoadLocal(kb.TF32, v0))
		kb.StoreSharedF32(smemX1, ptrSX1, idx, kb.LoadLocal(kb.TF32, v1))
	}

	kb.ForU32(kb.C0, Cin, kb.C2, func(ic uint32) {
		ic1 := kb.IAdd(ic, kb.C1)
		hasC1 := kb.ULt(ic1, Cin)
		xBase0 := kb.IMul(ic, iHW)
		xBase1 := kb.IMul(ic1, iHW)
		loadHaloPair(lid, ic, hasC1, xBase0, xBase1)
		idx2 := kb.IAdd(lid, c256)
		kb.If(kb.ULt(idx2, c324), func() {
			loadHaloPair(idx2, ic, hasC1, xBase0, xBase1)
		})
		kb.WorkgroupBarrier()

		kb.If(inOut, func() {
			icHalf := kb.Shr(ic, kb.C1)
			wColBase := kb.IAdd(wMBase, icHalf)
			for kh := uint32(0); kh < 3; kh++ {
				sRow := kb.IMul(kb.IAdd(ty, kb.M.ConstantU32(kb.TU32, kh)), c18)
				for kw := uint32(0); kw < 3; kw++ {
					kIdx := kh*3 + kw
					wOff := kb.IAdd(wColBase, kb.IMul(kb.M.ConstantU32(kb.TU32, kIdx), cinPadHalf))
					w0, w1 := kb.unpackHalf2(kb.LoadU32(wBuf, wOff))
					sIdx := kb.IAdd(sRow, kb.IAdd(tx, kb.M.ConstantU32(kb.TU32, kw)))
					x0 := kb.LoadSharedF32(smemX0, ptrSX0, sIdx)
					x1 := kb.LoadSharedF32(smemX1, ptrSX1, sIdx)
					cur := kb.FMA(x0, w0, kb.LoadLocal(kb.TF32, acc))
					kb.StoreLocal(acc, kb.FMA(x1, w1, cur))
				}
			}
		})
		kb.WorkgroupBarrier()
	})

	kb.If(inOut, func() {
		kb.StoreF32(yBuf, kb.IAdd(kb.IMul(m, iHW), kb.IAdd(kb.IMul(oy, iW), ox)), kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
	})
	return kb.EndMain()
}

// BuildDirectConv3x3SmallM generates a direct 3x3 Conv kernel for small Cout (e.g. M <= 8)
// reading pre-packed [Cout, 9, CinPad] FP16 weights and FP32 input without im2col scratch.
// Dispatch: gx = (OH*OW+255)/256, gy = Cout, gz = 1, local_size_x = 256.
func BuildDirectConv3x3SmallM() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	wBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	Cin := kb.LoadPC(5, kb.TU32)
	CinPad := kb.LoadPC(6, kb.TU32)
	iH := kb.LoadPC(7, kb.TU32)
	iW := kb.LoadPC(8, kb.TU32)
	oH := kb.LoadPC(9, kb.TU32)
	oW := kb.LoadPC(10, kb.TU32)
	stride := kb.LoadPC(11, kb.TU32)
	pad := kb.LoadPC(12, kb.TU32)
	hasBias := kb.LoadPC(13, kb.TU32)
	actMode := kb.LoadPC(14, kb.TU32)

	oHW := kb.IMul(oH, oW)
	iHW := kb.IMul(iH, iW)
	n := kb.GIdX()
	m := kb.WGIdY()

	kb.If(kb.ULt(n, oHW), func() {
		oh := kb.UDiv(n, oW)
		ow := kb.UMod(n, oW)
		iHS := kb.S32ToS32(iH)
		iWS := kb.S32ToS32(iW)
		padS := kb.S32ToS32(pad)
		c0s := kb.M.ConstantS32(kb.TS32, 0)
		c9 := kb.M.ConstantU32(kb.TU32, 9)
		cinPadHalf := kb.Shr(CinPad, kb.C1)
		wMBase := kb.IMul(m, kb.IMul(c9, cinPadHalf))

		acc := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(acc, kb.CF0)
		kb.If(kb.INe(hasBias, kb.C0), func() {
			kb.StoreLocal(acc, kb.LoadF32(biasBuf, m))
		})

		kb.ForU32(kb.C0, c9, kb.C1, func(kIdx uint32) {
			kh := kb.UDiv(kIdx, kb.C3)
			kw := kb.UMod(kIdx, kb.C3)
			ihS := kb.SSub(kb.S32ToS32(kb.IAdd(kb.IMul(oh, stride), kh)), padS)
			iwS := kb.SSub(kb.S32ToS32(kb.IAdd(kb.IMul(ow, stride), kw)), padS)
			inB := kb.LogAnd(
				kb.LogAnd(kb.SGe(ihS, c0s), kb.SLt(ihS, iHS)),
				kb.LogAnd(kb.SGe(iwS, c0s), kb.SLt(iwS, iWS)),
			)
			kb.If(inB, func() {
				pix := kb.IAdd(kb.IMul(kb.S32ToU32(ihS), iW), kb.S32ToU32(iwS))
				wKBase := kb.IAdd(wMBase, kb.IMul(kIdx, cinPadHalf))
				kb.ForU32(kb.C0, Cin, kb.C2, func(ic uint32) {
					w0, w1 := kb.unpackHalf2(kb.LoadU32(wBuf, kb.IAdd(wKBase, kb.Shr(ic, kb.C1))))
					x0 := kb.LoadF32(xBuf, kb.IAdd(kb.IMul(ic, iHW), pix))
					kb.StoreLocal(acc, kb.FMA(x0, w0, kb.LoadLocal(kb.TF32, acc)))
					ic1 := kb.IAdd(ic, kb.C1)
					kb.If(kb.ULt(ic1, Cin), func() {
						x1 := kb.LoadF32(xBuf, kb.IAdd(kb.IMul(ic1, iHW), pix))
						kb.StoreLocal(acc, kb.FMA(x1, w1, kb.LoadLocal(kb.TF32, acc)))
					})
				})
			})
		})
		kb.StoreF32(yBuf, kb.IAdd(kb.IMul(m, oHW), n), kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
	})
	return kb.EndMain()
}

// BuildDepthwiseConv3x3Tile16 generates a 16x16 shared-memory halo-tiled 3x3 depthwise Conv kernel
// specialized for Stride == 1, Pad == 1, OH == IH, OW == IW.
// Dispatch: gx = (OW+15)/16, gy = (OH+15)/16, gz = C, local_size_x = 256.
func BuildDepthwiseConv3x3Tile16() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68}
	kb := NewKernelBuilder(256, types, offsets, false)
	smemX, ptrSX := kb.DeclareWorkgroupF32(18 * 18)
	kb.BeginMain(256)

	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	wBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	iH := kb.LoadPC(5, kb.TU32)
	iW := kb.LoadPC(6, kb.TU32)
	hasBias := kb.LoadPC(11, kb.TU32)
	actMode := kb.LoadPC(12, kb.TU32)

	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c18 := kb.M.ConstantU32(kb.TU32, 18)
	c324 := kb.M.ConstantU32(kb.TU32, 324)
	c0s := kb.M.ConstantS32(kb.TS32, 0)
	c1s := kb.M.ConstantS32(kb.TS32, 1)
	iHS := kb.S32ToS32(iH)
	iWS := kb.S32ToS32(iW)

	c := kb.WGIdZ()
	tileX := kb.IMul(kb.WGIdX(), kb.C16)
	tileY := kb.IMul(kb.WGIdY(), kb.C16)
	lid := kb.LocalIdx()
	tx := kb.BitAnd(lid, c15)
	ty := kb.Shr(lid, kb.C4)
	iHW := kb.IMul(iH, iW)
	xBase := kb.IMul(c, iHW)
	wBase := kb.IMul(c, kb.M.ConstantU32(kb.TU32, 9))

	loadHalo := func(idx uint32) {
		sy := kb.UDiv(idx, c18)
		sx := kb.UMod(idx, c18)
		ihS := kb.SSub(kb.S32ToS32(kb.IAdd(tileY, sy)), c1s)
		iwS := kb.SSub(kb.S32ToS32(kb.IAdd(tileX, sx)), c1s)
		inB := kb.LogAnd(
			kb.LogAnd(kb.SGe(ihS, c0s), kb.SLt(ihS, iHS)),
			kb.LogAnd(kb.SGe(iwS, c0s), kb.SLt(iwS, iWS)),
		)
		val := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(val, kb.CF0)
		kb.If(inB, func() {
			kb.StoreLocal(val, kb.LoadF32(xBuf, kb.IAdd(xBase, kb.IAdd(kb.IMul(kb.S32ToU32(ihS), iW), kb.S32ToU32(iwS)))))
		})
		kb.StoreSharedF32(smemX, ptrSX, idx, kb.LoadLocal(kb.TF32, val))
	}

	loadHalo(lid)
	idx2 := kb.IAdd(lid, kb.M.ConstantU32(kb.TU32, 256))
	kb.If(kb.ULt(idx2, c324), func() {
		loadHalo(idx2)
	})
	kb.WorkgroupBarrier()

	oy := kb.IAdd(tileY, ty)
	ox := kb.IAdd(tileX, tx)
	kb.If(kb.LogAnd(kb.ULt(oy, iH), kb.ULt(ox, iW)), func() {
		acc := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(acc, kb.CF0)
		kb.If(kb.INe(hasBias, kb.C0), func() {
			kb.StoreLocal(acc, kb.LoadF32(bBuf, c))
		})
		for kh := uint32(0); kh < 3; kh++ {
			sRow := kb.IMul(kb.IAdd(ty, kb.M.ConstantU32(kb.TU32, kh)), c18)
			for kw := uint32(0); kw < 3; kw++ {
				xv := kb.LoadSharedF32(smemX, ptrSX, kb.IAdd(sRow, kb.IAdd(tx, kb.M.ConstantU32(kb.TU32, kw))))
				wv := kb.LoadF32(wBuf, kb.IAdd(wBase, kb.M.ConstantU32(kb.TU32, kh*3+kw)))
				kb.StoreLocal(acc, kb.FMA(xv, wv, kb.LoadLocal(kb.TF32, acc)))
			}
		}
		kb.StoreF32(yBuf, kb.IAdd(xBase, kb.IAdd(kb.IMul(oy, iW), ox)), kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
	})
	return kb.EndMain()
}

// BuildDepthwiseConv3x3Tile24 generates a 24x24 shared-memory halo-tiled 3x3 depthwise Conv kernel
// specialized for Stride == 1, Pad == 1, OH == IH, OW == IW (26x26 LDS tile = 2,704 B, 32 W/SM).
// Preloads the 9 weights and optional bias once per thread across up to 3 output pixels.
// Dispatch: gx = (OW+23)/24, gy = (OH+23)/24, gz = C, local_size_x = 256.
func BuildDepthwiseConv3x3Tile24() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68}
	kb := NewKernelBuilder(256, types, offsets, false)
	smemX, ptrSX := kb.DeclareWorkgroupF32(26 * 26)
	kb.BeginMain(256)

	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	wBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	iH := kb.LoadPC(5, kb.TU32)
	iW := kb.LoadPC(6, kb.TU32)
	hasBias := kb.LoadPC(11, kb.TU32)
	actMode := kb.LoadPC(12, kb.TU32)

	c24 := kb.M.ConstantU32(kb.TU32, 24)
	c26 := kb.M.ConstantU32(kb.TU32, 26)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c512 := kb.M.ConstantU32(kb.TU32, 512)
	c576 := kb.M.ConstantU32(kb.TU32, 576)
	c676 := kb.M.ConstantU32(kb.TU32, 676)
	c0s := kb.M.ConstantS32(kb.TS32, 0)
	c1s := kb.M.ConstantS32(kb.TS32, 1)
	iHS := kb.S32ToS32(iH)
	iWS := kb.S32ToS32(iW)

	c := kb.WGIdZ()
	tileX := kb.IMul(kb.WGIdX(), c24)
	tileY := kb.IMul(kb.WGIdY(), c24)
	lid := kb.LocalIdx()
	iHW := kb.IMul(iH, iW)
	xBase := kb.IMul(c, iHW)
	wBase := kb.IMul(c, kb.M.ConstantU32(kb.TU32, 9))

	loadHalo := func(idx uint32) {
		sy := kb.UDiv(idx, c26)
		sx := kb.UMod(idx, c26)
		ihS := kb.SSub(kb.S32ToS32(kb.IAdd(tileY, sy)), c1s)
		iwS := kb.SSub(kb.S32ToS32(kb.IAdd(tileX, sx)), c1s)
		inB := kb.LogAnd(
			kb.LogAnd(kb.SGe(ihS, c0s), kb.SLt(ihS, iHS)),
			kb.LogAnd(kb.SGe(iwS, c0s), kb.SLt(iwS, iWS)),
		)
		val := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(val, kb.CF0)
		kb.If(inB, func() {
			kb.StoreLocal(val, kb.LoadF32(xBuf, kb.IAdd(xBase, kb.IAdd(kb.IMul(kb.S32ToU32(ihS), iW), kb.S32ToU32(iwS)))))
		})
		kb.StoreSharedF32(smemX, ptrSX, idx, kb.LoadLocal(kb.TF32, val))
	}

	loadHalo(lid)
	loadHalo(kb.IAdd(lid, c256))
	idx3 := kb.IAdd(lid, c512)
	kb.If(kb.ULt(idx3, c676), func() {
		loadHalo(idx3)
	})
	kb.WorkgroupBarrier()

	var w [9]uint32
	for k := uint32(0); k < 9; k++ {
		w[k] = kb.LoadF32(wBuf, kb.IAdd(wBase, kb.M.ConstantU32(kb.TU32, k)))
	}
	biasVal := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(biasVal, kb.CF0)
	kb.If(kb.INe(hasBias, kb.C0), func() {
		kb.StoreLocal(biasVal, kb.LoadF32(bBuf, c))
	})
	bLoaded := kb.LoadLocal(kb.TF32, biasVal)

	evalPix := func(p uint32) {
		ty := kb.UDiv(p, c24)
		tx := kb.UMod(p, c24)
		oy := kb.IAdd(tileY, ty)
		ox := kb.IAdd(tileX, tx)
		kb.If(kb.LogAnd(kb.ULt(oy, iH), kb.ULt(ox, iW)), func() {
			acc := bLoaded
			for kh := uint32(0); kh < 3; kh++ {
				sRow := kb.IMul(kb.IAdd(ty, kb.M.ConstantU32(kb.TU32, kh)), c26)
				for kw := uint32(0); kw < 3; kw++ {
					xv := kb.LoadSharedF32(smemX, ptrSX, kb.IAdd(sRow, kb.IAdd(tx, kb.M.ConstantU32(kb.TU32, kw))))
					acc = kb.FMA(xv, w[kh*3+kw], acc)
				}
			}
			kb.StoreF32(yBuf, kb.IAdd(xBase, kb.IAdd(kb.IMul(oy, iW), ox)), kb.applyActivation(acc, actMode))
		})
	}

	evalPix(lid)
	evalPix(kb.IAdd(lid, c256))
	p3 := kb.IAdd(lid, c512)
	kb.If(kb.ULt(p3, c576), func() {
		evalPix(p3)
	})
	return kb.EndMain()
}

// BuildDirectConv3x3SmallMTile16 generates a 16x16 shared-memory halo-tiled direct 3x3 Conv
// kernel for small Cout (e.g. M <= 8), specialized for Stride == 1, Pad == 1, OH == IH, OW == IW.
// Processes 2 input channels per K-loop step via two 18x18 float32 LDS tiles (2,592 B total).
// Dispatch: gx = (OW+15)/16, gy = (OH+15)/16, gz = Cout, local_size_x = 256.
func BuildDirectConv3x3SmallMTile16() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80}
	kb := NewKernelBuilder(256, types, offsets, false)
	smemX0, ptrSX0 := kb.DeclareWorkgroupF32(18 * 18)
	smemX1, ptrSX1 := kb.DeclareWorkgroupF32(18 * 18)
	kb.BeginMain(256)

	wBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	Cin := kb.LoadPC(5, kb.TU32)
	CinPad := kb.LoadPC(6, kb.TU32)
	iH := kb.LoadPC(7, kb.TU32)
	iW := kb.LoadPC(8, kb.TU32)
	hasBias := kb.LoadPC(13, kb.TU32)
	actMode := kb.LoadPC(14, kb.TU32)

	c9 := kb.M.ConstantU32(kb.TU32, 9)
	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c18 := kb.M.ConstantU32(kb.TU32, 18)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c324 := kb.M.ConstantU32(kb.TU32, 324)
	c0s := kb.M.ConstantS32(kb.TS32, 0)
	c1s := kb.M.ConstantS32(kb.TS32, 1)
	iHS := kb.S32ToS32(iH)
	iWS := kb.S32ToS32(iW)

	m := kb.WGIdZ()
	tileX := kb.IMul(kb.WGIdX(), kb.C16)
	tileY := kb.IMul(kb.WGIdY(), kb.C16)
	lid := kb.LocalIdx()
	tx := kb.BitAnd(lid, c15)
	ty := kb.Shr(lid, kb.C4)
	oy := kb.IAdd(tileY, ty)
	ox := kb.IAdd(tileX, tx)
	inOut := kb.LogAnd(kb.ULt(oy, iH), kb.ULt(ox, iW))

	iHW := kb.IMul(iH, iW)
	cinPadHalf := kb.Shr(CinPad, kb.C1)
	wMBase := kb.IMul(m, kb.IMul(c9, cinPadHalf))

	acc := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(acc, kb.CF0)
	kb.If(kb.INe(hasBias, kb.C0), func() {
		kb.StoreLocal(acc, kb.LoadF32(biasBuf, m))
	})

	loadHaloPair := func(idx, ic, hasC1, xBase0, xBase1 uint32) {
		sy := kb.UDiv(idx, c18)
		sx := kb.UMod(idx, c18)
		ihS := kb.SSub(kb.S32ToS32(kb.IAdd(tileY, sy)), c1s)
		iwS := kb.SSub(kb.S32ToS32(kb.IAdd(tileX, sx)), c1s)
		inB := kb.LogAnd(
			kb.LogAnd(kb.SGe(ihS, c0s), kb.SLt(ihS, iHS)),
			kb.LogAnd(kb.SGe(iwS, c0s), kb.SLt(iwS, iWS)),
		)
		v0 := kb.DeclareLocal(kb.TF32)
		v1 := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(v0, kb.CF0)
		kb.StoreLocal(v1, kb.CF0)
		kb.If(inB, func() {
			pix := kb.IAdd(kb.IMul(kb.S32ToU32(ihS), iW), kb.S32ToU32(iwS))
			kb.StoreLocal(v0, kb.LoadF32(xBuf, kb.IAdd(xBase0, pix)))
			kb.If(hasC1, func() {
				kb.StoreLocal(v1, kb.LoadF32(xBuf, kb.IAdd(xBase1, pix)))
			})
		})
		kb.StoreSharedF32(smemX0, ptrSX0, idx, kb.LoadLocal(kb.TF32, v0))
		kb.StoreSharedF32(smemX1, ptrSX1, idx, kb.LoadLocal(kb.TF32, v1))
	}

	kb.ForU32(kb.C0, Cin, kb.C2, func(ic uint32) {
		ic1 := kb.IAdd(ic, kb.C1)
		hasC1 := kb.ULt(ic1, Cin)
		xBase0 := kb.IMul(ic, iHW)
		xBase1 := kb.IMul(ic1, iHW)
		loadHaloPair(lid, ic, hasC1, xBase0, xBase1)
		idx2 := kb.IAdd(lid, c256)
		kb.If(kb.ULt(idx2, c324), func() {
			loadHaloPair(idx2, ic, hasC1, xBase0, xBase1)
		})
		kb.WorkgroupBarrier()

		kb.If(inOut, func() {
			icHalf := kb.Shr(ic, kb.C1)
			wColBase := kb.IAdd(wMBase, icHalf)
			for kh := uint32(0); kh < 3; kh++ {
				sRow := kb.IMul(kb.IAdd(ty, kb.M.ConstantU32(kb.TU32, kh)), c18)
				for kw := uint32(0); kw < 3; kw++ {
					kIdx := kh*3 + kw
					wOff := kb.IAdd(wColBase, kb.IMul(kb.M.ConstantU32(kb.TU32, kIdx), cinPadHalf))
					w0, w1 := kb.unpackHalf2(kb.LoadU32(wBuf, wOff))
					sIdx := kb.IAdd(sRow, kb.IAdd(tx, kb.M.ConstantU32(kb.TU32, kw)))
					x0 := kb.LoadSharedF32(smemX0, ptrSX0, sIdx)
					x1 := kb.LoadSharedF32(smemX1, ptrSX1, sIdx)
					cur := kb.FMA(x0, w0, kb.LoadLocal(kb.TF32, acc))
					kb.StoreLocal(acc, kb.FMA(x1, w1, cur))
				}
			}
		})
		kb.WorkgroupBarrier()
	})

	kb.If(inOut, func() {
		kb.StoreF32(yBuf, kb.IAdd(kb.IMul(m, iHW), kb.IAdd(kb.IMul(oy, iW), ox)), kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
	})
	return kb.EndMain()
}
