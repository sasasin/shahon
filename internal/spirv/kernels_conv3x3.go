package spirv

// ImplicitConv3x3F16PC is the push-constant layout for implicit/direct 3x3 FP16 Conv kernels (80 bytes).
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
}

func buildImplicitConv3x3F16(tile128, splitK bool) []uint32 {
	var localX, tileMN, subCount, hmCount, hnCount, smBStride uint32
	var pairMask, pairShift uint32
	if tile128 {
		localX = 256
		tileMN = 128
		subCount = 8
		hmCount = 4
		hnCount = 2
		smBStride = 68 // 64 u32 (=128 fp16) + 4 u32 pad
		pairMask = 63
		pairShift = 6
	} else {
		localX = 128
		tileMN = 64
		subCount = 4
		hmCount = 2
		hnCount = 2
		smBStride = 36 // 32 u32 (=64 fp16) + 4 u32 pad
		pairMask = 31
		pairShift = 5
	}

	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76}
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
	cTile := kb.M.ConstantU32(kb.TU32, tileMN)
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

	smemA, ptrSA := kb.DeclareWorkgroupU32(tileMN * 20)
	smemB, ptrSB := kb.DeclareWorkgroupU32(32 * smBStride)
	smemC, ptrSC := kb.DeclareWorkgroupF32(subCount * 256)

	kb.BeginMain(localX)

	numAcc := hmCount * hnCount
	tPtrFnMatC := kb.M.TypePointer(StorageFunction, tMatC)
	vC := make([]uint32, numAcc)
	for i := range vC {
		vC[i] = kb.DeclareFunctionVar(tPtrFnMatC)
		kb.M.Op(OpStore, vC[i], cNullC)
	}

	wAddr := kb.LoadPC(0, kb.TU64)
	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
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

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	var subM, subN, subMInWG, subNInWG uint32
	if tile128 {
		subM = kb.Shr(subID, kb.C2)
		subN = kb.BitAnd(subID, kb.C3)
		subMInWG = kb.Shl(subM, kb.C6)
		subNInWG = kb.Shl(subN, kb.C5)
	} else {
		subM = kb.Shr(subID, kb.C1)
		subN = kb.BitAnd(subID, kb.C1)
		subMInWG = kb.Shl(subM, kb.C5)
		subNInWG = kb.Shl(subN, kb.C5)
	}

	tileM := kb.IMul(kb.WGIdY(), cTile)
	tileN := kb.IMul(kb.WGIdX(), cTile)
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
	aStepRows := tileMN / 2
	for r := uint32(0); r < 2; r++ {
		rLoc := kb.IAdd(ldARow0, kb.M.ConstantU32(kb.TU32, r*aStepRows))
		smABase[r] = kb.IAdd(kb.IMul(rLoc, c20), ldAColU32)
		safeM := kb.UMin(kb.IAdd(tileM, rLoc), coutMax)
		offV4 := kb.IAdd(kb.IMul(safeM, wRowStrideV4), ldAColV4)
		aRowBuf[r] = kb.U64ToBuf(kb.PtrBufVec4U32, kb.IAddU64(wAddr, kb.IMulU64(kb.U32ToU64(offV4), c16U64)))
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
			kb.M.Op(OpAccessChain, ptrSB, ptrB[hn][ks], smemB, kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, ks*16), cSmBStride), nColU32))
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

	var smBIdx [8]uint32
	for s := uint32(0); s < 8; s++ {
		rLoc := kb.IAdd(kb.M.ConstantU32(kb.TU32, s*4), tRow)
		smBIdx[s] = kb.IAdd(kb.IMul(rLoc, cSmBStride), tPair)
	}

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

			prefetchB := func(icVal uint32) [8]uint32 {
				var packed [8]uint32
				for s := uint32(0); s < 8; s++ {
					rLoc := kb.IAdd(kb.M.ConstantU32(kb.TU32, s*4), tRow)
					icCur := kb.IAdd(icVal, rLoc)
					inC := kb.ULt(icCur, Cin)
					safeIC := kb.UMin(icCur, cinMax)
					cBase := kb.IMul(safeIC, iHW)
					v0 := kb.Select(kb.TF32, kb.LogAnd(valid0, inC), kb.LoadF32(xBuf, kb.IAdd(cBase, safePix0)), kb.CF0)
					v1 := kb.Select(kb.TF32, kb.LogAnd(valid1, inC), kb.LoadF32(xBuf, kb.IAdd(cBase, safePix1)), kb.CF0)
					packed[s] = kb.PackHalf2x16(v0, v1)
				}
				return packed
			}
			storeB := func(pB [8]uint32) {
				for s := uint32(0); s < 8; s++ {
					kb.StoreSharedU32(smemB, ptrSB, smBIdx[s], pB[s])
				}
			}

			// Prologue: load first K=32 tile into LDS.
			wOffStart := kb.Shr(kb.IAdd(kOff, icStart), kb.C3)
			pA0Init := kb.LoadVec4U32(aRowBuf[0], wOffStart)
			pA1Init := kb.LoadVec4U32(aRowBuf[1], wOffStart)
			pBInit := prefetchB(icStart)
			kb.storeV4U32ToLDS(smemA, ptrSA, smABase[0], pA0Init)
			kb.storeV4U32ToLDS(smemA, ptrSA, smABase[1], pA1Init)
			storeB(pBInit)
			kb.WorkgroupBarrier()

			// VGPR double-buffered loop: prefetch next K=32 tile overlapped with WMMAs.
			kb.ForU32(kb.IAdd(icStart, c32), icEnd, c32, func(icNext uint32) {
				wOffNext := kb.Shr(kb.IAdd(kOff, icNext), kb.C3)
				pA0 := kb.LoadVec4U32(aRowBuf[0], wOffNext)
				pA1 := kb.LoadVec4U32(aRowBuf[1], wOffNext)
				pB := prefetchB(icNext)
				emitWMMA()
				kb.WorkgroupBarrier()
				kb.storeV4U32ToLDS(smemA, ptrSA, smABase[0], pA0)
				kb.storeV4U32ToLDS(smemA, ptrSA, smABase[1], pA1)
				storeB(pB)
				kb.WorkgroupBarrier()
			})

			// Final tile WMMA + barrier before next kIdx prologue overwrites LDS.
			emitWMMA()
			kb.WorkgroupBarrier()
		})
	})

	// Epilogue via per-subgroup smemC slice with DontUnroll loop over e=0..7 to keep L0I$ compact.
	subCBase := kb.IMul(subID, c256)
	ptrSubC := kb.M.NewID()
	kb.M.Op(OpAccessChain, ptrSC, ptrSubC, smemC, subCBase)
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
			kb.WorkgroupBarrier()

			kb.ForU32DontUnroll(kb.C0, c8, kb.C1, func(e uint32) {
				idx256 := kb.IAdd(kb.Shl(e, kb.C5), lane)
				lr := kb.Shr(idx256, kb.C4)
				lc := kb.BitAnd(idx256, c15)
				mGlob := kb.IAdd(tileM, kb.IAdd(subMInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hm*16), lr)))
				nGlob := kb.IAdd(tileN, kb.IAdd(subNInWG, kb.IAdd(kb.M.ConstantU32(kb.TU32, hn*16), lc)))
				kb.If(kb.LogAnd(kb.ULt(mGlob, Cout), kb.ULt(nGlob, oHW)), func() {
					v := kb.LoadSharedF32(smemC, ptrSC, kb.IAdd(subCBase, idx256))
					if splitK {
						kb.StoreF32(yBuf, kb.IAdd(skOutBase, kb.IAdd(kb.IMul(mGlob, oHW), nGlob)), v)
					} else {
						acc := kb.DeclareLocal(kb.TF32)
						kb.StoreLocal(acc, v)
						kb.If(kb.INe(hasBias, kb.C0), func() {
							kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(biasBuf, mGlob)))
						})
						outV := kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode)
						kb.StoreF32(yBuf, kb.IAdd(kb.IMul(mGlob, oHW), nGlob), outV)
					}
				})
			})
			if ci < numAcc-1 {
				kb.WorkgroupBarrier()
			}
		}
	}
	return kb.EndMain()
}

// BuildImplicitConv3x3F16_64 generates a 64x64 implicit 3x3 Wave32 FP16 CoopMat Conv kernel.
func BuildImplicitConv3x3F16_64() []uint32 {
	return buildImplicitConv3x3F16(false, false)
}

// BuildImplicitConv3x3F16_128 generates a 128x128 implicit 3x3 Wave32 FP16 CoopMat Conv kernel.
func BuildImplicitConv3x3F16_128() []uint32 {
	return buildImplicitConv3x3F16(true, false)
}

// BuildImplicitConv3x3F16SplitK_64 generates a 64x64 Split-K implicit 3x3 FP16 CoopMat Conv kernel.
func BuildImplicitConv3x3F16SplitK_64() []uint32 {
	return buildImplicitConv3x3F16(false, true)
}

// BuildImplicitConv3x3F16SplitK_128 generates a 128x128 Split-K implicit 3x3 FP16 CoopMat Conv kernel.
func BuildImplicitConv3x3F16SplitK_128() []uint32 {
	return buildImplicitConv3x3F16(true, true)
}

// ReduceSplitKPC is the push-constant layout for BuildReduceSplitK (44 bytes).
type ReduceSplitKPC struct {
	AddrPartial uint64 // [SplitK, Cout, OHW] FP32
	AddrBias    uint64 // [Cout] FP32
	AddrY       uint64 // [Cout, OHW] FP32
	Cout        uint32
	OHW         uint32
	SplitK      uint32
	HasBias     uint32
	ActMode     uint32
}

// BuildReduceSplitK sums Split-K partial FP32 outputs, applies optional bias and activation.
// Dispatch: gx = (Cout*OHW+255)/256, gy = 1, gz = 1, local_size_x = 256.
func BuildReduceSplitK() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 28, 32, 36, 40}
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
		kb.StoreF32(yBuf, gid, kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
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
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76}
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
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76}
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
