package spirv

// DepthwiseConv3x3MeanPC extends DepthwiseConv3x3PC with an optional [C] FP32 ReduceMean output buffer (80 bytes).
type DepthwiseConv3x3MeanPC struct {
	DepthwiseConv3x3PC
	AddrMean uint64
}

func emitTileHaloCoords(kb *KernelBuilder, lid, cSide, cLast, b2, b3 uint32) (uint32, uint32) {
	sy, sx := kb.DeclareLocal(kb.TU32), kb.DeclareLocal(kb.TU32)
	kb.If(kb.ULt(lid, cSide), func() {
		kb.StoreLocal(sy, kb.C0)
		kb.StoreLocal(sx, lid)
	})
	kb.If(kb.LogAnd(kb.UGe(lid, cSide), kb.ULt(lid, kb.M.ConstantU32(kb.TU32, b2))), func() {
		kb.StoreLocal(sy, cLast)
		kb.StoreLocal(sx, kb.ISub(lid, cSide))
	})
	kb.If(kb.LogAnd(kb.UGe(lid, kb.M.ConstantU32(kb.TU32, b2)), kb.ULt(lid, kb.M.ConstantU32(kb.TU32, b3))), func() {
		kb.StoreLocal(sy, kb.IAdd(kb.ISub(lid, kb.M.ConstantU32(kb.TU32, b2)), kb.C1))
		kb.StoreLocal(sx, kb.C0)
	})
	kb.If(kb.UGe(lid, kb.M.ConstantU32(kb.TU32, b3)), func() {
		kb.StoreLocal(sy, kb.IAdd(kb.ISub(lid, kb.M.ConstantU32(kb.TU32, b3)), kb.C1))
		kb.StoreLocal(sx, cLast)
	})
	return sy, sx
}

type dw24ConvCtx struct {
	kb                *KernelBuilder
	smemX, ptrSX, c26 uint32
	bLoaded, actMode  uint32
	w                 [9]uint32
}

func (d dw24ConvCtx) emitPair(ty, tx0 uint32) (uint32, uint32) {
	kb := d.kb
	acc0, acc1 := d.bLoaded, d.bLoaded
	for kh := range uint32(3) {
		sRow := kb.IMul(kb.IAdd(ty, kb.M.ConstantU32(kb.TU32, kh)), d.c26)
		xv0 := kb.LoadSharedF32(d.smemX, d.ptrSX, kb.IAdd(sRow, tx0))
		xv1 := kb.LoadSharedF32(d.smemX, d.ptrSX, kb.IAdd(sRow, kb.IAdd(tx0, kb.C1)))
		xv2 := kb.LoadSharedF32(d.smemX, d.ptrSX, kb.IAdd(sRow, kb.IAdd(tx0, kb.C2)))
		xv3 := kb.LoadSharedF32(d.smemX, d.ptrSX, kb.IAdd(sRow, kb.IAdd(tx0, kb.C3)))
		acc0 = kb.FMA(xv0, d.w[kh*3+0], acc0)
		acc0 = kb.FMA(xv1, d.w[kh*3+1], acc0)
		acc0 = kb.FMA(xv2, d.w[kh*3+2], acc0)
		acc1 = kb.FMA(xv1, d.w[kh*3+0], acc1)
		acc1 = kb.FMA(xv2, d.w[kh*3+1], acc1)
		acc1 = kb.FMA(xv3, d.w[kh*3+2], acc1)
	}
	return kb.applyActivation(acc0, d.actMode), kb.applyActivation(acc1, d.actMode)
}

func preloadDWWeightsAndBias(kb *KernelBuilder, wBuf, bBuf, wBase, c, hasBias uint32) ([9]uint32, uint32) {
	var w [9]uint32
	for k := range uint32(9) {
		w[k] = kb.LoadF32(wBuf, kb.IAdd(wBase, kb.M.ConstantU32(kb.TU32, k)))
	}
	biasVal := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(biasVal, kb.CF0)
	kb.If(kb.INe(hasBias, kb.C0), func() {
		kb.StoreLocal(biasVal, kb.LoadF32(bBuf, c))
	})
	return w, kb.LoadLocal(kb.TF32, biasVal)
}

// BuildDepthwiseConv3x3Tile24F16 is the FP16 I/O variant of BuildDepthwiseConv3x3Tile24.
// Requires even OW and 4B-aligned X/Y. Loads interior 24x24 pairs with LoadU32 and computes 2 horizontal pixels/thread.
// Dispatch: gx = (OW+23)/24, gy = (OH+23)/24, gz = C, local_size_x = 128.
func BuildDepthwiseConv3x3Tile24F16() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68}
	kb := NewKernelBuilder(128, types, offsets, false)
	smemX, ptrSX := kb.DeclareWorkgroupF32(26 * 26)
	kb.BeginMain(128)

	xAddr := kb.LoadPC(0, kb.TU64)
	xBufU16, xBufU32 := kb.U64ToBuf(kb.PtrBufU16, xAddr), kb.U64ToBuf(kb.PtrBufU32, xAddr)
	wBuf, bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64)), kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBufU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
	iH, iW := kb.LoadPC(5, kb.TU32), kb.LoadPC(6, kb.TU32)
	hasBias, actMode := kb.LoadPC(11, kb.TU32), kb.LoadPC(12, kb.TU32)

	c12, c24 := kb.M.ConstantU32(kb.TU32, 12), kb.M.ConstantU32(kb.TU32, 24)
	c25, c26 := kb.M.ConstantU32(kb.TU32, 25), kb.M.ConstantU32(kb.TU32, 26)
	c128, c288 := kb.M.ConstantU32(kb.TU32, 128), kb.M.ConstantU32(kb.TU32, 288)
	c100 := kb.M.ConstantU32(kb.TU32, 100)
	c0s, c1s := kb.M.ConstantS32(kb.TS32, 0), kb.M.ConstantS32(kb.TS32, 1)
	iHS, iWS := kb.S32ToS32(iH), kb.S32ToS32(iW)

	c, tileX, tileY := kb.WGIdZ(), kb.IMul(kb.WGIdX(), c24), kb.IMul(kb.WGIdY(), c24)
	lid := kb.LocalIdx()
	iHW := kb.IMul(iH, iW)
	iWHalf := kb.Shr(iW, kb.C1)
	xBase := kb.IMul(c, iHW)
	xBaseU32 := kb.IMul(c, kb.IMul(iH, iWHalf))
	yBase, wBase := xBaseU32, kb.IMul(c, kb.M.ConstantU32(kb.TU32, 9))

	kb.ForU32DontUnroll(lid, c288, c128, func(p uint32) {
		iy, ixPair := kb.UDiv(p, c12), kb.UMod(p, c12)
		ih, iw0 := kb.IAdd(tileY, iy), kb.IAdd(tileX, kb.Shl(ixPair, kb.C1))
		v0, v1 := kb.DeclareLocal(kb.TF32), kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(v0, kb.CF0)
		kb.StoreLocal(v1, kb.CF0)
		kb.If(kb.LogAnd(kb.ULt(ih, iH), kb.ULt(iw0, iW)), func() {
			lo, hi := kb.unpackHalf2(kb.LoadU32(xBufU32, kb.IAdd(xBaseU32, kb.IAdd(kb.IMul(ih, iWHalf), kb.Shr(iw0, kb.C1)))))
			kb.StoreLocal(v0, lo)
			kb.StoreLocal(v1, hi)
		})
		dstBase := kb.IAdd(kb.IMul(kb.IAdd(iy, kb.C1), c26), kb.IAdd(kb.Shl(ixPair, kb.C1), kb.C1))
		kb.StoreSharedF32(smemX, ptrSX, dstBase, kb.LoadLocal(kb.TF32, v0))
		kb.StoreSharedF32(smemX, ptrSX, kb.IAdd(dstBase, kb.C1), kb.LoadLocal(kb.TF32, v1))
	})

	kb.If(kb.ULt(lid, c100), func() {
		sy, sx := emitTileHaloCoords(kb, lid, c26, c25, 52, 76)
		syV, sxV := kb.LoadLocal(kb.TU32, sy), kb.LoadLocal(kb.TU32, sx)
		ihS, iwS := kb.SSub(kb.S32ToS32(kb.IAdd(tileY, syV)), c1s), kb.SSub(kb.S32ToS32(kb.IAdd(tileX, sxV)), c1s)
		inB := kb.LogAnd(kb.LogAnd(kb.SGe(ihS, c0s), kb.SLt(ihS, iHS)), kb.LogAnd(kb.SGe(iwS, c0s), kb.SLt(iwS, iWS)))
		val := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(val, kb.CF0)
		kb.If(inB, func() {
			kb.StoreLocal(val, kb.UnpackFP16Low(kb.LoadU16AsU32(xBufU16, kb.IAdd(xBase, kb.IAdd(kb.IMul(kb.S32ToU32(ihS), iW), kb.S32ToU32(iwS))))))
		})
		kb.StoreSharedF32(smemX, ptrSX, kb.IAdd(kb.IMul(syV, c26), sxV), kb.LoadLocal(kb.TF32, val))
	})
	kb.WorkgroupBarrier()

	w, bLoaded := preloadDWWeightsAndBias(kb, wBuf, bBuf, wBase, c, hasBias)
	conv := dw24ConvCtx{kb: kb, smemX: smemX, ptrSX: ptrSX, c26: c26, bLoaded: bLoaded, actMode: actMode, w: w}
	kb.ForU32DontUnroll(lid, c288, c128, func(p uint32) {
		ty, tx0 := kb.UDiv(p, c12), kb.Shl(kb.UMod(p, c12), kb.C1)
		oy, ox0 := kb.IAdd(tileY, ty), kb.IAdd(tileX, tx0)
		kb.If(kb.LogAnd(kb.ULt(oy, iH), kb.ULt(ox0, iW)), func() {
			o0, o1 := conv.emitPair(ty, tx0)
			kb.StoreU32(yBufU32, kb.IAdd(yBase, kb.IAdd(kb.IMul(oy, iWHalf), kb.Shr(ox0, kb.C1))), kb.PackHalf2x16(o0, o1))
		})
	})
	return kb.EndMain()
}

// BuildDepthwiseConv3x3Tile24F16Mean computes 3x3 depthwise conv (FP16 I/O, Stride=1, Pad=1)
// specialized for 24x24 feature maps AND fuses ReduceMean(HW) -> AddrMean[c] (FP32) in 1 pass.
// Uses local_size_x = 128 without subgroup ops (avoids RADV's 96-VGPR subgroup floor -> W/SM=32).
// Dispatch: gx = 1, gy = 1, gz = C, local_size_x = 128.
func BuildDepthwiseConv3x3Tile24F16Mean() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72}
	kb := NewKernelBuilder(128, types, offsets, false)
	smemX, ptrSX := kb.DeclareWorkgroupF32(26 * 26)
	smSum, ptrSum := kb.DeclareWorkgroupF32(128)
	kb.BeginMain(128)

	xBufU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	wBuf, bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64)), kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBufU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
	hasBias, actMode := kb.LoadPC(11, kb.TU32), kb.LoadPC(12, kb.TU32)
	meanBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(14, kb.TU64))

	c12, c25, c26 := kb.M.ConstantU32(kb.TU32, 12), kb.M.ConstantU32(kb.TU32, 25), kb.M.ConstantU32(kb.TU32, 26)
	c100, c128, c288 := kb.M.ConstantU32(kb.TU32, 100), kb.M.ConstantU32(kb.TU32, 128), kb.M.ConstantU32(kb.TU32, 288)
	inv576 := kb.M.ConstantF32(kb.TF32, 1.0/576.0)
	c, lid := kb.WGIdZ(), kb.LocalIdx()
	planeU32, wBase := kb.IMul(c, c288), kb.IMul(c, kb.M.ConstantU32(kb.TU32, 9))

	kb.ForU32DontUnroll(lid, c288, c128, func(p uint32) {
		iy, ixPair := kb.UDiv(p, c12), kb.UMod(p, c12)
		lo, hi := kb.unpackHalf2(kb.LoadU32(xBufU32, kb.IAdd(planeU32, p)))
		dstBase := kb.IAdd(kb.IMul(kb.IAdd(iy, kb.C1), c26), kb.IAdd(kb.Shl(ixPair, kb.C1), kb.C1))
		kb.StoreSharedF32(smemX, ptrSX, dstBase, lo)
		kb.StoreSharedF32(smemX, ptrSX, kb.IAdd(dstBase, kb.C1), hi)
	})
	kb.If(kb.ULt(lid, c100), func() {
		sy, sx := emitTileHaloCoords(kb, lid, c26, c25, 52, 76)
		kb.StoreSharedF32(smemX, ptrSX, kb.IAdd(kb.IMul(kb.LoadLocal(kb.TU32, sy), c26), kb.LoadLocal(kb.TU32, sx)), kb.CF0)
	})
	kb.WorkgroupBarrier()

	w, bLoaded := preloadDWWeightsAndBias(kb, wBuf, bBuf, wBase, c, hasBias)
	conv := dw24ConvCtx{kb: kb, smemX: smemX, ptrSX: ptrSX, c26: c26, bLoaded: bLoaded, actMode: actMode, w: w}
	threadSum := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(threadSum, kb.CF0)
	kb.ForU32DontUnroll(lid, c288, c128, func(p uint32) {
		ty, tx0 := kb.UDiv(p, c12), kb.Shl(kb.UMod(p, c12), kb.C1)
		o0, o1 := conv.emitPair(ty, tx0)
		kb.StoreU32(yBufU32, kb.IAdd(planeU32, p), kb.PackHalf2x16(o0, o1))
		kb.StoreLocal(threadSum, kb.FAdd(kb.LoadLocal(kb.TF32, threadSum), kb.FAdd(o0, o1)))
	})
	kb.StoreSharedF32(smSum, ptrSum, lid, kb.LoadLocal(kb.TF32, threadSum))
	kb.WorkgroupBarrier()
	for stride := uint32(64); stride >= 1; stride >>= 1 {
		cs := kb.M.ConstantU32(kb.TU32, stride)
		kb.If(kb.ULt(lid, cs), func() {
			kb.StoreSharedF32(smSum, ptrSum, lid, kb.FAdd(kb.LoadSharedF32(smSum, ptrSum, lid), kb.LoadSharedF32(smSum, ptrSum, kb.IAdd(lid, cs))))
		})
		if stride > 1 {
			kb.WorkgroupBarrier()
		}
	}
	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.StoreF32(meanBuf, c, kb.FMul(kb.LoadSharedF32(smSum, ptrSum, kb.C0), inv576))
	})
	return kb.EndMain()
}

type directTile8InF16State struct {
	kb                                       *KernelBuilder
	smemX0, ptrSX0, smemX1, ptrSX1           uint32
	wBuf, xBufU16, xBufU32, biasBuf, yBuf    uint32
	Cin, CinPad, iH, iW, hasBias, actMode    uint32
	c9, c10, iHW, iHWU32, cinPadHalf, wMBase uint32
	intIsC1, intInB, intPixU32, intSIdx      uint32
	isBorder, bInB, bPix, bSIdx              uint32
	m, oy, ox, tx, ty, inOut, acc            uint32
}

func (st *directTile8InF16State) emitChannelStep(ic uint32) {
	kb := st.kb
	ic1 := kb.IAdd(ic, kb.C1)
	hasC1 := kb.ULt(ic1, st.Cin)
	xBase0, xBase1 := kb.IMul(ic, st.iHW), kb.IMul(ic1, st.iHW)
	iv0, iv1 := kb.DeclareLocal(kb.TF32), kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(iv0, kb.CF0)
	kb.StoreLocal(iv1, kb.CF0)
	kb.If(kb.LogAnd(st.intInB, kb.LogOr(kb.LogNot(st.intIsC1), hasC1)), func() {
		cBaseU32 := kb.Select(kb.TU32, st.intIsC1, kb.IMul(ic1, st.iHWU32), kb.IMul(ic, st.iHWU32))
		lo, hi := kb.unpackHalf2(kb.LoadU32(st.xBufU32, kb.IAdd(cBaseU32, st.intPixU32)))
		kb.StoreLocal(iv0, lo)
		kb.StoreLocal(iv1, hi)
	})
	kb.If(kb.LogNot(st.intIsC1), func() {
		kb.StoreSharedF32(st.smemX0, st.ptrSX0, st.intSIdx, kb.LoadLocal(kb.TF32, iv0))
		kb.StoreSharedF32(st.smemX0, st.ptrSX0, kb.IAdd(st.intSIdx, kb.C1), kb.LoadLocal(kb.TF32, iv1))
	})
	kb.If(st.intIsC1, func() {
		kb.StoreSharedF32(st.smemX1, st.ptrSX1, st.intSIdx, kb.LoadLocal(kb.TF32, iv0))
		kb.StoreSharedF32(st.smemX1, st.ptrSX1, kb.IAdd(st.intSIdx, kb.C1), kb.LoadLocal(kb.TF32, iv1))
	})
	kb.If(st.isBorder, func() {
		bv0, bv1 := kb.DeclareLocal(kb.TF32), kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(bv0, kb.CF0)
		kb.StoreLocal(bv1, kb.CF0)
		kb.If(st.bInB, func() {
			kb.StoreLocal(bv0, kb.UnpackFP16Low(kb.LoadU16AsU32(st.xBufU16, kb.IAdd(xBase0, st.bPix))))
			kb.If(hasC1, func() {
				kb.StoreLocal(bv1, kb.UnpackFP16Low(kb.LoadU16AsU32(st.xBufU16, kb.IAdd(xBase1, st.bPix))))
			})
		})
		kb.StoreSharedF32(st.smemX0, st.ptrSX0, st.bSIdx, kb.LoadLocal(kb.TF32, bv0))
		kb.StoreSharedF32(st.smemX1, st.ptrSX1, st.bSIdx, kb.LoadLocal(kb.TF32, bv1))
	})
	kb.WorkgroupBarrier()
	kb.If(st.inOut, func() {
		wColBase := kb.IAdd(st.wMBase, kb.Shr(ic, kb.C1))
		for kh := range uint32(3) {
			sRow := kb.IMul(kb.IAdd(st.ty, kb.M.ConstantU32(kb.TU32, kh)), st.c10)
			for kw := range uint32(3) {
				kIdx := kh*3 + kw
				wOff := kb.IAdd(wColBase, kb.IMul(kb.M.ConstantU32(kb.TU32, kIdx), st.cinPadHalf))
				w0, w1 := kb.unpackHalf2(kb.LoadU32(st.wBuf, wOff))
				sIdx := kb.IAdd(sRow, kb.IAdd(st.tx, kb.M.ConstantU32(kb.TU32, kw)))
				x0 := kb.LoadSharedF32(st.smemX0, st.ptrSX0, sIdx)
				x1 := kb.LoadSharedF32(st.smemX1, st.ptrSX1, sIdx)
				kb.StoreLocal(st.acc, kb.FMA(x1, w1, kb.FMA(x0, w0, kb.LoadLocal(kb.TF32, st.acc))))
			}
		}
	})
	kb.WorkgroupBarrier()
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
	xBufU16, xBufU32 := kb.U64ToBuf(kb.PtrBufU16, xAddr), kb.U64ToBuf(kb.PtrBufU32, xAddr)
	biasBuf, yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64)), kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	Cin, CinPad := kb.LoadPC(5, kb.TU32), kb.LoadPC(6, kb.TU32)
	iH, iW := kb.LoadPC(7, kb.TU32), kb.LoadPC(8, kb.TU32)
	hasBias, actMode := kb.LoadPC(13, kb.TU32), kb.LoadPC(14, kb.TU32)

	c7, c8 := kb.M.ConstantU32(kb.TU32, 7), kb.M.ConstantU32(kb.TU32, 8)
	c9, c10 := kb.M.ConstantU32(kb.TU32, 9), kb.M.ConstantU32(kb.TU32, 10)
	c20, c28, c36 := kb.M.ConstantU32(kb.TU32, 20), kb.M.ConstantU32(kb.TU32, 28), kb.M.ConstantU32(kb.TU32, 36)
	c0s, c1s := kb.M.ConstantS32(kb.TS32, 0), kb.M.ConstantS32(kb.TS32, 1)
	iHS, iWS := kb.S32ToS32(iH), kb.S32ToS32(iW)

	m, tileX, tileY := kb.WGIdZ(), kb.IMul(kb.WGIdX(), c8), kb.IMul(kb.WGIdY(), c8)
	lid := kb.LocalIdx()
	tx, ty := kb.BitAnd(lid, c7), kb.Shr(lid, kb.C3)
	oy, ox := kb.IAdd(tileY, ty), kb.IAdd(tileX, tx)
	inOut := kb.LogAnd(kb.ULt(oy, iH), kb.ULt(ox, iW))

	iHW, iWHalf := kb.IMul(iH, iW), kb.Shr(iW, kb.C1)
	iHWU32, cinPadHalf := kb.IMul(iH, iWHalf), kb.Shr(CinPad, kb.C1)
	wMBase := kb.IMul(m, kb.IMul(c9, cinPadHalf))

	intIsC1 := kb.UGe(lid, kb.C32)
	intPair := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 31))
	intY, intXPair := kb.Shr(intPair, kb.C2), kb.BitAnd(intPair, kb.C3)
	intIH, intIW0 := kb.IAdd(tileY, intY), kb.IAdd(tileX, kb.Shl(intXPair, kb.C1))
	intInB := kb.LogAnd(kb.ULt(intIH, iH), kb.ULt(intIW0, iW))
	intPixU32 := kb.IAdd(kb.IMul(intIH, iWHalf), kb.Shr(intIW0, kb.C1))
	intSIdx := kb.IAdd(kb.IMul(kb.IAdd(intY, kb.C1), c10), kb.IAdd(kb.Shl(intXPair, kb.C1), kb.C1))

	isBorder := kb.ULt(lid, c36)
	bSy, bSx := kb.DeclareLocal(kb.TU32), kb.DeclareLocal(kb.TU32)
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
	bSyV, bSxV := kb.LoadLocal(kb.TU32, bSy), kb.LoadLocal(kb.TU32, bSx)
	bIHS, bIWS := kb.SSub(kb.S32ToS32(kb.IAdd(tileY, bSyV)), c1s), kb.SSub(kb.S32ToS32(kb.IAdd(tileX, bSxV)), c1s)
	bInB := kb.LogAnd(kb.LogAnd(kb.SGe(bIHS, c0s), kb.SLt(bIHS, iHS)), kb.LogAnd(kb.SGe(bIWS, c0s), kb.SLt(bIWS, iWS)))
	bPix, bSIdx := kb.IAdd(kb.IMul(kb.S32ToU32(bIHS), iW), kb.S32ToU32(bIWS)), kb.IAdd(kb.IMul(bSyV, c10), bSxV)

	acc := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(acc, kb.CF0)
	kb.If(kb.INe(hasBias, kb.C0), func() {
		kb.StoreLocal(acc, kb.LoadF32(biasBuf, m))
	})
	st := &directTile8InF16State{
		kb: kb, smemX0: smemX0, ptrSX0: ptrSX0, smemX1: smemX1, ptrSX1: ptrSX1,
		wBuf: wBuf, xBufU16: xBufU16, xBufU32: xBufU32, biasBuf: biasBuf, yBuf: yBuf,
		Cin: Cin, CinPad: CinPad, iH: iH, iW: iW, hasBias: hasBias, actMode: actMode,
		c9: c9, c10: c10, iHW: iHW, iHWU32: iHWU32, cinPadHalf: cinPadHalf, wMBase: wMBase,
		intIsC1: intIsC1, intInB: intInB, intPixU32: intPixU32, intSIdx: intSIdx,
		isBorder: isBorder, bInB: bInB, bPix: bPix, bSIdx: bSIdx,
		m: m, oy: oy, ox: ox, tx: tx, ty: ty, inOut: inOut, acc: acc,
	}
	kb.ForU32(kb.C0, Cin, kb.C2, st.emitChannelStep)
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
		for kh := range uint32(3) {
			sRow := kb.IMul(kb.IAdd(ty, kb.M.ConstantU32(kb.TU32, kh)), c18)
			for kw := range uint32(3) {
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

	w, bLoaded := preloadDWWeightsAndBias(kb, wBuf, bBuf, wBase, c, hasBias)

	evalPix := func(p uint32) {
		ty := kb.UDiv(p, c24)
		tx := kb.UMod(p, c24)
		oy := kb.IAdd(tileY, ty)
		ox := kb.IAdd(tileX, tx)
		kb.If(kb.LogAnd(kb.ULt(oy, iH), kb.ULt(ox, iW)), func() {
			acc := bLoaded
			for kh := range uint32(3) {
				sRow := kb.IMul(kb.IAdd(ty, kb.M.ConstantU32(kb.TU32, kh)), c26)
				for kw := range uint32(3) {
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
			for kh := range uint32(3) {
				sRow := kb.IMul(kb.IAdd(ty, kb.M.ConstantU32(kb.TU32, kh)), c18)
				for kw := range uint32(3) {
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
