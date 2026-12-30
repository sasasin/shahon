package spirv

// BuildChannelMulVec4F16 computes y[c, hw] = x[c, hw] * scale[c] for packed FP16 X/Y and FP32 scale.
// Processes 8 FP16 elements per thread via 128-bit LoadVec4U32 / StoreVec4U32.
// Requires HW % 8 == 0 and 16B-aligned X/Y.
// Dispatch: gx = (HW/8 + 255)/256, gy = C, gz = 1, local_size_x = 256.
func BuildChannelMulVec4F16() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	xV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64))
	sBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	yV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(2, kb.TU64))
	c := kb.WGIdY()
	hw8 := kb.Shr(kb.LoadPC(4, kb.TU32), kb.C3)
	q := kb.GIdX()

	kb.If(kb.ULt(q, hw8), func() {
		idx := kb.IAdd(kb.IMul(c, hw8), q)
		xv := kb.LoadVec4U32(xV4, idx)
		s := kb.LoadF32(sBuf, c)
		var out [4]uint32
		for i := uint32(0); i < 4; i++ {
			a, b := kb.unpackHalf2(kb.Extract(kb.TU32, xv, i))
			out[i] = kb.PackHalf2x16(kb.FMul(a, s), kb.FMul(b, s))
		}
		ov := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, kb.TVec4U32, ov, out[0], out[1], out[2], out[3])
		kb.StoreVec4U32(yV4, idx, ov)
	})
	return kb.EndMain()
}

// BuildChannelAffineVec4F16 computes y[c, hw] = act(x[c, hw] * scale[c] + bias[c])
// for packed FP16 X/Y and FP32 scale/bias. Processes 8 FP16 elements per thread via LoadVec4U32/StoreVec4U32.
// Requires HW % 8 == 0 and 16B-aligned X/Y.
// Dispatch: gx = (HW/8 + 255)/256, gy = C, gz = 1, local_size_x = 256.
func BuildChannelAffineVec4F16() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	xV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64))
	sBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(3, kb.TU64))
	c := kb.WGIdY()
	hw8 := kb.Shr(kb.LoadPC(5, kb.TU32), kb.C3)
	actMode := kb.LoadPC(6, kb.TU32)
	q := kb.GIdX()

	kb.If(kb.ULt(q, hw8), func() {
		idx := kb.IAdd(kb.IMul(c, hw8), q)
		xv := kb.LoadVec4U32(xV4, idx)
		s := kb.LoadF32(sBuf, c)
		b := kb.LoadF32(bBuf, c)
		var out [4]uint32
		for i := uint32(0); i < 4; i++ {
			a, d := kb.unpackHalf2(kb.Extract(kb.TU32, xv, i))
			r0 := kb.applyActivation(kb.FMA(a, s, b), actMode)
			r1 := kb.applyActivation(kb.FMA(d, s, b), actMode)
			out[i] = kb.PackHalf2x16(r0, r1)
		}
		ov := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, kb.TVec4U32, ov, out[0], out[1], out[2], out[3])
		kb.StoreVec4U32(yV4, idx, ov)
	})
	return kb.EndMain()
}

// BuildChannelAffineVec4OutF16 reads FP32 X (4 elems/thread via LoadVec4F32), applies
// act(x*scale + bias), and writes 4 packed FP16 values via StoreU64.
// Bridges FP32 residual spines into the FP16 FPN without a separate cast pass.
// Requires HW % 4 == 0, 16B-aligned X, and 8B-aligned Y.
// Dispatch: gx = (HW/4 + 255)/256, gy = C, gz = 1, local_size_x = 256.
func BuildChannelAffineVec4OutF16() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	sBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yU64 := kb.U64ToBuf(kb.PtrBufU64, kb.LoadPC(3, kb.TU64))
	c := kb.WGIdY()
	hw4 := kb.Shr(kb.LoadPC(5, kb.TU32), kb.C2)
	actMode := kb.LoadPC(6, kb.TU32)
	q := kb.GIdX()
	c32U64 := kb.M.ConstantU64(kb.TU64, 32)

	kb.If(kb.ULt(q, hw4), func() {
		idx := kb.IAdd(kb.IMul(c, hw4), q)
		xv := kb.LoadVec4F32(xV4, idx)
		s := kb.LoadF32(sBuf, c)
		b := kb.LoadF32(bBuf, c)
		r0 := kb.applyActivation(kb.FMA(kb.Extract(kb.TF32, xv, 0), s, b), actMode)
		r1 := kb.applyActivation(kb.FMA(kb.Extract(kb.TF32, xv, 1), s, b), actMode)
		r2 := kb.applyActivation(kb.FMA(kb.Extract(kb.TF32, xv, 2), s, b), actMode)
		r3 := kb.applyActivation(kb.FMA(kb.Extract(kb.TF32, xv, 3), s, b), actMode)
		lo := kb.PackHalf2x16(r0, r1)
		hi := kb.PackHalf2x16(r2, r3)
		packed := kb.BinOp(OpBitwiseOr, kb.TU64, kb.U32ToU64(lo), kb.ShlU64(kb.U32ToU64(hi), c32U64))
		kb.StoreU64(yU64, idx, packed)
	})
	return kb.EndMain()
}

// BuildReduceMeanHWVec4InF16 reduces [1, C, H, W] FP16 -> [1, C, 1, 1] FP32
// using 128-bit LoadVec4U32 (8 FP16/thread) and a single Wave32 subgroup add.
// Requires HW % 8 == 0 and 16B-aligned X.
// Dispatch: gx = C, gy = 1, gz = 1, local_size_x = 32, reqSubgroupSize = 32.
func BuildReduceMeanHWVec4InF16() []uint32 {
	const localX = 32
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 20}, true)
	kb.BeginMain(localX)

	xV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	HW := kb.LoadPC(3, kb.TU32)
	hw8 := kb.Shr(HW, kb.C3)
	c := kb.WGIdX()
	lane := kb.SubLane()
	base := kb.IMul(c, hw8)
	c32 := kb.C32

	sum := kb.ForU32Accum(lane, hw8, c32, kb.CF0, func(i, acc uint32) uint32 {
		v := kb.LoadVec4U32(xV4, kb.IAdd(base, i))
		cur := acc
		for k := uint32(0); k < 4; k++ {
			a, b := kb.unpackHalf2(kb.Extract(kb.TU32, v, k))
			cur = kb.FAdd(cur, kb.FAdd(a, b))
		}
		return cur
	})
	total := kb.SubgroupFAdd(sum)
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreF32(yBuf, c, kb.FDiv(total, kb.U32ToF32(HW)))
	})
	return kb.EndMain()
}

// BuildResizeBilinearAlignCornersF16 resizes [1, C, IH, IW] FP16 -> [1, C, OH, OW] FP16
// using linear align_corners. Each thread computes 2 adjacent horizontal pixels (ox0, ox0+1)
// and writes a single packed u32 store. Requires even OW and 4B-aligned Y.
// Dispatch: gx = ((OW/2)+15)/16, gy = (OH+15)/16, gz = C, local_size_x = 256.
func BuildResizeBilinearAlignCornersF16() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 20, 24, 28, 32}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	xBufU16 := kb.U64ToBuf(kb.PtrBufU16, kb.LoadPC(0, kb.TU64))
	yBufU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
	iH := kb.LoadPC(3, kb.TU32)
	iW := kb.LoadPC(4, kb.TU32)
	oH := kb.LoadPC(5, kb.TU32)
	oW := kb.LoadPC(6, kb.TU32)

	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c := kb.WGIdZ()
	lid := kb.LocalIdx()
	tx := kb.BitAnd(lid, c15)
	ty := kb.Shr(lid, kb.C4)
	oxPair := kb.IAdd(kb.IMul(kb.WGIdX(), kb.C16), tx)
	ox0 := kb.Shl(oxPair, kb.C1)
	oy := kb.IAdd(kb.IMul(kb.WGIdY(), kb.C16), ty)

	kb.If(kb.LogAnd(kb.ULt(oy, oH), kb.ULt(ox0, oW)), func() {
		oWHalf := kb.Shr(oW, kb.C1)
		iH1 := kb.ISub(iH, kb.C1)
		iW1 := kb.ISub(iW, kb.C1)
		oH1 := kb.ISub(oH, kb.C1)
		oW1 := kb.ISub(oW, kb.C1)
		scaleY := kb.Select(kb.TF32, kb.UGt(oH, kb.C1), kb.FDiv(kb.U32ToF32(iH1), kb.U32ToF32(oH1)), kb.CF0)
		scaleX := kb.Select(kb.TF32, kb.UGt(oW, kb.C1), kb.FDiv(kb.U32ToF32(iW1), kb.U32ToF32(oW1)), kb.CF0)

		fy := kb.FMul(kb.U32ToF32(oy), scaleY)
		y0f := kb.Floor(fy)
		dy := kb.FSub(fy, y0f)
		y0 := kb.S32ToU32(kb.FToS32(y0f))
		y1 := kb.UMin(kb.IAdd(y0, kb.C1), iH1)

		xBase := kb.IMul(c, kb.IMul(iH, iW))
		r0 := kb.IAdd(xBase, kb.IMul(y0, iW))
		r1 := kb.IAdd(xBase, kb.IMul(y1, iW))

		sampleX := func(ox uint32) uint32 {
			fx := kb.FMul(kb.U32ToF32(ox), scaleX)
			x0f := kb.Floor(fx)
			dx := kb.FSub(fx, x0f)
			x0 := kb.S32ToU32(kb.FToS32(x0f))
			x1 := kb.UMin(kb.IAdd(x0, kb.C1), iW1)
			v00 := kb.UnpackFP16Low(kb.LoadU16AsU32(xBufU16, kb.IAdd(r0, x0)))
			v01 := kb.UnpackFP16Low(kb.LoadU16AsU32(xBufU16, kb.IAdd(r0, x1)))
			v10 := kb.UnpackFP16Low(kb.LoadU16AsU32(xBufU16, kb.IAdd(r1, x0)))
			v11 := kb.UnpackFP16Low(kb.LoadU16AsU32(xBufU16, kb.IAdd(r1, x1)))
			top := kb.FAdd(v00, kb.FMul(kb.FSub(v01, v00), dx))
			bot := kb.FAdd(v10, kb.FMul(kb.FSub(v11, v10), dx))
			return kb.FAdd(top, kb.FMul(kb.FSub(bot, top), dy))
		}
		p0 := sampleX(ox0)
		p1 := sampleX(kb.IAdd(ox0, kb.C1))
		dstIdx := kb.IAdd(kb.IMul(c, kb.IMul(oH, oWHalf)), kb.IAdd(kb.IMul(oy, oWHalf), oxPair))
		kb.StoreU32(yBufU32, dstIdx, kb.PackHalf2x16(p0, p1))
	})
	return kb.EndMain()
}
