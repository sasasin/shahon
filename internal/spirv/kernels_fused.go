package spirv

import "math"

// ContigBinPC is the push-constant layout for BuildContiguousBinOp (32 bytes).
type ContigBinPC struct {
	AddrA   uint64
	AddrB   uint64
	AddrOut uint64
	N       uint32
	Pad0    uint32
}

// BuildContiguousBinOp generates a zero-division 1D elementwise binary FP32 kernel.
// Supported ops: "add", "sub", "mul", "div".
// Dispatch: gx = (N+255)/256, gy = 1, gz = 1.
func BuildContiguousBinOp(op string) []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	aBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	oBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	n := kb.LoadPC(3, kb.TU32)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, n), func() {
		va := kb.LoadF32(aBuf, gid)
		vb := kb.LoadF32(bBuf, gid)
		var res uint32
		switch op {
		case "add":
			res = kb.FAdd(va, vb)
		case "sub":
			res = kb.FSub(va, vb)
		case "mul":
			res = kb.FMul(va, vb)
		case "div":
			res = kb.FDiv(va, vb)
		default:
			panic("unknown contiguous binary op: " + op)
		}
		kb.StoreF32(oBuf, gid, res)
	})
	return kb.EndMain()
}

// BuildContiguousBinOpVec4 generates a 128-bit LoadVec4F32/StoreVec4F32 contiguous binary kernel
// for "add" or "mul" (requires N % 4 == 0 and 16B-aligned buffers).
// Dispatch: gx = (N/4 + 255)/256, gy = 1, gz = 1, local_size_x = 256.
func BuildContiguousBinOpVec4(op string) []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	aV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	bV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	oV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(2, kb.TU64))
	n4 := kb.Shr(kb.LoadPC(3, kb.TU32), kb.C2)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, n4), func() {
		va := kb.LoadVec4F32(aV4, gid)
		vb := kb.LoadVec4F32(bV4, gid)
		var r [4]uint32
		for i := uint32(0); i < 4; i++ {
			ea := kb.Extract(kb.TF32, va, i)
			eb := kb.Extract(kb.TF32, vb, i)
			switch op {
			case "add":
				r[i] = kb.FAdd(ea, eb)
			case "mul":
				r[i] = kb.FMul(ea, eb)
			default:
				panic("unsupported vec4 binary op: " + op)
			}
		}
		out := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, kb.TVec4F32, out, r[0], r[1], r[2], r[3])
		kb.StoreVec4F32(oV4, gid, out)
	})
	return kb.EndMain()
}

// BcastInnerAddV4PC is the push-constant layout for BuildBroadcastInnerAddVec4 (32 bytes).
// Computes out[i] = a[i] + b[i % InnerV4] over vec4<f32> elements.
type BcastInnerAddV4PC struct {
	AddrA   uint64
	AddrB   uint64
	AddrOut uint64
	TotalV4 uint32
	InnerV4 uint32
}

// BuildBroadcastInnerAddVec4 adds a contiguous inner-broadcast tensor (e.g. [1, S, D] pos_emb)
// to [B, S, D] using 128-bit LoadVec4F32/StoreVec4F32 without subgroup ops (W/SM=32).
// Dispatch: gx = (TotalV4 + 255)/256, gy = 1, gz = 1, local_size_x = 256.
func BuildBroadcastInnerAddVec4() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	aV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	bV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	oV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(2, kb.TU64))
	totalV4 := kb.LoadPC(3, kb.TU32)
	innerV4 := kb.LoadPC(4, kb.TU32)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, totalV4), func() {
		va := kb.LoadVec4F32(aV4, gid)
		vb := kb.LoadVec4F32(bV4, kb.UMod(gid, innerV4))
		var r [4]uint32
		for i := uint32(0); i < 4; i++ {
			r[i] = kb.FAdd(kb.Extract(kb.TF32, va, i), kb.Extract(kb.TF32, vb, i))
		}
		out := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, kb.TVec4F32, out, r[0], r[1], r[2], r[3])
		kb.StoreVec4F32(oV4, gid, out)
	})
	return kb.EndMain()
}

// ChannelMulPC is the push-constant layout for BuildChannelMul (32 bytes).
type ChannelMulPC struct {
	AddrX     uint64
	AddrScale uint64
	AddrY     uint64
	C         uint32
	HW        uint32
}

// BuildChannelMul computes y[c, hw] = x[c, hw] * scale[c] with zero integer division.
// Dispatch: gx = (HW+255)/256, gy = C, gz = 1, local_size_x = 256.
func BuildChannelMul() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	sBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	c := kb.WGIdY()
	hwDim := kb.LoadPC(4, kb.TU32)
	hw := kb.GIdX()

	kb.If(kb.ULt(hw, hwDim), func() {
		idx := kb.IAdd(kb.IMul(c, hwDim), hw)
		x := kb.LoadF32(xBuf, idx)
		s := kb.LoadF32(sBuf, c)
		kb.StoreF32(yBuf, idx, kb.FMul(x, s))
	})
	return kb.EndMain()
}

// BuildChannelMulVec4 computes y[c, hw] = x[c, hw] * scale[c] with 128-bit LoadVec4F32/StoreVec4F32
// (requires HW % 4 == 0 and 16B-aligned X/Y).
// Dispatch: gx = (HW/4 + 255)/256, gy = C, gz = 1, local_size_x = 256.
func BuildChannelMulVec4() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	sBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	yV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(2, kb.TU64))
	c := kb.WGIdY()
	hw4 := kb.Shr(kb.LoadPC(4, kb.TU32), kb.C2)
	q := kb.GIdX()

	kb.If(kb.ULt(q, hw4), func() {
		idx := kb.IAdd(kb.IMul(c, hw4), q)
		xv := kb.LoadVec4F32(xV4, idx)
		s := kb.LoadF32(sBuf, c)
		r0 := kb.FMul(kb.Extract(kb.TF32, xv, 0), s)
		r1 := kb.FMul(kb.Extract(kb.TF32, xv, 1), s)
		r2 := kb.FMul(kb.Extract(kb.TF32, xv, 2), s)
		r3 := kb.FMul(kb.Extract(kb.TF32, xv, 3), s)
		out := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, kb.TVec4F32, out, r0, r1, r2, r3)
		kb.StoreVec4F32(yV4, idx, out)
	})
	return kb.EndMain()
}

// BuildChannelAffineVec4 computes y[c, hw] = act(x[c, hw] * scale[c] + bias[c]) with 128-bit loads/stores
// and a 2D (HW/4, C) grid eliminating integer division (requires HW % 4 == 0 and 16B-aligned X/Y).
// Dispatch: gx = (HW/4 + 255)/256, gy = C, gz = 1, local_size_x = 256.
func BuildChannelAffineVec4() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	sBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(3, kb.TU64))
	c := kb.WGIdY()
	hw4 := kb.Shr(kb.LoadPC(5, kb.TU32), kb.C2)
	actMode := kb.LoadPC(6, kb.TU32)
	q := kb.GIdX()

	kb.If(kb.ULt(q, hw4), func() {
		idx := kb.IAdd(kb.IMul(c, hw4), q)
		xv := kb.LoadVec4F32(xV4, idx)
		s := kb.LoadF32(sBuf, c)
		b := kb.LoadF32(bBuf, c)
		r0 := kb.applyActivation(kb.FMA(kb.Extract(kb.TF32, xv, 0), s, b), actMode)
		r1 := kb.applyActivation(kb.FMA(kb.Extract(kb.TF32, xv, 1), s, b), actMode)
		r2 := kb.applyActivation(kb.FMA(kb.Extract(kb.TF32, xv, 2), s, b), actMode)
		r3 := kb.applyActivation(kb.FMA(kb.Extract(kb.TF32, xv, 3), s, b), actMode)
		out := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, kb.TVec4F32, out, r0, r1, r2, r3)
		kb.StoreVec4F32(yV4, idx, out)
	})
	return kb.EndMain()
}

// BuildReduceMeanHWVec4 reduces [1, C, H, W] -> [1, C, 1, 1] using 128-bit LoadVec4F32
// and a single Wave32 subgroup add (zero LDS, zero barriers).
// Requires HW % 4 == 0 and 16B-aligned X.
// Dispatch: gx = C, gy = 1, gz = 1, local_size_x = 32, reqSubgroupSize = 32.
func BuildReduceMeanHWVec4() []uint32 {
	const localX = 32
	kb := NewKernelBuilder(localX, []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 20}, true)
	kb.BeginMain(localX)

	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	HW := kb.LoadPC(3, kb.TU32)
	hw4 := kb.Shr(HW, kb.C2)
	c := kb.WGIdX()
	lane := kb.SubLane()
	base := kb.IMul(c, hw4)
	c32 := kb.C32

	sum := kb.ForU32Accum(lane, hw4, c32, kb.CF0, func(i, acc uint32) uint32 {
		v := kb.LoadVec4F32(xV4, kb.IAdd(base, i))
		s01 := kb.FAdd(kb.Extract(kb.TF32, v, 0), kb.Extract(kb.TF32, v, 1))
		s23 := kb.FAdd(kb.Extract(kb.TF32, v, 2), kb.Extract(kb.TF32, v, 3))
		return kb.FAdd(acc, kb.FAdd(s01, s23))
	})
	total := kb.SubgroupFAdd(sum)
	kb.If(kb.IEq(lane, kb.C0), func() {
		kb.StoreF32(yBuf, c, kb.FDiv(total, kb.U32ToF32(HW)))
	})
	return kb.EndMain()
}

// FastCopyPC is the push-constant layout for BuildFastCopy (24 bytes).
type FastCopyPC struct {
	AddrSrc  uint64
	AddrDst  uint64
	CountU32 uint32
	Pad0     uint32
}

// BuildFastCopy copies CountU32 32-bit words from AddrSrc to AddrDst on the compute queue,
// avoiding transfer-stage CmdBarrierAll syncs for Concat.
// Dispatch: gx = (CountU32+255)/256, gy = 1, gz = 1.
func BuildFastCopy() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 20}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	srcBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	dstBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
	count := kb.LoadPC(2, kb.TU32)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, count), func() {
		kb.StoreU32(dstBuf, gid, kb.LoadU32(srcBuf, gid))
	})
	return kb.EndMain()
}

// BuildFastCopyVec4 copies CountU32 32-bit words using 128-bit LoadVec4U32/StoreVec4U32
// (requires CountU32 % 4 == 0 and 16B-aligned src/dst).
// Dispatch: gx = (CountU32/4 + 255)/256, gy = 1, gz = 1, local_size_x = 256.
func BuildFastCopyVec4() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 20}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	srcV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64))
	dstV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(1, kb.TU64))
	cnt4 := kb.Shr(kb.LoadPC(2, kb.TU32), kb.C2)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, cnt4), func() {
		kb.StoreVec4U32(dstV4, gid, kb.LoadVec4U32(srcV4, gid))
	})
	return kb.EndMain()
}

// SoftmaxTopK5PC is the push-constant layout for BuildSoftmaxTopK5 (32 bytes).
type SoftmaxTopK5PC struct {
	AddrIn      uint64 // [Rows, D] float32 logits
	AddrOutIdx  uint64 // [Rows, 5] uint32 indices
	AddrOutProb uint64 // [Rows, 5] float32 probs
	Rows        uint32
	D           uint32
}

// BuildSoftmaxTopK5 computes pruned softmax (cutoff = max - 25) and extracts the top-5
// (index, probability) pairs per row using one Wave32 subgroup per row.
// Tie-breaks match CPU softmaxTopK5 (smallest column index wins).
// Dispatch: gx = Rows, gy = 1, gz = 1, local_size_x = 32, reqSubgroupSize = 32.
func BuildSoftmaxTopK5() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(32, types, offsets, true)
	kb.BeginMain(32)

	inBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	outIdxBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
	outProbBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	D := kb.LoadPC(4, kb.TU32)

	row := kb.WGIdX()
	lane := kb.LocalIdx()
	base := kb.IMul(row, D)
	c5 := kb.M.ConstantU32(kb.TU32, 5)
	c32 := kb.C32
	cMaxU32 := kb.M.ConstantU32(kb.TU32, 0xFFFFFFFF)
	negInf := kb.M.ConstantF32(kb.TF32, float32(math.Inf(-1)))
	c25 := kb.M.ConstantF32(kb.TF32, 25.0)

	// Pass 1: row max.
	localMax := kb.ForU32Accum(lane, D, c32, negInf, func(j, acc uint32) uint32 {
		return kb.FMax(acc, kb.LoadF32(inBuf, kb.IAdd(base, j)))
	})
	rowMax := kb.SubgroupFMax(localMax)
	allNegInf := kb.FEq(rowMax, negInf)
	safeMax := kb.Select(kb.TF32, allNegInf, kb.CF0, rowMax)
	cut := kb.FSub(safeMax, c25)

	// Pass 2: pruned exp sum.
	localSum := kb.ForU32Accum(lane, D, c32, kb.CF0, func(j, acc uint32) uint32 {
		v := kb.LoadF32(inBuf, kb.IAdd(base, j))
		keep := kb.LogAnd(kb.LogNot(allNegInf), kb.FGt(v, cut))
		safeV := kb.Select(kb.TF32, keep, v, safeMax)
		e := kb.Select(kb.TF32, keep, kb.Exp(kb.FSub(safeV, safeMax)), kb.CF0)
		return kb.FAdd(acc, e)
	})
	rowSum := kb.SubgroupFAdd(localSum)
	validRow := kb.LogAnd(kb.LogNot(allNegInf), kb.FGt(rowSum, kb.CF0))
	invSum := kb.Select(kb.TF32, validRow, kb.FDiv(kb.CF1, rowSum), kb.CF0)

	// Pass 3: extract top-5 with smallest-index tie-breaking.
	var picked [5]uint32
	bestV := kb.DeclareLocal(kb.TF32)
	bestIdx := kb.DeclareLocal(kb.TU32)
	rowOutBase := kb.IMul(row, c5)

	for k := uint32(0); k < 5; k++ {
		kb.StoreLocal(bestV, negInf)
		kb.StoreLocal(bestIdx, cMaxU32)
		kb.ForU32(lane, D, c32, func(j uint32) {
			var skip uint32
			for p := uint32(0); p < k; p++ {
				eq := kb.IEq(j, picked[p])
				if p == 0 {
					skip = eq
				} else {
					skip = kb.LogOr(skip, eq)
				}
			}
			v := kb.LoadF32(inBuf, kb.IAdd(base, j))
			curBetter := kb.FGt(v, kb.LoadLocal(kb.TF32, bestV))
			if k > 0 {
				curBetter = kb.LogAnd(kb.LogNot(skip), curBetter)
			}
			kb.If(curBetter, func() {
				kb.StoreLocal(bestV, v)
				kb.StoreLocal(bestIdx, j)
			})
		})
		curV := kb.LoadLocal(kb.TF32, bestV)
		curIdx := kb.LoadLocal(kb.TU32, bestIdx)
		topV := kb.SubgroupFMax(curV)
		isTie := kb.LogAnd(kb.FEq(curV, topV), kb.INe(curIdx, cMaxU32))
		tieIdx := kb.Select(kb.TU32, isTie, curIdx, cMaxU32)
		winIdx := kb.SubgroupUMin(tieIdx)
		picked[k] = winIdx

		kb.If(kb.IEq(lane, kb.C0), func() {
			hasWin := kb.LogAnd(validRow, kb.INe(winIdx, cMaxU32))
			safeTop := kb.Select(kb.TF32, hasWin, topV, safeMax)
			prob := kb.Select(kb.TF32, hasWin, kb.FMul(kb.Exp(kb.FSub(safeTop, safeMax)), invSum), kb.CF0)
			idxOut := kb.Select(kb.TU32, hasWin, winIdx, kb.C0)
			off := kb.IAdd(rowOutBase, kb.M.ConstantU32(kb.TU32, k))
			kb.StoreU32(outIdxBuf, off, idxOut)
			kb.StoreF32(outProbBuf, off, prob)
		})
	}
	return kb.EndMain()
}

// UnpackBGRU8PC is the push-constant layout for BuildUnpackBGRU8ToCHWF32 (32 bytes).
type UnpackBGRU8PC struct {
	AddrSrcU8  uint64 // packed uint8 HWC BGR bytes (size >= NumPix*3, padded to 4B)
	AddrDstF32 uint64 // [3, NumPix] float32 CHW
	AddrLUT    uint64 // [256] float32 exact b/255.0 lookup table
	NumPix     uint32
	Pad0       uint32
}

// BuildUnpackBGRU8ToCHWF32 unpacks HWC uint8 BGR pixels into normalized CHW float32 planes
// using an LDS-cached 256-entry IEEE-754 LUT so outputs match CPU u8NormLUT bit-for-bit
// (Vulkan allows 2.5 ULP error on OpFDiv).
// Dispatch: gx = (NumPix+255)/256, gy = 1, gz = 1, local_size_x = 256.
func BuildUnpackBGRU8ToCHWF32() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28}
	kb := NewKernelBuilder(256, types, offsets, false)
	smemLUT, ptrLUT := kb.DeclareWorkgroupF32(256)
	kb.BeginMain(256)

	srcBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	dstBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	lutBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	numPix := kb.LoadPC(3, kb.TU32)
	c255u := kb.M.ConstantU32(kb.TU32, 255)

	lid := kb.LocalIdx()
	kb.StoreSharedF32(smemLUT, ptrLUT, lid, kb.LoadF32(lutBuf, lid))
	kb.WorkgroupBarrier()

	loadByte := func(byteOff uint32) uint32 {
		w := kb.LoadU32(srcBuf, kb.Shr(byteOff, kb.C2))
		shift := kb.Shl(kb.BitAnd(byteOff, kb.C3), kb.C3)
		return kb.BitAnd(kb.Shr(w, shift), c255u)
	}

	pix := kb.GIdX()
	kb.If(kb.ULt(pix, numPix), func() {
		b0 := kb.IMul(pix, kb.C3)
		vb := kb.LoadSharedF32(smemLUT, ptrLUT, loadByte(b0))
		vg := kb.LoadSharedF32(smemLUT, ptrLUT, loadByte(kb.IAdd(b0, kb.C1)))
		vr := kb.LoadSharedF32(smemLUT, ptrLUT, loadByte(kb.IAdd(b0, kb.C2)))
		kb.StoreF32(dstBuf, pix, vb)
		kb.StoreF32(dstBuf, kb.IAdd(numPix, pix), vg)
		kb.StoreF32(dstBuf, kb.IAdd(kb.Shl(numPix, kb.C1), pix), vr)
	})
	return kb.EndMain()
}

// PackDetPeaksPC is the push-constant layout for BuildPackDetectorPeaks (72 bytes).
type PackDetPeaksPC struct {
	AddrHeatmap uint64 // [10, MapPlane] float32 (peak channel is ch=1)
	AddrFeature uint64 // [FeatDim, MapPlane] float32
	AddrCutOff  uint64 // [1] float32 threshold
	AddrOutMeta uint64 // [2] uint32: [0]=totalCount, [1]=storedCount
	AddrOutIdx  uint64 // [MaxPeaks] uint32 ascending pixel indices j
	AddrOutFeat uint64 // [MaxPeaks, FeatDim] float32 contiguous per peak
	AddrOutReg  uint64 // [MaxPeaks, 10] float32 all heatmap channels per peak
	MapPlane    uint32
	FeatDim     uint32
	MaxPeaks    uint32 // <= 1024
	Pad0        uint32
}

// BuildPackDetectorPeaks compacts TextDetector peak pixel indices (with a conservative 1e-4
// margin below cutOff so CPU performs exact float64 thresholding) in ascending index order
// and gathers their feature vectors and 10 heatmap channels contiguously on the GPU.
// Dispatch: gx = 1, gy = 1, gz = 1, local_size_x = 256, reqSubgroupSize = 32.
func BuildPackDetectorPeaks() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 40, 48, 56, 60, 64, 68}
	kb := NewKernelBuilder(256, types, offsets, true)
	smemSub, ptrSub := kb.DeclareWorkgroupU32(8)
	smemIdx, ptrIdx := kb.DeclareWorkgroupU32(1024)
	kb.BeginMain(256)

	hmBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	featBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	cutBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	metaBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(3, kb.TU64))
	outIdxBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(4, kb.TU64))
	outFeatBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(5, kb.TU64))
	outRegBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(6, kb.TU64))
	mapPlane := kb.LoadPC(7, kb.TU32)
	featDim := kb.LoadPC(8, kb.TU32)
	maxPeaksRaw := kb.LoadPC(9, kb.TU32)

	c10 := kb.M.ConstantU32(kb.TU32, 10)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c1024 := kb.M.ConstantU32(kb.TU32, 1024)
	cLo := kb.M.ConstantF32(kb.TF32, -80.0)
	cHi := kb.M.ConstantF32(kb.TF32, 80.0)
	cMargin := kb.M.ConstantF32(kb.TF32, 1e-4)

	maxPeaks := kb.UMin(maxPeaksRaw, c1024)
	cutOff := kb.FSub(kb.LoadF32(cutBuf, kb.C0), cMargin)

	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)

	totalCount := kb.DeclareLocal(kb.TU32)
	kb.StoreLocal(totalCount, kb.C0)

	// Pass 1: scan peak channel in ascending order with subgroup+workgroup prefix sum.
	kb.ForU32(kb.C0, mapPlane, c256, func(base uint32) {
		j := kb.IAdd(base, lid)
		inRange := kb.ULt(j, mapPlane)
		isPeakV := kb.DeclareLocal(kb.TU32)
		kb.StoreLocal(isPeakV, kb.C0)
		kb.If(inRange, func() {
			logit := kb.LoadF32(hmBuf, kb.IAdd(mapPlane, j))
			xc := kb.FClamp(logit, cLo, cHi)
			pk := kb.FDiv(kb.CF1, kb.FAdd(kb.CF1, kb.Exp(kb.FNeg(xc))))
			kb.StoreLocal(isPeakV, kb.Select(kb.TU32, kb.FGt(pk, cutOff), kb.C1, kb.C0))
		})
		flag := kb.LoadLocal(kb.TU32, isPeakV)
		subExcl := kb.SubgroupExclusiveAddU32(flag)
		subSum := kb.SubgroupUAdd(flag)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedU32(smemSub, ptrSub, subID, subSum)
		})
		kb.WorkgroupBarrier()

		chunkTotal := kb.C0
		chunkPrefix := kb.C0
		for k := uint32(0); k < 8; k++ {
			ck := kb.M.ConstantU32(kb.TU32, k)
			v := kb.LoadSharedU32(smemSub, ptrSub, ck)
			chunkTotal = kb.IAdd(chunkTotal, v)
			chunkPrefix = kb.IAdd(chunkPrefix, kb.Select(kb.TU32, kb.ULt(ck, subID), v, kb.C0))
		}
		curTotal := kb.LoadLocal(kb.TU32, totalCount)
		slot := kb.IAdd(curTotal, kb.IAdd(chunkPrefix, subExcl))
		kb.If(kb.LogAnd(kb.INe(flag, kb.C0), kb.ULt(slot, maxPeaks)), func() {
			kb.StoreSharedU32(smemIdx, ptrIdx, slot, j)
			kb.StoreU32(outIdxBuf, slot, j)
		})
		kb.StoreLocal(totalCount, kb.IAdd(curTotal, chunkTotal))
		kb.WorkgroupBarrier()
	})

	// Pass 2: gather feature vectors [stored, FeatDim] and heatmap channels [stored, 10].
	finalTotal := kb.LoadLocal(kb.TU32, totalCount)
	stored := kb.UMin(finalTotal, maxPeaks)
	totalFeat := kb.IMul(stored, featDim)
	kb.ForU32(lid, totalFeat, c256, func(t uint32) {
		p := kb.UDiv(t, featDim)
		c := kb.UMod(t, featDim)
		j := kb.LoadSharedU32(smemIdx, ptrIdx, p)
		kb.StoreF32(outFeatBuf, t, kb.LoadF32(featBuf, kb.IAdd(kb.IMul(c, mapPlane), j)))
	})
	totalReg := kb.IMul(stored, c10)
	kb.ForU32(lid, totalReg, c256, func(t uint32) {
		p := kb.UDiv(t, c10)
		c := kb.UMod(t, c10)
		j := kb.LoadSharedU32(smemIdx, ptrIdx, p)
		kb.StoreF32(outRegBuf, t, kb.LoadF32(hmBuf, kb.IAdd(kb.IMul(c, mapPlane), j)))
	})
	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.StoreU32(metaBuf, kb.C0, finalTotal)
		kb.StoreU32(metaBuf, kb.C1, stored)
	})
	return kb.EndMain()
}
