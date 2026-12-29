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

// PackDetPeaksPC is the push-constant layout for BuildPackDetectorPeaks (64 bytes).
type PackDetPeaksPC struct {
	AddrHeatmap uint64 // [10, MapPlane] float32 (peak channel is ch=1)
	AddrFeature uint64 // [FeatDim, MapPlane] float32
	AddrCutOff  uint64 // [1] float32 threshold
	AddrOutMeta uint64 // [2] uint32: [0]=totalCount, [1]=storedCount
	AddrOutIdx  uint64 // [MaxPeaks] uint32 ascending pixel indices j
	AddrOutFeat uint64 // [MaxPeaks, FeatDim] float32 contiguous per peak
	MapPlane    uint32
	FeatDim     uint32
	MaxPeaks    uint32 // <= 1024
	Pad0        uint32
}

// BuildPackDetectorPeaks compacts TextDetector peak pixel indices (with a conservative 1e-4
// margin below cutOff so CPU performs exact float64 thresholding) in ascending index order
// and gathers their feature vectors contiguously on the GPU.
// Dispatch: gx = 1, gy = 1, gz = 1, local_size_x = 256, reqSubgroupSize = 32.
func BuildPackDetectorPeaks() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 40, 48, 52, 56, 60}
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
	mapPlane := kb.LoadPC(6, kb.TU32)
	featDim := kb.LoadPC(7, kb.TU32)
	maxPeaksRaw := kb.LoadPC(8, kb.TU32)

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

	// Pass 2: gather feature vectors contiguously into [stored, FeatDim].
	finalTotal := kb.LoadLocal(kb.TU32, totalCount)
	stored := kb.UMin(finalTotal, maxPeaks)
	totalFeat := kb.IMul(stored, featDim)
	kb.ForU32(lid, totalFeat, c256, func(t uint32) {
		p := kb.UDiv(t, featDim)
		c := kb.UMod(t, featDim)
		j := kb.LoadSharedU32(smemIdx, ptrIdx, p)
		kb.StoreF32(outFeatBuf, t, kb.LoadF32(featBuf, kb.IAdd(kb.IMul(c, mapPlane), j)))
	})
	kb.If(kb.IEq(lid, kb.C0), func() {
		kb.StoreU32(metaBuf, kb.C0, finalTotal)
		kb.StoreU32(metaBuf, kb.C1, stored)
	})
	return kb.EndMain()
}
