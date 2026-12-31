package spirv

// RowGEMVF16PC is the push-constant layout for BuildRowGEMVF16 (48 bytes).
// Computes C[0, n] = sum_k A[0, k] * B[k, n] (+ bias[0]) with FP16 A/B and FP32 C.
type RowGEMVF16PC struct {
	AddrA    uint64
	AddrB    uint64
	AddrBias uint64
	AddrC    uint64
	N        uint32
	KPad     uint32
	NPad     uint32
	HasBias  uint32
	ActMode  uint32
	Pad0     uint32
}

// GEMVPC is the push-constant layout for BuildGEMV (48 bytes).
type GEMVPC struct {
	AddrA    uint64
	AddrX    uint64
	AddrBias uint64
	AddrY    uint64
	M        uint32
	K        uint32
	HasBias  uint32
	ActMode  uint32
}

// CastF16PadPC is the push-constant layout for BuildCastF32ToF16Pad (40 bytes).
// Converts [Batch, Rows, Cols] FP32 -> [Batch, RowsPad, ColsPad] FP16 (ColsPad must be even).
type CastF16PadPC struct {
	AddrSrc uint64
	AddrDst uint64
	Rows    uint32
	Cols    uint32
	RowsPad uint32
	ColsPad uint32
	Batch   uint32
	Pad0    uint32
}

// BuildCastF32ToF16Pad converts [Batch, Rows, Cols] FP32 -> [Batch, RowsPad, ColsPad] FP16.
// Dispatch: gx = (RowsPad*(ColsPad/2) + 255) / 256, gy = Batch, gz = 1.
func BuildCastF32ToF16Pad() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 20, 24, 28, 32, 36}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	srcBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	dstBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
	rows := kb.LoadPC(2, kb.TU32)
	cols := kb.LoadPC(3, kb.TU32)
	rowsPad := kb.LoadPC(4, kb.TU32)
	colsPad := kb.LoadPC(5, kb.TU32)
	b := kb.WGIdY()

	colsPadHalf := kb.Shr(colsPad, kb.C1)
	totalPairs := kb.IMul(rowsPad, colsPadHalf)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, totalPairs), func() {
		r := kb.UDiv(gid, colsPadHalf)
		cPair := kb.UMod(gid, colsPadHalf)
		c0 := kb.Shl(cPair, kb.C1)
		c1 := kb.IAdd(c0, kb.C1)

		v0 := kb.DeclareLocal(kb.TF32)
		v1 := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(v0, kb.CF0)
		kb.StoreLocal(v1, kb.CF0)
		kb.If(kb.ULt(r, rows), func() {
			rowBase := kb.IAdd(kb.IMul(b, kb.IMul(rows, cols)), kb.IMul(r, cols))
			kb.If(kb.ULt(c0, cols), func() {
				kb.StoreLocal(v0, kb.LoadF32(srcBuf, kb.IAdd(rowBase, c0)))
			})
			kb.If(kb.ULt(c1, cols), func() {
				kb.StoreLocal(v1, kb.LoadF32(srcBuf, kb.IAdd(rowBase, c1)))
			})
		})
		dstIdx := kb.IAdd(kb.IMul(b, totalPairs), gid)
		kb.StoreU32(dstBuf, dstIdx, kb.PackHalf2x16(kb.LoadLocal(kb.TF32, v0), kb.LoadLocal(kb.TF32, v1)))
	})
	return kb.EndMain()
}

// BuildCastF32ToF16PadVec4 converts [Batch, Rows, Cols] FP32 -> [Batch, RowsPad, ColsPad] FP16
// using 128-bit LoadVec4F32 and 64-bit StoreU64 in a 1D flat grid (zero wasted threads for small ColsPad).
// Requires Cols%4==0, ColsPad%8==0, 16B-aligned src, 8B-aligned dst.
// Dispatch: gx = (RowsPad*(ColsPad/4) + 255)/256, gy = Batch, gz = 1, local_size_x = 256.
func BuildCastF32ToF16PadVec4() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 20, 24, 28, 32, 36}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	srcV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	dstU64 := kb.U64ToBuf(kb.PtrBufU64, kb.LoadPC(1, kb.TU64))
	rows := kb.LoadPC(2, kb.TU32)
	cols := kb.LoadPC(3, kb.TU32)
	rowsPad := kb.LoadPC(4, kb.TU32)
	colsPad := kb.LoadPC(5, kb.TU32)

	gid := kb.GIdX()
	b := kb.WGIdY()
	colsPadQ := kb.Shr(colsPad, kb.C2)
	colsQ := kb.Shr(cols, kb.C2)
	totalQ := kb.IMul(rowsPad, colsPadQ)
	c32U64 := kb.M.ConstantU64(kb.TU64, 32)
	c0U64 := kb.M.ConstantU64(kb.TU64, 0)

	kb.If(kb.ULt(gid, totalQ), func() {
		r := kb.UDiv(gid, colsPadQ)
		cQuad := kb.UMod(gid, colsPadQ)
		outIdx := kb.IAdd(kb.IMul(b, totalQ), gid)
		packed := kb.DeclareLocal(kb.TU64)
		kb.StoreLocal(packed, c0U64)
		kb.If(kb.LogAnd(kb.ULt(r, rows), kb.ULt(cQuad, colsQ)), func() {
			inIdx := kb.IAdd(kb.IMul(kb.IAdd(kb.IMul(b, rows), r), colsQ), cQuad)
			v4 := kb.LoadVec4F32(srcV4, inIdx)
			lo := kb.PackHalf2x16(kb.Extract(kb.TF32, v4, 0), kb.Extract(kb.TF32, v4, 1))
			hi := kb.PackHalf2x16(kb.Extract(kb.TF32, v4, 2), kb.Extract(kb.TF32, v4, 3))
			kb.StoreLocal(packed, kb.BinOp(OpBitwiseOr, kb.TU64, kb.U32ToU64(lo), kb.ShlU64(kb.U32ToU64(hi), c32U64)))
		})
		kb.StoreU64(dstU64, outIdx, kb.LoadLocal(kb.TU64, packed))
	})
	return kb.EndMain()
}

// BuildRowGEMVF16 generates a coalesced M == 1 row-vector-matrix product over FP16 A/B -> FP32 C.
// Dispatch: gx = (N+255)/256, gy = 1, gz = 1, local_size_x = 256.
func BuildRowGEMVF16() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	aBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	cBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	N := kb.LoadPC(4, kb.TU32)
	KPad := kb.LoadPC(5, kb.TU32)
	NPad := kb.LoadPC(6, kb.TU32)
	hasBias := kb.LoadPC(7, kb.TU32)
	actMode := kb.LoadPC(8, kb.TU32)

	n := kb.GIdX()
	kb.If(kb.ULt(n, N), func() {
		nPair := kb.Shr(n, kb.C1)
		isHi := kb.INe(kb.BitAnd(n, kb.C1), kb.C0)
		nPadHalf := kb.Shr(NPad, kb.C1)
		kPadHalf := kb.Shr(KPad, kb.C1)

		sum := kb.ForU32Accum(kb.C0, kPadHalf, kb.C1, kb.CF0, func(kp, acc uint32) uint32 {
			a0, a1 := kb.unpackHalf2(kb.LoadU32(aBuf, kp))
			k0 := kb.Shl(kp, kb.C1)
			r0 := kb.IAdd(kb.IMul(k0, nPadHalf), nPair)
			r1 := kb.IAdd(r0, nPadHalf)
			b0l, b0h := kb.unpackHalf2(kb.LoadU32(bBuf, r0))
			b1l, b1h := kb.unpackHalf2(kb.LoadU32(bBuf, r1))
			b0 := kb.Select(kb.TF32, isHi, b0h, b0l)
			b1 := kb.Select(kb.TF32, isHi, b1h, b1l)
			return kb.FMA(a1, b1, kb.FMA(a0, b0, acc))
		})
		accV := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(accV, sum)
		kb.If(kb.INe(hasBias, kb.C0), func() {
			kb.StoreLocal(accV, kb.FAdd(kb.LoadLocal(kb.TF32, accV), kb.LoadF32(biasBuf, kb.C0)))
		})
		kb.StoreF32(cBuf, n, kb.applyActivation(kb.LoadLocal(kb.TF32, accV), actMode))
	})
	return kb.EndMain()
}

// BuildGEMV generates a Wave32 subgroup-reduction FP32 GEMV kernel for N == 1 (e.g. SE blocks).
// Dispatch: gx = M, gy = 1, gz = 1, local_size_x = 64 (reqSubgroupSize = 32).
func BuildGEMV() []uint32 {
	const localX = 64
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(localX, types, offsets, true)
	smem, ptrS := kb.DeclareWorkgroupF32(2)
	kb.BeginMain(localX)

	aBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	M := kb.LoadPC(4, kb.TU32)
	K := kb.LoadPC(5, kb.TU32)
	hasBias := kb.LoadPC(6, kb.TU32)
	actMode := kb.LoadPC(7, kb.TU32)

	m := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	c64 := kb.M.ConstantU32(kb.TU32, 64)

	kb.If(kb.ULt(m, M), func() {
		rowBase := kb.IMul(m, K)
		part := kb.ForU32Accum(lid, K, c64, kb.CF0, func(k, acc uint32) uint32 {
			return kb.FMA(kb.LoadF32(aBuf, kb.IAdd(rowBase, k)), kb.LoadF32(xBuf, k), acc)
		})
		sSum := kb.SubgroupFAdd(part)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedF32(smem, ptrS, subID, sSum)
		})
	})
	kb.WorkgroupBarrier()
	kb.If(kb.LogAnd(kb.ULt(m, M), kb.IEq(lid, kb.C0)), func() {
		total := kb.FAdd(kb.LoadSharedF32(smem, ptrS, kb.C0), kb.LoadSharedF32(smem, ptrS, kb.C1))
		acc := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(acc, total)
		kb.If(kb.INe(hasBias, kb.C0), func() {
			kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(biasBuf, m)))
		})
		outV := kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode)
		kb.StoreF32(yBuf, m, outV)
	})
	return kb.EndMain()
}

// BuildGEMVVec4 generates a 128-bit LoadVec4F32 Wave32 subgroup-reduction GEMV kernel
// for N == 1 and K % 4 == 0 (16B-aligned A and X).
// Dispatch: gx = M, gy = 1, gz = 1, local_size_x = 256, reqSubgroupSize = 32.
func BuildGEMVVec4() []uint32 {
	const localX = 256
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(localX, types, offsets, true)
	smem, ptrS := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	aV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	M := kb.LoadPC(4, kb.TU32)
	K := kb.LoadPC(5, kb.TU32)
	hasBias := kb.LoadPC(6, kb.TU32)
	actMode := kb.LoadPC(7, kb.TU32)

	m := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	k4 := kb.Shr(K, kb.C2)

	kb.If(kb.ULt(m, M), func() {
		rowBase := kb.IMul(m, k4)
		part := kb.ForU32Accum(lid, k4, c256, kb.CF0, func(i, acc uint32) uint32 {
			av := kb.LoadVec4F32(aV4, kb.IAdd(rowBase, i))
			xv := kb.LoadVec4F32(xV4, i)
			a := kb.FMA(kb.Extract(kb.TF32, av, 0), kb.Extract(kb.TF32, xv, 0), acc)
			a = kb.FMA(kb.Extract(kb.TF32, av, 1), kb.Extract(kb.TF32, xv, 1), a)
			a = kb.FMA(kb.Extract(kb.TF32, av, 2), kb.Extract(kb.TF32, xv, 2), a)
			return kb.FMA(kb.Extract(kb.TF32, av, 3), kb.Extract(kb.TF32, xv, 3), a)
		})
		sSum := kb.SubgroupFAdd(part)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedF32(smem, ptrS, subID, sSum)
		})
	})
	kb.WorkgroupBarrier()
	kb.If(kb.LogAnd(kb.ULt(m, M), kb.IEq(lid, kb.C0)), func() {
		total := kb.LoadSharedF32(smem, ptrS, kb.C0)
		for k := uint32(1); k < 8; k++ {
			total = kb.FAdd(total, kb.LoadSharedF32(smem, ptrS, kb.M.ConstantU32(kb.TU32, k)))
		}
		acc := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(acc, total)
		kb.If(kb.INe(hasBias, kb.C0), func() {
			kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(biasBuf, m)))
		})
		kb.StoreF32(yBuf, m, kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
	})
	return kb.EndMain()
}

// BuildGEMVVec4Wave32 generates a single-wave 128-bit LoadVec4F32 GEMV kernel with
// zero LDS and zero barriers (ideal for N == 1 and small K <= 256, K % 4 == 0).
// Dispatch: gx = M, gy = 1, gz = 1, local_size_x = 32, reqSubgroupSize = 32.
func BuildGEMVVec4Wave32() []uint32 {
	const localX = 32
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(localX, types, offsets, true)
	kb.BeginMain(localX)

	aV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	M := kb.LoadPC(4, kb.TU32)
	K := kb.LoadPC(5, kb.TU32)
	hasBias := kb.LoadPC(6, kb.TU32)
	actMode := kb.LoadPC(7, kb.TU32)

	m := kb.WGIdX()
	lane := kb.SubLane()
	c32 := kb.C32
	k4 := kb.Shr(K, kb.C2)

	kb.If(kb.ULt(m, M), func() {
		rowBase := kb.IMul(m, k4)
		part := kb.ForU32Accum(lane, k4, c32, kb.CF0, func(i, acc uint32) uint32 {
			av := kb.LoadVec4F32(aV4, kb.IAdd(rowBase, i))
			xv := kb.LoadVec4F32(xV4, i)
			a := kb.FMA(kb.Extract(kb.TF32, av, 0), kb.Extract(kb.TF32, xv, 0), acc)
			a = kb.FMA(kb.Extract(kb.TF32, av, 1), kb.Extract(kb.TF32, xv, 1), a)
			a = kb.FMA(kb.Extract(kb.TF32, av, 2), kb.Extract(kb.TF32, xv, 2), a)
			return kb.FMA(kb.Extract(kb.TF32, av, 3), kb.Extract(kb.TF32, xv, 3), a)
		})
		total := kb.SubgroupFAdd(part)
		kb.If(kb.IEq(lane, kb.C0), func() {
			acc := kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(acc, total)
			kb.If(kb.INe(hasBias, kb.C0), func() {
				kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(biasBuf, m)))
			})
			kb.StoreF32(yBuf, m, kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
		})
	})
	return kb.EndMain()
}

// buildGEMVVec4F16 generates a 128-bit LoadVec4U32 (8 FP16 weights per load) GEMV kernel
// with FP32 activations and FP32 accumulation for N == 1 and K % 8 == 0.
// Uses LDS tree reduction without subgroup ops (avoids RADV's 96-VGPR subgroup floor -> W/SM=32).
//   - multiRow=false: 1 row/WG, local_size_x = 128 (for K > 256). Dispatch: gx = M.
//   - multiRow=true:  4 rows/WG (32 threads/row), local_size_x = 128 (for K <= 256). Dispatch: gx = (M+3)/4.
func buildGEMVVec4F16(multiRow bool) []uint32 {
	const localX = uint32(128)
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(localX, types, offsets, false)
	smem, ptrS := kb.DeclareWorkgroupF32(localX)
	kb.BeginMain(localX)

	aV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64))
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	M := kb.LoadPC(4, kb.TU32)
	K := kb.LoadPC(5, kb.TU32)
	hasBias := kb.LoadPC(6, kb.TU32)
	actMode := kb.LoadPC(7, kb.TU32)

	lid := kb.LocalIdx()
	k8 := kb.Shr(K, kb.C3)

	var m, start, step, lane uint32
	if multiRow {
		rowInWG := kb.Shr(lid, kb.C5) // 0..3
		lane = kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 31))
		m = kb.IAdd(kb.Shl(kb.WGIdX(), kb.C2), rowInWG)
		start = lane
		step = kb.C32
	} else {
		lane = lid
		m = kb.WGIdX()
		start = lid
		step = kb.M.ConstantU32(kb.TU32, localX)
	}

	part := kb.DeclareLocal(kb.TF32)
	kb.StoreLocal(part, kb.CF0)
	kb.If(kb.ULt(m, M), func() {
		rowBase := kb.IMul(m, k8)
		s := kb.ForU32Accum(start, k8, step, kb.CF0, func(i, acc uint32) uint32 {
			av := kb.LoadVec4U32(aV4, kb.IAdd(rowBase, i))
			i2 := kb.Shl(i, kb.C1)
			xv0 := kb.LoadVec4F32(xV4, i2)
			xv1 := kb.LoadVec4F32(xV4, kb.IAdd(i2, kb.C1))
			w0, w1 := kb.unpackHalf2(kb.Extract(kb.TU32, av, 0))
			w2, w3 := kb.unpackHalf2(kb.Extract(kb.TU32, av, 1))
			w4, w5 := kb.unpackHalf2(kb.Extract(kb.TU32, av, 2))
			w6, w7 := kb.unpackHalf2(kb.Extract(kb.TU32, av, 3))
			a := kb.FMA(w0, kb.Extract(kb.TF32, xv0, 0), acc)
			a = kb.FMA(w1, kb.Extract(kb.TF32, xv0, 1), a)
			a = kb.FMA(w2, kb.Extract(kb.TF32, xv0, 2), a)
			a = kb.FMA(w3, kb.Extract(kb.TF32, xv0, 3), a)
			a = kb.FMA(w4, kb.Extract(kb.TF32, xv1, 0), a)
			a = kb.FMA(w5, kb.Extract(kb.TF32, xv1, 1), a)
			a = kb.FMA(w6, kb.Extract(kb.TF32, xv1, 2), a)
			return kb.FMA(w7, kb.Extract(kb.TF32, xv1, 3), a)
		})
		kb.StoreLocal(part, s)
	})
	kb.StoreSharedF32(smem, ptrS, lid, kb.LoadLocal(kb.TF32, part))
	kb.WorkgroupBarrier()

	initStride := localX / 2
	if multiRow {
		initStride = 16
	}
	for stride := initStride; stride >= 1; stride >>= 1 {
		cs := kb.M.ConstantU32(kb.TU32, stride)
		kb.If(kb.ULt(lane, cs), func() {
			s := kb.FAdd(kb.LoadSharedF32(smem, ptrS, lid), kb.LoadSharedF32(smem, ptrS, kb.IAdd(lid, cs)))
			kb.StoreSharedF32(smem, ptrS, lid, s)
		})
		if stride > 1 {
			kb.WorkgroupBarrier()
		}
	}
	kb.If(kb.LogAnd(kb.ULt(m, M), kb.IEq(lane, kb.C0)), func() {
		acc := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(acc, kb.LoadSharedF32(smem, ptrS, lid))
		kb.If(kb.INe(hasBias, kb.C0), func() {
			kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(biasBuf, m)))
		})
		kb.StoreF32(yBuf, m, kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
	})
	return kb.EndMain()
}

// BuildGEMVVec4F16 uses 256 threads/row with 8 FP16 weights per LoadVec4U32 (for K > 256, K % 8 == 0).
func BuildGEMVVec4F16() []uint32 {
	const localX = uint32(256)
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(localX, types, offsets, true)
	smem, ptrS := kb.DeclareWorkgroupF32(8)
	kb.BeginMain(localX)

	aV4 := kb.U64ToBuf(kb.PtrBufVec4U32, kb.LoadPC(0, kb.TU64))
	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	M := kb.LoadPC(4, kb.TU32)
	K := kb.LoadPC(5, kb.TU32)
	hasBias := kb.LoadPC(6, kb.TU32)
	actMode := kb.LoadPC(7, kb.TU32)

	m := kb.WGIdX()
	lid := kb.LocalIdx()
	lane := kb.SubLane()
	subID := kb.Shr(lid, kb.C5)
	k8 := kb.Shr(K, kb.C3)
	step := kb.M.ConstantU32(kb.TU32, localX)

	kb.If(kb.ULt(m, M), func() {
		rowBase := kb.IMul(m, k8)
		s := kb.ForU32Accum(lid, k8, step, kb.CF0, func(i, acc uint32) uint32 {
			av := kb.LoadVec4U32(aV4, kb.IAdd(rowBase, i))
			i2 := kb.Shl(i, kb.C1)
			xv0 := kb.LoadVec4F32(xV4, i2)
			xv1 := kb.LoadVec4F32(xV4, kb.IAdd(i2, kb.C1))
			w0, w1 := kb.unpackHalf2(kb.Extract(kb.TU32, av, 0))
			w2, w3 := kb.unpackHalf2(kb.Extract(kb.TU32, av, 1))
			w4, w5 := kb.unpackHalf2(kb.Extract(kb.TU32, av, 2))
			w6, w7 := kb.unpackHalf2(kb.Extract(kb.TU32, av, 3))
			a := kb.FMA(w0, kb.Extract(kb.TF32, xv0, 0), acc)
			a = kb.FMA(w1, kb.Extract(kb.TF32, xv0, 1), a)
			a = kb.FMA(w2, kb.Extract(kb.TF32, xv0, 2), a)
			a = kb.FMA(w3, kb.Extract(kb.TF32, xv0, 3), a)
			a = kb.FMA(w4, kb.Extract(kb.TF32, xv1, 0), a)
			a = kb.FMA(w5, kb.Extract(kb.TF32, xv1, 1), a)
			a = kb.FMA(w6, kb.Extract(kb.TF32, xv1, 2), a)
			return kb.FMA(w7, kb.Extract(kb.TF32, xv1, 3), a)
		})
		sSum := kb.SubgroupFAdd(s)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreSharedF32(smem, ptrS, subID, sSum)
		})
	})
	kb.WorkgroupBarrier()
	kb.If(kb.LogAnd(kb.ULt(m, M), kb.IEq(lid, kb.C0)), func() {
		total := kb.LoadSharedF32(smem, ptrS, kb.C0)
		for k := uint32(1); k < 8; k++ {
			total = kb.FAdd(total, kb.LoadSharedF32(smem, ptrS, kb.M.ConstantU32(kb.TU32, k)))
		}
		acc := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(acc, total)
		kb.If(kb.INe(hasBias, kb.C0), func() {
			kb.StoreLocal(acc, kb.FAdd(kb.LoadLocal(kb.TF32, acc), kb.LoadF32(biasBuf, m)))
		})
		kb.StoreF32(yBuf, m, kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
	})
	return kb.EndMain()
}

// BuildGEMVVec4Wave32F16 packs 4 rows per 128-thread WG (32 threads/row) without subgroup ops (for K <= 256, K % 8 == 0).
// Dispatch: gx = (M+3)/4, gy = 1, gz = 1, local_size_x = 128.
func BuildGEMVVec4Wave32F16() []uint32 {
	return buildGEMVVec4F16(true)
}
