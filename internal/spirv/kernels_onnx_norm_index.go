package spirv

import "math"

// LayerNormPC is the push-constant layout for BuildLayerNormWave32 / BuildLayerNormVec4D512Wave32 (56 bytes).
type LayerNormPC struct {
	AddrX     uint64
	AddrGamma uint64
	AddrBeta  uint64
	AddrY     uint64
	Rows      uint32
	D         uint32
	Eps       float32
	Pad0      uint32
	AddrAdd   uint64 // optional [Rows, D] FP32 residual added before norm (0 = disabled)
}

// SoftmaxPC is the push-constant layout for BuildSoftmaxLastAxis (40 bytes).
type SoftmaxPC struct {
	AddrX       uint64
	AddrY       uint64
	Rows        uint32
	D           uint32
	AddrMask    uint64 // optional [Rows/RowsPerMask, D] FP32 mask added before softmax (0 = disabled)
	RowsPerMask uint32
	Pad0        uint32
}

// BuildSoftmaxLastAxis computes numerically stable Softmax along the last axis (64 threads/row).
func BuildSoftmaxLastAxis() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32,
		PCTypeU64, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 20, 24, 32, 36}
	kb := NewKernelBuilder(64, types, offsets, false)
	smem, ptrS := kb.DeclareWorkgroupF32(64)
	kb.BeginMain(64)

	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	D := kb.LoadPC(3, kb.TU32)
	maskAddr := kb.LoadPC(4, kb.TU64)
	rowsPerMask := kb.LoadPC(5, kb.TU32)
	hasMask := kb.u64NonZero(maskAddr)
	maskBuf := kb.U64ToBuf(kb.PtrBufF32, maskAddr)
	row := kb.WGIdX()
	lid := kb.LocalIdx()
	base := kb.IMul(row, D)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	negInf := kb.M.ConstantF32(kb.TF32, float32(math.Inf(-1)))

	mBaseVar := kb.DeclareLocal(kb.TU32)
	kb.StoreLocal(mBaseVar, kb.C0)
	kb.If(hasMask, func() {
		safeRPM := kb.Select(kb.TU32, kb.INe(rowsPerMask, kb.C0), rowsPerMask, kb.C1)
		kb.StoreLocal(mBaseVar, kb.IMul(kb.UDiv(row, safeRPM), D))
	})
	mBase := kb.LoadLocal(kb.TU32, mBaseVar)

	loadVal := func(i uint32) uint32 {
		v := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(v, kb.LoadF32(xBuf, kb.IAdd(base, i)))
		kb.If(hasMask, func() {
			kb.StoreLocal(v, kb.FAdd(kb.LoadLocal(kb.TF32, v), kb.LoadF32(maskBuf, kb.IAdd(mBase, i))))
		})
		return kb.LoadLocal(kb.TF32, v)
	}

	mx := kb.ForU32Accum(lid, D, c64, negInf, func(i, acc uint32) uint32 {
		return kb.FMax(acc, loadVal(i))
	})
	kb.StoreSharedF32(smem, ptrS, lid, mx)
	kb.WorkgroupBarrier()
	for stride := uint32(32); stride >= 1; stride >>= 1 {
		cs := kb.M.ConstantU32(kb.TU32, stride)
		kb.If(kb.ULt(lid, cs), func() {
			kb.StoreSharedF32(smem, ptrS, lid, kb.FMax(kb.LoadSharedF32(smem, ptrS, lid), kb.LoadSharedF32(smem, ptrS, kb.IAdd(lid, cs))))
		})
		kb.WorkgroupBarrier()
	}
	rowMax := kb.LoadSharedF32(smem, ptrS, kb.C0)
	kb.WorkgroupBarrier()
	allNegInf := kb.FEq(rowMax, negInf)
	safeMax := kb.Select(kb.TF32, allNegInf, kb.CF0, rowMax)

	es := kb.ForU32Accum(lid, D, c64, kb.CF0, func(i, acc uint32) uint32 {
		v := kb.Select(kb.TF32, allNegInf, kb.CF0, kb.Exp(kb.FSub(loadVal(i), safeMax)))
		return kb.FAdd(acc, v)
	})
	kb.StoreSharedF32(smem, ptrS, lid, es)
	kb.WorkgroupBarrier()
	for stride := uint32(32); stride >= 1; stride >>= 1 {
		cs := kb.M.ConstantU32(kb.TU32, stride)
		kb.If(kb.ULt(lid, cs), func() {
			kb.StoreSharedF32(smem, ptrS, lid, kb.FAdd(kb.LoadSharedF32(smem, ptrS, lid), kb.LoadSharedF32(smem, ptrS, kb.IAdd(lid, cs))))
		})
		kb.WorkgroupBarrier()
	}
	sumExp := kb.LoadSharedF32(smem, ptrS, kb.C0)
	invSum := kb.Select(kb.TF32, kb.FGt(sumExp, kb.CF0), kb.FDiv(kb.CF1, sumExp), kb.CF0)

	kb.ForU32(lid, D, c64, func(i uint32) {
		idx := kb.IAdd(base, i)
		v := kb.Select(kb.TF32, allNegInf, kb.CF0, kb.Exp(kb.FSub(loadVal(i), safeMax)))
		kb.StoreF32(yBuf, idx, kb.FMul(v, invSum))
	})
	return kb.EndMain()
}

// Transpose4DPC is the push-constant layout for BuildTranspose4D (52 bytes).
type Transpose4DPC struct {
	AddrIn  uint64
	AddrOut uint64
	Total   uint32
	OD      [4]uint32
	IS      [4]uint32
}

// BuildTranspose4D transposes a 4D FP32 tensor given output dims OD and per-output-axis input strides IS.
func BuildTranspose4D() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 20, 24, 28, 32, 36, 40, 44, 48}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	inBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	total := kb.LoadPC(2, kb.TU32)
	var od, is [4]uint32
	for i := range 4 {
		od[i] = kb.LoadPC(uint32(3+i), kb.TU32)
		is[i] = kb.LoadPC(uint32(7+i), kb.TU32)
	}
	gid := kb.GIdX()
	kb.If(kb.ULt(gid, total), func() {
		srcIdx := kb.bcastOffset4D(gid, od, is)
		kb.StoreF32(outBuf, gid, kb.LoadF32(inBuf, srcIdx))
	})
	return kb.EndMain()
}

// ModI64PC is the push-constant layout for BuildModI64 (32 bytes).
type ModI64PC struct {
	AddrIn  uint64
	AddrOut uint64
	N       uint32
	Pad     uint32
	ModVal  uint64
}

// BuildModI64 computes Euclidean signed int64 modulo (ONNX Mod with fmod=0).
func BuildModI64() []uint32 {
	kb := NewKernelBuilder(64, []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU64}, []uint32{0, 8, 16, 24}, false)
	kb.BeginMain(64)

	inBuf := kb.U64ToBuf(kb.PtrBufU64, kb.LoadPC(0, kb.TU64))
	outBuf := kb.U64ToBuf(kb.PtrBufU64, kb.LoadPC(1, kb.TU64))
	n := kb.LoadPC(2, kb.TU32)
	modVal := kb.LoadPC(3, kb.TU64)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, n), func() {
		x := kb.LoadU64(inBuf, gid)
		// OpSMod matches Python % / ONNX Mod(fmod=0) sign of divisor.
		r := kb.SModI64(x, modVal)
		kb.StoreU64(outBuf, gid, r)
	})
	return kb.EndMain()
}

// GatherAxis0I64PC is the push-constant layout for BuildGatherAxis0I64 (36 bytes).
type GatherAxis0I64PC struct {
	AddrTable   uint64
	AddrIndices uint64
	AddrOut     uint64
	N           uint32
	D           uint32
	M           uint32
}

// BuildGatherAxis0I64 gathers rows from table[M, D] using INT64 indices[N] -> out[N, D].
func BuildGatherAxis0I64() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 28, 32}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	tbl := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	idxs := kb.U64ToBuf(kb.PtrBufU64, kb.LoadPC(1, kb.TU64))
	out := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	N := kb.LoadPC(3, kb.TU32)
	D := kb.LoadPC(4, kb.TU32)
	M := kb.LoadPC(5, kb.TU32)
	total := kb.IMul(N, D)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, total), func() {
		row := kb.UDiv(gid, D)
		col := kb.UMod(gid, D)
		ixS := kb.S32ToS32(kb.U64ToU32(kb.LoadU64(idxs, row)))
		c0s := kb.M.ConstantS32(kb.TS32, 0)
		mS := kb.S32ToS32(M)
		ixFixed := kb.Select(kb.TS32, kb.SLt(ixS, c0s), kb.SAdd(ixS, mS), ixS)
		ix := kb.S32ToU32(ixFixed)
		srcIdx := kb.IAdd(kb.IMul(ix, D), col)
		kb.StoreF32(out, gid, kb.LoadF32(tbl, srcIdx))
	})
	return kb.EndMain()
}

// GatherScalarAxisPC is the push-constant layout for BuildGatherScalarAxis (32 bytes).
type GatherScalarAxisPC struct {
	AddrData uint64
	AddrOut  uint64
	Outer    uint32
	AxisDim  uint32
	Inner    uint32
	Idx      uint32
}

// BuildGatherScalarAxis gathers a constant index along an axis: data[outer, axisDim, inner] -> out[outer, inner].
func BuildGatherScalarAxis() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 20, 24, 28}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	data := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	out := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	outer := kb.LoadPC(2, kb.TU32)
	axisDim := kb.LoadPC(3, kb.TU32)
	inner := kb.LoadPC(4, kb.TU32)
	idx := kb.LoadPC(5, kb.TU32)
	total := kb.IMul(outer, inner)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, total), func() {
		o := kb.UDiv(gid, inner)
		inn := kb.UMod(gid, inner)
		srcIdx := kb.IAdd(kb.IMul(kb.IAdd(kb.IMul(o, axisDim), idx), inner), inn)
		kb.StoreF32(out, gid, kb.LoadF32(data, srcIdx))
	})
	return kb.EndMain()
}
