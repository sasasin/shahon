package spirv

import "math"

// BuildLayerNormWave32 computes LayerNorm (with optional fused Add: x += add) using a single
// Wave32 subgroup per row (zero LDS, zero barriers). Works for any D.
// Dispatch: gx = Rows, gy = 1, gz = 1, local_size_x = 32, reqSubgroupSize = 32.
func BuildLayerNormWave32() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32,
		PCTypeU64,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48}
	kb := NewKernelBuilder(32, types, offsets, true)
	kb.BeginMain(32)

	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	gBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	D := kb.LoadPC(5, kb.TU32)
	eps := kb.LoadPC(6, kb.TF32)
	addAddr := kb.LoadPC(8, kb.TU64)
	hasAdd := kb.u64NonZero(addAddr)
	addBuf := kb.U64ToBuf(kb.PtrBufF32, addAddr)

	row := kb.WGIdX()
	lane := kb.SubLane()
	base := kb.IMul(row, D)
	c32 := kb.C32
	dF := kb.U32ToF32(D)

	loadVal := func(idx uint32) uint32 {
		v := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(v, kb.LoadF32(xBuf, idx))
		kb.If(hasAdd, func() {
			kb.StoreLocal(v, kb.FAdd(kb.LoadLocal(kb.TF32, v), kb.LoadF32(addBuf, idx)))
		})
		return kb.LoadLocal(kb.TF32, v)
	}

	// Fast register-cached path when D <= 32 (single pass, 1 element per lane!).
	kb.If(kb.ULt(D, kb.M.ConstantU32(kb.TU32, 33)), func() {
		xv := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(xv, kb.CF0)
		inD := kb.ULt(lane, D)
		kb.If(inD, func() {
			kb.StoreLocal(xv, loadVal(kb.IAdd(base, lane)))
		})
		xReg := kb.LoadLocal(kb.TF32, xv)
		mean := kb.FDiv(kb.SubgroupFAdd(xReg), dF)
		diff := kb.Select(kb.TF32, inD, kb.FSub(xReg, mean), kb.CF0)
		varSum := kb.SubgroupFAdd(kb.FMul(diff, diff))
		invStd := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(varSum, dF), eps)))
		kb.If(inD, func() {
			norm := kb.FMul(diff, invStd)
			out := kb.FMA(norm, kb.LoadF32(gBuf, lane), kb.LoadF32(bBuf, lane))
			kb.StoreF32(yBuf, kb.IAdd(base, lane), out)
		})
	})
	kb.If(kb.UGt(D, c32), func() {
		s := kb.ForU32Accum(lane, D, c32, kb.CF0, func(i, acc uint32) uint32 {
			return kb.FAdd(acc, loadVal(kb.IAdd(base, i)))
		})
		mean := kb.FDiv(kb.SubgroupFAdd(s), dF)
		vs := kb.ForU32Accum(lane, D, c32, kb.CF0, func(i, acc uint32) uint32 {
			d := kb.FSub(loadVal(kb.IAdd(base, i)), mean)
			return kb.FMA(d, d, acc)
		})
		invStd := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(kb.SubgroupFAdd(vs), dF), eps)))
		kb.ForU32(lane, D, c32, func(i uint32) {
			idx := kb.IAdd(base, i)
			norm := kb.FMul(kb.FSub(loadVal(idx), mean), invStd)
			out := kb.FMA(norm, kb.LoadF32(gBuf, i), kb.LoadF32(bBuf, i))
			kb.StoreF32(yBuf, idx, out)
		})
	})
	return kb.EndMain()
}

// BuildLayerNormVec4D512Wave32 computes LayerNorm (with optional fused Add: x += add)
// specialized for D == 512 using 128-bit LoadVec4F32/StoreVec4F32 and a single Wave32 subgroup.
// Caches all 16 floats/lane in VGPRs -> 1 global read, 0 LDS, 0 barriers, 1 global write!
// Requires 16B-aligned X, Gamma, Beta, Y, and (if non-zero) Add.
// Dispatch: gx = Rows, gy = 1, gz = 1, local_size_x = 32, reqSubgroupSize = 32.
func BuildLayerNormVec4D512Wave32() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32,
		PCTypeU64,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48}
	kb := NewKernelBuilder(32, types, offsets, true)
	kb.BeginMain(32)

	xV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	gV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(1, kb.TU64))
	bV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(2, kb.TU64))
	yV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(3, kb.TU64))
	eps := kb.LoadPC(6, kb.TF32)
	addAddr := kb.LoadPC(8, kb.TU64)
	hasAdd := kb.u64NonZero(addAddr)
	addV4 := kb.U64ToBuf(kb.PtrBufVec4F32, addAddr)

	row := kb.WGIdX()
	lane := kb.SubLane()
	base4 := kb.IMul(row, kb.M.ConstantU32(kb.TU32, 128)) // 512 / 4 = 128 vec4s
	inv512 := kb.M.ConstantF32(kb.TF32, 1.0/512.0)

	var xs [4][4]uint32
	sum := kb.CF0
	for k := uint32(0); k < 4; k++ {
		off4 := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
		idx4 := kb.IAdd(base4, off4)
		xv := kb.LoadVec4F32(xV4, idx4)
		var vars [4]uint32
		for c := uint32(0); c < 4; c++ {
			vars[c] = kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(vars[c], kb.Extract(kb.TF32, xv, c))
		}
		kb.If(hasAdd, func() {
			av := kb.LoadVec4F32(addV4, idx4)
			for c := uint32(0); c < 4; c++ {
				kb.StoreLocal(vars[c], kb.FAdd(kb.LoadLocal(kb.TF32, vars[c]), kb.Extract(kb.TF32, av, c)))
			}
		})
		for c := uint32(0); c < 4; c++ {
			v := kb.LoadLocal(kb.TF32, vars[c])
			xs[k][c] = v
			sum = kb.FAdd(sum, v)
		}
	}
	mean := kb.FMul(kb.SubgroupFAdd(sum), inv512)

	varSum := kb.CF0
	for k := uint32(0); k < 4; k++ {
		for c := uint32(0); c < 4; c++ {
			d := kb.FSub(xs[k][c], mean)
			xs[k][c] = d
			varSum = kb.FMA(d, d, varSum)
		}
	}
	invStd := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(kb.SubgroupFAdd(varSum), inv512), eps)))

	for k := uint32(0); k < 4; k++ {
		off4 := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
		idx4 := kb.IAdd(base4, off4)
		gv := kb.LoadVec4F32(gV4, off4)
		bv := kb.LoadVec4F32(bV4, off4)
		var r [4]uint32
		for c := uint32(0); c < 4; c++ {
			norm := kb.FMul(xs[k][c], invStd)
			r[c] = kb.FMA(norm, kb.Extract(kb.TF32, gv, c), kb.Extract(kb.TF32, bv, c))
		}
		ov := kb.M.NewID()
		kb.M.Op(OpCompositeConstruct, kb.TVec4F32, ov, r[0], r[1], r[2], r[3])
		kb.StoreVec4F32(yV4, idx4, ov)
	}
	return kb.EndMain()
}

// BuildSoftmaxLastAxisD128Wave32 computes numerically stable Softmax along the last axis
// (with optional fused broadcast mask Add: x[row, i] += mask[(row/RowsPerMask)*D + i])
// specialized for D <= 128 using a single Wave32 subgroup per row.
// Caches up to 4 elements/lane in VGPRs -> 1 read, 1 Exp (instead of 2!), 0 LDS, 0 barriers!
// Dispatch: gx = Rows, gy = 1, gz = 1, local_size_x = 32, reqSubgroupSize = 32.
func BuildSoftmaxLastAxisD128Wave32() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32,
		PCTypeU64, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 20, 24, 32, 36}
	kb := NewKernelBuilder(32, types, offsets, true)
	kb.BeginMain(32)

	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	D := kb.LoadPC(3, kb.TU32)
	maskAddr := kb.LoadPC(4, kb.TU64)
	rowsPerMask := kb.LoadPC(5, kb.TU32)
	hasMask := kb.u64NonZero(maskAddr)
	maskBuf := kb.U64ToBuf(kb.PtrBufF32, maskAddr)

	row := kb.WGIdX()
	lane := kb.SubLane()
	base := kb.IMul(row, D)
	negInf := kb.M.ConstantF32(kb.TF32, float32(math.Inf(-1)))

	mBaseVar := kb.DeclareLocal(kb.TU32)
	kb.StoreLocal(mBaseVar, kb.C0)
	kb.If(hasMask, func() {
		safeRPM := kb.Select(kb.TU32, kb.INe(rowsPerMask, kb.C0), rowsPerMask, kb.C1)
		kb.StoreLocal(mBaseVar, kb.IMul(kb.UDiv(row, safeRPM), D))
	})
	mBase := kb.LoadLocal(kb.TU32, mBaseVar)

	var vals [4]uint32
	var valid [4]uint32
	lMax := negInf
	for k := uint32(0); k < 4; k++ {
		i := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
		ok := kb.ULt(i, D)
		valid[k] = ok
		lv := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(lv, negInf)
		kb.If(ok, func() {
			v := kb.LoadF32(xBuf, kb.IAdd(base, i))
			kb.StoreLocal(lv, v)
			kb.If(hasMask, func() {
				mv := kb.LoadF32(maskBuf, kb.IAdd(mBase, i))
				kb.StoreLocal(lv, kb.FAdd(kb.LoadLocal(kb.TF32, lv), mv))
			})
		})
		vals[k] = kb.LoadLocal(kb.TF32, lv)
		lMax = kb.FMax(lMax, vals[k])
	}

	rowMax := kb.SubgroupFMax(lMax)
	allNegInf := kb.FEq(rowMax, negInf)
	safeMax := kb.Select(kb.TF32, allNegInf, kb.CF0, rowMax)

	var exps [4]uint32
	lSum := kb.CF0
	for k := uint32(0); k < 4; k++ {
		keep := kb.LogAnd(valid[k], kb.LogNot(allNegInf))
		sv := kb.Select(kb.TF32, keep, vals[k], safeMax)
		ev := kb.Select(kb.TF32, keep, kb.Exp(kb.FSub(sv, safeMax)), kb.CF0)
		exps[k] = ev
		lSum = kb.FAdd(lSum, ev)
	}
	rowSum := kb.SubgroupFAdd(lSum)
	invSum := kb.Select(kb.TF32, kb.FGt(rowSum, kb.CF0), kb.FDiv(kb.CF1, rowSum), kb.CF0)

	for k := uint32(0); k < 4; k++ {
		i := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, k*32))
		kb.If(valid[k], func() {
			kb.StoreF32(yBuf, kb.IAdd(base, i), kb.FMul(exps[k], invSum))
		})
	}
	return kb.EndMain()
}
