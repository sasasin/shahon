package spirv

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
		for i := range 4 {
			acc[i] = kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(acc[i], kb.CF0)
		}
		kb.ForU32(kb.C0, splitK, kb.C1, func(sk uint32) {
			v4 := kb.LoadVec4F32(pV4, kb.IAdd(kb.IMul(sk, total4), gid))
			for i := range 4 {
				kb.StoreLocal(acc[i], kb.FAdd(kb.LoadLocal(kb.TF32, acc[i]), kb.Extract(kb.TF32, v4, uint32(i))))
			}
		})
		kb.If(kb.INe(hasBias, kb.C0), func() {
			m := kb.UDiv(gid, oHW4)
			bias := kb.LoadF32(bBuf, m)
			for i := range 4 {
				kb.StoreLocal(acc[i], kb.FAdd(kb.LoadLocal(kb.TF32, acc[i]), bias))
			}
		})
		var out [4]uint32
		for i := range 4 {
			out[i] = kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(out[i], kb.applyActivation(kb.LoadLocal(kb.TF32, acc[i]), actMode))
		}
		kb.If(hasRes, func() {
			rv4 := kb.LoadVec4F32(resV4, gid)
			for i := range 4 {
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
		for i := range 4 {
			acc[i] = kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(acc[i], kb.CF0)
		}
		kb.ForU32(kb.C0, splitK, kb.C1, func(sk uint32) {
			v4 := kb.LoadVec4F32(pV4, kb.IAdd(kb.IMul(sk, total4), gid))
			for i := range 4 {
				kb.StoreLocal(acc[i], kb.FAdd(kb.LoadLocal(kb.TF32, acc[i]), kb.Extract(kb.TF32, v4, uint32(i))))
			}
		})
		kb.If(kb.INe(hasBias, kb.C0), func() {
			m := kb.UDiv(gid, oHW4)
			bias := kb.LoadF32(bBuf, m)
			for i := range 4 {
				kb.StoreLocal(acc[i], kb.FAdd(kb.LoadLocal(kb.TF32, acc[i]), bias))
			}
		})
		var out [4]uint32
		for i := range 4 {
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
