package spirv

// CastFP8RowPC is the push-constant layout for BuildCastF32ToFP8PerRow (40 bytes).
// Converts [Batch, Rows, Cols] FP32 -> [Batch, Rows, ColsPad] FP8_E4M3 + [Batch, Rows] FP32 scale.
// ColsPad must be a multiple of 4 (typically 64 for FP8 CoopMat).
type CastFP8RowPC struct {
	AddrSrc   uint64
	AddrDst   uint64
	AddrScale uint64
	Rows      uint32
	Cols      uint32
	ColsPad   uint32
	Pad0      uint32
}

// enableFP8E4M3 declares Float8EXT capabilities and extension and returns the FP8_E4M3 type ID.
func (kb *KernelBuilder) enableFP8E4M3(withCoopMat bool) uint32 {
	kb.M.Capability(CapFloat8EXT)
	if withCoopMat {
		kb.M.Capability(CapFloat8CooperativeMatrixEXT)
	}
	kb.M.Extension("SPV_EXT_float8")
	return kb.M.TypeFloatEncoded(8, FPEncodingFloat8E4M3EXT)
}

// packF32x4ToFP8U32 clamps 4 float32 values to [-448, 448], converts to FP8_E4M3, and packs into u32 (LE).
func (kb *KernelBuilder) packF32x4ToFP8U32(tFP8 uint32, v0, v1, v2, v3 uint32) uint32 {
	lo := kb.M.ConstantF32(kb.TF32, -448.0)
	hi := kb.M.ConstantF32(kb.TF32, 448.0)
	c8 := kb.C8
	c16 := kb.C16
	c24 := kb.M.ConstantU32(kb.TU32, 24)
	cMask := kb.M.ConstantU32(kb.TU32, 0xFF)
	cvt := func(v uint32) uint32 {
		vc := kb.FClamp(v, lo, hi)
		f8 := kb.M.NewID()
		kb.M.Op(OpFConvert, tFP8, f8, vc)
		u8 := kb.M.NewID()
		kb.M.Op(OpBitcast, kb.TU8, u8, f8)
		u32 := kb.M.NewID()
		kb.M.Op(OpUConvert, kb.TU32, u32, u8)
		return kb.BitAnd(u32, cMask)
	}
	b0 := cvt(v0)
	b1 := kb.Shl(cvt(v1), c8)
	b2 := kb.Shl(cvt(v2), c16)
	b3 := kb.Shl(cvt(v3), c24)
	return kb.BitOr(kb.BitOr(b0, b1), kb.BitOr(b2, b3))
}

// BuildCastF32ToFP8PerRow quantizes [Batch, Rows, Cols] FP32 -> [Batch, Rows, ColsPad] FP8_E4M3
// with dynamic per-row scale = max(max_c(|x[r,c]|) / 448.0, 1e-12).
// One Wave32 handles one row. Dispatch: gx = Rows, gy = Batch, gz = 1, local_size_x = 32, reqSG = 32.
func BuildCastF32ToFP8PerRow() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 28, 32, 36}
	kb := NewKernelBuilder(32, types, offsets, true)
	tFP8 := kb.enableFP8E4M3(false)
	kb.BeginMain(32)

	srcBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	srcV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	dstU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
	scaleBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	rows := kb.LoadPC(3, kb.TU32)
	cols := kb.LoadPC(4, kb.TU32)
	colsPad := kb.LoadPC(5, kb.TU32)

	row := kb.WGIdX()
	b := kb.WGIdY()
	lane := kb.SubLane()
	gRow := kb.IAdd(kb.IMul(b, rows), row)
	colsPadU32 := kb.Shr(colsPad, kb.C2) // ColsPad / 4
	dstRowBase := kb.IMul(gRow, colsPadU32)
	c32 := kb.C32
	inv448 := kb.M.ConstantF32(kb.TF32, 1.0/448.0)
	minScale := kb.M.ConstantF32(kb.TF32, 1e-12)

	// Check fast Vec4 path: Cols % 4 == 0 && (AddrSrc & 15) == 0.
	isAligned := kb.LogAnd(
		kb.IEq(kb.BitAnd(cols, kb.C3), kb.C0),
		kb.IEq(kb.BitAnd(kb.U64ToU32(kb.LoadPC(0, kb.TU64)), kb.M.ConstantU32(kb.TU32, 15)), kb.C0),
	)

	// Specialized 128-bit load path for aligned Cols (covers all Transformer K=512, 1024).
	kb.If(isAligned, func() {
		colsQ := kb.Shr(cols, kb.C2)
		inBaseQ := kb.IMul(gRow, colsQ)
		lMax := kb.ForU32Accum(lane, colsQ, c32, kb.CF0, func(q, acc uint32) uint32 {
			v := kb.LoadVec4F32(srcV4, kb.IAdd(inBaseQ, q))
			m := kb.FMax(kb.FAbs(kb.Extract(kb.TF32, v, 0)), kb.FAbs(kb.Extract(kb.TF32, v, 1)))
			m = kb.FMax(m, kb.FMax(kb.FAbs(kb.Extract(kb.TF32, v, 2)), kb.FAbs(kb.Extract(kb.TF32, v, 3))))
			return kb.FMax(acc, m)
		})
		rMax := kb.SubgroupFMax(lMax)
		sc := kb.FMax(kb.FMul(rMax, inv448), minScale)
		invSc := kb.FDiv(kb.CF1, sc)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreF32(scaleBuf, gRow, sc)
		})
		kb.ForU32(lane, colsPadU32, c32, func(q uint32) {
			packed := kb.DeclareLocal(kb.TU32)
			kb.StoreLocal(packed, kb.C0)
			kb.If(kb.ULt(q, colsQ), func() {
				v := kb.LoadVec4F32(srcV4, kb.IAdd(inBaseQ, q))
				kb.StoreLocal(packed, kb.packF32x4ToFP8U32(tFP8,
					kb.FMul(kb.Extract(kb.TF32, v, 0), invSc),
					kb.FMul(kb.Extract(kb.TF32, v, 1), invSc),
					kb.FMul(kb.Extract(kb.TF32, v, 2), invSc),
					kb.FMul(kb.Extract(kb.TF32, v, 3), invSc),
				))
			})
			kb.StoreU32(dstU32, kb.IAdd(dstRowBase, q), kb.LoadLocal(kb.TU32, packed))
		})
	})

	// General scalar fallback (e.g. K=106).
	kb.If(kb.LogNot(isAligned), func() {
		inBase := kb.IMul(gRow, cols)
		lMax := kb.ForU32Accum(lane, cols, c32, kb.CF0, func(c, acc uint32) uint32 {
			return kb.FMax(acc, kb.FAbs(kb.LoadF32(srcBuf, kb.IAdd(inBase, c))))
		})
		rMax := kb.SubgroupFMax(lMax)
		sc := kb.FMax(kb.FMul(rMax, inv448), minScale)
		invSc := kb.FDiv(kb.CF1, sc)
		kb.If(kb.IEq(lane, kb.C0), func() {
			kb.StoreF32(scaleBuf, gRow, sc)
		})
		kb.ForU32(lane, colsPadU32, c32, func(q uint32) {
			c0 := kb.Shl(q, kb.C2)
			loadS := func(off uint32) uint32 {
				v := kb.DeclareLocal(kb.TF32)
				kb.StoreLocal(v, kb.CF0)
				c := kb.IAdd(c0, off)
				kb.If(kb.ULt(c, cols), func() {
					kb.StoreLocal(v, kb.FMul(kb.LoadF32(srcBuf, kb.IAdd(inBase, c)), invSc))
				})
				return kb.LoadLocal(kb.TF32, v)
			}
			packed := kb.packF32x4ToFP8U32(tFP8, loadS(kb.C0), loadS(kb.C1), loadS(kb.C2), loadS(kb.C3))
			kb.StoreU32(dstU32, kb.IAdd(dstRowBase, q), packed)
		})
	})

	return kb.EndMain()
}
