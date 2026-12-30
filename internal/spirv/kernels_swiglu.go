package spirv

// SwiGLUSplitPC is the push-constant layout for BuildSwiGLUSplitVec4 (24 bytes).
// Src: [Rows, 2*HalfDim] FP32 (first half = u, second half = gate).
// Dst: [Rows, HalfDim] FP32 (outF16=false) or packed FP16 (outF16=true).
type SwiGLUSplitPC struct {
	AddrSrc uint64
	AddrDst uint64
	Rows    uint32
	HalfDim uint32
}

// BuildSwiGLUSplitVec4 computes y[r, c] = u[r, c] * SiLU(g[r, c]) from concatenated [u, g].
// Requires HalfDim % 4 == 0 and 16B-aligned src (and 16B-aligned dst for FP32 / 8B-aligned for FP16).
// Dispatch: gx = (Rows*(HalfDim/4) + 255)/256, gy = 1, gz = 1, local_size_x = 256.
func BuildSwiGLUSplitVec4(outF16 bool) []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 20}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	srcV4 := kb.U64ToBuf(kb.PtrBufVec4F32, kb.LoadPC(0, kb.TU64))
	dstAddr := kb.LoadPC(1, kb.TU64)
	rows := kb.LoadPC(2, kb.TU32)
	halfDim := kb.LoadPC(3, kb.TU32)

	halfQ := kb.Shr(halfDim, kb.C2)
	totalQ := kb.IMul(rows, halfQ)
	gid := kb.GIdX()

	lo := kb.M.ConstantF32(kb.TF32, -80.0)
	hi := kb.M.ConstantF32(kb.TF32, 80.0)
	c32U64 := kb.M.ConstantU64(kb.TU64, 32)

	kb.If(kb.ULt(gid, totalQ), func() {
		r := kb.UDiv(gid, halfQ)
		colQ := kb.UMod(gid, halfQ)
		srcRowQ := kb.IMul(r, kb.Shl(halfQ, kb.C1))
		uv := kb.LoadVec4F32(srcV4, kb.IAdd(srcRowQ, colQ))
		gv := kb.LoadVec4F32(srcV4, kb.IAdd(srcRowQ, kb.IAdd(halfQ, colQ)))
		var y [4]uint32
		for k := uint32(0); k < 4; k++ {
			u := kb.Extract(kb.TF32, uv, k)
			g := kb.Extract(kb.TF32, gv, k)
			gc := kb.FClamp(g, lo, hi)
			sig := kb.FDiv(kb.CF1, kb.FAdd(kb.CF1, kb.Exp(kb.FNeg(gc))))
			y[k] = kb.FMul(u, kb.FMul(g, sig))
		}
		if outF16 {
			dstU64 := kb.U64ToBuf(kb.PtrBufU64, dstAddr)
			p0 := kb.PackHalf2x16(y[0], y[1])
			p1 := kb.PackHalf2x16(y[2], y[3])
			packed := kb.BinOp(OpBitwiseOr, kb.TU64, kb.U32ToU64(p0), kb.ShlU64(kb.U32ToU64(p1), c32U64))
			kb.StoreU64(dstU64, gid, packed)
		} else {
			dstV4 := kb.U64ToBuf(kb.PtrBufVec4F32, dstAddr)
			yv := kb.M.NewID()
			kb.M.Op(OpCompositeConstruct, kb.TVec4F32, yv, y[0], y[1], y[2], y[3])
			kb.StoreVec4F32(dstV4, gid, yv)
		}
	})
	return kb.EndMain()
}
