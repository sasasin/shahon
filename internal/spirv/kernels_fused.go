package spirv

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
