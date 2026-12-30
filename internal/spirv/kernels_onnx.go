package spirv

import (
	"math"
)

// Additional SPIR-V 1.6 opcodes and GLSL.std.450 instructions for ONNX kernels.
const (
	OpSRem      uint16 = 138
	OpSMod      uint16 = 139
	OpSConvert_ uint16 = OpSConvert
	OpUConvert_ uint16 = OpUConvert

	GLSLFloor  uint32 = 8
	GLSLFMin   uint32 = 37
	GLSLFClamp uint32 = 43
)

func (kb *KernelBuilder) FMin(a, b uint32) uint32 { return kb.ExtF32(GLSLFMin, a, b) }
func (kb *KernelBuilder) FClamp(x, lo, hi uint32) uint32 {
	return kb.ExtF32(GLSLFClamp, x, lo, hi)
}
func (kb *KernelBuilder) Floor(x uint32) uint32 { return kb.ExtF32(GLSLFloor, x) }
func (kb *KernelBuilder) FToS32(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpConvertFToS, kb.TS32, r, a)
	return r
}
func (kb *KernelBuilder) S32ToU32(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpBitcast, kb.TU32, r, a)
	return r
}
func (kb *KernelBuilder) SLt(a, b uint32) uint32 { return kb.BinOp(OpSLessThan, kb.TBool, a, b) }
func (kb *KernelBuilder) SGt(a, b uint32) uint32 { return kb.BinOp(OpSGreaterThan, kb.TBool, a, b) }
func (kb *KernelBuilder) SGe(a, b uint32) uint32 {
	return kb.LogNot(kb.SLt(a, b))
}
func (kb *KernelBuilder) SAdd(a, b uint32) uint32 { return kb.BinOp(OpIAdd, kb.TS32, a, b) }
func (kb *KernelBuilder) SSub(a, b uint32) uint32 { return kb.BinOp(OpISub, kb.TS32, a, b) }
func (kb *KernelBuilder) SMul(a, b uint32) uint32 { return kb.BinOp(OpIMul, kb.TS32, a, b) }
func (kb *KernelBuilder) SModI64(a, b uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpSMod, kb.TU64, r, a, b)
	return r
}
func (kb *KernelBuilder) S32ToU64(a uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpSConvert, kb.TU64, r, a)
	return r
}
func (kb *KernelBuilder) LoadU64AsPtr(bufU64, idx uint32) uint32 {
	return kb.LoadU64(bufU64, idx)
}
func (kb *KernelBuilder) WorkgroupIDVec() (x, y, z uint32) {
	return kb.WGIdX(), kb.WGIdY(), kb.WGIdZ()
}
func (kb *KernelBuilder) S32Min(a, b uint32) uint32 {
	return kb.Select(kb.TS32, kb.SLt(a, b), a, b)
}
func (kb *KernelBuilder) S32Max(a, b uint32) uint32 {
	return kb.Select(kb.TS32, kb.SGt(a, b), a, b)
}

// buildBcastIndex4D decomposes flat index idx over shape (d0,d1,d2,d3) and returns
// the strided offsets (offA, offB).
func (kb *KernelBuilder) bcastOffset4D(idx uint32, d [4]uint32, s [4]uint32) uint32 {
	// c3 = idx % d3; rem = idx / d3
	rem := idx
	var off uint32
	for ax := 3; ax >= 0; ax-- {
		var c uint32
		if ax > 0 {
			c = kb.UMod(rem, d[ax])
			rem = kb.UDiv(rem, d[ax])
		} else {
			c = rem
		}
		term := kb.IMul(c, s[ax])
		if ax == 3 {
			off = term
		} else {
			off = kb.IAdd(off, term)
		}
	}
	return off
}

// BroadcastBinPC is the push-constant layout for BuildBroadcastBinOp (76 bytes).
type BroadcastBinPC struct {
	AddrA   uint64
	AddrB   uint64
	AddrOut uint64
	Total   uint32
	D       [4]uint32
	SA      [4]uint32
	SB      [4]uint32
}

// BuildBroadcastBinOp generates a 4D-broadcast binary op kernel.
// Supported ops: "add", "sub", "mul", "div", "less".
// For "less", AddrOut is written as uint32 (1 or 0).
func BuildBroadcastBinOp(op string) []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{
		0, 8, 16, 24,
		28, 32, 36, 40,
		44, 48, 52, 56,
		60, 64, 68, 72,
	}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	aBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	outAddr := kb.LoadPC(2, kb.TU64)
	total := kb.LoadPC(3, kb.TU32)
	var d, sa, sb [4]uint32
	for i := 0; i < 4; i++ {
		d[i] = kb.LoadPC(uint32(4+i), kb.TU32)
		sa[i] = kb.LoadPC(uint32(8+i), kb.TU32)
		sb[i] = kb.LoadPC(uint32(12+i), kb.TU32)
	}

	gid := kb.GIdX()
	kb.If(kb.ULt(gid, total), func() {
		offA := kb.bcastOffset4D(gid, d, sa)
		offB := kb.bcastOffset4D(gid, d, sb)
		va := kb.LoadF32(aBuf, offA)
		vb := kb.LoadF32(bBuf, offB)
		switch op {
		case "add":
			kb.StoreF32(kb.U64ToBuf(kb.PtrBufF32, outAddr), gid, kb.FAdd(va, vb))
		case "sub":
			kb.StoreF32(kb.U64ToBuf(kb.PtrBufF32, outAddr), gid, kb.FSub(va, vb))
		case "mul":
			kb.StoreF32(kb.U64ToBuf(kb.PtrBufF32, outAddr), gid, kb.FMul(va, vb))
		case "div":
			kb.StoreF32(kb.U64ToBuf(kb.PtrBufF32, outAddr), gid, kb.FDiv(va, vb))
		case "less":
			res := kb.Select(kb.TU32, kb.FLt(va, vb), kb.C1, kb.C0)
			kb.StoreU32(kb.U64ToBuf(kb.PtrBufU32, outAddr), gid, res)
		default:
			panic("unknown binary op: " + op)
		}
	})
	return kb.EndMain()
}

// UnaryPC is the push-constant layout for BuildUnaryOp (20 bytes).
type UnaryPC struct {
	AddrIn  uint64
	AddrOut uint64
	N       uint32
}

// BuildUnaryOp generates an elementwise FP32 unary kernel.
// Supported ops: "sigmoid", "exp", "erf", "silu", "gelu".
func BuildUnaryOp(op string) []uint32 {
	kb := NewKernelBuilder(256, []uint32{PCTypeU64, PCTypeU64, PCTypeU32}, []uint32{0, 8, 16}, false)
	kb.BeginMain(256)

	inBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	outBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	n := kb.LoadPC(2, kb.TU32)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, n), func() {
		x := kb.LoadF32(inBuf, gid)
		var y uint32
		switch op {
		case "sigmoid":
			lo := kb.M.ConstantF32(kb.TF32, -80.0)
			hi := kb.M.ConstantF32(kb.TF32, 80.0)
			xc := kb.FClamp(x, lo, hi)
			y = kb.FDiv(kb.CF1, kb.FAdd(kb.CF1, kb.Exp(kb.FNeg(xc))))
		case "exp":
			y = kb.Exp(x)
		case "erf":
			// Abramowitz & Stegun 7.1.26 (max error < 1.5e-7)
			p := kb.M.ConstantF32(kb.TF32, 0.3275911)
			a1 := kb.M.ConstantF32(kb.TF32, 0.254829592)
			a2 := kb.M.ConstantF32(kb.TF32, -0.284496736)
			a3 := kb.M.ConstantF32(kb.TF32, 1.421413741)
			a4 := kb.M.ConstantF32(kb.TF32, -1.453152027)
			a5 := kb.M.ConstantF32(kb.TF32, 1.061405429)
			ax := kb.FAbs(x)
			t := kb.FDiv(kb.CF1, kb.FAdd(kb.CF1, kb.FMul(p, ax)))
			poly := kb.FMA(a5, t, a4)
			poly = kb.FMA(poly, t, a3)
			poly = kb.FMA(poly, t, a2)
			poly = kb.FMA(poly, t, a1)
			poly = kb.FMul(poly, t)
			mag := kb.FSub(kb.CF1, kb.FMul(poly, kb.Exp(kb.FNeg(kb.FMul(ax, ax)))))
			y = kb.Select(kb.TF32, kb.FLt(x, kb.CF0), kb.FNeg(mag), mag)
		case "silu":
			y = kb.applyActivation(x, kb.C1)
		case "gelu":
			y = kb.applyActivation(x, kb.C2)
		default:
			panic("unknown unary op: " + op)
		}
		kb.StoreF32(outBuf, gid, y)
	})
	return kb.EndMain()
}

// WherePC is the push-constant layout for BuildWhereF32 (100 bytes).
type WherePC struct {
	AddrCond uint64
	AddrX    uint64
	AddrY    uint64
	AddrOut  uint64
	Total    uint32
	D        [4]uint32
	SC       [4]uint32
	SX       [4]uint32
	SY       [4]uint32
}

// BuildWhereF32 generates a 4D-broadcast Where(cond_u32 != 0, x_f32, y_f32) kernel.
func BuildWhereF32() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := make([]uint32, len(types))
	off := uint32(0)
	for i, tp := range types {
		offsets[i] = off
		if tp == PCTypeU64 {
			off += 8
		} else {
			off += 4
		}
	}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	cBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	oBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	total := kb.LoadPC(4, kb.TU32)
	var d, sc, sx, sy [4]uint32
	for i := 0; i < 4; i++ {
		d[i] = kb.LoadPC(uint32(5+i), kb.TU32)
		sc[i] = kb.LoadPC(uint32(9+i), kb.TU32)
		sx[i] = kb.LoadPC(uint32(13+i), kb.TU32)
		sy[i] = kb.LoadPC(uint32(17+i), kb.TU32)
	}
	gid := kb.GIdX()
	kb.If(kb.ULt(gid, total), func() {
		cv := kb.LoadU32(cBuf, kb.bcastOffset4D(gid, d, sc))
		xv := kb.LoadF32(xBuf, kb.bcastOffset4D(gid, d, sx))
		yv := kb.LoadF32(yBuf, kb.bcastOffset4D(gid, d, sy))
		kb.StoreF32(oBuf, gid, kb.Select(kb.TF32, kb.INe(cv, kb.C0), xv, yv))
	})
	return kb.EndMain()
}

// BatchedGEMMPC is the push-constant layout for BuildBatchedGEMM (72 bytes).
// BiasMode: 0=none, 1=bias[m] (Conv bias), 2=bias[n] (Linear/Add bias).
type BatchedGEMMPC struct {
	AddrA    uint64
	AddrB    uint64
	AddrBias uint64
	AddrC    uint64
	M        uint32
	N        uint32
	K        uint32
	StrideA  uint32
	StrideB  uint32
	StrideC  uint32
	BiasMode uint32
	ActMode  uint32
	AddrRes  uint64
}

// BuildBatchedGEMM generates a 16x16 shared-memory tiled FP32 batched GEMM kernel.
// Dispatch: gx = (N+15)/16, gy = (M+15)/16, gz = batch.
func BuildBatchedGEMM() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64}
	kb := NewKernelBuilder(256, types, offsets, false)
	smemA, ptrA := kb.DeclareWorkgroupF32(256)
	smemB, ptrB := kb.DeclareWorkgroupF32(256)
	kb.BeginMain(256)

	aBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	cBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	M := kb.LoadPC(4, kb.TU32)
	N := kb.LoadPC(5, kb.TU32)
	K := kb.LoadPC(6, kb.TU32)
	strideA := kb.LoadPC(7, kb.TU32)
	strideB := kb.LoadPC(8, kb.TU32)
	strideC := kb.LoadPC(9, kb.TU32)
	biasMode := kb.LoadPC(10, kb.TU32)
	actMode := kb.LoadPC(11, kb.TU32)
	resAddr := kb.LoadPC(12, kb.TU64)
	hasRes := kb.u64NonZero(resAddr)
	resBuf := kb.U64ToBuf(kb.PtrBufF32, resAddr)

	lid := kb.LocalIdx()
	tx := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 15))
	ty := kb.Shr(lid, kb.C4)
	row := kb.IAdd(kb.IMul(kb.WGIdY(), kb.C16), ty)
	col := kb.IAdd(kb.IMul(kb.WGIdX(), kb.C16), tx)
	batch := kb.WGIdZ()
	baseA := kb.IMul(batch, strideA)
	baseB := kb.IMul(batch, strideB)
	baseC := kb.IMul(batch, strideC)

	c15 := kb.M.ConstantU32(kb.TU32, 15)
	numTiles := kb.UDiv(kb.IAdd(K, c15), kb.C16)
	acc := kb.ForU32Accum(kb.C0, numTiles, kb.C1, kb.CF0, func(t, curAcc uint32) uint32 {
		kCol := kb.IAdd(kb.IMul(t, kb.C16), tx)
		kRow := kb.IAdd(kb.IMul(t, kb.C16), ty)

		va := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(va, kb.CF0)
		kb.If(kb.LogAnd(kb.ULt(row, M), kb.ULt(kCol, K)), func() {
			idx := kb.IAdd(baseA, kb.IAdd(kb.IMul(row, K), kCol))
			kb.StoreLocal(va, kb.LoadF32(aBuf, idx))
		})
		kb.StoreSharedF32(smemA, ptrA, lid, kb.LoadLocal(kb.TF32, va))

		vb := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(vb, kb.CF0)
		kb.If(kb.LogAnd(kb.ULt(kRow, K), kb.ULt(col, N)), func() {
			idx := kb.IAdd(baseB, kb.IAdd(kb.IMul(kRow, N), col))
			kb.StoreLocal(vb, kb.LoadF32(bBuf, idx))
		})
		kb.StoreSharedF32(smemB, ptrB, lid, kb.LoadLocal(kb.TF32, vb))

		kb.WorkgroupBarrier()

		rowOff := kb.IMul(ty, kb.C16)
		nextAcc := kb.ForU32Accum(kb.C0, kb.C16, kb.C1, curAcc, func(kk, a uint32) uint32 {
			ea := kb.LoadSharedF32(smemA, ptrA, kb.IAdd(rowOff, kk))
			eb := kb.LoadSharedF32(smemB, ptrB, kb.IAdd(kb.IMul(kk, kb.C16), tx))
			return kb.FMA(ea, eb, a)
		})
		kb.WorkgroupBarrier()
		return nextAcc
	})

	kb.If(kb.LogAnd(kb.ULt(row, M), kb.ULt(col, N)), func() {
		outVar := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(outVar, acc)
		kb.If(kb.IEq(biasMode, kb.C1), func() {
			kb.StoreLocal(outVar, kb.FAdd(kb.LoadLocal(kb.TF32, outVar), kb.LoadF32(biasBuf, row)))
		})
		kb.If(kb.IEq(biasMode, kb.C2), func() {
			kb.StoreLocal(outVar, kb.FAdd(kb.LoadLocal(kb.TF32, outVar), kb.LoadF32(biasBuf, col)))
		})
		cIdx := kb.IAdd(baseC, kb.IAdd(kb.IMul(row, N), col))
		resV := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(resV, kb.applyActivation(kb.LoadLocal(kb.TF32, outVar), actMode))
		kb.If(hasRes, func() {
			kb.StoreLocal(resV, kb.FAdd(kb.LoadLocal(kb.TF32, resV), kb.LoadF32(resBuf, cIdx)))
		})
		kb.StoreF32(cBuf, cIdx, kb.LoadLocal(kb.TF32, resV))
	})
	return kb.EndMain()
}

// Im2Col3x3PC is the push-constant layout for BuildIm2Col3x3 (44 bytes).
type Im2Col3x3PC struct {
	AddrX   uint64
	AddrCol uint64
	Cin     uint32
	IH      uint32
	IW      uint32
	OH      uint32
	OW      uint32
	Stride  uint32
	Pad     uint32
}

// BuildIm2Col3x3 generates an NCHW 3x3 im2col kernel outputting [Cin*9, OH*OW].
func BuildIm2Col3x3() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 20, 24, 28, 32, 36, 40}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	colBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	Cin := kb.LoadPC(2, kb.TU32)
	iH := kb.LoadPC(3, kb.TU32)
	iW := kb.LoadPC(4, kb.TU32)
	oH := kb.LoadPC(5, kb.TU32)
	oW := kb.LoadPC(6, kb.TU32)
	stride := kb.LoadPC(7, kb.TU32)
	pad := kb.LoadPC(8, kb.TU32)

	oHW := kb.IMul(oH, oW)
	rows := kb.IMul(Cin, kb.M.ConstantU32(kb.TU32, 9))
	total := kb.IMul(rows, oHW)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, total), func() {
		colIdx := kb.UMod(gid, oHW)
		rowIdx := kb.UDiv(gid, oHW)
		oh := kb.UDiv(colIdx, oW)
		ow := kb.UMod(colIdx, oW)
		kIdx := kb.UMod(rowIdx, kb.M.ConstantU32(kb.TU32, 9))
		ic := kb.UDiv(rowIdx, kb.M.ConstantU32(kb.TU32, 9))
		kh := kb.UDiv(kIdx, kb.C3)
		kw := kb.UMod(kIdx, kb.C3)

		ihS := kb.SSub(kb.S32ToS32(kb.IAdd(kb.IMul(oh, stride), kh)), kb.S32ToS32(pad))
		iwS := kb.SSub(kb.S32ToS32(kb.IAdd(kb.IMul(ow, stride), kw)), kb.S32ToS32(pad))
		iHS := kb.S32ToS32(iH)
		iWS := kb.S32ToS32(iW)
		c0s := kb.M.ConstantS32(kb.TS32, 0)
		inBounds := kb.LogAnd(
			kb.LogAnd(kb.SGe(ihS, c0s), kb.SLt(ihS, iHS)),
			kb.LogAnd(kb.SGe(iwS, c0s), kb.SLt(iwS, iWS)),
		)
		valVar := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(valVar, kb.CF0)
		kb.If(inBounds, func() {
			ih := kb.S32ToU32(ihS)
			iw := kb.S32ToU32(iwS)
			xIdx := kb.IAdd(kb.IMul(kb.IAdd(kb.IMul(ic, iH), ih), iW), iw)
			kb.StoreLocal(valVar, kb.LoadF32(xBuf, xIdx))
		})
		kb.StoreF32(colBuf, gid, kb.LoadLocal(kb.TF32, valVar))
	})
	return kb.EndMain()
}

func (kb *KernelBuilder) S32ToS32(u uint32) uint32 {
	r := kb.M.NewID()
	kb.M.Op(OpBitcast, kb.TS32, r, u)
	return r
}

// DepthwiseConv3x3PC is the push-constant layout for BuildDepthwiseConv3x3 (72 bytes).
type DepthwiseConv3x3PC struct {
	AddrX    uint64
	AddrW    uint64
	AddrBias uint64
	AddrY    uint64
	C        uint32
	IH       uint32
	IW       uint32
	OH       uint32
	OW       uint32
	Stride   uint32
	Pad      uint32
	HasBias  uint32
	ActMode  uint32
	Pad0     uint32
}

// BuildDepthwiseConv3x3 generates a 3x3 depthwise convolution kernel (group == C).
func BuildDepthwiseConv3x3() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	wBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	C := kb.LoadPC(4, kb.TU32)
	iH := kb.LoadPC(5, kb.TU32)
	iW := kb.LoadPC(6, kb.TU32)
	oH := kb.LoadPC(7, kb.TU32)
	oW := kb.LoadPC(8, kb.TU32)
	stride := kb.LoadPC(9, kb.TU32)
	pad := kb.LoadPC(10, kb.TU32)
	hasBias := kb.LoadPC(11, kb.TU32)
	actMode := kb.LoadPC(12, kb.TU32)

	oHW := kb.IMul(oH, oW)
	total := kb.IMul(C, oHW)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, total), func() {
		c := kb.UDiv(gid, oHW)
		hw := kb.UMod(gid, oHW)
		oh := kb.UDiv(hw, oW)
		ow := kb.UMod(hw, oW)
		c0s := kb.M.ConstantS32(kb.TS32, 0)
		iHS := kb.S32ToS32(iH)
		iWS := kb.S32ToS32(iW)
		padS := kb.S32ToS32(pad)
		wBase := kb.IMul(c, kb.M.ConstantU32(kb.TU32, 9))
		xBase := kb.IMul(c, kb.IMul(iH, iW))

		acc := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(acc, kb.CF0)
		kb.If(kb.INe(hasBias, kb.C0), func() {
			kb.StoreLocal(acc, kb.LoadF32(bBuf, c))
		})

		kb.ForU32(kb.C0, kb.C3, kb.C1, func(kh uint32) {
			ihS := kb.SSub(kb.S32ToS32(kb.IAdd(kb.IMul(oh, stride), kh)), padS)
			kb.If(kb.LogAnd(kb.SGe(ihS, c0s), kb.SLt(ihS, iHS)), func() {
				ih := kb.S32ToU32(ihS)
				xRow := kb.IAdd(xBase, kb.IMul(ih, iW))
				wRow := kb.IAdd(wBase, kb.IMul(kh, kb.C3))
				kb.ForU32(kb.C0, kb.C3, kb.C1, func(kw uint32) {
					iwS := kb.SSub(kb.S32ToS32(kb.IAdd(kb.IMul(ow, stride), kw)), padS)
					kb.If(kb.LogAnd(kb.SGe(iwS, c0s), kb.SLt(iwS, iWS)), func() {
						iw := kb.S32ToU32(iwS)
						xv := kb.LoadF32(xBuf, kb.IAdd(xRow, iw))
						wv := kb.LoadF32(wBuf, kb.IAdd(wRow, kw))
						kb.StoreLocal(acc, kb.FMA(xv, wv, kb.LoadLocal(kb.TF32, acc)))
					})
				})
			})
		})
		kb.StoreF32(yBuf, gid, kb.applyActivation(kb.LoadLocal(kb.TF32, acc), actMode))
	})
	return kb.EndMain()
}

// ChannelAffinePC is the push-constant layout for BuildChannelAffine (48 bytes).
type ChannelAffinePC struct {
	AddrX     uint64
	AddrScale uint64
	AddrBias  uint64
	AddrY     uint64
	C         uint32
	HW        uint32
	ActMode   uint32
	Pad0      uint32
}

// BuildChannelAffine computes y[c, hw] = act(x[c, hw] * scale[c] + bias[c]).
func BuildChannelAffine() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	sBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(3, kb.TU64))
	C := kb.LoadPC(4, kb.TU32)
	HW := kb.LoadPC(5, kb.TU32)
	actMode := kb.LoadPC(6, kb.TU32)
	total := kb.IMul(C, HW)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, total), func() {
		c := kb.UDiv(gid, HW)
		x := kb.LoadF32(xBuf, gid)
		s := kb.LoadF32(sBuf, c)
		b := kb.LoadF32(bBuf, c)
		kb.StoreF32(yBuf, gid, kb.applyActivation(kb.FMA(x, s, b), actMode))
	})
	return kb.EndMain()
}

// ReduceMeanHWPC is the push-constant layout for BuildReduceMeanHW (24 bytes).
type ReduceMeanHWPC struct {
	AddrX uint64
	AddrY uint64
	C     uint32
	HW    uint32
}

// BuildReduceMeanHW reduces [1, C, H, W] -> [1, C, 1, 1] using one workgroup (64 threads) per channel.
func BuildReduceMeanHW() []uint32 {
	kb := NewKernelBuilder(64, []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32}, []uint32{0, 8, 16, 20}, false)
	smem, ptrS := kb.DeclareWorkgroupF32(64)
	kb.BeginMain(64)

	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	HW := kb.LoadPC(3, kb.TU32)
	c := kb.WGIdX()
	lid := kb.LocalIdx()
	base := kb.IMul(c, HW)
	c64 := kb.M.ConstantU32(kb.TU32, 64)

	sum := kb.ForU32Accum(lid, HW, c64, kb.CF0, func(i, acc uint32) uint32 {
		return kb.FAdd(acc, kb.LoadF32(xBuf, kb.IAdd(base, i)))
	})
	kb.StoreSharedF32(smem, ptrS, lid, sum)
	kb.WorkgroupBarrier()

	for stride := uint32(32); stride >= 1; stride >>= 1 {
		cs := kb.M.ConstantU32(kb.TU32, stride)
		kb.If(kb.ULt(lid, cs), func() {
			a := kb.LoadSharedF32(smem, ptrS, lid)
			b := kb.LoadSharedF32(smem, ptrS, kb.IAdd(lid, cs))
			kb.StoreSharedF32(smem, ptrS, lid, kb.FAdd(a, b))
		})
		kb.WorkgroupBarrier()
	}
	kb.If(kb.IEq(lid, kb.C0), func() {
		total := kb.LoadSharedF32(smem, ptrS, kb.C0)
		kb.StoreF32(yBuf, c, kb.FDiv(total, kb.U32ToF32(HW)))
	})
	return kb.EndMain()
}

// ResizePC is the push-constant layout for BuildResizeBilinearAlignCorners (36 bytes).
type ResizePC struct {
	AddrX uint64
	AddrY uint64
	C     uint32
	IH    uint32
	IW    uint32
	OH    uint32
	OW    uint32
}

// BuildResizeBilinearAlignCorners resizes [1, C, IH, IW] -> [1, C, OH, OW] using linear align_corners
// with 2D 16x16 workgroup tiling (zero UDiv/UMod and improved spatial L1/L2 cache locality).
// Dispatch: gx = (OW+15)/16, gy = (OH+15)/16, gz = C, local_size_x = 256.
func BuildResizeBilinearAlignCorners() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 20, 24, 28, 32}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	iH := kb.LoadPC(3, kb.TU32)
	iW := kb.LoadPC(4, kb.TU32)
	oH := kb.LoadPC(5, kb.TU32)
	oW := kb.LoadPC(6, kb.TU32)

	c15 := kb.M.ConstantU32(kb.TU32, 15)
	c := kb.WGIdZ()
	lid := kb.LocalIdx()
	tx := kb.BitAnd(lid, c15)
	ty := kb.Shr(lid, kb.C4)
	ox := kb.IAdd(kb.IMul(kb.WGIdX(), kb.C16), tx)
	oy := kb.IAdd(kb.IMul(kb.WGIdY(), kb.C16), ty)

	kb.If(kb.LogAnd(kb.ULt(oy, oH), kb.ULt(ox, oW)), func() {
		oHW := kb.IMul(oH, oW)
		iH1 := kb.ISub(iH, kb.C1)
		iW1 := kb.ISub(iW, kb.C1)
		oH1 := kb.ISub(oH, kb.C1)
		oW1 := kb.ISub(oW, kb.C1)
		scaleY := kb.Select(kb.TF32, kb.UGt(oH, kb.C1), kb.FDiv(kb.U32ToF32(iH1), kb.U32ToF32(oH1)), kb.CF0)
		scaleX := kb.Select(kb.TF32, kb.UGt(oW, kb.C1), kb.FDiv(kb.U32ToF32(iW1), kb.U32ToF32(oW1)), kb.CF0)

		fy := kb.FMul(kb.U32ToF32(oy), scaleY)
		fx := kb.FMul(kb.U32ToF32(ox), scaleX)
		y0f := kb.Floor(fy)
		x0f := kb.Floor(fx)
		dy := kb.FSub(fy, y0f)
		dx := kb.FSub(fx, x0f)

		y0 := kb.S32ToU32(kb.FToS32(y0f))
		x0 := kb.S32ToU32(kb.FToS32(x0f))
		y1 := kb.UMin(kb.IAdd(y0, kb.C1), iH1)
		x1 := kb.UMin(kb.IAdd(x0, kb.C1), iW1)

		xBase := kb.IMul(c, kb.IMul(iH, iW))
		r0 := kb.IAdd(xBase, kb.IMul(y0, iW))
		r1 := kb.IAdd(xBase, kb.IMul(y1, iW))
		v00 := kb.LoadF32(xBuf, kb.IAdd(r0, x0))
		v01 := kb.LoadF32(xBuf, kb.IAdd(r0, x1))
		v10 := kb.LoadF32(xBuf, kb.IAdd(r1, x0))
		v11 := kb.LoadF32(xBuf, kb.IAdd(r1, x1))

		top := kb.FAdd(v00, kb.FMul(kb.FSub(v01, v00), dx))
		bot := kb.FAdd(v10, kb.FMul(kb.FSub(v11, v10), dx))
		val := kb.FAdd(top, kb.FMul(kb.FSub(bot, top), dy))
		kb.StoreF32(yBuf, kb.IAdd(kb.IMul(c, oHW), kb.IAdd(kb.IMul(oy, oW), ox)), val)
	})
	return kb.EndMain()
}

// Pad2DPC is the push-constant layout for BuildPad2DConstant (48 bytes).
type Pad2DPC struct {
	AddrX  uint64
	AddrY  uint64
	C      uint32
	IH     uint32
	IW     uint32
	OH     uint32
	OW     uint32
	PT     uint32
	PL     uint32
	PadVal float32
}

// BuildPad2DConstant pads [1, C, IH, IW] -> [1, C, OH, OW] with spatial top/left offsets and constant value.
func BuildPad2DConstant() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeF32,
	}
	offsets := []uint32{0, 8, 16, 20, 24, 28, 32, 36, 40, 44}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	C := kb.LoadPC(2, kb.TU32)
	iH := kb.LoadPC(3, kb.TU32)
	iW := kb.LoadPC(4, kb.TU32)
	oH := kb.LoadPC(5, kb.TU32)
	oW := kb.LoadPC(6, kb.TU32)
	pT := kb.LoadPC(7, kb.TU32)
	pL := kb.LoadPC(8, kb.TU32)
	padVal := kb.LoadPC(9, kb.TF32)

	oHW := kb.IMul(oH, oW)
	total := kb.IMul(C, oHW)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, total), func() {
		c := kb.UDiv(gid, oHW)
		hw := kb.UMod(gid, oHW)
		oh := kb.UDiv(hw, oW)
		ow := kb.UMod(hw, oW)

		ihS := kb.SSub(kb.S32ToS32(oh), kb.S32ToS32(pT))
		iwS := kb.SSub(kb.S32ToS32(ow), kb.S32ToS32(pL))
		c0s := kb.M.ConstantS32(kb.TS32, 0)
		inBounds := kb.LogAnd(
			kb.LogAnd(kb.SGe(ihS, c0s), kb.SLt(ihS, kb.S32ToS32(iH))),
			kb.LogAnd(kb.SGe(iwS, c0s), kb.SLt(iwS, kb.S32ToS32(iW))),
		)
		outV := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(outV, padVal)
		kb.If(inBounds, func() {
			ih := kb.S32ToU32(ihS)
			iw := kb.S32ToU32(iwS)
			xIdx := kb.IAdd(kb.IMul(kb.IAdd(kb.IMul(c, iH), ih), iW), iw)
			kb.StoreLocal(outV, kb.LoadF32(xBuf, xIdx))
		})
		kb.StoreF32(yBuf, gid, kb.LoadLocal(kb.TF32, outV))
	})
	return kb.EndMain()
}

// MaxPool3x3PC is the push-constant layout for BuildMaxPool3x3 (36 bytes).
type MaxPool3x3PC struct {
	AddrX uint64
	AddrY uint64
	C     uint32
	IH    uint32
	IW    uint32
	OH    uint32
	OW    uint32
}

// BuildMaxPool3x3 computes 3x3 stride-1 pad-0 max pooling over NCHW input.
func BuildMaxPool3x3() []uint32 {
	types := []uint32{PCTypeU64, PCTypeU64, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32}
	offsets := []uint32{0, 8, 16, 20, 24, 28, 32}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	xBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	yBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	C := kb.LoadPC(2, kb.TU32)
	iH := kb.LoadPC(3, kb.TU32)
	iW := kb.LoadPC(4, kb.TU32)
	oH := kb.LoadPC(5, kb.TU32)
	oW := kb.LoadPC(6, kb.TU32)
	oHW := kb.IMul(oH, oW)
	total := kb.IMul(C, oHW)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, total), func() {
		c := kb.UDiv(gid, oHW)
		hw := kb.UMod(gid, oHW)
		oh := kb.UDiv(hw, oW)
		ow := kb.UMod(hw, oW)
		xBase := kb.IMul(c, kb.IMul(iH, iW))
		negInf := kb.M.ConstantF32(kb.TF32, float32(math.Inf(-1)))
		mx := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(mx, negInf)
		kb.ForU32(kb.C0, kb.C3, kb.C1, func(kh uint32) {
			rowBase := kb.IAdd(xBase, kb.IMul(kb.IAdd(oh, kh), iW))
			kb.ForU32(kb.C0, kb.C3, kb.C1, func(kw uint32) {
				v := kb.LoadF32(xBuf, kb.IAdd(rowBase, kb.IAdd(ow, kw)))
				kb.StoreLocal(mx, kb.FMax(kb.LoadLocal(kb.TF32, mx), v))
			})
		})
		kb.StoreF32(yBuf, gid, kb.LoadLocal(kb.TF32, mx))
	})
	return kb.EndMain()
}

// LayerNormPC is the push-constant layout for BuildLayerNorm (56 bytes).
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

// BuildLayerNorm normalizes each row of length D with one workgroup (64 threads) per row.
func BuildLayerNorm() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeF32, PCTypeU32,
		PCTypeU64,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44, 48}
	kb := NewKernelBuilder(64, types, offsets, false)
	smem, ptrS := kb.DeclareWorkgroupF32(64)
	kb.BeginMain(64)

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
	lid := kb.LocalIdx()
	base := kb.IMul(row, D)
	c64 := kb.M.ConstantU32(kb.TU32, 64)
	dF := kb.U32ToF32(D)

	loadVal := func(idx uint32) uint32 {
		v := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(v, kb.LoadF32(xBuf, idx))
		kb.If(hasAdd, func() {
			kb.StoreLocal(v, kb.FAdd(kb.LoadLocal(kb.TF32, v), kb.LoadF32(addBuf, idx)))
		})
		return kb.LoadLocal(kb.TF32, v)
	}

	// Mean
	s := kb.ForU32Accum(lid, D, c64, kb.CF0, func(i, acc uint32) uint32 {
		return kb.FAdd(acc, loadVal(kb.IAdd(base, i)))
	})
	kb.StoreSharedF32(smem, ptrS, lid, s)
	kb.WorkgroupBarrier()
	for stride := uint32(32); stride >= 1; stride >>= 1 {
		cs := kb.M.ConstantU32(kb.TU32, stride)
		kb.If(kb.ULt(lid, cs), func() {
			kb.StoreSharedF32(smem, ptrS, lid, kb.FAdd(kb.LoadSharedF32(smem, ptrS, lid), kb.LoadSharedF32(smem, ptrS, kb.IAdd(lid, cs))))
		})
		kb.WorkgroupBarrier()
	}
	mean := kb.FDiv(kb.LoadSharedF32(smem, ptrS, kb.C0), dF)
	kb.WorkgroupBarrier()

	// Variance
	vs := kb.ForU32Accum(lid, D, c64, kb.CF0, func(i, acc uint32) uint32 {
		diff := kb.FSub(loadVal(kb.IAdd(base, i)), mean)
		return kb.FMA(diff, diff, acc)
	})
	kb.StoreSharedF32(smem, ptrS, lid, vs)
	kb.WorkgroupBarrier()
	for stride := uint32(32); stride >= 1; stride >>= 1 {
		cs := kb.M.ConstantU32(kb.TU32, stride)
		kb.If(kb.ULt(lid, cs), func() {
			kb.StoreSharedF32(smem, ptrS, lid, kb.FAdd(kb.LoadSharedF32(smem, ptrS, lid), kb.LoadSharedF32(smem, ptrS, kb.IAdd(lid, cs))))
		})
		kb.WorkgroupBarrier()
	}
	invStd := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FDiv(kb.LoadSharedF32(smem, ptrS, kb.C0), dF), eps)))

	kb.ForU32(lid, D, c64, func(i uint32) {
		idx := kb.IAdd(base, i)
		norm := kb.FMul(kb.FSub(loadVal(idx), mean), invStd)
		out := kb.FMA(norm, kb.LoadF32(gBuf, i), kb.LoadF32(bBuf, i))
		kb.StoreF32(yBuf, idx, out)
	})
	return kb.EndMain()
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
	for i := 0; i < 4; i++ {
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
