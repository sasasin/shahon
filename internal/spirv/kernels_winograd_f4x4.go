package spirv

// Exact diagonally-normalized Cook-Toom Winograd F(4x4, 3x3) matrices for
// interpolation points {0, ±0.66, ±1.55, ∞}. Both G and B^T rows have unit L2 norm
// so U and V share uniform O(1) dynamic range in FP16 (-40.4% FP16 relative RMSE vs {0, ±0.7, ±1.5, ∞}).
var (
	WinogradF4x4G = [6][3]float32{
		{1.0, 0.0, 0.0},
		{0.7843807104, 0.5176912689, 0.3416762375},
		{0.7843807104, -0.5176912689, 0.3416762375},
		{0.3301479839, 0.5117293751, 0.7931805314},
		{0.3301479839, -0.5117293751, 0.7931805314},
		{0.0, 0.0, 1.0},
	}
	WinogradF4x4BT = [6][6]float32{
		{0.3284864858, 0.0, -0.8908281521, 0.0, 0.3138818759, 0.0},
		{0.0, 0.508547978, 0.7705272395, -0.2116744966, -0.3207189342, 0.0},
		{0.0, -0.508547978, 0.7705272395, 0.2116744966, -0.3207189342, 0.0},
		{0.0, -0.3355777265, -0.216501759, 0.7703804557, 0.4970196488, 0.0},
		{0.0, 0.3355777265, -0.216501759, -0.7703804557, 0.4970196488, 0.0},
		{0.0, 0.3284864858, 0.0, -0.8908281521, 0.0, 0.3138818759},
	}
	WinogradF4x4AT = [4][6]float32{
		{3.044265269, 2.319788269, 2.319788269, 0.6448253758, 0.6448253758, 0.0},
		{0.0, 1.531060258, -1.531060258, 0.9994793325, -0.9994793325, 0.0},
		{0.0, 1.01049977, 1.01049977, 1.549192965, 1.549192965, 0.0},
		{0.0, 0.6669298483, -0.6669298483, 2.401249096, -2.401249096, 3.185911888},
	}
)

// winogradF4x4BT1D applies the 6x6 B^T butterfly to a 6-element vector.
func (kb *KernelBuilder) winogradF4x4BT1D(d [6]uint32) [6]uint32 {
	b00 := kb.M.ConstantF32(kb.TF32, WinogradF4x4BT[0][0])
	b02 := kb.M.ConstantF32(kb.TF32, WinogradF4x4BT[0][2])
	b04 := kb.M.ConstantF32(kb.TF32, WinogradF4x4BT[0][4])
	b11 := kb.M.ConstantF32(kb.TF32, WinogradF4x4BT[1][1])
	b12 := kb.M.ConstantF32(kb.TF32, WinogradF4x4BT[1][2])
	b13 := kb.M.ConstantF32(kb.TF32, WinogradF4x4BT[1][3])
	b14 := kb.M.ConstantF32(kb.TF32, WinogradF4x4BT[1][4])
	b31 := kb.M.ConstantF32(kb.TF32, WinogradF4x4BT[3][1])
	b32 := kb.M.ConstantF32(kb.TF32, WinogradF4x4BT[3][2])
	b33 := kb.M.ConstantF32(kb.TF32, WinogradF4x4BT[3][3])
	b34 := kb.M.ConstantF32(kb.TF32, WinogradF4x4BT[3][4])

	r0 := kb.FAdd(kb.FAdd(kb.FMul(d[0], b00), kb.FMul(d[2], b02)), kb.FMul(d[4], b04))
	r5 := kb.FAdd(kb.FAdd(kb.FMul(d[1], b00), kb.FMul(d[3], b02)), kb.FMul(d[5], b04))
	e1 := kb.FAdd(kb.FMul(d[2], b12), kb.FMul(d[4], b14))
	o1 := kb.FAdd(kb.FMul(d[1], b11), kb.FMul(d[3], b13))
	e2 := kb.FAdd(kb.FMul(d[2], b32), kb.FMul(d[4], b34))
	o2 := kb.FAdd(kb.FMul(d[1], b31), kb.FMul(d[3], b33))
	return [6]uint32{r0, kb.FAdd(e1, o1), kb.FSub(e1, o1), kb.FAdd(e2, o2), kb.FSub(e2, o2), r5}
}

// winogradF4x4AT1D applies the 4x6 A^T butterfly to a 6-element vector.
func (kb *KernelBuilder) winogradF4x4AT1D(m [6]uint32) [4]uint32 {
	a00 := kb.M.ConstantF32(kb.TF32, WinogradF4x4AT[0][0])
	a01 := kb.M.ConstantF32(kb.TF32, WinogradF4x4AT[0][1])
	a03 := kb.M.ConstantF32(kb.TF32, WinogradF4x4AT[0][3])
	a11 := kb.M.ConstantF32(kb.TF32, WinogradF4x4AT[1][1])
	a13 := kb.M.ConstantF32(kb.TF32, WinogradF4x4AT[1][3])
	a21 := kb.M.ConstantF32(kb.TF32, WinogradF4x4AT[2][1])
	a23 := kb.M.ConstantF32(kb.TF32, WinogradF4x4AT[2][3])
	a31 := kb.M.ConstantF32(kb.TF32, WinogradF4x4AT[3][1])
	a33 := kb.M.ConstantF32(kb.TF32, WinogradF4x4AT[3][3])
	a35 := kb.M.ConstantF32(kb.TF32, WinogradF4x4AT[3][5])

	s12 := kb.FAdd(m[1], m[2])
	d12 := kb.FSub(m[1], m[2])
	s34 := kb.FAdd(m[3], m[4])
	d34 := kb.FSub(m[3], m[4])
	y0 := kb.FAdd(kb.FAdd(kb.FMul(m[0], a00), kb.FMul(s12, a01)), kb.FMul(s34, a03))
	y1 := kb.FAdd(kb.FMul(d12, a11), kb.FMul(d34, a13))
	y2 := kb.FAdd(kb.FMul(s12, a21), kb.FMul(s34, a23))
	y3 := kb.FAdd(kb.FAdd(kb.FMul(d12, a31), kb.FMul(d34, a33)), kb.FMul(m[5], a35))
	return [4]uint32{y0, y1, y2, y3}
}

func (kb *KernelBuilder) f32ToF16U16(v uint32) uint32 {
	packed := kb.PackHalf2x16(v, kb.CF0)
	v16 := kb.M.NewID()
	kb.M.Op(OpUConvert, kb.TU16, v16, packed)
	return v16
}

func emitWinoF4x4InActive(kb *KernelBuilder, inF16 bool, args [11]uint32) {
	xBuf, xBufU16, vBufU16 := args[0], args[1], args[2]
	ic, h, w, tIdx, tilesW, tileYStart, freqStride, dstCol := args[3], args[4], args[5], args[6], args[7], args[8], args[9], args[10]
	hw := kb.IMul(h, w)
	chanBase := kb.IMul(ic, hw)
	hS := kb.S32ToS32(h)
	wS := kb.S32ToS32(w)
	c0s := kb.M.ConstantS32(kb.TS32, 0)
	c1s := kb.M.ConstantS32(kb.TS32, 1)
	ty := kb.IAdd(tileYStart, kb.UDiv(tIdx, tilesW))
	tx := kb.UMod(tIdx, tilesW)
	oy0 := kb.SSub(kb.S32ToS32(kb.Shl(ty, kb.C2)), c1s)
	ox0 := kb.SSub(kb.S32ToS32(kb.Shl(tx, kb.C2)), c1s)

	var yValid, yBase, xValid, xSafe [6]uint32
	for r := range 6 {
		iy := oy0
		if r > 0 {
			iy = kb.SAdd(oy0, kb.M.ConstantS32(kb.TS32, int32(r)))
		}
		yValid[r] = kb.LogAnd(kb.SGe(iy, c0s), kb.SLt(iy, hS))
		yBase[r] = kb.IAdd(chanBase, kb.IMul(kb.UMin(kb.S32ToU32(iy), kb.ISub(h, kb.C1)), w))
	}
	for c := range 6 {
		ix := ox0
		if c > 0 {
			ix = kb.SAdd(ox0, kb.M.ConstantS32(kb.TS32, int32(c)))
		}
		xValid[c] = kb.LogAnd(kb.SGe(ix, c0s), kb.SLt(ix, wS))
		xSafe[c] = kb.UMin(kb.S32ToU32(ix), kb.ISub(w, kb.C1))
	}

	var t [6][6]uint32
	for c := range 6 {
		var col [6]uint32
		for r := range 6 {
			ok := kb.LogAnd(yValid[r], xValid[c])
			val := loadWinoF4x4Input(kb, inF16, xBuf, xBufU16, kb.IAdd(yBase[r], xSafe[c]))
			col[r] = kb.Select(kb.TF32, ok, val, kb.CF0)
		}
		tc := kb.winogradF4x4BT1D(col)
		for r := range 6 {
			t[r][c] = tc[r]
		}
	}
	for r := range 6 {
		vr := kb.winogradF4x4BT1D(t[r])
		for c := range 6 {
			p := uint32(r*6 + c)
			dstIdx := kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, p), freqStride), dstCol)
			kb.StoreU16(vBufU16, dstIdx, kb.f32ToF16U16(vr[c]))
		}
	}
}

func loadWinoF4x4Input(kb *KernelBuilder, inF16 bool, xBuf, xBufU16, idx uint32) uint32 {
	if inF16 {
		return kb.UnpackFP16Low(kb.LoadU16AsU32(xBufU16, idx))
	}
	return kb.LoadF32(xBuf, idx)
}

// buildWinogradInF4x4 transforms [Cin, H, W] chunk -> [36, CinPad, ColStride] FP16.
// Dispatch: gx = (CinPad*NumTilesPad + 255) / 256, gy = 1, gz = 1, local_size_x = 256.
func buildWinogradInF4x4(inF16 bool) []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	xAddr := kb.LoadPC(0, kb.TU64)
	xBuf, xBufU16 := kb.U64ToBuf(kb.PtrBufF32, xAddr), kb.U64ToBuf(kb.PtrBufU16, xAddr)
	vBufU16 := kb.U64ToBuf(kb.PtrBufU16, kb.LoadPC(1, kb.TU64))
	cin, cinPad := kb.LoadPC(2, kb.TU32), kb.LoadPC(3, kb.TU32)
	h, w := kb.LoadPC(4, kb.TU32), kb.LoadPC(5, kb.TU32)
	tilesH, tilesW := kb.LoadPC(6, kb.TU32), kb.LoadPC(7, kb.TU32)
	numTilesPad, tileYStart := kb.LoadPC(8, kb.TU32), kb.LoadPC(9, kb.TU32)
	colStridePC, baseCol := kb.LoadPC(10, kb.TU32), kb.LoadPC(11, kb.TU32)

	numTiles := kb.IMul(tilesH, tilesW)
	colStride := kb.Select(kb.TU32, kb.INe(colStridePC, kb.C0), colStridePC, numTilesPad)
	totalWork := kb.IMul(cinPad, numTilesPad)
	freqStride := kb.IMul(cinPad, colStride)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, totalWork), func() {
		ic := kb.UDiv(gid, numTilesPad)
		tIdx := kb.UMod(gid, numTilesPad)
		dstCol := kb.IAdd(kb.IMul(ic, colStride), kb.IAdd(baseCol, tIdx))
		active := kb.LogAnd(kb.ULt(ic, cin), kb.ULt(tIdx, numTiles))

		kb.If(active, func() {
			emitWinoF4x4InActive(kb, inF16, [11]uint32{
				xBuf, xBufU16, vBufU16, ic, h, w, tIdx, tilesW, tileYStart, freqStride, dstCol,
			})
		})
		kb.If(kb.LogNot(active), func() {
			zero16 := kb.M.NewID()
			kb.M.Op(OpUConvert, kb.TU16, zero16, kb.C0)
			for p := range uint32(36) {
				dstIdx := kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, p), freqStride), dstCol)
				kb.StoreU16(vBufU16, dstIdx, zero16)
			}
		})
	})
	return kb.EndMain()
}

// BuildWinogradInF4x4 transforms [Cin, H, W] FP32 chunk -> [36, CinPad, NumTilesPad] FP16.
func BuildWinogradInF4x4() []uint32 {
	return buildWinogradInF4x4(false)
}

// BuildWinogradInF4x4InF16 transforms [Cin, H, W] FP16 chunk -> [36, CinPad, NumTilesPad] FP16.
func BuildWinogradInF4x4InF16() []uint32 {
	return buildWinogradInF4x4(true)
}

type winoOutF4x4State struct {
	kb        *KernelBuilder
	yBuf      uint32
	yBufU32   uint32
	resBuf    uint32
	resBufU32 uint32
	hasRes    uint32
	actMode   uint32
	oc, h, w  uint32
	oh0, ow0  uint32
	bv        uint32
}

func (st *winoOutF4x4State) emitF16(t [4][6]uint32) {
	kb := st.kb
	wHalf := kb.Shr(st.w, kb.C1)
	chanBaseHalf := kb.IMul(st.oc, kb.IMul(st.h, wHalf))
	owHalf0 := kb.Shr(st.ow0, kb.C1)
	for r := range uint32(4) {
		yr := kb.winogradF4x4AT1D(t[r])
		oh := addConstU32(kb, st.oh0, r)
		inH := kb.ULt(oh, st.h)
		rowBaseHalf := kb.IAdd(chanBaseHalf, kb.IMul(oh, wHalf))
		for pair := range uint32(2) {
			owH := addBitU32(kb, owHalf0, pair)
			kb.If(kb.LogAnd(inH, kb.ULt(owH, wHalf)), func() {
				o0, o1 := kb.DeclareLocal(kb.TF32), kb.DeclareLocal(kb.TF32)
				kb.StoreLocal(o0, kb.applyActivation(kb.FAdd(yr[pair*2], st.bv), st.actMode))
				kb.StoreLocal(o1, kb.applyActivation(kb.FAdd(yr[pair*2+1], st.bv), st.actMode))
				yIdx := kb.IAdd(rowBaseHalf, owH)
				kb.If(st.hasRes, func() {
					r0, r1 := kb.unpackHalf2(kb.LoadU32(st.resBufU32, yIdx))
					kb.StoreLocal(o0, kb.FAdd(kb.LoadLocal(kb.TF32, o0), r0))
					kb.StoreLocal(o1, kb.FAdd(kb.LoadLocal(kb.TF32, o1), r1))
				})
				kb.StoreU32(st.yBufU32, yIdx, kb.PackHalf2x16(kb.LoadLocal(kb.TF32, o0), kb.LoadLocal(kb.TF32, o1)))
			})
		}
	}
}

func (st *winoOutF4x4State) emitF32(t [4][6]uint32) {
	kb := st.kb
	chanBase := kb.IMul(st.oc, kb.IMul(st.h, st.w))
	for r := range uint32(4) {
		yr := kb.winogradF4x4AT1D(t[r])
		oh := addConstU32(kb, st.oh0, r)
		inH := kb.ULt(oh, st.h)
		rowBase := kb.IAdd(chanBase, kb.IMul(oh, st.w))
		for c := range uint32(4) {
			ow := addConstU32(kb, st.ow0, c)
			kb.If(kb.LogAnd(inH, kb.ULt(ow, st.w)), func() {
				outVal := kb.DeclareLocal(kb.TF32)
				kb.StoreLocal(outVal, kb.applyActivation(kb.FAdd(yr[c], st.bv), st.actMode))
				yIdx := kb.IAdd(rowBase, ow)
				kb.If(st.hasRes, func() {
					kb.StoreLocal(outVal, kb.FAdd(kb.LoadLocal(kb.TF32, outVal), kb.LoadF32(st.resBuf, yIdx)))
				})
				kb.StoreF32(st.yBuf, yIdx, kb.LoadLocal(kb.TF32, outVal))
			})
		}
	}
}

func addConstU32(kb *KernelBuilder, base, off uint32) uint32 {
	if off == 0 {
		return base
	}
	return kb.IAdd(base, kb.M.ConstantU32(kb.TU32, off))
}

// buildWinogradOutF4x4 transforms [36, Cout, ColStride] FP16 -> chunk of [Cout, H, W]
// FP32 or packed FP16 with fused bias, activation, and optional residual add.
// Dispatch: gx = (Cout*NumTilesPad + 255) / 256, gy = 1, gz = 1, local_size_x = 256.
func buildWinogradOutF4x4(outF16 bool) []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
		PCTypeU64,
		PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 72, 76}
	kb := NewKernelBuilder(256, types, offsets, false)
	kb.BeginMain(256)

	mBufU16 := kb.U64ToBuf(kb.PtrBufU16, kb.LoadPC(0, kb.TU64))
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	yAddr := kb.LoadPC(2, kb.TU64)
	yBuf, yBufU32 := kb.U64ToBuf(kb.PtrBufF32, yAddr), kb.U64ToBuf(kb.PtrBufU32, yAddr)
	cout, h, w := kb.LoadPC(3, kb.TU32), kb.LoadPC(4, kb.TU32), kb.LoadPC(5, kb.TU32)
	tilesH, tilesW, numTilesPad := kb.LoadPC(6, kb.TU32), kb.LoadPC(7, kb.TU32), kb.LoadPC(8, kb.TU32)
	hasBias, actMode, tileYStart := kb.LoadPC(9, kb.TU32), kb.LoadPC(10, kb.TU32), kb.LoadPC(11, kb.TU32)
	resAddr := kb.LoadPC(13, kb.TU64)
	hasRes := kb.u64NonZero(resAddr)
	resBuf, resBufU32 := kb.U64ToBuf(kb.PtrBufF32, resAddr), kb.U64ToBuf(kb.PtrBufU32, resAddr)
	colStridePC, baseCol := kb.LoadPC(14, kb.TU32), kb.LoadPC(15, kb.TU32)

	numTiles := kb.IMul(tilesH, tilesW)
	colStride := kb.Select(kb.TU32, kb.INe(colStridePC, kb.C0), colStridePC, numTilesPad)
	totalWork := kb.IMul(cout, numTilesPad)
	freqStride := kb.IMul(cout, colStride)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, totalWork), func() {
		oc := kb.UDiv(gid, numTilesPad)
		tIdx := kb.UMod(gid, numTilesPad)
		kb.If(kb.ULt(tIdx, numTiles), func() {
			srcCol := kb.IAdd(kb.IMul(oc, colStride), kb.IAdd(baseCol, tIdx))
			var t [4][6]uint32
			for c := range 6 {
				var col [6]uint32
				for r := range 6 {
					p := uint32(r*6 + c)
					idx := kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, p), freqStride), srcCol)
					col[r] = kb.UnpackFP16Low(kb.LoadU16AsU32(mBufU16, idx))
				}
				tc := kb.winogradF4x4AT1D(col)
				for r := range 4 {
					t[r][c] = tc[r]
				}
			}
			bVar := kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(bVar, kb.CF0)
			kb.If(kb.INe(hasBias, kb.C0), func() {
				kb.StoreLocal(bVar, kb.LoadF32(biasBuf, oc))
			})
			bv := kb.LoadLocal(kb.TF32, bVar)

			ty := kb.IAdd(tileYStart, kb.UDiv(tIdx, tilesW))
			tx := kb.UMod(tIdx, tilesW)
			oh0 := kb.Shl(ty, kb.C2)
			ow0 := kb.Shl(tx, kb.C2)
			st := &winoOutF4x4State{
				kb: kb, yBuf: yBuf, yBufU32: yBufU32,
				resBuf: resBuf, resBufU32: resBufU32, hasRes: hasRes, actMode: actMode,
				oc: oc, h: h, w: w, oh0: oh0, ow0: ow0, bv: bv,
			}
			if outF16 {
				st.emitF16(t)
			} else {
				st.emitF32(t)
			}
		})
	})
	return kb.EndMain()
}

// BuildWinogradOutF4x4 outputs FP32 [Cout, H, W].
func BuildWinogradOutF4x4() []uint32 {
	return buildWinogradOutF4x4(false)
}

// BuildWinogradOutF4x4OutF16 outputs packed FP16 [Cout, H, W] (requires even W and 4B-aligned Y/Res).
func BuildWinogradOutF4x4OutF16() []uint32 {
	return buildWinogradOutF4x4(true)
}
