package spirv

// Exact diagonally-normalized Cook-Toom Winograd F(4x4, 3x3) matrices for
// interpolation points {0, ±0.7, ±1.5, ∞}. Both G and B^T rows have unit L2 norm
// so U and V share uniform O(1) dynamic range in FP16 (~2.8x F(2x2) relative RMSE,
// ~2x better than raw {0, ±1, ±2, ∞}).
var (
	WinogradF4x4G = [6][3]float32{
		{1.0, 0.0, 0.0},
		{0.7602639486, 0.532184764, 0.3725293348},
		{0.7602639486, -0.532184764, 0.3725293348},
		{0.3468439878, 0.5202659817, 0.7803989726},
		{0.3468439878, -0.5202659817, 0.7803989726},
		{0.0, 0.0, 1.0},
	}
	WinogradF4x4BT = [6][6]float32{
		{0.3535705486, 0.0, -0.8787150142, 0.0, 0.3206989103, 0.0},
		{0.0, 0.524036513, 0.74862359, -0.2329051169, -0.3327215955, 0.0},
		{0.0, -0.524036513, 0.74862359, 0.2329051169, -0.3327215955, 0.0},
		{0.0, -0.3661148164, -0.2440765443, 0.7471730947, 0.4981153965, 0.0},
		{0.0, 0.3661148164, -0.2440765443, -0.7471730947, 0.4981153965, 0.0},
		{0.0, 0.3535705486, 0.0, -0.8787150142, 0.0, 0.3206989103},
	}
	WinogradF4x4AT = [4][6]float32{
		{2.8282898675, 2.29200663, 2.29200663, 0.7308204339, 0.7308204339, 0.0},
		{0.0, 1.604404641, -1.604404641, 1.0962306508, -1.0962306508, 0.0},
		{0.0, 1.1230832487, 1.1230832487, 1.6443459762, 1.6443459762, 0.0},
		{0.0, 0.7861582741, -0.7861582741, 2.4665189643, -2.4665189643, 3.1181895789},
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

// buildWinogradInF4x4 transforms [Cin, H, W] chunk -> [36, CinPad, ColStride] FP16.
// Reuses WinogradInF2x2PC where ColStrideU32 / BaseColU32 are interpreted in FP16 elements
// (default ColStride = NumTilesPad, BaseCol = 0). One thread handles one 6x6 input tile
// and writes coalesced u16 elements across the 36 frequencies.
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
	xBuf := kb.U64ToBuf(kb.PtrBufF32, xAddr)
	xBufU16 := kb.U64ToBuf(kb.PtrBufU16, xAddr)
	vBufU16 := kb.U64ToBuf(kb.PtrBufU16, kb.LoadPC(1, kb.TU64))
	cin := kb.LoadPC(2, kb.TU32)
	cinPad := kb.LoadPC(3, kb.TU32)
	h := kb.LoadPC(4, kb.TU32)
	w := kb.LoadPC(5, kb.TU32)
	tilesH := kb.LoadPC(6, kb.TU32)
	tilesW := kb.LoadPC(7, kb.TU32)
	numTilesPad := kb.LoadPC(8, kb.TU32)
	tileYStart := kb.LoadPC(9, kb.TU32)
	colStridePC := kb.LoadPC(10, kb.TU32)
	baseCol := kb.LoadPC(11, kb.TU32)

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

			var yValid [6]uint32
			var yBase [6]uint32
			for r := 0; r < 6; r++ {
				iy := oy0
				if r > 0 {
					iy = kb.SAdd(oy0, kb.M.ConstantS32(kb.TS32, int32(r)))
				}
				yValid[r] = kb.LogAnd(kb.SGe(iy, c0s), kb.SLt(iy, hS))
				yBase[r] = kb.IAdd(chanBase, kb.IMul(kb.UMin(kb.S32ToU32(iy), kb.ISub(h, kb.C1)), w))
			}
			var xValid [6]uint32
			var xSafe [6]uint32
			for c := 0; c < 6; c++ {
				ix := ox0
				if c > 0 {
					ix = kb.SAdd(ox0, kb.M.ConstantS32(kb.TS32, int32(c)))
				}
				xValid[c] = kb.LogAnd(kb.SGe(ix, c0s), kb.SLt(ix, wS))
				xSafe[c] = kb.UMin(kb.S32ToU32(ix), kb.ISub(w, kb.C1))
			}

			// Compute t = B^T d column-by-column to minimize live registers.
			var t [6][6]uint32
			for c := 0; c < 6; c++ {
				var col [6]uint32
				for r := 0; r < 6; r++ {
					ok := kb.LogAnd(yValid[r], xValid[c])
					var val uint32
					if inF16 {
						val = kb.UnpackFP16Low(kb.LoadU16AsU32(xBufU16, kb.IAdd(yBase[r], xSafe[c])))
					} else {
						val = kb.LoadF32(xBuf, kb.IAdd(yBase[r], xSafe[c]))
					}
					col[r] = kb.Select(kb.TF32, ok, val, kb.CF0)
				}
				tc := kb.winogradF4x4BT1D(col)
				for r := 0; r < 6; r++ {
					t[r][c] = tc[r]
				}
			}

			// Compute V = t * B row-by-row and emit FP16 immediately.
			for r := 0; r < 6; r++ {
				vr := kb.winogradF4x4BT1D(t[r])
				for c := 0; c < 6; c++ {
					p := uint32(r*6 + c)
					dstIdx := kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, p), freqStride), dstCol)
					kb.StoreU16(vBufU16, dstIdx, kb.f32ToF16U16(vr[c]))
				}
			}
		})
		kb.If(kb.LogNot(active), func() {
			zero16 := kb.M.NewID()
			kb.M.Op(OpUConvert, kb.TU16, zero16, kb.C0)
			for p := uint32(0); p < 36; p++ {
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

// buildWinogradOutF4x4 transforms [36, Cout, ColStride] FP16 -> chunk of [Cout, H, W]
// FP32 or packed FP16 with fused bias, activation, and optional residual add.
// Reuses WinogradOutF2x2PC where ColStrideU32 / BaseColU32 are interpreted in FP16 elements.
// Dispatch: gx = (Cout*NumTilesPad + 255) / 256, gy = 1, gz = 1, local_size_x = 256.
func buildWinogradOutF4x4(inF32M, outF16 bool) []uint32 {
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

	mAddr := kb.LoadPC(0, kb.TU64)
	mBufF32 := kb.U64ToBuf(kb.PtrBufF32, mAddr)
	mBufU16 := kb.U64ToBuf(kb.PtrBufU16, mAddr)
	biasBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	yAddr := kb.LoadPC(2, kb.TU64)
	yBuf := kb.U64ToBuf(kb.PtrBufF32, yAddr)
	yBufU32 := kb.U64ToBuf(kb.PtrBufU32, yAddr)
	cout := kb.LoadPC(3, kb.TU32)
	h := kb.LoadPC(4, kb.TU32)
	w := kb.LoadPC(5, kb.TU32)
	tilesH := kb.LoadPC(6, kb.TU32)
	tilesW := kb.LoadPC(7, kb.TU32)
	numTilesPad := kb.LoadPC(8, kb.TU32)
	hasBias := kb.LoadPC(9, kb.TU32)
	actMode := kb.LoadPC(10, kb.TU32)
	tileYStart := kb.LoadPC(11, kb.TU32)
	resAddr := kb.LoadPC(13, kb.TU64)
	hasRes := kb.u64NonZero(resAddr)
	resBuf := kb.U64ToBuf(kb.PtrBufF32, resAddr)
	resBufU32 := kb.U64ToBuf(kb.PtrBufU32, resAddr)
	colStridePC := kb.LoadPC(14, kb.TU32)
	baseCol := kb.LoadPC(15, kb.TU32)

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

			// Compute t = A^T M column-by-column (6 columns -> [4][6]).
			var t [4][6]uint32
			for c := 0; c < 6; c++ {
				var col [6]uint32
				for r := 0; r < 6; r++ {
					p := uint32(r*6 + c)
					idx := kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, p), freqStride), srcCol)
					if inF32M {
						col[r] = kb.LoadF32(mBufF32, idx)
					} else {
						col[r] = kb.UnpackFP16Low(kb.LoadU16AsU32(mBufU16, idx))
					}
				}
				tc := kb.winogradF4x4AT1D(col)
				for r := 0; r < 4; r++ {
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

			if outF16 {
				wHalf := kb.Shr(w, kb.C1)
				chanBaseHalf := kb.IMul(oc, kb.IMul(h, wHalf))
				owHalf0 := kb.Shr(ow0, kb.C1)
				for r := uint32(0); r < 4; r++ {
					yr := kb.winogradF4x4AT1D(t[r])
					oh := oh0
					if r > 0 {
						oh = kb.IAdd(oh0, kb.M.ConstantU32(kb.TU32, r))
					}
					inH := kb.ULt(oh, h)
					rowBaseHalf := kb.IAdd(chanBaseHalf, kb.IMul(oh, wHalf))
					for pair := uint32(0); pair < 2; pair++ {
						owH := owHalf0
						if pair == 1 {
							owH = kb.IAdd(owHalf0, kb.C1)
						}
						kb.If(kb.LogAnd(inH, kb.ULt(owH, wHalf)), func() {
							o0 := kb.DeclareLocal(kb.TF32)
							o1 := kb.DeclareLocal(kb.TF32)
							kb.StoreLocal(o0, kb.applyActivation(kb.FAdd(yr[pair*2], bv), actMode))
							kb.StoreLocal(o1, kb.applyActivation(kb.FAdd(yr[pair*2+1], bv), actMode))
							yIdx := kb.IAdd(rowBaseHalf, owH)
							kb.If(hasRes, func() {
								r0, r1 := kb.unpackHalf2(kb.LoadU32(resBufU32, yIdx))
								kb.StoreLocal(o0, kb.FAdd(kb.LoadLocal(kb.TF32, o0), r0))
								kb.StoreLocal(o1, kb.FAdd(kb.LoadLocal(kb.TF32, o1), r1))
							})
							kb.StoreU32(yBufU32, yIdx, kb.PackHalf2x16(kb.LoadLocal(kb.TF32, o0), kb.LoadLocal(kb.TF32, o1)))
						})
					}
				}
			} else {
				chanBase := kb.IMul(oc, kb.IMul(h, w))
				for r := uint32(0); r < 4; r++ {
					yr := kb.winogradF4x4AT1D(t[r])
					oh := oh0
					if r > 0 {
						oh = kb.IAdd(oh0, kb.M.ConstantU32(kb.TU32, r))
					}
					inH := kb.ULt(oh, h)
					rowBase := kb.IAdd(chanBase, kb.IMul(oh, w))
					for c := uint32(0); c < 4; c++ {
						ow := ow0
						if c > 0 {
							ow = kb.IAdd(ow0, kb.M.ConstantU32(kb.TU32, c))
						}
						kb.If(kb.LogAnd(inH, kb.ULt(ow, w)), func() {
							outVal := kb.DeclareLocal(kb.TF32)
							kb.StoreLocal(outVal, kb.applyActivation(kb.FAdd(yr[c], bv), actMode))
							yIdx := kb.IAdd(rowBase, ow)
							kb.If(hasRes, func() {
								kb.StoreLocal(outVal, kb.FAdd(kb.LoadLocal(kb.TF32, outVal), kb.LoadF32(resBuf, yIdx)))
							})
							kb.StoreF32(yBuf, yIdx, kb.LoadLocal(kb.TF32, outVal))
						})
					}
				}
			}
		})
	})
	return kb.EndMain()
}

// BuildWinogradOutF4x4 outputs FP32 [Cout, H, W].
func BuildWinogradOutF4x4() []uint32 {
	return buildWinogradOutF4x4(false, false)
}

// BuildWinogradOutF4x4OutF16 outputs packed FP16 [Cout, H, W] (requires even W and 4B-aligned Y/Res).
func BuildWinogradOutF4x4OutF16() []uint32 {
	return buildWinogradOutF4x4(false, true)
}

// BuildWinogradOutF4x4In32OutF16 reads FP32 M [36, Cout, ColStride] and outputs packed FP16 [Cout, H, W].
func BuildWinogradOutF4x4In32OutF16() []uint32 {
	return buildWinogradOutF4x4(true, true)
}

// BuildWinogradOutF4x4In32 reads FP32 M [36, Cout, ColStride] and outputs FP32 [Cout, H, W].
func BuildWinogradOutF4x4In32() []uint32 {
	return buildWinogradOutF4x4(true, false)
}
