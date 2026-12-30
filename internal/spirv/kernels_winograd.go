package spirv

// WinogradInF2x2PC is the push-constant layout for BuildWinogradInF2x2 (56 bytes).
// Transforms a spatial tile-row chunk [TileYStart, TileYStart+TilesHChunk) of
// [Cin, H, W] FP32 -> [16, CinPad, ColStrideU32*2] FP16 (u32 packed pairs).
// When ColStrideU32 is 0 it defaults to NumTilesPad/2 (single-batch compact layout).
type WinogradInF2x2PC struct {
	AddrX        uint64
	AddrV        uint64
	Cin          uint32
	CinPad       uint32
	H            uint32
	W            uint32
	TilesH       uint32 // chunk height in 2x2 output tiles
	TilesW       uint32
	NumTilesPad  uint32 // alignUp(TilesH*TilesW, 8)
	TileYStart   uint32
	ColStrideU32 uint32 // optional total u32 columns per channel (0 = NumTilesPad/2)
	BaseColU32   uint32 // optional starting u32 column for this batch slot
}

// WinogradOutF2x2PC is the push-constant layout for BuildWinogradOutF2x2 (80 bytes).
// Transforms [16, Cout, ColStrideU32*2] FP16 (u32 packed pairs) -> spatial tile-row chunk
// of [Cout, H, W] FP32 with optional fused bias, activation, and residual add.
type WinogradOutF2x2PC struct {
	AddrM        uint64
	AddrBias     uint64
	AddrY        uint64
	Cout         uint32
	H            uint32
	W            uint32
	TilesH       uint32 // chunk height in 2x2 output tiles
	TilesW       uint32
	NumTilesPad  uint32 // alignUp(TilesH*TilesW, 8)
	HasBias      uint32
	ActMode      uint32
	TileYStart   uint32
	Pad0         uint32
	AddrRes      uint64 // optional [Cout, H, W] FP32 residual (0 = disabled)
	ColStrideU32 uint32 // optional total u32 columns per channel (0 = NumTilesPad/2)
	BaseColU32   uint32 // optional starting u32 column for this batch slot
}

// winogradBtdB computes the 16-element Winograd F(2x2, 3x3) input transform V = B^T d B.
func (kb *KernelBuilder) winogradBtdB(d [4][4]uint32) [16]uint32 {
	var t [4][4]uint32
	for c := 0; c < 4; c++ {
		t[0][c] = kb.FSub(d[0][c], d[2][c])
		t[1][c] = kb.FAdd(d[1][c], d[2][c])
		t[2][c] = kb.FSub(d[2][c], d[1][c])
		t[3][c] = kb.FSub(d[1][c], d[3][c])
	}
	var v [16]uint32
	for r := 0; r < 4; r++ {
		v[r*4+0] = kb.FSub(t[r][0], t[r][2])
		v[r*4+1] = kb.FAdd(t[r][1], t[r][2])
		v[r*4+2] = kb.FSub(t[r][2], t[r][1])
		v[r*4+3] = kb.FSub(t[r][1], t[r][3])
	}
	return v
}

// BuildWinogradInF2x2 transforms [Cin, H, W] FP32 chunk -> [16, CinPad, NumTilesPad] FP16.
// Each thread computes 2 consecutive tiles in flattened chunk order (coalesced u32 stores).
// Dispatch: gx = (CinPad*(NumTilesPad/2) + 255) / 256, gy = 1, gz = 1, local_size_x = 256.
func buildWinogradInF2x2(inF16 bool) []uint32 {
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
	vBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
	cin := kb.LoadPC(2, kb.TU32)
	cinPad := kb.LoadPC(3, kb.TU32)
	h := kb.LoadPC(4, kb.TU32)
	w := kb.LoadPC(5, kb.TU32)
	tilesH := kb.LoadPC(6, kb.TU32)
	tilesW := kb.LoadPC(7, kb.TU32)
	numTilesPad := kb.LoadPC(8, kb.TU32)
	tileYStart := kb.LoadPC(9, kb.TU32)
	colStridePC := kb.LoadPC(10, kb.TU32)
	baseColU32 := kb.LoadPC(11, kb.TU32)

	numTiles := kb.IMul(tilesH, tilesW)
	ntPadHalf := kb.Shr(numTilesPad, kb.C1)
	colStride := kb.Select(kb.TU32, kb.INe(colStridePC, kb.C0), colStridePC, ntPadHalf)
	totalWork := kb.IMul(cinPad, ntPadHalf)
	freqStride := kb.IMul(cinPad, colStride) // u32 elements per frequency p in [0..15]
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, totalWork), func() {
		ic := kb.UDiv(gid, ntPadHalf)
		pair := kb.UMod(gid, ntPadHalf)
		dstCol := kb.IAdd(kb.IMul(ic, colStride), kb.IAdd(baseColU32, pair))
		t0 := kb.Shl(pair, kb.C1)
		t1 := kb.IAdd(t0, kb.C1)

		inC := kb.ULt(ic, cin)
		inT0 := kb.ULt(t0, numTiles)
		inT1 := kb.ULt(t1, numTiles)
		active := kb.LogAnd(inC, kb.LogOr(inT0, inT1))

		kb.If(active, func() {
			hw := kb.IMul(h, w)
			chanBase := kb.IMul(ic, hw)
			hS := kb.S32ToS32(h)
			wS := kb.S32ToS32(w)
			c0s := kb.M.ConstantS32(kb.TS32, 0)
			c1s := kb.M.ConstantS32(kb.TS32, 1)

			loadTile := func(tIdx uint32) [16]uint32 {
				ty := kb.IAdd(tileYStart, kb.UDiv(tIdx, tilesW))
				tx := kb.UMod(tIdx, tilesW)
				oy0 := kb.SSub(kb.S32ToS32(kb.Shl(ty, kb.C1)), c1s)
				ox0 := kb.SSub(kb.S32ToS32(kb.Shl(tx, kb.C1)), c1s)
				var d [4][4]uint32
				var yValid [4]uint32
				var yBase [4]uint32
				for r := 0; r < 4; r++ {
					iy := oy0
					if r > 0 {
						iy = kb.SAdd(oy0, kb.M.ConstantS32(kb.TS32, int32(r)))
					}
					yValid[r] = kb.LogAnd(kb.SGe(iy, c0s), kb.SLt(iy, hS))
					yBase[r] = kb.IAdd(chanBase, kb.IMul(kb.UMin(kb.S32ToU32(iy), kb.ISub(h, kb.C1)), w))
				}
				var xValid [4]uint32
				var xSafe [4]uint32
				for c := 0; c < 4; c++ {
					ix := ox0
					if c > 0 {
						ix = kb.SAdd(ox0, kb.M.ConstantS32(kb.TS32, int32(c)))
					}
					xValid[c] = kb.LogAnd(kb.SGe(ix, c0s), kb.SLt(ix, wS))
					xSafe[c] = kb.UMin(kb.S32ToU32(ix), kb.ISub(w, kb.C1))
				}
				for r := 0; r < 4; r++ {
					for c := 0; c < 4; c++ {
						ok := kb.LogAnd(yValid[r], xValid[c])
						var val uint32
						if inF16 {
							val = kb.UnpackFP16Low(kb.LoadU16AsU32(xBufU16, kb.IAdd(yBase[r], xSafe[c])))
						} else {
							val = kb.LoadF32(xBuf, kb.IAdd(yBase[r], xSafe[c]))
						}
						d[r][c] = kb.Select(kb.TF32, ok, val, kb.CF0)
					}
				}
				return kb.winogradBtdB(d)
			}

			var v0, v1 [16]uint32
			for p := 0; p < 16; p++ {
				v0[p] = kb.DeclareLocal(kb.TF32)
				v1[p] = kb.DeclareLocal(kb.TF32)
				kb.StoreLocal(v0[p], kb.CF0)
				kb.StoreLocal(v1[p], kb.CF0)
			}
			kb.If(inT0, func() {
				vt := loadTile(t0)
				for p := 0; p < 16; p++ {
					kb.StoreLocal(v0[p], vt[p])
				}
			})
			kb.If(inT1, func() {
				vt := loadTile(t1)
				for p := 0; p < 16; p++ {
					kb.StoreLocal(v1[p], vt[p])
				}
			})
			for p := 0; p < 16; p++ {
				packed := kb.PackHalf2x16(kb.LoadLocal(kb.TF32, v0[p]), kb.LoadLocal(kb.TF32, v1[p]))
				dstIdx := kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(p)), freqStride), dstCol)
				kb.StoreU32(vBuf, dstIdx, packed)
			}
		})
		kb.If(kb.LogNot(active), func() {
			for p := 0; p < 16; p++ {
				dstIdx := kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(p)), freqStride), dstCol)
				kb.StoreU32(vBuf, dstIdx, kb.C0)
			}
		})
	})
	return kb.EndMain()
}

// BuildWinogradInF2x2 transforms [Cin, H, W] FP32 chunk -> [16, CinPad, NumTilesPad] FP16.
func BuildWinogradInF2x2() []uint32 {
	return buildWinogradInF2x2(false)
}

// BuildWinogradInF2x2InF16 transforms [Cin, H, W] FP16 chunk -> [16, CinPad, NumTilesPad] FP16.
func BuildWinogradInF2x2InF16() []uint32 {
	return buildWinogradInF2x2(true)
}

// buildWinogradOutF2x2 transforms [16, Cout, NumTilesPad] FP16 (u32 packed pairs) ->
// chunk of [Cout, H, W] FP32 or packed FP16 with fused bias, activation, and optional residual add.
// Dispatch: gx = (Cout*(NumTilesPad/2) + 255) / 256, gy = 1, gz = 1, local_size_x = 256.
func buildWinogradOutF2x2(outF16 bool) []uint32 {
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

	mBuf := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(0, kb.TU64))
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
	baseColU32 := kb.LoadPC(15, kb.TU32)

	numTiles := kb.IMul(tilesH, tilesW)
	ntPadHalf := kb.Shr(numTilesPad, kb.C1)
	colStride := kb.Select(kb.TU32, kb.INe(colStridePC, kb.C0), colStridePC, ntPadHalf)
	totalWork := kb.IMul(cout, ntPadHalf)
	freqStride := kb.IMul(cout, colStride)
	gid := kb.GIdX()

	kb.If(kb.ULt(gid, totalWork), func() {
		oc := kb.UDiv(gid, ntPadHalf)
		pair := kb.UMod(gid, ntPadHalf)
		srcCol := kb.IAdd(kb.IMul(oc, colStride), kb.IAdd(baseColU32, pair))
		t0 := kb.Shl(pair, kb.C1)
		t1 := kb.IAdd(t0, kb.C1)

		var m0, m1 [4][4]uint32
		for r := 0; r < 4; r++ {
			for c := 0; c < 4; c++ {
				p := uint32(r*4 + c)
				packed := kb.LoadU32(mBuf, kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, p), freqStride), srcCol))
				m0[r][c], m1[r][c] = kb.unpackHalf2(packed)
			}
		}

		bVar := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(bVar, kb.CF0)
		kb.If(kb.INe(hasBias, kb.C0), func() {
			kb.StoreLocal(bVar, kb.LoadF32(biasBuf, oc))
		})
		bv := kb.LoadLocal(kb.TF32, bVar)
		chanBase := kb.IMul(oc, kb.IMul(h, w))

		emitTile := func(tIdx uint32, mv [4][4]uint32) {
			kb.If(kb.ULt(tIdx, numTiles), func() {
				ty := kb.IAdd(tileYStart, kb.UDiv(tIdx, tilesW))
				tx := kb.UMod(tIdx, tilesW)
				oh0 := kb.Shl(ty, kb.C1)
				ow0 := kb.Shl(tx, kb.C1)

				var t [2][4]uint32
				for c := 0; c < 4; c++ {
					t[0][c] = kb.FAdd(kb.FAdd(mv[0][c], mv[1][c]), mv[2][c])
					t[1][c] = kb.FSub(kb.FSub(mv[1][c], mv[2][c]), mv[3][c])
				}
				var yv [2][2]uint32
				for r := 0; r < 2; r++ {
					yv[r][0] = kb.FAdd(kb.FAdd(t[r][0], t[r][1]), t[r][2])
					yv[r][1] = kb.FSub(kb.FSub(t[r][1], t[r][2]), t[r][3])
				}
				if outF16 {
					// W is even, so (ow0, ow0+1) is always a single u32 pair in [Cout, H, W/2].
					wHalf := kb.Shr(w, kb.C1)
					chanBaseHalf := kb.IMul(oc, kb.IMul(h, wHalf))
					for r := uint32(0); r < 2; r++ {
						oh := oh0
						if r == 1 {
							oh = kb.IAdd(oh0, kb.C1)
						}
						kb.If(kb.LogAnd(kb.ULt(oh, h), kb.ULt(ow0, w)), func() {
							o0 := kb.DeclareLocal(kb.TF32)
							o1 := kb.DeclareLocal(kb.TF32)
							kb.StoreLocal(o0, kb.applyActivation(kb.FAdd(yv[r][0], bv), actMode))
							kb.StoreLocal(o1, kb.applyActivation(kb.FAdd(yv[r][1], bv), actMode))
							yIdx := kb.IAdd(kb.IAdd(chanBaseHalf, kb.IMul(oh, wHalf)), kb.Shr(ow0, kb.C1))
							kb.If(hasRes, func() {
								r0, r1 := kb.unpackHalf2(kb.LoadU32(resBufU32, yIdx))
								kb.StoreLocal(o0, kb.FAdd(kb.LoadLocal(kb.TF32, o0), r0))
								kb.StoreLocal(o1, kb.FAdd(kb.LoadLocal(kb.TF32, o1), r1))
							})
							kb.StoreU32(yBufU32, yIdx, kb.PackHalf2x16(kb.LoadLocal(kb.TF32, o0), kb.LoadLocal(kb.TF32, o1)))
						})
					}
				} else {
					for r := uint32(0); r < 2; r++ {
						oh := oh0
						if r == 1 {
							oh = kb.IAdd(oh0, kb.C1)
						}
						inH := kb.ULt(oh, h)
						rowBase := kb.IAdd(chanBase, kb.IMul(oh, w))
						for c := uint32(0); c < 2; c++ {
							ow := ow0
							if c == 1 {
								ow = kb.IAdd(ow0, kb.C1)
							}
							kb.If(kb.LogAnd(inH, kb.ULt(ow, w)), func() {
								outVal := kb.DeclareLocal(kb.TF32)
								kb.StoreLocal(outVal, kb.applyActivation(kb.FAdd(yv[r][c], bv), actMode))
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
		}
		emitTile(t0, m0)
		emitTile(t1, m1)
	})
	return kb.EndMain()
}

// BuildWinogradOutF2x2 outputs FP32 [Cout, H, W].
func BuildWinogradOutF2x2() []uint32 {
	return buildWinogradOutF2x2(false)
}

// BuildWinogradOutF2x2OutF16 outputs packed FP16 [Cout, H, W] (requires even W and 4B-aligned Y/Res).
func BuildWinogradOutF2x2OutF16() []uint32 {
	return buildWinogradOutF2x2(true)
}
