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
	for c := range 4 {
		t[0][c] = kb.FSub(d[0][c], d[2][c])
		t[1][c] = kb.FAdd(d[1][c], d[2][c])
		t[2][c] = kb.FSub(d[2][c], d[1][c])
		t[3][c] = kb.FSub(d[1][c], d[3][c])
	}
	var v [16]uint32
	for r := range 4 {
		v[r*4+0] = kb.FSub(t[r][0], t[r][2])
		v[r*4+1] = kb.FAdd(t[r][1], t[r][2])
		v[r*4+2] = kb.FSub(t[r][2], t[r][1])
		v[r*4+3] = kb.FSub(t[r][1], t[r][3])
	}
	return v
}

type winoInF2x2State struct {
	kb         *KernelBuilder
	inF16      bool
	xBuf       uint32
	xBufU16    uint32
	h, w       uint32
	tilesW     uint32
	tileYStart uint32
	chanBase   uint32
	hS, wS     uint32
	c0s, c1s   uint32
}

func (st *winoInF2x2State) loadTile(tIdx uint32) [16]uint32 {
	kb := st.kb
	ty := kb.IAdd(st.tileYStart, kb.UDiv(tIdx, st.tilesW))
	tx := kb.UMod(tIdx, st.tilesW)
	oy0 := kb.SSub(kb.S32ToS32(kb.Shl(ty, kb.C1)), st.c1s)
	ox0 := kb.SSub(kb.S32ToS32(kb.Shl(tx, kb.C1)), st.c1s)
	var yValid, yBase, xValid, xSafe [4]uint32
	for r := range 4 {
		iy := st.offsetS32(oy0, r)
		yValid[r] = kb.LogAnd(kb.SGe(iy, st.c0s), kb.SLt(iy, st.hS))
		yBase[r] = kb.IAdd(st.chanBase, kb.IMul(kb.UMin(kb.S32ToU32(iy), kb.ISub(st.h, kb.C1)), st.w))
	}
	for c := range 4 {
		ix := st.offsetS32(ox0, c)
		xValid[c] = kb.LogAnd(kb.SGe(ix, st.c0s), kb.SLt(ix, st.wS))
		xSafe[c] = kb.UMin(kb.S32ToU32(ix), kb.ISub(st.w, kb.C1))
	}
	var d [4][4]uint32
	for r := range 4 {
		for c := range 4 {
			ok := kb.LogAnd(yValid[r], xValid[c])
			d[r][c] = kb.Select(kb.TF32, ok, st.loadElem(kb.IAdd(yBase[r], xSafe[c])), kb.CF0)
		}
	}
	return kb.winogradBtdB(d)
}

func (st *winoInF2x2State) offsetS32(base uint32, off int) uint32 {
	if off == 0 {
		return base
	}
	return st.kb.SAdd(base, st.kb.M.ConstantS32(st.kb.TS32, int32(off)))
}

func (st *winoInF2x2State) loadElem(idx uint32) uint32 {
	if st.inF16 {
		return st.kb.UnpackFP16Low(st.kb.LoadU16AsU32(st.xBufU16, idx))
	}
	return st.kb.LoadF32(st.xBuf, idx)
}

type winoTilePair struct {
	vBuf, freqStride, dstCol uint32
	inT0, inT1, t0, t1       uint32
}

func (st *winoInF2x2State) emitActive(a winoTilePair) {
	kb := st.kb
	var v0, v1 [16]uint32
	for p := range 16 {
		v0[p] = kb.DeclareLocal(kb.TF32)
		v1[p] = kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(v0[p], kb.CF0)
		kb.StoreLocal(v1[p], kb.CF0)
	}
	storeVec := func(cond, tIdx uint32, dst [16]uint32) {
		kb.If(cond, func() {
			vt := st.loadTile(tIdx)
			for p := range 16 {
				kb.StoreLocal(dst[p], vt[p])
			}
		})
	}
	storeVec(a.inT0, a.t0, v0)
	storeVec(a.inT1, a.t1, v1)
	for p := range 16 {
		packed := kb.PackHalf2x16(kb.LoadLocal(kb.TF32, v0[p]), kb.LoadLocal(kb.TF32, v1[p]))
		dstIdx := kb.IAdd(kb.IMul(kb.M.ConstantU32(kb.TU32, uint32(p)), a.freqStride), a.dstCol)
		kb.StoreU32(a.vBuf, dstIdx, packed)
	}
}

// buildWinogradInF2x2 transforms [Cin, H, W] FP32/FP16 chunk -> [16, CinPad, NumTilesPad] FP16.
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
	cin, cinPad := kb.LoadPC(2, kb.TU32), kb.LoadPC(3, kb.TU32)
	h, w := kb.LoadPC(4, kb.TU32), kb.LoadPC(5, kb.TU32)
	tilesH, tilesW := kb.LoadPC(6, kb.TU32), kb.LoadPC(7, kb.TU32)
	numTilesPad, tileYStart := kb.LoadPC(8, kb.TU32), kb.LoadPC(9, kb.TU32)
	colStridePC, baseColU32 := kb.LoadPC(10, kb.TU32), kb.LoadPC(11, kb.TU32)

	numTiles := kb.IMul(tilesH, tilesW)
	ntPadHalf := kb.Shr(numTilesPad, kb.C1)
	colStride := kb.Select(kb.TU32, kb.INe(colStridePC, kb.C0), colStridePC, ntPadHalf)
	totalWork := kb.IMul(cinPad, ntPadHalf)
	freqStride := kb.IMul(cinPad, colStride)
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
			st := &winoInF2x2State{
				kb: kb, inF16: inF16, xBuf: xBuf, xBufU16: xBufU16,
				h: h, w: w, tilesW: tilesW, tileYStart: tileYStart,
				chanBase: chanBase, hS: hS, wS: wS, c0s: c0s, c1s: c1s,
			}
			st.emitActive(winoTilePair{vBuf: vBuf, freqStride: freqStride, dstCol: dstCol, inT0: inT0, inT1: inT1, t0: t0, t1: t1})
		})
		kb.If(kb.LogNot(active), func() {
			for p := range 16 {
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

type winoOutF2x2State struct {
	kb         *KernelBuilder
	outF16     bool
	yBuf       uint32
	yBufU32    uint32
	resBuf     uint32
	resBufU32  uint32
	hasRes     uint32
	actMode    uint32
	h, w       uint32
	tilesW     uint32
	tileYStart uint32
	numTiles   uint32
	oc         uint32
	bv         uint32
	chanBase   uint32
}

func (st *winoOutF2x2State) emitTile(tIdx uint32, mv [4][4]uint32) {
	kb := st.kb
	kb.If(kb.ULt(tIdx, st.numTiles), func() {
		ty := kb.IAdd(st.tileYStart, kb.UDiv(tIdx, st.tilesW))
		tx := kb.UMod(tIdx, st.tilesW)
		oh0, ow0 := kb.Shl(ty, kb.C1), kb.Shl(tx, kb.C1)
		var t [2][4]uint32
		for c := range 4 {
			t[0][c] = kb.FAdd(kb.FAdd(mv[0][c], mv[1][c]), mv[2][c])
			t[1][c] = kb.FSub(kb.FSub(mv[1][c], mv[2][c]), mv[3][c])
		}
		var yv [2][2]uint32
		for r := range 2 {
			yv[r][0] = kb.FAdd(kb.FAdd(t[r][0], t[r][1]), t[r][2])
			yv[r][1] = kb.FSub(kb.FSub(t[r][1], t[r][2]), t[r][3])
		}
		if st.outF16 {
			st.emitTileF16(oh0, ow0, yv)
		} else {
			st.emitTileF32(oh0, ow0, yv)
		}
	})
}

func (st *winoOutF2x2State) emitTileF16(oh0, ow0 uint32, yv [2][2]uint32) {
	kb := st.kb
	wHalf := kb.Shr(st.w, kb.C1)
	chanBaseHalf := kb.IMul(st.oc, kb.IMul(st.h, wHalf))
	for r := range uint32(2) {
		oh := addBitU32(kb, oh0, r)
		kb.If(kb.LogAnd(kb.ULt(oh, st.h), kb.ULt(ow0, st.w)), func() {
			o0 := kb.DeclareLocal(kb.TF32)
			o1 := kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(o0, kb.applyActivation(kb.FAdd(yv[r][0], st.bv), st.actMode))
			kb.StoreLocal(o1, kb.applyActivation(kb.FAdd(yv[r][1], st.bv), st.actMode))
			yIdx := kb.IAdd(kb.IAdd(chanBaseHalf, kb.IMul(oh, wHalf)), kb.Shr(ow0, kb.C1))
			kb.If(st.hasRes, func() {
				r0, r1 := kb.unpackHalf2(kb.LoadU32(st.resBufU32, yIdx))
				kb.StoreLocal(o0, kb.FAdd(kb.LoadLocal(kb.TF32, o0), r0))
				kb.StoreLocal(o1, kb.FAdd(kb.LoadLocal(kb.TF32, o1), r1))
			})
			kb.StoreU32(st.yBufU32, yIdx, kb.PackHalf2x16(kb.LoadLocal(kb.TF32, o0), kb.LoadLocal(kb.TF32, o1)))
		})
	}
}

func (st *winoOutF2x2State) emitTileF32(oh0, ow0 uint32, yv [2][2]uint32) {
	kb := st.kb
	for r := range uint32(2) {
		oh := addBitU32(kb, oh0, r)
		inH := kb.ULt(oh, st.h)
		rowBase := kb.IAdd(st.chanBase, kb.IMul(oh, st.w))
		for c := range uint32(2) {
			ow := addBitU32(kb, ow0, c)
			kb.If(kb.LogAnd(inH, kb.ULt(ow, st.w)), func() {
				outVal := kb.DeclareLocal(kb.TF32)
				kb.StoreLocal(outVal, kb.applyActivation(kb.FAdd(yv[r][c], st.bv), st.actMode))
				yIdx := kb.IAdd(rowBase, ow)
				kb.If(st.hasRes, func() {
					kb.StoreLocal(outVal, kb.FAdd(kb.LoadLocal(kb.TF32, outVal), kb.LoadF32(st.resBuf, yIdx)))
				})
				kb.StoreF32(st.yBuf, yIdx, kb.LoadLocal(kb.TF32, outVal))
			})
		}
	}
}

func addBitU32(kb *KernelBuilder, base, off uint32) uint32 {
	if off == 1 {
		return kb.IAdd(base, kb.C1)
	}
	return base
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
	yBuf, yBufU32 := kb.U64ToBuf(kb.PtrBufF32, yAddr), kb.U64ToBuf(kb.PtrBufU32, yAddr)
	cout, h, w := kb.LoadPC(3, kb.TU32), kb.LoadPC(4, kb.TU32), kb.LoadPC(5, kb.TU32)
	tilesH, tilesW, numTilesPad := kb.LoadPC(6, kb.TU32), kb.LoadPC(7, kb.TU32), kb.LoadPC(8, kb.TU32)
	hasBias, actMode, tileYStart := kb.LoadPC(9, kb.TU32), kb.LoadPC(10, kb.TU32), kb.LoadPC(11, kb.TU32)
	resAddr := kb.LoadPC(13, kb.TU64)
	hasRes := kb.u64NonZero(resAddr)
	resBuf, resBufU32 := kb.U64ToBuf(kb.PtrBufF32, resAddr), kb.U64ToBuf(kb.PtrBufU32, resAddr)
	colStridePC, baseColU32 := kb.LoadPC(14, kb.TU32), kb.LoadPC(15, kb.TU32)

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
		for r := range 4 {
			for c := range 4 {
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
		st := &winoOutF2x2State{
			kb: kb, outF16: outF16, yBuf: yBuf, yBufU32: yBufU32,
			resBuf: resBuf, resBufU32: resBufU32, hasRes: hasRes, actMode: actMode,
			h: h, w: w, tilesW: tilesW, tileYStart: tileYStart, numTiles: numTiles,
			oc: oc, bv: kb.LoadLocal(kb.TF32, bVar), chanBase: kb.IMul(oc, kb.IMul(h, w)),
		}
		st.emitTile(t0, m0)
		st.emitTile(t1, m1)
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
