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

// CastFP8ColPC is the push-constant layout for BuildCastF16MulToFP8PerCol / BuildCastF32MulToFP8PerCol (48 bytes).
// Converts [Batch, Rows, Cols] FP16/FP32 -> [Batch, RowsPad, ColsPad] FP8_E4M3 + [Batch, Cols] FP32 scale.
// When AddrScaleK != 0, multiplies input[b, r, c] *= ScaleK[b, r] before computing per-column amax and quantizing.
// ColsPad must be a multiple of 16 (and RowsPad a multiple of 64 for FP8 CoopMat).
type CastFP8ColPC struct {
	AddrSrc    uint64
	AddrDst    uint64
	AddrScale  uint64
	AddrScaleK uint64
	Rows       uint32
	Cols       uint32
	RowsPad    uint32
	ColsPad    uint32
}

// buildCastMulToFP8PerCol quantizes [Batch, Rows, Cols] row-major (contiguous along Cols)
// into [Batch, RowsPad, ColsPad] FP8_E4M3 with dynamic per-column scales and optional per-row scaleK multiply.
// Uses 256 threads (8 Wave32s): 2 threads x 8 cols (=16 cols/WG) x 128 rows in parallel with 128-bit Vec4 loads
// and Wave32 shuffle reduction.
// Dispatch: gx = (Cols+15)/16, gy = Batch, gz = 1, local_size_x = 256, reqSG = 32.
func buildCastMulToFP8PerCol(inF16 bool) []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{0, 8, 16, 24, 32, 36, 40, 44}
	kb := NewKernelBuilder(256, types, offsets, true)
	tFP8 := kb.enableFP8E4M3(false)
	smem, ptrS := kb.DeclareWorkgroupF32(8 * 16) // 8 waves x 16 cols
	kb.BeginMain(256)

	srcAddr := kb.LoadPC(0, kb.TU64)
	dstU32 := kb.U64ToBuf(kb.PtrBufU32, kb.LoadPC(1, kb.TU64))
	scaleBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	scaleKAddr := kb.LoadPC(3, kb.TU64)
	hasScaleK := kb.u64NonZero(scaleKAddr)
	scaleKBuf := kb.U64ToBuf(kb.PtrBufF32, scaleKAddr)
	rows := kb.LoadPC(4, kb.TU32)
	cols := kb.LoadPC(5, kb.TU32)
	rowsPad := kb.LoadPC(6, kb.TU32)
	colsPad := kb.LoadPC(7, kb.TU32)

	lid := kb.LocalIdx()
	waveID := kb.Shr(lid, kb.C5)   // 0..7
	tx := kb.BitAnd(lid, kb.C1)    // 0..1 -> 8 cols/thread (16 cols/WG)
	ty := kb.Shr(lid, kb.C1)       // 0..127 -> 128 rows in parallel
	wgX := kb.WGIdX()
	b := kb.WGIdY()

	n0 := kb.Shl(wgX, kb.C4)                 // wgX * 16
	cBase := kb.IAdd(n0, kb.Shl(tx, kb.C3))  // n0 + tx*8
	dstColU32 := kb.IAdd(kb.Shl(wgX, kb.C2), kb.Shl(tx, kb.C1))
	colsPadU32 := kb.Shr(colsPad, kb.C2)
	inBatchOff := kb.IMul(b, kb.IMul(rows, cols))
	dstBatchOff := kb.IMul(b, kb.IMul(rowsPad, colsPadU32))
	skBatchOff := kb.IMul(b, rows)
	scBatchOff := kb.IMul(b, cols)
	c8 := kb.C8
	c16 := kb.C16
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	inv448 := kb.M.ConstantF32(kb.TF32, 1.0/448.0)
	minScale := kb.M.ConstantF32(kb.TF32, 1e-12)

	srcV4U32 := kb.U64ToBuf(kb.PtrBufVec4U32, srcAddr)
	srcV4F32 := kb.U64ToBuf(kb.PtrBufVec4F32, srcAddr)
	srcU32 := kb.U64ToBuf(kb.PtrBufU32, srcAddr)
	srcF32 := kb.U64ToBuf(kb.PtrBufF32, srcAddr)

	// Fast Vec4 path: Cols % 8 == 0 && (AddrSrc & 15) == 0.
	isAligned := kb.LogAnd(
		kb.IEq(kb.BitAnd(cols, kb.C7), kb.C0),
		kb.IEq(kb.BitAnd(kb.U64ToU32(srcAddr), kb.M.ConstantU32(kb.TU32, 15)), kb.C0),
	)

	var amax [8]uint32
	for j := 0; j < 8; j++ {
		amax[j] = kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(amax[j], kb.CF0)
	}
	updateAmax8 := func(v [8]uint32) {
		for j := 0; j < 8; j++ {
			kb.StoreLocal(amax[j], kb.FMax(kb.LoadLocal(kb.TF32, amax[j]), kb.FAbs(v[j])))
		}
	}

	loadSK := func(r uint32) uint32 {
		sK := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(sK, kb.CF1)
		kb.If(hasScaleK, func() {
			kb.StoreLocal(sK, kb.LoadF32(scaleKBuf, kb.IAdd(skBatchOff, r)))
		})
		return kb.LoadLocal(kb.TF32, sK)
	}

	load8Fast := func(r, sK uint32) [8]uint32 {
		var out [8]uint32
		if inF16 {
			v4 := kb.LoadVec4U32(srcV4U32, kb.Shr(kb.IAdd(inBatchOff, kb.IAdd(kb.IMul(r, cols), cBase)), kb.C3))
			for w := 0; w < 4; w++ {
				lo, hi := kb.unpackHalf2(kb.Extract(kb.TU32, v4, uint32(w)))
				out[w*2] = kb.FMul(lo, sK)
				out[w*2+1] = kb.FMul(hi, sK)
			}
		} else {
			baseV4 := kb.Shr(kb.IAdd(inBatchOff, kb.IAdd(kb.IMul(r, cols), cBase)), kb.C2)
			v0 := kb.LoadVec4F32(srcV4F32, baseV4)
			v1 := kb.LoadVec4F32(srcV4F32, kb.IAdd(baseV4, kb.C1))
			for j := 0; j < 4; j++ {
				out[j] = kb.FMul(kb.Extract(kb.TF32, v0, uint32(j)), sK)
				out[j+4] = kb.FMul(kb.Extract(kb.TF32, v1, uint32(j)), sK)
			}
		}
		return out
	}

	load8Slow := func(r, sK uint32) [8]uint32 {
		var locals [8]uint32
		for j := 0; j < 8; j++ {
			locals[j] = kb.DeclareLocal(kb.TF32)
			kb.StoreLocal(locals[j], kb.CF0)
		}
		rowOff := kb.IAdd(inBatchOff, kb.IMul(r, cols))
		for j := 0; j < 8; j++ {
			c := kb.IAdd(cBase, kb.M.ConstantU32(kb.TU32, uint32(j)))
			kb.If(kb.ULt(c, cols), func() {
				e := kb.IAdd(rowOff, c)
				if inF16 {
					word := kb.LoadU32(srcU32, kb.Shr(e, kb.C1))
					lo, hi := kb.unpackHalf2(word)
					isOdd := kb.INe(kb.BitAnd(e, kb.C1), kb.C0)
					kb.StoreLocal(locals[j], kb.FMul(kb.Select(kb.TF32, isOdd, hi, lo), sK))
				} else {
					kb.StoreLocal(locals[j], kb.FMul(kb.LoadF32(srcF32, e), sK))
				}
			})
		}
		var out [8]uint32
		for j := 0; j < 8; j++ {
			out[j] = kb.LoadLocal(kb.TF32, locals[j])
		}
		return out
	}

	// Pass 1: per-column amax (unbranched fast path for aligned Cols).
	kb.If(isAligned, func() {
		kb.If(hasScaleK, func() {
			kb.ForU32(ty, rows, c128, func(r uint32) {
				sK := kb.LoadF32(scaleKBuf, kb.IAdd(skBatchOff, r))
				updateAmax8(load8Fast(r, sK))
			})
		})
		kb.If(kb.LogNot(hasScaleK), func() {
			kb.ForU32(ty, rows, c128, func(r uint32) {
				updateAmax8(load8Fast(r, kb.CF1))
			})
		})
	})
	kb.If(kb.LogNot(isAligned), func() {
		kb.ForU32(ty, rows, c128, func(r uint32) {
			updateAmax8(load8Slow(r, loadSK(r)))
		})
	})

	// Wave32 shuffle reduction across the 16 rows in each wave sharing tx.
	var waveMax [8]uint32
	for j := 0; j < 8; j++ {
		m := kb.LoadLocal(kb.TF32, amax[j])
		for _, mask := range []uint32{2, 4, 8, 16} {
			m = kb.FMax(m, kb.SubgroupShuffleXorF32(m, kb.M.ConstantU32(kb.TU32, mask)))
		}
		waveMax[j] = m
	}
	lane := kb.SubLane()
	kb.If(kb.ULt(lane, kb.C2), func() {
		smBase := kb.IAdd(kb.IMul(waveID, c16), kb.Shl(tx, kb.C3))
		for j := uint32(0); j < 8; j++ {
			kb.StoreSharedF32(smem, ptrS, kb.IAdd(smBase, kb.M.ConstantU32(kb.TU32, j)), waveMax[j])
		}
	})
	kb.WorkgroupBarrier()

	// Threads 0..15 reduce the 8 waves for each of the 16 columns.
	kb.If(kb.ULt(lid, c16), func() {
		mx := kb.ForU32Accum(kb.C0, c8, kb.C1, kb.CF0, func(wy, acc uint32) uint32 {
			return kb.FMax(acc, kb.LoadSharedF32(smem, ptrS, kb.IAdd(kb.IMul(wy, c16), lid)))
		})
		sc := kb.FMax(kb.FMul(mx, inv448), minScale)
		invSc := kb.FDiv(kb.CF1, sc)
		kb.StoreSharedF32(smem, ptrS, lid, invSc)
		gCol := kb.IAdd(n0, lid)
		kb.If(kb.ULt(gCol, cols), func() {
			kb.StoreF32(scaleBuf, kb.IAdd(scBatchOff, gCol), sc)
		})
	})
	kb.WorkgroupBarrier()

	tx8 := kb.Shl(tx, kb.C3)
	var inv [8]uint32
	for j := uint32(0); j < 8; j++ {
		inv[j] = kb.LoadSharedF32(smem, ptrS, kb.IAdd(tx8, kb.M.ConstantU32(kb.TU32, j)))
	}

	storePacked8 := func(r uint32, v [8]uint32) {
		outIdx := kb.IAdd(dstBatchOff, kb.IAdd(kb.IMul(r, colsPadU32), dstColU32))
		p0 := kb.packF32x4ToFP8U32(tFP8,
			kb.FMul(v[0], inv[0]), kb.FMul(v[1], inv[1]), kb.FMul(v[2], inv[2]), kb.FMul(v[3], inv[3]))
		p1 := kb.packF32x4ToFP8U32(tFP8,
			kb.FMul(v[4], inv[4]), kb.FMul(v[5], inv[5]), kb.FMul(v[6], inv[6]), kb.FMul(v[7], inv[7]))
		kb.StoreU32(dstU32, outIdx, p0)
		kb.StoreU32(dstU32, kb.IAdd(outIdx, kb.C1), p1)
	}

	// Pass 2: quantize and store 2 packed u32 (8 FP8 bytes) per thread, zero-padding rows >= Rows.
	kb.If(isAligned, func() {
		kb.If(hasScaleK, func() {
			kb.ForU32(ty, rows, c128, func(r uint32) {
				sK := kb.LoadF32(scaleKBuf, kb.IAdd(skBatchOff, r))
				storePacked8(r, load8Fast(r, sK))
			})
		})
		kb.If(kb.LogNot(hasScaleK), func() {
			kb.ForU32(ty, rows, c128, func(r uint32) {
				storePacked8(r, load8Fast(r, kb.CF1))
			})
		})
	})
	kb.If(kb.LogNot(isAligned), func() {
		kb.ForU32(ty, rows, c128, func(r uint32) {
			storePacked8(r, load8Slow(r, loadSK(r)))
		})
	})
	kb.ForU32(kb.IAdd(rows, ty), rowsPad, c128, func(r uint32) {
		outIdx := kb.IAdd(dstBatchOff, kb.IAdd(kb.IMul(r, colsPadU32), dstColU32))
		kb.StoreU32(dstU32, outIdx, kb.C0)
		kb.StoreU32(dstU32, kb.IAdd(outIdx, kb.C1), kb.C0)
	})

	return kb.EndMain()
}

// BuildCastF16MulToFP8PerCol generates the FP16-input variant of buildCastMulToFP8PerCol.
func BuildCastF16MulToFP8PerCol() []uint32 {
	return buildCastMulToFP8PerCol(true)
}

// BuildCastF32MulToFP8PerCol generates the FP32-input variant of buildCastMulToFP8PerCol.
func BuildCastF32MulToFP8PerCol() []uint32 {
	return buildCastMulToFP8PerCol(false)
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
