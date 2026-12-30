package spirv

import "math"

// FlashDiffAttnPC is the push-constant layout for BuildFlashDiffAttn (88 bytes).
// Computes fused Differential Multi-Head Attention + subln LayerNorm + head-merge layout:
//   Q, K, V: [B, S, H*32] FP32 (H*32 == C, D_qk = 16 per half-head, D_v = 32 per head),
//            or strided column slices with row strides QStride/KStride/VStride (0 = H*32).
//   Mask:    optional [B, S] FP32 broadcast mask (0 = disabled)
//   Gamma:   [32] FP32 subln weight
//   Beta:    [32] FP32 subln bias
//   Out:     [B, S, H*32] FP32
type FlashDiffAttnPC struct {
	AddrQ     uint64
	AddrK     uint64
	AddrV     uint64
	AddrMask  uint64
	AddrGamma uint64
	AddrBeta  uint64
	AddrOut   uint64
	S         uint32
	H         uint32
	Lambda    float32
	Eps       float32
	QScale    float32
	QStride   uint32
	KStride   uint32
	VStride   uint32
	Pad0      uint32
}

// BuildFlashDiffAttn builds a fused FP32 Flash Differential Attention + subln LayerNorm kernel
// for S <= 128, D_qk = 16, D_v = 32, arbitrary H and B (used by PrecisionFP32 mode).
// Dispatch: gx = (S + 7) / 8, gy = H, gz = B, local_size_x = 256, reqSubgroupSize = 32.
func BuildFlashDiffAttn() []uint32 {
	types := []uint32{
		PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU64, PCTypeU64, PCTypeU64,
		PCTypeU32, PCTypeU32, PCTypeF32, PCTypeF32,
		PCTypeF32, PCTypeU32, PCTypeU32, PCTypeU32, PCTypeU32,
	}
	offsets := []uint32{
		0, 8, 16, 24,
		32, 40, 48,
		56, 60, 64, 68,
		72, 76, 80, 84, 88,
	}
	kb := NewKernelBuilder(256, types, offsets, true)

	const kvStride = uint32(33)
	kvLDS, ptrKV := kb.DeclareWorkgroupF32(128 * kvStride)
	qLDS, ptrQ := kb.DeclareWorkgroupF32(8 * 32)
	wLDS, ptrW := kb.DeclareWorkgroupF32(8 * 128)
	mLDS, ptrM := kb.DeclareWorkgroupF32(128)

	kb.BeginMain(256)

	qBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	kBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	vBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	maskAddr := kb.LoadPC(3, kb.TU64)
	hasMask := kb.u64NonZero(maskAddr)
	maskBuf := kb.U64ToBuf(kb.PtrBufF32, maskAddr)
	gBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64))
	bBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(5, kb.TU64))
	oBuf := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(6, kb.TU64))

	S := kb.LoadPC(7, kb.TU32)
	H := kb.LoadPC(8, kb.TU32)
	lambda := kb.LoadPC(9, kb.TF32)
	eps := kb.LoadPC(10, kb.TF32)
	qScale := kb.LoadPC(11, kb.TF32)
	qStridePC := kb.LoadPC(12, kb.TU32)
	kStridePC := kb.LoadPC(13, kb.TU32)
	vStridePC := kb.LoadPC(14, kb.TU32)

	wgX := kb.WGIdX()
	h := kb.WGIdY()
	b := kb.WGIdZ()
	lid := kb.LocalIdx()
	wave := kb.Shr(lid, kb.C5)
	lane := kb.BitAnd(lid, kb.M.ConstantU32(kb.TU32, 31))

	C := kb.Shl(H, kb.C5)
	qC := kb.Select(kb.TU32, kb.INe(qStridePC, kb.C0), qStridePC, C)
	kC := kb.Select(kb.TU32, kb.INe(kStridePC, kb.C0), kStridePC, C)
	vC := kb.Select(kb.TU32, kb.INe(vStridePC, kb.C0), vStridePC, C)
	c256 := kb.M.ConstantU32(kb.TU32, 256)
	c33 := kb.M.ConstantU32(kb.TU32, kvStride)
	c128 := kb.M.ConstantU32(kb.TU32, 128)
	c31 := kb.M.ConstantU32(kb.TU32, 31)
	bBase := kb.IMul(kb.IMul(b, S), C)
	hOff := kb.Shl(h, kb.C5)
	bhBase := kb.IAdd(bBase, hOff)
	qBHBase := kb.IAdd(kb.IMul(kb.IMul(b, S), qC), hOff)
	kBHBase := kb.IAdd(kb.IMul(kb.IMul(b, S), kC), hOff)
	vBHBase := kb.IAdd(kb.IMul(kb.IMul(b, S), vC), hOff)
	q0 := kb.Shl(wgX, kb.C3)
	qIdx := kb.IAdd(q0, wave)
	qValid := kb.ULt(qIdx, S)
	sTotal := kb.Shl(S, kb.C5)

	kb.ForU32(lid, sTotal, c256, func(idx uint32) {
		kRow := kb.Shr(idx, kb.C5)
		d := kb.BitAnd(idx, c31)
		gIdx := kb.IAdd(kBHBase, kb.IAdd(kb.IMul(kRow, kC), d))
		kb.StoreSharedF32(kvLDS, ptrKV, kb.IAdd(kb.IMul(kRow, c33), d), kb.LoadF32(kBuf, gIdx))
	})
	kb.If(qValid, func() {
		gIdx := kb.IAdd(qBHBase, kb.IAdd(kb.IMul(qIdx, qC), lane))
		kb.StoreSharedF32(qLDS, ptrQ, lid, kb.FMul(kb.LoadF32(qBuf, gIdx), qScale))
	})
	kb.If(kb.ULt(lid, S), func() {
		mv := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(mv, kb.CF0)
		kb.If(hasMask, func() {
			kb.StoreLocal(mv, kb.LoadF32(maskBuf, kb.IAdd(kb.IMul(b, S), lid)))
		})
		kb.StoreSharedF32(mLDS, ptrM, lid, kb.LoadLocal(kb.TF32, mv))
	})
	kb.WorkgroupBarrier()

	qBase := kb.Shl(wave, kb.C5)
	wBase := kb.IMul(wave, c128)
	negInf := kb.M.ConstantF32(kb.TF32, float32(math.Inf(-1)))

	var s1, s2 [4]uint32
	var validK [4]uint32
	max1 := negInf
	max2 := negInf
	for j := uint32(0); j < 4; j++ {
		k := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
		vk := kb.ULt(k, S)
		validK[j] = vk
		v1 := kb.DeclareLocal(kb.TF32)
		v2 := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(v1, negInf)
		kb.StoreLocal(v2, negInf)
		kb.If(vk, func() {
			mVal := kb.LoadSharedF32(mLDS, ptrM, k)
			kBase := kb.IMul(k, c33)
			acc1 := mVal
			acc2 := mVal
			for d := uint32(0); d < 16; d++ {
				cd := kb.M.ConstantU32(kb.TU32, d)
				cd16 := kb.M.ConstantU32(kb.TU32, d+16)
				acc1 = kb.FMA(kb.LoadSharedF32(qLDS, ptrQ, kb.IAdd(qBase, cd)),
					kb.LoadSharedF32(kvLDS, ptrKV, kb.IAdd(kBase, cd)), acc1)
				acc2 = kb.FMA(kb.LoadSharedF32(qLDS, ptrQ, kb.IAdd(qBase, cd16)),
					kb.LoadSharedF32(kvLDS, ptrKV, kb.IAdd(kBase, cd16)), acc2)
			}
			kb.StoreLocal(v1, acc1)
			kb.StoreLocal(v2, acc2)
		})
		s1[j] = kb.LoadLocal(kb.TF32, v1)
		s2[j] = kb.LoadLocal(kb.TF32, v2)
		max1 = kb.FMax(max1, s1[j])
		max2 = kb.FMax(max2, s2[j])
	}
	rMax1 := kb.SubgroupFMax(max1)
	rMax2 := kb.SubgroupFMax(max2)
	allNI1 := kb.FEq(rMax1, negInf)
	allNI2 := kb.FEq(rMax2, negInf)
	safeM1 := kb.Select(kb.TF32, allNI1, kb.CF0, rMax1)
	safeM2 := kb.Select(kb.TF32, allNI2, kb.CF0, rMax2)

	var e1, e2 [4]uint32
	sum1 := kb.CF0
	sum2 := kb.CF0
	for j := uint32(0); j < 4; j++ {
		kp1 := kb.LogAnd(validK[j], kb.LogNot(allNI1))
		kp2 := kb.LogAnd(validK[j], kb.LogNot(allNI2))
		x1 := kb.Select(kb.TF32, kp1, s1[j], safeM1)
		x2 := kb.Select(kb.TF32, kp2, s2[j], safeM2)
		ev1 := kb.Select(kb.TF32, kp1, kb.Exp(kb.FSub(x1, safeM1)), kb.CF0)
		ev2 := kb.Select(kb.TF32, kp2, kb.Exp(kb.FSub(x2, safeM2)), kb.CF0)
		e1[j] = ev1
		e2[j] = ev2
		sum1 = kb.FAdd(sum1, ev1)
		sum2 = kb.FAdd(sum2, ev2)
	}
	rSum1 := kb.SubgroupFAdd(sum1)
	rSum2 := kb.SubgroupFAdd(sum2)
	inv1 := kb.Select(kb.TF32, kb.FGt(rSum1, kb.CF0), kb.FDiv(kb.CF1, rSum1), kb.CF0)
	inv2 := kb.Select(kb.TF32, kb.FGt(rSum2, kb.CF0), kb.FDiv(kb.CF1, rSum2), kb.CF0)
	for j := uint32(0); j < 4; j++ {
		k := kb.IAdd(lane, kb.M.ConstantU32(kb.TU32, j*32))
		w := kb.FSub(kb.FMul(e1[j], inv1), kb.FMul(lambda, kb.FMul(e2[j], inv2)))
		kb.If(validK[j], func() {
			kb.StoreSharedF32(wLDS, ptrW, kb.IAdd(wBase, k), w)
		})
	}
	kb.WorkgroupBarrier()

	kb.ForU32(lid, sTotal, c256, func(idx uint32) {
		vRow := kb.Shr(idx, kb.C5)
		d := kb.BitAnd(idx, c31)
		gIdx := kb.IAdd(vBHBase, kb.IAdd(kb.IMul(vRow, vC), d))
		kb.StoreSharedF32(kvLDS, ptrKV, kb.IAdd(kb.IMul(vRow, c33), d), kb.LoadF32(vBuf, gIdx))
	})
	kb.WorkgroupBarrier()

	acc := kb.ForU32Accum(kb.C0, S, kb.C1, kb.CF0, func(k, cur uint32) uint32 {
		wv := kb.LoadSharedF32(wLDS, ptrW, kb.IAdd(wBase, k))
		vv := kb.LoadSharedF32(kvLDS, ptrKV, kb.IAdd(kb.IMul(k, c33), lane))
		return kb.FMA(wv, vv, cur)
	})
	inv32 := kb.M.ConstantF32(kb.TF32, 1.0/32.0)
	mean := kb.FMul(kb.SubgroupFAdd(acc), inv32)
	diff := kb.FSub(acc, mean)
	varSum := kb.SubgroupFAdd(kb.FMul(diff, diff))
	invStd := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(varSum, inv32), eps)))
	kb.If(qValid, func() {
		out := kb.FMA(kb.FMul(diff, invStd), kb.LoadF32(gBuf, lane), kb.LoadF32(bBuf, lane))
		oIdx := kb.IAdd(bhBase, kb.IAdd(kb.IMul(qIdx, C), lane))
		kb.StoreF32(oBuf, oIdx, out)
	})
	return kb.EndMain()
}
