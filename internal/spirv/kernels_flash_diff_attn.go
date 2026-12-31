package spirv

import "math"

// FlashDiffAttnPC is the push-constant layout for BuildFlashDiffAttn (88 bytes).
// Computes fused Differential Multi-Head Attention + subln LayerNorm + head-merge layout:
//
//	Q, K, V: [B, S, H*32] FP32 (H*32 == C, D_qk = 16 per half-head, D_v = 32 per head),
//	         or strided column slices with row strides QStride/KStride/VStride (0 = H*32).
//	Mask:    optional [B, S] FP32 broadcast mask (0 = disabled)
//	Gamma:   [32] FP32 subln weight
//	Beta:    [32] FP32 subln bias
//	Out:     [B, S, H*32] FP32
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

type fdaFP32State struct {
	kb      *KernelBuilder
	kvLDS   uint32
	ptrKV   uint32
	qLDS    uint32
	ptrQ    uint32
	wLDS    uint32
	ptrW    uint32
	mLDS    uint32
	ptrM    uint32
	qBuf    uint32
	kBuf    uint32
	vBuf    uint32
	maskBuf uint32
	hasMask uint32
	gBuf    uint32
	bBuf    uint32
	oBuf    uint32
	S, C    uint32
	lambda  uint32
	eps     uint32
	qScale  uint32
	qC, kC  uint32
	vC      uint32
	c256    uint32
	c33     uint32
	c128    uint32
	c31     uint32
	b       uint32
	lid     uint32
	wave    uint32
	lane    uint32
	qIdx    uint32
	qValid  uint32
	sTotal  uint32
	bhBase  uint32
	qBHBase uint32
	kBHBase uint32
	vBHBase uint32
	negInf  uint32
}

func newFDAFP32Builder() *fdaFP32State {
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
	st := &fdaFP32State{
		kb: kb, kvLDS: kvLDS, ptrKV: ptrKV, qLDS: qLDS, ptrQ: ptrQ,
		wLDS: wLDS, ptrW: ptrW, mLDS: mLDS, ptrM: ptrM,
		qBuf: qBuf, kBuf: kBuf, vBuf: vBuf,
		hasMask: kb.u64NonZero(maskAddr), maskBuf: kb.U64ToBuf(kb.PtrBufF32, maskAddr),
		gBuf: kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(4, kb.TU64)),
		bBuf: kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(5, kb.TU64)),
		oBuf: kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(6, kb.TU64)),
		S:    kb.LoadPC(7, kb.TU32),
	}
	H := kb.LoadPC(8, kb.TU32)
	st.lambda = kb.LoadPC(9, kb.TF32)
	st.eps = kb.LoadPC(10, kb.TF32)
	st.qScale = kb.LoadPC(11, kb.TF32)
	qStridePC, kStridePC, vStridePC := kb.LoadPC(12, kb.TU32), kb.LoadPC(13, kb.TU32), kb.LoadPC(14, kb.TU32)
	wgX, h, b := kb.WGIdX(), kb.WGIdY(), kb.WGIdZ()
	st.b, st.lid = b, kb.LocalIdx()
	st.wave = kb.Shr(st.lid, kb.C5)
	st.lane = kb.BitAnd(st.lid, kb.M.ConstantU32(kb.TU32, 31))
	st.C = kb.Shl(H, kb.C5)
	st.qC = kb.Select(kb.TU32, kb.INe(qStridePC, kb.C0), qStridePC, st.C)
	st.kC = kb.Select(kb.TU32, kb.INe(kStridePC, kb.C0), kStridePC, st.C)
	st.vC = kb.Select(kb.TU32, kb.INe(vStridePC, kb.C0), vStridePC, st.C)
	st.c256 = kb.M.ConstantU32(kb.TU32, 256)
	st.c33 = kb.M.ConstantU32(kb.TU32, kvStride)
	st.c128 = kb.M.ConstantU32(kb.TU32, 128)
	st.c31 = kb.M.ConstantU32(kb.TU32, 31)
	bBase := kb.IMul(kb.IMul(b, st.S), st.C)
	hOff := kb.Shl(h, kb.C5)
	st.bhBase = kb.IAdd(bBase, hOff)
	st.qBHBase = kb.IAdd(kb.IMul(kb.IMul(b, st.S), st.qC), hOff)
	st.kBHBase = kb.IAdd(kb.IMul(kb.IMul(b, st.S), st.kC), hOff)
	st.vBHBase = kb.IAdd(kb.IMul(kb.IMul(b, st.S), st.vC), hOff)
	st.qIdx = kb.IAdd(kb.Shl(wgX, kb.C3), st.wave)
	st.qValid = kb.ULt(st.qIdx, st.S)
	st.sTotal = kb.Shl(st.S, kb.C5)
	return st
}

func (st *fdaFP32State) emitLoadQKM() {
	kb := st.kb
	kb.ForU32(st.lid, st.sTotal, st.c256, func(idx uint32) {
		kRow := kb.Shr(idx, kb.C5)
		d := kb.BitAnd(idx, st.c31)
		gIdx := kb.IAdd(st.kBHBase, kb.IAdd(kb.IMul(kRow, st.kC), d))
		kb.StoreSharedF32(st.kvLDS, st.ptrKV, kb.IAdd(kb.IMul(kRow, st.c33), d), kb.LoadF32(st.kBuf, gIdx))
	})
	kb.If(st.qValid, func() {
		gIdx := kb.IAdd(st.qBHBase, kb.IAdd(kb.IMul(st.qIdx, st.qC), st.lane))
		kb.StoreSharedF32(st.qLDS, st.ptrQ, st.lid, kb.FMul(kb.LoadF32(st.qBuf, gIdx), st.qScale))
	})
	kb.If(kb.ULt(st.lid, st.S), func() {
		mv := kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(mv, kb.CF0)
		kb.If(st.hasMask, func() {
			kb.StoreLocal(mv, kb.LoadF32(st.maskBuf, kb.IAdd(kb.IMul(st.b, st.S), st.lid)))
		})
		kb.StoreSharedF32(st.mLDS, st.ptrM, st.lid, kb.LoadLocal(kb.TF32, mv))
	})
	kb.WorkgroupBarrier()
}

func (st *fdaFP32State) emitAttentionWeights() uint32 {
	kb := st.kb
	qBase := kb.Shl(st.wave, kb.C5)
	wBase := kb.IMul(st.wave, st.c128)
	st.negInf = kb.M.ConstantF32(kb.TF32, float32(math.Inf(-1)))
	var s1, s2, validK [4]uint32
	max1, max2 := st.negInf, st.negInf
	for j := range uint32(4) {
		k := kb.IAdd(st.lane, kb.M.ConstantU32(kb.TU32, j*32))
		vk := kb.ULt(k, st.S)
		validK[j] = vk
		v1, v2 := kb.DeclareLocal(kb.TF32), kb.DeclareLocal(kb.TF32)
		kb.StoreLocal(v1, st.negInf)
		kb.StoreLocal(v2, st.negInf)
		kb.If(vk, func() {
			mVal := kb.LoadSharedF32(st.mLDS, st.ptrM, k)
			kBase := kb.IMul(k, st.c33)
			acc1, acc2 := mVal, mVal
			for d := range uint32(16) {
				cd, cd16 := kb.M.ConstantU32(kb.TU32, d), kb.M.ConstantU32(kb.TU32, d+16)
				acc1 = kb.FMA(kb.LoadSharedF32(st.qLDS, st.ptrQ, kb.IAdd(qBase, cd)),
					kb.LoadSharedF32(st.kvLDS, st.ptrKV, kb.IAdd(kBase, cd)), acc1)
				acc2 = kb.FMA(kb.LoadSharedF32(st.qLDS, st.ptrQ, kb.IAdd(qBase, cd16)),
					kb.LoadSharedF32(st.kvLDS, st.ptrKV, kb.IAdd(kBase, cd16)), acc2)
			}
			kb.StoreLocal(v1, acc1)
			kb.StoreLocal(v2, acc2)
		})
		s1[j], s2[j] = kb.LoadLocal(kb.TF32, v1), kb.LoadLocal(kb.TF32, v2)
		max1, max2 = kb.FMax(max1, s1[j]), kb.FMax(max2, s2[j])
	}
	rMax1, rMax2 := kb.SubgroupFMax(max1), kb.SubgroupFMax(max2)
	allNI1, allNI2 := kb.FEq(rMax1, st.negInf), kb.FEq(rMax2, st.negInf)
	safeM1 := kb.Select(kb.TF32, allNI1, kb.CF0, rMax1)
	safeM2 := kb.Select(kb.TF32, allNI2, kb.CF0, rMax2)

	var e1, e2 [4]uint32
	sum1, sum2 := kb.CF0, kb.CF0
	for j := range uint32(4) {
		kp1 := kb.LogAnd(validK[j], kb.LogNot(allNI1))
		kp2 := kb.LogAnd(validK[j], kb.LogNot(allNI2))
		x1 := kb.Select(kb.TF32, kp1, s1[j], safeM1)
		x2 := kb.Select(kb.TF32, kp2, s2[j], safeM2)
		ev1 := kb.Select(kb.TF32, kp1, kb.Exp(kb.FSub(x1, safeM1)), kb.CF0)
		ev2 := kb.Select(kb.TF32, kp2, kb.Exp(kb.FSub(x2, safeM2)), kb.CF0)
		e1[j], e2[j] = ev1, ev2
		sum1, sum2 = kb.FAdd(sum1, ev1), kb.FAdd(sum2, ev2)
	}
	rSum1, rSum2 := kb.SubgroupFAdd(sum1), kb.SubgroupFAdd(sum2)
	inv1 := kb.Select(kb.TF32, kb.FGt(rSum1, kb.CF0), kb.FDiv(kb.CF1, rSum1), kb.CF0)
	inv2 := kb.Select(kb.TF32, kb.FGt(rSum2, kb.CF0), kb.FDiv(kb.CF1, rSum2), kb.CF0)
	for j := range uint32(4) {
		k := kb.IAdd(st.lane, kb.M.ConstantU32(kb.TU32, j*32))
		w := kb.FSub(kb.FMul(e1[j], inv1), kb.FMul(st.lambda, kb.FMul(e2[j], inv2)))
		kb.If(validK[j], func() {
			kb.StoreSharedF32(st.wLDS, st.ptrW, kb.IAdd(wBase, k), w)
		})
	}
	kb.WorkgroupBarrier()
	return wBase
}

func (st *fdaFP32State) emitValueAndNorm(wBase uint32) {
	kb := st.kb
	kb.ForU32(st.lid, st.sTotal, st.c256, func(idx uint32) {
		vRow := kb.Shr(idx, kb.C5)
		d := kb.BitAnd(idx, st.c31)
		gIdx := kb.IAdd(st.vBHBase, kb.IAdd(kb.IMul(vRow, st.vC), d))
		kb.StoreSharedF32(st.kvLDS, st.ptrKV, kb.IAdd(kb.IMul(vRow, st.c33), d), kb.LoadF32(st.vBuf, gIdx))
	})
	kb.WorkgroupBarrier()

	acc := kb.ForU32Accum(kb.C0, st.S, kb.C1, kb.CF0, func(k, cur uint32) uint32 {
		wv := kb.LoadSharedF32(st.wLDS, st.ptrW, kb.IAdd(wBase, k))
		vv := kb.LoadSharedF32(st.kvLDS, st.ptrKV, kb.IAdd(kb.IMul(k, st.c33), st.lane))
		return kb.FMA(wv, vv, cur)
	})
	inv32 := kb.M.ConstantF32(kb.TF32, 1.0/32.0)
	mean := kb.FMul(kb.SubgroupFAdd(acc), inv32)
	diff := kb.FSub(acc, mean)
	varSum := kb.SubgroupFAdd(kb.FMul(diff, diff))
	invStd := kb.FDiv(kb.CF1, kb.Sqrt(kb.FAdd(kb.FMul(varSum, inv32), st.eps)))
	kb.If(st.qValid, func() {
		out := kb.FMA(kb.FMul(diff, invStd), kb.LoadF32(st.gBuf, st.lane), kb.LoadF32(st.bBuf, st.lane))
		oIdx := kb.IAdd(st.bhBase, kb.IAdd(kb.IMul(st.qIdx, st.C), st.lane))
		kb.StoreF32(st.oBuf, oIdx, out)
	})
}

// BuildFlashDiffAttn builds a fused FP32 Flash Differential Attention + subln LayerNorm kernel
// for S <= 128, D_qk = 16, D_v = 32, arbitrary H and B (used by PrecisionFP32 mode).
// Dispatch: gx = (S + 7) / 8, gy = H, gz = B, local_size_x = 256, reqSubgroupSize = 32.
func BuildFlashDiffAttn() []uint32 {
	st := newFDAFP32Builder()
	st.emitLoadQKM()
	wBase := st.emitAttentionWeights()
	st.emitValueAndNorm(wBase)
	return st.kb.EndMain()
}
