package engine

import (
	"fmt"
	"unsafe"

	"github.com/sasasin/shahon/internal/onnx"
	"github.com/sasasin/shahon/internal/spirv"
)

type matmulMeta struct {
	aVI      onnx.ValueInfo
	bVI      onnx.ValueInfo
	M, K, N  uint32
	batch    uint32
	strideA  uint32
	strideB  uint32
	resBDA   uint64
	resR     memRange
	biasMode uint32
	biasBDA  uint64
	biasR    memRange
}

func (rc *recordCtx) prepareMatMulMeta(nc *nodeCtx) matmulMeta {
	n := nc.n
	aVI := rc.si.Values[n.Inputs[0]]
	bVI := rc.si.Values[n.Inputs[1]]
	M := uint32(aVI.Shape[len(aVI.Shape)-2])
	K := uint32(aVI.Shape[len(aVI.Shape)-1])
	N := uint32(bVI.Shape[len(bVI.Shape)-1])
	batch := nc.outN / (M * N)
	var strideA, strideB uint32
	if len(aVI.Shape) >= 3 && uint32(numElems(aVI.Shape)) > M*K {
		strideA = M * K
	}
	if len(bVI.Shape) >= 3 && uint32(numElems(bVI.Shape)) > K*N {
		strideB = K * N
	}
	// Fold batch into M when B is 2D/broadcast (strideB == 0) and A is contiguous across batch.
	// Turns [B, 100, 512] x [512, 512] into [B*100, 512] x [512, 512], eliminating per-batch
	// M-tile padding waste and unlocking 128x128 CoopMat tiling.
	if batch > 1 && strideB == 0 && strideA == M*K {
		M *= batch
		batch = 1
		strideA = 0
	}
	mm := matmulMeta{
		aVI: aVI, bVI: bVI, M: M, K: K, N: N, batch: batch,
		strideA: strideA, strideB: strideB, biasBDA: rc.s.weightBuf.BDA,
	}
	if n.AttrInt(attrFusedRes, 0) != 0 && len(n.Inputs) >= 4 && n.Inputs[3] != "" {
		mm.resBDA = rc.locOf(n.Inputs[3]).bda
		mm.resR = rc.tRange(n.Inputs[3])
	}
	if len(n.Inputs) >= 3 && n.Inputs[2] != "" {
		mm.biasMode = 2
		mm.biasBDA = rc.locOf(n.Inputs[2]).bda
		mm.biasR = rc.tRange(n.Inputs[2])
	}
	return mm
}

func (rc *recordCtx) recordMatMul(nc *nodeCtx) {
	mm := rc.prepareMatMulMeta(nc)
	if b8, ok8 := rc.s.plan.wtFP8Locs[nc.n.Inputs[1]]; ok8 && rc.useCoop && rc.p.hasCoopFP8 {
		rc.recordMatMulFP8(nc, &mm, b8)
		return
	}
	if rc.useCoop {
		rc.recordMatMulCoopF16(nc, &mm)
		return
	}
	rc.recordMatMulFP32(nc, &mm)
}

func (rc *recordCtx) recordMatMulFP8(nc *nodeCtx, mm *matmulMeta, b8 tensorLoc) {
	kPad := uint32(alignUpInt(int(mm.K), 64))
	nPad := uint32(alignUpInt(int(mm.N), 16))
	batchA := uint32(1)
	if mm.strideA > 0 {
		batchA = mm.batch
	}
	addrA := rc.s.scratchBuf.BDA
	szA := alignUp(uint64(batchA*mm.M*kPad), alignBytes)
	addrScaleA := rc.s.scratchBuf.BDA + szA
	szScaleA := uint64(batchA * mm.M * 4)
	scrRA := rangeFor(rc.s.scratchBuf, 0, uint64(batchA*mm.M*kPad), false)
	scrScaleR := rangeFor(rc.s.scratchBuf, szA, szScaleA, false)
	cc := &rc.castCache
	if !cc.valid || !cc.isFP8 || cc.srcName != nc.n.Inputs[0] ||
		cc.rows != mm.M || cc.cols != mm.K || cc.rowsPad != mm.M || cc.colsPad != kPad || cc.batch != batchA {
		if rc.prof != nil {
			rc.prof.SetDetail(fmt.Sprintf("cast_fp8[B=%d,M=%d,K=%d]", batchA, mm.M, mm.K), 0, uint64(batchA*mm.M*mm.K*4)+uint64(batchA*mm.M*kPad)+szScaleA)
		}
		srcAR := rc.tRange(nc.n.Inputs[0])
		cpc := spirv.CastFP8RowPC{
			AddrSrc: rc.locOf(nc.n.Inputs[0]).bda, AddrDst: addrA, AddrScale: addrScaleA,
			Rows: mm.M, Cols: mm.K, ColsPad: kPad,
		}
		rc.beforeDispatch([]memRange{srcAR}, []memRange{scrRA, scrScaleR})
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.castF32ToFP8Row, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), [3]uint32{mm.M, batchA, 1})
		*cc = castCacheEntry{
			valid: true, isFP8: true, srcName: nc.n.Inputs[0], srcRange: srcAR,
			rows: mm.M, cols: mm.K, rowsPad: mm.M, colsPad: kPad, batch: batchA,
			scrRange: scrRA, scrScaleR: scrScaleR, scaleAddr: addrScaleA,
		}
	}
	scB := rc.s.plan.wtFP8ScaleLoc[nc.n.Inputs[1]]
	strideA8 := uint32(0)
	if mm.strideA > 0 {
		strideA8 = mm.M * kPad
	}
	if rc.prof != nil {
		flops := 2 * uint64(mm.batch) * uint64(mm.M) * uint64(mm.N) * uint64(mm.K)
		bytes := uint64(batchA*mm.M*kPad) + uint64(kPad*nPad)*uint64(max(1, int(mm.batch))) + 4*uint64(nc.outN)
		if mm.resBDA != 0 {
			bytes += 4 * uint64(nc.outN)
		}
		rc.prof.SetDetail(fmt.Sprintf("matmul_fp8[B=%d,M=%d,N=%d,K=%d]", mm.batch, mm.M, mm.N, mm.K), flops, bytes)
	}
	pc := spirv.CoopGEMMFP8PC{
		AddrA: addrA, AddrB: rc.s.weightBuf.BDA + b8.offset,
		AddrBias: mm.biasBDA, AddrC: nc.outL.bda,
		M: mm.M, N: mm.N, KPad: kPad, NPad: nPad,
		StrideA: strideA8, StrideB: 0, StrideC: mm.M * mm.N,
		BiasMode: mm.biasMode, ActMode: nc.actMode,
		AddrRes: mm.resBDA, AddrScaleA: addrScaleA, AddrScaleB: rc.s.weightBuf.BDA + scB.offset,
		ScaleScalar: 1.0,
	}
	rc.beforeDispatch([]memRange{scrRA, scrScaleR, mm.biasR, mm.resR}, []memRange{nc.outR})
	rc.dispatchCoopFP8(&pc, mm.M, mm.N, mm.batch)
}

func (rc *recordCtx) dispatchCoopFP8(pc *spirv.CoopGEMMFP8PC, M, N, batch uint32) {
	wgs128x64 := ((N + 63) / 64) * ((M + 127) / 128) * batch
	wgs64x128 := ((N + 127) / 128) * ((M + 63) / 64) * batch
	switch {
	case M >= 128 && N >= 64 && N%128 != 0 && N%64 == 0 && wgs128x64 >= 64:
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.gemmCoopFP8_128x64, unsafe.Pointer(pc), uint32(unsafe.Sizeof(*pc)), [3]uint32{(N + 63) / 64, (M + 127) / 128, batch})
	case M >= 64 && N >= 128 && wgs64x128 >= 64:
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.gemmCoopFP8_64x128, unsafe.Pointer(pc), uint32(unsafe.Sizeof(*pc)), [3]uint32{(N + 127) / 128, (M + 63) / 64, batch})
	case M >= 128 && N >= 64 && wgs128x64 >= 32:
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.gemmCoopFP8_128x64, unsafe.Pointer(pc), uint32(unsafe.Sizeof(*pc)), [3]uint32{(N + 63) / 64, (M + 127) / 128, batch})
	default:
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.gemmCoopFP8_64, unsafe.Pointer(pc), uint32(unsafe.Sizeof(*pc)), [3]uint32{(N + 63) / 64, (M + 63) / 64, batch})
	}
}

func (rc *recordCtx) ensureMatMulF16A(nc *nodeCtx, mm *matmulMeta, kPad, batchA uint32) (addrA uint64, szA uint64, scrRA memRange) {
	if rc.tensorF16 != nil && rc.tensorF16[nc.n.Inputs[0]] && mm.K == kPad {
		return rc.locOf(nc.n.Inputs[0]).bda, 0, rc.tRange(nc.n.Inputs[0])
	}
	addrA = rc.s.scratchBuf.BDA
	szA = uint64(batchA * mm.M * kPad * 2)
	scrRA = rangeFor(rc.s.scratchBuf, 0, szA, false)
	cc := &rc.castCache
	if cc.valid && !cc.isFP8 && cc.srcName == nc.n.Inputs[0] &&
		cc.rows == mm.M && cc.cols == mm.K && cc.rowsPad == mm.M && cc.colsPad == kPad && cc.batch == batchA {
		return addrA, szA, scrRA
	}
	if rc.prof != nil {
		rc.prof.SetDetail(fmt.Sprintf("cast_a[B=%d,M=%d,K=%d]", batchA, mm.M, mm.K), 0, uint64(batchA*mm.M*mm.K*4+batchA*mm.M*kPad*2))
	}
	srcAR := rc.tRange(nc.n.Inputs[0])
	srcBDA := rc.locOf(nc.n.Inputs[0]).bda
	caPC := spirv.CastF16PadPC{
		AddrSrc: srcBDA, AddrDst: addrA,
		Rows: mm.M, Cols: mm.K, RowsPad: mm.M, ColsPad: kPad, Batch: batchA,
	}
	rc.beforeDispatch([]memRange{srcAR}, []memRange{scrRA})
	if mm.K%4 == 0 && kPad%8 == 0 && srcBDA%16 == 0 && addrA%8 == 0 {
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.castF16PadV4, unsafe.Pointer(&caPC), uint32(unsafe.Sizeof(caPC)), [3]uint32{(mm.M*(kPad/4) + 255) / 256, batchA, 1})
	} else {
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.castF16Pad, unsafe.Pointer(&caPC), uint32(unsafe.Sizeof(caPC)), [3]uint32{(mm.M*(kPad/2) + 255) / 256, batchA, 1})
	}
	*cc = castCacheEntry{
		valid: true, isFP8: false, srcName: nc.n.Inputs[0], srcRange: srcAR,
		rows: mm.M, cols: mm.K, rowsPad: mm.M, colsPad: kPad, batch: batchA, scrRange: scrRA,
	}
	return addrA, szA, scrRA
}

func (rc *recordCtx) recordMatMulF16CastB(nc *nodeCtx, mm *matmulMeta, szA uint64, kPad, nPad uint32) (addrB uint64, strideB16 uint32, scrRB memRange) {
	batchB := uint32(1)
	if mm.strideB > 0 {
		batchB = mm.batch
		strideB16 = kPad * nPad
	}
	offB := alignUp(szA, alignBytes)
	addrB = rc.s.scratchBuf.BDA + offB
	szB := uint64(batchB * kPad * nPad * 2)
	scrRB = rangeFor(rc.s.scratchBuf, offB, szB, false)
	if rc.prof != nil {
		rc.prof.SetDetail(fmt.Sprintf("cast_b[B=%d,K=%d,N=%d]", batchB, mm.K, mm.N), 0, uint64(batchB*mm.K*mm.N*4+batchB*kPad*nPad*2))
	}
	srcBDA := rc.locOf(nc.n.Inputs[1]).bda
	cbPC := spirv.CastF16PadPC{
		AddrSrc: srcBDA, AddrDst: addrB,
		Rows: mm.K, Cols: mm.N, RowsPad: kPad, ColsPad: nPad, Batch: batchB,
	}
	rc.beforeDispatch([]memRange{rc.tRange(nc.n.Inputs[1])}, []memRange{scrRB})
	if mm.N%4 == 0 && nPad%8 == 0 && srcBDA%16 == 0 && addrB%8 == 0 {
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.castF16PadV4, unsafe.Pointer(&cbPC), uint32(unsafe.Sizeof(cbPC)), [3]uint32{(kPad*(nPad/4) + 255) / 256, batchB, 1})
	} else {
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.castF16Pad, unsafe.Pointer(&cbPC), uint32(unsafe.Sizeof(cbPC)), [3]uint32{(kPad*(nPad/2) + 255) / 256, batchB, 1})
	}
	return addrB, strideB16, scrRB
}

func (rc *recordCtx) recordMatMulCoopF16(nc *nodeCtx, mm *matmulMeta) {
	kPad := uint32(alignUpInt(int(mm.K), 32))
	nPad := uint32(alignUpInt(int(mm.N), 8))
	batchA := uint32(1)
	if mm.strideA > 0 {
		batchA = mm.batch
	}
	addrA, szA, scrRA := rc.ensureMatMulF16A(nc, mm, kPad, batchA)
	var addrB uint64
	strideB16 := uint32(0)
	gemmReads := []memRange{scrRA, mm.biasR, mm.resR}
	if b16, ok := rc.wtF16Locs[nc.n.Inputs[1]]; ok {
		addrB = rc.s.weightBuf.BDA + b16.offset
	} else {
		var scrRB memRange
		addrB, strideB16, scrRB = rc.recordMatMulF16CastB(nc, mm, szA, kPad, nPad)
		gemmReads = append(gemmReads, scrRB)
	}
	strideA16 := uint32(0)
	if mm.strideA > 0 {
		strideA16 = mm.M * kPad
	}
	if rc.prof != nil {
		flops := 2 * uint64(mm.batch) * uint64(mm.M) * uint64(mm.N) * uint64(mm.K)
		bytes := 2*uint64(batchA*mm.M*kPad) + 2*uint64(kPad*nPad)*uint64(max(1, int(mm.batch))) + 4*uint64(nc.outN)
		if mm.resBDA != 0 {
			bytes += 4 * uint64(nc.outN)
		}
		rc.prof.SetDetail(fmt.Sprintf("matmul[B=%d,M=%d,N=%d,K=%d]", mm.batch, mm.M, mm.N, mm.K), flops, bytes)
	}
	rc.emitCoopF16(coopF16Spec{
		addrA: addrA, addrB: addrB, addrBias: mm.biasBDA, addrC: nc.outL.bda, addrRes: mm.resBDA,
		M: mm.M, N: mm.N, kPad: kPad, nPad: nPad,
		strideA16: strideA16, strideB16: strideB16, strideC: mm.M * mm.N, batch: mm.batch,
		biasMode: mm.biasMode, actMode: nc.actMode, outF16: false,
		reads: gemmReads, writes: []memRange{nc.outR},
	})
}

func (rc *recordCtx) recordMatMulFP32(nc *nodeCtx, mm *matmulMeta) {
	if rc.prof != nil {
		flops := 2 * uint64(mm.batch) * uint64(mm.M) * uint64(mm.N) * uint64(mm.K)
		bytes := 4 * uint64(numElems(mm.aVI.Shape)+numElems(mm.bVI.Shape)+int64(nc.outN))
		if mm.resBDA != 0 {
			bytes += 4 * uint64(nc.outN)
		}
		rc.prof.SetDetail(fmt.Sprintf("matmul[B=%d,M=%d,N=%d,K=%d]", mm.batch, mm.M, mm.N, mm.K), flops, bytes)
	}
	rc.emitFP32GEMM(fp32GEMMSpec{
		addrA: rc.locOf(nc.n.Inputs[0]).bda, addrB: rc.locOf(nc.n.Inputs[1]).bda,
		addrBias: mm.biasBDA, addrC: nc.outL.bda, addrRes: mm.resBDA,
		M: mm.M, N: mm.N, K: mm.K, strideA: mm.strideA, strideB: mm.strideB, strideC: mm.M * mm.N, batch: mm.batch,
		biasMode: mm.biasMode, actMode: nc.actMode,
		reads:  []memRange{rc.tRange(nc.n.Inputs[0]), rc.tRange(nc.n.Inputs[1]), mm.biasR, mm.resR},
		writes: []memRange{nc.outR},
	})
}
