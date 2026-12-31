package engine

import (
	"fmt"
	"unsafe"

	"github.com/sasasin/shahon/internal/onnx"
	"github.com/sasasin/shahon/internal/spirv"
	"github.com/sasasin/shahon/internal/vk"
)

type convMeta struct {
	xVI      onnx.ValueInfo
	wVI      onnx.ValueInfo
	xL       tensorLoc
	xR       memRange
	hasBias  uint32
	biasBDA  uint64
	biasR    memRange
	resBDA   uint64
	resR     memRange
	inF16    bool
	outF16   bool
	inElemB  uint64
	outElemB uint64
	group    int64
	B        uint32
	cin      uint32
	iH, iW   uint32
	cout     uint32
	kH, kW   int64
	oH, oW   uint32
	sH, pT   uint32
}

func (cm *convMeta) resReadBytes(elems uint64) uint64 {
	if cm.resBDA != 0 {
		return elems * cm.outElemB
	}
	return 0
}

func (rc *recordCtx) prepareConvMeta(nc *nodeCtx) convMeta {
	n := nc.n
	cm := convMeta{
		xVI:      rc.si.Values[n.Inputs[0]],
		wVI:      rc.si.Values[n.Inputs[1]],
		xL:       rc.locOf(n.Inputs[0]),
		xR:       rc.tRange(n.Inputs[0]),
		biasBDA:  rc.s.weightBuf.BDA,
		inF16:    rc.tensorF16[n.Inputs[0]],
		outF16:   rc.tensorF16[nc.outName],
		inElemB:  4,
		outElemB: 4,
		group:    n.AttrInt("group", 1),
		sH:       1,
	}
	if len(n.Inputs) >= 3 && n.Inputs[2] != "" {
		cm.hasBias = 1
		cm.biasBDA = rc.locOf(n.Inputs[2]).bda
		cm.biasR = rc.tRange(n.Inputs[2])
	}
	if n.AttrInt(attrFusedRes, 0) != 0 && len(n.Inputs) >= 4 && n.Inputs[3] != "" {
		cm.resBDA = rc.locOf(n.Inputs[3]).bda
		cm.resR = rc.tRange(n.Inputs[3])
	}
	if cm.inF16 {
		cm.inElemB = 2
	}
	if cm.outF16 {
		cm.outElemB = 2
	}
	cm.B = uint32(max(1, int(cm.xVI.Shape[0])))
	cm.cin = uint32(cm.xVI.Shape[1])
	cm.iH, cm.iW = uint32(cm.xVI.Shape[2]), uint32(cm.xVI.Shape[3])
	cm.cout = uint32(cm.wVI.Shape[0])
	cm.kH, cm.kW = cm.wVI.Shape[2], cm.wVI.Shape[3]
	cm.oH, cm.oW = uint32(nc.outVI.Shape[2]), uint32(nc.outVI.Shape[3])
	if strides := n.AttrInts("strides"); len(strides) >= 1 {
		cm.sH = uint32(strides[0])
	}
	if pads := n.AttrInts("pads"); len(pads) >= 1 {
		cm.pT = uint32(pads[0])
	}
	return cm
}

func (rc *recordCtx) recordConv(nc *nodeCtx) error {
	cm := rc.prepareConvMeta(nc)
	switch {
	case cm.group == 1 && cm.kH == 1 && cm.kW == 1:
		return rc.recordConv1x1(nc, &cm)
	case cm.group == int64(cm.cin) && cm.cin == cm.cout && cm.kH == 3 && cm.kW == 3:
		return rc.recordConvDW3x3(nc, &cm)
	case cm.group == 1 && cm.kH == 3 && cm.kW == 3:
		rc.recordConv3x3(nc, &cm)
		return nil
	default:
		return fmt.Errorf("unsupported Conv group=%d k=%dx%d in %q", cm.group, cm.kH, cm.kW, nc.n.Name)
	}
}

func (rc *recordCtx) recordConv1x1(nc *nodeCtx, cm *convMeta) error {
	M, N, K := cm.cout, cm.oH*cm.oW, cm.cin
	yBatchBytes := rc.batchStrideBytes(nc.outName, uint64(M*N)*cm.outElemB)
	if N == 1 {
		rc.recordConv1x1GEMV(nc, cm, yBatchBytes)
		return nil
	}
	if rc.useCoop {
		return rc.recordConv1x1Coop(nc, cm, yBatchBytes)
	}
	wL := rc.locOf(nc.n.Inputs[1])
	if rc.prof != nil {
		flops := uint64(cm.B) * 2 * uint64(M) * uint64(N) * uint64(K)
		bytes := 4*(uint64(M)*uint64(K)+uint64(cm.B)*(uint64(K)*uint64(N)+uint64(M)*uint64(N))) + uint64(cm.B)*cm.resReadBytes(uint64(M)*uint64(N))
		rc.prof.SetDetail(fmt.Sprintf("conv1x1[M=%d,N=%d,K=%d]", M, N, K), flops, bytes)
	}
	rc.emitFP32GEMM(fp32GEMMSpec{
		addrA: wL.bda, addrB: cm.xL.bda, addrBias: cm.biasBDA, addrC: nc.outL.bda, addrRes: cm.resBDA,
		M: M, N: N, K: K, strideB: K * N, strideC: uint32(yBatchBytes / 4), batch: cm.B,
		biasMode: cm.hasBias, actMode: nc.actMode,
		reads:  []memRange{rc.tRange(nc.n.Inputs[1]), cm.xR, cm.biasR, cm.resR},
		writes: []memRange{nc.outR},
	})
	return nil
}

func (rc *recordCtx) recordConv1x1GEMV(nc *nodeCtx, cm *convMeta, yBatchBytes uint64) {
	M, K := cm.cout, cm.cin
	w16, ok16 := rc.wtF16Locs[nc.n.Inputs[1]]
	if ok16 && rc.useCoop && K%8 == 0 && cm.xL.bda%16 == 0 {
		if rc.prof != nil {
			flops := uint64(cm.B) * 2 * uint64(M) * uint64(K)
			bytes := uint64(cm.B) * (2*uint64(M)*uint64(K) + 4*(uint64(K)+uint64(M)))
			rc.prof.SetDetail(fmt.Sprintf("conv1x1_f16[M=%d,N=%d,K=%d]", M, 1, K), flops, bytes)
		}
		rc.beforeDispatch([]memRange{cm.xR, cm.biasR}, []memRange{nc.outR})
		pipe, gx := rc.p.gemvV4F16, M
		if K <= 256 {
			pipe, gx = rc.p.gemvV4W32F16, (M+3)/4
		}
		for bi := uint64(0); bi < uint64(cm.B); bi++ {
			gpc := spirv.GEMVPC{
				AddrA: rc.s.weightBuf.BDA + w16.offset, AddrX: cm.xL.bda + bi*uint64(K)*4, AddrBias: cm.biasBDA, AddrY: nc.outL.bda + bi*yBatchBytes,
				M: M, K: K, HasBias: cm.hasBias, ActMode: nc.actMode,
			}
			rc.ctx.CmdBindDispatch(rc.cb, pipe, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), [3]uint32{gx, 1, 1})
		}
		return
	}
	wL := rc.locOf(nc.n.Inputs[1])
	if rc.prof != nil {
		flops := uint64(cm.B) * 2 * uint64(M) * uint64(K)
		bytes := uint64(cm.B) * 4 * (uint64(M)*uint64(K) + uint64(K) + uint64(M))
		rc.prof.SetDetail(fmt.Sprintf("conv1x1[M=%d,N=%d,K=%d]", M, 1, K), flops, bytes)
	}
	rc.beforeDispatch([]memRange{cm.xR, rc.tRange(nc.n.Inputs[1]), cm.biasR}, []memRange{nc.outR})
	pipe := rc.p.gemv
	if K%4 == 0 && wL.bda%16 == 0 && cm.xL.bda%16 == 0 {
		pipe = rc.p.gemvV4
		if K <= 256 {
			pipe = rc.p.gemvV4W32
		}
	}
	for bi := uint64(0); bi < uint64(cm.B); bi++ {
		gpc := spirv.GEMVPC{
			AddrA: wL.bda, AddrX: cm.xL.bda + bi*uint64(K)*4, AddrBias: cm.biasBDA, AddrY: nc.outL.bda + bi*yBatchBytes,
			M: M, K: K, HasBias: cm.hasBias, ActMode: nc.actMode,
		}
		rc.ctx.CmdBindDispatch(rc.cb, pipe, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), [3]uint32{M, 1, 1})
	}
}

type conv1x1CoopInput struct {
	addrB       uint64
	castSz      uint64
	bReadR      memRange
	strideB16   uint32
	directF16   bool
	kPad, nPad  uint32
	yBatchBytes uint64
}

func (rc *recordCtx) ensureConv1x1CoopInput(nc *nodeCtx, cm *convMeta, yBatchBytes uint64) conv1x1CoopInput {
	N, K := cm.oH*cm.oW, cm.cin
	kPad := uint32(alignUpInt(int(K), 32))
	nPad := uint32(alignUpInt(int(N), 8))
	inp := conv1x1CoopInput{kPad: kPad, nPad: nPad, yBatchBytes: yBatchBytes}
	if cm.inF16 && K%32 == 0 && N%8 == 0 && cm.xL.bda%16 == 0 {
		inp.directF16 = true
		inp.addrB = cm.xL.bda
		inp.bReadR = cm.xR
		if cm.B > 1 {
			inp.strideB16 = K * N
		}
		return inp
	}
	inp.addrB = rc.s.scratchBuf.BDA
	inp.castSz = alignUp(uint64(cm.B)*uint64(kPad*nPad*2), alignBytes)
	scrR := rangeFor(rc.s.scratchBuf, 0, uint64(cm.B)*uint64(kPad*nPad*2), false)
	inp.bReadR = scrR
	if cm.B > 1 {
		inp.strideB16 = kPad * nPad
	}
	cc := &rc.castCache
	if !cc.valid || cc.isFP8 || cc.srcName != nc.n.Inputs[0] ||
		cc.rows != K || cc.cols != N || cc.rowsPad != kPad || cc.colsPad != nPad || cc.batch != cm.B {
		if rc.prof != nil {
			rc.prof.SetDetail(fmt.Sprintf("cast_x[K=%d,N=%d]", K, N), 0, uint64(cm.B)*uint64(K*N*4+kPad*nPad*2))
		}
		cpc := spirv.CastF16PadPC{
			AddrSrc: cm.xL.bda, AddrDst: rc.s.scratchBuf.BDA,
			Rows: K, Cols: N, RowsPad: kPad, ColsPad: nPad, Batch: cm.B,
		}
		rc.beforeDispatch([]memRange{cm.xR}, []memRange{scrR})
		if N%4 == 0 && nPad%8 == 0 && cm.xL.bda%16 == 0 && rc.s.scratchBuf.BDA%8 == 0 {
			rc.ctx.CmdBindDispatch(rc.cb, rc.p.castF16PadV4, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), [3]uint32{(kPad*(nPad/4) + 255) / 256, cm.B, 1})
		} else {
			rc.ctx.CmdBindDispatch(rc.cb, rc.p.castF16Pad, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), [3]uint32{(kPad*(nPad/2) + 255) / 256, cm.B, 1})
		}
		*cc = castCacheEntry{
			valid: true, isFP8: false, srcName: nc.n.Inputs[0], srcRange: cm.xR,
			rows: K, cols: N, rowsPad: kPad, colsPad: nPad, batch: cm.B, scrRange: scrR,
		}
	}
	return inp
}

func (rc *recordCtx) recordConv1x1Coop(nc *nodeCtx, cm *convMeta, yBatchBytes uint64) error {
	M, N, K := cm.cout, cm.oH*cm.oW, cm.cin
	inp := rc.ensureConv1x1CoopInput(nc, cm, yBatchBytes)
	w16 := rc.wtF16Locs[nc.n.Inputs[1]]
	sk := uint32(1)
	if cm.hasBias <= 1 {
		sk = chooseConv1x1SplitK(M, N, inp.kPad)
	}
	if sk > 1 {
		return rc.recordConv1x1CoopSplitK(nc, cm, w16, inp, sk)
	}
	strideC := uint32(yBatchBytes / cm.outElemB)
	if rc.prof != nil {
		flops := uint64(cm.B) * 2 * uint64(M) * uint64(N) * uint64(K)
		bytes := 2*uint64(M)*uint64(inp.kPad) + uint64(cm.B)*(2*uint64(inp.kPad)*uint64(inp.nPad)+cm.outElemB*uint64(M)*uint64(N)+cm.resReadBytes(uint64(M)*uint64(N)))
		rc.prof.SetDetail(fmt.Sprintf("conv1x1[M=%d,N=%d,K=%d]", M, N, K), flops, bytes)
	}
	rc.emitCoopF16(coopF16Spec{
		addrA: rc.s.weightBuf.BDA + w16.offset, addrB: inp.addrB,
		addrBias: cm.biasBDA, addrC: nc.outL.bda, addrRes: cm.resBDA,
		M: M, N: N, kPad: inp.kPad, nPad: inp.nPad,
		strideB16: inp.strideB16, strideC: strideC, batch: cm.B,
		biasMode: cm.hasBias, actMode: nc.actMode, outF16: cm.outF16,
		reads: []memRange{inp.bReadR, cm.biasR, cm.resR}, writes: []memRange{nc.outR},
	})
	return nil
}

func (rc *recordCtx) recordConv1x1CoopSplitK(nc *nodeCtx, cm *convMeta, w16 tensorLoc, inp conv1x1CoopInput, sk uint32) error {
	M, N, K := cm.cout, cm.oH*cm.oW, cm.cin
	resBatchBytes := uint64(M*N) * cm.outElemB
	if cm.resBDA != 0 {
		resBatchBytes = rc.batchStrideBytes(nc.n.Inputs[3], resBatchBytes)
	}
	skName := rc.s.plan.fusedInScale[nc.outName]
	partStride := sk * M * N
	partBytes := uint64(cm.B) * uint64(partStride) * 4
	partAddr := rc.s.scratchBuf.BDA + inp.castSz
	partR := rangeFor(rc.s.scratchBuf, inp.castSz, partBytes, false)
	var skAddr uint64
	reads := []memRange{inp.bReadR}
	pipeSK := rc.p.gemmCoopF16SplitK_64
	if skName != "" {
		if !inp.directF16 {
			return fmt.Errorf("fusedInScale on FP16 SplitK Conv1x1 requires directF16 for %q", nc.outName)
		}
		skAddr = rc.locOf(skName).bda
		reads = append(reads, rc.tRange(skName))
		pipeSK = rc.p.gemmCoopF16SplitK_64_InScale
	}
	if rc.prof != nil {
		flops := uint64(cm.B) * 2 * uint64(M) * uint64(N) * uint64(K)
		bytes := 2*uint64(M)*uint64(inp.kPad) + uint64(cm.B)*2*uint64(inp.kPad)*uint64(inp.nPad) + partBytes
		rc.prof.SetDetail(fmt.Sprintf("conv1x1_sk%d[M=%d,N=%d,K=%d]", sk, M, N, K), flops, bytes)
	}
	pcStrideB, pcStrideC, pcSplitK := uint32(0), M*N, sk
	if cm.B > 1 {
		pcStrideB, pcStrideC, pcSplitK = inp.strideB16, partStride, (cm.B<<16)|sk
	}
	gpc := spirv.CoopGEMMF16PC{
		AddrA: rc.s.weightBuf.BDA + w16.offset, AddrB: inp.addrB,
		AddrBias: cm.biasBDA, AddrC: partAddr,
		M: M, N: N, KPad: inp.kPad, NPad: inp.nPad,
		StrideA: 0, StrideB: pcStrideB, StrideC: pcStrideC,
		BiasMode: cm.hasBias, ActMode: nc.actMode, SplitK: pcSplitK, AddrRes: skAddr,
	}
	rc.beforeDispatch(reads, []memRange{partR})
	rc.ctx.CmdBindDispatch(rc.cb, pipeSK, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), [3]uint32{(N + 63) / 64, (M + 63) / 64, sk * cm.B})
	for bi := uint64(0); bi < uint64(cm.B); bi++ {
		yOffI := bi * inp.yBatchBytes
		resAddrI := uint64(0)
		var resRI memRange
		if cm.resBDA != 0 {
			resOffI := bi * resBatchBytes
			resAddrI = cm.resBDA + resOffI
			resRI = rangeFor(rc.locOf(nc.n.Inputs[3]).buf, rc.locOf(nc.n.Inputs[3]).offset+resOffI, uint64(M*N)*cm.outElemB, false)
		}
		rc.emitReduceSplitK(reduceSplitKSpec{
			partAddr: partAddr + bi*uint64(partStride)*4, biasBDA: cm.biasBDA,
			outBDA: nc.outL.bda + yOffI, resBDA: resAddrI,
			M: M, N: N, sk: sk, hasBias: cm.hasBias, actMode: nc.actMode, outF16: cm.outF16,
			reads:  []memRange{rangeFor(rc.s.scratchBuf, inp.castSz+bi*uint64(partStride)*4, uint64(partStride)*4, false), cm.biasR, resRI},
			writes: []memRange{rangeFor(nc.outL.buf, nc.outL.offset+yOffI, uint64(M*N)*cm.outElemB, false)},
		})
	}
	return nil
}

func (rc *recordCtx) recordConvDW3x3(nc *nodeCtx, cm *convMeta) error {
	wL := rc.locOf(nc.n.Inputs[1])
	xBatchBytes := rc.batchStrideBytes(nc.n.Inputs[0], uint64(cm.cin)*uint64(cm.iH)*uint64(cm.iW)*cm.inElemB)
	yBatchBytes := rc.batchStrideBytes(nc.outName, uint64(cm.cout)*uint64(cm.oH)*uint64(cm.oW)*cm.outElemB)
	if meanName := rc.s.plan.fusedMeanOut[nc.outName]; meanName != "" {
		return rc.recordConvDW3x3Mean(nc, cm, meanName, wL)
	}
	tot := cm.cout * cm.oH * cm.oW
	if rc.prof != nil {
		flops := uint64(cm.B) * 2 * uint64(cm.cin) * 9 * uint64(cm.oH) * uint64(cm.oW)
		bytes := uint64(cm.B)*cm.inElemB*uint64(cm.cin)*uint64(cm.iH)*uint64(cm.iW) + 4*uint64(cm.cin)*9 + uint64(cm.B)*cm.outElemB*uint64(cm.cin)*uint64(cm.oH)*uint64(cm.oW)
		rc.prof.SetDetail(fmt.Sprintf("dw3x3[C=%d,OH=%d,OW=%d]", cm.cin, cm.oH, cm.oW), flops, bytes)
	}
	pipe, grid := rc.p.dwConv3x3, [3]uint32{(tot + 255) / 256, 1, 1}
	sameHW := cm.sH == 1 && cm.pT == 1 && cm.oH == cm.iH && cm.oW == cm.iW
	switch {
	case sameHW && cm.inF16 && cm.outF16 && cm.iH >= 24 && cm.iW >= 24 && cm.iW%2 == 0:
		pipe, grid = rc.p.dwConv3x3Tile24F16, [3]uint32{(cm.oW + 23) / 24, (cm.oH + 23) / 24, cm.cin}
	case sameHW && cm.iH >= 24 && cm.iW >= 24:
		pipe, grid = rc.p.dwConv3x3Tile24, [3]uint32{(cm.oW + 23) / 24, (cm.oH + 23) / 24, cm.cin}
	case sameHW:
		pipe, grid = rc.p.dwConv3x3Tile16, [3]uint32{(cm.oW + 15) / 16, (cm.oH + 15) / 16, cm.cin}
	}
	rc.beforeDispatch([]memRange{cm.xR, rc.tRange(nc.n.Inputs[1]), cm.biasR}, []memRange{nc.outR})
	for bi := uint64(0); bi < uint64(cm.B); bi++ {
		pc := spirv.DepthwiseConv3x3PC{
			AddrX: cm.xL.bda + bi*xBatchBytes, AddrW: wL.bda, AddrBias: cm.biasBDA, AddrY: nc.outL.bda + bi*yBatchBytes,
			C: cm.cin, IH: cm.iH, IW: cm.iW, OH: cm.oH, OW: cm.oW, Stride: cm.sH, Pad: cm.pT, HasBias: cm.hasBias, ActMode: nc.actMode,
		}
		rc.ctx.CmdBindDispatch(rc.cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), grid)
	}
	return nil
}

func (rc *recordCtx) recordConvDW3x3Mean(nc *nodeCtx, cm *convMeta, meanName string, wL tensorLoc) error {
	if !cm.inF16 || !cm.outF16 || cm.sH != 1 || cm.pT != 1 || cm.oH != 24 || cm.oW != 24 || cm.iH != 24 || cm.iW != 24 {
		return fmt.Errorf("fusedMeanOut requires FP16 24x24 DWConv3x3 for %q (inF16=%v outF16=%v)", nc.outName, cm.inF16, cm.outF16)
	}
	xBatchBytes := rc.batchStrideBytes(nc.n.Inputs[0], uint64(cm.cin)*uint64(cm.iH)*uint64(cm.iW)*cm.inElemB)
	yBatchBytes := rc.batchStrideBytes(nc.outName, uint64(cm.cout)*uint64(cm.oH)*uint64(cm.oW)*cm.outElemB)
	meanL := rc.locOf(meanName)
	if rc.prof != nil {
		flops := uint64(cm.B) * 2 * uint64(cm.cin) * 9 * uint64(cm.oH) * uint64(cm.oW)
		bytes := uint64(cm.B)*cm.inElemB*uint64(cm.cin)*uint64(cm.iH)*uint64(cm.iW) + 4*uint64(cm.cin)*9 + uint64(cm.B)*cm.outElemB*uint64(cm.cin)*uint64(cm.oH)*uint64(cm.oW) + uint64(cm.B)*uint64(cm.cin)*4
		rc.prof.SetDetail(fmt.Sprintf("dw3x3_mean[C=%d,24x24]", cm.cin), flops, bytes)
	}
	rc.beforeDispatch([]memRange{cm.xR, rc.tRange(nc.n.Inputs[1]), cm.biasR}, []memRange{nc.outR, rc.tRange(meanName)})
	for bi := uint64(0); bi < uint64(cm.B); bi++ {
		pc := spirv.DepthwiseConv3x3MeanPC{
			DepthwiseConv3x3PC: spirv.DepthwiseConv3x3PC{
				AddrX: cm.xL.bda + bi*xBatchBytes, AddrW: wL.bda, AddrBias: cm.biasBDA, AddrY: nc.outL.bda + bi*yBatchBytes,
				C: cm.cin, IH: cm.iH, IW: cm.iW, OH: cm.oH, OW: cm.oW, Stride: cm.sH, Pad: cm.pT, HasBias: cm.hasBias, ActMode: nc.actMode,
			},
			AddrMean: meanL.bda + bi*uint64(cm.cin)*4,
		}
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.dwConv3x3Tile24F16Mean, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{1, 1, cm.cin})
	}
	return nil
}

func (rc *recordCtx) recordConv3x3(nc *nodeCtx, cm *convMeta) {
	N := cm.oH * cm.oW
	switch {
	case rc.useCoop && isWinogradF4x4Eligible(nc.n, cm.xVI, cm.wVI, nc.outVI):
		rc.recordWinograd(nc, cm, true)
	case rc.useCoop && isWinogradF2x2Eligible(nc.n, cm.xVI, cm.wVI, nc.outVI):
		rc.recordWinograd(nc, cm, false)
	case rc.useCoop && N > 1:
		rc.recordConv3x3Coop(nc, cm)
	default:
		rc.recordConv3x3FP32(nc, cm)
	}
}

type winoSpec struct {
	planes     uint64
	tileSz     int
	tilesH     int
	tilesW     int
	chunkRows  int
	inLabel    string
	gemmLabel  string
	outLabel   string
	inPipe     *vk.ComputePipeline
	outPipe    *vk.ComputePipeline
	colDiv     uint32
	vAlignStep uint32
}

func (rc *recordCtx) makeWinoSpec(cm *convMeta, f4 bool) winoSpec {
	if f4 {
		th, tw, cr := winograd4ChunkRows(int(cm.B), int(cm.cout), int(cm.cin), int(cm.oH), int(cm.oW), 2)
		inPipe, outPipe := rc.p.winogradInF4x4, rc.p.winogradOutF4x4
		if cm.inF16 {
			inPipe = rc.p.winogradInF4x4In16
		}
		if cm.outF16 {
			outPipe = rc.p.winogradOutF4x4Out16
		}
		return winoSpec{
			planes: 36, tileSz: 4, tilesH: th, tilesW: tw, chunkRows: cr,
			inLabel: "wino4_in", gemmLabel: "wino4_gemm_f16", outLabel: "wino4_out_f16",
			inPipe: inPipe, outPipe: outPipe, colDiv: 1, vAlignStep: 1,
		}
	}
	th, tw, cr := winogradChunkRows(int(cm.B), int(cm.cout), int(cm.cin), int(cm.oH), int(cm.oW))
	inPipe, outPipe := rc.p.winogradInF2x2, rc.p.winogradOutF2x2
	if cm.inF16 {
		inPipe = rc.p.winogradInF2x2In16
	}
	if cm.outF16 {
		outPipe = rc.p.winogradOutF2x2Out16
	}
	return winoSpec{
		planes: 16, tileSz: 2, tilesH: th, tilesW: tw, chunkRows: cr,
		inLabel: "wino_in", gemmLabel: "wino_gemm_f16", outLabel: "wino_out_f16",
		inPipe: inPipe, outPipe: outPipe, colDiv: 2, vAlignStep: 2,
	}
}

func (rc *recordCtx) recordWinograd(nc *nodeCtx, cm *convMeta, f4 bool) {
	ws := rc.makeWinoSpec(cm, f4)
	cinPad := uint32(alignUpInt(int(cm.cin), 32))
	w16 := rc.wtF16Locs[nc.n.Inputs[1]]
	xBatchBytes := rc.batchStrideBytes(nc.n.Inputs[0], uint64(cm.cin)*uint64(cm.iH)*uint64(cm.iW)*cm.inElemB)
	yBatchBytes := rc.batchStrideBytes(nc.outName, uint64(cm.cout)*uint64(cm.oH)*uint64(cm.oW)*cm.outElemB)
	resBatchBytes := uint64(cm.cout) * uint64(cm.oH) * uint64(cm.oW) * cm.outElemB
	if cm.resBDA != 0 {
		resBatchBytes = rc.batchStrideBytes(nc.n.Inputs[3], resBatchBytes)
	}
	for ty0 := 0; ty0 < ws.tilesH; ty0 += ws.chunkRows {
		chH := min(ws.chunkRows, ws.tilesH-ty0)
		numTiles := uint32(chH * ws.tilesW)
		ntPad := uint32(alignUpInt(int(numTiles), 8))
		ntPadTotal := ntPad * cm.B
		vBytes := ws.planes * uint64(cinPad) * uint64(ntPadTotal) * 2
		mOff := alignUp(vBytes, alignBytes)
		mBytes := ws.planes * uint64(cm.cout) * uint64(ntPadTotal) * 2
		scrVR := rangeFor(rc.s.scratchBuf, 0, vBytes, false)
		scrMR := rangeFor(rc.s.scratchBuf, mOff, mBytes, false)
		rc.emitWinoIn(cm, ws, winoChunk{ty0: uint32(ty0), chH: uint32(chH), ntPad: ntPad, ntPadTotal: ntPadTotal, cinPad: cinPad, xBatchBytes: xBatchBytes, vBytes: vBytes, scrVR: scrVR})
		gemmN := numTiles
		if cm.B > 1 {
			gemmN = ntPadTotal
		}
		rc.emitWinoGEMM(cm, ws, w16, winoChunk{gemmN: gemmN, ntPadTotal: ntPadTotal, cinPad: cinPad, vBytes: vBytes, mOff: mOff, mBytes: mBytes, scrVR: scrVR, scrMR: scrMR})
		rc.emitWinoOut(nc, cm, ws, winoChunk{ty0: uint32(ty0), chH: uint32(chH), ntPad: ntPad, ntPadTotal: ntPadTotal, mOff: mOff, mBytes: mBytes, yBatchBytes: yBatchBytes, resBatchBytes: resBatchBytes, scrMR: scrMR})
	}
}

type winoChunk struct {
	ty0, chH      uint32
	ntPad         uint32
	ntPadTotal    uint32
	cinPad        uint32
	gemmN         uint32
	xBatchBytes   uint64
	yBatchBytes   uint64
	resBatchBytes uint64
	vBytes        uint64
	mOff, mBytes  uint64
	scrVR, scrMR  memRange
}

func (rc *recordCtx) emitWinoIn(cm *convMeta, ws winoSpec, ch winoChunk) {
	if rc.prof != nil {
		bytes := uint64(cm.B)*uint64(cm.cin)*uint64(ch.chH*uint32(ws.tileSz))*uint64(cm.iW)*cm.inElemB + ch.vBytes
		rc.prof.SetDetail(fmt.Sprintf("%s[C=%d,%dx%d]", ws.inLabel, cm.cin, cm.iH, cm.iW), 0, bytes)
	}
	rc.beforeDispatch([]memRange{cm.xR}, []memRange{ch.scrVR})
	gx := (ch.cinPad*(ch.ntPad/ws.colDiv) + 255) / 256
	for bi := range cm.B {
		baseCol, cs := uint32(0), uint32(0)
		if cm.B > 1 {
			cs = ch.ntPadTotal / ws.colDiv
			baseCol = bi * (ch.ntPad / ws.colDiv)
		}
		inPC := spirv.WinogradInF2x2PC{
			AddrX: cm.xL.bda + uint64(bi)*ch.xBatchBytes, AddrV: rc.s.scratchBuf.BDA,
			Cin: cm.cin, CinPad: ch.cinPad, H: cm.iH, W: cm.iW,
			TilesH: ch.chH, TilesW: uint32(ws.tilesW), NumTilesPad: ch.ntPad,
			TileYStart: ch.ty0, ColStrideU32: cs, BaseColU32: baseCol,
		}
		rc.ctx.CmdBindDispatch(rc.cb, ws.inPipe, unsafe.Pointer(&inPC), uint32(unsafe.Sizeof(inPC)), [3]uint32{gx, 1, 1})
	}
}

func (rc *recordCtx) emitWinoGEMM(cm *convMeta, ws winoSpec, w16 tensorLoc, ch winoChunk) {
	planes := uint32(ws.planes)
	if rc.prof != nil {
		flops := 2 * ws.planes * uint64(cm.cout) * uint64(ch.ntPadTotal) * uint64(cm.cin)
		bytes := ws.planes*uint64(cm.cout)*uint64(ch.cinPad)*2 + ch.vBytes + ch.mBytes
		rc.prof.SetDetail(fmt.Sprintf("%s[M=%d,N=%d,C=%d]", ws.gemmLabel, cm.cout, ch.ntPadTotal, cm.cin), flops, bytes)
	}
	gpc := spirv.CoopGEMMF16PC{
		AddrA: rc.s.weightBuf.BDA + w16.offset, AddrB: rc.s.scratchBuf.BDA,
		AddrBias: cm.biasBDA, AddrC: rc.s.scratchBuf.BDA + ch.mOff,
		M: cm.cout, N: ch.gemmN, KPad: ch.cinPad, NPad: ch.ntPadTotal,
		StrideA: cm.cout * ch.cinPad, StrideB: ch.cinPad * ch.ntPadTotal, StrideC: cm.cout * ch.ntPadTotal,
	}
	rc.beforeDispatch([]memRange{ch.scrVR}, []memRange{ch.scrMR})
	switch {
	case cm.cout >= 64 && ch.gemmN >= 128 && cm.cout%64 == 0 && ((ch.gemmN+127)/128)*((cm.cout+63)/64)*planes >= 64:
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.gemmCoopF16_64x128_F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), [3]uint32{(ch.gemmN + 127) / 128, (cm.cout + 63) / 64, planes})
	case cm.cout >= 128 && ch.gemmN >= 128 && ((ch.gemmN+127)/128)*((cm.cout+127)/128)*planes >= 64:
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.gemmCoopF16_128_F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), [3]uint32{(ch.gemmN + 127) / 128, (cm.cout + 127) / 128, planes})
	default:
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.gemmCoopF16_64_F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), [3]uint32{(ch.gemmN + 63) / 64, (cm.cout + 63) / 64, planes})
	}
}

func (rc *recordCtx) emitWinoOut(nc *nodeCtx, cm *convMeta, ws winoSpec, ch winoChunk) {
	if rc.prof != nil {
		elems := uint64(cm.B) * uint64(cm.cout) * uint64(ch.chH*uint32(ws.tileSz)) * uint64(cm.oW)
		resBytes := uint64(cm.B) * cm.resReadBytes(uint64(cm.cout)*uint64(ch.chH*uint32(ws.tileSz))*uint64(cm.oW))
		rc.prof.SetDetail(fmt.Sprintf("%s[M=%d,%dx%d]", ws.outLabel, cm.cout, cm.oH, cm.oW), 0, ch.mBytes+elems*cm.outElemB+resBytes)
	}
	rc.beforeDispatch([]memRange{ch.scrMR, cm.biasR, cm.resR}, []memRange{nc.outR})
	gx := (cm.cout*(ch.ntPad/ws.colDiv) + 255) / 256
	for bi := range cm.B {
		baseCol, cs, resAddrI := uint32(0), uint32(0), uint64(0)
		if cm.B > 1 {
			cs = ch.ntPadTotal / ws.colDiv
			baseCol = bi * (ch.ntPad / ws.colDiv)
		}
		if cm.resBDA != 0 {
			resAddrI = cm.resBDA + uint64(bi)*ch.resBatchBytes
		}
		outPC := spirv.WinogradOutF2x2PC{
			AddrM: rc.s.scratchBuf.BDA + ch.mOff, AddrBias: cm.biasBDA, AddrY: nc.outL.bda + uint64(bi)*ch.yBatchBytes,
			Cout: cm.cout, H: cm.oH, W: cm.oW,
			TilesH: ch.chH, TilesW: uint32(ws.tilesW), NumTilesPad: ch.ntPad,
			HasBias: cm.hasBias, ActMode: nc.actMode,
			TileYStart: ch.ty0, AddrRes: resAddrI, ColStrideU32: cs, BaseColU32: baseCol,
		}
		rc.ctx.CmdBindDispatch(rc.cb, ws.outPipe, unsafe.Pointer(&outPC), uint32(unsafe.Sizeof(outPC)), [3]uint32{gx, 1, 1})
	}
}

func (rc *recordCtx) recordConv3x3Coop(nc *nodeCtx, cm *convMeta) {
	M, N, K := cm.cout, cm.oH*cm.oW, cm.cin*9
	cinPad := uint32(alignUpInt(int(cm.cin), 32))
	w16 := rc.wtF16Locs[nc.n.Inputs[1]]
	xBatchBytes := rc.batchStrideBytes(nc.n.Inputs[0], uint64(cm.cin)*uint64(cm.iH)*uint64(cm.iW)*cm.inElemB)
	yBatchBytes := rc.batchStrideBytes(nc.outName, uint64(cm.cout)*uint64(N)*cm.outElemB)
	resBatchBytes := uint64(cm.cout) * uint64(N) * cm.outElemB
	if cm.resBDA != 0 {
		resBatchBytes = rc.batchStrideBytes(nc.n.Inputs[3], resBatchBytes)
	}
	if cm.cout <= 8 {
		rc.recordConv3x3SmallM(nc, cm, w16, cinPad, xBatchBytes, yBatchBytes)
		return
	}
	tileMode, splitK := chooseConv3x3Plan(cm.cout, N, cinPad)
	if splitK > 1 {
		rc.recordConv3x3CoopSplitK(nc, cm, w16, conv3x3CoopSpec{
			cinPad: cinPad, tileMode: tileMode, splitK: splitK,
			xBatchBytes: xBatchBytes, yBatchBytes: yBatchBytes, resBatchBytes: resBatchBytes,
		})
		return
	}
	if rc.prof != nil {
		flops := uint64(cm.B) * 2 * uint64(M) * uint64(N) * uint64(K)
		bytes := 2*uint64(cm.cout)*9*uint64(cinPad) + uint64(cm.B)*(cm.inElemB*uint64(cm.cin)*uint64(cm.iH)*uint64(cm.iW)+cm.outElemB*uint64(cm.cout)*uint64(N)+cm.resReadBytes(uint64(cm.cout)*uint64(N)))
		rc.prof.SetDetail(fmt.Sprintf("conv3x3[M=%d,N=%d,C=%d]", cm.cout, N, cm.cin), flops, bytes)
	}
	rc.beforeDispatch([]memRange{cm.xR, cm.biasR, cm.resR}, []memRange{nc.outR})
	for bi := uint64(0); bi < uint64(cm.B); bi++ {
		resAddrI := uint64(0)
		if cm.resBDA != 0 {
			resAddrI = cm.resBDA + bi*resBatchBytes
		}
		ipc := spirv.ImplicitConv3x3F16PC{
			AddrW: rc.s.weightBuf.BDA + w16.offset, AddrX: cm.xL.bda + bi*xBatchBytes,
			AddrBias: cm.biasBDA, AddrY: nc.outL.bda + bi*yBatchBytes,
			Cout: cm.cout, Cin: cm.cin, CinPad: cinPad,
			IH: cm.iH, IW: cm.iW, OH: cm.oH, OW: cm.oW, Stride: cm.sH, Pad: cm.pT,
			HasBias: cm.hasBias, ActMode: nc.actMode, AddrRes: resAddrI,
		}
		rc.dispatchConv3x3Tile(cm, tileMode, &ipc, N)
	}
}

type conv3x3CoopSpec struct {
	cinPad        uint32
	tileMode      int
	splitK        uint32
	xBatchBytes   uint64
	yBatchBytes   uint64
	resBatchBytes uint64
}

func (rc *recordCtx) recordConv3x3SmallM(nc *nodeCtx, cm *convMeta, w16 tensorLoc, cinPad uint32, xBatchBytes, yBatchBytes uint64) {
	M, N, K := cm.cout, cm.oH*cm.oW, cm.cin*9
	if rc.prof != nil {
		flops := uint64(cm.B) * 2 * uint64(M) * uint64(N) * uint64(K)
		bytes := 2*uint64(cm.cout)*9*uint64(cinPad) + uint64(cm.B)*(cm.inElemB*uint64(cm.cin)*uint64(cm.iH)*uint64(cm.iW)+cm.outElemB*uint64(cm.cout)*uint64(N))
		rc.prof.SetDetail(fmt.Sprintf("conv3x3[M=%d,N=%d,C=%d]", cm.cout, N, cm.cin), flops, bytes)
	}
	pipe, grid := rc.p.conv3x3SmallM, [3]uint32{(N + 255) / 256, cm.cout, 1}
	if cm.sH == 1 && cm.pT == 1 && cm.oH == cm.iH && cm.oW == cm.iW {
		if cm.inF16 {
			pipe, grid = rc.p.conv3x3SmallMT8In16, [3]uint32{(cm.oW + 7) / 8, (cm.oH + 7) / 8, cm.cout}
		} else {
			pipe, grid = rc.p.conv3x3SmallMT16, [3]uint32{(cm.oW + 15) / 16, (cm.oH + 15) / 16, cm.cout}
		}
	}
	rc.beforeDispatch([]memRange{cm.xR, cm.biasR}, []memRange{nc.outR})
	for bi := uint64(0); bi < uint64(cm.B); bi++ {
		ipc := spirv.ImplicitConv3x3F16PC{
			AddrW: rc.s.weightBuf.BDA + w16.offset, AddrX: cm.xL.bda + bi*xBatchBytes,
			AddrBias: cm.biasBDA, AddrY: nc.outL.bda + bi*yBatchBytes,
			Cout: cm.cout, Cin: cm.cin, CinPad: cinPad,
			IH: cm.iH, IW: cm.iW, OH: cm.oH, OW: cm.oW, Stride: cm.sH, Pad: cm.pT,
			HasBias: cm.hasBias, ActMode: nc.actMode,
		}
		rc.ctx.CmdBindDispatch(rc.cb, pipe, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), grid)
	}
}

func (rc *recordCtx) dispatchConv3x3Tile(cm *convMeta, tileMode int, ipc *spirv.ImplicitConv3x3F16PC, N uint32) {
	if !cm.inF16 && cm.outF16 && tileMode == 0 {
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.conv3x3F16_64_Out16, unsafe.Pointer(ipc), uint32(unsafe.Sizeof(*ipc)), [3]uint32{(N + 63) / 64, (cm.cout + 63) / 64, 1})
		return
	}
	pipe := rc.p.conv3x3F16_64
	grid := [3]uint32{(N + 63) / 64, (cm.cout + 63) / 64, 1}
	f16IO := cm.inF16 && cm.outF16
	switch tileMode {
	case 4:
		pipe = rc.p.conv3x3F16_32x128
		if f16IO {
			pipe = rc.p.conv3x3F16_32x128_F16
		}
		grid = [3]uint32{(N + 127) / 128, (cm.cout + 31) / 32, 1}
	case 1:
		pipe = rc.p.conv3x3F16_128
		if f16IO {
			pipe = rc.p.conv3x3F16_128_F16
		}
		grid = [3]uint32{(N + 127) / 128, (cm.cout + 127) / 128, 1}
	case 2:
		pipe = rc.p.conv3x3F16_64x128
		if f16IO {
			pipe = rc.p.conv3x3F16_64x128_F16
		}
		grid = [3]uint32{(N + 127) / 128, (cm.cout + 63) / 64, 1}
	case 3:
		pipe = rc.p.conv3x3F16_96x128
		if f16IO {
			pipe = rc.p.conv3x3F16_96x128_F16
		}
		grid = [3]uint32{(N + 127) / 128, (cm.cout + 95) / 96, 1}
	default:
		if f16IO {
			pipe = rc.p.conv3x3F16_64_F16
		}
	}
	rc.ctx.CmdBindDispatch(rc.cb, pipe, unsafe.Pointer(ipc), uint32(unsafe.Sizeof(*ipc)), grid)
}

func (rc *recordCtx) recordConv3x3CoopSplitK(nc *nodeCtx, cm *convMeta, w16 tensorLoc, spec conv3x3CoopSpec) {
	M, N, K := cm.cout, cm.oH*cm.oW, cm.cin*9
	scrBytes := uint64(spec.splitK) * uint64(cm.cout) * uint64(N) * 4
	scrR := rangeFor(rc.s.scratchBuf, 0, scrBytes, false)
	pipe, grid := rc.conv3x3SplitKPipe(cm.inF16, spec.tileMode, N, cm.cout, spec.splitK)
	for bi := uint64(0); bi < uint64(cm.B); bi++ {
		resAddrI := uint64(0)
		if cm.resBDA != 0 {
			resAddrI = cm.resBDA + bi*spec.resBatchBytes
		}
		ipc := spirv.ImplicitConv3x3F16PC{
			AddrW: rc.s.weightBuf.BDA + w16.offset, AddrX: cm.xL.bda + bi*spec.xBatchBytes,
			AddrBias: cm.biasBDA, AddrY: rc.s.scratchBuf.BDA,
			Cout: cm.cout, Cin: cm.cin, CinPad: spec.cinPad,
			IH: cm.iH, IW: cm.iW, OH: cm.oH, OW: cm.oW, Stride: cm.sH, Pad: cm.pT,
			HasBias: cm.hasBias, ActMode: nc.actMode, SplitK: spec.splitK,
		}
		if rc.prof != nil {
			flops := 2 * uint64(M) * uint64(N) * uint64(K)
			bytes := 2*uint64(cm.cout)*9*uint64(spec.cinPad) + cm.inElemB*uint64(cm.cin)*uint64(cm.iH)*uint64(cm.iW) + scrBytes
			rc.prof.SetDetail(fmt.Sprintf("conv3x3_sk%d[M=%d,N=%d,C=%d]", spec.splitK, cm.cout, N, cm.cin), flops, bytes)
		}
		rc.beforeDispatch([]memRange{cm.xR}, []memRange{scrR})
		rc.ctx.CmdBindDispatch(rc.cb, pipe, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), grid)
		rc.emitReduceSplitK(reduceSplitKSpec{
			partAddr: rc.s.scratchBuf.BDA, biasBDA: cm.biasBDA, outBDA: nc.outL.bda + bi*spec.yBatchBytes, resBDA: resAddrI,
			M: cm.cout, N: N, sk: spec.splitK, hasBias: cm.hasBias, actMode: nc.actMode, outF16: cm.outF16,
			reads: []memRange{scrR, cm.biasR, cm.resR}, writes: []memRange{nc.outR},
		})
	}
}

func (rc *recordCtx) conv3x3SplitKPipe(inF16 bool, tileMode int, N, cout, splitK uint32) (*vk.ComputePipeline, [3]uint32) {
	switch tileMode {
	case 1:
		pipe := rc.p.conv3x3F16SplitK_128
		if inF16 {
			pipe = rc.p.conv3x3F16SplitK_128_In16
		}
		return pipe, [3]uint32{(N + 127) / 128, (cout + 127) / 128, splitK}
	case 2:
		pipe := rc.p.conv3x3F16SplitK_64x128
		if inF16 {
			pipe = rc.p.conv3x3F16SplitK_64x128_In16
		}
		return pipe, [3]uint32{(N + 127) / 128, (cout + 63) / 64, splitK}
	default:
		pipe := rc.p.conv3x3F16SplitK_64
		if inF16 {
			pipe = rc.p.conv3x3F16SplitK_64_In16
		}
		return pipe, [3]uint32{(N + 63) / 64, (cout + 63) / 64, splitK}
	}
}

func (rc *recordCtx) recordConv3x3FP32(nc *nodeCtx, cm *convMeta) {
	M, N, K := cm.cout, cm.oH*cm.oW, cm.cin*9
	wL := rc.locOf(nc.n.Inputs[1])
	colTot := cm.cin * 9 * cm.oH * cm.oW
	scrR := rangeFor(rc.s.scratchBuf, 0, uint64(colTot*4), false)
	xBatchBytes := rc.batchStrideBytes(nc.n.Inputs[0], uint64(cm.cin)*uint64(cm.iH)*uint64(cm.iW)*4)
	yBatchBytes := rc.batchStrideBytes(nc.outName, uint64(M)*uint64(N)*4)
	resBatchBytes := uint64(M) * uint64(N) * 4
	if cm.resBDA != 0 {
		resBatchBytes = rc.batchStrideBytes(nc.n.Inputs[3], resBatchBytes)
	}
	for bi := uint64(0); bi < uint64(cm.B); bi++ {
		colPC := spirv.Im2Col3x3PC{
			AddrX: cm.xL.bda + bi*xBatchBytes, AddrCol: rc.s.scratchBuf.BDA,
			Cin: cm.cin, IH: cm.iH, IW: cm.iW, OH: cm.oH, OW: cm.oW, Stride: cm.sH, Pad: cm.pT,
		}
		if rc.prof != nil {
			bytes := 4 * (uint64(cm.cin)*uint64(cm.iH)*uint64(cm.iW) + uint64(colTot))
			rc.prof.SetDetail(fmt.Sprintf("im2col[C=%d,OH=%d,OW=%d]", cm.cin, cm.oH, cm.oW), 0, bytes)
		}
		rc.beforeDispatch([]memRange{cm.xR}, []memRange{scrR})
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.im2col3x3, unsafe.Pointer(&colPC), uint32(unsafe.Sizeof(colPC)), [3]uint32{(colTot + 255) / 256, 1, 1})
		resAddrI := uint64(0)
		if cm.resBDA != 0 {
			resAddrI = cm.resBDA + bi*resBatchBytes
		}
		if rc.prof != nil {
			flops := 2 * uint64(M) * uint64(N) * uint64(K)
			bytes := 4*(uint64(M)*uint64(K)+uint64(K)*uint64(N)+uint64(M)*uint64(N)) + cm.resReadBytes(uint64(M)*uint64(N))
			rc.prof.SetDetail(fmt.Sprintf("conv3x3_gemm[M=%d,N=%d,K=%d]", M, N, K), flops, bytes)
		}
		rc.emitFP32GEMM(fp32GEMMSpec{
			addrA: wL.bda, addrB: rc.s.scratchBuf.BDA, addrBias: cm.biasBDA, addrC: nc.outL.bda + bi*yBatchBytes, addrRes: resAddrI,
			M: M, N: N, K: K, batch: 1, biasMode: cm.hasBias, actMode: nc.actMode,
			reads: []memRange{rc.tRange(nc.n.Inputs[1]), scrR, cm.biasR, cm.resR}, writes: []memRange{nc.outR},
		})
	}
}
