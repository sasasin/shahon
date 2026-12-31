package engine

import (
	"fmt"
	"slices"
	"unsafe"

	"github.com/sasasin/shahon/internal/onnx"
	"github.com/sasasin/shahon/internal/spirv"
	"github.com/sasasin/shahon/internal/vk"
)

type copySpanSpec struct {
	srcBuf  *vk.Buffer
	srcOff  uint64
	srcBDA  uint64
	dstBuf  *vk.Buffer
	dstOff  uint64
	dstBDA  uint64
	size    uint64
	srcIsWt bool
}

func (rc *recordCtx) recordSlice(nc *nodeCtx) {
	if _, isAlias := rc.s.plan.aliases[nc.outName]; isAlias {
		return
	}
	inVI := rc.si.Values[nc.n.Inputs[0]]
	inL := rc.locOf(nc.n.Inputs[0])
	starts, _ := rc.si.Constants[nc.n.Inputs[1]].AsInt64()
	dim := inVI.Shape[1]
	st := max(int64(0), starts[0])
	if starts[0] < 0 {
		st = max(int64(0), starts[0]+dim)
	}
	elemB := uint64(tensorElemBytes(rc.tensorF16, nc.n.Inputs[0], inVI.DataType))
	B := uint64(inVI.Shape[0])
	hw := uint64(inVI.Shape[2] * inVI.Shape[3])
	inBatchBytes := uint64(dim) * hw * elemB
	outBatchBytes := uint64(nc.outVI.Shape[1]) * hw * elemB
	stOff := uint64(st) * hw * elemB
	for bi := range B {
		rc.emitCopySpan(copySpanSpec{
			srcBuf: inL.buf, srcOff: inL.offset + bi*inBatchBytes + stOff, srcBDA: inL.bda + bi*inBatchBytes + stOff,
			dstBuf: nc.outL.buf, dstOff: nc.outL.offset + bi*outBatchBytes, dstBDA: nc.outL.bda + bi*outBatchBytes,
			size: outBatchBytes, srcIsWt: inL.isWt,
		})
	}
}

func (rc *recordCtx) emitCopySpan(spec copySpanSpec) {
	if spec.size%4 != 0 {
		rc.resetBarrierAndCache()
		rc.ctx.CmdCopyBuffer(rc.cb, spec.srcBuf, spec.srcOff, spec.dstBuf, spec.dstOff, spec.size)
		rc.resetBarrierAndCache()
		return
	}
	cnt := uint32(spec.size / 4)
	cpc := spirv.FastCopyPC{AddrSrc: spec.srcBDA, AddrDst: spec.dstBDA, CountU32: cnt}
	rc.beforeDispatch(
		[]memRange{rangeFor(spec.srcBuf, spec.srcOff, spec.size, spec.srcIsWt)},
		[]memRange{rangeFor(spec.dstBuf, spec.dstOff, spec.size, false)},
	)
	if spec.size%16 == 0 && spec.srcBDA%16 == 0 && spec.dstBDA%16 == 0 {
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.fastCopyV4, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), [3]uint32{(cnt/4 + 255) / 256, 1, 1})
	} else {
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.fastCopy, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), [3]uint32{(cnt + 255) / 256, 1, 1})
	}
}

func (rc *recordCtx) recordBinary(nc *nodeCtx) {
	aVI := rc.si.Values[nc.n.Inputs[0]]
	bVI := rc.si.Values[nc.n.Inputs[1]]
	aL := rc.locOf(nc.n.Inputs[0])
	bL := rc.locOf(nc.n.Inputs[1])
	reads := []memRange{rc.tRange(nc.n.Inputs[0]), rc.tRange(nc.n.Inputs[1])}
	writes := []memRange{nc.outR}

	if nc.n.OpType == "Mul" && rc.tryRecordChanMul(nc, aVI, bVI, aL, bL) {
		return
	}
	if nc.n.OpType != "Less" && slices.Equal(aVI.Shape, bVI.Shape) {
		rc.recordContigBin(nc, aL, bL, reads, writes)
		return
	}
	if nc.n.OpType == "Add" && rc.tryRecordInnerAddBcast(nc, aVI, bVI, aL, bL) {
		return
	}
	rc.recordBroadcastBin(nc, aVI, bVI, aL, bL)
}

func (rc *recordCtx) tryRecordChanMul(nc *nodeCtx, aVI, bVI onnx.ValueInfo, aL, bL tensorLoc) bool {
	c, hw, swap, ok := isChanMulShape(aVI.Shape, bVI.Shape)
	if !ok {
		return false
	}
	xName, sName := nc.n.Inputs[0], nc.n.Inputs[1]
	xAddr, sAddr := aL.bda, bL.bda
	B := uint32(aVI.Shape[0])
	if swap {
		xName, sName = nc.n.Inputs[1], nc.n.Inputs[0]
		xAddr, sAddr = bL.bda, aL.bda
		B = uint32(bVI.Shape[0])
	}
	if B < 1 {
		B = 1
	}
	useF16 := rc.tensorF16[xName] && rc.tensorF16[nc.outName]
	elemB := uint64(4)
	if useF16 {
		elemB = 2
	}
	xStrideB := rc.batchStrideBytes(xName, uint64(c*hw)*elemB)
	yStrideB := rc.batchStrideBytes(nc.outName, uint64(c*hw)*elemB)
	sStrideB := uint64(c) * uint64(tensorElemBytes(rc.tensorF16, sName, rc.si.Values[sName].DataType))
	if rc.prof != nil {
		bytes := uint64(B) * (uint64(c*hw)*2*elemB + uint64(c)*4)
		rc.prof.SetDetail(fmt.Sprintf("chan_mul[C=%d,HW=%d]", c, hw), 0, bytes)
	}
	rc.beforeDispatch([]memRange{rc.tRange(nc.n.Inputs[0]), rc.tRange(nc.n.Inputs[1])}, []memRange{nc.outR})
	for bi := uint64(0); bi < uint64(B); bi++ {
		xa := xAddr + bi*xStrideB
		sa := sAddr + bi*sStrideB
		ya := nc.outL.bda + bi*yStrideB
		pc := spirv.ChannelMulPC{AddrX: xa, AddrScale: sa, AddrY: ya, C: c, HW: hw}
		switch {
		case useF16 && hw%8 == 0 && xa%16 == 0 && ya%16 == 0:
			rc.ctx.CmdBindDispatch(rc.cb, rc.p.chanMulV4F16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(hw/8 + 255) / 256, c, 1})
		case hw%4 == 0 && xa%16 == 0 && ya%16 == 0:
			rc.ctx.CmdBindDispatch(rc.cb, rc.p.chanMulV4, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(hw/4 + 255) / 256, c, 1})
		default:
			rc.ctx.CmdBindDispatch(rc.cb, rc.p.chanMul, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(hw + 255) / 256, c, 1})
		}
	}
	return true
}

func (rc *recordCtx) recordContigBin(nc *nodeCtx, aL, bL tensorLoc, reads, writes []memRange) {
	pc := spirv.ContigBinPC{AddrA: aL.bda, AddrB: bL.bda, AddrOut: nc.outL.bda, N: nc.outN}
	var pipe *vk.ComputePipeline
	gx := (nc.outN + 255) / 256
	vecOK := nc.outN%4 == 0 && aL.bda%16 == 0 && bL.bda%16 == 0 && nc.outL.bda%16 == 0
	switch nc.n.OpType {
	case "Add":
		pipe = rc.p.addFast
		if vecOK {
			pipe = rc.p.addFastV4
			gx = (nc.outN/4 + 255) / 256
		}
	case "Sub":
		pipe = rc.p.subFast
	case "Mul":
		pipe = rc.p.mulFast
		if vecOK {
			pipe = rc.p.mulFastV4
			gx = (nc.outN/4 + 255) / 256
		}
	case "Div":
		pipe = rc.p.divFast
	}
	if rc.prof != nil {
		rc.prof.SetDetail(fmt.Sprintf("%s[N=%d]", nc.n.OpType, nc.outN), 0, uint64(nc.outN)*12)
	}
	rc.beforeDispatch(reads, writes)
	rc.ctx.CmdBindDispatch(rc.cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{gx, 1, 1})
}

func isInnerAddBcast(fullSh, smallSh []int64, outN int64) bool {
	if len(smallSh) == 0 || len(smallSh) > len(fullSh) {
		return false
	}
	off := len(fullSh) - len(smallSh)
	for i, sd := range smallSh {
		if i == 0 && sd == 1 {
			continue
		}
		if sd != fullSh[off+i] {
			return false
		}
	}
	sm := numElems(smallSh)
	return sm > 0 && sm%4 == 0 && outN%sm == 0
}

func isTrailingAddMatch(fullSh, smallSh []int64, outN int64) (int64, bool) {
	if isInnerAddBcast(fullSh, smallSh, outN) {
		return numElems(smallSh), numElems(fullSh) == outN
	}
	if len(smallSh) == 0 || len(smallSh) > len(fullSh) {
		return 0, false
	}
	off := len(fullSh) - len(smallSh)
	leadOnes := true
	for i, sd := range smallSh {
		if leadOnes && sd == 1 {
			continue
		}
		leadOnes = false
		if sd != fullSh[off+i] {
			return 0, false
		}
	}
	sm := numElems(smallSh)
	if sm > 0 && sm%4 == 0 && outN%sm == 0 && numElems(fullSh) == outN {
		return sm, true
	}
	return 0, false
}

func (rc *recordCtx) tryRecordInnerAddBcast(nc *nodeCtx, aVI, bVI onnx.ValueInfo, aL, bL tensorLoc) bool {
	if nc.outN%4 != 0 || nc.outL.bda%16 != 0 || aL.bda%16 != 0 || bL.bda%16 != 0 {
		return false
	}
	var fullAddr, smallAddr uint64
	var smallElems int64
	var okBcast bool
	if sm, ok := isTrailingAddMatch(aVI.Shape, bVI.Shape, int64(nc.outN)); ok {
		fullAddr, smallAddr, smallElems, okBcast = aL.bda, bL.bda, sm, true
	} else if sm, ok := isTrailingAddMatch(bVI.Shape, aVI.Shape, int64(nc.outN)); ok {
		fullAddr, smallAddr, smallElems, okBcast = bL.bda, aL.bda, sm, true
	}
	if !okBcast {
		return false
	}
	totalV4 := nc.outN / 4
	innerV4 := uint32(smallElems / 4)
	bpc := spirv.BcastInnerAddV4PC{
		AddrA: fullAddr, AddrB: smallAddr, AddrOut: nc.outL.bda,
		TotalV4: totalV4, InnerV4: innerV4,
	}
	if rc.prof != nil {
		rc.prof.SetDetail(fmt.Sprintf("add_bcast_v4[N=%d,inner=%d]", nc.outN, smallElems), 0, uint64(nc.outN)*8+uint64(smallElems)*4)
	}
	rc.beforeDispatch([]memRange{rc.tRange(nc.n.Inputs[0]), rc.tRange(nc.n.Inputs[1])}, []memRange{nc.outR})
	rc.ctx.CmdBindDispatch(rc.cb, rc.p.addBcastInnerV4, unsafe.Pointer(&bpc), uint32(unsafe.Sizeof(bpc)), [3]uint32{(totalV4 + 255) / 256, 1, 1})
	return true
}

func (rc *recordCtx) recordBroadcastBin(nc *nodeCtx, aVI, bVI onnx.ValueInfo, aL, bL tensorLoc) {
	d, sa := pad4DAndStrides(aVI.Shape, nc.outVI.Shape)
	_, sb := pad4DAndStrides(bVI.Shape, nc.outVI.Shape)
	pc := spirv.BroadcastBinPC{
		AddrA: aL.bda, AddrB: bL.bda, AddrOut: nc.outL.bda,
		Total: nc.outN, D: d, SA: sa, SB: sb,
	}
	var pipe *vk.ComputePipeline
	switch nc.n.OpType {
	case "Add":
		pipe = rc.p.add
	case "Sub":
		pipe = rc.p.sub
	case "Mul":
		pipe = rc.p.mul
	case "Div":
		pipe = rc.p.div
	case "Less":
		pipe = rc.p.less
	}
	if rc.prof != nil {
		bytes := uint64(numElems(aVI.Shape)+numElems(bVI.Shape)+int64(nc.outN)) * 4
		rc.prof.SetDetail(fmt.Sprintf("%s[N=%d]", nc.n.OpType, nc.outN), 0, bytes)
	}
	rc.beforeDispatch([]memRange{rc.tRange(nc.n.Inputs[0]), rc.tRange(nc.n.Inputs[1])}, []memRange{nc.outR})
	rc.ctx.CmdBindDispatch(rc.cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(nc.outN + 255) / 256, 1, 1})
}

func (rc *recordCtx) recordWhere(nc *nodeCtx) {
	cVI := rc.si.Values[nc.n.Inputs[0]]
	xVI := rc.si.Values[nc.n.Inputs[1]]
	yVI := rc.si.Values[nc.n.Inputs[2]]
	d, sc := pad4DAndStrides(cVI.Shape, nc.outVI.Shape)
	_, sx := pad4DAndStrides(xVI.Shape, nc.outVI.Shape)
	_, sy := pad4DAndStrides(yVI.Shape, nc.outVI.Shape)
	pc := spirv.WherePC{
		AddrCond: rc.locOf(nc.n.Inputs[0]).bda,
		AddrX:    rc.locOf(nc.n.Inputs[1]).bda,
		AddrY:    rc.locOf(nc.n.Inputs[2]).bda,
		AddrOut:  nc.outL.bda,
		Total:    nc.outN, D: d, SC: sc, SX: sx, SY: sy,
	}
	if rc.prof != nil {
		bytes := uint64(numElems(cVI.Shape)+numElems(xVI.Shape)+numElems(yVI.Shape)+int64(nc.outN)) * 4
		rc.prof.SetDetail(fmt.Sprintf("where[N=%d]", nc.outN), 0, bytes)
	}
	rc.beforeDispatch([]memRange{rc.tRange(nc.n.Inputs[0]), rc.tRange(nc.n.Inputs[1]), rc.tRange(nc.n.Inputs[2])}, []memRange{nc.outR})
	rc.ctx.CmdBindDispatch(rc.cb, rc.p.where, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(nc.outN + 255) / 256, 1, 1})
}

func (rc *recordCtx) recordUnary(nc *nodeCtx) {
	inL := rc.locOf(nc.n.Inputs[0])
	pc := spirv.UnaryPC{AddrIn: inL.bda, AddrOut: nc.outL.bda, N: nc.outN}
	var pipe *vk.ComputePipeline
	switch nc.n.OpType {
	case "Sigmoid":
		pipe = rc.p.sigmoid
	case "SiLU":
		pipe = rc.p.silu
	case "GELU":
		pipe = rc.p.gelu
	case "Exp":
		pipe = rc.p.exp
	case "Erf":
		pipe = rc.p.erf
	}
	if rc.prof != nil {
		rc.prof.SetDetail(fmt.Sprintf("%s[N=%d]", nc.n.OpType, nc.outN), 0, uint64(nc.outN)*8)
	}
	rc.beforeDispatch([]memRange{rc.tRange(nc.n.Inputs[0])}, []memRange{nc.outR})
	rc.ctx.CmdBindDispatch(rc.cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(nc.outN + 255) / 256, 1, 1})
}

func (rc *recordCtx) recordBatchNorm(nc *nodeCtx) {
	xVI := rc.si.Values[nc.n.Inputs[0]]
	B := uint64(max(1, int(xVI.Shape[0])))
	C := uint32(xVI.Shape[1])
	HW := uint32(xVI.Shape[2] * xVI.Shape[3])
	scL := rc.bnScaleLoc[nc.outName]
	biL := rc.bnBiasLoc[nc.outName]
	xAddr := rc.locOf(nc.n.Inputs[0]).bda
	inF16 := rc.tensorF16[nc.n.Inputs[0]]
	outF16 := rc.tensorF16[nc.outName]
	inB := uint64(4)
	if inF16 {
		inB = 2
	}
	outB := uint64(4)
	if outF16 {
		outB = 2
	}
	if rc.prof != nil {
		bytes := B * (uint64(C*HW)*(inB+outB) + uint64(C)*8)
		rc.prof.SetDetail(fmt.Sprintf("bn[C=%d,HW=%d]", C, HW), B*uint64(C*HW)*2, bytes)
	}
	xBatchStride := rc.batchStrideBytes(nc.n.Inputs[0], uint64(C*HW)*inB)
	yBatchStride := rc.batchStrideBytes(nc.outName, uint64(C*HW)*outB)
	rc.beforeDispatch([]memRange{rc.tRange(nc.n.Inputs[0])}, []memRange{nc.outR})
	for bi := range B {
		xa := xAddr + bi*xBatchStride
		ya := nc.outL.bda + bi*yBatchStride
		pc := spirv.ChannelAffinePC{
			AddrX:     xa,
			AddrScale: rc.s.weightBuf.BDA + scL.offset,
			AddrBias:  rc.s.weightBuf.BDA + biL.offset,
			AddrY:     ya,
			C:         C, HW: HW, ActMode: nc.actMode,
		}
		switch {
		case inF16 && outF16 && HW%8 == 0 && xa%16 == 0 && ya%16 == 0:
			rc.ctx.CmdBindDispatch(rc.cb, rc.p.chanAffineV4F16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(HW/8 + 255) / 256, C, 1})
		case !inF16 && outF16 && HW%4 == 0 && xa%16 == 0 && ya%8 == 0:
			rc.ctx.CmdBindDispatch(rc.cb, rc.p.chanAffineV4Out16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(HW/4 + 255) / 256, C, 1})
		case HW%4 == 0 && xa%16 == 0 && ya%16 == 0:
			rc.ctx.CmdBindDispatch(rc.cb, rc.p.chanAffineV4, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(HW/4 + 255) / 256, C, 1})
		default:
			rc.ctx.CmdBindDispatch(rc.cb, rc.p.chanAffine, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(C*HW + 255) / 256, 1, 1})
		}
	}
}

func (rc *recordCtx) recordConcat(nc *nodeCtx) error {
	// All Concats in TextDetector are axis=1 over [B, C_i, H, W].
	if nc.n.AttrInt("axis", 0) != 1 {
		return fmt.Errorf("unsupported Concat axis %d in %q", nc.n.AttrInt("axis", 0), nc.n.Name)
	}
	B := uint64(max(1, int(nc.outVI.Shape[0])))
	outBatchSz := uint64(numElems(nc.outVI.Shape)*tensorElemBytes(rc.tensorF16, nc.outName, nc.outVI.DataType)) / B
	for bi := range B {
		dstOff := nc.outL.offset + bi*outBatchSz
		dstBDA := nc.outL.bda + bi*outBatchSz
		for _, inp := range nc.n.Inputs {
			inVI := rc.si.Values[inp]
			inL := rc.locOf(inp)
			sz := uint64(numElems(inVI.Shape)*tensorElemBytes(rc.tensorF16, inp, inVI.DataType)) / B
			inBatchStride := rc.batchStrideBytes(inp, sz)
			srcOff := inL.offset + bi*inBatchStride
			srcBDA := inL.bda + bi*inBatchStride
			if inL.buf == nc.outL.buf && srcOff == dstOff {
				dstOff += sz
				dstBDA += sz
				continue
			}
			if rc.prof != nil {
				rc.prof.SetDetail(fmt.Sprintf("concat[%dB]", sz), 0, sz*2)
			}
			rc.emitCopySpan(copySpanSpec{
				srcBuf: inL.buf, srcOff: srcOff, srcBDA: srcBDA,
				dstBuf: nc.outL.buf, dstOff: dstOff, dstBDA: dstBDA,
				size: sz, srcIsWt: inL.isWt,
			})
			dstOff += sz
			dstBDA += sz
		}
	}
	return nil
}

func (rc *recordCtx) recordReduceMean(nc *nodeCtx) error {
	xVI := rc.si.Values[nc.n.Inputs[0]]
	if len(xVI.Shape) != 4 {
		return fmt.Errorf("unsupported ReduceMean shape %v in %q", xVI.Shape, nc.n.Name)
	}
	B := uint64(max(1, int(xVI.Shape[0])))
	C := uint32(xVI.Shape[1])
	HW := uint32(xVI.Shape[2] * xVI.Shape[3])
	xAddr := rc.locOf(nc.n.Inputs[0]).bda
	useF16 := rc.tensorF16[nc.n.Inputs[0]]
	inB := uint64(4)
	if useF16 {
		inB = 2
	}
	if rc.prof != nil {
		rc.prof.SetDetail(fmt.Sprintf("reduce[C=%d,HW=%d]", C, HW), 0, B*(uint64(C*HW)*inB+uint64(C)*4))
	}
	rc.beforeDispatch([]memRange{rc.tRange(nc.n.Inputs[0])}, []memRange{nc.outR})
	for bi := range B {
		xa := xAddr + bi*uint64(C*HW)*inB
		ya := nc.outL.bda + bi*uint64(C)*4
		pc := spirv.ReduceMeanHWPC{AddrX: xa, AddrY: ya, C: C, HW: HW}
		switch {
		case useF16 && HW%8 == 0 && xa%16 == 0:
			rc.ctx.CmdBindDispatch(rc.cb, rc.p.reduceMeanV4In16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{C, 1, 1})
		case HW%4 == 0 && xa%16 == 0:
			rc.ctx.CmdBindDispatch(rc.cb, rc.p.reduceMeanV4, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{C, 1, 1})
		default:
			rc.ctx.CmdBindDispatch(rc.cb, rc.p.reduceMean, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{C, 1, 1})
		}
	}
	return nil
}

func (rc *recordCtx) recordResize(nc *nodeCtx) {
	xVI := rc.si.Values[nc.n.Inputs[0]]
	xAddr := rc.locOf(nc.n.Inputs[0]).bda
	B := uint64(max(1, int(xVI.Shape[0])))
	oH := uint32(nc.outVI.Shape[2])
	oW := uint32(nc.outVI.Shape[3])
	iH := uint32(xVI.Shape[2])
	iW := uint32(xVI.Shape[3])
	C := uint32(xVI.Shape[1])
	useF16 := rc.tensorF16[nc.n.Inputs[0]] && rc.tensorF16[nc.outName]
	elemB := uint64(4)
	if useF16 {
		elemB = 2
	}
	if rc.prof != nil {
		bytes := uint64(numElems(xVI.Shape)+int64(nc.outN)) * elemB
		rc.prof.SetDetail(fmt.Sprintf("resize[C=%d,%dx%d->%dx%d]", C, iH, iW, oH, oW), 0, bytes)
	}
	xBatchBytes := rc.batchStrideBytes(nc.n.Inputs[0], uint64(C)*uint64(iH)*uint64(iW)*elemB)
	yBatchBytes := rc.batchStrideBytes(nc.outName, uint64(C)*uint64(oH)*uint64(oW)*elemB)
	rc.beforeDispatch([]memRange{rc.tRange(nc.n.Inputs[0])}, []memRange{nc.outR})
	for bi := range B {
		xa := xAddr + bi*xBatchBytes
		ya := nc.outL.bda + bi*yBatchBytes
		pc := spirv.ResizePC{AddrX: xa, AddrY: ya, C: C, IH: iH, IW: iW, OH: oH, OW: oW}
		if useF16 && oW%2 == 0 && xa%4 == 0 && ya%4 == 0 {
			rc.ctx.CmdBindDispatch(rc.cb, rc.p.resizeF16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{((oW / 2) + 15) / 16, (oH + 15) / 16, C})
		} else {
			rc.ctx.CmdBindDispatch(rc.cb, rc.p.resize, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(oW + 15) / 16, (oH + 15) / 16, C})
		}
	}
}

func (rc *recordCtx) recordPad(nc *nodeCtx) {
	xVI := rc.si.Values[nc.n.Inputs[0]]
	pads, _ := rc.si.Constants[nc.n.Inputs[1]].AsInt64()
	padVal := float32(0)
	if len(nc.n.Inputs) >= 3 && nc.n.Inputs[2] != "" {
		fs, _ := rc.si.Constants[nc.n.Inputs[2]].AsFloat32()
		padVal = fs[0]
	}
	B := uint64(max(1, int(xVI.Shape[0])))
	C := uint32(xVI.Shape[1])
	iH, iW := uint32(xVI.Shape[2]), uint32(xVI.Shape[3])
	oH, oW := uint32(nc.outVI.Shape[2]), uint32(nc.outVI.Shape[3])
	outPerBatch := C * oH * oW
	if rc.prof != nil {
		rc.prof.SetDetail(fmt.Sprintf("pad[C=%d,%dx%d]", C, oH, oW), 0, uint64(numElems(xVI.Shape)+int64(nc.outN))*4)
	}
	rc.beforeDispatch([]memRange{rc.tRange(nc.n.Inputs[0])}, []memRange{nc.outR})
	for bi := range B {
		pc := spirv.Pad2DPC{
			AddrX: rc.locOf(nc.n.Inputs[0]).bda + bi*uint64(C*iH*iW)*4,
			AddrY: nc.outL.bda + bi*uint64(outPerBatch)*4,
			C:     C, IH: iH, IW: iW, OH: oH, OW: oW,
			PT: uint32(pads[2]), PL: uint32(pads[3]), PadVal: padVal,
		}
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.pad2d, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(outPerBatch + 255) / 256, 1, 1})
	}
}

func (rc *recordCtx) recordMaxPool(nc *nodeCtx) {
	xVI := rc.si.Values[nc.n.Inputs[0]]
	B := uint64(max(1, int(xVI.Shape[0])))
	C := uint32(xVI.Shape[1])
	iH, iW := uint32(xVI.Shape[2]), uint32(xVI.Shape[3])
	oH, oW := uint32(nc.outVI.Shape[2]), uint32(nc.outVI.Shape[3])
	outPerBatch := C * oH * oW
	if rc.prof != nil {
		rc.prof.SetDetail(fmt.Sprintf("maxpool[C=%d,%dx%d]", C, oH, oW), 0, uint64(numElems(xVI.Shape)+int64(nc.outN))*4)
	}
	rc.beforeDispatch([]memRange{rc.tRange(nc.n.Inputs[0])}, []memRange{nc.outR})
	for bi := range B {
		pc := spirv.MaxPool3x3PC{
			AddrX: rc.locOf(nc.n.Inputs[0]).bda + bi*uint64(C*iH*iW)*4,
			AddrY: nc.outL.bda + bi*uint64(outPerBatch)*4,
			C:     C, IH: iH, IW: iW, OH: oH, OW: oW,
		}
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.maxPool3x3, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(outPerBatch + 255) / 256, 1, 1})
	}
}

func (rc *recordCtx) recordTranspose(nc *nodeCtx) error {
	inVI := rc.si.Values[nc.n.Inputs[0]]
	if len(inVI.Shape) != 4 {
		return fmt.Errorf("unsupported Transpose rank %d in %q", len(inVI.Shape), nc.n.Name)
	}
	perm := nc.n.AttrInts("perm")
	inS := make([]uint32, 4)
	st := uint32(1)
	for i := 3; i >= 0; i-- {
		inS[i] = st
		st *= uint32(inVI.Shape[i])
	}
	var od, is [4]uint32
	for i := range 4 {
		od[i] = uint32(nc.outVI.Shape[i])
		is[i] = inS[perm[i]]
	}
	pc := spirv.Transpose4DPC{
		AddrIn: rc.locOf(nc.n.Inputs[0]).bda, AddrOut: nc.outL.bda,
		Total: nc.outN, OD: od, IS: is,
	}
	if rc.prof != nil {
		rc.prof.SetDetail(fmt.Sprintf("transpose[N=%d]", nc.outN), 0, uint64(nc.outN)*8)
	}
	rc.beforeDispatch([]memRange{rc.tRange(nc.n.Inputs[0])}, []memRange{nc.outR})
	rc.ctx.CmdBindDispatch(rc.cb, rc.p.transpose, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(nc.outN + 255) / 256, 1, 1})
	return nil
}

func (rc *recordCtx) recordMod(nc *nodeCtx) error {
	mVals, err := rc.si.Constants[nc.n.Inputs[1]].AsInt64()
	if err != nil {
		return fmt.Errorf("Mod divisor not constant in %q: %w", nc.n.Name, err)
	}
	pc := spirv.ModI64PC{
		AddrIn: rc.locOf(nc.n.Inputs[0]).bda, AddrOut: nc.outL.bda,
		N: nc.outN, ModVal: uint64(mVals[0]),
	}
	if rc.prof != nil {
		rc.prof.SetDetail(fmt.Sprintf("mod[N=%d]", nc.outN), 0, uint64(nc.outN)*16)
	}
	rc.beforeDispatch([]memRange{rc.tRange(nc.n.Inputs[0])}, []memRange{nc.outR})
	rc.ctx.CmdBindDispatch(rc.cb, rc.p.modI64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(nc.outN + 63) / 64, 1, 1})
	return nil
}

func (rc *recordCtx) recordGather(nc *nodeCtx) error {
	dataVI := rc.si.Values[nc.n.Inputs[0]]
	idxName := nc.n.Inputs[1]
	axis := int(nc.n.AttrInt("axis", 0))
	if axis < 0 {
		axis += len(dataVI.Shape)
	}
	if cIdx, ok := rc.si.Constants[idxName]; ok {
		return rc.recordGatherConst(nc, dataVI, cIdx, axis)
	}
	if axis == 0 && len(dataVI.Shape) == 2 {
		rc.recordGatherAxis0(nc, dataVI, idxName)
		return nil
	}
	return fmt.Errorf("unsupported dynamic Gather axis=%d shape=%v in %q", axis, dataVI.Shape, nc.n.Name)
}

func (rc *recordCtx) recordGatherConst(nc *nodeCtx, dataVI onnx.ValueInfo, cIdx *onnx.Tensor, axis int) error {
	idxs, err := cIdx.AsInt64()
	if err != nil || len(idxs) != 1 {
		return fmt.Errorf("unsupported constant Gather indices in %q", nc.n.Name)
	}
	ix := idxs[0]
	if ix < 0 {
		ix += dataVI.Shape[axis]
	}
	outer := int64(1)
	for i := range axis {
		outer *= dataVI.Shape[i]
	}
	inner := int64(1)
	for i := axis + 1; i < len(dataVI.Shape); i++ {
		inner *= dataVI.Shape[i]
	}
	pc := spirv.GatherScalarAxisPC{
		AddrData: rc.locOf(nc.n.Inputs[0]).bda, AddrOut: nc.outL.bda,
		Outer: uint32(outer), AxisDim: uint32(dataVI.Shape[axis]), Inner: uint32(inner), Idx: uint32(ix),
	}
	if rc.prof != nil {
		rc.prof.SetDetail(fmt.Sprintf("gather_sc[N=%d]", nc.outN), 0, uint64(nc.outN)*8)
	}
	rc.beforeDispatch([]memRange{rc.tRange(nc.n.Inputs[0])}, []memRange{nc.outR})
	rc.ctx.CmdBindDispatch(rc.cb, rc.p.gatherSc, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(nc.outN + 255) / 256, 1, 1})
	return nil
}

func (rc *recordCtx) recordGatherAxis0(nc *nodeCtx, dataVI onnx.ValueInfo, idxName string) {
	M := uint32(dataVI.Shape[0])
	D := uint32(dataVI.Shape[1])
	N := uint32(numElems(rc.si.Values[idxName].Shape))
	pc := spirv.GatherAxis0I64PC{
		AddrTable: rc.locOf(nc.n.Inputs[0]).bda, AddrIndices: rc.locOf(idxName).bda, AddrOut: nc.outL.bda,
		N: N, D: D, M: M,
	}
	if rc.prof != nil {
		rc.prof.SetDetail(fmt.Sprintf("gather_a0[N=%d,D=%d]", N, D), 0, uint64(nc.outN)*4+uint64(N)*8)
	}
	rc.beforeDispatch([]memRange{rc.tRange(nc.n.Inputs[0]), rc.tRange(idxName)}, []memRange{nc.outR})
	rc.ctx.CmdBindDispatch(rc.cb, rc.p.gatherA0, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(nc.outN + 255) / 256, 1, 1})
}
