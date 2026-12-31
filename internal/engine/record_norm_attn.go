package engine

import (
	"fmt"
	"unsafe"

	"github.com/sasasin/shahon/internal/spirv"
)

func (rc *recordCtx) recordLayerNorm(nc *nodeCtx) {
	xVI := rc.si.Values[nc.n.Inputs[0]]
	D := uint32(xVI.Shape[len(xVI.Shape)-1])
	rows := nc.outN / D
	xL := rc.locOf(nc.n.Inputs[0])
	gL := rc.locOf(nc.n.Inputs[1])
	bL := rc.locOf(nc.n.Inputs[2])
	var addBDA uint64
	reads := []memRange{rc.tRange(nc.n.Inputs[0]), rc.tRange(nc.n.Inputs[1]), rc.tRange(nc.n.Inputs[2])}
	if nc.n.AttrInt(attrFusedAdd, 0) != 0 && len(nc.n.Inputs) >= 4 && nc.n.Inputs[3] != "" {
		addBDA = rc.locOf(nc.n.Inputs[3]).bda
		reads = append(reads, rc.tRange(nc.n.Inputs[3]))
	}
	pc := spirv.LayerNormPC{
		AddrX: xL.bda, AddrGamma: gL.bda, AddrBeta: bL.bda, AddrY: nc.outL.bda,
		Rows: rows, D: D, Eps: nc.n.AttrFloat("epsilon", 1e-5), AddrAdd: addBDA,
	}
	if rc.prof != nil {
		addB := uint64(0)
		if addBDA != 0 {
			addB = uint64(nc.outN) * 4
		}
		rc.prof.SetDetail(fmt.Sprintf("ln[R=%d,D=%d]", rows, D), 0, uint64(nc.outN)*8+uint64(D)*8+addB)
	}
	rc.beforeDispatch(reads, []memRange{nc.outR})
	if D == 512 && xL.bda%16 == 0 && gL.bda%16 == 0 && bL.bda%16 == 0 && nc.outL.bda%16 == 0 && (addBDA == 0 || addBDA%16 == 0) {
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.layerNormV4D512W32, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{rows, 1, 1})
	} else {
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.layerNormW32, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{rows, 1, 1})
	}
}

func (rc *recordCtx) recordSoftmax(nc *nodeCtx) {
	xVI := rc.si.Values[nc.n.Inputs[0]]
	D := uint32(xVI.Shape[len(xVI.Shape)-1])
	rows := nc.outN / D
	var maskBDA uint64
	var rowsPerMask uint32
	reads := []memRange{rc.tRange(nc.n.Inputs[0])}
	if nc.n.AttrInt(attrFusedMask, 0) != 0 && len(nc.n.Inputs) >= 2 && nc.n.Inputs[1] != "" {
		maskVI := rc.si.Values[nc.n.Inputs[1]]
		maskBDA = rc.locOf(nc.n.Inputs[1]).bda
		if maskRows := uint32(numElems(maskVI.Shape)) / D; maskRows > 0 {
			rowsPerMask = rows / maskRows
		}
		reads = append(reads, rc.tRange(nc.n.Inputs[1]))
	}
	pc := spirv.SoftmaxPC{
		AddrX: rc.locOf(nc.n.Inputs[0]).bda, AddrY: nc.outL.bda, Rows: rows, D: D,
		AddrMask: maskBDA, RowsPerMask: rowsPerMask,
	}
	if rc.prof != nil {
		maskB := uint64(0)
		if maskBDA != 0 {
			maskB = uint64(numElems(rc.si.Values[nc.n.Inputs[1]].Shape)) * 4
		}
		rc.prof.SetDetail(fmt.Sprintf("softmax[R=%d,D=%d]", rows, D), 0, uint64(nc.outN)*8+maskB)
	}
	rc.beforeDispatch(reads, []memRange{nc.outR})
	if D <= 128 {
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.softmaxD128W32, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{rows, 1, 1})
	} else {
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.softmax, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{rows, 1, 1})
	}
}

func (rc *recordCtx) recordSwiGLUSplit(nc *nodeCtx) {
	halfDim := uint32(nc.outVI.Shape[len(nc.outVI.Shape)-1])
	rows := nc.outN / halfDim
	outF16 := rc.tensorF16 != nil && rc.tensorF16[nc.outName]
	spc := spirv.SwiGLUSplitPC{
		AddrSrc: rc.locOf(nc.n.Inputs[0]).bda, AddrDst: nc.outL.bda,
		Rows: rows, HalfDim: halfDim,
	}
	if rc.prof != nil {
		outB := uint64(nc.outN) * 4
		if outF16 {
			outB = uint64(nc.outN) * 2
		}
		rc.prof.SetDetail(fmt.Sprintf("swiglu_split[R=%d,D=%d]", rows, halfDim), 0, uint64(nc.outN)*8+outB)
	}
	rc.beforeDispatch([]memRange{rc.tRange(nc.n.Inputs[0])}, []memRange{nc.outR})
	pipe := rc.p.swiGLUSplitV4
	if outF16 {
		pipe = rc.p.swiGLUSplitV4F16
	}
	rc.ctx.CmdBindDispatch(rc.cb, pipe, unsafe.Pointer(&spc), uint32(unsafe.Sizeof(spc)), [3]uint32{(rows*(halfDim/4) + 255) / 256, 1, 1})
}

func (rc *recordCtx) recordFlashDiffAttn(nc *nodeCtx) {
	n := nc.n
	B := uint32(nc.outVI.Shape[0])
	S := uint32(nc.outVI.Shape[1])
	H := uint32(n.AttrInt(attrDiffHeads, nc.outVI.Shape[2]/32))
	lambda := n.AttrFloat(attrDiffLambda, 0)
	eps := n.AttrFloat(attrDiffEps, 1e-5)
	qL := rc.locOf(n.Inputs[0])
	kL := rc.locOf(n.Inputs[1])
	vL := rc.locOf(n.Inputs[2])
	reads := []memRange{rc.tRange(n.Inputs[0]), rc.tRange(n.Inputs[1]), rc.tRange(n.Inputs[2])}
	maskBDA := uint64(0)
	if len(n.Inputs) >= 4 && n.Inputs[3] != "" {
		maskBDA = rc.locOf(n.Inputs[3]).bda
		reads = append(reads, rc.tRange(n.Inputs[3]))
	}
	gL := rc.locOf(n.Inputs[4])
	bL := rc.locOf(n.Inputs[5])
	qCol := uint32(n.AttrInt(attrDiffQCol, 0))
	kCol := uint32(n.AttrInt(attrDiffKCol, 0))
	vCol := uint32(n.AttrInt(attrDiffVCol, 0))
	qStride := uint32(n.AttrInt(attrDiffQStride, 0))
	kStride := uint32(n.AttrInt(attrDiffKStride, 0))
	vStride := uint32(n.AttrInt(attrDiffVStride, 0))
	pc := spirv.FlashDiffAttnPC{
		AddrQ: qL.bda + uint64(qCol)*4, AddrK: kL.bda + uint64(kCol)*4, AddrV: vL.bda + uint64(vCol)*4, AddrMask: maskBDA,
		AddrGamma: gL.bda, AddrBeta: bL.bda, AddrOut: nc.outL.bda,
		S: S, H: H, Lambda: lambda, Eps: eps, QScale: 1.0,
		QStride: qStride, KStride: kStride, VStride: vStride,
	}
	if rc.prof != nil {
		// 2*B*H*S*S*(16+16) + 2*B*H*S*S*32 = 128*B*H*S*S FLOPs
		flops := 128 * uint64(B) * uint64(H) * uint64(S) * uint64(S)
		bytes := uint64(B) * uint64(S) * uint64(H) * 32 * 4 * 4
		if maskBDA != 0 {
			bytes += uint64(B) * uint64(S) * 4
		}
		rc.prof.SetDetail(fmt.Sprintf("flash_diff_attn[B=%d,H=%d,S=%d]", B, H, S), flops, bytes)
	}
	rc.beforeDispatch(reads, []memRange{nc.outR})
	if rc.useCoop && rc.p.flashDiffAttnCoopF16 != nil {
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.flashDiffAttnCoopF16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(S + 31) / 32, H, B})
	} else {
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.flashDiffAttn, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(S + 7) / 8, H, B})
	}
}
