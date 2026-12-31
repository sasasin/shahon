package engine

import (
	"fmt"
	"unsafe"

	"github.com/sasasin/shahon/internal/onnx"
	"github.com/sasasin/shahon/internal/spirv"
	"github.com/sasasin/shahon/internal/vk"
)

type castCacheEntry struct {
	valid      bool
	isFP8      bool
	srcName    string
	srcRange   memRange
	rows, cols uint32
	rowsPad    uint32
	colsPad    uint32
	batch      uint32
	scrRange   memRange
	scrScaleR  memRange
	scaleAddr  uint64
}

type recordCtx struct {
	s          *Session
	ctx        *vk.Context
	p          *Pipelines
	cb         *vk.CommandBuffer
	prof       *GPUProfiler
	si         *onnx.ShapeInfo
	locOf      func(string) tensorLoc
	wtF16Locs  map[string]tensorLoc
	bnScaleLoc map[string]tensorLoc
	bnBiasLoc  map[string]tensorLoc
	bt         *barrierTracker
	castCache  castCacheEntry
	useCoop    bool
	tensorF16  map[string]bool
}

type nodeCtx struct {
	n       *onnx.Node
	outName string
	outVI   onnx.ValueInfo
	outL    tensorLoc
	outN    uint32
	outR    memRange
	actMode uint32
}

type reduceSplitKSpec struct {
	partAddr uint64
	biasBDA  uint64
	outBDA   uint64
	resBDA   uint64
	M        uint32
	N        uint32
	sk       uint32
	hasBias  uint32
	actMode  uint32
	outF16   bool
	reads    []memRange
	writes   []memRange
}

type coopF16Spec struct {
	addrA     uint64
	addrB     uint64
	addrBias  uint64
	addrC     uint64
	addrRes   uint64
	M         uint32
	N         uint32
	kPad      uint32
	nPad      uint32
	strideA16 uint32
	strideB16 uint32
	strideC   uint32
	batch     uint32
	biasMode  uint32
	actMode   uint32
	outF16    bool
	reads     []memRange
	writes    []memRange
}

type fp32GEMMSpec struct {
	addrA    uint64
	addrB    uint64
	addrBias uint64
	addrC    uint64
	addrRes  uint64
	M        uint32
	N        uint32
	K        uint32
	strideA  uint32
	strideB  uint32
	strideC  uint32
	batch    uint32
	biasMode uint32
	actMode  uint32
	reads    []memRange
	writes   []memRange
}

func pad4DAndStrides(in, out []int64) (d [4]uint32, s [4]uint32) {
	for i := range 4 {
		d[i] = 1
		s[i] = 0
	}
	outOff := 4 - len(out)
	for i := range out {
		d[outOff+i] = uint32(out[i])
	}
	inStrides := make([]uint32, len(in))
	if len(in) > 0 {
		st := uint32(1)
		for i := len(in) - 1; i >= 0; i-- {
			inStrides[i] = st
			st *= uint32(in[i])
		}
	}
	inOff := 4 - len(in)
	for i := range in {
		if in[i] == out[len(out)-len(in)+i] && in[i] > 1 {
			s[inOff+i] = inStrides[i]
		}
	}
	return d, s
}

type recordSpec struct {
	cb         *vk.CommandBuffer
	prof       *GPUProfiler
	g          *onnx.Graph
	si         *onnx.ShapeInfo
	locOf      func(string) tensorLoc
	wtF16Locs  map[string]tensorLoc
	bnScaleLoc map[string]tensorLoc
	bnBiasLoc  map[string]tensorLoc
}

func (s *Session) recordNodes(spec recordSpec) error {
	p := s.pipes
	rc := &recordCtx{
		s:          s,
		ctx:        s.ctx,
		p:          p,
		cb:         spec.cb,
		prof:       spec.prof,
		si:         spec.si,
		locOf:      spec.locOf,
		wtF16Locs:  spec.wtF16Locs,
		bnScaleLoc: spec.bnScaleLoc,
		bnBiasLoc:  spec.bnBiasLoc,
		bt:         newBarrierTracker(),
		useCoop:    (s.PrecisionMode == PrecisionFP16Coop || s.PrecisionMode == PrecisionFP8Coop) && p.hasCoopF16,
		tensorF16:  s.plan.tensorF16,
	}
	for _, n := range spec.g.Nodes {
		if err := rc.recordNode(n); err != nil {
			return err
		}
	}
	return nil
}

func (rc *recordCtx) beforeDispatch(reads, writes []memRange) {
	rc.bt.BeforeDispatch(rc.ctx, rc.cb, reads, writes)
	if !rc.castCache.valid {
		return
	}
	for _, w := range writes {
		if w.overlaps(rc.castCache.scrRange) || (rc.castCache.isFP8 && w.overlaps(rc.castCache.scrScaleR)) || w.overlaps(rc.castCache.srcRange) {
			rc.castCache.valid = false
			return
		}
	}
}

func (rc *recordCtx) resetBarrierAndCache() {
	rc.ctx.CmdBarrierAll(rc.cb)
	rc.bt.Reset()
	rc.castCache.valid = false
}

func (rc *recordCtx) batchStrideBytes(name string, defaultBytes uint64) uint64 {
	if a, ok := rc.s.plan.aliases[name]; ok && a.batchStride > 0 {
		return a.batchStride
	}
	return defaultBytes
}

func (rc *recordCtx) tRange(name string) memRange {
	if name == "" {
		return memRange{}
	}
	loc := rc.locOf(name)
	if loc.isWt {
		return memRange{}
	}
	if vi, ok := rc.si.Values[name]; ok {
		sz := uint64(numElems(vi.Shape) * tensorElemBytes(rc.tensorF16, name, vi.DataType))
		if sz == 0 {
			sz = 4
		}
		if a, okA := rc.s.plan.aliases[name]; okA && a.batchStride > 0 && len(vi.Shape) >= 1 && vi.Shape[0] > 1 {
			B := uint64(vi.Shape[0])
			perB := sz / B
			sz = (B-1)*a.batchStride + perB
		}
		return rangeFor(loc.buf, loc.offset, sz, false)
	}
	return rangeFor(loc.buf, loc.offset, loc.size, false)
}

func (rc *recordCtx) emitReduceSplitK(spec reduceSplitKSpec) {
	rpc := spirv.ReduceSplitKPC{
		AddrPartial: spec.partAddr, AddrBias: spec.biasBDA, AddrY: spec.outBDA,
		Cout: spec.M, OHW: spec.N, SplitK: spec.sk, HasBias: spec.hasBias, ActMode: spec.actMode,
		AddrRes: spec.resBDA,
	}
	outElem := uint64(4)
	if spec.outF16 {
		outElem = 2
	}
	if rc.prof != nil {
		partBytes := uint64(spec.sk) * uint64(spec.M) * uint64(spec.N) * 4
		resBytes := uint64(0)
		if spec.resBDA != 0 {
			resBytes = uint64(spec.M*spec.N) * outElem
		}
		rc.prof.SetDetail(fmt.Sprintf("reduce_sk%d[M=%d,N=%d]", spec.sk, spec.M, spec.N), 0, partBytes+uint64(spec.M*spec.N)*outElem+resBytes)
	}
	rc.beforeDispatch(spec.reads, spec.writes)
	switch {
	case spec.outF16:
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.reduceSplitKV4F16, unsafe.Pointer(&rpc), uint32(unsafe.Sizeof(rpc)), [3]uint32{(spec.M*(spec.N/4) + 255) / 256, 1, 1})
	case spec.N%4 == 0 && spec.partAddr%16 == 0 && spec.outBDA%16 == 0 && (spec.resBDA == 0 || spec.resBDA%16 == 0):
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.reduceSplitKV4, unsafe.Pointer(&rpc), uint32(unsafe.Sizeof(rpc)), [3]uint32{(spec.M*(spec.N/4) + 255) / 256, 1, 1})
	default:
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.reduceSplitK, unsafe.Pointer(&rpc), uint32(unsafe.Sizeof(rpc)), [3]uint32{(spec.M*spec.N + 255) / 256, 1, 1})
	}
}

func (rc *recordCtx) emitCoopF16(spec coopF16Spec) {
	rc.beforeDispatch(spec.reads, spec.writes)
	if !spec.outF16 && spec.M == 1 && spec.batch == 1 && spec.biasMode <= 1 && spec.addrRes == 0 {
		rpc := spirv.RowGEMVF16PC{
			AddrA: spec.addrA, AddrB: spec.addrB, AddrBias: spec.addrBias, AddrC: spec.addrC,
			N: spec.N, KPad: spec.kPad, NPad: spec.nPad, HasBias: spec.biasMode, ActMode: spec.actMode,
		}
		rc.ctx.CmdBindDispatch(rc.cb, rc.p.rowGemvF16, unsafe.Pointer(&rpc), uint32(unsafe.Sizeof(rpc)), [3]uint32{(spec.N + 255) / 256, 1, 1})
		return
	}
	pc := spirv.CoopGEMMF16PC{
		AddrA: spec.addrA, AddrB: spec.addrB, AddrBias: spec.addrBias, AddrC: spec.addrC,
		M: spec.M, N: spec.N, KPad: spec.kPad, NPad: spec.nPad,
		StrideA: spec.strideA16, StrideB: spec.strideB16, StrideC: spec.strideC,
		BiasMode: spec.biasMode, ActMode: spec.actMode, AddrRes: spec.addrRes,
	}
	pipe, grid := rc.selectCoopF16Pipeline(spec.M, spec.N, spec.kPad, spec.batch, spec.outF16)
	rc.ctx.CmdBindDispatch(rc.cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), grid)
}

func (rc *recordCtx) selectCoopF16Pipeline(m, n, kPad, batch uint32, outF16 bool) (*vk.ComputePipeline, [3]uint32) {
	pipe64, pipe128, pipe128x64, pipe64x128 := rc.p.gemmCoopF16_64, rc.p.gemmCoopF16_128, rc.p.gemmCoopF16_128x64, rc.p.gemmCoopF16_64x128
	if outF16 {
		pipe64, pipe128, pipe128x64, pipe64x128 = rc.p.gemmCoopF16_64_F16Epi, rc.p.gemmCoopF16_128_F16Epi, rc.p.gemmCoopF16_128x64_F16Epi, rc.p.gemmCoopF16_64x128_F16Epi
	}
	switch {
	case m >= 128 && n >= 128 && m%128 != 0 && m%64 == 0 && n%128 == 0 && ((n+127)/128)*((m+63)/64)*batch >= 64:
		return pipe64x128, [3]uint32{(n + 127) / 128, (m + 63) / 64, batch}
	case m >= 128 && n >= 64 && n%128 != 0 && n%64 == 0 && ((n+63)/64)*((m+127)/128)*batch >= 64:
		return pipe128x64, [3]uint32{(n + 63) / 64, (m + 127) / 128, batch}
	case m >= 128 && n >= 128 && ((n+127)/128)*((m+127)/128)*batch >= 64:
		if outF16 && kPad <= 256 {
			return pipe128x64, [3]uint32{(n + 63) / 64, (m + 127) / 128, batch}
		}
		return pipe128, [3]uint32{(n + 127) / 128, (m + 127) / 128, batch}
	case m >= 64 && n >= 128 && ((n+127)/128)*((m+63)/64)*batch >= 64:
		return pipe64x128, [3]uint32{(n + 127) / 128, (m + 63) / 64, batch}
	default:
		return pipe64, [3]uint32{(n + 63) / 64, (m + 63) / 64, batch}
	}
}

func (rc *recordCtx) emitFP32GEMM(spec fp32GEMMSpec) {
	rc.beforeDispatch(spec.reads, spec.writes)
	pc := spirv.BatchedGEMMPC{
		AddrA: spec.addrA, AddrB: spec.addrB, AddrBias: spec.addrBias, AddrC: spec.addrC,
		M: spec.M, N: spec.N, K: spec.K,
		StrideA: spec.strideA, StrideB: spec.strideB, StrideC: spec.strideC,
		BiasMode: spec.biasMode, ActMode: spec.actMode, AddrRes: spec.addrRes,
	}
	rc.ctx.CmdBindDispatch(rc.cb, rc.p.gemm, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(spec.N + 15) / 16, (spec.M + 15) / 16, spec.batch})
}

func (rc *recordCtx) recordNode(n *onnx.Node) error {
	outName := n.Outputs[0]
	outVI := rc.si.Values[outName]
	nc := &nodeCtx{
		n:       n,
		outName: outName,
		outVI:   outVI,
		outL:    rc.locOf(outName),
		outN:    uint32(numElems(outVI.Shape)),
		outR:    rc.tRange(outName),
		actMode: uint32(n.AttrInt(attrFusedAct, 0)),
	}
	return rc.dispatchOp(nc)
}

func (rc *recordCtx) dispatchOp(nc *nodeCtx) error {
	switch nc.n.OpType {
	case "Identity", "Reshape", "Cast":
		return nil
	case "Slice":
		rc.recordSlice(nc)
	case "Add", "Sub", "Mul", "Div", "Less":
		rc.recordBinary(nc)
	case "Where":
		rc.recordWhere(nc)
	case "Sigmoid", "SiLU", "GELU", "Exp", "Erf":
		rc.recordUnary(nc)
	case "BatchNormalization":
		rc.recordBatchNorm(nc)
	case "Concat":
		return rc.recordConcat(nc)
	case "Conv":
		return rc.recordConv(nc)
	case "ReduceMean":
		return rc.recordReduceMean(nc)
	case "Resize":
		rc.recordResize(nc)
	case "Pad":
		rc.recordPad(nc)
	case "MaxPool":
		rc.recordMaxPool(nc)
	case "LayerNormalization":
		rc.recordLayerNorm(nc)
	case "Softmax":
		rc.recordSoftmax(nc)
	case "Transpose":
		return rc.recordTranspose(nc)
	case "MatMul":
		rc.recordMatMul(nc)
	case "SwiGLUSplit":
		rc.recordSwiGLUSplit(nc)
	case "FlashDiffAttn":
		rc.recordFlashDiffAttn(nc)
	case "Mod":
		return rc.recordMod(nc)
	case "Gather":
		return rc.recordGather(nc)
	default:
		return fmt.Errorf("unsupported op %q in node %q", nc.n.OpType, nc.n.Name)
	}
	return nil
}
