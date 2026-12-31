package engine

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"unsafe"

	"github.com/sasasin/shahon/internal/onnx"
	"github.com/sasasin/shahon/internal/vk"
)

type ioBinding struct {
	name      string
	dtype     onnx.DataType
	shape     []int64
	byteSize  uint64
	stageOff  uint64
	actBuf    *vk.Buffer
	actOffset uint64
}

// TopK5Result holds zero-copy views of top-5 (index, probability) pairs per row.
type TopK5Result struct {
	Idx  []uint32
	Prob []float32
}

// DetectorCompactResult holds zero-copy views from compact GPU TextDetector execution.
type DetectorCompactResult struct {
	LineSep    []float32
	TotalPeaks uint32
	PeakIdx    []uint32
	PeakFeat   []float32
	PeakHM     []float32
}

type aliasInfo struct {
	root        string
	relOff      uint64
	batchStride uint64
}

type topKBinding struct {
	name    string
	rows    uint32
	d       uint32
	srcBuf  *vk.Buffer
	srcOff  uint64
	idxOff  uint64
	probOff uint64
}

type sessionPlan struct {
	g             *onnx.Graph
	si            *onnx.ShapeInfo
	wtLocs        map[string]tensorLoc
	wtF16Locs     map[string]tensorLoc
	wtFP8Locs     map[string]tensorLoc
	wtFP8ScaleLoc map[string]tensorLoc
	fusedInScale  map[string]string
	fusedMeanOut  map[string]string
	bnScaleLoc    map[string]tensorLoc
	bnBiasLoc     map[string]tensorLoc
	tensorF16     map[string]bool
	entries       map[string]*allocEntry
	aliases       map[string]aliasInfo
	outOrder      []string
	inStageSz     uint64
	outStageSz    uint64
}

func (pl *sessionPlan) resolveRoot(name string) (string, uint64) {
	rel, cur := uint64(0), name
	for {
		a, ok := pl.aliases[cur]
		if !ok {
			return cur, rel
		}
		rel += a.relOff
		cur = a.root
	}
}

// Session is a compiled, statically planned Vulkan ONNX model with a pre-recorded command buffer.
type Session struct {
	ctx          *vk.Context
	pipes        *Pipelines
	plan         *sessionPlan
	queueIdx     uint32
	ownsWeights  bool
	pool         *vk.CommandPool
	cb           *vk.CommandBuffer
	profCB       *vk.CommandBuffer
	recordBody   func(cb *vk.CommandBuffer, prof *GPUProfiler) error
	weightBuf    *vk.Buffer
	actBuf       *vk.Buffer
	scratchBuf   *vk.Buffer
	stageInBuf   *vk.Buffer
	stageOutBuf  *vk.Buffer
	stageInPtr   unsafe.Pointer
	stageOutPtr  unsafe.Pointer
	inputs       map[string]ioBinding
	outputs      map[string]ioBinding
	outOrder     []string
	topKOutNames []string
	topKBindings map[string]topKBinding
	topKDevBuf   *vk.Buffer
	topKStageBuf *vk.Buffer
	topKStagePtr unsafe.Pointer
	topKTotalSz  uint64
	topKCB       *vk.CommandBuffer
	topKProfCB   *vk.CommandBuffer

	detCompactMaxPeaks uint32
	detNumPix          uint32
	detMapPlane        uint32
	detFeatDim         uint32
	detRawBGRBytes     uint64
	detCutOffOff       uint64
	detLUTOff          uint64
	detInCopySz        uint64
	detHMBytes         uint64
	detHMStageOff      uint64
	detPeakStageOff    uint64
	detMetaOff         uint64
	detIdxOff          uint64
	detFeatOff         uint64
	detRegOff          uint64
	detPeakTotalSz     uint64
	detInDevBuf        *vk.Buffer
	detInStageBuf      *vk.Buffer
	detInStagePtr      unsafe.Pointer
	detPeakDevBuf      *vk.Buffer
	detOutStageBuf     *vk.Buffer
	detOutStagePtr     unsafe.Pointer
	detCompactCB       *vk.CommandBuffer
	detCompactProfCB   *vk.CommandBuffer

	WeightBytes   uint64
	ActBytes      uint64
	ScratchBytes  uint64
	NodeCount     int
	BatchSize     int
	PrecisionMode string
	useFP8Tr      bool
}

type tensorLoc struct {
	buf    *vk.Buffer
	offset uint64
	bda    uint64
	size   uint64
	root   string
	isWt   bool
}

type allocEntry struct {
	name     string
	size     uint64
	firstUse int
	lastUse  int
	offset   uint64
}

type f16WeightSpec struct {
	isConv3x3                    bool
	isWinograd                   bool
	isWinograd4                  bool
	rows, cols, rowsPad, colsPad int
	cout, cin, cinPad            int
}

type weightPacker struct {
	wtData []byte
	wtLocs map[string]tensorLoc
}

func (wp *weightPacker) appendRaw(name string, raw []byte) tensorLoc {
	off := alignUp(uint64(len(wp.wtData)), alignBytes)
	if off > uint64(len(wp.wtData)) {
		wp.wtData = append(wp.wtData, make([]byte, int(off)-len(wp.wtData))...)
	}
	wp.wtData = append(wp.wtData, raw...)
	loc := tensorLoc{offset: off, size: uint64(len(raw)), root: name, isWt: true}
	if name != "" {
		wp.wtLocs[name] = loc
	}
	return loc
}

func encodeF32Bytes(vals []float32) []byte {
	b := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(b[i*4:i*4+4], math.Float32bits(v))
	}
	return b
}

func encodeI64Bytes(vals []int64) []byte {
	b := make([]byte, len(vals)*8)
	for i, v := range vals {
		binary.LittleEndian.PutUint64(b[i*8:i*8+8], uint64(v))
	}
	return b
}

func encodeBoolU32Bytes(raw []byte) []byte {
	b := make([]byte, len(raw)*4)
	for i, v := range raw {
		if v != 0 {
			binary.LittleEndian.PutUint32(b[i*4:i*4+4], 1)
		}
	}
	return b
}

func isDWConv3x324Plus(n *onnx.Node, si *onnx.ShapeInfo) bool {
	if n.OpType != "Conv" || len(n.Inputs) < 2 {
		return false
	}
	pxVI, pwVI, poVI := si.Values[n.Inputs[0]], si.Values[n.Inputs[1]], si.Values[n.Outputs[0]]
	if n.AttrInt("group", 1) != pxVI.Shape[1] || pxVI.Shape[1] != pwVI.Shape[0] || pwVI.Shape[2] != 3 || pwVI.Shape[3] != 3 {
		return false
	}
	sH, pT := convStridePad0(n)
	return sH == 1 && pT == 1 && poVI.Shape[2] == pxVI.Shape[2] && poVI.Shape[3] == pxVI.Shape[3] &&
		pxVI.Shape[2] >= 24 && pxVI.Shape[3] >= 24 && pxVI.Shape[3]%2 == 0 && (poVI.Shape[2]*poVI.Shape[3])%8 == 0
}

func tryFuseSEChanMul(g *onnx.Graph, si *onnx.ShapeInfo, uses map[string]int, byOut map[string]int, n *onnx.Node) (mulIdx int, sName, xName string, ok bool) {
	if n.OpType != "Conv" || len(n.Outputs) != 1 || len(n.Inputs) < 2 {
		return 0, "", "", false
	}
	xVI, wVI, outVI := si.Values[n.Inputs[0]], si.Values[n.Inputs[1]], si.Values[n.Outputs[0]]
	if n.AttrInt("group", 1) != 1 || wVI.Shape[2] != 1 || wVI.Shape[3] != 1 {
		return 0, "", "", false
	}
	M, K, N := int(wVI.Shape[0]), int(xVI.Shape[1]), int(outVI.Shape[2]*outVI.Shape[3])
	if K%32 != 0 || N%8 != 0 || chooseConv1x1SplitK(uint32(M), uint32(N), uint32(K)) <= 1 {
		return 0, "", "", false
	}
	mulIdx, ok = byOut[n.Inputs[0]]
	if !ok || uses[n.Inputs[0]] != 1 {
		return 0, "", "", false
	}
	mn := g.Nodes[mulIdx]
	if mn.OpType != "Mul" || len(mn.Inputs) != 2 {
		return 0, "", "", false
	}
	_, _, swap, isCM := isChanMulShape(si.Values[mn.Inputs[0]].Shape, si.Values[mn.Inputs[1]].Shape)
	if !isCM {
		return 0, "", "", false
	}
	xName, sName = mn.Inputs[0], mn.Inputs[1]
	if swap {
		xName, sName = mn.Inputs[1], mn.Inputs[0]
	}
	pIdx, hasP := byOut[xName]
	if !hasP || !isDWConv3x324Plus(g.Nodes[pIdx], si) {
		return 0, "", "", false
	}
	return mulIdx, sName, xName, true
}

func fuseDynamicCoopOps(g *onnx.Graph, si *onnx.ShapeInfo) (fusedInScale, fusedMeanOut map[string]string) {
	fusedInScale, fusedMeanOut = make(map[string]string), make(map[string]string)
	uses := buildUseCounts(g)
	byOut, _ := buildNodeIndex(g)
	removed := make([]bool, len(g.Nodes))
	for _, n := range g.Nodes {
		if mulIdx, sName, xName, ok := tryFuseSEChanMul(g, si, uses, byOut, n); ok {
			n.Inputs[0], fusedInScale[n.Outputs[0]], removed[mulIdx] = xName, sName, true
		}
	}
	for i, n := range g.Nodes {
		if removed[i] || n.OpType != "ReduceMean" || len(n.Outputs) != 1 || len(n.Inputs) < 1 {
			continue
		}
		inName := n.Inputs[0]
		inVI := si.Values[inName]
		if len(inVI.Shape) != 4 || inVI.Shape[2] != 24 || inVI.Shape[3] != 24 {
			continue
		}
		dwIdx, ok := byOut[inName]
		if !ok || removed[dwIdx] {
			continue
		}
		dn := g.Nodes[dwIdx]
		if _, already := fusedMeanOut[inName]; already || dn.OpType != "Conv" || len(dn.Outputs) != 1 || len(dn.Inputs) < 2 {
			continue
		}
		xVI, wVI := si.Values[dn.Inputs[0]], si.Values[dn.Inputs[1]]
		sH, pT := convStridePad0(dn)
		if dn.AttrInt("group", 1) == xVI.Shape[1] && xVI.Shape[1] == wVI.Shape[0] && wVI.Shape[2] == 3 && wVI.Shape[3] == 3 && sH == 1 && pT == 1 && xVI.Shape[2] == 24 && xVI.Shape[3] == 24 {
			fusedMeanOut[inName], removed[i] = n.Outputs[0], true
		}
	}
	compactNodes(g, removed)
	return fusedInScale, fusedMeanOut
}

func markConvNonWeightInputsFP32(n *onnx.Node, usedFP32 map[string]bool) {
	usedFP32[n.Inputs[0]] = true
	if len(n.Inputs) >= 3 && n.Inputs[2] != "" {
		usedFP32[n.Inputs[2]] = true
	}
	if len(n.Inputs) >= 4 && n.Inputs[3] != "" {
		usedFP32[n.Inputs[3]] = true
	}
}

func collectWeightSpecs(g *onnx.Graph, si *onnx.ShapeInfo, fusedInScale map[string]string, useCoopF16, fp8Tr bool) (f16Specs, fp8Specs map[string]f16WeightSpec, usedFP32 map[string]bool) {
	f16Specs, fp8Specs = make(map[string]f16WeightSpec), make(map[string]f16WeightSpec)
	usedFP32 = make(map[string]bool, len(g.Nodes)*2)
	for _, n := range g.Nodes {
		if useCoopF16 && n.OpType == "Conv" && recordConvWeightSpec(n, si, fusedInScale, f16Specs, usedFP32) {
			continue
		}
		if useCoopF16 && n.OpType == "MatMul" && recordMatMulWeightSpec(n, si, fp8Tr, f16Specs, fp8Specs, usedFP32) {
			continue
		}
		for _, inp := range n.Inputs {
			if inp != "" {
				usedFP32[inp] = true
			}
		}
	}
	for _, out := range g.Outputs {
		usedFP32[out.Name] = true
	}
	return f16Specs, fp8Specs, usedFP32
}

func recordConvWeightSpec(n *onnx.Node, si *onnx.ShapeInfo, fusedInScale map[string]string, f16Specs map[string]f16WeightSpec, usedFP32 map[string]bool) bool {
	xVI, wVI, outVI := si.Values[n.Inputs[0]], si.Values[n.Inputs[1]], si.Values[n.Outputs[0]]
	group, oHW, kH, kW := n.AttrInt("group", 1), int(outVI.Shape[2]*outVI.Shape[3]), wVI.Shape[2], wVI.Shape[3]
	if group != 1 {
		return false
	}
	M, K := int(wVI.Shape[0]), int(xVI.Shape[1])
	switch {
	case oHW == 1 && kH == 1 && kW == 1 && K%8 == 0:
		markConvNonWeightInputsFP32(n, usedFP32)
		f16Specs[n.Inputs[1]] = f16WeightSpec{rows: M, cols: K, rowsPad: M, colsPad: K}
		return true
	case oHW > 1 && kH == 1 && kW == 1:
		markConvNonWeightInputsFP32(n, usedFP32)
		if skName, ok := fusedInScale[n.Outputs[0]]; ok {
			usedFP32[skName] = true
		}
		f16Specs[n.Inputs[1]] = f16WeightSpec{rows: M, cols: K, rowsPad: M, colsPad: alignUpInt(K, 32)}
		return true
	case oHW > 1 && kH == 3 && kW == 3:
		markConvNonWeightInputsFP32(n, usedFP32)
		isWino := isWinogradF2x2Eligible(n, xVI, wVI, outVI)
		isWino4 := isWinogradF4x4Eligible(n, xVI, wVI, outVI)
		f16Specs[n.Inputs[1]] = f16WeightSpec{isConv3x3: !isWino, isWinograd: isWino && !isWino4, isWinograd4: isWino4, cout: M, cin: K, cinPad: alignUpInt(K, 32)}
		return true
	}
	return false
}

func recordMatMulWeightSpec(n *onnx.Node, si *onnx.ShapeInfo, fp8Tr bool, f16Specs, fp8Specs map[string]f16WeightSpec, usedFP32 map[string]bool) bool {
	bName := n.Inputs[1]
	if _, isConst := si.Constants[bName]; !isConst {
		return false
	}
	bVI := si.Values[bName]
	if len(bVI.Shape) != 2 {
		return false
	}
	markConvNonWeightInputsFP32(n, usedFP32)
	K, N := int(bVI.Shape[0]), int(bVI.Shape[1])
	if fp8TrMatMulEligible(fp8Tr, K, N) {
		fp8Specs[bName] = f16WeightSpec{rows: K, cols: N, rowsPad: alignUpInt(K, 64), colsPad: alignUpInt(N, 16)}
		return true
	}
	f16Specs[bName] = f16WeightSpec{rows: K, cols: N, rowsPad: alignUpInt(K, 32), colsPad: alignUpInt(N, 8)}
	return true
}

func packF16Weight(spec f16WeightSpec, fs []float32) []byte {
	switch {
	case spec.isWinograd4:
		return packConv3x3WinogradF4x4F16(fs, spec.cout, spec.cin, spec.cinPad)
	case spec.isWinograd:
		return packConv3x3WinogradF16(fs, spec.cout, spec.cin, spec.cinPad)
	case spec.isConv3x3:
		return packConv3x3WeightF16(fs, spec.cout, spec.cin, spec.cinPad)
	default:
		return packMatrixF16(fs, spec.rows, spec.cols, spec.rowsPad, spec.colsPad)
	}
}

type packedWeights struct {
	data          []byte
	wtLocs        map[string]tensorLoc
	wtF16Locs     map[string]tensorLoc
	wtFP8Locs     map[string]tensorLoc
	wtFP8ScaleLoc map[string]tensorLoc
	bnScaleLoc    map[string]tensorLoc
	bnBiasLoc     map[string]tensorLoc
}

func packInitializersAndBN(g *onnx.Graph, si *onnx.ShapeInfo, fusedInScale map[string]string, useCoopF16, fp8Tr bool) (packedWeights, error) {
	f16Specs, fp8Specs, usedFP32 := collectWeightSpecs(g, si, fusedInScale, useCoopF16, fp8Tr)
	wp := weightPacker{wtLocs: make(map[string]tensorLoc, len(g.Initializers)+64)}
	pw := packedWeights{
		wtLocs:        wp.wtLocs,
		wtF16Locs:     make(map[string]tensorLoc, len(f16Specs)),
		wtFP8Locs:     make(map[string]tensorLoc, len(fp8Specs)),
		wtFP8ScaleLoc: make(map[string]tensorLoc, len(fp8Specs)),
		bnScaleLoc:    make(map[string]tensorLoc),
		bnBiasLoc:     make(map[string]tensorLoc),
	}
	for _, init := range g.Initializers {
		if err := packOneInitializer(&wp, &pw, init, f16Specs, fp8Specs, usedFP32); err != nil {
			return packedWeights{}, err
		}
	}
	if err := precomputeBNParams(&wp, &pw, g, si); err != nil {
		return packedWeights{}, err
	}
	if len(wp.wtData) == 0 {
		wp.wtData = make([]byte, alignBytes)
	}
	pw.data = wp.wtData
	return pw, nil
}

func packOneInitializer(wp *weightPacker, pw *packedWeights, init *onnx.Tensor, f16Specs, fp8Specs map[string]f16WeightSpec, usedFP32 map[string]bool) error {
	spec, wantF16 := f16Specs[init.Name]
	spec8, wantF8 := fp8Specs[init.Name]
	wantF32 := usedFP32[init.Name]
	if !wantF16 && !wantF8 && !wantF32 {
		return nil
	}
	switch init.DataType {
	case onnx.DTypeFloat:
		fs, err := init.AsFloat32()
		if err != nil {
			return err
		}
		if wantF8 {
			raw8, scales := packMatrixFP8PerCol(fs, spec8.rows, spec8.cols, spec8.rowsPad, spec8.colsPad)
			pw.wtFP8Locs[init.Name] = wp.appendRaw("", raw8)
			pw.wtFP8Locs[init.Name] = tensorLoc{offset: pw.wtFP8Locs[init.Name].offset, size: uint64(len(raw8)), root: init.Name, isWt: true}
			scLoc := wp.appendRaw("", encodeFloat32Slice(scales))
			pw.wtFP8ScaleLoc[init.Name] = tensorLoc{offset: scLoc.offset, size: scLoc.size, root: init.Name, isWt: true}
		}
		if wantF16 {
			raw16 := packF16Weight(spec, fs)
			loc16 := wp.appendRaw("", raw16)
			pw.wtF16Locs[init.Name] = tensorLoc{offset: loc16.offset, size: uint64(len(raw16)), root: init.Name, isWt: true}
		}
		if wantF32 {
			wp.appendRaw(init.Name, encodeF32Bytes(fs))
		}
	case onnx.DTypeInt64:
		is, err := init.AsInt64()
		if err != nil {
			return err
		}
		wp.appendRaw(init.Name, encodeI64Bytes(is))
	case onnx.DTypeBool:
		if len(init.RawData) > 0 {
			wp.appendRaw(init.Name, encodeBoolU32Bytes(init.RawData))
			return nil
		}
		is, err := init.AsInt64()
		if err != nil {
			return err
		}
		u := make([]byte, len(is)*4)
		for i, v := range is {
			if v != 0 {
				binary.LittleEndian.PutUint32(u[i*4:i*4+4], 1)
			}
		}
		wp.appendRaw(init.Name, u)
	default:
		wp.appendRaw(init.Name, init.RawData)
	}
	return nil
}

func precomputeBNParams(wp *weightPacker, pw *packedWeights, g *onnx.Graph, si *onnx.ShapeInfo) error {
	for _, n := range g.Nodes {
		if n.OpType != "BatchNormalization" {
			continue
		}
		scale, err := si.Constants[n.Inputs[1]].AsFloat32()
		if err != nil {
			return err
		}
		bias, err := si.Constants[n.Inputs[2]].AsFloat32()
		if err != nil {
			return err
		}
		mean, err := si.Constants[n.Inputs[3]].AsFloat32()
		if err != nil {
			return err
		}
		variance, err := si.Constants[n.Inputs[4]].AsFloat32()
		if err != nil {
			return err
		}
		eps := float64(n.AttrFloat("epsilon", 1e-5))
		sEff, bEff := make([]float32, len(scale)), make([]float32, len(scale))
		for c := range scale {
			f := float64(scale[c]) / math.Sqrt(float64(variance[c])+eps)
			sEff[c], bEff[c] = float32(f), float32(float64(bias[c])-float64(mean[c])*f)
		}
		pw.bnScaleLoc[n.Outputs[0]] = wp.appendRaw("", encodeF32Bytes(sEff))
		pw.bnBiasLoc[n.Outputs[0]] = wp.appendRaw("", encodeF32Bytes(bEff))
	}
	return nil
}

func (s *Session) uploadWeights(wtData []byte) error {
	var err error
	s.weightBuf, err = s.ctx.CreateBuffer(s.WeightBytes, vk.BufUsageTransferDst|vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		return fmt.Errorf("create weightBuf: %w", err)
	}
	if s.pool, err = s.ctx.CreateCommandPool(); err != nil {
		return err
	}
	wtStage, err := s.ctx.CreateBuffer(s.WeightBytes, vk.BufUsageTransferSrc, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		return fmt.Errorf("create weight staging: %w", err)
	}
	defer s.ctx.DestroyBuffer(wtStage)
	ptr, err := s.ctx.MapBuffer(wtStage)
	if err != nil {
		return err
	}
	copy(unsafe.Slice((*byte)(ptr), len(wtData)), wtData)
	upCB, err := s.ctx.AllocCommandBuffer(s.pool)
	if err != nil {
		return err
	}
	if err := s.ctx.BeginCmd(upCB, vk.CmdUsageOneTime); err != nil {
		return err
	}
	s.ctx.CmdCopyBuffer(upCB, wtStage, 0, s.weightBuf, 0, uint64(len(wtData)))
	s.ctx.CmdBarrierAll(upCB)
	if err := s.ctx.EndCmd(upCB); err != nil {
		return err
	}
	if err := s.ctx.SubmitAndWait(0, upCB); err != nil {
		return fmt.Errorf("upload weights: %w", err)
	}
	return nil
}

// LoadSession parses an ONNX model, folds BatchNorm and constants, plans VRAM buffers,
// uploads weights, and pre-records a single reusable Vulkan command buffer.
func LoadSession(ctx *vk.Context, pipes *Pipelines, modelPath string) (*Session, error) {
	return LoadSessionWithBatch(ctx, pipes, modelPath, 1)
}

// LoadSessionWithBatch is like LoadSession but rewrites leading batch-1 dimensions to batch (>1).
func LoadSessionWithBatch(ctx *vk.Context, pipes *Pipelines, modelPath string, batch int64) (*Session, error) {
	return LoadSessionWithBatchOnQueue(ctx, pipes, modelPath, batch, 0)
}

// LoadSessionWithBatchOnQueue is like LoadSessionWithBatch and binds execution resources to queueIdx.
func LoadSessionWithBatchOnQueue(ctx *vk.Context, pipes *Pipelines, modelPath string, batch int64, queueIdx uint32) (*Session, error) {
	m, err := onnx.LoadFile(modelPath)
	if err != nil {
		return nil, fmt.Errorf("load %s: %w", modelPath, err)
	}
	if _, err := onnx.FoldBatchNorm(&m.Graph); err != nil {
		return nil, fmt.Errorf("fold bn %s: %w", modelPath, err)
	}
	if _, err := onnx.FoldConstants(&m.Graph); err != nil {
		return nil, fmt.Errorf("fold const %s: %w", modelPath, err)
	}
	if batch > 1 {
		if err := onnx.SetBatchSize(&m.Graph, batch); err != nil {
			return nil, fmt.Errorf("set batch %d %s: %w", batch, modelPath, err)
		}
	}
	si, err := onnx.InferShapes(&m.Graph)
	if err != nil {
		return nil, fmt.Errorf("infer shapes %s: %w", modelPath, err)
	}
	FuseGraph(&m.Graph, si)
	precMode, err := ResolvePrecisionMode(ctx)
	if err != nil {
		return nil, err
	}
	effBatch := max(1, int(batch))
	g := &m.Graph
	useCoopF16 := (precMode == PrecisionFP16Coop || precMode == PrecisionFP8Coop) && pipes.hasCoopF16
	fp8Tr := pipes.hasCoopFP8 && useFP8Transformer(ctx, precMode)
	var fusedInScale, fusedMeanOut map[string]string
	if useCoopF16 {
		fusedInScale, fusedMeanOut = fuseDynamicCoopOps(g, si)
	}
	pw, err := packInitializersAndBN(g, si, fusedInScale, useCoopF16, fp8Tr)
	if err != nil {
		return nil, err
	}
	actBytes, scratchBytes, tensorF16, entries, aliases, err := planActivations(g, si, pw, fusedInScale, fusedMeanOut, useCoopF16)
	if err != nil {
		return nil, err
	}
	s := &Session{
		ctx: ctx, pipes: pipes, ownsWeights: true,
		inputs: make(map[string]ioBinding, len(g.Inputs)), outputs: make(map[string]ioBinding, len(g.Outputs)),
		WeightBytes: alignUp(uint64(len(pw.data)), alignBytes), ActBytes: actBytes, ScratchBytes: scratchBytes,
		NodeCount: len(g.Nodes), BatchSize: effBatch, PrecisionMode: precMode, useFP8Tr: fp8Tr,
	}
	if err := s.uploadWeights(pw.data); err != nil {
		s.Close()
		return nil, err
	}
	s.plan = &sessionPlan{
		g: g, si: si, wtLocs: pw.wtLocs, wtF16Locs: pw.wtF16Locs, wtFP8Locs: pw.wtFP8Locs, wtFP8ScaleLoc: pw.wtFP8ScaleLoc,
		fusedInScale: fusedInScale, fusedMeanOut: fusedMeanOut, bnScaleLoc: pw.bnScaleLoc, bnBiasLoc: pw.bnBiasLoc,
		tensorF16: tensorF16, entries: entries, aliases: aliases,
	}
	if err := s.initExecutionResources(queueIdx); err != nil {
		s.Close()
		return nil, err
	}
	return s, nil
}

// QueueIdx returns the Vulkan hardware queue index bound to this session.
func (s *Session) QueueIdx() uint32 {
	if s == nil {
		return 0
	}
	return s.queueIdx
}

func (s *Session) initIOStaging() error {
	pl := s.plan
	g, si := pl.g, pl.si
	inStageSize := uint64(0)
	for _, inp := range g.Inputs {
		vi := si.Values[inp.Name]
		sz := uint64(numElems(vi.Shape) * dtypeBytes(vi.DataType))
		off := alignUp(inStageSize, alignBytes)
		root, rel := pl.resolveRoot(inp.Name)
		s.inputs[inp.Name] = ioBinding{name: inp.Name, dtype: vi.DataType, shape: slices.Clone(vi.Shape), byteSize: sz, stageOff: off, actBuf: s.actBuf, actOffset: pl.entries[root].offset + rel}
		inStageSize = off + sz
	}
	if inStageSize == 0 {
		inStageSize = alignBytes
	}
	var err error
	if s.stageInBuf, err = s.ctx.CreateBuffer(alignUp(inStageSize, alignBytes), vk.BufUsageTransferSrc, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0); err != nil {
		return err
	}
	if s.stageInPtr, err = s.ctx.MapBuffer(s.stageInBuf); err != nil {
		return err
	}
	outStageSize := uint64(0)
	for _, out := range g.Outputs {
		vi := si.Values[out.Name]
		sz := uint64(numElems(vi.Shape) * dtypeBytes(vi.DataType))
		off := alignUp(outStageSize, alignBytes)
		root, rel := pl.resolveRoot(out.Name)
		actB, actOff := s.actBuf, uint64(0)
		if wl, isW := pl.wtLocs[root]; isW {
			actB, actOff = s.weightBuf, wl.offset+rel
		} else {
			actOff = pl.entries[root].offset + rel
		}
		s.outputs[out.Name] = ioBinding{name: out.Name, dtype: vi.DataType, shape: slices.Clone(vi.Shape), byteSize: sz, stageOff: off, actBuf: actB, actOffset: actOff}
		s.outOrder = append(s.outOrder, out.Name)
		outStageSize = off + sz
	}
	if outStageSize == 0 {
		outStageSize = alignBytes
	}
	pl.inStageSz, pl.outStageSz, pl.outOrder = inStageSize, outStageSize, slices.Clone(s.outOrder)
	if s.stageOutBuf, err = allocHostCachedStage(s.ctx, alignUp(outStageSize, alignBytes)); err != nil {
		return err
	}
	s.stageOutPtr, err = s.ctx.MapBuffer(s.stageOutBuf)
	return err
}

func (s *Session) initExecutionResources(queueIdx uint32) error {
	ctx, pl := s.ctx, s.plan
	g, si := pl.g, pl.si
	s.queueIdx = queueIdx
	s.inputs = make(map[string]ioBinding, len(g.Inputs))
	s.outputs = make(map[string]ioBinding, len(g.Outputs))
	s.outOrder = s.outOrder[:0]
	var err error
	if s.actBuf, err = ctx.CreateBuffer(s.ActBytes, vk.BufUsageTransferSrc|vk.BufUsageTransferDst|vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0); err != nil {
		return fmt.Errorf("create actBuf: %w", err)
	}
	if s.ScratchBytes > 0 {
		if s.scratchBuf, err = ctx.CreateBuffer(s.ScratchBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0); err != nil {
			return fmt.Errorf("create scratchBuf: %w", err)
		}
	}
	if s.pool == nil {
		if s.pool, err = ctx.CreateCommandPool(); err != nil {
			return err
		}
	}
	if err := s.initIOStaging(); err != nil {
		return err
	}
	locOf := func(name string) tensorLoc {
		if wl, ok := pl.wtLocs[name]; ok {
			return tensorLoc{buf: s.weightBuf, offset: wl.offset, bda: s.weightBuf.BDA + wl.offset, size: wl.size, isWt: true}
		}
		root, rel := pl.resolveRoot(name)
		if wl, ok := pl.wtLocs[root]; ok {
			return tensorLoc{buf: s.weightBuf, offset: wl.offset + rel, bda: s.weightBuf.BDA + wl.offset + rel, size: wl.size - rel, isWt: true}
		}
		e := pl.entries[root]
		return tensorLoc{buf: s.actBuf, offset: e.offset + rel, bda: s.actBuf.BDA + e.offset + rel, size: e.size - rel}
	}
	if s.cb, err = ctx.AllocCommandBuffer(s.pool); err != nil {
		return err
	}
	if err := ctx.BeginCmd(s.cb, vk.CmdUsageSimultaneous); err != nil {
		return err
	}
	for _, inp := range g.Inputs {
		b := s.inputs[inp.Name]
		ctx.CmdCopyBuffer(s.cb, s.stageInBuf, b.stageOff, b.actBuf, b.actOffset, b.byteSize)
	}
	ctx.CmdBarrierAll(s.cb)
	s.recordBody = func(cb *vk.CommandBuffer, prof *GPUProfiler) error {
		return s.recordNodes(recordSpec{
			cb: cb, prof: prof, g: g, si: si, locOf: locOf,
			wtF16Locs: pl.wtF16Locs, bnScaleLoc: pl.bnScaleLoc, bnBiasLoc: pl.bnBiasLoc,
		})
	}
	if err := s.recordBody(s.cb, nil); err != nil {
		return err
	}
	ctx.CmdBarrierAll(s.cb)
	for _, outName := range s.outOrder {
		b := s.outputs[outName]
		ctx.CmdCopyBuffer(s.cb, b.actBuf, b.actOffset, s.stageOutBuf, b.stageOff, b.byteSize)
	}
	ctx.CmdBarrierAll(s.cb)
	return ctx.EndCmd(s.cb)
}

func allocHostCachedStage(ctx *vk.Context, size uint64) (*vk.Buffer, error) {
	buf, err := ctx.CreateBuffer(size, vk.BufUsageTransferDst, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, vk.MemPropDeviceLocal)
	if err == nil {
		return buf, nil
	}
	buf, err = ctx.CreateBuffer(size, vk.BufUsageTransferDst, vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err == nil {
		return buf, nil
	}
	return ctx.CreateBuffer(size, vk.BufUsageTransferDst, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
}

// Clone creates an independent execution session sharing the parent's read-only weights,
// compiled pipelines, and graph plan, bound to queueIdx.
func (s *Session) Clone(queueIdx uint32) (*Session, error) {
	cl := &Session{
		ctx: s.ctx, pipes: s.pipes, plan: s.plan, ownsWeights: false, weightBuf: s.weightBuf,
		WeightBytes: s.WeightBytes, ActBytes: s.ActBytes, ScratchBytes: s.ScratchBytes,
		NodeCount: s.NodeCount, BatchSize: s.BatchSize, PrecisionMode: s.PrecisionMode, useFP8Tr: s.useFP8Tr,
	}
	if err := cl.initExecutionResources(queueIdx); err != nil {
		cl.Close()
		return nil, err
	}
	if len(s.topKOutNames) > 0 {
		if err := cl.EnableTopK5(s.topKOutNames); err != nil {
			cl.Close()
			return nil, err
		}
	}
	if s.detCompactMaxPeaks > 0 {
		if err := cl.EnableDetectorCompact(s.detCompactMaxPeaks); err != nil {
			cl.Close()
			return nil, err
		}
	}
	return cl, nil
}

// Close releases all Vulkan buffers and command pools owned by the session.
func (s *Session) Close() {
	if s == nil {
		return
	}
	if s.ctx != nil {
		if s.ownsWeights {
			_ = s.ctx.DeviceWaitIdle()
		} else {
			_ = s.ctx.QueueWaitIdle(s.queueIdx)
		}
		s.ctx.DestroyBuffer(s.detOutStageBuf)
		s.ctx.DestroyBuffer(s.detPeakDevBuf)
		s.ctx.DestroyBuffer(s.detInStageBuf)
		s.ctx.DestroyBuffer(s.detInDevBuf)
		s.ctx.DestroyBuffer(s.topKStageBuf)
		s.ctx.DestroyBuffer(s.topKDevBuf)
		s.ctx.DestroyBuffer(s.stageOutBuf)
		s.ctx.DestroyBuffer(s.stageInBuf)
		s.ctx.DestroyBuffer(s.scratchBuf)
		s.ctx.DestroyBuffer(s.actBuf)
		if s.ownsWeights {
			s.ctx.DestroyBuffer(s.weightBuf)
		}
		s.ctx.DestroyCommandPool(s.pool)
	}
	s.detOutStageBuf, s.detPeakDevBuf, s.detInStageBuf, s.detInDevBuf = nil, nil, nil, nil
	s.topKStageBuf, s.topKDevBuf, s.stageOutBuf, s.stageInBuf = nil, nil, nil, nil
	s.scratchBuf, s.actBuf, s.weightBuf, s.pool = nil, nil, nil, nil
}
