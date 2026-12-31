package engine

import (
	"math"

	"github.com/sasasin/shahon/internal/onnx"
	"github.com/sasasin/shahon/internal/spirv"
)

const (
	attrFusedAct   = "shahon_act"
	attrFusedRes   = "shahon_res"
	attrFusedAdd   = "shahon_add"
	attrFusedMask  = "shahon_mask"
	attrDiffEps    = "shahon_eps"
	attrDiffHeads  = "shahon_heads"
	attrDiffLambda = "shahon_lambda"
)

// FusionStats summarizes how many operator fusions were applied to a graph.
type FusionStats struct {
	MatMulBias     int
	ConvSiLU       int
	BNSiLU         int
	MatMulSiLU     int
	ConvGELU       int
	BNGELU         int
	ConvSigmoid    int
	BNSigmoid      int
	StandaloneSiLU int
	StandaloneGELU int
	ConvRes        int
	MatMulRes      int
	LNAdd          int
	SoftmaxMask    int
	FoldedMulScale int
	FlashDiffAttn  int
	CSEAddConst    int
	RemovedNodes   int
}

func setNodeAct(n *onnx.Node, act uint32) {
	if n.Attrs == nil {
		n.Attrs = make(map[string]*onnx.Attribute, 1)
	}
	n.Attrs[attrFusedAct] = &onnx.Attribute{Name: attrFusedAct, Type: onnx.AttrInt, I: int64(act)}
}

func buildUseCounts(g *onnx.Graph) map[string]int {
	uses := make(map[string]int, len(g.Nodes)*2+len(g.Outputs))
	for _, n := range g.Nodes {
		for _, inp := range n.Inputs {
			if inp != "" {
				uses[inp]++
			}
		}
	}
	for _, out := range g.Outputs {
		if out.Name != "" {
			uses[out.Name]++
		}
	}
	return uses
}

func buildNodeIndex(g *onnx.Graph) (byOut map[string]int, consumers map[string][]int) {
	byOut = make(map[string]int, len(g.Nodes))
	consumers = make(map[string][]int, len(g.Nodes)*2)
	for i, n := range g.Nodes {
		if len(n.Outputs) == 1 && n.Outputs[0] != "" {
			byOut[n.Outputs[0]] = i
		}
		for _, inp := range n.Inputs {
			if inp != "" {
				consumers[inp] = append(consumers[inp], i)
			}
		}
	}
	return byOut, consumers
}

func compactNodes(g *onnx.Graph, removed []bool) int {
	nRemoved := 0
	kept := make([]*onnx.Node, 0, len(g.Nodes))
	for i, n := range g.Nodes {
		if removed[i] {
			nRemoved++
			continue
		}
		kept = append(kept, n)
	}
	g.Nodes = kept
	return nRemoved
}

func isConstScalarNear(si *onnx.ShapeInfo, name string, target, tol float64) bool {
	t, ok := si.Constants[name]
	if !ok || t.DataType != onnx.DTypeFloat || t.NumElements() != 1 {
		return false
	}
	fs, err := t.AsFloat32()
	if err != nil || len(fs) != 1 {
		return false
	}
	return math.Abs(float64(fs[0])-target) <= tol
}

func isLastAxisBias(si *onnx.ShapeInfo, biasName string, nDim int64) bool {
	t, ok := si.Constants[biasName]
	if !ok || t.DataType != onnx.DTypeFloat {
		return false
	}
	vi, ok := si.Values[biasName]
	if !ok || len(vi.Shape) == 0 || numElems(vi.Shape) != nDim {
		return false
	}
	for i := 0; i < len(vi.Shape)-1; i++ {
		if vi.Shape[i] != 1 {
			return false
		}
	}
	return vi.Shape[len(vi.Shape)-1] == nDim
}

func isCommutativePair(n *onnx.Node, a, b string) bool {
	if len(n.Inputs) != 2 {
		return false
	}
	return (n.Inputs[0] == a && n.Inputs[1] == b) || (n.Inputs[0] == b && n.Inputs[1] == a)
}

func otherInput(n *onnx.Node, x string) (string, bool) {
	if len(n.Inputs) != 2 {
		return "", false
	}
	if n.Inputs[0] == x {
		return n.Inputs[1], true
	}
	if n.Inputs[1] == x {
		return n.Inputs[0], true
	}
	return "", false
}

func sameShape2(si *onnx.ShapeInfo, a, b string, minRank int) ([]int64, bool) {
	aVI, okA := si.Values[a]
	bVI, okB := si.Values[b]
	if !okA || !okB || len(aVI.Shape) < minRank || len(aVI.Shape) != len(bVI.Shape) {
		return nil, false
	}
	for k := range aVI.Shape {
		if aVI.Shape[k] != bVI.Shape[k] {
			return nil, false
		}
	}
	return aVI.Shape, true
}

func fuseMatMulBias(g *onnx.Graph, si *onnx.ShapeInfo, stats *FusionStats) {
	uses := buildUseCounts(g)
	_, consumers := buildNodeIndex(g)
	removed := make([]bool, len(g.Nodes))
	for i, n := range g.Nodes {
		if removed[i] || n.OpType != "MatMul" || len(n.Inputs) != 2 || len(n.Outputs) != 1 || n.AttrInt(attrFusedAct, 0) != 0 {
			continue
		}
		mmOut := n.Outputs[0]
		if uses[mmOut] != 1 || len(consumers[mmOut]) != 1 {
			continue
		}
		addIdx := consumers[mmOut][0]
		if removed[addIdx] || addIdx <= i {
			continue
		}
		add := g.Nodes[addIdx]
		if add.OpType != "Add" || len(add.Inputs) != 2 || len(add.Outputs) != 1 {
			continue
		}
		biasName, ok := otherInput(add, mmOut)
		if !ok {
			continue
		}
		mmSh, okS := sameShape2(si, mmOut, add.Outputs[0], 2)
		if !okS || !isLastAxisBias(si, biasName, mmSh[len(mmSh)-1]) {
			continue
		}
		n.Inputs = append(n.Inputs, biasName)
		n.Outputs[0] = add.Outputs[0]
		removed[addIdx] = true
		stats.MatMulBias++
	}
	stats.RemovedNodes += compactNodes(g, removed)
}

func matchSiLUPair(g *onnx.Graph, uses map[string]int, pOut string, c0, c1 int) (sigIdx, mulIdx int, ok bool) {
	switch {
	case g.Nodes[c0].OpType == "Sigmoid" && g.Nodes[c1].OpType == "Mul":
		sigIdx, mulIdx = c0, c1
	case g.Nodes[c1].OpType == "Sigmoid" && g.Nodes[c0].OpType == "Mul":
		sigIdx, mulIdx = c1, c0
	default:
		return 0, 0, false
	}
	sig, mul := g.Nodes[sigIdx], g.Nodes[mulIdx]
	if len(sig.Inputs) != 1 || len(sig.Outputs) != 1 || len(mul.Inputs) != 2 || len(mul.Outputs) != 1 {
		return 0, 0, false
	}
	if uses[sig.Outputs[0]] != 1 || !isCommutativePair(mul, pOut, sig.Outputs[0]) {
		return 0, 0, false
	}
	return sigIdx, mulIdx, true
}

func fuseProducerSiLU(g *onnx.Graph, stats *FusionStats) {
	uses := buildUseCounts(g)
	_, consumers := buildNodeIndex(g)
	removed := make([]bool, len(g.Nodes))
	for i, n := range g.Nodes {
		if removed[i] || len(n.Outputs) != 1 || n.AttrInt(attrFusedAct, 0) != 0 {
			continue
		}
		if n.OpType != "Conv" && n.OpType != "BatchNormalization" && n.OpType != "MatMul" {
			continue
		}
		pOut := n.Outputs[0]
		if uses[pOut] != 2 || len(consumers[pOut]) != 2 {
			continue
		}
		c0, c1 := consumers[pOut][0], consumers[pOut][1]
		if removed[c0] || removed[c1] || c0 <= i || c1 <= i {
			continue
		}
		sigIdx, mulIdx, ok := matchSiLUPair(g, uses, pOut, c0, c1)
		if !ok {
			continue
		}
		setNodeAct(n, spirv.ActSiLU)
		n.Outputs[0] = g.Nodes[mulIdx].Outputs[0]
		removed[sigIdx], removed[mulIdx] = true, true
		switch n.OpType {
		case "Conv":
			stats.ConvSiLU++
		case "BatchNormalization":
			stats.BNSiLU++
		case "MatMul":
			stats.MatMulSiLU++
		}
	}
	stats.RemovedNodes += compactNodes(g, removed)
}

func (c *geluMatchCtx) matchProducer(pOut string, afterIdx int) ([5]int, bool) {
	for _, cIdx := range c.consumers[pOut] {
		if cIdx <= afterIdx {
			continue
		}
		if m, ok := c.matchAny(pOut, cIdx); ok {
			return m, true
		}
	}
	return [5]int{}, false
}

func fuseProducerGELU(g *onnx.Graph, si *onnx.ShapeInfo, stats *FusionStats) {
	uses := buildUseCounts(g)
	_, consumers := buildNodeIndex(g)
	removed := make([]bool, len(g.Nodes))
	mc := geluMatchCtx{g: g, si: si, uses: uses, consumers: consumers, removed: removed}
	for i, n := range g.Nodes {
		if removed[i] || len(n.Outputs) != 1 || n.AttrInt(attrFusedAct, 0) != 0 {
			continue
		}
		if n.OpType != "Conv" && n.OpType != "BatchNormalization" {
			continue
		}
		pOut := n.Outputs[0]
		if uses[pOut] != 2 || len(consumers[pOut]) != 2 {
			continue
		}
		matched, ok := mc.matchProducer(pOut, i)
		if !ok {
			continue
		}
		setNodeAct(n, spirv.ActGELU)
		n.Outputs[0] = g.Nodes[matched[4]].Outputs[0]
		for _, ri := range matched {
			removed[ri] = true
		}
		if n.OpType == "Conv" {
			stats.ConvGELU++
		} else {
			stats.BNGELU++
		}
	}
	stats.RemovedNodes += compactNodes(g, removed)
}

func fuseProducerSigmoid(g *onnx.Graph, stats *FusionStats) {
	uses := buildUseCounts(g)
	_, consumers := buildNodeIndex(g)
	removed := make([]bool, len(g.Nodes))
	for i, n := range g.Nodes {
		if removed[i] || len(n.Outputs) != 1 || n.AttrInt(attrFusedAct, 0) != 0 {
			continue
		}
		if n.OpType != "Conv" && n.OpType != "BatchNormalization" {
			continue
		}
		pOut := n.Outputs[0]
		if uses[pOut] != 1 || len(consumers[pOut]) != 1 {
			continue
		}
		sigIdx := consumers[pOut][0]
		if removed[sigIdx] || sigIdx <= i {
			continue
		}
		sig := g.Nodes[sigIdx]
		if sig.OpType != "Sigmoid" || len(sig.Inputs) != 1 || len(sig.Outputs) != 1 || sig.Inputs[0] != pOut {
			continue
		}
		setNodeAct(n, spirv.ActSigmoid)
		n.Outputs[0] = sig.Outputs[0]
		removed[sigIdx] = true
		if n.OpType == "Conv" {
			stats.ConvSigmoid++
		} else {
			stats.BNSigmoid++
		}
	}
	stats.RemovedNodes += compactNodes(g, removed)
}

func fuseStandaloneSiLU(g *onnx.Graph, stats *FusionStats) {
	uses := buildUseCounts(g)
	_, consumers := buildNodeIndex(g)
	removed := make([]bool, len(g.Nodes))
	for i, n := range g.Nodes {
		if removed[i] || n.OpType != "Sigmoid" || len(n.Inputs) != 1 || len(n.Outputs) != 1 {
			continue
		}
		sigOut := n.Outputs[0]
		if uses[sigOut] != 1 || len(consumers[sigOut]) != 1 {
			continue
		}
		mulIdx := consumers[sigOut][0]
		if removed[mulIdx] || mulIdx <= i {
			continue
		}
		mul := g.Nodes[mulIdx]
		if mul.OpType != "Mul" || len(mul.Inputs) != 2 || len(mul.Outputs) != 1 || !isCommutativePair(mul, n.Inputs[0], sigOut) {
			continue
		}
		mul.OpType = "SiLU"
		mul.Inputs = []string{n.Inputs[0]}
		removed[i] = true
		stats.StandaloneSiLU++
	}
	stats.RemovedNodes += compactNodes(g, removed)
}

func fuseStandaloneGELU(g *onnx.Graph, si *onnx.ShapeInfo, stats *FusionStats) {
	uses := buildUseCounts(g)
	_, consumers := buildNodeIndex(g)
	removed := make([]bool, len(g.Nodes))
	mc := geluMatchCtx{g: g, si: si, uses: uses, consumers: consumers, removed: removed}
	for i, n := range g.Nodes {
		if removed[i] || n.OpType != "Div" || len(n.Inputs) != 2 || len(n.Outputs) != 1 {
			continue
		}
		matched, ok := mc.matchAny(n.Inputs[0], i)
		if !ok {
			continue
		}
		m2 := g.Nodes[matched[4]]
		m2.OpType = "GELU"
		m2.Inputs = []string{n.Inputs[0]}
		for k := range 4 {
			removed[matched[k]] = true
		}
		stats.StandaloneGELU++
	}
	stats.RemovedNodes += compactNodes(g, removed)
}

func isValidConvResTarget(si *onnx.ShapeInfo, n *onnx.Node) bool {
	if n.OpType != "Conv" || len(n.Inputs) < 2 || len(n.Outputs) != 1 || n.AttrInt(attrFusedRes, 0) != 0 || n.AttrInt("group", 1) != 1 {
		return false
	}
	wVI, okW := si.Values[n.Inputs[1]]
	outVI, okO := si.Values[n.Outputs[0]]
	if !okW || !okO || len(wVI.Shape) != 4 || len(outVI.Shape) != 4 {
		return false
	}
	kH, kW := wVI.Shape[2], wVI.Shape[3]
	return kH == kW && (kH == 1 || kH == 3) && wVI.Shape[0] > 8 && outVI.Shape[2]*outVI.Shape[3] > 1
}

type resFuseCtx struct {
	g         *onnx.Graph
	si        *onnx.ShapeInfo
	byOut     map[string]int
	removed   []bool
	exactRank int
}

func (c *resFuseCtx) findSkip(i int, out string, addIdx int) (string, bool) {
	if c.removed[addIdx] || addIdx <= i {
		return "", false
	}
	add := c.g.Nodes[addIdx]
	if add.OpType != "Add" || len(add.Inputs) != 2 || len(add.Outputs) != 1 {
		return "", false
	}
	skip, ok := otherInput(add, out)
	if !ok || skip == out {
		return "", false
	}
	if _, isConst := c.si.Constants[skip]; isConst {
		return "", false
	}
	if pIdx, hasProd := c.byOut[skip]; hasProd && pIdx >= i {
		return "", false
	}
	if !sameShape3(c.si, out, skip, add.Outputs[0]) {
		return "", false
	}
	if c.exactRank > 0 && len(c.si.Values[out].Shape) != c.exactRank {
		return "", false
	}
	return skip, true
}

func fuseConvOrMatMulRes(g *onnx.Graph, si *onnx.ShapeInfo, opType string, exactRank int) (count, removedCount int) {
	uses := buildUseCounts(g)
	byOut, consumers := buildNodeIndex(g)
	c := resFuseCtx{g: g, si: si, byOut: byOut, removed: make([]bool, len(g.Nodes)), exactRank: exactRank}
	for i, n := range g.Nodes {
		if c.removed[i] || n.OpType != opType || len(n.Inputs) < 2 || len(n.Outputs) != 1 || n.AttrInt(attrFusedRes, 0) != 0 {
			continue
		}
		if opType == "Conv" && !isValidConvResTarget(si, n) {
			continue
		}
		out := n.Outputs[0]
		if uses[out] != 1 || len(consumers[out]) != 1 {
			continue
		}
		addIdx := consumers[out][0]
		skip, ok := c.findSkip(i, out, addIdx)
		if !ok {
			continue
		}
		if len(n.Inputs) < 3 {
			n.Inputs = append(n.Inputs, "")
		}
		n.Inputs = append(n.Inputs[:3], skip)
		setNodeIntAttr(n, attrFusedRes, 1)
		n.Outputs[0] = g.Nodes[addIdx].Outputs[0]
		c.removed[addIdx] = true
		count++
	}
	return count, compactNodes(g, c.removed)
}

// FuseGraph fuses MatMul+BiasAdd, producer+SiLU/GELU/Sigmoid, and standalone SiLU/GELU
// patterns in place while preserving si.Values for all surviving node outputs.
// Must be called after FoldBatchNorm, FoldConstants, and InferShapes, and before VRAM planning.
func FuseGraph(g *onnx.Graph, si *onnx.ShapeInfo) FusionStats {
	var stats FusionStats
	fuseMatMulBias(g, si, &stats)
	fuseProducerSiLU(g, &stats)
	fuseProducerGELU(g, si, &stats)
	fuseProducerSigmoid(g, &stats)
	fuseStandaloneSiLU(g, &stats)
	fuseStandaloneGELU(g, si, &stats)
	cr, rm1 := fuseConvOrMatMulRes(g, si, "Conv", 4)
	stats.ConvRes, stats.RemovedNodes = cr, stats.RemovedNodes+rm1
	fuseLNAdd(g, si, &stats)
	fuseSoftmaxMask(g, si, &stats)
	fuseMulScale(g, si, &stats)
	fuseFlashDiffAttn(g, si, &stats)
	fuseCSEAddConst(g, si, &stats)
	mr, rm2 := fuseConvOrMatMulRes(g, si, "MatMul", 0)
	stats.MatMulRes, stats.RemovedNodes = mr, stats.RemovedNodes+rm2
	if nFusedMM := fuseTransformerSiblingMatMuls(g, si); nFusedMM > 0 {
		stats.RemovedNodes += nFusedMM
	}
	if nFusedFFN := fuseTransformerSwiGLUFFN(g, si); nFusedFFN > 0 {
		stats.RemovedNodes += nFusedFFN
	}
	return stats
}
