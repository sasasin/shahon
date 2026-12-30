package engine

import (
	"encoding/binary"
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
	n.Attrs[attrFusedAct] = &onnx.Attribute{
		Name: attrFusedAct,
		Type: onnx.AttrInt,
		I:    int64(act),
	}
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
	if !ok || len(vi.Shape) == 0 {
		return false
	}
	if numElems(vi.Shape) != nDim {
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

// matchGELUChain checks whether x feeds a 5-node erf GELU pattern:
//
//	d = Div(x, sqrt2) -> e = Erf(d) -> a = Add(e, 1) -> two Muls combining (x, a, 0.5).
//
// It returns the node indices [d, e, a, m1, m2] and true if matched.
func matchGELUChain(
	g *onnx.Graph,
	si *onnx.ShapeInfo,
	uses map[string]int,
	consumers map[string][]int,
	x string,
	dIdx int,
	removed []bool,
) (idx [5]int, ok bool) {
	d := g.Nodes[dIdx]
	if removed[dIdx] || d.OpType != "Div" || len(d.Inputs) != 2 || len(d.Outputs) != 1 {
		return idx, false
	}
	if d.Inputs[0] != x || !isConstScalarNear(si, d.Inputs[1], math.Sqrt2, 1e-4) {
		return idx, false
	}
	dOut := d.Outputs[0]
	if uses[dOut] != 1 || len(consumers[dOut]) != 1 {
		return idx, false
	}

	eIdx := consumers[dOut][0]
	e := g.Nodes[eIdx]
	if removed[eIdx] || e.OpType != "Erf" || len(e.Inputs) != 1 || len(e.Outputs) != 1 || e.Inputs[0] != dOut {
		return idx, false
	}
	eOut := e.Outputs[0]
	if uses[eOut] != 1 || len(consumers[eOut]) != 1 {
		return idx, false
	}

	aIdx := consumers[eOut][0]
	a := g.Nodes[aIdx]
	if removed[aIdx] || a.OpType != "Add" || len(a.Inputs) != 2 || len(a.Outputs) != 1 {
		return idx, false
	}
	cOne, okOne := otherInput(a, eOut)
	if !okOne || !isConstScalarNear(si, cOne, 1.0, 1e-5) {
		return idx, false
	}
	aOut := a.Outputs[0]
	if uses[aOut] != 1 || len(consumers[aOut]) != 1 {
		return idx, false
	}

	m1Idx := consumers[aOut][0]
	m1 := g.Nodes[m1Idx]
	if removed[m1Idx] || m1.OpType != "Mul" || len(m1.Inputs) != 2 || len(m1.Outputs) != 1 {
		return idx, false
	}

	// Case 1: m1 = Mul(x, aOut) -> m2 = Mul(m1Out, 0.5)
	if isCommutativePair(m1, x, aOut) {
		m1Out := m1.Outputs[0]
		if uses[m1Out] != 1 || len(consumers[m1Out]) != 1 {
			return idx, false
		}
		m2Idx := consumers[m1Out][0]
		m2 := g.Nodes[m2Idx]
		if removed[m2Idx] || m2.OpType != "Mul" || len(m2.Inputs) != 2 || len(m2.Outputs) != 1 {
			return idx, false
		}
		cHalf, okH := otherInput(m2, m1Out)
		if !okH || !isConstScalarNear(si, cHalf, 0.5, 1e-5) {
			return idx, false
		}
		return [5]int{dIdx, eIdx, aIdx, m1Idx, m2Idx}, true
	}

	// Case 2: m1 = Mul(aOut, 0.5) -> m2 = Mul(x, m1Out)
	if cHalf, okH := otherInput(m1, aOut); okH && isConstScalarNear(si, cHalf, 0.5, 1e-5) {
		m1Out := m1.Outputs[0]
		if uses[m1Out] != 1 || len(consumers[m1Out]) != 1 {
			return idx, false
		}
		m2Idx := consumers[m1Out][0]
		m2 := g.Nodes[m2Idx]
		if removed[m2Idx] || m2.OpType != "Mul" || len(m2.Inputs) != 2 || len(m2.Outputs) != 1 {
			return idx, false
		}
		if !isCommutativePair(m2, x, m1Out) {
			return idx, false
		}
		return [5]int{dIdx, eIdx, aIdx, m1Idx, m2Idx}, true
	}

	return idx, false
}

// matchGELUChainAlt checks Case 3: m1 = Mul(x, 0.5) -> m2 = Mul(m1Out, aOut).
func matchGELUChainAlt(
	g *onnx.Graph,
	si *onnx.ShapeInfo,
	uses map[string]int,
	consumers map[string][]int,
	x string,
	dIdx int,
	removed []bool,
) (idx [5]int, ok bool) {
	d := g.Nodes[dIdx]
	if removed[dIdx] || d.OpType != "Div" || len(d.Inputs) != 2 || len(d.Outputs) != 1 {
		return idx, false
	}
	if d.Inputs[0] != x || !isConstScalarNear(si, d.Inputs[1], math.Sqrt2, 1e-4) {
		return idx, false
	}
	dOut := d.Outputs[0]
	if uses[dOut] != 1 || len(consumers[dOut]) != 1 {
		return idx, false
	}

	eIdx := consumers[dOut][0]
	e := g.Nodes[eIdx]
	if removed[eIdx] || e.OpType != "Erf" || len(e.Inputs) != 1 || len(e.Outputs) != 1 || e.Inputs[0] != dOut {
		return idx, false
	}
	eOut := e.Outputs[0]
	if uses[eOut] != 1 || len(consumers[eOut]) != 1 {
		return idx, false
	}

	aIdx := consumers[eOut][0]
	a := g.Nodes[aIdx]
	if removed[aIdx] || a.OpType != "Add" || len(a.Inputs) != 2 || len(a.Outputs) != 1 {
		return idx, false
	}
	cOne, okOne := otherInput(a, eOut)
	if !okOne || !isConstScalarNear(si, cOne, 1.0, 1e-5) {
		return idx, false
	}
	aOut := a.Outputs[0]
	if uses[aOut] != 1 || len(consumers[aOut]) != 1 {
		return idx, false
	}

	m2Idx := consumers[aOut][0]
	m2 := g.Nodes[m2Idx]
	if removed[m2Idx] || m2.OpType != "Mul" || len(m2.Inputs) != 2 || len(m2.Outputs) != 1 {
		return idx, false
	}
	m1Out, okM1 := otherInput(m2, aOut)
	if !okM1 || uses[m1Out] != 1 {
		return idx, false
	}
	m1Idx := -1
	for _, c := range consumers[x] {
		if !removed[c] && len(g.Nodes[c].Outputs) == 1 && g.Nodes[c].Outputs[0] == m1Out {
			m1Idx = c
			break
		}
	}
	if m1Idx < 0 {
		return idx, false
	}
	m1 := g.Nodes[m1Idx]
	if m1.OpType != "Mul" || len(m1.Inputs) != 2 {
		return idx, false
	}
	cHalf, okH := otherInput(m1, x)
	if !okH || !isConstScalarNear(si, cHalf, 0.5, 1e-5) {
		return idx, false
	}
	return [5]int{dIdx, eIdx, aIdx, m1Idx, m2Idx}, true
}

// FuseGraph fuses MatMul+BiasAdd, producer+SiLU/GELU/Sigmoid, and standalone SiLU/GELU
// patterns in place while preserving si.Values for all surviving node outputs.
// Must be called after FoldBatchNorm, FoldConstants, and InferShapes, and before VRAM planning.
func FuseGraph(g *onnx.Graph, si *onnx.ShapeInfo) FusionStats {
	var stats FusionStats

	// Pass 1: MatMul + BiasAdd (last-axis constant float bias).
	{
		uses := buildUseCounts(g)
		_, consumers := buildNodeIndex(g)
		removed := make([]bool, len(g.Nodes))
		for i, n := range g.Nodes {
			if removed[i] || n.OpType != "MatMul" || len(n.Inputs) != 2 || len(n.Outputs) != 1 {
				continue
			}
			if n.AttrInt(attrFusedAct, 0) != 0 {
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
			mmVI, okMM := si.Values[mmOut]
			addVI, okAdd := si.Values[add.Outputs[0]]
			if !okMM || !okAdd || len(mmVI.Shape) < 2 || len(addVI.Shape) != len(mmVI.Shape) {
				continue
			}
			nDim := mmVI.Shape[len(mmVI.Shape)-1]
			if !isLastAxisBias(si, biasName, nDim) {
				continue
			}
			sameShape := true
			for k := range mmVI.Shape {
				if mmVI.Shape[k] != addVI.Shape[k] {
					sameShape = false
					break
				}
			}
			if !sameShape {
				continue
			}
			n.Inputs = append(n.Inputs, biasName)
			n.Outputs[0] = add.Outputs[0]
			removed[addIdx] = true
			stats.MatMulBias++
		}
		stats.RemovedNodes += compactNodes(g, removed)
	}

	// Pass 2: Producer (Conv / BatchNormalization / MatMul) + SiLU.
	{
		uses := buildUseCounts(g)
		_, consumers := buildNodeIndex(g)
		removed := make([]bool, len(g.Nodes))
		for i, n := range g.Nodes {
			if removed[i] || len(n.Outputs) != 1 {
				continue
			}
			if n.OpType != "Conv" && n.OpType != "BatchNormalization" && n.OpType != "MatMul" {
				continue
			}
			if n.AttrInt(attrFusedAct, 0) != 0 {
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
			sigIdx, mulIdx := -1, -1
			if g.Nodes[c0].OpType == "Sigmoid" && g.Nodes[c1].OpType == "Mul" {
				sigIdx, mulIdx = c0, c1
			} else if g.Nodes[c1].OpType == "Sigmoid" && g.Nodes[c0].OpType == "Mul" {
				sigIdx, mulIdx = c1, c0
			} else {
				continue
			}
			sig, mul := g.Nodes[sigIdx], g.Nodes[mulIdx]
			if len(sig.Inputs) != 1 || len(sig.Outputs) != 1 || len(mul.Inputs) != 2 || len(mul.Outputs) != 1 {
				continue
			}
			sigOut := sig.Outputs[0]
			if uses[sigOut] != 1 || !isCommutativePair(mul, pOut, sigOut) {
				continue
			}
			setNodeAct(n, spirv.ActSiLU)
			n.Outputs[0] = mul.Outputs[0]
			removed[sigIdx] = true
			removed[mulIdx] = true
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

	// Pass 3: Producer (Conv / BatchNormalization) + 5-node erf GELU.
	{
		uses := buildUseCounts(g)
		_, consumers := buildNodeIndex(g)
		removed := make([]bool, len(g.Nodes))
		for i, n := range g.Nodes {
			if removed[i] || len(n.Outputs) != 1 {
				continue
			}
			if n.OpType != "Conv" && n.OpType != "BatchNormalization" {
				continue
			}
			if n.AttrInt(attrFusedAct, 0) != 0 {
				continue
			}
			pOut := n.Outputs[0]
			if uses[pOut] != 2 || len(consumers[pOut]) != 2 {
				continue
			}
			var matched [5]int
			ok := false
			for _, cIdx := range consumers[pOut] {
				if cIdx <= i {
					continue
				}
				if m, okM := matchGELUChain(g, si, uses, consumers, pOut, cIdx, removed); okM {
					matched, ok = m, true
					break
				}
				if m, okM := matchGELUChainAlt(g, si, uses, consumers, pOut, cIdx, removed); okM {
					matched, ok = m, true
					break
				}
			}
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

	// Pass 4: Producer (Conv / BatchNormalization) + Sigmoid.
	{
		uses := buildUseCounts(g)
		_, consumers := buildNodeIndex(g)
		removed := make([]bool, len(g.Nodes))
		for i, n := range g.Nodes {
			if removed[i] || len(n.Outputs) != 1 {
				continue
			}
			if n.OpType != "Conv" && n.OpType != "BatchNormalization" {
				continue
			}
			if n.AttrInt(attrFusedAct, 0) != 0 {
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

	// Pass 5: Residual standalone SiLU and GELU.
	{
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
			if mul.OpType != "Mul" || len(mul.Inputs) != 2 || len(mul.Outputs) != 1 {
				continue
			}
			x := n.Inputs[0]
			if !isCommutativePair(mul, x, sigOut) {
				continue
			}
			mul.OpType = "SiLU"
			mul.Inputs = []string{x}
			removed[i] = true
			stats.StandaloneSiLU++
		}
		stats.RemovedNodes += compactNodes(g, removed)
	}

	{
		uses := buildUseCounts(g)
		_, consumers := buildNodeIndex(g)
		removed := make([]bool, len(g.Nodes))
		for i, n := range g.Nodes {
			if removed[i] || n.OpType != "Div" || len(n.Inputs) != 2 || len(n.Outputs) != 1 {
				continue
			}
			x := n.Inputs[0]
			matched, ok := matchGELUChain(g, si, uses, consumers, x, i, removed)
			if !ok {
				matched, ok = matchGELUChainAlt(g, si, uses, consumers, x, i, removed)
			}
			if !ok {
				continue
			}
			m2 := g.Nodes[matched[4]]
			m2.OpType = "GELU"
			m2.Inputs = []string{x}
			for k := 0; k < 4; k++ {
				removed[matched[k]] = true
			}
			stats.StandaloneGELU++
		}
		stats.RemovedNodes += compactNodes(g, removed)
	}

	// Pass 6: Conv (+ optional fused activation) + Residual Add.
	// Stores the skip tensor in n.Inputs[3] (padding n.Inputs[2] with "" if unbiased)
	// and sets attrFusedRes = 1. Only eligible when skip is already available before node i.
	{
		uses := buildUseCounts(g)
		byOut, consumers := buildNodeIndex(g)
		removed := make([]bool, len(g.Nodes))
		for i, n := range g.Nodes {
			if removed[i] || n.OpType != "Conv" || len(n.Inputs) < 2 || len(n.Outputs) != 1 {
				continue
			}
			if n.AttrInt(attrFusedRes, 0) != 0 || n.AttrInt("group", 1) != 1 {
				continue
			}
			wVI, okW := si.Values[n.Inputs[1]]
			outVI, okO := si.Values[n.Outputs[0]]
			if !okW || !okO || len(wVI.Shape) != 4 || len(outVI.Shape) != 4 {
				continue
			}
			kH, kW := wVI.Shape[2], wVI.Shape[3]
			if kH != kW || (kH != 1 && kH != 3) {
				continue
			}
			cout := wVI.Shape[0]
			oHW := outVI.Shape[2] * outVI.Shape[3]
			if cout <= 8 || oHW <= 1 {
				continue
			}
			convOut := n.Outputs[0]
			if uses[convOut] != 1 || len(consumers[convOut]) != 1 {
				continue
			}
			addIdx := consumers[convOut][0]
			if removed[addIdx] || addIdx <= i {
				continue
			}
			add := g.Nodes[addIdx]
			if add.OpType != "Add" || len(add.Inputs) != 2 || len(add.Outputs) != 1 {
				continue
			}
			skip, ok := otherInput(add, convOut)
			if !ok || skip == convOut {
				continue
			}
			if _, isConst := si.Constants[skip]; isConst {
				continue
			}
			if pIdx, hasProd := byOut[skip]; hasProd && pIdx >= i {
				continue
			}
			skipVI, okS := si.Values[skip]
			addVI, okA := si.Values[add.Outputs[0]]
			if !okS || !okA || len(skipVI.Shape) != 4 || len(addVI.Shape) != 4 {
				continue
			}
			sameShape := true
			for k := 0; k < 4; k++ {
				if outVI.Shape[k] != skipVI.Shape[k] || outVI.Shape[k] != addVI.Shape[k] {
					sameShape = false
					break
				}
			}
			if !sameShape {
				continue
			}
			if len(n.Inputs) < 3 {
				n.Inputs = append(n.Inputs, "")
			}
			n.Inputs = append(n.Inputs[:3], skip)
			if n.Attrs == nil {
				n.Attrs = make(map[string]*onnx.Attribute, 1)
			}
			n.Attrs[attrFusedRes] = &onnx.Attribute{
				Name: attrFusedRes,
				Type: onnx.AttrInt,
				I:    1,
			}
			n.Outputs[0] = add.Outputs[0]
			removed[addIdx] = true
			stats.ConvRes++
		}
		stats.RemovedNodes += compactNodes(g, removed)
	}

	// Pass 7: Add + LayerNormalization (same-shape residual add before norm).
	// Stores the second addend in n.Inputs[3] and sets attrFusedAdd = 1.
	{
		uses := buildUseCounts(g)
		byOut, _ := buildNodeIndex(g)
		removed := make([]bool, len(g.Nodes))
		for i, n := range g.Nodes {
			if removed[i] || n.OpType != "LayerNormalization" || len(n.Inputs) < 3 || len(n.Outputs) != 1 {
				continue
			}
			if n.AttrInt(attrFusedAdd, 0) != 0 {
				continue
			}
			xName := n.Inputs[0]
			if uses[xName] != 1 {
				continue
			}
			addIdx, okP := byOut[xName]
			if !okP || addIdx >= i || removed[addIdx] {
				continue
			}
			add := g.Nodes[addIdx]
			if add.OpType != "Add" || len(add.Inputs) != 2 || len(add.Outputs) != 1 {
				continue
			}
			aName, bName := add.Inputs[0], add.Inputs[1]
			aVI, okA := si.Values[aName]
			bVI, okB := si.Values[bName]
			xVI, okX := si.Values[xName]
			if !okA || !okB || !okX || len(aVI.Shape) != len(bVI.Shape) || len(aVI.Shape) != len(xVI.Shape) {
				continue
			}
			same := true
			for k := range xVI.Shape {
				if aVI.Shape[k] != xVI.Shape[k] || bVI.Shape[k] != xVI.Shape[k] {
					same = false
					break
				}
			}
			if !same {
				continue
			}
			if pA, ok := byOut[aName]; ok && pA >= i {
				continue
			}
			if pB, ok := byOut[bName]; ok && pB >= i {
				continue
			}
			n.Inputs[0] = aName
			n.Inputs = append(n.Inputs[:3], bName)
			if n.Attrs == nil {
				n.Attrs = make(map[string]*onnx.Attribute, 1)
			}
			n.Attrs[attrFusedAdd] = &onnx.Attribute{Name: attrFusedAdd, Type: onnx.AttrInt, I: 1}
			removed[addIdx] = true
			stats.LNAdd++
		}
		stats.RemovedNodes += compactNodes(g, removed)
	}

	// Pass 8: Add(QK, mask) [-> Cast(same dtype)] -> Softmax.
	// Stores the broadcast mask tensor in n.Inputs[1] and sets attrFusedMask = 1.
	{
		uses := buildUseCounts(g)
		byOut, _ := buildNodeIndex(g)
		removed := make([]bool, len(g.Nodes))
		for i, n := range g.Nodes {
			if removed[i] || n.OpType != "Softmax" || len(n.Inputs) != 1 || len(n.Outputs) != 1 {
				continue
			}
			if n.AttrInt(attrFusedMask, 0) != 0 {
				continue
			}
			cur := n.Inputs[0]
			castIdx := -1
			if ci, okC := byOut[cur]; okC && !removed[ci] && g.Nodes[ci].OpType == "Cast" && uses[cur] == 1 {
				cn := g.Nodes[ci]
				inVI, ok1 := si.Values[cn.Inputs[0]]
				outVI, ok2 := si.Values[cur]
				if ok1 && ok2 && inVI.DataType == outVI.DataType && inVI.DataType == onnx.DTypeFloat {
					castIdx = ci
					cur = cn.Inputs[0]
				}
			}
			if uses[cur] != 1 {
				continue
			}
			addIdx, okP := byOut[cur]
			if !okP || addIdx >= i || removed[addIdx] {
				continue
			}
			add := g.Nodes[addIdx]
			if add.OpType != "Add" || len(add.Inputs) != 2 || len(add.Outputs) != 1 {
				continue
			}
			aName, bName := add.Inputs[0], add.Inputs[1]
			aVI, okA := si.Values[aName]
			bVI, okB := si.Values[bName]
			oVI, okO := si.Values[cur]
			if !okA || !okB || !okO || len(oVI.Shape) != 4 || len(aVI.Shape) != 4 || len(bVI.Shape) != 4 {
				continue
			}
			// Expect one input full shape [B, H, Q, D] and the other broadcast mask [B, 1, 1, D].
			isFull := func(s []int64) bool {
				return s[0] == oVI.Shape[0] && s[1] == oVI.Shape[1] && s[2] == oVI.Shape[2] && s[3] == oVI.Shape[3]
			}
			isMask := func(s []int64) bool {
				return s[0] == oVI.Shape[0] && s[1] == 1 && s[2] == 1 && s[3] == oVI.Shape[3]
			}
			var qk, mask string
			if isFull(aVI.Shape) && isMask(bVI.Shape) {
				qk, mask = aName, bName
			} else if isFull(bVI.Shape) && isMask(aVI.Shape) {
				qk, mask = bName, aName
			} else {
				continue
			}
			n.Inputs = []string{qk, mask}
			if n.Attrs == nil {
				n.Attrs = make(map[string]*onnx.Attribute, 1)
			}
			n.Attrs[attrFusedMask] = &onnx.Attribute{Name: attrFusedMask, Type: onnx.AttrInt, I: 1}
			removed[addIdx] = true
			if castIdx >= 0 {
				removed[castIdx] = true
			}
			stats.SoftmaxMask++
		}
		stats.RemovedNodes += compactNodes(g, removed)
	}

	// Pass 9: Fold scalar Mul constants into adjacent MatMul weights (Transformer attention scale).
	// Pattern A: MatMul(x, W) -> Reshape -> Transpose -> Mul(scalar)
	// Pattern B: Mul(x, scalar) -> Transpose -> Reshape -> MatMul(h, W)
	{
		uses := buildUseCounts(g)
		byOut, consumers := buildNodeIndex(g)
		removed := make([]bool, len(g.Nodes))
		scaleInit := func(wName string, scale float32) bool {
			if uses[wName] != 1 {
				return false
			}
			t, ok := si.Constants[wName]
			if !ok || t.DataType != onnx.DTypeFloat {
				return false
			}
			fs, err := t.AsFloat32()
			if err != nil {
				return false
			}
			scaled := make([]float32, len(fs))
			for k, v := range fs {
				scaled[k] = v * scale
			}
			raw := make([]byte, len(scaled)*4)
			for k, v := range scaled {
				binary.LittleEndian.PutUint32(raw[k*4:k*4+4], math.Float32bits(v))
			}
			nt := &onnx.Tensor{
				Name:     t.Name,
				Dims:     t.Dims,
				DataType: onnx.DTypeFloat,
				RawData:  raw,
			}
			found := false
			for idx, init := range g.Initializers {
				if init.Name == wName {
					g.Initializers[idx] = nt
					found = true
					break
				}
			}
			if !found {
				return false
			}
			si.Constants[wName] = nt
			return true
		}
		getScalarConst := func(name string) (float32, bool) {
			t, ok := si.Constants[name]
			if !ok || t.DataType != onnx.DTypeFloat || t.NumElements() != 1 {
				return 0, false
			}
			fs, err := t.AsFloat32()
			if err != nil || len(fs) != 1 {
				return 0, false
			}
			return fs[0], true
		}

		for i, n := range g.Nodes {
			if removed[i] || n.OpType != "Mul" || len(n.Inputs) != 2 || len(n.Outputs) != 1 {
				continue
			}
			var xName string
			var scale float32
			if s, ok := getScalarConst(n.Inputs[1]); ok {
				xName, scale = n.Inputs[0], s
			} else if s, ok := getScalarConst(n.Inputs[0]); ok {
				xName, scale = n.Inputs[1], s
			} else {
				continue
			}

			// Pattern A: MatMul(x, W) [-> Reshape/Transpose]* -> Mul(scalar)
			matched := false
			cur := xName
			for hops := 0; hops < 4; hops++ {
				if uses[cur] != 1 {
					break
				}
				pIdx, okP := byOut[cur]
				if !okP || removed[pIdx] {
					break
				}
				pn := g.Nodes[pIdx]
				if pn.OpType == "Reshape" || pn.OpType == "Transpose" || pn.OpType == "Identity" {
					cur = pn.Inputs[0]
					continue
				}
				if pn.OpType == "MatMul" && len(pn.Inputs) == 2 && scaleInit(pn.Inputs[1], scale) {
					// Bypass Mul: point consumers of Mul output directly at xName (or rename Mul output).
					mulOut := n.Outputs[0]
					for _, cIdx := range consumers[mulOut] {
						cn := g.Nodes[cIdx]
						for k := range cn.Inputs {
							if cn.Inputs[k] == mulOut {
								cn.Inputs[k] = xName
							}
						}
					}
					for k := range g.Outputs {
						if g.Outputs[k].Name == mulOut {
							g.Outputs[k].Name = xName
						}
					}
					removed[i] = true
					stats.FoldedMulScale++
					matched = true
				}
				break
			}
			if matched {
				continue
			}

			// Pattern B: Mul(x, scalar) [-> Transpose/Reshape]* -> MatMul(h, W)
			curOut := n.Outputs[0]
			for hops := 0; hops < 4; hops++ {
				if uses[curOut] != 1 || len(consumers[curOut]) != 1 {
					break
				}
				cIdx := consumers[curOut][0]
				if removed[cIdx] {
					break
				}
				cn := g.Nodes[cIdx]
				if cn.OpType == "Reshape" || cn.OpType == "Transpose" || cn.OpType == "Identity" {
					curOut = cn.Outputs[0]
					continue
				}
				if cn.OpType == "MatMul" && len(cn.Inputs) >= 2 && cn.Inputs[0] == curOut && scaleInit(cn.Inputs[1], scale) {
					mulOut := n.Outputs[0]
					for _, c2 := range consumers[mulOut] {
						c2n := g.Nodes[c2]
						for k := range c2n.Inputs {
							if c2n.Inputs[k] == mulOut {
								c2n.Inputs[k] = xName
							}
						}
					}
					removed[i] = true
					stats.FoldedMulScale++
				}
				break
			}
		}
		stats.RemovedNodes += compactNodes(g, removed)
	}

	// Pass 10: FlashDiffAttn (Differential Multi-Head Attention + subln LayerNorm).
	// Matches:
	//   Q_raw [B,S,H*32] -> Reshape [B,S,2*H,16] -> Transpose [0,2,1,3] \
	//   K_raw [B,S,H*32] -> Reshape [B,S,2*H,16] -> Transpose [0,2,3,1]  -> MatMul(QK) -> [Cast] -> Softmax([mask]) -> [Cast]
	//   -> Reshape [B,H,2,S,S] -> Gather(axis=2,0)=p1, Gather(axis=2,1)=p2
	//   -> Sub(p1, Mul(lambda_const, p2)) -> MatMul(diff, V_T)
	//   V_raw [B,S,H*32] -> Reshape [B,S,H,32]   -> Transpose [0,2,1,3] /
	//   -> LayerNorm(subln, gamma[32], beta[32], eps) -> Transpose [0,2,1,3] -> Reshape [B,S,H*32]
	{
		uses := buildUseCounts(g)
		byOut, _ := buildNodeIndex(g)
		removed := make([]bool, len(g.Nodes))

		isPerm := func(n *onnx.Node, p0, p1, p2, p3 int64) bool {
			p := n.AttrInts("perm")
			return len(p) == 4 && p[0] == p0 && p[1] == p1 && p[2] == p2 && p[3] == p3
		}
		getConstI64s := func(name string) ([]int64, bool) {
			t, ok := si.Constants[name]
			if !ok {
				return nil, false
			}
			is, err := t.AsInt64()
			if err != nil {
				return nil, false
			}
			return is, true
		}
		getScalarF32 := func(name string) (float32, bool) {
			t, ok := si.Constants[name]
			if !ok || t.DataType != onnx.DTypeFloat || t.NumElements() != 1 {
				return 0, false
			}
			fs, err := t.AsFloat32()
			if err != nil || len(fs) != 1 {
				return 0, false
			}
			return fs[0], true
		}
		checkConstVec := func(name string, n int64) bool {
			t, ok := si.Constants[name]
			return ok && t.DataType == onnx.DTypeFloat && t.NumElements() == n
		}
		stepPastNoOpCast := func(name string) (prevName string, castIdx int, ok bool) {
			idx, has := byOut[name]
			if !has || removed[idx] || uses[name] != 1 {
				return name, -1, false
			}
			cn := g.Nodes[idx]
			if cn.OpType != "Cast" || len(cn.Inputs) != 1 {
				return name, -1, false
			}
			inVI, ok1 := si.Values[cn.Inputs[0]]
			outVI, ok2 := si.Values[name]
			if !ok1 || !ok2 || inVI.DataType != onnx.DTypeFloat || outVI.DataType != onnx.DTypeFloat {
				return name, -1, false
			}
			return cn.Inputs[0], idx, true
		}

		for i, n := range g.Nodes {
			if removed[i] || n.OpType != "Reshape" || len(n.Outputs) != 1 {
				continue
			}
			outVI, okO := si.Values[n.Outputs[0]]
			if !okO || outVI.DataType != onnx.DTypeFloat || len(outVI.Shape) != 3 {
				continue
			}
			B, S, C := outVI.Shape[0], outVI.Shape[1], outVI.Shape[2]
			if B < 1 || S < 1 || S > 128 || C%32 != 0 {
				continue
			}
			H := C / 32
			var dead []int

			// Transpose_3 ([B,H,S,32] -> [B,S,H,32])
			t3Idx, ok := byOut[n.Inputs[0]]
			if !ok || removed[t3Idx] || uses[n.Inputs[0]] != 1 {
				continue
			}
			t3 := g.Nodes[t3Idx]
			if t3.OpType != "Transpose" || !isPerm(t3, 0, 2, 1, 3) {
				continue
			}
			dead = append(dead, t3Idx)

			// LayerNorm subln ([B,H,S,32], gamma[32], beta[32])
			lnIdx, ok := byOut[t3.Inputs[0]]
			if !ok || removed[lnIdx] || uses[t3.Inputs[0]] != 1 {
				continue
			}
			ln := g.Nodes[lnIdx]
			if ln.OpType != "LayerNormalization" || len(ln.Inputs) != 3 || ln.AttrInt(attrFusedAdd, 0) != 0 {
				continue
			}
			gammaName, betaName := ln.Inputs[1], ln.Inputs[2]
			if !checkConstVec(gammaName, 32) || !checkConstVec(betaName, 32) {
				continue
			}
			eps := ln.AttrFloat("epsilon", 1e-5)
			dead = append(dead, lnIdx)

			// MatMul_1 (diff [B,H,S,S] x V_T [B,H,S,32] -> [B,H,S,32])
			mm1Idx, ok := byOut[ln.Inputs[0]]
			if !ok || removed[mm1Idx] || uses[ln.Inputs[0]] != 1 {
				continue
			}
			mm1 := g.Nodes[mm1Idx]
			if mm1.OpType != "MatMul" || len(mm1.Inputs) != 2 {
				continue
			}
			diffName, vtName := mm1.Inputs[0], mm1.Inputs[1]
			dead = append(dead, mm1Idx)

			// V_raw -> Reshape_2 [B,S,H,32] -> Transpose_1 [0,2,1,3]
			tvIdx, ok := byOut[vtName]
			if !ok || removed[tvIdx] || uses[vtName] != 1 {
				continue
			}
			tv := g.Nodes[tvIdx]
			if tv.OpType != "Transpose" || !isPerm(tv, 0, 2, 1, 3) {
				continue
			}
			rvIdx, ok := byOut[tv.Inputs[0]]
			if !ok || removed[rvIdx] || uses[tv.Inputs[0]] != 1 {
				continue
			}
			rv := g.Nodes[rvIdx]
			if rv.OpType != "Reshape" {
				continue
			}
			rvVI, ok := si.Values[rv.Outputs[0]]
			if !ok || len(rvVI.Shape) != 4 || rvVI.Shape[0] != B || rvVI.Shape[1] != S || rvVI.Shape[2] != H || rvVI.Shape[3] != 32 {
				continue
			}
			vRaw := rv.Inputs[0]
			dead = append(dead, tvIdx, rvIdx)

			// Sub_1 (p1 - Mul_1(lambda, p2))
			subIdx, ok := byOut[diffName]
			if !ok || removed[subIdx] || uses[diffName] != 1 {
				continue
			}
			subN := g.Nodes[subIdx]
			if subN.OpType != "Sub" || len(subN.Inputs) != 2 {
				continue
			}
			p1Name, mulName := subN.Inputs[0], subN.Inputs[1]
			dead = append(dead, subIdx)

			mulIdx, ok := byOut[mulName]
			if !ok || removed[mulIdx] || uses[mulName] != 1 {
				continue
			}
			mulN := g.Nodes[mulIdx]
			if mulN.OpType != "Mul" || len(mulN.Inputs) != 2 {
				continue
			}
			var lambda float32
			var p2Name string
			if lv, okL := getScalarF32(mulN.Inputs[0]); okL {
				lambda, p2Name = lv, mulN.Inputs[1]
			} else if lv, okL := getScalarF32(mulN.Inputs[1]); okL {
				lambda, p2Name = lv, mulN.Inputs[0]
			} else {
				continue
			}
			dead = append(dead, mulIdx)

			// Gather(0, axis=2) and Gather(1, axis=2) from Reshape_3 [B,H,2,S,S]
			g0Idx, ok0 := byOut[p1Name]
			g1Idx, ok1 := byOut[p2Name]
			if !ok0 || !ok1 || removed[g0Idx] || removed[g1Idx] || uses[p1Name] != 1 || uses[p2Name] != 1 {
				continue
			}
			g0, g1 := g.Nodes[g0Idx], g.Nodes[g1Idx]
			if g0.OpType != "Gather" || g1.OpType != "Gather" || g0.AttrInt("axis", 0) != 2 || g1.AttrInt("axis", 0) != 2 {
				continue
			}
			idx0, okI0 := getConstI64s(g0.Inputs[1])
			idx1, okI1 := getConstI64s(g1.Inputs[1])
			if !okI0 || !okI1 || len(idx0) != 1 || len(idx1) != 1 || idx0[0] != 0 || idx1[0] != 1 {
				continue
			}
			if g0.Inputs[0] != g1.Inputs[0] {
				continue
			}
			r3Name := g0.Inputs[0]
			dead = append(dead, g0Idx, g1Idx)

			// Reshape_3 [B,H,2,S,S]
			r3Idx, ok := byOut[r3Name]
			if !ok || removed[r3Idx] || uses[r3Name] != 2 {
				continue
			}
			r3 := g.Nodes[r3Idx]
			if r3.OpType != "Reshape" {
				continue
			}
			r3VI, ok := si.Values[r3Name]
			if !ok || len(r3VI.Shape) != 5 || r3VI.Shape[0] != B || r3VI.Shape[1] != H || r3VI.Shape[2] != 2 || r3VI.Shape[3] != S || r3VI.Shape[4] != S {
				continue
			}
			dead = append(dead, r3Idx)

			// Optional no-op Cast after Softmax
			smName := r3.Inputs[0]
			if prev, cIdx, okC := stepPastNoOpCast(smName); okC {
				smName = prev
				dead = append(dead, cIdx)
			}

			// Softmax(qk [, mask])
			smIdx, ok := byOut[smName]
			if !ok || removed[smIdx] || uses[smName] != 1 {
				continue
			}
			sm := g.Nodes[smIdx]
			if sm.OpType != "Softmax" || len(sm.Inputs) < 1 || len(sm.Inputs) > 2 {
				continue
			}
			qkName := sm.Inputs[0]
			maskName := ""
			if len(sm.Inputs) == 2 && sm.AttrInt(attrFusedMask, 0) != 0 {
				maskName = sm.Inputs[1]
				mVI, okM := si.Values[maskName]
				if !okM || numElems(mVI.Shape) != B*S {
					continue
				}
			}
			dead = append(dead, smIdx)

			// Optional no-op Cast before Softmax
			if prev, cIdx, okC := stepPastNoOpCast(qkName); okC {
				qkName = prev
				dead = append(dead, cIdx)
			}

			// MatMul_0 (Q_T [B,2*H,S,16] x K_T [B,2*H,16,S] -> [B,2*H,S,S])
			mm0Idx, ok := byOut[qkName]
			if !ok || removed[mm0Idx] || uses[qkName] != 1 {
				continue
			}
			mm0 := g.Nodes[mm0Idx]
			if mm0.OpType != "MatMul" || len(mm0.Inputs) != 2 {
				continue
			}
			qtName, ktName := mm0.Inputs[0], mm0.Inputs[1]
			dead = append(dead, mm0Idx)

			// Q_raw -> Reshape [B,S,2*H,16] -> Transpose [0,2,1,3]
			tqIdx, ok := byOut[qtName]
			if !ok || removed[tqIdx] || uses[qtName] != 1 {
				continue
			}
			tq := g.Nodes[tqIdx]
			if tq.OpType != "Transpose" || !isPerm(tq, 0, 2, 1, 3) {
				continue
			}
			rqIdx, ok := byOut[tq.Inputs[0]]
			if !ok || removed[rqIdx] || uses[tq.Inputs[0]] != 1 {
				continue
			}
			rq := g.Nodes[rqIdx]
			if rq.OpType != "Reshape" {
				continue
			}
			rqVI, ok := si.Values[rq.Outputs[0]]
			if !ok || len(rqVI.Shape) != 4 || rqVI.Shape[0] != B || rqVI.Shape[1] != S || rqVI.Shape[2] != 2*H || rqVI.Shape[3] != 16 {
				continue
			}
			qRaw := rq.Inputs[0]
			dead = append(dead, tqIdx, rqIdx)

			// K_raw -> Reshape [B,S,2*H,16] -> Transpose [0,2,3,1]
			tkIdx, ok := byOut[ktName]
			if !ok || removed[tkIdx] || uses[ktName] != 1 {
				continue
			}
			tk := g.Nodes[tkIdx]
			if tk.OpType != "Transpose" || !isPerm(tk, 0, 2, 3, 1) {
				continue
			}
			rkIdx, ok := byOut[tk.Inputs[0]]
			if !ok || removed[rkIdx] || uses[tk.Inputs[0]] != 1 {
				continue
			}
			rk := g.Nodes[rkIdx]
			if rk.OpType != "Reshape" {
				continue
			}
			rkVI, ok := si.Values[rk.Outputs[0]]
			if !ok || len(rkVI.Shape) != 4 || rkVI.Shape[0] != B || rkVI.Shape[1] != S || rkVI.Shape[2] != 2*H || rkVI.Shape[3] != 16 {
				continue
			}
			kRaw := rk.Inputs[0]
			dead = append(dead, tkIdx, rkIdx)

			// Rewrite Reshape_4 in place into FlashDiffAttn.
			n.OpType = "FlashDiffAttn"
			n.Inputs = []string{qRaw, kRaw, vRaw, maskName, gammaName, betaName}
			if n.Attrs == nil {
				n.Attrs = make(map[string]*onnx.Attribute, 3)
			}
			n.Attrs[attrDiffEps] = &onnx.Attribute{Name: attrDiffEps, Type: onnx.AttrFloat, F: eps}
			n.Attrs[attrDiffHeads] = &onnx.Attribute{Name: attrDiffHeads, Type: onnx.AttrInt, I: H}
			n.Attrs[attrDiffLambda] = &onnx.Attribute{Name: attrDiffLambda, Type: onnx.AttrFloat, F: lambda}
			for _, di := range dead {
				removed[di] = true
			}
			stats.FlashDiffAttn++
		}
		stats.RemovedNodes += compactNodes(g, removed)
	}

	// Pass 11: CSE identical Add(x, const) nodes (e.g. shared pos_emb_q / pos_emb_k in block 0).
	{
		_, consumers := buildNodeIndex(g)
		removed := make([]bool, len(g.Nodes))
		type addKey struct {
			xName  string
			dt     onnx.DataType
			dimLen int
			dim0   int64
			dim1   int64
			dim2   int64
			raw    string
		}
		seen := make(map[addKey]string)
		for i, n := range g.Nodes {
			if removed[i] || n.OpType != "Add" || len(n.Inputs) != 2 || len(n.Outputs) != 1 {
				continue
			}
			var xName, cName string
			if _, ok := si.Constants[n.Inputs[1]]; ok {
				xName, cName = n.Inputs[0], n.Inputs[1]
			} else if _, ok := si.Constants[n.Inputs[0]]; ok {
				xName, cName = n.Inputs[1], n.Inputs[0]
			} else {
				continue
			}
			ct := si.Constants[cName]
			if len(ct.Dims) > 3 {
				continue
			}
			k := addKey{xName: xName, dt: ct.DataType, dimLen: len(ct.Dims), raw: string(ct.RawData)}
			if len(ct.Dims) > 0 {
				k.dim0 = ct.Dims[0]
			}
			if len(ct.Dims) > 1 {
				k.dim1 = ct.Dims[1]
			}
			if len(ct.Dims) > 2 {
				k.dim2 = ct.Dims[2]
			}
			if prevOut, ok := seen[k]; ok {
				dupOut := n.Outputs[0]
				if ctPrev, okP := si.Values[prevOut]; okP {
					_ = ctPrev
					for _, cIdx := range consumers[dupOut] {
						cn := g.Nodes[cIdx]
						for j := range cn.Inputs {
							if cn.Inputs[j] == dupOut {
								cn.Inputs[j] = prevOut
							}
						}
					}
					for j := range g.Outputs {
						if g.Outputs[j].Name == dupOut {
							g.Outputs[j].Name = prevOut
						}
					}
					removed[i] = true
					stats.CSEAddConst++
				}
			} else {
				seen[k] = n.Outputs[0]
			}
		}
		stats.RemovedNodes += compactNodes(g, removed)
	}

	// Pass 12: MatMul (+ optional bias/act) + Residual Add.
	// Stores the skip tensor in n.Inputs[3] (padding n.Inputs[2] with "" if unbiased)
	// and sets attrFusedRes = 1.
	{
		uses := buildUseCounts(g)
		byOut, consumers := buildNodeIndex(g)
		removed := make([]bool, len(g.Nodes))
		for i, n := range g.Nodes {
			if removed[i] || n.OpType != "MatMul" || len(n.Inputs) < 2 || len(n.Outputs) != 1 {
				continue
			}
			if n.AttrInt(attrFusedRes, 0) != 0 {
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
			skip, ok := otherInput(add, mmOut)
			if !ok || skip == mmOut {
				continue
			}
			if _, isConst := si.Constants[skip]; isConst {
				continue
			}
			if pIdx, hasProd := byOut[skip]; hasProd && pIdx >= i {
				continue
			}
			mmVI, okM := si.Values[mmOut]
			skipVI, okS := si.Values[skip]
			addVI, okA := si.Values[add.Outputs[0]]
			if !okM || !okS || !okA || len(mmVI.Shape) != len(skipVI.Shape) || len(mmVI.Shape) != len(addVI.Shape) {
				continue
			}
			sameShape := true
			for k := range mmVI.Shape {
				if mmVI.Shape[k] != skipVI.Shape[k] || mmVI.Shape[k] != addVI.Shape[k] {
					sameShape = false
					break
				}
			}
			if !sameShape {
				continue
			}
			if len(n.Inputs) < 3 {
				n.Inputs = append(n.Inputs, "")
			}
			n.Inputs = append(n.Inputs[:3], skip)
			if n.Attrs == nil {
				n.Attrs = make(map[string]*onnx.Attribute, 1)
			}
			n.Attrs[attrFusedRes] = &onnx.Attribute{Name: attrFusedRes, Type: onnx.AttrInt, I: 1}
			n.Outputs[0] = add.Outputs[0]
			removed[addIdx] = true
			stats.MatMulRes++
		}
		stats.RemovedNodes += compactNodes(g, removed)
	}

	if nFusedMM := fuseTransformerSiblingMatMuls(g, si); nFusedMM > 0 {
		stats.RemovedNodes += nFusedMM
	}
	if nFusedFFN := fuseTransformerSwiGLUFFN(g, si); nFusedFFN > 0 {
		stats.RemovedNodes += nFusedFFN
	}

	return stats
}
