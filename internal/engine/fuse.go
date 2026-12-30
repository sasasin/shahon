package engine

import (
	"encoding/binary"
	"math"

	"github.com/sasasin/ftcn-ocr/internal/onnx"
	"github.com/sasasin/ftcn-ocr/internal/spirv"
)

const (
	attrFusedAct  = "ftcn_act"
	attrFusedRes  = "ftcn_res"
	attrFusedAdd  = "ftcn_add"
	attrFusedMask = "ftcn_mask"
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
	LNAdd          int
	SoftmaxMask    int
	FoldedMulScale int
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

	return stats
}
