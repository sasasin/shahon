package engine

import (
	"encoding/binary"
	"math"

	"github.com/sasasin/shahon/internal/onnx"
)

func fuseLNAdd(g *onnx.Graph, si *onnx.ShapeInfo, stats *FusionStats) {
	uses := buildUseCounts(g)
	byOut, _ := buildNodeIndex(g)
	removed := make([]bool, len(g.Nodes))
	for i, n := range g.Nodes {
		if removed[i] || n.OpType != "LayerNormalization" || len(n.Inputs) < 3 || len(n.Outputs) != 1 || n.AttrInt(attrFusedAdd, 0) != 0 {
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
		if !sameShape3(si, aName, bName, xName) {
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
		setNodeIntAttr(n, attrFusedAdd, 1)
		removed[addIdx] = true
		stats.LNAdd++
	}
	stats.RemovedNodes += compactNodes(g, removed)
}

func sameShape3(si *onnx.ShapeInfo, a, b, c string) bool {
	aVI, okA := si.Values[a]
	bVI, okB := si.Values[b]
	cVI, okC := si.Values[c]
	if !okA || !okB || !okC || len(aVI.Shape) != len(bVI.Shape) || len(aVI.Shape) != len(cVI.Shape) {
		return false
	}
	for k := range cVI.Shape {
		if aVI.Shape[k] != cVI.Shape[k] || bVI.Shape[k] != cVI.Shape[k] {
			return false
		}
	}
	return true
}

func isMaskPair4D(aSh, bSh, oSh []int64) bool {
	return len(oSh) == 4 && len(aSh) == 4 && len(bSh) == 4 &&
		aSh[0] == oSh[0] && aSh[1] == oSh[1] && aSh[2] == oSh[2] && aSh[3] == oSh[3] &&
		bSh[0] == oSh[0] && bSh[1] == 1 && bSh[2] == 1 && bSh[3] == oSh[3]
}

func fuseSoftmaxMask(g *onnx.Graph, si *onnx.ShapeInfo, stats *FusionStats) {
	uses := buildUseCounts(g)
	byOut, _ := buildNodeIndex(g)
	removed := make([]bool, len(g.Nodes))
	for i, n := range g.Nodes {
		if removed[i] || n.OpType != "Softmax" || len(n.Inputs) != 1 || len(n.Outputs) != 1 || n.AttrInt(attrFusedMask, 0) != 0 {
			continue
		}
		cur, castIdx := n.Inputs[0], -1
		if ci, okC := byOut[cur]; okC && !removed[ci] && g.Nodes[ci].OpType == "Cast" && uses[cur] == 1 {
			inVI, ok1 := si.Values[g.Nodes[ci].Inputs[0]]
			outVI, ok2 := si.Values[cur]
			if ok1 && ok2 && inVI.DataType == outVI.DataType && inVI.DataType == onnx.DTypeFloat {
				castIdx, cur = ci, g.Nodes[ci].Inputs[0]
			}
		}
		addIdx, okP := byOut[cur]
		if uses[cur] != 1 || !okP || addIdx >= i || removed[addIdx] {
			continue
		}
		add := g.Nodes[addIdx]
		if add.OpType != "Add" || len(add.Inputs) != 2 || len(add.Outputs) != 1 {
			continue
		}
		aName, bName := add.Inputs[0], add.Inputs[1]
		aVI, bVI, oVI := si.Values[aName], si.Values[bName], si.Values[cur]
		var qk, mask string
		switch {
		case isMaskPair4D(aVI.Shape, bVI.Shape, oVI.Shape):
			qk, mask = aName, bName
		case isMaskPair4D(bVI.Shape, aVI.Shape, oVI.Shape):
			qk, mask = bName, aName
		default:
			continue
		}
		n.Inputs = []string{qk, mask}
		setNodeIntAttr(n, attrFusedMask, 1)
		removed[addIdx] = true
		if castIdx >= 0 {
			removed[castIdx] = true
		}
		stats.SoftmaxMask++
	}
	stats.RemovedNodes += compactNodes(g, removed)
}

func getScalarConstF32(si *onnx.ShapeInfo, name string) (float32, bool) {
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

func scaleInitializerF32(g *onnx.Graph, si *onnx.ShapeInfo, uses map[string]int, wName string, scale float32) bool {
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
	raw := make([]byte, len(fs)*4)
	for k, v := range fs {
		binary.LittleEndian.PutUint32(raw[k*4:k*4+4], math.Float32bits(v*scale))
	}
	nt := &onnx.Tensor{Name: t.Name, Dims: t.Dims, DataType: onnx.DTypeFloat, RawData: raw}
	for idx, init := range g.Initializers {
		if init.Name == wName {
			g.Initializers[idx] = nt
			si.Constants[wName] = nt
			return true
		}
	}
	return false
}

func replaceTensorRefs(g *onnx.Graph, consumers map[string][]int, oldName, newName string, includeOutputs bool) {
	for _, cIdx := range consumers[oldName] {
		cn := g.Nodes[cIdx]
		for k := range cn.Inputs {
			if cn.Inputs[k] == oldName {
				cn.Inputs[k] = newName
			}
		}
	}
	if includeOutputs {
		for k := range g.Outputs {
			if g.Outputs[k].Name == oldName {
				g.Outputs[k].Name = newName
			}
		}
	}
}

func isLayoutNoOp(op string) bool {
	return op == "Reshape" || op == "Transpose" || op == "Identity"
}

type mulScaleCtx struct {
	g         *onnx.Graph
	si        *onnx.ShapeInfo
	uses      map[string]int
	byOut     map[string]int
	consumers map[string][]int
	removed   []bool
}

func (c *mulScaleCtx) tryFoldUpstream(xName string, scale float32) bool {
	cur := xName
	for range 4 {
		pIdx, okP := c.byOut[cur]
		if c.uses[cur] != 1 || !okP || c.removed[pIdx] {
			return false
		}
		pn := c.g.Nodes[pIdx]
		if isLayoutNoOp(pn.OpType) {
			cur = pn.Inputs[0]
			continue
		}
		return pn.OpType == "MatMul" && len(pn.Inputs) == 2 && scaleInitializerF32(c.g, c.si, c.uses, pn.Inputs[1], scale)
	}
	return false
}

func (c *mulScaleCtx) tryFoldDownstream(startOut string, scale float32) bool {
	curOut := startOut
	for range 4 {
		if c.uses[curOut] != 1 || len(c.consumers[curOut]) != 1 {
			return false
		}
		cIdx := c.consumers[curOut][0]
		if c.removed[cIdx] {
			return false
		}
		cn := c.g.Nodes[cIdx]
		if isLayoutNoOp(cn.OpType) {
			curOut = cn.Outputs[0]
			continue
		}
		return cn.OpType == "MatMul" && len(cn.Inputs) >= 2 && cn.Inputs[0] == curOut && scaleInitializerF32(c.g, c.si, c.uses, cn.Inputs[1], scale)
	}
	return false
}

func fuseMulScale(g *onnx.Graph, si *onnx.ShapeInfo, stats *FusionStats) {
	byOut, consumers := buildNodeIndex(g)
	c := mulScaleCtx{g: g, si: si, uses: buildUseCounts(g), byOut: byOut, consumers: consumers, removed: make([]bool, len(g.Nodes))}
	for i, n := range g.Nodes {
		if c.removed[i] || n.OpType != "Mul" || len(n.Inputs) != 2 || len(n.Outputs) != 1 {
			continue
		}
		var xName string
		var scale float32
		if s, ok := getScalarConstF32(si, n.Inputs[1]); ok {
			xName, scale = n.Inputs[0], s
		} else if s, ok := getScalarConstF32(si, n.Inputs[0]); ok {
			xName, scale = n.Inputs[1], s
		} else {
			continue
		}
		if c.tryFoldUpstream(xName, scale) {
			replaceTensorRefs(g, consumers, n.Outputs[0], xName, true)
			c.removed[i] = true
			stats.FoldedMulScale++
			continue
		}
		if c.tryFoldDownstream(n.Outputs[0], scale) {
			replaceTensorRefs(g, consumers, n.Outputs[0], xName, false)
			c.removed[i] = true
			stats.FoldedMulScale++
		}
	}
	stats.RemovedNodes += compactNodes(g, c.removed)
}

type diffAttnMatcher struct {
	g       *onnx.Graph
	si      *onnx.ShapeInfo
	uses    map[string]int
	byOut   map[string]int
	removed []bool
}

func isPerm4(n *onnx.Node, p0, p1, p2, p3 int64) bool {
	p := n.AttrInts("perm")
	return len(p) == 4 && p[0] == p0 && p[1] == p1 && p[2] == p2 && p[3] == p3
}

func (m *diffAttnMatcher) nodeFor(name string, expectedUses int) (int, *onnx.Node, bool) {
	idx, has := m.byOut[name]
	if !has || m.removed[idx] || m.uses[name] != expectedUses {
		return -1, nil, false
	}
	return idx, m.g.Nodes[idx], true
}

func (m *diffAttnMatcher) stepPastNoOpCast(name string) (string, int, bool) {
	idx, cn, ok := m.nodeFor(name, 1)
	if !ok || cn.OpType != "Cast" || len(cn.Inputs) != 1 {
		return name, -1, false
	}
	inVI, ok1 := m.si.Values[cn.Inputs[0]]
	outVI, ok2 := m.si.Values[name]
	if !ok1 || !ok2 || inVI.DataType != onnx.DTypeFloat || outVI.DataType != onnx.DTypeFloat {
		return name, -1, false
	}
	return cn.Inputs[0], idx, true
}

func (m *diffAttnMatcher) matchReshapeTransposeInput(name string, perm [4]int64, shape [4]int64) (raw string, dead [2]int, ok bool) {
	tIdx, t, ok := m.nodeFor(name, 1)
	if !ok || t.OpType != "Transpose" || !isPerm4(t, perm[0], perm[1], perm[2], perm[3]) {
		return "", dead, false
	}
	rIdx, r, ok := m.nodeFor(t.Inputs[0], 1)
	if !ok || r.OpType != "Reshape" {
		return "", dead, false
	}
	rVI, ok := m.si.Values[r.Outputs[0]]
	if !ok || len(rVI.Shape) != 4 || rVI.Shape[0] != shape[0] || rVI.Shape[1] != shape[1] || rVI.Shape[2] != shape[2] || rVI.Shape[3] != shape[3] {
		return "", dead, false
	}
	return r.Inputs[0], [2]int{tIdx, rIdx}, true
}

func (m *diffAttnMatcher) matchGatherPair(p1Name, p2Name string, shape [5]int64) (smName string, dead [3]int, ok bool) {
	g0Idx, g0, ok0 := m.nodeFor(p1Name, 1)
	g1Idx, g1, ok1 := m.nodeFor(p2Name, 1)
	if !ok0 || !ok1 || g0.OpType != "Gather" || g1.OpType != "Gather" || g0.AttrInt("axis", 0) != 2 || g1.AttrInt("axis", 0) != 2 {
		return "", dead, false
	}
	t0, okT0 := m.si.Constants[g0.Inputs[1]]
	t1, okT1 := m.si.Constants[g1.Inputs[1]]
	if !okT0 || !okT1 {
		return "", dead, false
	}
	i0, e0 := t0.AsInt64()
	i1, e1 := t1.AsInt64()
	if e0 != nil || e1 != nil || len(i0) != 1 || len(i1) != 1 || i0[0] != 0 || i1[0] != 1 || g0.Inputs[0] != g1.Inputs[0] {
		return "", dead, false
	}
	r3Idx, r3, ok := m.nodeFor(g0.Inputs[0], 2)
	if !ok || r3.OpType != "Reshape" {
		return "", dead, false
	}
	r3VI, ok := m.si.Values[g0.Inputs[0]]
	if !ok || len(r3VI.Shape) != 5 || r3VI.Shape[0] != shape[0] || r3VI.Shape[1] != shape[1] || r3VI.Shape[2] != shape[2] || r3VI.Shape[3] != shape[3] || r3VI.Shape[4] != shape[4] {
		return "", dead, false
	}
	return r3.Inputs[0], [3]int{g0Idx, g1Idx, r3Idx}, true
}

func (m *diffAttnMatcher) matchDiffAndLambda(diffName string, shape [5]int64) (smName string, lambda float32, dead []int, ok bool) {
	subIdx, subN, ok := m.nodeFor(diffName, 1)
	if !ok || subN.OpType != "Sub" || len(subN.Inputs) != 2 {
		return "", 0, nil, false
	}
	mulIdx, mulN, ok := m.nodeFor(subN.Inputs[1], 1)
	if !ok || mulN.OpType != "Mul" || len(mulN.Inputs) != 2 {
		return "", 0, nil, false
	}
	var p2Name string
	if lv, okL := getScalarConstF32(m.si, mulN.Inputs[0]); okL {
		lambda, p2Name = lv, mulN.Inputs[1]
	} else if lv, okL := getScalarConstF32(m.si, mulN.Inputs[1]); okL {
		lambda, p2Name = lv, mulN.Inputs[0]
	} else {
		return "", 0, nil, false
	}
	smName, gDead, ok := m.matchGatherPair(subN.Inputs[0], p2Name, shape)
	if !ok {
		return "", 0, nil, false
	}
	return smName, lambda, []int{subIdx, mulIdx, gDead[0], gDead[1], gDead[2]}, true
}

func (m *diffAttnMatcher) matchSoftmaxQK(smName string, B, S, H int64) (qRaw, kRaw, maskName string, dead []int, ok bool) {
	if prev, cIdx, okC := m.stepPastNoOpCast(smName); okC {
		smName, dead = prev, append(dead, cIdx)
	}
	smIdx, sm, ok := m.nodeFor(smName, 1)
	if !ok || sm.OpType != "Softmax" || len(sm.Inputs) < 1 || len(sm.Inputs) > 2 {
		return "", "", "", nil, false
	}
	qkName := sm.Inputs[0]
	if len(sm.Inputs) == 2 && sm.AttrInt(attrFusedMask, 0) != 0 {
		maskName = sm.Inputs[1]
		if mVI, okM := m.si.Values[maskName]; !okM || numElems(mVI.Shape) != B*S {
			return "", "", "", nil, false
		}
	}
	dead = append(dead, smIdx)
	if prev, cIdx, okC := m.stepPastNoOpCast(qkName); okC {
		qkName, dead = prev, append(dead, cIdx)
	}
	mm0Idx, mm0, ok := m.nodeFor(qkName, 1)
	if !ok || mm0.OpType != "MatMul" || len(mm0.Inputs) != 2 {
		return "", "", "", nil, false
	}
	var qDead, kDead [2]int
	qRaw, qDead, ok = m.matchReshapeTransposeInput(mm0.Inputs[0], [4]int64{0, 2, 1, 3}, [4]int64{B, S, 2 * H, 16})
	if !ok {
		return "", "", "", nil, false
	}
	kRaw, kDead, ok = m.matchReshapeTransposeInput(mm0.Inputs[1], [4]int64{0, 2, 3, 1}, [4]int64{B, S, 2 * H, 16})
	if !ok {
		return "", "", "", nil, false
	}
	return qRaw, kRaw, maskName, append(dead, mm0Idx, qDead[0], qDead[1], kDead[0], kDead[1]), true
}

func (m *diffAttnMatcher) matchSublnHead(inName string) (mm1 *onnx.Node, gamma, beta string, eps float32, dead [3]int, ok bool) {
	t3Idx, t3, ok := m.nodeFor(inName, 1)
	if !ok || t3.OpType != "Transpose" || !isPerm4(t3, 0, 2, 1, 3) {
		return nil, "", "", 0, dead, false
	}
	lnIdx, ln, ok := m.nodeFor(t3.Inputs[0], 1)
	if !ok || ln.OpType != "LayerNormalization" || len(ln.Inputs) != 3 || ln.AttrInt(attrFusedAdd, 0) != 0 {
		return nil, "", "", 0, dead, false
	}
	gamma, beta = ln.Inputs[1], ln.Inputs[2]
	gt, okG := m.si.Constants[gamma]
	bt, okB := m.si.Constants[beta]
	if !okG || !okB || gt.DataType != onnx.DTypeFloat || bt.DataType != onnx.DTypeFloat || gt.NumElements() != 32 || bt.NumElements() != 32 {
		return nil, "", "", 0, dead, false
	}
	mm1Idx, mm1, ok := m.nodeFor(ln.Inputs[0], 1)
	if !ok || mm1.OpType != "MatMul" || len(mm1.Inputs) != 2 {
		return nil, "", "", 0, dead, false
	}
	return mm1, gamma, beta, ln.AttrFloat("epsilon", 1e-5), [3]int{t3Idx, lnIdx, mm1Idx}, true
}

func (m *diffAttnMatcher) tryFuse(i int, n *onnx.Node) bool {
	if m.removed[i] || n.OpType != "Reshape" || len(n.Outputs) != 1 {
		return false
	}
	outVI, okO := m.si.Values[n.Outputs[0]]
	if !okO || outVI.DataType != onnx.DTypeFloat || len(outVI.Shape) != 3 {
		return false
	}
	B, S, C := outVI.Shape[0], outVI.Shape[1], outVI.Shape[2]
	if B < 1 || S < 1 || S > 128 || C%32 != 0 {
		return false
	}
	H := C / 32
	mm1, gamma, beta, eps, headDead, ok := m.matchSublnHead(n.Inputs[0])
	if !ok {
		return false
	}
	vRaw, vDead, ok := m.matchReshapeTransposeInput(mm1.Inputs[1], [4]int64{0, 2, 1, 3}, [4]int64{B, S, H, 32})
	if !ok {
		return false
	}
	smName, lambda, dDead, ok := m.matchDiffAndLambda(mm1.Inputs[0], [5]int64{B, H, 2, S, S})
	if !ok {
		return false
	}
	qRaw, kRaw, maskName, qkDead, ok := m.matchSoftmaxQK(smName, B, S, H)
	if !ok {
		return false
	}
	n.OpType = "FlashDiffAttn"
	n.Inputs = []string{qRaw, kRaw, vRaw, maskName, gamma, beta}
	if n.Attrs == nil {
		n.Attrs = make(map[string]*onnx.Attribute, 3)
	}
	n.Attrs[attrDiffEps] = &onnx.Attribute{Name: attrDiffEps, Type: onnx.AttrFloat, F: eps}
	n.Attrs[attrDiffHeads] = &onnx.Attribute{Name: attrDiffHeads, Type: onnx.AttrInt, I: H}
	n.Attrs[attrDiffLambda] = &onnx.Attribute{Name: attrDiffLambda, Type: onnx.AttrFloat, F: lambda}
	for _, di := range append([]int{headDead[0], headDead[1], headDead[2], vDead[0], vDead[1]}, append(dDead, qkDead...)...) {
		m.removed[di] = true
	}
	return true
}

func fuseFlashDiffAttn(g *onnx.Graph, si *onnx.ShapeInfo, stats *FusionStats) {
	byOut, _ := buildNodeIndex(g)
	m := diffAttnMatcher{g: g, si: si, uses: buildUseCounts(g), byOut: byOut, removed: make([]bool, len(g.Nodes))}
	for i, n := range g.Nodes {
		if m.tryFuse(i, n) {
			stats.FlashDiffAttn++
		}
	}
	stats.RemovedNodes += compactNodes(g, m.removed)
}

func fuseCSEAddConst(g *onnx.Graph, si *onnx.ShapeInfo, stats *FusionStats) {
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
			if _, okP := si.Values[prevOut]; okP {
				replaceTensorRefs(g, consumers, dupOut, prevOut, true)
				removed[i] = true
				stats.CSEAddConst++
			}
		} else {
			seen[k] = n.Outputs[0]
		}
	}
	stats.RemovedNodes += compactNodes(g, removed)
}
