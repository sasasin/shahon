package engine

import (
	"github.com/sasasin/shahon/internal/onnx"
)

func isChanMulShape(aSh, bSh []int64) (c, hw uint32, swap bool, ok bool) {
	if len(aSh) == 4 && len(bSh) == 4 && aSh[0] == bSh[0] && aSh[0] >= 1 && aSh[1] == bSh[1] && aSh[1] > 1 {
		if bSh[2] == 1 && bSh[3] == 1 && aSh[2]*aSh[3] > 1 {
			return uint32(aSh[1]), uint32(aSh[2] * aSh[3]), false, true
		}
		if aSh[2] == 1 && aSh[3] == 1 && bSh[2]*bSh[3] > 1 {
			return uint32(bSh[1]), uint32(bSh[2] * bSh[3]), true, true
		}
	}
	return 0, 0, false, false
}

// tensorElemBytes returns 2 for FP16 intermediate tensors, otherwise dtypeBytes(vi.DataType).
func tensorElemBytes(tensorF16 map[string]bool, name string, dt onnx.DataType) int64 {
	if tensorF16 != nil && tensorF16[name] {
		return 2
	}
	return dtypeBytes(dt)
}

func convStridePad0(n *onnx.Node) (sH, pT int64) {
	sH = 1
	if st := n.AttrInts("strides"); len(st) >= 1 {
		sH = st[0]
	}
	if pd := n.AttrInts("pads"); len(pd) >= 1 {
		pT = pd[0]
	}
	return sH, pT
}

type f16Planner struct {
	si        *onnx.ShapeInfo
	isInit    map[string]bool
	graphIns  map[string]bool
	graphOuts map[string]bool
	f16       map[string]bool
}

func (p *f16Planner) clear(name string) bool {
	if p.f16[name] {
		delete(p.f16, name)
		return true
	}
	return false
}

func (p *f16Planner) syncPair(a, b string) bool {
	if p.f16[a] == p.f16[b] {
		return false
	}
	c1 := p.clear(a)
	c2 := p.clear(b)
	return c1 || c2
}

func (p *f16Planner) isEligibleIntermediate(name string) (onnx.ValueInfo, bool) {
	if name == "" || p.isInit[name] || p.graphIns[name] || p.graphOuts[name] {
		return onnx.ValueInfo{}, false
	}
	vi, ok := p.si.Values[name]
	return vi, ok && vi.DataType == onnx.DTypeFloat
}

func (p *f16Planner) canMarkConvF16(n *onnx.Node, outVI onnx.ValueInfo) bool {
	xVI, wVI := p.si.Values[n.Inputs[0]], p.si.Values[n.Inputs[1]]
	if len(xVI.Shape) != 4 || len(wVI.Shape) != 4 {
		return false
	}
	group, cin, iH, iW := n.AttrInt("group", 1), xVI.Shape[1], xVI.Shape[2], xVI.Shape[3]
	cout, kH, kW, oH, oW := wVI.Shape[0], wVI.Shape[2], wVI.Shape[3], outVI.Shape[2], outVI.Shape[3]
	sH, pT := convStridePad0(n)
	switch {
	case group == 1 && kH == 1 && kW == 1 && oH*oW > 1 && (oH*oW)%8 == 0 && cout%2 == 0:
		return n.AttrInt(attrFusedRes, 0) == 0
	case group == cin && cin == cout && kH == 3 && kW == 3 && sH == 1 && pT == 1 && oH == iH && oW == iW && iH >= 24 && iW >= 24 && iW%2 == 0:
		return true
	case group == 1 && kH == 3 && kW == 3:
		return isWinogradF2x2Eligible(n, xVI, wVI, outVI) && oW%2 == 0 && n.AttrInt(attrFusedRes, 0) == 0
	}
	return false
}

func (p *f16Planner) markInitialNode(n *onnx.Node) {
	if len(n.Outputs) != 1 {
		return
	}
	outVI, ok := p.isEligibleIntermediate(n.Outputs[0])
	if !ok || len(outVI.Shape) != 4 || outVI.Shape[0] < 1 {
		return
	}
	switch n.OpType {
	case "Conv":
		if p.canMarkConvF16(n, outVI) {
			p.f16[n.Outputs[0]] = true
		}
	case "BatchNormalization":
		if (outVI.Shape[2]*outVI.Shape[3])%8 == 0 {
			p.f16[n.Outputs[0]] = true
		}
	case "Mul":
		if _, hw, _, okM := isChanMulShape(p.si.Values[n.Inputs[0]].Shape, p.si.Values[n.Inputs[1]].Shape); okM && hw%8 == 0 {
			p.f16[n.Outputs[0]] = true
		}
	case "Resize":
		if outVI.Shape[3]%2 == 0 {
			p.f16[n.Outputs[0]] = true
		}
	case "Concat":
		if n.AttrInt("axis", 0) == 1 && p.allInputsAligned8(n.Inputs) {
			p.f16[n.Outputs[0]] = true
		}
	}
}

func (p *f16Planner) markInitial(g *onnx.Graph, allowSwiGLUF16 bool) {
	if allowSwiGLUF16 {
		for _, n := range g.Nodes {
			if n.OpType != "SwiGLUSplit" || len(n.Outputs) != 1 {
				continue
			}
			outVI, ok := p.isEligibleIntermediate(n.Outputs[0])
			if ok && len(outVI.Shape) >= 2 && outVI.Shape[len(outVI.Shape)-1] > 0 && outVI.Shape[len(outVI.Shape)-1]%32 == 0 {
				p.f16[n.Outputs[0]] = true
			}
		}
	}
	for _, n := range g.Nodes {
		p.markInitialNode(n)
	}
}

func (p *f16Planner) allInputsAligned8(inputs []string) bool {
	for _, inp := range inputs {
		inVI, ok := p.si.Values[inp]
		if !ok || inVI.DataType != onnx.DTypeFloat || numElems(inVI.Shape)%8 != 0 {
			return false
		}
	}
	return true
}

func (p *f16Planner) clearPair(a, b string) bool {
	c1 := p.clear(a)
	c2 := p.clear(b)
	return c1 || c2
}

func (p *f16Planner) narrowConv1x1(xName, outName string, cin, cout, oHW int64, syncRes func() bool) bool {
	if oHW <= 1 {
		return p.clearPair(xName, outName)
	}
	changed := false
	if cin%32 != 0 || oHW%8 != 0 || cout%2 != 0 {
		changed = p.clear(xName)
	}
	return syncRes() || changed
}

func (p *f16Planner) narrowConv(n *onnx.Node, outName string) bool {
	xName := n.Inputs[0]
	xVI, wVI, outVI := p.si.Values[xName], p.si.Values[n.Inputs[1]], p.si.Values[outName]
	group, cin, iH, iW := n.AttrInt("group", 1), xVI.Shape[1], xVI.Shape[2], xVI.Shape[3]
	cout, kH, kW, oH, oW := wVI.Shape[0], wVI.Shape[2], wVI.Shape[3], outVI.Shape[2], outVI.Shape[3]
	sH, pT := convStridePad0(n)
	resName := ""
	if n.AttrInt(attrFusedRes, 0) != 0 && len(n.Inputs) >= 4 {
		resName = n.Inputs[3]
	}
	syncRes := func() bool {
		if resName == "" {
			return false
		}
		return p.syncPair(outName, resName)
	}
	switch {
	case group == 1 && kH == 1 && kW == 1:
		return p.narrowConv1x1(xName, outName, cin, cout, oH*oW, syncRes)
	case group == cin && cin == cout && kH == 3 && kW == 3:
		elig := sH == 1 && pT == 1 && oH == iH && oW == iW && iH >= 24 && iW >= 24 && iW%2 == 0
		if !elig || p.f16[xName] != p.f16[outName] {
			return p.clearPair(xName, outName)
		}
		return false
	case group == 1 && kH == 3 && kW == 3:
		return p.narrowConv3x3(n, xName, outName, syncRes)
	default:
		return p.clearPair(xName, outName)
	}
}

func (p *f16Planner) narrowConv3x3(n *onnx.Node, xName, outName string, syncRes func() bool) bool {
	xVI, wVI, outVI := p.si.Values[xName], p.si.Values[n.Inputs[1]], p.si.Values[outName]
	cin, iH, iW := xVI.Shape[1], xVI.Shape[2], xVI.Shape[3]
	cout, oH, oW := wVI.Shape[0], outVI.Shape[2], outVI.Shape[3]
	sH, pT := convStridePad0(n)
	if isWinogradF2x2Eligible(n, xVI, wVI, outVI) {
		return syncRes()
	}
	if cout <= 8 {
		changed := p.clear(outName)
		if sH != 1 || pT != 1 || oH != iH || oW != iW {
			changed = p.clear(xName) || changed
		}
		return changed
	}
	changed := false
	tileMode, splitK := chooseConv3x3Plan(uint32(cout), uint32(oH*oW), uint32(alignUpInt(int(cin), 32)))
	if splitK == 1 {
		xf, yf := p.f16[xName], p.f16[outName]
		ok := (!xf && !yf) || (xf && yf) || (!xf && yf && tileMode == 0)
		if !ok {
			c1 := p.clear(xName)
			c2 := p.clear(outName)
			changed = c1 || c2
		}
	}
	return syncRes() || changed
}

func (p *f16Planner) clearAll(inputs []string, outName string) bool {
	changed := false
	for _, inp := range inputs {
		if inp != "" && p.clear(inp) {
			changed = true
		}
	}
	if outName != "" && p.clear(outName) {
		changed = true
	}
	return changed
}

func (p *f16Planner) narrowNode(n *onnx.Node) bool {
	outName := ""
	if len(n.Outputs) == 1 {
		outName = n.Outputs[0]
	}
	switch n.OpType {
	case "Conv":
		return p.narrowConv(n, outName)
	case "BatchNormalization":
		if p.f16[n.Inputs[0]] && !p.f16[outName] {
			return p.clear(n.Inputs[0])
		}
	case "Mul":
		aName, bName := n.Inputs[0], n.Inputs[1]
		if _, hw, swap, ok := isChanMulShape(p.si.Values[aName].Shape, p.si.Values[bName].Shape); ok && hw%8 == 0 {
			xName, sName := aName, bName
			if swap {
				xName, sName = bName, aName
			}
			c1 := p.clear(sName)
			c2 := p.syncPair(xName, outName)
			return c1 || c2
		}
		return p.clearAll(n.Inputs, outName)
	case "ReduceMean":
		c1 := p.clear(outName)
		xVI := p.si.Values[n.Inputs[0]]
		if len(xVI.Shape) != 4 || (xVI.Shape[2]*xVI.Shape[3])%8 != 0 {
			return p.clear(n.Inputs[0]) || c1
		}
		return c1
	case "Resize":
		return p.syncPair(n.Inputs[0], outName)
	case "Concat":
		allF16 := p.f16[outName]
		for _, inp := range n.Inputs {
			allF16 = allF16 && p.f16[inp]
		}
		if !allF16 {
			return p.clearAll(n.Inputs, outName)
		}
	case "SwiGLUSplit":
		return p.clear(n.Inputs[0])
	case "MatMul":
		return p.narrowMatMul(n, outName)
	default:
		return p.clearAll(n.Inputs, outName)
	}
	return false
}

func (p *f16Planner) narrowMatMul(n *onnx.Node, outName string) bool {
	changed := false
	for ii, inp := range n.Inputs {
		if inp == "" {
			continue
		}
		if ii == 0 {
			if aVI, okA := p.si.Values[inp]; okA && len(aVI.Shape) >= 2 && aVI.Shape[len(aVI.Shape)-1]%32 == 0 {
				continue
			}
		}
		if p.clear(inp) {
			changed = true
		}
	}
	if outName != "" && p.clear(outName) {
		changed = true
	}
	return changed
}

// planTensorF16 computes the maximal safe set of intermediate FP32 tensors that can be stored
// as packed FP16 in the activation arena (internal math in every kernel remains FP32).
// Returns nil when useCoopF16 is false so PrecisionFP32 stays 100% untouched.
func planTensorF16(g *onnx.Graph, si *onnx.ShapeInfo, useCoopF16 bool, allowSwiGLUF16 bool) map[string]bool {
	if !useCoopF16 {
		return nil
	}
	p := f16Planner{
		si:        si,
		isInit:    make(map[string]bool, len(g.Initializers)),
		graphIns:  make(map[string]bool, len(g.Inputs)),
		graphOuts: make(map[string]bool, len(g.Outputs)),
		f16:       make(map[string]bool, len(g.Nodes)),
	}
	for _, init := range g.Initializers {
		p.isInit[init.Name] = true
	}
	for _, inp := range g.Inputs {
		p.graphIns[inp.Name] = true
	}
	for _, out := range g.Outputs {
		p.graphOuts[out.Name] = true
	}
	p.markInitial(g, allowSwiGLUF16)
	for changed := true; changed; {
		changed = false
		for _, n := range g.Nodes {
			if p.narrowNode(n) {
				changed = true
			}
		}
	}
	return p.f16
}
