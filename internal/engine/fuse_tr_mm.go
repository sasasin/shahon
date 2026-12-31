package engine

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/sasasin/shahon/internal/onnx"
)

const (
	attrDiffQCol    = "shahon_q_col"
	attrDiffQStride = "shahon_q_stride"
	attrDiffKCol    = "shahon_k_col"
	attrDiffKStride = "shahon_k_stride"
	attrDiffVCol    = "shahon_v_col"
	attrDiffVStride = "shahon_v_stride"
)

func setNodeIntAttr(n *onnx.Node, name string, val int64) {
	if n.Attrs == nil {
		n.Attrs = make(map[string]*onnx.Attribute, 2)
	}
	n.Attrs[name] = &onnx.Attribute{Name: name, Type: onnx.AttrInt, I: val}
}

func makeConstFloatTensor(name string, shape []int64, data []float32) *onnx.Tensor {
	raw := make([]byte, len(data)*4)
	for i, v := range data {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
	}
	return &onnx.Tensor{Name: name, DataType: onnx.DTypeFloat, Dims: append([]int64(nil), shape...), RawData: raw}
}

type siblingMMRef struct {
	mmIdx    int
	attnIdx  int
	slot     int
	nDim     int64
	wName    string
	biasName string
}

func indexAttnInputs(g *onnx.Graph, uses map[string]int) map[string]siblingMMRef {
	attnByInput := make(map[string]siblingMMRef)
	strideAttrs := [3]string{attrDiffQStride, attrDiffKStride, attrDiffVStride}
	for i, n := range g.Nodes {
		if n.OpType != "FlashDiffAttn" || len(n.Inputs) < 3 {
			continue
		}
		for slot := range 3 {
			inp := n.Inputs[slot]
			if inp != "" && uses[inp] == 1 && n.AttrInt(strideAttrs[slot], 0) == 0 {
				attnByInput[inp] = siblingMMRef{attnIdx: i, slot: slot}
			}
		}
	}
	return attnByInput
}

func collectSiblingMMGroups(g *onnx.Graph, si *onnx.ShapeInfo, attnByInput map[string]siblingMMRef) (map[string][]siblingMMRef, []string) {
	groups := make(map[string][]siblingMMRef)
	var order []string
	for i, n := range g.Nodes {
		if n.OpType != "MatMul" || len(n.Inputs) < 2 || len(n.Outputs) != 1 {
			continue
		}
		if n.AttrInt(attrFusedAct, 0) != 0 || n.AttrInt(attrFusedRes, 0) != 0 {
			continue
		}
		ref, ok := attnByInput[n.Outputs[0]]
		if !ok {
			continue
		}
		wConst, isConst := si.Constants[n.Inputs[1]]
		if !isConst || wConst.DataType != onnx.DTypeFloat || len(wConst.Dims) != 2 || wConst.Dims[1]%64 != 0 {
			continue
		}
		bName := ""
		if len(n.Inputs) >= 3 && n.Inputs[2] != "" {
			if bc, okB := si.Constants[n.Inputs[2]]; !okB || bc.DataType != onnx.DTypeFloat {
				continue
			}
			bName = n.Inputs[2]
		}
		if aVI, okA := si.Values[n.Inputs[0]]; !okA || aVI.DataType != onnx.DTypeFloat || len(aVI.Shape) < 2 {
			continue
		}
		ref.mmIdx, ref.nDim, ref.wName, ref.biasName = i, wConst.Dims[1], n.Inputs[1], bName
		if _, seen := groups[n.Inputs[0]]; !seen {
			order = append(order, n.Inputs[0])
		}
		groups[n.Inputs[0]] = append(groups[n.Inputs[0]], ref)
	}
	return groups, order
}

func packSiblingWeights(si *onnx.ShapeInfo, refs []siblingMMRef) (kDim, totalN int64, wCat, bCat []float32, anyBias, ok bool) {
	kDim = si.Constants[refs[0].wName].Dims[0]
	for _, r := range refs {
		if si.Constants[r.wName].Dims[0] != kDim {
			return 0, 0, nil, nil, false, false
		}
		if r.biasName != "" {
			if si.Constants[r.biasName].NumElements() != r.nDim {
				return 0, 0, nil, nil, false, false
			}
			anyBias = true
		}
		totalN += r.nDim
	}
	wCat = make([]float32, int(kDim*totalN))
	if anyBias {
		bCat = make([]float32, int(totalN))
	}
	colOff := int64(0)
	for _, r := range refs {
		ws, err := si.Constants[r.wName].AsFloat32()
		if err != nil {
			return 0, 0, nil, nil, false, false
		}
		for k := range kDim {
			copy(wCat[k*totalN+colOff:k*totalN+colOff+r.nDim], ws[k*r.nDim:(k+1)*r.nDim])
		}
		if r.biasName != "" {
			bs, err := si.Constants[r.biasName].AsFloat32()
			if err != nil {
				return 0, 0, nil, nil, false, false
			}
			copy(bCat[colOff:colOff+r.nDim], bs)
		}
		colOff += r.nDim
	}
	return kDim, totalN, wCat, bCat, anyBias, true
}

func registerConstInit(g *onnx.Graph, si *onnx.ShapeInfo, name string, dims []int64, data []float32) {
	t := makeConstFloatTensor(name, dims, data)
	g.Initializers = append(g.Initializers, t)
	si.Constants[name] = t
	si.Values[name] = onnx.ValueInfo{Name: name, DataType: onnx.DTypeFloat, Shape: dims}
}

func fuseTransformerSiblingMatMuls(g *onnx.Graph, si *onnx.ShapeInfo) int {
	groups, order := collectSiblingMMGroups(g, si, indexAttnInputs(g, buildUseCounts(g)))
	removed := make([]bool, len(g.Nodes))
	colAttrs := [3]string{attrDiffQCol, attrDiffKCol, attrDiffVCol}
	strideAttrs := [3]string{attrDiffQStride, attrDiffKStride, attrDiffVStride}
	fusedCount := 0
	for _, in0 := range order {
		refs := groups[in0]
		if len(refs) < 2 {
			continue
		}
		kDim, totalN, wCat, bCat, anyBias, ok := packSiblingWeights(si, refs)
		if !ok {
			continue
		}
		wNewName := fmt.Sprintf("shahon_fused_qkv_w_%d", fusedCount)
		registerConstInit(g, si, wNewName, []int64{kDim, totalN}, wCat)
		outShape := append(append([]int64(nil), si.Values[in0].Shape[:len(si.Values[in0].Shape)-1]...), totalN)
		outNewName := fmt.Sprintf("shahon_fused_qkv_out_%d", fusedCount)
		si.Values[outNewName] = onnx.ValueInfo{Name: outNewName, DataType: onnx.DTypeFloat, Shape: outShape}
		mmInputs := []string{in0, wNewName}
		if anyBias {
			bNewName := fmt.Sprintf("shahon_fused_qkv_b_%d", fusedCount)
			registerConstInit(g, si, bNewName, []int64{totalN}, bCat)
			mmInputs = append(mmInputs, bNewName)
		}
		g.Nodes[refs[0].mmIdx].Inputs = mmInputs
		g.Nodes[refs[0].mmIdx].Outputs = []string{outNewName}
		colOff := int64(0)
		for ri, r := range refs {
			if ri > 0 {
				removed[r.mmIdx] = true
			}
			attn := g.Nodes[r.attnIdx]
			attn.Inputs[r.slot] = outNewName
			setNodeIntAttr(attn, colAttrs[r.slot], colOff)
			setNodeIntAttr(attn, strideAttrs[r.slot], totalN)
			colOff += r.nDim
		}
		fusedCount++
	}
	if fusedCount > 0 {
		compactNodes(g, removed)
	}
	return fusedCount
}

type swiGLUPair struct {
	uIdx, gIdx     int
	nU, nG         *onnx.Node
	kDim, nDim     int64
	bUName, bGName string
}

func validSwiGLUWeights(si *onnx.ShapeInfo, nU, nG *onnx.Node) (kDim, nDim int64, ok bool) {
	wU, okWU := si.Constants[nU.Inputs[1]]
	wG, okWG := si.Constants[nG.Inputs[1]]
	if !okWU || !okWG || wU.DataType != onnx.DTypeFloat || wG.DataType != onnx.DTypeFloat {
		return 0, 0, false
	}
	if len(wU.Dims) != 2 || len(wG.Dims) != 2 || wU.Dims[0] != wG.Dims[0] || wU.Dims[1] != wG.Dims[1] || wU.Dims[1] <= 0 || wU.Dims[1]%4 != 0 {
		return 0, 0, false
	}
	return wU.Dims[0], wU.Dims[1], true
}

func orientSwiGLUPair(na, nb *onnx.Node, ia, ib int) (swiGLUPair, bool) {
	if na.OpType != "MatMul" || nb.OpType != "MatMul" || len(na.Inputs) < 2 || len(nb.Inputs) < 2 || na.Inputs[0] != nb.Inputs[0] {
		return swiGLUPair{}, false
	}
	if na.AttrInt(attrFusedRes, 0) != 0 || nb.AttrInt(attrFusedRes, 0) != 0 {
		return swiGLUPair{}, false
	}
	p := swiGLUPair{uIdx: ia, gIdx: ib, nU: na, nG: nb}
	if p.nU.AttrInt(attrFusedAct, 0) == 1 && p.nG.AttrInt(attrFusedAct, 0) == 0 {
		p.uIdx, p.gIdx, p.nU, p.nG = ib, ia, nb, na
	}
	return p, p.nU.AttrInt(attrFusedAct, 0) == 0 && p.nG.AttrInt(attrFusedAct, 0) == 1
}

func matchSwiGLUPair(g *onnx.Graph, si *onnx.ShapeInfo, uses map[string]int, byOut map[string]int, removed []bool, mul *onnx.Node) (swiGLUPair, bool) {
	if mul.OpType != "Mul" || len(mul.Inputs) != 2 || len(mul.Outputs) != 1 || mul.AttrInt(attrFusedAct, 0) != 0 {
		return swiGLUPair{}, false
	}
	aName, bName := mul.Inputs[0], mul.Inputs[1]
	ia, okA := byOut[aName]
	ib, okB := byOut[bName]
	if uses[aName] != 1 || uses[bName] != 1 || !okA || !okB || ia == ib || removed[ia] || removed[ib] {
		return swiGLUPair{}, false
	}
	p, ok := orientSwiGLUPair(g.Nodes[ia], g.Nodes[ib], ia, ib)
	if !ok {
		return swiGLUPair{}, false
	}
	if p.kDim, p.nDim, ok = validSwiGLUWeights(si, p.nU, p.nG); !ok {
		return swiGLUPair{}, false
	}
	p.bUName, okA = validOptionalBias(si, p.nU, p.nDim)
	p.bGName, okB = validOptionalBias(si, p.nG, p.nDim)
	aVI, okAVI := si.Values[p.nU.Inputs[0]]
	return p, okA && okB && okAVI && aVI.DataType == onnx.DTypeFloat && len(aVI.Shape) >= 2
}

func validOptionalBias(si *onnx.ShapeInfo, n *onnx.Node, nDim int64) (string, bool) {
	if len(n.Inputs) < 3 || n.Inputs[2] == "" {
		return "", true
	}
	bc, ok := si.Constants[n.Inputs[2]]
	if !ok || bc.DataType != onnx.DTypeFloat || bc.NumElements() != nDim {
		return "", false
	}
	return n.Inputs[2], true
}

func packSwiGLUWeights(si *onnx.ShapeInfo, p swiGLUPair) (wCat, bCat []float32, anyBias, ok bool) {
	wsU, errU := si.Constants[p.nU.Inputs[1]].AsFloat32()
	wsG, errG := si.Constants[p.nG.Inputs[1]].AsFloat32()
	if errU != nil || errG != nil {
		return nil, nil, false, false
	}
	totalN := p.nDim * 2
	wCat = make([]float32, int(p.kDim*totalN))
	for k := range p.kDim {
		copy(wCat[k*totalN:k*totalN+p.nDim], wsU[k*p.nDim:(k+1)*p.nDim])
		copy(wCat[k*totalN+p.nDim:(k+1)*totalN], wsG[k*p.nDim:(k+1)*p.nDim])
	}
	if p.bUName == "" && p.bGName == "" {
		return wCat, nil, false, true
	}
	bCat = make([]float32, int(totalN))
	if p.bUName != "" {
		bs, err := si.Constants[p.bUName].AsFloat32()
		if err != nil {
			return nil, nil, false, false
		}
		copy(bCat[:p.nDim], bs)
	}
	if p.bGName != "" {
		bs, err := si.Constants[p.bGName].AsFloat32()
		if err != nil {
			return nil, nil, false, false
		}
		copy(bCat[p.nDim:], bs)
	}
	return wCat, bCat, true, true
}

func fuseTransformerSwiGLUFFN(g *onnx.Graph, si *onnx.ShapeInfo) int {
	uses := buildUseCounts(g)
	byOut := make(map[string]int, len(g.Nodes))
	for i, n := range g.Nodes {
		if len(n.Outputs) == 1 && n.Outputs[0] != "" {
			byOut[n.Outputs[0]] = i
		}
	}
	removed := make([]bool, len(g.Nodes))
	fusedCount := 0
	for _, mul := range g.Nodes {
		p, ok := matchSwiGLUPair(g, si, uses, byOut, removed, mul)
		if !ok {
			continue
		}
		wCat, bCat, anyBias, okP := packSwiGLUWeights(si, p)
		if !okP {
			continue
		}
		totalN := p.nDim * 2
		wNewName := fmt.Sprintf("shahon_fused_ffn_w_%d", fusedCount)
		registerConstInit(g, si, wNewName, []int64{p.kDim, totalN}, wCat)
		aShape := si.Values[p.nU.Inputs[0]].Shape
		ugShape := append(append([]int64(nil), aShape[:len(aShape)-1]...), totalN)
		ugName := fmt.Sprintf("shahon_fused_ffn_ug_%d", fusedCount)
		si.Values[ugName] = onnx.ValueInfo{Name: ugName, DataType: onnx.DTypeFloat, Shape: ugShape}
		mmInputs := []string{p.nU.Inputs[0], wNewName}
		if anyBias {
			bNewName := fmt.Sprintf("shahon_fused_ffn_b_%d", fusedCount)
			registerConstInit(g, si, bNewName, []int64{totalN}, bCat)
			mmInputs = append(mmInputs, bNewName)
		}
		keepIdx, dropIdx := p.uIdx, p.gIdx
		if p.gIdx < p.uIdx {
			keepIdx, dropIdx = p.gIdx, p.uIdx
		}
		kept := g.Nodes[keepIdx]
		kept.OpType, kept.Inputs, kept.Outputs = "MatMul", mmInputs, []string{ugName}
		delete(kept.Attrs, attrFusedAct)
		removed[dropIdx] = true
		mul.OpType, mul.Inputs = "SwiGLUSplit", []string{ugName}
		fusedCount++
	}
	if fusedCount > 0 {
		compactNodes(g, removed)
	}
	return fusedCount
}
