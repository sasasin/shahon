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
	return &onnx.Tensor{
		Name:     name,
		DataType: onnx.DTypeFloat,
		Dims:     append([]int64(nil), shape...),
		RawData:  raw,
	}
}

// fuseTransformerSiblingMatMuls fuses multiple MatMul nodes sharing the exact same
// activation input A whose outputs feed FlashDiffAttn Q/K/V inputs exclusively
// (e.g. self_attn Q+K -> [M, 1024] and all 16 cross_attn V -> [M, 8192]).
// Zero copies are needed because FlashDiffAttn reads strided column slices directly.
func fuseTransformerSiblingMatMuls(g *onnx.Graph, si *onnx.ShapeInfo) int {
	uses := buildUseCounts(g)
	type slotRef struct {
		mmIdx    int
		attnIdx  int
		slot     int // 0=Q, 1=K, 2=V
		nDim     int64
		wName    string
		biasName string
	}
	attnByInput := make(map[string]slotRef)
	for i, n := range g.Nodes {
		if n.OpType != "FlashDiffAttn" || len(n.Inputs) < 3 {
			continue
		}
		for slot := 0; slot < 3; slot++ {
			inp := n.Inputs[slot]
			if inp == "" || uses[inp] != 1 {
				continue
			}
			// Do not double-rewrite an already strided input.
			if slot == 0 && n.AttrInt(attrDiffQStride, 0) != 0 {
				continue
			}
			if slot == 1 && n.AttrInt(attrDiffKStride, 0) != 0 {
				continue
			}
			if slot == 2 && n.AttrInt(attrDiffVStride, 0) != 0 {
				continue
			}
			attnByInput[inp] = slotRef{attnIdx: i, slot: slot}
		}
	}

	groups := make(map[string][]slotRef)
	var groupOrder []string
	for i, n := range g.Nodes {
		if n.OpType != "MatMul" || len(n.Inputs) < 2 || len(n.Outputs) != 1 {
			continue
		}
		if n.AttrInt(attrFusedAct, 0) != 0 || n.AttrInt(attrFusedRes, 0) != 0 {
			continue
		}
		out := n.Outputs[0]
		ref, ok := attnByInput[out]
		if !ok {
			continue
		}
		wName := n.Inputs[1]
		wConst, isConst := si.Constants[wName]
		if !isConst || wConst.DataType != onnx.DTypeFloat || len(wConst.Dims) != 2 {
			continue
		}
		bName := ""
		if len(n.Inputs) >= 3 && n.Inputs[2] != "" {
			if bc, okB := si.Constants[n.Inputs[2]]; !okB || bc.DataType != onnx.DTypeFloat {
				continue
			}
			bName = n.Inputs[2]
		}
		aVI, okA := si.Values[n.Inputs[0]]
		if !okA || aVI.DataType != onnx.DTypeFloat || len(aVI.Shape) < 2 {
			continue
		}
		nDim := wConst.Dims[1]
		if nDim%64 != 0 {
			continue
		}
		ref.mmIdx = i
		ref.nDim = nDim
		ref.wName = wName
		ref.biasName = bName
		in0 := n.Inputs[0]
		if _, seen := groups[in0]; !seen {
			groupOrder = append(groupOrder, in0)
		}
		groups[in0] = append(groups[in0], ref)
	}

	removed := make([]bool, len(g.Nodes))
	fusedCount := 0
	for _, in0 := range groupOrder {
		refs := groups[in0]
		if len(refs) < 2 {
			continue
		}
		// Ensure all weights share the same K and all siblings either have bias or not (mixed ok via zero-fill).
		w0 := si.Constants[refs[0].wName]
		kDim := w0.Dims[0]
		anyBias := false
		okGroup := true
		totalN := int64(0)
		for _, r := range refs {
			wc := si.Constants[r.wName]
			if wc.Dims[0] != kDim {
				okGroup = false
				break
			}
			if r.biasName != "" {
				bc := si.Constants[r.biasName]
				if bc.NumElements() != r.nDim {
					okGroup = false
					break
				}
				anyBias = true
			}
			totalN += r.nDim
		}
		if !okGroup {
			continue
		}
		// Pack concatenated [K, totalN] FP32 weights.
		wCat := make([]float32, int(kDim*totalN))
		bCat := []float32(nil)
		if anyBias {
			bCat = make([]float32, int(totalN))
		}
		colOff := int64(0)
		for _, r := range refs {
			ws, err := si.Constants[r.wName].AsFloat32()
			if err != nil {
				okGroup = false
				break
			}
			for k := int64(0); k < kDim; k++ {
				copy(wCat[k*totalN+colOff:k*totalN+colOff+r.nDim], ws[k*r.nDim:(k+1)*r.nDim])
			}
			if r.biasName != "" {
				bs, err := si.Constants[r.biasName].AsFloat32()
				if err != nil {
					okGroup = false
					break
				}
				copy(bCat[colOff:colOff+r.nDim], bs)
			}
			colOff += r.nDim
		}
		if !okGroup {
			continue
		}

		// Register fused weight, optional bias, and output shape.
		id := fusedCount
		wNewName := fmt.Sprintf("shahon_fused_qkv_w_%d", id)
		wTensor := makeConstFloatTensor(wNewName, []int64{kDim, totalN}, wCat)
		g.Initializers = append(g.Initializers, wTensor)
		si.Constants[wNewName] = wTensor
		si.Values[wNewName] = onnx.ValueInfo{Name: wNewName, DataType: onnx.DTypeFloat, Shape: []int64{kDim, totalN}}

		aShape := si.Values[in0].Shape
		outShape := append([]int64(nil), aShape[:len(aShape)-1]...)
		outShape = append(outShape, totalN)
		outNewName := fmt.Sprintf("shahon_fused_qkv_out_%d", id)
		si.Values[outNewName] = onnx.ValueInfo{Name: outNewName, DataType: onnx.DTypeFloat, Shape: outShape}

		mmInputs := []string{in0, wNewName}
		if anyBias {
			bNewName := fmt.Sprintf("shahon_fused_qkv_b_%d", id)
			bTensor := makeConstFloatTensor(bNewName, []int64{totalN}, bCat)
			g.Initializers = append(g.Initializers, bTensor)
			si.Constants[bNewName] = bTensor
			si.Values[bNewName] = onnx.ValueInfo{Name: bNewName, DataType: onnx.DTypeFloat, Shape: []int64{totalN}}
			mmInputs = append(mmInputs, bNewName)
		}

		// Place fused MatMul in the first sibling's slot and remove the rest.
		firstIdx := refs[0].mmIdx
		g.Nodes[firstIdx].Inputs = mmInputs
		g.Nodes[firstIdx].Outputs = []string{outNewName}
		colOff = 0
		for ri, r := range refs {
			if ri > 0 {
				removed[r.mmIdx] = true
			}
			attn := g.Nodes[r.attnIdx]
			attn.Inputs[r.slot] = outNewName
			switch r.slot {
			case 0:
				setNodeIntAttr(attn, attrDiffQCol, colOff)
				setNodeIntAttr(attn, attrDiffQStride, totalN)
			case 1:
				setNodeIntAttr(attn, attrDiffKCol, colOff)
				setNodeIntAttr(attn, attrDiffKStride, totalN)
			case 2:
				setNodeIntAttr(attn, attrDiffVCol, colOff)
				setNodeIntAttr(attn, attrDiffVStride, totalN)
			}
			colOff += r.nDim
		}
		fusedCount++
	}
	if fusedCount > 0 {
		compactNodes(g, removed)
	}
	return fusedCount
}

// fuseTransformerSwiGLUFFN fuses Transformer SwiGLU FFN pairs:
//   u = MatMul(x, W1[K, N], b1)          (attrFusedAct == 0)
//   g = SiLU(MatMul(x, Wg[K, N], bg))    (attrFusedAct == ActSiLU)
//   h = Mul(u, g)                        (either operand order)
// into one MatMul(x, [W1 | Wg], [b1 | bg]) -> ug + SwiGLUSplit(ug) -> h.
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
	for i, mul := range g.Nodes {
		if mul.OpType != "Mul" || len(mul.Inputs) != 2 || len(mul.Outputs) != 1 {
			continue
		}
		if mul.AttrInt(attrFusedAct, 0) != 0 {
			continue
		}
		aName, bName := mul.Inputs[0], mul.Inputs[1]
		if uses[aName] != 1 || uses[bName] != 1 {
			continue
		}
		ia, okA := byOut[aName]
		ib, okB := byOut[bName]
		if !okA || !okB || ia == ib || removed[ia] || removed[ib] {
			continue
		}
		na, nb := g.Nodes[ia], g.Nodes[ib]
		if na.OpType != "MatMul" || nb.OpType != "MatMul" {
			continue
		}
		if len(na.Inputs) < 2 || len(nb.Inputs) < 2 || na.Inputs[0] != nb.Inputs[0] {
			continue
		}
		if na.AttrInt(attrFusedRes, 0) != 0 || nb.AttrInt(attrFusedRes, 0) != 0 {
			continue
		}
		// Orient so nU has act=0 and nG has act=ActSiLU (1).
		uIdx, gIdx := ia, ib
		nU, nG := na, nb
		if nU.AttrInt(attrFusedAct, 0) == 1 && nG.AttrInt(attrFusedAct, 0) == 0 {
			uIdx, gIdx = ib, ia
			nU, nG = nb, na
		}
		if nU.AttrInt(attrFusedAct, 0) != 0 || nG.AttrInt(attrFusedAct, 0) != 1 {
			continue
		}
		wU, okWU := si.Constants[nU.Inputs[1]]
		wG, okWG := si.Constants[nG.Inputs[1]]
		if !okWU || !okWG || wU.DataType != onnx.DTypeFloat || wG.DataType != onnx.DTypeFloat {
			continue
		}
		if len(wU.Dims) != 2 || len(wG.Dims) != 2 || wU.Dims[0] != wG.Dims[0] || wU.Dims[1] != wG.Dims[1] {
			continue
		}
		kDim, nDim := wU.Dims[0], wU.Dims[1]
		if nDim <= 0 || nDim%4 != 0 {
			continue
		}
		var bUName, bGName string
		if len(nU.Inputs) >= 3 && nU.Inputs[2] != "" {
			bc, ok := si.Constants[nU.Inputs[2]]
			if !ok || bc.DataType != onnx.DTypeFloat || bc.NumElements() != nDim {
				continue
			}
			bUName = nU.Inputs[2]
		}
		if len(nG.Inputs) >= 3 && nG.Inputs[2] != "" {
			bc, ok := si.Constants[nG.Inputs[2]]
			if !ok || bc.DataType != onnx.DTypeFloat || bc.NumElements() != nDim {
				continue
			}
			bGName = nG.Inputs[2]
		}
		aVI, okAVI := si.Values[nU.Inputs[0]]
		if !okAVI || aVI.DataType != onnx.DTypeFloat || len(aVI.Shape) < 2 {
			continue
		}

		wsU, errU := wU.AsFloat32()
		wsG, errG := wG.AsFloat32()
		if errU != nil || errG != nil {
			continue
		}
		totalN := nDim * 2
		wCat := make([]float32, int(kDim*totalN))
		for k := int64(0); k < kDim; k++ {
			copy(wCat[k*totalN:k*totalN+nDim], wsU[k*nDim:(k+1)*nDim])
			copy(wCat[k*totalN+nDim:(k+1)*totalN], wsG[k*nDim:(k+1)*nDim])
		}
		anyBias := bUName != "" || bGName != ""
		var bCat []float32
		if anyBias {
			bCat = make([]float32, int(totalN))
			if bUName != "" {
				bs, err := si.Constants[bUName].AsFloat32()
				if err != nil {
					continue
				}
				copy(bCat[:nDim], bs)
			}
			if bGName != "" {
				bs, err := si.Constants[bGName].AsFloat32()
				if err != nil {
					continue
				}
				copy(bCat[nDim:], bs)
			}
		}

		id := fusedCount
		wNewName := fmt.Sprintf("shahon_fused_ffn_w_%d", id)
		wTensor := makeConstFloatTensor(wNewName, []int64{kDim, totalN}, wCat)
		g.Initializers = append(g.Initializers, wTensor)
		si.Constants[wNewName] = wTensor
		si.Values[wNewName] = onnx.ValueInfo{Name: wNewName, DataType: onnx.DTypeFloat, Shape: []int64{kDim, totalN}}

		ugShape := append([]int64(nil), aVI.Shape[:len(aVI.Shape)-1]...)
		ugShape = append(ugShape, totalN)
		ugName := fmt.Sprintf("shahon_fused_ffn_ug_%d", id)
		si.Values[ugName] = onnx.ValueInfo{Name: ugName, DataType: onnx.DTypeFloat, Shape: ugShape}

		mmInputs := []string{nU.Inputs[0], wNewName}
		if anyBias {
			bNewName := fmt.Sprintf("shahon_fused_ffn_b_%d", id)
			bTensor := makeConstFloatTensor(bNewName, []int64{totalN}, bCat)
			g.Initializers = append(g.Initializers, bTensor)
			si.Constants[bNewName] = bTensor
			si.Values[bNewName] = onnx.ValueInfo{Name: bNewName, DataType: onnx.DTypeFloat, Shape: []int64{totalN}}
			mmInputs = append(mmInputs, bNewName)
		}

		// Keep fused MatMul in the earlier producer's slot (guaranteed before mul).
		keepIdx, dropIdx := uIdx, gIdx
		if gIdx < uIdx {
			keepIdx, dropIdx = gIdx, uIdx
		}
		kept := g.Nodes[keepIdx]
		kept.OpType = "MatMul"
		kept.Inputs = mmInputs
		kept.Outputs = []string{ugName}
		delete(kept.Attrs, attrFusedAct)
		removed[dropIdx] = true

		// Replace Mul with SwiGLUSplit in place (preserving output name h).
		mul.OpType = "SwiGLUSplit"
		mul.Inputs = []string{ugName}
		fusedCount++
		_ = i
	}
	if fusedCount > 0 {
		compactNodes(g, removed)
	}
	return fusedCount
}
