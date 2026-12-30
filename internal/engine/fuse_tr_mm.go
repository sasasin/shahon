package engine

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/sasasin/ftcn-ocr/internal/onnx"
)

const (
	attrDiffQCol    = "ftcn_q_col"
	attrDiffQStride = "ftcn_q_stride"
	attrDiffKCol    = "ftcn_k_col"
	attrDiffKStride = "ftcn_k_stride"
	attrDiffVCol    = "ftcn_v_col"
	attrDiffVStride = "ftcn_v_stride"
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
		wNewName := fmt.Sprintf("ftcn_fused_qkv_w_%d", id)
		wTensor := makeConstFloatTensor(wNewName, []int64{kDim, totalN}, wCat)
		g.Initializers = append(g.Initializers, wTensor)
		si.Constants[wNewName] = wTensor
		si.Values[wNewName] = onnx.ValueInfo{Name: wNewName, DataType: onnx.DTypeFloat, Shape: []int64{kDim, totalN}}

		aShape := si.Values[in0].Shape
		outShape := append([]int64(nil), aShape[:len(aShape)-1]...)
		outShape = append(outShape, totalN)
		outNewName := fmt.Sprintf("ftcn_fused_qkv_out_%d", id)
		si.Values[outNewName] = onnx.ValueInfo{Name: outNewName, DataType: onnx.DTypeFloat, Shape: outShape}

		mmInputs := []string{in0, wNewName}
		if anyBias {
			bNewName := fmt.Sprintf("ftcn_fused_qkv_b_%d", id)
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
