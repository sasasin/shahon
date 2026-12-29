package onnx

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
)

// FoldConstants evaluates nodes whose inputs are all compile-time constants and replaces
// them with initializers. It returns the number of eliminated nodes.
func FoldConstants(g *Graph) (int, error) {
	consts := make(map[string]*Tensor, len(g.Initializers))
	for _, t := range g.Initializers {
		consts[t.Name] = t
	}
	outNames := make(map[string]bool, len(g.Outputs))
	for _, o := range g.Outputs {
		outNames[o.Name] = true
	}

	folded := 0
	newNodes := make([]*Node, 0, len(g.Nodes))

	for _, n := range g.Nodes {
		if len(n.Outputs) != 1 || n.Outputs[0] == "" || outNames[n.Outputs[0]] {
			newNodes = append(newNodes, n)
			continue
		}
		if n.OpType == "Constant" {
			t, err := constantFromNode(n)
			if err != nil {
				return folded, err
			}
			consts[t.Name] = t
			g.Initializers = append(g.Initializers, t)
			folded++
			continue
		}
		allConst := len(n.Inputs) > 0
		for _, inp := range n.Inputs {
			if inp == "" {
				continue
			}
			if _, ok := consts[inp]; !ok {
				allConst = false
				break
			}
		}
		if allConst {
			res, ok, err := evalConstNode(n, consts)
			if err != nil {
				return folded, fmt.Errorf("const-fold node %q (%s): %w", n.Name, n.OpType, err)
			}
			if ok {
				res.Name = n.Outputs[0]
				consts[res.Name] = res
				g.Initializers = append(g.Initializers, res)
				folded++
				continue
			}
		}
		newNodes = append(newNodes, n)
	}
	g.Nodes = newNodes
	return folded, nil
}

func int64Tensor(name string, dims []int64, vals []int64) *Tensor {
	raw := make([]byte, len(vals)*8)
	for i, v := range vals {
		binary.LittleEndian.PutUint64(raw[i*8:i*8+8], uint64(v))
	}
	return &Tensor{
		Name:     name,
		Dims:     slices.Clone(dims),
		DataType: DTypeInt64,
		RawData:  raw,
	}
}

func evalConstNode(n *Node, consts map[string]*Tensor) (*Tensor, bool, error) {
	switch n.OpType {
	case "Identity":
		cp := *consts[n.Inputs[0]]
		return &cp, true, nil

	case "Cast":
		a := consts[n.Inputs[0]]
		to := DataType(n.AttrInt("to", 0))
		if to == DTypeFloat {
			fs, err := a.AsFloat32()
			if err != nil {
				return nil, false, err
			}
			return float32Tensor("", a.Dims, fs), true, nil
		}
		if to == DTypeInt64 {
			is, err := a.AsInt64()
			if err != nil {
				return nil, false, err
			}
			return int64Tensor("", a.Dims, is), true, nil
		}
		return nil, false, nil

	case "Reshape":
		a := consts[n.Inputs[0]]
		target, err := consts[n.Inputs[1]].AsInt64()
		if err != nil {
			return nil, false, err
		}
		outDims, err := resolveReshape(a.Dims, target, n.AttrInt("allowzero", 0) != 0)
		if err != nil {
			return nil, false, err
		}
		cp := *a
		cp.Dims = outDims
		return &cp, true, nil

	case "Transpose":
		a := consts[n.Inputs[0]]
		if a.DataType != DTypeFloat {
			return nil, false, nil
		}
		src, err := a.AsFloat32()
		if err != nil {
			return nil, false, err
		}
		rank := len(a.Dims)
		perm := n.AttrInts("perm")
		if len(perm) == 0 {
			perm = make([]int64, rank)
			for i := range perm {
				perm[i] = int64(rank - 1 - i)
			}
		}
		outDims := make([]int64, rank)
		inStrides := rowMajorStrides(a.Dims)
		outStrides := make([]int64, rank)
		for i, p := range perm {
			outDims[i] = a.Dims[p]
		}
		outMajor := rowMajorStrides(outDims)
		for i, p := range perm {
			outStrides[i] = inStrides[p]
		}
		dst := make([]float32, len(src))
		for idx := range dst {
			rem := int64(idx)
			srcIdx := int64(0)
			for d := 0; d < rank; d++ {
				coord := rem / outMajor[d]
				rem %= outMajor[d]
				srcIdx += coord * outStrides[d]
			}
			dst[idx] = src[srcIdx]
		}
		return float32Tensor("", outDims, dst), true, nil

	case "ReduceSum", "ReduceMean":
		a := consts[n.Inputs[0]]
		if a.DataType != DTypeFloat {
			return nil, false, nil
		}
		src, err := a.AsFloat32()
		if err != nil {
			return nil, false, err
		}
		axes := n.AttrInts("axes")
		if len(n.Inputs) > 1 && n.Inputs[1] != "" {
			axes, err = consts[n.Inputs[1]].AsInt64()
			if err != nil {
				return nil, false, err
			}
		}
		keepDims := n.AttrInt("keepdims", 1) != 0
		outDims := reduceShape(a.Dims, axes, keepDims)
		if len(axes) == 0 {
			sum := float64(0)
			for _, v := range src {
				sum += float64(v)
			}
			if n.OpType == "ReduceMean" && len(src) > 0 {
				sum /= float64(len(src))
			}
			return float32Tensor("", outDims, []float32{float32(sum)}), true, nil
		}
		reduced := make([]bool, len(a.Dims))
		for _, ax := range axes {
			reduced[normAxis(int(ax), len(a.Dims))] = true
		}
		// Compute general reduction.
		outKeep := reduceShape(a.Dims, axes, true)
		outN := int64(1)
		for _, d := range outKeep {
			outN *= d
		}
		sums := make([]float64, outN)
		counts := make([]int64, outN)
		inStrides := rowMajorStrides(a.Dims)
		outStrides := rowMajorStrides(outKeep)
		for i, v := range src {
			rem := int64(i)
			oidx := int64(0)
			for d := 0; d < len(a.Dims); d++ {
				coord := rem / inStrides[d]
				rem %= inStrides[d]
				if !reduced[d] {
					oidx += coord * outStrides[d]
				}
			}
			sums[oidx] += float64(v)
			counts[oidx]++
		}
		dst := make([]float32, outN)
		for i := range dst {
			if n.OpType == "ReduceMean" && counts[i] > 0 {
				dst[i] = float32(sums[i] / float64(counts[i]))
			} else {
				dst[i] = float32(sums[i])
			}
		}
		return float32Tensor("", outDims, dst), true, nil

	case "Exp", "Sigmoid", "Erf":
		a := consts[n.Inputs[0]]
		if a.DataType != DTypeFloat {
			return nil, false, nil
		}
		src, err := a.AsFloat32()
		if err != nil {
			return nil, false, err
		}
		dst := make([]float32, len(src))
		for i, v := range src {
			switch n.OpType {
			case "Exp":
				dst[i] = float32(math.Exp(float64(v)))
			case "Sigmoid":
				dst[i] = float32(1.0 / (1.0 + math.Exp(-float64(v))))
			case "Erf":
				dst[i] = float32(math.Erf(float64(v)))
			}
		}
		return float32Tensor("", a.Dims, dst), true, nil

	case "Add", "Sub", "Mul", "Div":
		a, b := consts[n.Inputs[0]], consts[n.Inputs[1]]
		if a.DataType != DTypeFloat || b.DataType != DTypeFloat {
			return nil, false, nil
		}
		af, err := a.AsFloat32()
		if err != nil {
			return nil, false, err
		}
		bf, err := b.AsFloat32()
		if err != nil {
			return nil, false, err
		}
		outDims, err := broadcastShape(a.Dims, b.Dims)
		if err != nil {
			return nil, false, err
		}
		outN := int64(1)
		for _, d := range outDims {
			outN *= d
		}
		if outN > 4096 {
			return nil, false, nil // avoid bloating initializers with large folded blobs
		}
		sa := broadcastStrides(a.Dims, outDims)
		sb := broadcastStrides(b.Dims, outDims)
		om := rowMajorStrides(outDims)
		dst := make([]float32, outN)
		for i := int64(0); i < outN; i++ {
			rem := i
			ia, ib := int64(0), int64(0)
			for d := 0; d < len(outDims); d++ {
				coord := rem / om[d]
				rem %= om[d]
				ia += coord * sa[d]
				ib += coord * sb[d]
			}
			switch n.OpType {
			case "Add":
				dst[i] = af[ia] + bf[ib]
			case "Sub":
				dst[i] = af[ia] - bf[ib]
			case "Mul":
				dst[i] = af[ia] * bf[ib]
			case "Div":
				dst[i] = af[ia] / bf[ib]
			}
		}
		return float32Tensor("", outDims, dst), true, nil

	case "Mod":
		a, b := consts[n.Inputs[0]], consts[n.Inputs[1]]
		ai, err := a.AsInt64()
		if err != nil {
			return nil, false, err
		}
		bi, err := b.AsInt64()
		if err != nil {
			return nil, false, err
		}
		outDims, err := broadcastShape(a.Dims, b.Dims)
		if err != nil {
			return nil, false, err
		}
		outN := int64(1)
		for _, d := range outDims {
			outN *= d
		}
		sa := broadcastStrides(a.Dims, outDims)
		sb := broadcastStrides(b.Dims, outDims)
		om := rowMajorStrides(outDims)
		dst := make([]int64, outN)
		fmod := n.AttrInt("fmod", 0) != 0
		for i := int64(0); i < outN; i++ {
			rem := i
			ia, ib := int64(0), int64(0)
			for d := 0; d < len(outDims); d++ {
				coord := rem / om[d]
				rem %= om[d]
				ia += coord * sa[d]
				ib += coord * sb[d]
			}
			x, m := ai[ia], bi[ib]
			if fmod {
				dst[i] = x % m
			} else {
				r := x % m
				if r != 0 && (r < 0) != (m < 0) {
					r += m
				}
				dst[i] = r
			}
		}
		return int64Tensor("", outDims, dst), true, nil

	case "Gather":
		data, idxT := consts[n.Inputs[0]], consts[n.Inputs[1]]
		if data.DataType != DTypeFloat {
			return nil, false, nil
		}
		src, err := data.AsFloat32()
		if err != nil {
			return nil, false, err
		}
		idxs, err := idxT.AsInt64()
		if err != nil {
			return nil, false, err
		}
		axis := normAxis(int(n.AttrInt("axis", 0)), len(data.Dims))
		axisDim := data.Dims[axis]
		outer := int64(1)
		for i := 0; i < axis; i++ {
			outer *= data.Dims[i]
		}
		inner := int64(1)
		for i := axis + 1; i < len(data.Dims); i++ {
			inner *= data.Dims[i]
		}
		outDims := make([]int64, 0, len(data.Dims)-1+len(idxT.Dims))
		outDims = append(outDims, data.Dims[:axis]...)
		outDims = append(outDims, idxT.Dims...)
		outDims = append(outDims, data.Dims[axis+1:]...)
		dst := make([]float32, outer*int64(len(idxs))*inner)
		pos := 0
		for o := int64(0); o < outer; o++ {
			for _, ix := range idxs {
				if ix < 0 {
					ix += axisDim
				}
				base := (o*axisDim + ix) * inner
				copy(dst[pos:pos+int(inner)], src[base:base+inner])
				pos += int(inner)
			}
		}
		return float32Tensor("", outDims, dst), true, nil
	}
	return nil, false, nil
}

func rowMajorStrides(dims []int64) []int64 {
	strides := make([]int64, len(dims))
	if len(dims) == 0 {
		return strides
	}
	s := int64(1)
	for i := len(dims) - 1; i >= 0; i-- {
		strides[i] = s
		s *= dims[i]
	}
	return strides
}

func broadcastStrides(in, out []int64) []int64 {
	res := make([]int64, len(out))
	inS := rowMajorStrides(in)
	off := len(out) - len(in)
	for i := 0; i < len(in); i++ {
		if in[i] == out[off+i] && in[i] > 1 {
			res[off+i] = inS[i]
		}
	}
	return res
}

// SetBatchSize rewrites leading batch-1 input, output, and non-constant Reshape target
// dimensions to batch. Shared initializers are never mutated in place; rewritten Reshape
// shape tensors are appended as unique new initializers.
func SetBatchSize(g *Graph, batch int64) error {
	if batch <= 1 {
		return nil
	}
	initMap := make(map[string]*Tensor, len(g.Initializers))
	for _, t := range g.Initializers {
		initMap[t.Name] = t
	}
	for i := range g.Inputs {
		if len(g.Inputs[i].Shape) >= 2 && g.Inputs[i].Shape[0] == 1 {
			g.Inputs[i].Shape[0] = batch
		}
	}
	for i := range g.Outputs {
		if len(g.Outputs[i].Shape) >= 2 && g.Outputs[i].Shape[0] == 1 {
			g.Outputs[i].Shape[0] = batch
		}
	}
	for i, n := range g.Nodes {
		if n.OpType != "Reshape" || len(n.Inputs) < 2 {
			continue
		}
		if _, isConstData := initMap[n.Inputs[0]]; isConstData {
			continue
		}
		shT, ok := initMap[n.Inputs[1]]
		if !ok {
			continue
		}
		dims, err := shT.AsInt64()
		if err != nil || len(dims) < 2 || dims[0] != 1 {
			continue
		}
		newDims := slices.Clone(dims)
		newDims[0] = batch
		newName := fmt.Sprintf("%s__b%d_%d", n.Inputs[1], batch, i)
		nt := int64Tensor(newName, shT.Dims, newDims)
		g.Initializers = append(g.Initializers, nt)
		initMap[newName] = nt
		n.Inputs[1] = newName
	}
	return nil
}
