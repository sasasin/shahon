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
		t, didFold, err := tryFoldNode(n, consts, outNames)
		if err != nil {
			return folded, err
		}
		if didFold {
			consts[t.Name] = t
			g.Initializers = append(g.Initializers, t)
			folded++
			continue
		}
		newNodes = append(newNodes, n)
	}
	g.Nodes = newNodes
	return folded, nil
}

func tryFoldNode(n *Node, consts map[string]*Tensor, outNames map[string]bool) (*Tensor, bool, error) {
	if len(n.Outputs) != 1 || n.Outputs[0] == "" || outNames[n.Outputs[0]] {
		return nil, false, nil
	}
	if n.OpType == "Constant" {
		t, err := constantFromNode(n)
		return t, err == nil, err
	}
	if !allInputsConst(n.Inputs, consts) {
		return nil, false, nil
	}
	res, ok, err := evalConstNode(n, consts)
	if err != nil {
		return nil, false, fmt.Errorf("const-fold node %q (%s): %w", n.Name, n.OpType, err)
	}
	if !ok {
		return nil, false, nil
	}
	res.Name = n.Outputs[0]
	return res, true, nil
}

func allInputsConst(inputs []string, consts map[string]*Tensor) bool {
	if len(inputs) == 0 {
		return false
	}
	for _, inp := range inputs {
		if inp == "" {
			continue
		}
		if _, ok := consts[inp]; !ok {
			return false
		}
	}
	return true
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
		return evalConstCast(n, consts[n.Inputs[0]])
	case "Reshape":
		return evalConstReshape(n, consts[n.Inputs[0]], consts[n.Inputs[1]])
	case "Transpose":
		return evalConstTranspose(n, consts[n.Inputs[0]])
	case "ReduceSum", "ReduceMean":
		return evalConstReduce(n, consts)
	case "Exp", "Sigmoid", "Erf":
		return evalConstUnary(n.OpType, consts[n.Inputs[0]])
	case "Add", "Sub", "Mul", "Div":
		return evalConstBinaryFloat(n.OpType, consts[n.Inputs[0]], consts[n.Inputs[1]])
	case "Mod":
		return evalConstMod(n, consts[n.Inputs[0]], consts[n.Inputs[1]])
	case "Gather":
		return evalConstGather(n, consts[n.Inputs[0]], consts[n.Inputs[1]])
	default:
		return nil, false, nil
	}
}

func evalConstCast(n *Node, a *Tensor) (*Tensor, bool, error) {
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
}

func evalConstReshape(n *Node, a, shapeT *Tensor) (*Tensor, bool, error) {
	target, err := shapeT.AsInt64()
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
}

func evalConstTranspose(n *Node, a *Tensor) (*Tensor, bool, error) {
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
		outStrides[i] = inStrides[p]
	}
	outMajor := rowMajorStrides(outDims)
	dst := make([]float32, len(src))
	for idx := range dst {
		rem := int64(idx)
		srcIdx := int64(0)
		for d := range rank {
			coord := rem / outMajor[d]
			rem %= outMajor[d]
			srcIdx += coord * outStrides[d]
		}
		dst[idx] = src[srcIdx]
	}
	return float32Tensor("", outDims, dst), true, nil
}

func evalConstReduce(n *Node, consts map[string]*Tensor) (*Tensor, bool, error) {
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
	outDims := reduceShape(a.Dims, axes, n.AttrInt("keepdims", 1) != 0)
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
	return float32Tensor("", outDims, computeGeneralReduce(a.Dims, src, axes, n.OpType == "ReduceMean")), true, nil
}

func computeGeneralReduce(dims []int64, src []float32, axes []int64, mean bool) []float32 {
	reduced := make([]bool, len(dims))
	for _, ax := range axes {
		reduced[normAxis(int(ax), len(dims))] = true
	}
	outKeep := reduceShape(dims, axes, true)
	outN := int64(1)
	for _, d := range outKeep {
		outN *= d
	}
	sums := make([]float64, outN)
	counts := make([]int64, outN)
	inStrides := rowMajorStrides(dims)
	outStrides := rowMajorStrides(outKeep)
	for i, v := range src {
		rem := int64(i)
		oidx := int64(0)
		for d := range dims {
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
		if mean && counts[i] > 0 {
			dst[i] = float32(sums[i] / float64(counts[i]))
		} else {
			dst[i] = float32(sums[i])
		}
	}
	return dst
}

func evalConstUnary(op string, a *Tensor) (*Tensor, bool, error) {
	if a.DataType != DTypeFloat {
		return nil, false, nil
	}
	src, err := a.AsFloat32()
	if err != nil {
		return nil, false, err
	}
	dst := make([]float32, len(src))
	for i, v := range src {
		switch op {
		case "Exp":
			dst[i] = float32(math.Exp(float64(v)))
		case "Sigmoid":
			dst[i] = float32(1.0 / (1.0 + math.Exp(-float64(v))))
		case "Erf":
			dst[i] = float32(math.Erf(float64(v)))
		}
	}
	return float32Tensor("", a.Dims, dst), true, nil
}

func evalConstBinaryFloat(op string, a, b *Tensor) (*Tensor, bool, error) {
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
	outN := shapeElements(outDims)
	if outN > 4096 {
		return nil, false, nil
	}
	sa, sb, om := broadcastStrides(a.Dims, outDims), broadcastStrides(b.Dims, outDims), rowMajorStrides(outDims)
	dst := make([]float32, outN)
	for i := range outN {
		ia, ib := broadcastOffsets(i, om, sa, sb)
		dst[i] = applyFloatBinaryOp(op, af[ia], bf[ib])
	}
	return float32Tensor("", outDims, dst), true, nil
}

func applyFloatBinaryOp(op string, x, y float32) float32 {
	switch op {
	case "Add":
		return x + y
	case "Sub":
		return x - y
	case "Mul":
		return x * y
	default:
		return x / y
	}
}

func evalConstMod(n *Node, a, b *Tensor) (*Tensor, bool, error) {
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
	outN := shapeElements(outDims)
	sa, sb, om := broadcastStrides(a.Dims, outDims), broadcastStrides(b.Dims, outDims), rowMajorStrides(outDims)
	dst := make([]int64, outN)
	fmod := n.AttrInt("fmod", 0) != 0
	for i := range outN {
		ia, ib := broadcastOffsets(i, om, sa, sb)
		x, m := ai[ia], bi[ib]
		r := x % m
		if !fmod && r != 0 && (r < 0) != (m < 0) {
			r += m
		}
		dst[i] = r
	}
	return int64Tensor("", outDims, dst), true, nil
}

func shapeElements(dims []int64) int64 {
	n := int64(1)
	for _, d := range dims {
		n *= d
	}
	return n
}

func broadcastOffsets(i int64, om, sa, sb []int64) (int64, int64) {
	rem := i
	ia, ib := int64(0), int64(0)
	for d := range om {
		coord := rem / om[d]
		rem %= om[d]
		ia += coord * sa[d]
		ib += coord * sb[d]
	}
	return ia, ib
}

func evalConstGather(n *Node, data, idxT *Tensor) (*Tensor, bool, error) {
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
	outer := shapeElements(data.Dims[:axis])
	inner := shapeElements(data.Dims[axis+1:])
	outDims := make([]int64, 0, len(data.Dims)-1+len(idxT.Dims))
	outDims = append(outDims, data.Dims[:axis]...)
	outDims = append(outDims, idxT.Dims...)
	outDims = append(outDims, data.Dims[axis+1:]...)
	dst := make([]float32, outer*int64(len(idxs))*inner)
	pos := 0
	for o := range outer {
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
	for i := range in {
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
