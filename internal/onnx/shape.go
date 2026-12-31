package onnx

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
)

// SupportedOps lists the 28 standard ai.onnx operators used by findtextCenterNet models.
var SupportedOps = map[string]bool{
	"Add":                true,
	"Sub":                true,
	"Mul":                true,
	"Div":                true,
	"Mod":                true,
	"Sigmoid":            true,
	"Erf":                true,
	"Exp":                true,
	"Less":               true,
	"Where":              true,
	"Constant":           true,
	"Identity":           true,
	"Reshape":            true,
	"Transpose":          true,
	"Slice":              true,
	"Concat":             true,
	"Pad":                true,
	"Gather":             true,
	"Cast":               true,
	"ReduceMean":         true,
	"ReduceSum":          true,
	"Softmax":            true,
	"LayerNormalization": true,
	"Conv":               true,
	"BatchNormalization": true,
	"MaxPool":            true,
	"Resize":             true,
	"MatMul":             true,
}

// ShapeInfo holds resolved static shape and element type for every graph value.
type ShapeInfo struct {
	Values    map[string]ValueInfo
	Constants map[string]*Tensor
}

// InferShapes resolves static shapes and data types for all initializers, inputs, and node outputs.
// It also records Constant nodes and initializers in Constants for shape-computing ops.
func InferShapes(g *Graph) (*ShapeInfo, error) {
	si := &ShapeInfo{
		Values:    make(map[string]ValueInfo, len(g.Initializers)+len(g.Inputs)+len(g.Nodes)),
		Constants: make(map[string]*Tensor, len(g.Initializers)),
	}
	for _, inp := range g.Inputs {
		si.Values[inp.Name] = ValueInfo{
			Name:     inp.Name,
			DataType: inp.DataType,
			Shape:    slices.Clone(inp.Shape),
		}
	}
	for _, init := range g.Initializers {
		si.Constants[init.Name] = init
		si.Values[init.Name] = ValueInfo{
			Name:     init.Name,
			DataType: init.DataType,
			Shape:    slices.Clone(init.Dims),
		}
	}

	for _, n := range g.Nodes {
		if n.Domain != "" && n.Domain != "ai.onnx" {
			return nil, fmt.Errorf("node %q (%s): unsupported domain %q", n.Name, n.OpType, n.Domain)
		}
		if !SupportedOps[n.OpType] {
			return nil, fmt.Errorf("node %q: unsupported op %q", n.Name, n.OpType)
		}
		if err := inferNode(n, si); err != nil {
			return nil, fmt.Errorf("node %q (%s -> %v): %w", n.Name, n.OpType, n.Outputs, err)
		}
	}
	return si, nil
}

type inferCtx struct {
	n  *Node
	si *ShapeInfo
}

func (c inferCtx) get(idx int) (ValueInfo, error) {
	if idx >= len(c.n.Inputs) || c.n.Inputs[idx] == "" {
		return ValueInfo{}, fmt.Errorf("missing input %d", idx)
	}
	v, ok := c.si.Values[c.n.Inputs[idx]]
	if !ok {
		return ValueInfo{}, fmt.Errorf("unknown input %q", c.n.Inputs[idx])
	}
	return v, nil
}

func (c inferCtx) set(idx int, dt DataType, shape []int64) {
	if idx >= len(c.n.Outputs) || c.n.Outputs[idx] == "" {
		return
	}
	name := c.n.Outputs[idx]
	c.si.Values[name] = ValueInfo{Name: name, DataType: dt, Shape: slices.Clone(shape)}
}

func (c inferCtx) getConstInts(idx int, label string) ([]int64, error) {
	if idx >= len(c.n.Inputs) || c.n.Inputs[idx] == "" {
		return nil, fmt.Errorf("%s missing input %d", label, idx)
	}
	t, ok := c.si.Constants[c.n.Inputs[idx]]
	if !ok {
		return nil, fmt.Errorf("%s %q is not constant", label, c.n.Inputs[idx])
	}
	return t.AsInt64()
}

func inferNode(n *Node, si *ShapeInfo) error {
	c := inferCtx{n: n, si: si}
	switch n.OpType {
	case "Constant":
		t, err := constantFromNode(n)
		if err != nil {
			return err
		}
		si.Constants[n.Outputs[0]] = t
		c.set(0, t.DataType, t.Dims)
		return nil
	case "Identity":
		return c.inferIdentity()
	case "Cast":
		return c.inferCast()
	case "Sigmoid", "Erf", "Exp", "Softmax", "BatchNormalization":
		return c.inferUnaryPreserve()
	case "LayerNormalization":
		return c.inferLayerNorm()
	case "Add", "Sub", "Mul", "Div", "Mod", "Less":
		return c.inferBinaryBroadcast()
	case "Where":
		return c.inferWhere()
	case "Reshape":
		return c.inferReshape()
	case "Transpose":
		return c.inferTranspose()
	case "Concat":
		return c.inferConcat()
	case "Slice":
		return c.inferSlice()
	case "Pad":
		return c.inferPad()
	case "Gather":
		return c.inferGather()
	case "ReduceMean", "ReduceSum":
		return c.inferReduce()
	case "Conv":
		return c.inferConv()
	case "MaxPool":
		return c.inferMaxPool()
	case "Resize":
		return c.inferResize()
	case "MatMul":
		return c.inferMatMul()
	default:
		return fmt.Errorf("shape inference not implemented for %q", n.OpType)
	}
}

func (c inferCtx) inferIdentity() error {
	a, err := c.get(0)
	if err != nil {
		return err
	}
	if ct, ok := c.si.Constants[a.Name]; ok {
		cp := *ct
		cp.Name = c.n.Outputs[0]
		c.si.Constants[c.n.Outputs[0]] = &cp
	}
	c.set(0, a.DataType, a.Shape)
	return nil
}

func (c inferCtx) inferCast() error {
	a, err := c.get(0)
	if err != nil {
		return err
	}
	to := DataType(c.n.AttrInt("to", int64(DTypeUndefined)))
	if to == DTypeUndefined {
		return fmt.Errorf("Cast missing valid 'to' attribute")
	}
	c.set(0, to, a.Shape)
	return nil
}

func (c inferCtx) inferUnaryPreserve() error {
	a, err := c.get(0)
	if err != nil {
		return err
	}
	c.set(0, a.DataType, a.Shape)
	return nil
}

func (c inferCtx) inferLayerNorm() error {
	a, err := c.get(0)
	if err != nil {
		return err
	}
	c.set(0, a.DataType, a.Shape)
	if len(c.n.Outputs) > 1 && c.n.Outputs[1] != "" {
		axis := normAxis(int(c.n.AttrInt("axis", -1)), len(a.Shape))
		rs := slices.Clone(a.Shape)
		for i := axis; i < len(rs); i++ {
			rs[i] = 1
		}
		c.set(1, DTypeFloat, rs)
		c.set(2, DTypeFloat, rs)
	}
	return nil
}

func (c inferCtx) inferBinaryBroadcast() error {
	a, err := c.get(0)
	if err != nil {
		return err
	}
	b, err := c.get(1)
	if err != nil {
		return err
	}
	out, err := broadcastShape(a.Shape, b.Shape)
	if err != nil {
		return err
	}
	dt := a.DataType
	if c.n.OpType == "Less" {
		dt = DTypeBool
	}
	c.set(0, dt, out)
	return nil
}

func (c inferCtx) inferWhere() error {
	cond, err := c.get(0)
	if err != nil {
		return err
	}
	x, err := c.get(1)
	if err != nil {
		return err
	}
	y, err := c.get(2)
	if err != nil {
		return err
	}
	xy, err := broadcastShape(x.Shape, y.Shape)
	if err != nil {
		return err
	}
	out, err := broadcastShape(cond.Shape, xy)
	if err != nil {
		return err
	}
	c.set(0, x.DataType, out)
	return nil
}

func (c inferCtx) inferReshape() error {
	a, err := c.get(0)
	if err != nil {
		return err
	}
	target, err := c.getConstInts(1, "Reshape target shape")
	if err != nil {
		return err
	}
	out, err := resolveReshape(a.Shape, target, c.n.AttrInt("allowzero", 0) != 0)
	if err != nil {
		return err
	}
	c.set(0, a.DataType, out)
	return nil
}

func (c inferCtx) inferTranspose() error {
	a, err := c.get(0)
	if err != nil {
		return err
	}
	perm := c.n.AttrInts("perm")
	if len(perm) == 0 {
		perm = make([]int64, len(a.Shape))
		for i := range perm {
			perm[i] = int64(len(a.Shape) - 1 - i)
		}
	}
	if len(perm) != len(a.Shape) {
		return fmt.Errorf("Transpose perm len %d != rank %d", len(perm), len(a.Shape))
	}
	out := make([]int64, len(perm))
	for i, p := range perm {
		out[i] = a.Shape[p]
	}
	c.set(0, a.DataType, out)
	return nil
}

func (c inferCtx) inferConcat() error {
	if len(c.n.Inputs) == 0 {
		return fmt.Errorf("Concat has no inputs")
	}
	first, err := c.get(0)
	if err != nil {
		return err
	}
	axis := normAxis(int(c.n.AttrInt("axis", 0)), len(first.Shape))
	out := slices.Clone(first.Shape)
	for i := 1; i < len(c.n.Inputs); i++ {
		v, err := c.get(i)
		if err != nil {
			return err
		}
		if len(v.Shape) != len(out) {
			return fmt.Errorf("Concat rank mismatch: %v vs %v", v.Shape, out)
		}
		out[axis] += v.Shape[axis]
	}
	c.set(0, first.DataType, out)
	return nil
}

func (c inferCtx) inferSlice() error {
	a, err := c.get(0)
	if err != nil {
		return err
	}
	starts, err := c.getConstInts(1, "Slice starts")
	if err != nil {
		return err
	}
	ends, err := c.getConstInts(2, "Slice ends")
	if err != nil {
		return err
	}
	axes := make([]int64, len(starts))
	for i := range axes {
		axes[i] = int64(i)
	}
	if len(c.n.Inputs) > 3 && c.n.Inputs[3] != "" {
		if axes, err = c.getConstInts(3, "Slice axes"); err != nil {
			return err
		}
	}
	steps := make([]int64, len(starts))
	for i := range steps {
		steps[i] = 1
	}
	if len(c.n.Inputs) > 4 && c.n.Inputs[4] != "" {
		if steps, err = c.getConstInts(4, "Slice steps"); err != nil {
			return err
		}
	}
	out := slices.Clone(a.Shape)
	for i := range axes {
		ax := normAxis(int(axes[i]), len(out))
		out[ax] = sliceLen(out[ax], starts[i], ends[i], steps[i])
	}
	c.set(0, a.DataType, out)
	return nil
}

func (c inferCtx) inferPad() error {
	a, err := c.get(0)
	if err != nil {
		return err
	}
	pads, err := c.getConstInts(1, "Pad pads")
	if err != nil {
		return err
	}
	rank := len(a.Shape)
	if len(pads) != rank*2 {
		return fmt.Errorf("Pad len(pads)=%d != 2*rank(%d)", len(pads), rank)
	}
	out := slices.Clone(a.Shape)
	for i := range rank {
		out[i] += pads[i] + pads[i+rank]
	}
	c.set(0, a.DataType, out)
	return nil
}

func (c inferCtx) inferGather() error {
	data, err := c.get(0)
	if err != nil {
		return err
	}
	idx, err := c.get(1)
	if err != nil {
		return err
	}
	axis := normAxis(int(c.n.AttrInt("axis", 0)), len(data.Shape))
	out := make([]int64, 0, len(data.Shape)-1+len(idx.Shape))
	out = append(out, data.Shape[:axis]...)
	out = append(out, idx.Shape...)
	out = append(out, data.Shape[axis+1:]...)
	c.set(0, data.DataType, out)
	return nil
}

func (c inferCtx) inferReduce() error {
	a, err := c.get(0)
	if err != nil {
		return err
	}
	keepDims := c.n.AttrInt("keepdims", 1) != 0
	axes := c.n.AttrInts("axes")
	if len(c.n.Inputs) > 1 && c.n.Inputs[1] != "" {
		if axes, err = c.getConstInts(1, c.n.OpType+" axes"); err != nil {
			return err
		}
	}
	c.set(0, a.DataType, reduceShape(a.Shape, axes, keepDims))
	return nil
}

func poolOutHW(n *Node, inH, inW, kH, kW int64) (int64, int64) {
	strides := n.AttrInts("strides")
	sH, sW := int64(1), int64(1)
	if len(strides) == 2 {
		sH, sW = strides[0], strides[1]
	}
	pads := n.AttrInts("pads")
	var pT, pL, pB, pR int64
	if len(pads) == 4 {
		pT, pL, pB, pR = pads[0], pads[1], pads[2], pads[3]
	}
	dils := n.AttrInts("dilations")
	dH, dW := int64(1), int64(1)
	if len(dils) == 2 {
		dH, dW = dils[0], dils[1]
	}
	outH := (inH+pT+pB-dH*(kH-1)-1)/sH + 1
	outW := (inW+pL+pR-dW*(kW-1)-1)/sW + 1
	return outH, outW
}

func (c inferCtx) inferConv() error {
	x, err := c.get(0)
	if err != nil {
		return err
	}
	w, err := c.get(1)
	if err != nil {
		return err
	}
	if len(x.Shape) != 4 || len(w.Shape) != 4 {
		return fmt.Errorf("Conv expects 4D NCHW tensors, got x=%v w=%v", x.Shape, w.Shape)
	}
	outH, outW := poolOutHW(c.n, x.Shape[2], x.Shape[3], w.Shape[2], w.Shape[3])
	c.set(0, x.DataType, []int64{x.Shape[0], w.Shape[0], outH, outW})
	return nil
}

func (c inferCtx) inferMaxPool() error {
	x, err := c.get(0)
	if err != nil {
		return err
	}
	if len(x.Shape) != 4 {
		return fmt.Errorf("MaxPool expects 4D NCHW tensor, got %v", x.Shape)
	}
	ks := c.n.AttrInts("kernel_shape")
	if len(ks) != 2 {
		return fmt.Errorf("MaxPool invalid kernel_shape %v", ks)
	}
	outH, outW := poolOutHW(c.n, x.Shape[2], x.Shape[3], ks[0], ks[1])
	c.set(0, x.DataType, []int64{x.Shape[0], x.Shape[1], outH, outW})
	return nil
}

func (c inferCtx) inferResize() error {
	x, err := c.get(0)
	if err != nil {
		return err
	}
	if len(c.n.Inputs) >= 4 && c.n.Inputs[3] != "" {
		sz, err := c.getConstInts(3, "Resize sizes")
		if err != nil {
			return err
		}
		c.set(0, x.DataType, sz)
		return nil
	}
	if len(c.n.Inputs) >= 3 && c.n.Inputs[2] != "" {
		scT, ok := c.si.Constants[c.n.Inputs[2]]
		if !ok {
			return fmt.Errorf("Resize scales %q is not constant", c.n.Inputs[2])
		}
		sc, err := scT.AsFloat32()
		if err != nil {
			return err
		}
		if len(sc) != len(x.Shape) {
			return fmt.Errorf("Resize scales len %d != rank %d", len(sc), len(x.Shape))
		}
		out := make([]int64, len(x.Shape))
		for i, d := range x.Shape {
			out[i] = int64(math.Floor(float64(d) * float64(sc[i])))
		}
		c.set(0, x.DataType, out)
		return nil
	}
	return fmt.Errorf("Resize has neither scales nor sizes")
}

func (c inferCtx) inferMatMul() error {
	a, err := c.get(0)
	if err != nil {
		return err
	}
	b, err := c.get(1)
	if err != nil {
		return err
	}
	out, err := matmulShape(a.Shape, b.Shape)
	if err != nil {
		return err
	}
	c.set(0, a.DataType, out)
	return nil
}

func normAxis(axis, rank int) int {
	if axis < 0 {
		axis += rank
	}
	return axis
}

func broadcastShape(a, b []int64) ([]int64, error) {
	ra, rb := len(a), len(b)
	r := max(ra, rb)
	out := make([]int64, r)
	for i := range r {
		da := int64(1)
		if idx := ra - r + i; idx >= 0 {
			da = a[idx]
		}
		db := int64(1)
		if idx := rb - r + i; idx >= 0 {
			db = b[idx]
		}
		switch {
		case da == db:
			out[i] = da
		case da == 1:
			out[i] = db
		case db == 1:
			out[i] = da
		default:
			return nil, fmt.Errorf("incompatible broadcast shapes %v and %v", a, b)
		}
	}
	return out, nil
}

func resolveReshape(in, target []int64, allowZero bool) ([]int64, error) {
	inTotal := int64(1)
	for _, d := range in {
		inTotal *= d
	}
	out := make([]int64, len(target))
	inferIdx := -1
	knownProd := int64(1)
	for i, d := range target {
		switch {
		case d == -1:
			if inferIdx >= 0 {
				return nil, fmt.Errorf("multiple -1 in Reshape target %v", target)
			}
			inferIdx = i
		case d == 0 && !allowZero:
			out[i] = in[i]
			knownProd *= out[i]
		default:
			out[i] = d
			knownProd *= out[i]
		}
	}
	if inferIdx >= 0 {
		if knownProd == 0 || inTotal%knownProd != 0 {
			return nil, fmt.Errorf("cannot reshape %v (total %d) to %v", in, inTotal, target)
		}
		out[inferIdx] = inTotal / knownProd
	}
	return out, nil
}

func sliceLen(dim, start, end, step int64) int64 {
	if step == 0 {
		return 0
	}
	if step > 0 {
		if start < 0 {
			start += dim
		}
		if end < 0 {
			end += dim
		}
		if start < 0 {
			start = 0
		} else if start > dim {
			start = dim
		}
		if end < 0 {
			end = 0
		} else if end > dim {
			end = dim
		}
		if end <= start {
			return 0
		}
		return (end - start + step - 1) / step
	}
	// negative step
	if start < 0 {
		start += dim
	}
	if end < 0 {
		end += dim
	}
	if start < -1 {
		start = -1
	} else if start >= dim {
		start = dim - 1
	}
	if end < -1 {
		end = -1
	} else if end >= dim {
		end = dim - 1
	}
	if start <= end {
		return 0
	}
	return (start - end + (-step) - 1) / (-step)
}

func reduceShape(in, axes []int64, keepDims bool) []int64 {
	if len(axes) == 0 {
		if keepDims {
			out := make([]int64, len(in))
			for i := range out {
				out[i] = 1
			}
			return out
		}
		return nil
	}
	reduced := make([]bool, len(in))
	for _, ax := range axes {
		reduced[normAxis(int(ax), len(in))] = true
	}
	var out []int64
	for i, d := range in {
		if reduced[i] {
			if keepDims {
				out = append(out, 1)
			}
		} else {
			out = append(out, d)
		}
	}
	return out
}

func matmulShape(a, b []int64) ([]int64, error) {
	if len(a) == 0 || len(b) == 0 {
		return nil, fmt.Errorf("MatMul scalar input: %v, %v", a, b)
	}
	a1D, b1D := len(a) == 1, len(b) == 1
	aa, bb := a, b
	if a1D {
		aa = []int64{1, a[0]}
	}
	if b1D {
		bb = []int64{b[0], 1}
	}
	m, k1 := aa[len(aa)-2], aa[len(aa)-1]
	k2, n := bb[len(bb)-2], bb[len(bb)-1]
	if k1 != k2 {
		return nil, fmt.Errorf("MatMul inner dim mismatch: %v vs %v", a, b)
	}
	batch, err := broadcastShape(aa[:len(aa)-2], bb[:len(bb)-2])
	if err != nil {
		return nil, err
	}
	out := append([]int64(nil), batch...)
	if !a1D {
		out = append(out, m)
	}
	if !b1D {
		out = append(out, n)
	}
	return out, nil
}

// FoldBatchNorm folds BatchNormalization nodes that directly follow a single-consumer Conv node
// into the Conv weight and bias initializers. It returns the number of folded nodes.
func FoldBatchNorm(g *Graph) (int, error) {
	initByName := make(map[string]*Tensor, len(g.Initializers))
	for _, t := range g.Initializers {
		initByName[t.Name] = t
	}
	useCount := make(map[string]int, len(g.Nodes)*2)
	for _, n := range g.Nodes {
		for _, inp := range n.Inputs {
			useCount[inp]++
		}
	}
	outNames := make(map[string]bool, len(g.Outputs))
	for _, o := range g.Outputs {
		outNames[o.Name] = true
	}

	folded := 0
	newNodes := make([]*Node, 0, len(g.Nodes))
	producer := make(map[string]*Node, len(g.Nodes))
	ctx := bnFoldCtx{g: g, initByName: initByName, useCount: useCount, outNames: outNames, producer: producer}
	for _, n := range g.Nodes {
		didFold, err := ctx.tryFold(n)
		if err != nil {
			return folded, err
		}
		if didFold {
			folded++
			continue
		}
		newNodes = append(newNodes, n)
		for _, out := range n.Outputs {
			if out != "" {
				producer[out] = n
			}
		}
	}
	g.Nodes = newNodes
	return folded, nil
}

type bnFoldCtx struct {
	g          *Graph
	initByName map[string]*Tensor
	useCount   map[string]int
	outNames   map[string]bool
	producer   map[string]*Node
}

func (ctx bnFoldCtx) tryFold(n *Node) (bool, error) {
	if n.OpType != "BatchNormalization" || len(n.Inputs) != 5 || len(n.Outputs) != 1 {
		return false, nil
	}
	xName := n.Inputs[0]
	conv := ctx.producer[xName]
	if conv == nil || conv.OpType != "Conv" || ctx.useCount[xName] != 1 || ctx.outNames[xName] {
		return false, nil
	}
	wT, okW := ctx.initByName[conv.Inputs[1]]
	scaleT, okS := ctx.initByName[n.Inputs[1]]
	biasBNT, okB := ctx.initByName[n.Inputs[2]]
	meanT, okM := ctx.initByName[n.Inputs[3]]
	varT, okV := ctx.initByName[n.Inputs[4]]
	if !okW || !okS || !okB || !okM || !okV {
		return false, nil
	}
	newW, newB, err := foldConvBNWeights(conv, n, wT, ctx.initByName, [4]*Tensor{scaleT, biasBNT, meanT, varT})
	if err != nil {
		return false, err
	}
	newWName := conv.Inputs[1] + "_bnfolded"
	newWT := float32Tensor(newWName, wT.Dims, newW)
	ctx.g.Initializers = append(ctx.g.Initializers, newWT)
	ctx.initByName[newWName] = newWT

	newBName := conv.Name + "_bnfolded_bias"
	if conv.Name == "" {
		newBName = conv.Outputs[0] + "_bnfolded_bias"
	}
	newBT := float32Tensor(newBName, []int64{int64(len(newB))}, newB)
	ctx.g.Initializers = append(ctx.g.Initializers, newBT)
	ctx.initByName[newBName] = newBT

	conv.Inputs[1] = newWName
	if len(conv.Inputs) >= 3 {
		conv.Inputs[2] = newBName
	} else {
		conv.Inputs = append(conv.Inputs, newBName)
	}
	conv.Outputs[0] = n.Outputs[0]
	ctx.producer[n.Outputs[0]] = conv
	delete(ctx.producer, xName)
	return true, nil
}

func foldConvBNWeights(conv, bn *Node, wT *Tensor, initByName map[string]*Tensor, bnT [4]*Tensor) ([]float32, []float32, error) {
	eps := float64(bn.AttrFloat("epsilon", 1e-5))
	wData, err := wT.AsFloat32()
	if err != nil {
		return nil, nil, err
	}
	scale, err := bnT[0].AsFloat32()
	if err != nil {
		return nil, nil, err
	}
	biasBN, err := bnT[1].AsFloat32()
	if err != nil {
		return nil, nil, err
	}
	mean, err := bnT[2].AsFloat32()
	if err != nil {
		return nil, nil, err
	}
	variance, err := bnT[3].AsFloat32()
	if err != nil {
		return nil, nil, err
	}
	outC := int(wT.Dims[0])
	inner := int(wT.NumElements()) / outC
	convBias := make([]float32, outC)
	if len(conv.Inputs) >= 3 && conv.Inputs[2] != "" {
		if bT, ok := initByName[conv.Inputs[2]]; ok {
			if convBias, err = bT.AsFloat32(); err != nil {
				return nil, nil, err
			}
		}
	}
	newW := make([]float32, len(wData))
	newB := make([]float32, outC)
	for c := range outC {
		factor := float64(scale[c]) / math.Sqrt(float64(variance[c])+eps)
		base := c * inner
		for i := range inner {
			newW[base+i] = float32(float64(wData[base+i]) * factor)
		}
		newB[c] = float32((float64(convBias[c])-float64(mean[c]))*factor + float64(biasBN[c]))
	}
	return newW, newB, nil
}

func float32Tensor(name string, dims []int64, vals []float32) *Tensor {
	raw := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(raw[i*4:i*4+4], math.Float32bits(v))
	}
	return &Tensor{
		Name:     name,
		Dims:     slices.Clone(dims),
		DataType: DTypeFloat,
		RawData:  raw,
	}
}
