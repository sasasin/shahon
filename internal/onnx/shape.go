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

func inferNode(n *Node, si *ShapeInfo) error {
	get := func(idx int) (ValueInfo, error) {
		if idx >= len(n.Inputs) || n.Inputs[idx] == "" {
			return ValueInfo{}, fmt.Errorf("missing input %d", idx)
		}
		v, ok := si.Values[n.Inputs[idx]]
		if !ok {
			return ValueInfo{}, fmt.Errorf("unknown input %q", n.Inputs[idx])
		}
		return v, nil
	}
	set := func(idx int, dt DataType, shape []int64) {
		if idx >= len(n.Outputs) || n.Outputs[idx] == "" {
			return
		}
		name := n.Outputs[idx]
		si.Values[name] = ValueInfo{Name: name, DataType: dt, Shape: slices.Clone(shape)}
	}

	switch n.OpType {
	case "Constant":
		t, err := constantFromNode(n)
		if err != nil {
			return err
		}
		si.Constants[n.Outputs[0]] = t
		set(0, t.DataType, t.Dims)

	case "Identity":
		a, err := get(0)
		if err != nil {
			return err
		}
		if c, ok := si.Constants[a.Name]; ok {
			cp := *c
			cp.Name = n.Outputs[0]
			si.Constants[n.Outputs[0]] = &cp
		}
		set(0, a.DataType, a.Shape)

	case "Cast":
		a, err := get(0)
		if err != nil {
			return err
		}
		to := DataType(n.AttrInt("to", int64(DTypeUndefined)))
		if to == DTypeUndefined {
			return fmt.Errorf("Cast missing valid 'to' attribute")
		}
		set(0, to, a.Shape)

	case "Sigmoid", "Erf", "Exp", "Softmax":
		a, err := get(0)
		if err != nil {
			return err
		}
		set(0, a.DataType, a.Shape)

	case "LayerNormalization":
		a, err := get(0)
		if err != nil {
			return err
		}
		set(0, a.DataType, a.Shape)
		if len(n.Outputs) > 1 && n.Outputs[1] != "" {
			axis := normAxis(int(n.AttrInt("axis", -1)), len(a.Shape))
			rs := slices.Clone(a.Shape)
			for i := axis; i < len(rs); i++ {
				rs[i] = 1
			}
			set(1, DTypeFloat, rs)
			set(2, DTypeFloat, rs)
		}

	case "BatchNormalization":
		a, err := get(0)
		if err != nil {
			return err
		}
		set(0, a.DataType, a.Shape)

	case "Add", "Sub", "Mul", "Div", "Mod":
		a, err := get(0)
		if err != nil {
			return err
		}
		b, err := get(1)
		if err != nil {
			return err
		}
		out, err := broadcastShape(a.Shape, b.Shape)
		if err != nil {
			return err
		}
		set(0, a.DataType, out)

	case "Less":
		a, err := get(0)
		if err != nil {
			return err
		}
		b, err := get(1)
		if err != nil {
			return err
		}
		out, err := broadcastShape(a.Shape, b.Shape)
		if err != nil {
			return err
		}
		set(0, DTypeBool, out)

	case "Where":
		c, err := get(0)
		if err != nil {
			return err
		}
		x, err := get(1)
		if err != nil {
			return err
		}
		y, err := get(2)
		if err != nil {
			return err
		}
		xy, err := broadcastShape(x.Shape, y.Shape)
		if err != nil {
			return err
		}
		out, err := broadcastShape(c.Shape, xy)
		if err != nil {
			return err
		}
		set(0, x.DataType, out)

	case "Reshape":
		a, err := get(0)
		if err != nil {
			return err
		}
		shapeConst, ok := si.Constants[n.Inputs[1]]
		if !ok {
			return fmt.Errorf("Reshape target shape %q is not a constant", n.Inputs[1])
		}
		target, err := shapeConst.AsInt64()
		if err != nil {
			return err
		}
		out, err := resolveReshape(a.Shape, target, n.AttrInt("allowzero", 0) != 0)
		if err != nil {
			return err
		}
		set(0, a.DataType, out)

	case "Transpose":
		a, err := get(0)
		if err != nil {
			return err
		}
		perm := n.AttrInts("perm")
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
		set(0, a.DataType, out)

	case "Concat":
		if len(n.Inputs) == 0 {
			return fmt.Errorf("Concat has no inputs")
		}
		first, err := get(0)
		if err != nil {
			return err
		}
		axis := normAxis(int(n.AttrInt("axis", 0)), len(first.Shape))
		out := slices.Clone(first.Shape)
		for i := 1; i < len(n.Inputs); i++ {
			v, err := get(i)
			if err != nil {
				return err
			}
			if len(v.Shape) != len(out) {
				return fmt.Errorf("Concat rank mismatch: %v vs %v", v.Shape, out)
			}
			out[axis] += v.Shape[axis]
		}
		set(0, first.DataType, out)

	case "Slice":
		a, err := get(0)
		if err != nil {
			return err
		}
		startsT, ok := si.Constants[n.Inputs[1]]
		if !ok {
			return fmt.Errorf("Slice starts %q is not constant", n.Inputs[1])
		}
		endsT, ok := si.Constants[n.Inputs[2]]
		if !ok {
			return fmt.Errorf("Slice ends %q is not constant", n.Inputs[2])
		}
		starts, err := startsT.AsInt64()
		if err != nil {
			return err
		}
		ends, err := endsT.AsInt64()
		if err != nil {
			return err
		}
		var axes []int64
		if len(n.Inputs) > 3 && n.Inputs[3] != "" {
			axT, ok := si.Constants[n.Inputs[3]]
			if !ok {
				return fmt.Errorf("Slice axes %q is not constant", n.Inputs[3])
			}
			axes, err = axT.AsInt64()
			if err != nil {
				return err
			}
		} else {
			axes = make([]int64, len(starts))
			for i := range axes {
				axes[i] = int64(i)
			}
		}
		steps := make([]int64, len(starts))
		for i := range steps {
			steps[i] = 1
		}
		if len(n.Inputs) > 4 && n.Inputs[4] != "" {
			stT, ok := si.Constants[n.Inputs[4]]
			if !ok {
				return fmt.Errorf("Slice steps %q is not constant", n.Inputs[4])
			}
			steps, err = stT.AsInt64()
			if err != nil {
				return err
			}
		}
		out := slices.Clone(a.Shape)
		for i := range axes {
			ax := normAxis(int(axes[i]), len(out))
			out[ax] = sliceLen(out[ax], starts[i], ends[i], steps[i])
		}
		set(0, a.DataType, out)

	case "Pad":
		a, err := get(0)
		if err != nil {
			return err
		}
		padsT, ok := si.Constants[n.Inputs[1]]
		if !ok {
			return fmt.Errorf("Pad pads %q is not constant", n.Inputs[1])
		}
		pads, err := padsT.AsInt64()
		if err != nil {
			return err
		}
		rank := len(a.Shape)
		if len(pads) != rank*2 {
			return fmt.Errorf("Pad len(pads)=%d != 2*rank(%d)", len(pads), rank)
		}
		out := slices.Clone(a.Shape)
		for i := 0; i < rank; i++ {
			out[i] += pads[i] + pads[i+rank]
		}
		set(0, a.DataType, out)

	case "Gather":
		data, err := get(0)
		if err != nil {
			return err
		}
		idx, err := get(1)
		if err != nil {
			return err
		}
		axis := normAxis(int(n.AttrInt("axis", 0)), len(data.Shape))
		out := make([]int64, 0, len(data.Shape)-1+len(idx.Shape))
		out = append(out, data.Shape[:axis]...)
		out = append(out, idx.Shape...)
		out = append(out, data.Shape[axis+1:]...)
		set(0, data.DataType, out)

	case "ReduceMean", "ReduceSum":
		a, err := get(0)
		if err != nil {
			return err
		}
		keepDims := n.AttrInt("keepdims", 1) != 0
		axes := n.AttrInts("axes")
		if len(n.Inputs) > 1 && n.Inputs[1] != "" {
			axT, ok := si.Constants[n.Inputs[1]]
			if !ok {
				return fmt.Errorf("%s axes %q is not constant", n.OpType, n.Inputs[1])
			}
			var err error
			axes, err = axT.AsInt64()
			if err != nil {
				return err
			}
		}
		out := reduceShape(a.Shape, axes, keepDims)
		set(0, a.DataType, out)

	case "Conv":
		x, err := get(0)
		if err != nil {
			return err
		}
		w, err := get(1)
		if err != nil {
			return err
		}
		if len(x.Shape) != 4 || len(w.Shape) != 4 {
			return fmt.Errorf("Conv expects 4D NCHW tensors, got x=%v w=%v", x.Shape, w.Shape)
		}
		kH, kW := w.Shape[2], w.Shape[3]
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
		outH := (x.Shape[2]+pT+pB-dH*(kH-1)-1)/sH + 1
		outW := (x.Shape[3]+pL+pR-dW*(kW-1)-1)/sW + 1
		set(0, x.DataType, []int64{x.Shape[0], w.Shape[0], outH, outW})

	case "MaxPool":
		x, err := get(0)
		if err != nil {
			return err
		}
		if len(x.Shape) != 4 {
			return fmt.Errorf("MaxPool expects 4D NCHW tensor, got %v", x.Shape)
		}
		ks := n.AttrInts("kernel_shape")
		if len(ks) != 2 {
			return fmt.Errorf("MaxPool invalid kernel_shape %v", ks)
		}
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
		outH := (x.Shape[2]+pT+pB-dH*(ks[0]-1)-1)/sH + 1
		outW := (x.Shape[3]+pL+pR-dW*(ks[1]-1)-1)/sW + 1
		set(0, x.DataType, []int64{x.Shape[0], x.Shape[1], outH, outW})

	case "Resize":
		x, err := get(0)
		if err != nil {
			return err
		}
		if len(n.Inputs) >= 4 && n.Inputs[3] != "" {
			szT, ok := si.Constants[n.Inputs[3]]
			if !ok {
				return fmt.Errorf("Resize sizes %q is not constant", n.Inputs[3])
			}
			sz, err := szT.AsInt64()
			if err != nil {
				return err
			}
			set(0, x.DataType, sz)
		} else if len(n.Inputs) >= 3 && n.Inputs[2] != "" {
			scT, ok := si.Constants[n.Inputs[2]]
			if !ok {
				return fmt.Errorf("Resize scales %q is not constant", n.Inputs[2])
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
			set(0, x.DataType, out)
		} else {
			return fmt.Errorf("Resize has neither scales nor sizes")
		}

	case "MatMul":
		a, err := get(0)
		if err != nil {
			return err
		}
		b, err := get(1)
		if err != nil {
			return err
		}
		out, err := matmulShape(a.Shape, b.Shape)
		if err != nil {
			return err
		}
		set(0, a.DataType, out)

	default:
		return fmt.Errorf("shape inference not implemented for %q", n.OpType)
	}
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
	for i := 0; i < r; i++ {
		da := int64(1)
		if idx := ra - r + i; idx >= 0 {
			da = a[idx]
		}
		db := int64(1)
		if idx := rb - r + i; idx >= 0 {
			db = b[idx]
		}
		if da == db {
			out[i] = da
		} else if da == 1 {
			out[i] = db
		} else if db == 1 {
			out[i] = da
		} else {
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

	for _, n := range g.Nodes {
		if n.OpType == "BatchNormalization" && len(n.Inputs) == 5 && len(n.Outputs) == 1 {
			xName := n.Inputs[0]
			conv := producer[xName]
			if conv != nil && conv.OpType == "Conv" && useCount[xName] == 1 && !outNames[xName] {
				wT, okW := initByName[conv.Inputs[1]]
				scaleT, okS := initByName[n.Inputs[1]]
				biasBNT, okB := initByName[n.Inputs[2]]
				meanT, okM := initByName[n.Inputs[3]]
				varT, okV := initByName[n.Inputs[4]]
				if okW && okS && okB && okM && okV {
					eps := float64(n.AttrFloat("epsilon", 1e-5))
					wData, err := wT.AsFloat32()
					if err != nil {
						return folded, err
					}
					scale, err := scaleT.AsFloat32()
					if err != nil {
						return folded, err
					}
					biasBN, err := biasBNT.AsFloat32()
					if err != nil {
						return folded, err
					}
					mean, err := meanT.AsFloat32()
					if err != nil {
						return folded, err
					}
					variance, err := varT.AsFloat32()
					if err != nil {
						return folded, err
					}

					outC := int(wT.Dims[0])
					inner := int(wT.NumElements()) / outC
					var convBias []float32
					if len(conv.Inputs) >= 3 && conv.Inputs[2] != "" {
						if bT, ok := initByName[conv.Inputs[2]]; ok {
							convBias, err = bT.AsFloat32()
							if err != nil {
								return folded, err
							}
						}
					}
					if convBias == nil {
						convBias = make([]float32, outC)
					}

					newW := make([]float32, len(wData))
					newB := make([]float32, outC)
					for c := 0; c < outC; c++ {
						factor := float64(scale[c]) / math.Sqrt(float64(variance[c])+eps)
						base := c * inner
						for i := 0; i < inner; i++ {
							newW[base+i] = float32(float64(wData[base+i]) * factor)
						}
						newB[c] = float32((float64(convBias[c])-float64(mean[c]))*factor + float64(biasBN[c]))
					}

					newWName := conv.Inputs[1] + "_bnfolded"
					newWT := float32Tensor(newWName, wT.Dims, newW)
					g.Initializers = append(g.Initializers, newWT)
					initByName[newWName] = newWT

					newBName := conv.Name + "_bnfolded_bias"
					if conv.Name == "" {
						newBName = conv.Outputs[0] + "_bnfolded_bias"
					}
					newBT := float32Tensor(newBName, []int64{int64(outC)}, newB)
					g.Initializers = append(g.Initializers, newBT)
					initByName[newBName] = newBT

					conv.Inputs[1] = newWName
					if len(conv.Inputs) >= 3 {
						conv.Inputs[2] = newBName
					} else {
						conv.Inputs = append(conv.Inputs, newBName)
					}
					conv.Outputs[0] = n.Outputs[0]
					producer[n.Outputs[0]] = conv
					delete(producer, xName)
					folded++
					continue
				}
			}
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
