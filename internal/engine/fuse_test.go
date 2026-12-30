package engine

import (
	"math"
	"testing"

	"github.com/sasasin/ftcn-ocr/internal/onnx"
	"github.com/sasasin/ftcn-ocr/internal/spirv"
)

func scalarF32Tensor(name string, v float32) *onnx.Tensor {
	return &onnx.Tensor{
		Name:      name,
		Dims:      []int64{1},
		DataType:  onnx.DTypeFloat,
		FloatData: []float32{v},
	}
}

func makeTestSI(vals map[string][]int64, consts map[string]*onnx.Tensor) *onnx.ShapeInfo {
	si := &onnx.ShapeInfo{
		Values:    make(map[string]onnx.ValueInfo, len(vals)),
		Constants: consts,
	}
	for name, sh := range vals {
		si.Values[name] = onnx.ValueInfo{Name: name, DataType: onnx.DTypeFloat, Shape: sh}
	}
	return si
}

func TestFuseGraphPatterns(t *testing.T) {
	t.Run("MatMulBiasAndSiLU", func(t *testing.T) {
		bias := &onnx.Tensor{Name: "b", Dims: []int64{4}, DataType: onnx.DTypeFloat, FloatData: []float32{0, 0, 0, 0}}
		g := &onnx.Graph{
			Nodes: []*onnx.Node{
				{OpType: "MatMul", Inputs: []string{"x", "w"}, Outputs: []string{"mm"}},
				{OpType: "Add", Inputs: []string{"b", "mm"}, Outputs: []string{"mmb"}},
				{OpType: "Sigmoid", Inputs: []string{"mmb"}, Outputs: []string{"sig"}},
				{OpType: "Mul", Inputs: []string{"sig", "mmb"}, Outputs: []string{"out"}},
			},
			Outputs: []onnx.ValueInfo{{Name: "out"}},
		}
		si := makeTestSI(map[string][]int64{
			"x": {2, 3}, "w": {3, 4}, "b": {4},
			"mm": {2, 4}, "mmb": {2, 4}, "sig": {2, 4}, "out": {2, 4},
		}, map[string]*onnx.Tensor{"b": bias})

		st := FuseGraph(g, si)
		if st.MatMulBias != 1 || st.MatMulSiLU != 1 || len(g.Nodes) != 1 {
			t.Fatalf("unexpected fusion result: stats=%+v nodes=%d", st, len(g.Nodes))
		}
		n := g.Nodes[0]
		if n.OpType != "MatMul" || len(n.Inputs) != 3 || n.Inputs[2] != "b" || n.Outputs[0] != "out" {
			t.Fatalf("unexpected fused node: %+v", n)
		}
		if got := uint32(n.AttrInt(attrFusedAct, 0)); got != spirv.ActSiLU {
			t.Fatalf("act=%d want %d", got, spirv.ActSiLU)
		}
	})

	t.Run("ConvGELUAllArgOrders", func(t *testing.T) {
		sqrt2 := scalarF32Tensor("s2", float32(math.Sqrt2))
		one := scalarF32Tensor("one", 1.0)
		half := scalarF32Tensor("half", 0.5)

		for _, tc := range []struct {
			name string
			m1   [2]string
			m2   [2]string
		}{
			{"x_a_then_half", [2]string{"c", "a"}, [2]string{"m1", "half"}},
			{"a_half_then_x", [2]string{"half", "a"}, [2]string{"x_placeholder", "m1"}},
			{"x_half_then_a", [2]string{"half", "c"}, [2]string{"a", "m1"}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				m2In := tc.m2
				if m2In[0] == "x_placeholder" {
					m2In[0] = "c"
				}
				g := &onnx.Graph{
					Nodes: []*onnx.Node{
						{OpType: "Conv", Inputs: []string{"x", "w"}, Outputs: []string{"c"}},
						{OpType: "Div", Inputs: []string{"c", "s2"}, Outputs: []string{"d"}},
						{OpType: "Erf", Inputs: []string{"d"}, Outputs: []string{"e"}},
						{OpType: "Add", Inputs: []string{"one", "e"}, Outputs: []string{"a"}},
						{OpType: "Mul", Inputs: tc.m1[:], Outputs: []string{"m1"}},
						{OpType: "Mul", Inputs: m2In[:], Outputs: []string{"out"}},
					},
					Outputs: []onnx.ValueInfo{{Name: "out"}},
				}
				si := makeTestSI(map[string][]int64{
					"x": {1, 2, 4, 4}, "w": {2, 2, 1, 1}, "c": {1, 2, 4, 4},
					"s2": {1}, "one": {1}, "half": {1},
					"d": {1, 2, 4, 4}, "e": {1, 2, 4, 4}, "a": {1, 2, 4, 4}, "m1": {1, 2, 4, 4}, "out": {1, 2, 4, 4},
				}, map[string]*onnx.Tensor{"s2": sqrt2, "one": one, "half": half})

				st := FuseGraph(g, si)
				if st.ConvGELU != 1 || len(g.Nodes) != 1 || uint32(g.Nodes[0].AttrInt(attrFusedAct, 0)) != spirv.ActGELU || g.Nodes[0].Outputs[0] != "out" {
					t.Fatalf("unexpected ConvGELU fusion: stats=%+v node=%+v", st, g.Nodes[0])
				}
			})
		}
	})

	t.Run("ConvSigmoidAndStandalone", func(t *testing.T) {
		sqrt2 := scalarF32Tensor("s2", float32(math.Sqrt2))
		one := scalarF32Tensor("one", 1.0)
		half := scalarF32Tensor("half", 0.5)
		g := &onnx.Graph{
			Nodes: []*onnx.Node{
				{OpType: "Conv", Inputs: []string{"x", "w"}, Outputs: []string{"cs"}},
				{OpType: "Sigmoid", Inputs: []string{"cs"}, Outputs: []string{"s_out"}},
				{OpType: "Sigmoid", Inputs: []string{"r"}, Outputs: []string{"rsig"}},
				{OpType: "Mul", Inputs: []string{"r", "rsig"}, Outputs: []string{"rsilu"}},
				{OpType: "Div", Inputs: []string{"q", "s2"}, Outputs: []string{"d"}},
				{OpType: "Erf", Inputs: []string{"d"}, Outputs: []string{"e"}},
				{OpType: "Add", Inputs: []string{"e", "one"}, Outputs: []string{"a"}},
				{OpType: "Mul", Inputs: []string{"q", "a"}, Outputs: []string{"m1"}},
				{OpType: "Mul", Inputs: []string{"m1", "half"}, Outputs: []string{"qgelu"}},
			},
			Outputs: []onnx.ValueInfo{{Name: "s_out"}, {Name: "rsilu"}, {Name: "qgelu"}},
		}
		si := makeTestSI(map[string][]int64{
			"s2": {1}, "one": {1}, "half": {1},
		}, map[string]*onnx.Tensor{"s2": sqrt2, "one": one, "half": half})

		st := FuseGraph(g, si)
		if st.ConvSigmoid != 1 || st.StandaloneSiLU != 1 || st.StandaloneGELU != 1 || len(g.Nodes) != 3 {
			t.Fatalf("unexpected fusion stats: %+v nodes=%d", st, len(g.Nodes))
		}
		if uint32(g.Nodes[0].AttrInt(attrFusedAct, 0)) != spirv.ActSigmoid {
			t.Fatalf("expected ActSigmoid on Conv")
		}
		if g.Nodes[1].OpType != "SiLU" || g.Nodes[1].Inputs[0] != "r" {
			t.Fatalf("expected standalone SiLU, got %+v", g.Nodes[1])
		}
		if g.Nodes[2].OpType != "GELU" || g.Nodes[2].Inputs[0] != "q" {
			t.Fatalf("expected standalone GELU, got %+v", g.Nodes[2])
		}
	})

	t.Run("NegativeMultiConsumerAndGraphOutput", func(t *testing.T) {
		badConst := scalarF32Tensor("s2", 2.0)
		bias := &onnx.Tensor{Name: "b", Dims: []int64{4}, DataType: onnx.DTypeFloat, FloatData: []float32{0, 0, 0, 0}}
		g := &onnx.Graph{
			Nodes: []*onnx.Node{
				// mm is also a graph output -> must NOT fuse Add
				{OpType: "MatMul", Inputs: []string{"x", "w"}, Outputs: []string{"mm"}},
				{OpType: "Add", Inputs: []string{"mm", "b"}, Outputs: []string{"mmb"}},
				// c is used 3 times -> must NOT fuse SiLU
				{OpType: "Conv", Inputs: []string{"x", "w2"}, Outputs: []string{"c"}},
				{OpType: "Sigmoid", Inputs: []string{"c"}, Outputs: []string{"sig"}},
				{OpType: "Mul", Inputs: []string{"c", "sig"}, Outputs: []string{"silu_out"}},
				{OpType: "Add", Inputs: []string{"c", "c"}, Outputs: []string{"extra"}},
				// wrong sqrt2 constant -> must NOT fuse GELU
				{OpType: "Div", Inputs: []string{"q", "s2"}, Outputs: []string{"d"}},
				{OpType: "Erf", Inputs: []string{"d"}, Outputs: []string{"e"}},
			},
			Outputs: []onnx.ValueInfo{{Name: "mm"}, {Name: "mmb"}, {Name: "silu_out"}, {Name: "extra"}, {Name: "e"}},
		}
		si := makeTestSI(map[string][]int64{
			"mm": {2, 4}, "mmb": {2, 4}, "b": {4}, "s2": {1},
		}, map[string]*onnx.Tensor{"b": bias, "s2": badConst})

		st := FuseGraph(g, si)
		if st.MatMulBias != 0 || st.ConvSiLU != 0 || st.ConvGELU != 0 || st.StandaloneGELU != 0 {
			t.Fatalf("expected no producer fusions, got %+v", st)
		}
		// Standalone SiLU on (c, Sigmoid(c)) IS valid because sig has 1 consumer and c is still read!
		if st.StandaloneSiLU != 1 {
			t.Fatalf("expected standalone SiLU=1, got %+v", st)
		}
	})

	t.Run("ConvResAndSiLU", func(t *testing.T) {
		g := &onnx.Graph{
			Nodes: []*onnx.Node{
				{OpType: "Conv", Inputs: []string{"x", "w0"}, Outputs: []string{"skip"}},
				{OpType: "Conv", Inputs: []string{"skip", "w1"}, Outputs: []string{"c1"}},
				{OpType: "Sigmoid", Inputs: []string{"c1"}, Outputs: []string{"sig1"}},
				{OpType: "Mul", Inputs: []string{"c1", "sig1"}, Outputs: []string{"s1"}},
				{OpType: "Add", Inputs: []string{"s1", "skip"}, Outputs: []string{"out1"}},
				// Unbiased Conv + Res
				{OpType: "Conv", Inputs: []string{"out1", "w2"}, Outputs: []string{"c2"}},
				{OpType: "Add", Inputs: []string{"out1", "c2"}, Outputs: []string{"out2"}},
			},
			Outputs: []onnx.ValueInfo{{Name: "out2"}},
		}
		sh4 := []int64{1, 16, 8, 8}
		wsh := []int64{16, 16, 3, 3}
		si := makeTestSI(map[string][]int64{
			"x": sh4, "w0": wsh, "skip": sh4, "w1": wsh, "c1": sh4, "sig1": sh4, "s1": sh4, "out1": sh4,
			"w2": wsh, "c2": sh4, "out2": sh4,
		}, map[string]*onnx.Tensor{})

		st := FuseGraph(g, si)
		if st.ConvSiLU != 1 || st.ConvRes != 2 || len(g.Nodes) != 3 {
			t.Fatalf("unexpected ConvRes stats: %+v nodes=%d", st, len(g.Nodes))
		}
		n1 := g.Nodes[1]
		if n1.AttrInt(attrFusedAct, 0) != int64(spirv.ActSiLU) || n1.AttrInt(attrFusedRes, 0) != 1 ||
			len(n1.Inputs) != 4 || n1.Inputs[2] != "" || n1.Inputs[3] != "skip" || n1.Outputs[0] != "out1" {
			t.Fatalf("unexpected fused Conv+SiLU+Res node: %+v", n1)
		}
		n2 := g.Nodes[2]
		if n2.AttrInt(attrFusedRes, 0) != 1 || len(n2.Inputs) != 4 || n2.Inputs[3] != "out1" || n2.Outputs[0] != "out2" {
			t.Fatalf("unexpected fused Conv+Res node: %+v", n2)
		}
	})

	t.Run("ConvResRejectsLaterSkip", func(t *testing.T) {
		g := &onnx.Graph{
			Nodes: []*onnx.Node{
				{OpType: "Conv", Inputs: []string{"x", "w0"}, Outputs: []string{"c0"}},
				{OpType: "Relu", Inputs: []string{"x"}, Outputs: []string{"later"}},
				{OpType: "Add", Inputs: []string{"c0", "later"}, Outputs: []string{"out"}},
			},
			Outputs: []onnx.ValueInfo{{Name: "out"}},
		}
		sh4 := []int64{1, 16, 8, 8}
		wsh := []int64{16, 16, 3, 3}
		si := makeTestSI(map[string][]int64{
			"x": sh4, "w0": wsh, "c0": sh4, "later": sh4, "out": sh4,
		}, map[string]*onnx.Tensor{})
		st := FuseGraph(g, si)
		if st.ConvRes != 0 || len(g.Nodes) != 3 {
			t.Fatalf("expected ConvRes=0 when skip is produced after Conv, got %+v nodes=%d", st, len(g.Nodes))
		}
	})

	t.Run("TransformerLNAddSoftmaxMaskAndMulScale", func(t *testing.T) {
		wq := &onnx.Tensor{Name: "wq", Dims: []int64{2, 2}, DataType: onnx.DTypeFloat, FloatData: []float32{2, 4, 6, 8}}
		wo := &onnx.Tensor{Name: "wo", Dims: []int64{2, 2}, DataType: onnx.DTypeFloat, FloatData: []float32{1, 2, 3, 4}}
		scQ := scalarF32Tensor("scQ", 0.5)
		scO := scalarF32Tensor("scO", 2.0)
		g := &onnx.Graph{
			Initializers: []*onnx.Tensor{wq, wo},
			Nodes: []*onnx.Node{
				{OpType: "MatMul", Inputs: []string{"x", "wq"}, Outputs: []string{"mmq"}},
				{OpType: "Reshape", Inputs: []string{"mmq"}, Outputs: []string{"rq"}},
				{OpType: "Transpose", Inputs: []string{"rq"}, Outputs: []string{"tq"}},
				{OpType: "Mul", Inputs: []string{"tq", "scQ"}, Outputs: []string{"q_scaled"}},
				{OpType: "Add", Inputs: []string{"q_scaled", "mask"}, Outputs: []string{"qk_m"}},
				{OpType: "Cast", Inputs: []string{"qk_m"}, Outputs: []string{"qk_c"}},
				{OpType: "Softmax", Inputs: []string{"qk_c"}, Outputs: []string{"sm"}},
				{OpType: "Mul", Inputs: []string{"sm", "scO"}, Outputs: []string{"sm_s"}},
				{OpType: "Transpose", Inputs: []string{"sm_s"}, Outputs: []string{"ts"}},
				{OpType: "Reshape", Inputs: []string{"ts"}, Outputs: []string{"rs"}},
				{OpType: "MatMul", Inputs: []string{"rs", "wo"}, Outputs: []string{"mmo"}},
				{OpType: "Add", Inputs: []string{"mmo", "x"}, Outputs: []string{"ln_in"}},
				{OpType: "LayerNormalization", Inputs: []string{"ln_in", "gamma", "beta"}, Outputs: []string{"out"}},
			},
			Outputs: []onnx.ValueInfo{{Name: "out"}},
		}
		sh4 := []int64{1, 2, 4, 4}
		maskSh := []int64{1, 1, 1, 4}
		si := makeTestSI(map[string][]int64{
			"x": sh4, "wq": {2, 2}, "wo": {2, 2}, "scQ": {1}, "scO": {1},
			"mmq": sh4, "rq": sh4, "tq": sh4, "q_scaled": sh4,
			"mask": maskSh, "qk_m": sh4, "qk_c": sh4, "sm": sh4,
			"sm_s": sh4, "ts": sh4, "rs": sh4, "mmo": sh4,
			"ln_in": sh4, "gamma": {4}, "beta": {4}, "out": sh4,
		}, map[string]*onnx.Tensor{"wq": wq, "wo": wo, "scQ": scQ, "scO": scO})

		st := FuseGraph(g, si)
		if st.LNAdd != 1 || st.SoftmaxMask != 1 || st.FoldedMulScale != 2 {
			t.Fatalf("unexpected Transformer fusion stats: %+v", st)
		}
		wqGot, _ := si.Constants["wq"].AsFloat32()
		woGot, _ := si.Constants["wo"].AsFloat32()
		if wqGot[0] != 1 || wqGot[3] != 4 {
			t.Fatalf("expected wq scaled by 0.5, got %v", wqGot)
		}
		if woGot[0] != 2 || woGot[3] != 8 {
			t.Fatalf("expected wo scaled by 2.0, got %v", woGot)
		}
	})
}

func TestPlanConcatZeroCopy(t *testing.T) {
	sh1 := []int64{1, 16, 4, 4} // 1024 bytes (16B aligned)
	sh2 := []int64{1, 32, 4, 4} // 2048 bytes
	shOut := []int64{1, 48, 4, 4}
	shBad := []int64{1, 1, 1, 3} // 12 bytes (not 16B aligned for next input)
	shBadOut := []int64{1, 2, 1, 3}
	ax1 := map[string]*onnx.Attribute{"axis": {Name: "axis", Type: onnx.AttrInt, I: 1}}

	g := &onnx.Graph{
		Inputs: []onnx.ValueInfo{{Name: "g_in", Shape: sh1, DataType: onnx.DTypeFloat}},
		Nodes: []*onnx.Node{
			{OpType: "Conv", Inputs: []string{"g_in", "w"}, Outputs: []string{"a"}},
			{OpType: "Resize", Inputs: []string{"g_in"}, Outputs: []string{"b"}},
			{OpType: "Conv", Inputs: []string{"g_in", "w"}, Outputs: []string{"multi"}},
			{OpType: "Concat", Inputs: []string{"a", "b"}, Outputs: []string{"cat_ok"}, Attrs: ax1},
			{OpType: "Concat", Inputs: []string{"multi", "g_in"}, Outputs: []string{"cat_skip"}, Attrs: ax1},
			{OpType: "Relu", Inputs: []string{"multi"}, Outputs: []string{"multi_use2"}},
			{OpType: "Conv", Inputs: []string{"g_in", "w"}, Outputs: []string{"mis0"}},
			{OpType: "Conv", Inputs: []string{"g_in", "w"}, Outputs: []string{"mis1"}},
			{OpType: "Concat", Inputs: []string{"mis0", "mis1"}, Outputs: []string{"cat_mis"}, Attrs: ax1},
		},
		Outputs: []onnx.ValueInfo{{Name: "cat_ok"}, {Name: "cat_skip"}, {Name: "multi_use2"}, {Name: "cat_mis"}},
	}
	si := makeTestSI(map[string][]int64{
		"g_in": sh1, "a": sh1, "b": sh2, "cat_ok": shOut,
		"multi": sh1, "cat_skip": {1, 32, 4, 4}, "multi_use2": sh1,
		"mis0": shBad, "mis1": shBad, "cat_mis": shBadOut,
	}, map[string]*onnx.Tensor{})
	wtLocs := map[string]tensorLoc{}
	entries := map[string]*allocEntry{
		"g_in":     {name: "g_in", size: 1024, firstUse: 0, lastUse: 5},
		"a":        {name: "a", size: 1024, firstUse: 1, lastUse: 4},
		"b":        {name: "b", size: 2048, firstUse: 2, lastUse: 4},
		"multi":    {name: "multi", size: 1024, firstUse: 3, lastUse: 6},
		"cat_ok":   {name: "cat_ok", size: 3072, firstUse: 4, lastUse: 9},
		"cat_skip": {name: "cat_skip", size: 2048, firstUse: 5, lastUse: 9},
		"mis0":     {name: "mis0", size: 256, firstUse: 7, lastUse: 9},
		"mis1":     {name: "mis1", size: 256, firstUse: 8, lastUse: 9},
		"cat_mis":  {name: "cat_mis", size: 256, firstUse: 9, lastUse: 9},
	}
	aliases := map[string]aliasInfo{}
	planConcatZeroCopy(g, si, wtLocs, nil, entries, aliases)

	if al, ok := aliases["a"]; !ok || al.root != "cat_ok" || al.relOff != 0 {
		t.Fatalf("expected 'a' aliased to cat_ok+0, got %+v ok=%v", al, ok)
	}
	if al, ok := aliases["b"]; !ok || al.root != "cat_ok" || al.relOff != 1024 {
		t.Fatalf("expected 'b' aliased to cat_ok+1024, got %+v ok=%v", al, ok)
	}
	if entries["cat_ok"].firstUse != 1 {
		t.Fatalf("expected cat_ok.firstUse expanded to 1, got %d", entries["cat_ok"].firstUse)
	}
	if _, ok := entries["a"]; ok {
		t.Fatalf("expected 'a' removed from entries")
	}
	if _, ok := aliases["multi"]; ok {
		t.Fatalf("multi-consumer 'multi' must not alias")
	}
	if _, ok := aliases["g_in"]; ok {
		t.Fatalf("graph input 'g_in' must not alias")
	}
	if al, ok := aliases["mis0"]; !ok || al.root != "cat_mis" || al.relOff != 0 {
		t.Fatalf("expected aligned mis0 (off=0) to alias, got %+v ok=%v", al, ok)
	}
	if _, ok := aliases["mis1"]; ok {
		t.Fatalf("misaligned mis1 (off=12) must not alias")
	}
}
