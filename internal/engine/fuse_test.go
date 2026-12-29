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
}
