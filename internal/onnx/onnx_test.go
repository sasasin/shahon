package onnx

import (
	"encoding/binary"
	"math"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sasasin/shahon/internal/modelpath"
)

func requireModelDir(t *testing.T) string {
	t.Helper()
	if dir, err := modelpath.ResolveDir(modelpath.Options{}); err == nil {
		return dir
	}
	if modelpath.ExplicitDir("") == "" {
		fallback := filepath.Join("..", "..", "models")
		if modelpath.HasAllModels(fallback) {
			return fallback
		}
	}
	t.Skipf("real ONNX models not found; download with: %s (or set SHAHON_MODEL_DIR)", modelpath.DownloadHint)
	return ""
}

func encVarint(v uint64) []byte {
	var out []byte
	for v >= 0x80 {
		out = append(out, byte(v)|0x80)
		v >>= 7
	}
	return append(out, byte(v))
}

func encTag(field uint32, wt uint8) []byte {
	return encVarint(uint64(field)<<3 | uint64(wt))
}

func encBytes(field uint32, b []byte) []byte {
	var out []byte
	out = append(out, encTag(field, wireBytes)...)
	out = append(out, encVarint(uint64(len(b)))...)
	return append(out, b...)
}

func encStr(field uint32, s string) []byte {
	return encBytes(field, []byte(s))
}

func encInt(field uint32, v int64) []byte {
	var out []byte
	out = append(out, encTag(field, wireVarint)...)
	return append(out, encVarint(uint64(v))...)
}

func TestParseSyntheticAndFoldBN(t *testing.T) {
	// Build a minimal ModelProto with a Conv -> BatchNormalization graph.
	wBytes := make([]byte, 4)
	binary.LittleEndian.PutUint32(wBytes, math.Float32bits(2.0))
	f1 := make([]byte, 4)
	binary.LittleEndian.PutUint32(f1, math.Float32bits(1.0))
	f0 := make([]byte, 4)
	binary.LittleEndian.PutUint32(f0, math.Float32bits(0.0))
	f3 := make([]byte, 4)
	binary.LittleEndian.PutUint32(f3, math.Float32bits(3.0))
	f4 := make([]byte, 4)
	binary.LittleEndian.PutUint32(f4, math.Float32bits(4.0))

	makeInit := func(name string, dims []int64, raw []byte) []byte {
		var b []byte
		for _, d := range dims {
			b = append(b, encInt(1, d)...)
		}
		b = append(b, encInt(2, int64(DTypeFloat))...)
		b = append(b, encStr(8, name)...)
		b = append(b, encBytes(9, raw)...)
		return b
	}

	makeVI := func(name string, dims []int64) []byte {
		var sh []byte
		for _, d := range dims {
			sh = append(sh, encBytes(1, encInt(1, d))...)
		}
		var tt []byte
		tt = append(tt, encInt(1, int64(DTypeFloat))...)
		tt = append(tt, encBytes(2, sh)...)
		var tp []byte
		tp = append(tp, encBytes(1, tt)...)
		var vi []byte
		vi = append(vi, encStr(1, name)...)
		vi = append(vi, encBytes(2, tp)...)
		return vi
	}

	var conv []byte
	conv = append(conv, encStr(1, "x")...)
	conv = append(conv, encStr(1, "w")...)
	conv = append(conv, encStr(2, "c")...)
	conv = append(conv, encStr(3, "conv0")...)
	conv = append(conv, encStr(4, "Conv")...)

	var bn []byte
	bn = append(bn, encStr(1, "c")...)
	bn = append(bn, encStr(1, "s")...)
	bn = append(bn, encStr(1, "b")...)
	bn = append(bn, encStr(1, "m")...)
	bn = append(bn, encStr(1, "v")...)
	bn = append(bn, encStr(2, "y")...)
	bn = append(bn, encStr(3, "bn0")...)
	bn = append(bn, encStr(4, "BatchNormalization")...)

	var graph []byte
	graph = append(graph, encBytes(1, conv)...)
	graph = append(graph, encBytes(1, bn)...)
	graph = append(graph, encBytes(5, makeInit("w", []int64{1, 1, 1, 1}, wBytes))...)
	graph = append(graph, encBytes(5, makeInit("s", []int64{1}, f3))...)
	graph = append(graph, encBytes(5, makeInit("b", []int64{1}, f1))...)
	graph = append(graph, encBytes(5, makeInit("m", []int64{1}, f0))...)
	graph = append(graph, encBytes(5, makeInit("v", []int64{1}, f4))...)
	graph = append(graph, encBytes(11, makeVI("x", []int64{1, 1, 4, 4}))...)
	graph = append(graph, encBytes(12, makeVI("y", []int64{1, 1, 4, 4}))...)

	var modelBytes []byte
	modelBytes = append(modelBytes, encInt(1, 10)...)
	modelBytes = append(modelBytes, encBytes(7, graph)...)
	modelBytes = append(modelBytes, encBytes(8, encInt(2, 18))...)

	m, err := Parse(modelBytes)
	if err != nil {
		t.Fatalf("Parse failed: %v", err)
	}
	if m.DefaultOpSet() != 18 || len(m.Graph.Nodes) != 2 {
		t.Fatalf("unexpected model: opset=%d nodes=%d", m.DefaultOpSet(), len(m.Graph.Nodes))
	}

	folded, err := FoldBatchNorm(&m.Graph)
	if err != nil {
		t.Fatalf("FoldBatchNorm failed: %v", err)
	}
	if folded != 1 || len(m.Graph.Nodes) != 1 {
		t.Fatalf("expected 1 folded BN, got folded=%d nodes=%d", folded, len(m.Graph.Nodes))
	}
	si, err := InferShapes(&m.Graph)
	if err != nil {
		t.Fatalf("InferShapes failed: %v", err)
	}
	if got := si.Values["y"].Shape; !slices.Equal(got, []int64{1, 1, 4, 4}) {
		t.Fatalf("unexpected y shape: %v", got)
	}
	// w_new = w * (s / sqrt(v + eps)) = 2 * (3 / 2) ≈ 3
	wf, err := si.Constants[m.Graph.Nodes[0].Inputs[1]].AsFloat32()
	if err != nil {
		t.Fatalf("AsFloat32 w: %v", err)
	}
	if math.Abs(float64(wf[0]-3.0)) > 1e-4 {
		t.Fatalf("unexpected folded weight: %g", wf[0])
	}
	bf, err := si.Constants[m.Graph.Nodes[0].Inputs[2]].AsFloat32()
	if err != nil {
		t.Fatalf("AsFloat32 b: %v", err)
	}
	if math.Abs(float64(bf[0]-1.0)) > 1e-4 {
		t.Fatalf("unexpected folded bias: %g", bf[0])
	}
}

func TestRealModelsParseAndInferShapes(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping real ONNX model test in -short mode")
	}

	type spec struct {
		file    string
		opset   int64
		nodes   int
		inputs  map[string][]int64
		outputs map[string][]int64
	}
	specs := []spec{
		{
			file:    "TextDetector.onnx",
			opset:   18,
			nodes:   2162,
			inputs:  map[string][]int64{"image": {1, 3, 768, 768}},
			outputs: map[string][]int64{"heatmap": {1, 10, 192, 192}, "feature": {1, 100, 192, 192}},
		},
		{
			file:    "TransformerEncoder.onnx",
			opset:   17,
			nodes:   1017,
			inputs:  map[string][]int64{"encoder_input": {1, 100, 106}, "key_mask": {1, 1, 1, 100}},
			outputs: map[string][]int64{"encoder_output": {1, 100, 512}},
		},
		{
			file:    "TransformerDecoder.onnx",
			opset:   17,
			nodes:   1693,
			inputs:  map[string][]int64{"encoder_output": {1, 100, 512}, "decoder_input": {1, 100}, "key_mask": {1, 1, 1, 100}},
			outputs: map[string][]int64{"modulo_1091": {1, 100, 1091}, "modulo_1093": {1, 100, 1093}, "modulo_1097": {1, 100, 1097}},
		},
	}

	dir := requireModelDir(t)
	for _, s := range specs {
		t.Run(s.file, func(t *testing.T) {
			path := filepath.Join(dir, s.file)
			m, err := LoadFile(path)
			if err != nil {
				t.Fatalf("LoadFile(%s): %v", path, err)
			}
			if got := m.DefaultOpSet(); got != s.opset {
				t.Fatalf("opset: got %d, want %d", got, s.opset)
			}
			if got := len(m.Graph.Nodes); got != s.nodes {
				t.Fatalf("node count: got %d, want %d", got, s.nodes)
			}
			si, err := InferShapes(&m.Graph)
			if err != nil {
				t.Fatalf("InferShapes: %v", err)
			}
			for name, want := range s.inputs {
				got := si.Values[name].Shape
				if !slices.Equal(got, want) {
					t.Fatalf("input %s shape: got %v, want %v", name, got, want)
				}
			}
			for name, want := range s.outputs {
				got := si.Values[name].Shape
				if !slices.Equal(got, want) {
					t.Fatalf("output %s shape: got %v, want %v", name, got, want)
				}
			}
			// Verify no node output has an unresolved (-1) dimension.
			for _, n := range m.Graph.Nodes {
				for _, out := range n.Outputs {
					if out == "" {
						continue
					}
					vi, ok := si.Values[out]
					if !ok {
						t.Fatalf("missing inferred value for %s (%s)", out, n.OpType)
					}
					for _, d := range vi.Shape {
						if d < 0 {
							t.Fatalf("unresolved dim in %s (%s): %v", out, n.OpType, vi.Shape)
						}
					}
				}
			}

			// Verify FoldBatchNorm + FoldConstants keep all output shapes identical.
			folded, err := FoldBatchNorm(&m.Graph)
			if err != nil {
				t.Fatalf("FoldBatchNorm: %v", err)
			}
			constFolded, err := FoldConstants(&m.Graph)
			if err != nil {
				t.Fatalf("FoldConstants: %v", err)
			}
			si2, err := InferShapes(&m.Graph)
			if err != nil {
				t.Fatalf("InferShapes after folding: %v", err)
			}
			for name, want := range s.outputs {
				got := si2.Values[name].Shape
				if !slices.Equal(got, want) {
					t.Fatalf("after folding output %s shape: got %v, want %v", name, got, want)
				}
			}
			t.Logf("opset=%d nodes=%d folded_bn=%d folded_const=%d remaining_nodes=%d", s.opset, s.nodes, folded, constFolded, len(m.Graph.Nodes))
		})
	}
}

func TestSetBatchSizeTransformers(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping real ONNX model test in -short mode")
	}
	const batch int64 = 8
	specs := []struct {
		file    string
		inputs  map[string][]int64
		outputs map[string][]int64
	}{
		{
			file:    "TransformerEncoder.onnx",
			inputs:  map[string][]int64{"encoder_input": {batch, 100, 106}, "key_mask": {batch, 1, 1, 100}},
			outputs: map[string][]int64{"encoder_output": {batch, 100, 512}},
		},
		{
			file:    "TransformerDecoder.onnx",
			inputs:  map[string][]int64{"encoder_output": {batch, 100, 512}, "decoder_input": {batch, 100}, "key_mask": {batch, 1, 1, 100}},
			outputs: map[string][]int64{"modulo_1091": {batch, 100, 1091}, "modulo_1093": {batch, 100, 1093}, "modulo_1097": {batch, 100, 1097}},
		},
	}

	dir := requireModelDir(t)
	for _, s := range specs {
		t.Run(s.file, func(t *testing.T) {
			m, err := LoadFile(filepath.Join(dir, s.file))
			if err != nil {
				t.Fatalf("LoadFile: %v", err)
			}
			if _, err := FoldBatchNorm(&m.Graph); err != nil {
				t.Fatalf("FoldBatchNorm: %v", err)
			}
			if _, err := FoldConstants(&m.Graph); err != nil {
				t.Fatalf("FoldConstants: %v", err)
			}
			if err := SetBatchSize(&m.Graph, batch); err != nil {
				t.Fatalf("SetBatchSize: %v", err)
			}
			si, err := InferShapes(&m.Graph)
			if err != nil {
				t.Fatalf("InferShapes: %v", err)
			}
			for name, want := range s.inputs {
				got := si.Values[name].Shape
				if !slices.Equal(got, want) {
					t.Fatalf("input %s shape: got %v, want %v", name, got, want)
				}
			}
			for name, want := range s.outputs {
				got := si.Values[name].Shape
				if !slices.Equal(got, want) {
					t.Fatalf("output %s shape: got %v, want %v", name, got, want)
				}
			}
			for _, n := range m.Graph.Nodes {
				for _, out := range n.Outputs {
					if out == "" {
						continue
					}
					vi, ok := si.Values[out]
					if !ok {
						t.Fatalf("missing inferred value for %s (%s)", out, n.OpType)
					}
					for _, d := range vi.Shape {
						if d < 0 {
							t.Fatalf("unresolved dim in %s (%s): %v", out, n.OpType, vi.Shape)
						}
					}
				}
			}
		})
	}
}
