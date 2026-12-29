package engine

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/sasasin/ftcn-ocr/internal/vk"
)

const defaultModelDir = "/home/sasasin/src/github.com/sasasin/bunkoOCR-models/bunkoOCR_20250314/bin"

func modelDir() string {
	if d := os.Getenv("FTCN_OCR_MODEL_DIR"); d != "" {
		return d
	}
	return defaultModelDir
}

type oracleManifest struct {
	Inputs  map[string]oracleTensor `json:"inputs"`
	Outputs map[string]oracleTensor `json:"outputs"`
}

type oracleTensor struct {
	File  string  `json:"file"`
	DType string  `json:"dtype"`
	Shape []int64 `json:"shape"`
}

func readF32Bin(t *testing.T, path string) []float32 {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4 : i*4+4]))
	}
	return out
}

func readI64Bin(t *testing.T, path string) []int64 {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	out := make([]int64, len(b)/8)
	for i := range out {
		out[i] = int64(binary.LittleEndian.Uint64(b[i*8 : i*8+8]))
	}
	return out
}

func TestRealModelsMatchCPUOracle(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU/model oracle test in -short mode")
	}

	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()

	pipes, err := NewPipelines(ctx)
	if err != nil {
		t.Fatalf("NewPipelines: %v", err)
	}
	defer pipes.Close()

	oracleScript := filepath.Join("..", "..", "tools", "oracle", "oracle.py")
	tmpRoot := t.TempDir()
	dir := modelDir()

	// Order: smallest to largest.
	models := []string{
		"TransformerEncoder.onnx",
		"TransformerDecoder.onnx",
		"TextDetector.onnx",
	}

	for _, fname := range models {
		t.Run(fname, func(t *testing.T) {
			modelPath := filepath.Join(dir, fname)
			refDir := filepath.Join(tmpRoot, fname)

			cmd := exec.Command("uv", "run", oracleScript, "dump", "--model", modelPath, "--out-dir", refDir, "--seed", "42")
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("oracle dump failed: %v\n%s", err, out)
			}
			mBytes, err := os.ReadFile(filepath.Join(refDir, "manifest.json"))
			if err != nil {
				t.Fatalf("read manifest: %v", err)
			}
			var man oracleManifest
			if err := json.Unmarshal(mBytes, &man); err != nil {
				t.Fatalf("parse manifest: %v", err)
			}

			tLoad0 := time.Now()
			sess, err := LoadSession(ctx, pipes, modelPath)
			if err != nil {
				t.Fatalf("LoadSession: %v", err)
			}
			defer sess.Close()
			tLoad := time.Since(tLoad0)

			feeds := make(map[string]any, len(man.Inputs))
			for name, spec := range man.Inputs {
				p := filepath.Join(refDir, spec.File)
				switch spec.DType {
				case "float32":
					feeds[name] = readF32Bin(t, p)
				case "int64":
					feeds[name] = readI64Bin(t, p)
				default:
					t.Fatalf("unsupported input dtype %s for %s", spec.DType, name)
				}
			}

			// Warmup run + compare against CPU oracle.
			got, err := sess.Run(feeds)
			if err != nil {
				t.Fatalf("Run: %v", err)
			}
			for name, spec := range man.Outputs {
				want := readF32Bin(t, filepath.Join(refDir, spec.File))
				actual := got[name]
				if len(actual) != len(want) {
					t.Fatalf("output %s len=%d want %d", name, len(actual), len(want))
				}
				maxDiff := 0.0
				infCount := 0
				for i := range want {
					if math.IsInf(float64(want[i]), 0) {
						infCount++
						if actual[i] != want[i] {
							t.Fatalf("output %s[%d]: inf mismatch got %g want %g", name, i, actual[i], want[i])
						}
						continue
					}
					if math.IsNaN(float64(actual[i])) || math.IsInf(float64(actual[i]), 0) {
						t.Fatalf("output %s[%d]: unexpected non-finite got %g want %g", name, i, actual[i], want[i])
					}
					d := math.Abs(float64(actual[i] - want[i]))
					if d > maxDiff {
						maxDiff = d
					}
				}
				t.Logf("  out=%s max_abs_diff=%.6g inf_match=%d", name, maxDiff, infCount)
				if maxDiff >= 1e-3 {
					t.Fatalf("output %s max_abs_diff=%g >= 1e-3", name, maxDiff)
				}
			}

			// Timing (5 runs after warmup).
			const nIter = 5
			t0 := time.Now()
			for i := 0; i < nIter; i++ {
				if _, err := sess.Run(feeds); err != nil {
					t.Fatalf("bench Run: %v", err)
				}
			}
			avgMS := float64(time.Since(t0).Microseconds()) / float64(nIter) / 1000.0
			t.Logf("  load=%v nodes=%d avg=%.2fms wt=%.1fMB act=%.1fMB scratch=%.1fMB",
				tLoad.Round(time.Millisecond), sess.NodeCount, avgMS,
				float64(sess.WeightBytes)/(1<<20), float64(sess.ActBytes)/(1<<20), float64(sess.ScratchBytes)/(1<<20))
		})
	}
}
