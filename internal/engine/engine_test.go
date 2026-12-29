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

func compareOracleOutput(t *testing.T, mode, model, name string, actual, want []float32, maxAbsTol, maxRMSETol, minCos float64) {
	t.Helper()
	if len(actual) != len(want) {
		t.Fatalf("output %s len=%d want %d", name, len(actual), len(want))
	}
	maxDiff := 0.0
	sqErr := 0.0
	dot := 0.0
	normA := 0.0
	normB := 0.0
	finiteCount := 0
	infCount := 0
	nmsFlips := 0
	allowNMSFlips := mode != PrecisionFP32

	for i := range want {
		w := float64(want[i])
		a := float64(actual[i])
		if math.IsInf(w, 0) {
			if actual[i] == want[i] {
				infCount++
				continue
			}
			// In non-FP32 modes, 3x3 MaxPool NMS checks on low-score noise pixels can flip
			// between -Inf and a small negative logit due to rounding.
			if allowNMSFlips && math.IsInf(w, -1) && !math.IsNaN(a) && !math.IsInf(a, 0) && a < -3.0 {
				nmsFlips++
				continue
			}
			t.Fatalf("output %s[%d]: inf mismatch got %g want %g", name, i, actual[i], want[i])
		}
		if math.IsNaN(a) || math.IsInf(a, 0) {
			if allowNMSFlips && math.IsInf(a, -1) && w < -3.0 {
				nmsFlips++
				continue
			}
			t.Fatalf("output %s[%d]: unexpected non-finite got %g want %g", name, i, actual[i], want[i])
		}
		d := math.Abs(a - w)
		if d > maxDiff {
			maxDiff = d
		}
		sqErr += d * d
		dot += a * w
		normA += a * a
		normB += w * w
		finiteCount++
	}

	rmse := 0.0
	if finiteCount > 0 {
		rmse = math.Sqrt(sqErr / float64(finiteCount))
	}
	cos := 1.0
	if normA > 0 && normB > 0 {
		cos = dot / (math.Sqrt(normA) * math.Sqrt(normB))
	}

	t.Logf("[ORACLE_CHECK] mode=%s model=%s out=%s max_abs_diff=%.6g rmse=%.6g cos=%.8f inf_match=%d nms_flips=%d",
		mode, model, name, maxDiff, rmse, cos, infCount, nmsFlips)

	if allowNMSFlips {
		maxFlips := len(want) / 1000
		if maxFlips < 4 {
			maxFlips = 4
		}
		if nmsFlips > maxFlips {
			t.Fatalf("mode=%s output %s nms_flips=%d > %d", mode, name, nmsFlips, maxFlips)
		}
	}

	if maxAbsTol > 0 && maxDiff >= maxAbsTol {
		t.Fatalf("mode=%s output %s max_abs_diff=%g >= %g", mode, name, maxDiff, maxAbsTol)
	}
	if maxRMSETol > 0 && rmse >= maxRMSETol {
		t.Fatalf("mode=%s output %s rmse=%g >= %g", mode, name, rmse, maxRMSETol)
	}
	if minCos > 0 && cos < minCos {
		t.Fatalf("mode=%s output %s cos=%.8f < %.8f", mode, name, cos, minCos)
	}
}

func runOracleSuite(t *testing.T, maxAbsTol, maxRMSETol, minCos float64) {
	t.Helper()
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

			got, err := sess.Run(feeds)
			if err != nil {
				t.Fatalf("Run: %v", err)
			}
			for name, spec := range man.Outputs {
				want := readF32Bin(t, filepath.Join(refDir, spec.File))
				compareOracleOutput(t, sess.PrecisionMode, fname, name, got[name], want, maxAbsTol, maxRMSETol, minCos)
			}

			const nIter = 5
			t0 := time.Now()
			for i := 0; i < nIter; i++ {
				if _, err := sess.Run(feeds); err != nil {
					t.Fatalf("bench Run: %v", err)
				}
			}
			avgMS := float64(time.Since(t0).Microseconds()) / float64(nIter) / 1000.0
			t.Logf("  mode=%s load=%v nodes=%d avg=%.2fms wt=%.1fMB act=%.1fMB scratch=%.1fMB",
				sess.PrecisionMode, tLoad.Round(time.Millisecond), sess.NodeCount, avgMS,
				float64(sess.WeightBytes)/(1<<20), float64(sess.ActBytes)/(1<<20), float64(sess.ScratchBytes)/(1<<20))
		})
	}
}

// TestRealModelsMatchCPUOracleFP32 enforces the strict FP32 oracle contract (max_abs_diff < 1e-3).
func TestRealModelsMatchCPUOracleFP32(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU/model oracle test in -short mode")
	}
	t.Setenv("FTCN_OCR_FP32", "")
	t.Setenv("FTCN_OCR_PRECISION", PrecisionFP32)
	runOracleSuite(t, 1e-3, 1e-4, 0.999999)
}

// TestRealModelsMatchCPUOracleDefault validates the default active precision mode against CPU ORT.
func TestRealModelsMatchCPUOracleDefault(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU/model oracle test in -short mode")
	}
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	mode, err := ResolvePrecisionMode(ctx)
	ctx.Close()
	if err != nil {
		t.Fatalf("ResolvePrecisionMode: %v", err)
	}
	switch mode {
	case PrecisionFP32:
		runOracleSuite(t, 1e-3, 1e-4, 0.999999)
	case PrecisionFP16Coop:
		runOracleSuite(t, 1.5, 0.15, 0.9999)
	default:
		t.Fatalf("no oracle thresholds configured for precision mode %q", mode)
	}
}
