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

func requireModelDir(t *testing.T) string {
	t.Helper()
	dir := os.Getenv("FTCN_OCR_MODEL_DIR")
	if dir == "" {
		dir = filepath.Join("..", "..", "models")
	}
	for _, f := range []string{"TextDetector.onnx", "TransformerEncoder.onnx", "TransformerDecoder.onnx"} {
		if _, err := os.Stat(filepath.Join(dir, f)); err != nil {
			t.Skipf("real ONNX models not found (checked %s); set FTCN_OCR_MODEL_DIR to run", dir)
		}
	}
	return dir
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
	dir := requireModelDir(t)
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

func TestSessionCloneAndTopK5GPU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU Clone/TopK5 test in -short mode")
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

	dir := requireModelDir(t)

	// 1. Verify Session.Clone(1) matches parent on TransformerEncoder.onnx.
	enc, err := LoadSession(ctx, pipes, filepath.Join(dir, "TransformerEncoder.onnx"))
	if err != nil {
		t.Fatalf("LoadSession enc: %v", err)
	}
	defer enc.Close()
	encClone, err := enc.Clone(1)
	if err != nil {
		t.Fatalf("Clone enc: %v", err)
	}
	defer encClone.Close()

	encIn := make([]float32, 100*106)
	for i := range encIn {
		encIn[i] = float32((i%29)-14) * 0.05
	}
	keyMask := make([]float32, 100)
	for i := 50; i < 100; i++ {
		keyMask[i] = float32(math.Inf(-1))
	}
	feeds := map[string]any{"encoder_input": encIn, "key_mask": keyMask}
	wantEnc, err := enc.Run(feeds)
	if err != nil {
		t.Fatalf("enc.Run: %v", err)
	}
	gotEnc, err := encClone.Run(feeds)
	if err != nil {
		t.Fatalf("encClone.Run: %v", err)
	}
	a, b := wantEnc["encoder_output"], gotEnc["encoder_output"]
	if len(a) != len(b) {
		t.Fatalf("clone len mismatch: %d vs %d", len(a), len(b))
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			t.Fatalf("clone bit mismatch at %d: got %g want %g", i, b[i], a[i])
		}
	}

	// 2. Verify EnableTopK5 / RunTopK5View matches CPU reference on TransformerDecoder.onnx.
	dec, err := LoadSession(ctx, pipes, filepath.Join(dir, "TransformerDecoder.onnx"))
	if err != nil {
		t.Fatalf("LoadSession dec: %v", err)
	}
	defer dec.Close()
	names := []string{"modulo_1091", "modulo_1093", "modulo_1097"}
	if err := dec.EnableTopK5(names); err != nil {
		t.Fatalf("EnableTopK5: %v", err)
	}
	decIn := make([]int64, 100)
	for i := range decIn {
		decIn[i] = 3
	}
	decIn[0] = 1
	dFeeds := map[string]any{
		"encoder_output": a,
		"decoder_input":  decIn,
		"key_mask":       keyMask,
	}
	rawOut, err := dec.Run(dFeeds)
	if err != nil {
		t.Fatalf("dec.Run: %v", err)
	}
	tkOut, err := dec.RunTopK5View(dFeeds)
	if err != nil {
		t.Fatalf("dec.RunTopK5View: %v", err)
	}
	dims := map[string]int{"modulo_1091": 1091, "modulo_1093": 1093, "modulo_1097": 1097}
	for _, nm := range names {
		logits := rawOut[nm]
		D := dims[nm]
		tk := tkOut[nm]
		for r := 0; r < 100; r++ {
			row := logits[r*D : (r+1)*D]
			mx := float32(math.Inf(-1))
			for _, v := range row {
				if v > mx {
					mx = v
				}
			}
			cut := mx - 25.0
			sum := 0.0
			for _, v := range row {
				if v > cut {
					sum += math.Exp(float64(v - mx))
				}
			}
			inv := 1.0 / sum
			var used [5]int
			for k := 0; k < 5; k++ {
				bv := float32(math.Inf(-1))
				bj := 0
				for j, v := range row {
					skip := false
					for p := 0; p < k; p++ {
						if used[p] == j {
							skip = true
							break
						}
					}
					if !skip && v > bv {
						bv = v
						bj = j
					}
				}
				used[k] = bj
				wp := float32(math.Exp(float64(bv-mx)) * inv)
				gp := tk.Prob[r*5+k]
				if math.Abs(float64(gp-wp)) > 1e-6 {
					t.Fatalf("TopK5 %s row=%d k=%d prob: got %g want %g", nm, r, k, gp, wp)
				}
				if wp > 1e-7 && int(tk.Idx[r*5+k]) != bj {
					t.Fatalf("TopK5 %s row=%d k=%d idx: got %d want %d (wp=%g)", nm, r, k, tk.Idx[r*5+k], bj, wp)
				}
			}
		}
	}
}

func TestBatchedTransformerMatchesB1GPU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU batched Transformer test in -short mode")
	}
	const B = 8
	const seqLen = 100
	const encDim = 106
	const hidDim = 512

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
	dir := requireModelDir(t)

	// 1. Encoder B=8 vs B=1.
	enc1, err := LoadSession(ctx, pipes, filepath.Join(dir, "TransformerEncoder.onnx"))
	if err != nil {
		t.Fatalf("LoadSession enc1: %v", err)
	}
	defer enc1.Close()
	encB, err := LoadSessionWithBatch(ctx, pipes, filepath.Join(dir, "TransformerEncoder.onnx"), B)
	if err != nil {
		t.Fatalf("LoadSessionWithBatch encB: %v", err)
	}
	defer encB.Close()

	allEncIn := make([]float32, B*seqLen*encDim)
	allMask := make([]float32, B*seqLen)
	wantEnc := make([]float32, B*seqLen*hidDim)
	for b := 0; b < B; b++ {
		valid := 20 + b*10
		inSlot := allEncIn[b*seqLen*encDim : (b+1)*seqLen*encDim]
		maskSlot := allMask[b*seqLen : (b+1)*seqLen]
		for i := range inSlot {
			inSlot[i] = float32(((i*7+b*13)%31)-15) * 0.04
		}
		for i := valid; i < seqLen; i++ {
			maskSlot[i] = float32(math.Inf(-1))
		}
		out, err := enc1.Run(map[string]any{"encoder_input": inSlot, "key_mask": maskSlot})
		if err != nil {
			t.Fatalf("enc1.Run b=%d: %v", b, err)
		}
		copy(wantEnc[b*seqLen*hidDim:(b+1)*seqLen*hidDim], out["encoder_output"])
	}
	gotEncMap, err := encB.Run(map[string]any{"encoder_input": allEncIn, "key_mask": allMask})
	if err != nil {
		t.Fatalf("encB.Run: %v", err)
	}
	gotEnc := gotEncMap["encoder_output"]
	compareOracleOutput(t, encB.PrecisionMode, "TransformerEncoder_B8_vs_B1", "encoder_output", gotEnc, wantEnc, 5e-3, 1e-2, 0.999999)

	// 2. Decoder B=8 vs B=1 with TopK5.
	names := []string{"modulo_1091", "modulo_1093", "modulo_1097"}
	dec1, err := LoadSession(ctx, pipes, filepath.Join(dir, "TransformerDecoder.onnx"))
	if err != nil {
		t.Fatalf("LoadSession dec1: %v", err)
	}
	defer dec1.Close()
	if err := dec1.EnableTopK5(names); err != nil {
		t.Fatalf("dec1.EnableTopK5: %v", err)
	}
	decB, err := LoadSessionWithBatch(ctx, pipes, filepath.Join(dir, "TransformerDecoder.onnx"), B)
	if err != nil {
		t.Fatalf("LoadSessionWithBatch decB: %v", err)
	}
	defer decB.Close()
	if err := decB.EnableTopK5(names); err != nil {
		t.Fatalf("decB.EnableTopK5: %v", err)
	}

	allDecIn := make([]int64, B*seqLen)
	for b := 0; b < B; b++ {
		slot := allDecIn[b*seqLen : (b+1)*seqLen]
		for i := range slot {
			slot[i] = 3
		}
		slot[0] = 1
		if b%2 == 1 {
			slot[1] = int64(100 + b*17)
			slot[2] = int64(200 + b*19)
		}
	}

	type tkSnap struct {
		idx  []uint32
		prob []float32
	}
	wantTK := make(map[string][]tkSnap, len(names))
	for _, nm := range names {
		wantTK[nm] = make([]tkSnap, B)
	}
	for b := 0; b < B; b++ {
		out, err := dec1.RunTopK5View(map[string]any{
			"encoder_output": wantEnc[b*seqLen*hidDim : (b+1)*seqLen*hidDim],
			"decoder_input":  allDecIn[b*seqLen : (b+1)*seqLen],
			"key_mask":       allMask[b*seqLen : (b+1)*seqLen],
		})
		if err != nil {
			t.Fatalf("dec1.RunTopK5View b=%d: %v", b, err)
		}
		for _, nm := range names {
			ix := make([]uint32, len(out[nm].Idx))
			pr := make([]float32, len(out[nm].Prob))
			copy(ix, out[nm].Idx)
			copy(pr, out[nm].Prob)
			wantTK[nm][b] = tkSnap{idx: ix, prob: pr}
		}
	}

	gotTK, err := decB.RunTopK5View(map[string]any{
		"encoder_output": wantEnc,
		"decoder_input":  allDecIn,
		"key_mask":       allMask,
	})
	if err != nil {
		t.Fatalf("decB.RunTopK5View: %v", err)
	}

	totalRows := 0
	top1Match := 0
	maxProbDiff := float64(0)
	for _, nm := range names {
		gt := gotTK[nm]
		for b := 0; b < B; b++ {
			wt := wantTK[nm][b]
			for r := 0; r < seqLen; r++ {
				totalRows++
				base := (b*seqLen + r) * 5
				wBase := r * 5
				if gt.Idx[base] == wt.idx[wBase] {
					top1Match++
				}
				d := math.Abs(float64(gt.Prob[base] - wt.prob[wBase]))
				if d > maxProbDiff {
					maxProbDiff = d
				}
			}
		}
	}
	agree := float64(top1Match) / float64(totalRows)
	t.Logf("[BATCH_DEC] B=%d top1_agree=%d/%d (%.4f%%) max_top1_prob_diff=%.6g", B, top1Match, totalRows, agree*100, maxProbDiff)
	if agree < 0.995 || maxProbDiff >= 1e-2 {
		t.Fatalf("batched decoder mismatch: top1_agree=%.4f%% max_top1_prob_diff=%.6g", agree*100, maxProbDiff)
	}
}

func TestDetectorCompactMatchesRunViewGPU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU detector compact test in -short mode")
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

	det, err := LoadSession(ctx, pipes, filepath.Join(requireModelDir(t), "TextDetector.onnx"))
	if err != nil {
		t.Fatalf("LoadSession det: %v", err)
	}
	defer det.Close()
	if err := det.EnableDetectorCompact(1024); err != nil {
		t.Fatalf("EnableDetectorCompact: %v", err)
	}

	const tile = 768
	const plane = tile * tile
	const mapPlane = 192 * 192
	bgr := make([]byte, plane*3)
	imgF32 := make([]float32, plane*3)
	for y := 0; y < tile; y++ {
		for x := 0; x < tile; x++ {
			pix := y*tile + x
			// White background with dark synthetic grid strokes so detector produces peaks.
			b, g, r := byte(250), byte(248), byte(245)
			if (x%48 >= 8 && x%48 < 18) && (y%48 >= 8 && y%48 < 26) {
				b, g, r = 20, 20, 25
			}
			bgr[pix*3] = b
			bgr[pix*3+1] = g
			bgr[pix*3+2] = r
			imgF32[pix] = float32(b) / 255.0
			imgF32[plane+pix] = float32(g) / 255.0
			imgF32[2*plane+pix] = float32(r) / 255.0
		}
	}

	raw, err := det.RunView(map[string]any{"image": imgF32})
	if err != nil {
		t.Fatalf("RunView: %v", err)
	}
	rawHM := make([]float32, len(raw["heatmap"]))
	copy(rawHM, raw["heatmap"])
	rawFeat := make([]float32, len(raw["feature"]))
	copy(rawFeat, raw["feature"])

	// Choose cutOff = 0.35 when the synthetic grid triggers enough peaks, otherwise pick a threshold
	// from finite NMS local-max logits so the GPU peak gather path is always verified on real features.
	cutOff := float32(0.35)
	above35 := 0
	var maxFinite float64 = -1e9
	for j := 0; j < mapPlane; j++ {
		lg := float64(rawHM[mapPlane+j])
		if math.IsInf(lg, 0) || math.IsNaN(lg) {
			continue
		}
		if lg > maxFinite {
			maxFinite = lg
		}
		if 1.0/(1.0+math.Exp(-lg)) > 0.35 {
			above35++
		}
	}
	if above35 == 0 {
		cutOff = float32(1.0 / (1.0 + math.Exp(-maxFinite))) * 0.5
		if cutOff < 1e-4 {
			cutOff = 1e-4
		}
	}
	comp, err := det.RunDetectorCompactView(bgr, cutOff)
	if err != nil {
		t.Fatalf("RunDetectorCompactView: %v", err)
	}
	if len(comp.LineSep) != 2*mapPlane {
		t.Fatalf("linesep len=%d want=%d", len(comp.LineSep), 2*mapPlane)
	}
	for i := 0; i < 2*mapPlane; i++ {
		want := rawHM[4*mapPlane+i]
		if math.Float32bits(comp.LineSep[i]) != math.Float32bits(want) {
			t.Fatalf("linesep bit mismatch at %d: got=%g want=%g", i, comp.LineSep[i], want)
		}
	}
	if comp.TotalPeaks == 0 {
		t.Fatalf("expected synthetic image to produce >0 peaks")
	}
	if comp.TotalPeaks > uint32(len(comp.PeakIdx)) {
		t.Fatalf("unexpected overflow in synthetic test: total=%d stored=%d", comp.TotalPeaks, len(comp.PeakIdx))
	}
	// Verify every pixel with sigmoid(logit) > cutOff is present and features + regs match bit-for-bit.
	slotByIdx := make(map[int]int, len(comp.PeakIdx))
	for s, j := range comp.PeakIdx {
		if s > 0 && j <= comp.PeakIdx[s-1] {
			t.Fatalf("PeakIdx not strictly ascending at %d: %d <= %d", s, j, comp.PeakIdx[s-1])
		}
		slotByIdx[int(j)] = s
	}
	checked := 0
	for j := 0; j < mapPlane; j++ {
		pk := float32(1.0 / (1.0 + math.Exp(-float64(rawHM[mapPlane+j]))))
		if pk > cutOff {
			s, ok := slotByIdx[j]
			if !ok {
				t.Fatalf("missing peak pixel j=%d (score=%g > %g)", j, pk, cutOff)
			}
			for c := 0; c < 100; c++ {
				got := comp.PeakFeat[s*100+c]
				want := rawFeat[c*mapPlane+j]
				if math.Float32bits(got) != math.Float32bits(want) {
					t.Fatalf("feat mismatch j=%d c=%d: got=%g want=%g", j, c, got, want)
				}
			}
			for c := 0; c < 10; c++ {
				got := comp.PeakHM[s*10+c]
				want := rawHM[c*mapPlane+j]
				if math.Float32bits(got) != math.Float32bits(want) {
					t.Fatalf("hm mismatch j=%d c=%d: got=%g want=%g", j, c, got, want)
				}
			}
			checked++
		}
	}
	t.Logf("[DET_COMPACT] linesep+peakhm=BIT_EXACT total_peaks=%d checked_above_cutoff=%d", comp.TotalPeaks, checked)
}
