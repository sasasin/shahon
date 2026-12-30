package engine

import (
	"math"
	"path/filepath"
	"testing"
	"time"

	"github.com/sasasin/ftcn-ocr/internal/vk"
)

func TestPipelineStaticStats(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU pipeline static stats test in -short mode")
	}
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()

	if !ctx.Info.HasPipelineExecProps {
		t.Skip("VK_KHR_pipeline_executable_properties not supported on this GPU")
	}
	ctx.SetCapturePipelineStats(true)
	pipes, err := NewPipelines(ctx)
	if err != nil {
		t.Fatalf("NewPipelines: %v", err)
	}
	defer pipes.Close()

	stats, err := pipes.CollectStaticStats()
	if err != nil {
		t.Fatalf("CollectStaticStats: %v", err)
	}
	if len(stats) < 20 {
		t.Fatalf("expected >= 20 pipeline stats, got %d", len(stats))
	}
	t.Logf("Collected RADV compiler stats for %d pipelines:\n%s", len(stats), FormatPipelineStatsTable(stats))
}

func makeDummyFeeds(modelName string) map[string]any {
	switch modelName {
	case "TextDetector.onnx":
		img := make([]float32, 3*768*768)
		for i := range img {
			img[i] = 0.5
		}
		return map[string]any{"image": img}
	case "TransformerEncoder.onnx":
		encIn := make([]float32, 100*106)
		keyMask := make([]float32, 100)
		for i := 50; i < 100; i++ {
			keyMask[i] = float32(math.Inf(-1))
		}
		return map[string]any{"encoder_input": encIn, "key_mask": keyMask}
	case "TransformerDecoder.onnx":
		encOut := make([]float32, 100*512)
		decIn := make([]int64, 100)
		decIn[0] = 1
		for i := 1; i < 100; i++ {
			decIn[i] = 3
		}
		keyMask := make([]float32, 100)
		for i := 50; i < 100; i++ {
			keyMask[i] = float32(math.Inf(-1))
		}
		return map[string]any{
			"encoder_output": encOut,
			"decoder_input":  decIn,
			"key_mask":       keyMask,
		}
	default:
		panic("unknown model: " + modelName)
	}
}

func TestProfileModelsGPU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU model profiling test in -short mode")
	}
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

	gp, err := NewGPUProfiler(ctx, 32768)
	if err != nil {
		t.Fatalf("NewGPUProfiler: %v", err)
	}
	defer gp.Close()

	cases := []struct {
		file  string
		scope string
		iters int
	}{
		{"TransformerEncoder.onnx", "TransformerEncoder", 5},
		{"TransformerDecoder.onnx", "TransformerDecoder", 5},
		{"TextDetector.onnx", "TextDetector", 3},
	}

	for _, tc := range cases {
		t.Run(tc.file, func(t *testing.T) {
			sess, err := LoadSession(ctx, pipes, filepath.Join(dir, tc.file))
			if err != nil {
				t.Fatalf("LoadSession: %v", err)
			}
			defer sess.Close()
			feeds := makeDummyFeeds(tc.file)

			// Warmup.
			if _, err := sess.Run(feeds); err != nil {
				t.Fatalf("warmup Run: %v", err)
			}

			// Clean wall-time measurement (zero profiler overhead).
			t0 := time.Now()
			for i := 0; i < tc.iters; i++ {
				if _, err := sess.Run(feeds); err != nil {
					t.Fatalf("clean Run[%d]: %v", i, err)
				}
			}
			avgCleanMS := float64(time.Since(t0).Microseconds()) / float64(tc.iters) / 1000.0
			t.Logf("[MODEL_CLEAN] model=%s avg_ms=%.3f nodes=%d wt_mb=%.1f act_mb=%.1f scratch_mb=%.1f",
				tc.file, avgCleanMS, sess.NodeCount,
				float64(sess.WeightBytes)/(1<<20), float64(sess.ActBytes)/(1<<20), float64(sess.ScratchBytes)/(1<<20))

			// 10 ns GPUProfiler pass.
			gp.Reset()
			tP := time.Now()
			if _, err := sess.RunProfiled(gp, tc.scope, feeds); err != nil {
				t.Fatalf("RunProfiled: %v", err)
			}
			gp.SetWallMS(float64(time.Since(tP).Microseconds()) / 1000.0)
			if gp.Overflowed() {
				t.Fatalf("GPUProfiler overflowed on %s", tc.file)
			}
			t.Logf("\n%s", gp.FormatSummary(tc.file, 20))
		})
	}
}
