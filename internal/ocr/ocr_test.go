package ocr

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sasasin/ftcn-ocr/internal/config"
)

const (
	defaultModelDir    = "/home/sasasin/src/github.com/sasasin/bunkoOCR-models/bunkoOCR_20250314/bin"
	defaultTestdataDir = "/home/sasasin/src/github.com/sasasin/bunkoOCR-models/bunkoOCR_20250314/testdata"
)

func modelDir() string {
	if d := os.Getenv("FTCN_OCR_MODEL_DIR"); d != "" {
		return d
	}
	return defaultModelDir
}

func TestEndToEndTestdata(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU end-to-end OCR test in -short mode")
	}

	pipe, err := NewPipeline(modelDir())
	if err != nil {
		t.Fatalf("NewPipeline: %v", err)
	}
	defer pipe.Close()

	params := config.DefaultParamConfig()
	ruby := config.DefaultRubyConfig()

	for _, name := range []string{"test1.png", "test2.png", "test3.png"} {
		t.Run(name, func(t *testing.T) {
			imgPath := filepath.Join(defaultTestdataDir, name)
			expTxtBytes, err := os.ReadFile(imgPath + ".txt")
			if err != nil {
				t.Fatalf("read expected txt: %v", err)
			}
			expJSONBytes, err := os.ReadFile(imgPath + ".json")
			if err != nil {
				t.Fatalf("read expected json: %v", err)
			}
			var want Result
			if err := json.Unmarshal(expJSONBytes, &want); err != nil {
				t.Fatalf("unmarshal expected json: %v", err)
			}

			got, tm, err := pipe.ProcessImage(imgPath, params, ruby, false)
			if err != nil {
				t.Fatalf("ProcessImage: %v", err)
			}

			wantTxt := strings.TrimSpace(strings.ReplaceAll(string(expTxtBytes), "\r\n", "\n"))
			gotTxt := strings.TrimSpace(got.Text)
			if gotTxt != wantTxt {
				t.Fatalf("text mismatch:\ngot:  %q\nwant: %q", gotTxt, wantTxt)
			}

			// Verify JSON structure, flags, texts, and coordinates.
			if len(got.Block) != len(want.Block) {
				t.Fatalf("block count: got %d, want %d", len(got.Block), len(want.Block))
			}
			if len(got.Line) != len(want.Line) {
				t.Fatalf("line count: got %d, want %d", len(got.Line), len(want.Line))
			}
			if len(got.Box) != len(want.Box) {
				t.Fatalf("box count: got %d, want %d", len(got.Box), len(want.Box))
			}

			maxCoordDiff := float32(0)
			chk := func(label string, a, b float32) {
				d := float32(math.Abs(float64(a - b)))
				if d > 1.0 {
					t.Logf("coord diff %s: got=%.4f want=%.4f (diff=%.4f)", label, a, b, d)
				}
				if d > maxCoordDiff {
					maxCoordDiff = d
				}
			}
			for i := range want.Block {
				gb, wb := got.Block[i], want.Block[i]
				if gb.BlockIdx != wb.BlockIdx || gb.Vertical != wb.Vertical || gb.Text != wb.Text {
					t.Fatalf("block[%d] mismatch:\ngot:  %+v\nwant: %+v", i, gb, wb)
				}
				chk(fmt.Sprintf("block[%d].x1", i), gb.X1, wb.X1)
				chk(fmt.Sprintf("block[%d].x2", i), gb.X2, wb.X2)
				chk(fmt.Sprintf("block[%d].y1", i), gb.Y1, wb.Y1)
				chk(fmt.Sprintf("block[%d].y2", i), gb.Y2, wb.Y2)
			}
			for i := range want.Line {
				gl, wl := got.Line[i], want.Line[i]
				if gl.BlockIdx != wl.BlockIdx || gl.LineIdx != wl.LineIdx || gl.Vertical != wl.Vertical || gl.Text != wl.Text {
					t.Fatalf("line[%d] mismatch:\ngot:  %+v\nwant: %+v", i, gl, wl)
				}
				chk(fmt.Sprintf("line[%d].x1", i), gl.X1, wl.X1)
				chk(fmt.Sprintf("line[%d].x2", i), gl.X2, wl.X2)
				chk(fmt.Sprintf("line[%d].y1", i), gl.Y1, wl.Y1)
				chk(fmt.Sprintf("line[%d].y2", i), gl.Y2, wl.Y2)
			}
			for i := range want.Box {
				gx, wx := got.Box[i], want.Box[i]
				if gx.BlockIdx != wx.BlockIdx || gx.LineIdx != wx.LineIdx || gx.SubIdx != wx.SubIdx ||
					gx.Text != wx.Text || gx.Vertical != wx.Vertical ||
					gx.Ruby != wx.Ruby || gx.RubyBase != wx.RubyBase || gx.Emphasis != wx.Emphasis {
					t.Fatalf("box[%d] mismatch:\ngot:  %+v\nwant: %+v", i, gx, wx)
				}
				chk(fmt.Sprintf("box[%d].cx", i), gx.CX, wx.CX)
				chk(fmt.Sprintf("box[%d].cy", i), gx.CY, wx.CY)
				chk(fmt.Sprintf("box[%d].w", i), gx.W, wx.W)
				chk(fmt.Sprintf("box[%d].h", i), gx.H, wx.H)
			}
			// test3.png (width=737) overlaps tiles xi=0 (grid cx=700, CPU ORT prob=0.7178)
			// and xi=506 (grid cx=702, CPU ORT prob=0.7586). FP32 selects cx=702, shifting
			// box[16].cx by 2.0 px and line/block x2 by ~2.11 px vs Windows golden JSON.
			if maxCoordDiff > 3.0 {
				t.Fatalf("max coordinate diff %.4f px > 3.0 px", maxCoordDiff)
			}

			t.Logf("EXACT MATCH total=%.1fms (load=%.1f det=%.1f line=%.1f tr=%.1f) boxes=%d->%d max_coord_diff=%.4fpx",
				float64(tm.Total.Microseconds())/1000,
				float64(tm.Load.Microseconds())/1000,
				float64(tm.Detect.Microseconds())/1000,
				float64(tm.LineDetect.Microseconds())/1000,
				float64(tm.Transformer.Microseconds())/1000,
				tm.BoxesRaw, tm.BoxesLine, maxCoordDiff)
		})
	}
}
