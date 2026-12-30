package ocr

import (
	"path/filepath"
	"testing"

	"github.com/sasasin/ftcn-ocr/internal/config"
)

func TestProcessBatchDeterminism(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU batch determinism test in -short mode")
	}
	benchDir := requireBenchDir(t)
	imgs, err := listBenchImages(benchDir)
	if err != nil || len(imgs) < 5 {
		t.Skipf("benchmark dataset not present at %s: %v", benchDir, err)
	}
	targets := imgs[1:5]

	pipe, err := NewPipeline(requireModelDir(t))
	if err != nil {
		t.Fatalf("NewPipeline: %v", err)
	}
	defer pipe.Close()

	params := config.DefaultParamConfig()
	rubyCfg := config.DefaultRubyConfig()

	seqRes := make([]*Result, len(targets))
	for i, img := range targets {
		r, _, err := pipe.ProcessImage(img, params, rubyCfg, false)
		if err != nil {
			t.Fatalf("ProcessImage(%s): %v", img, err)
		}
		seqRes[i] = r
	}

	batRes, _, batErrs := pipe.ProcessBatch(targets, params, rubyCfg, BatchOptions{Workers: 0})
	for i, err := range batErrs {
		if err != nil {
			t.Fatalf("ProcessBatch[%d](%s): %v", i, filepath.Base(targets[i]), err)
		}
		if batRes[i].Text != seqRes[i].Text {
			t.Fatalf("page %d (%s) text mismatch:\n got=%q\nwant=%q", i, filepath.Base(targets[i]), batRes[i].Text, seqRes[i].Text)
		}
		if len(batRes[i].Box) != len(seqRes[i].Box) || len(batRes[i].Line) != len(seqRes[i].Line) || len(batRes[i].Block) != len(seqRes[i].Block) {
			t.Fatalf("page %d (%s) structure mismatch: box=%d/%d line=%d/%d block=%d/%d",
				i, filepath.Base(targets[i]),
				len(batRes[i].Box), len(seqRes[i].Box),
				len(batRes[i].Line), len(seqRes[i].Line),
				len(batRes[i].Block), len(seqRes[i].Block))
		}
	}
}
