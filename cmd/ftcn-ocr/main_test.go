package main

import (
	"reflect"
	"testing"
)

func TestParseArgsMixedOrder(t *testing.T) {
	opts, help, err := parseArgs([]string{
		"a.png",
		"--output-dir", "/tmp/out",
		"--engine-dir=/opt/models",
		"--override",
		"--no-ruby",
		"--no-text",
		"--raw-output",
		"--resize", "1.25",
		"--detect-cut-off=0.4",
		"--blank-cutoff", "15",
		"-j", "4",
		"--restart-after", "50",
		"-v",
		"b.jpg",
		"--",
		"-literal.png",
	})
	if err != nil || help {
		t.Fatalf("unexpected err=%v help=%v", err, help)
	}
	wantImgs := []string{"a.png", "b.jpg", "-literal.png"}
	if !reflect.DeepEqual(opts.images, wantImgs) {
		t.Fatalf("images got %v, want %v", opts.images, wantImgs)
	}
	if opts.modelDir != "/opt/models" || opts.outputDir != "/tmp/out" || !opts.outputDirSet ||
		!opts.override || !opts.noRuby || !opts.noText || !opts.rawOutput || !opts.verbose ||
		!opts.resizeSet || opts.resize != 1.25 || !opts.detectCutSet || opts.detectCutOff != 0.4 ||
		!opts.blankCutSet || opts.blankCutoff != 15 || opts.workers != 4 || opts.restartAfter != 50 {
		t.Fatalf("unexpected opts: %+v", opts)
	}
}
