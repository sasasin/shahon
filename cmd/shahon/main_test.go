package main

import (
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"runtime/debug"
	"strings"
	"testing"
	"unicode"

	"github.com/sasasin/shahon/internal/folio"
	"github.com/sasasin/shahon/internal/modelpath"
	"github.com/sasasin/shahon/internal/ocr"
)

func TestParseArgsMixedOrder(t *testing.T) {
	opts, help, err := parseArgs([]string{
		"a.png",
		"--output-dir", "/tmp/out",
		"--engine-dir=/opt/models",
		"--gpu", "R9700",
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
	if opts.modelDir != "/opt/models" || opts.gpu != "R9700" || opts.outputDir != "/tmp/out" || !opts.outputDirSet ||
		!opts.override || !opts.noRuby || !opts.noText || !opts.rawOutput || !opts.verbose ||
		!opts.resizeSet || opts.resize != 1.25 || !opts.detectCutSet || opts.detectCutOff != 0.4 ||
		!opts.blankCutSet || opts.blankCutoff != 15 || opts.workers != 4 || opts.restartAfter != 50 {
		t.Fatalf("unexpected opts: %+v", opts)
	}
}

func TestParseWorkersModes(t *testing.T) {
	opts, help, err := parseArgs([]string{"page.jpg"})
	if err != nil || help || opts.workers != 0 {
		t.Fatalf("default workers got %d err=%v help=%v, want 0", opts.workers, err, help)
	}
	opts, help, err = parseArgs([]string{"-j", "1", "page.jpg"})
	if err != nil || help || opts.workers != 1 {
		t.Fatalf("-j 1 got %d err=%v help=%v, want 1", opts.workers, err, help)
	}
	opts, help, err = parseArgs([]string{"--workers=0", "page.jpg"})
	if err != nil || help || opts.workers != 0 {
		t.Fatalf("--workers=0 got %d err=%v help=%v, want 0", opts.workers, err, help)
	}
	if _, _, err := parseArgs([]string{"-j", "-1", "page.jpg"}); err == nil {
		t.Fatalf("expected error for negative -j")
	}
}

func TestParseDeskewArgs(t *testing.T) {
	opts, help, err := parseArgs([]string{"--deskew", "page1.jpg"})
	if err != nil || help || !opts.deskew || opts.deskewMaxAngleSet {
		t.Fatalf("unexpected opts=%+v err=%v help=%v", opts, err, help)
	}
	opts, help, err = parseArgs([]string{"--deskew-max-angle=12.5", "page1.jpg"})
	if err != nil || help || !opts.deskew || !opts.deskewMaxAngleSet || opts.deskewMaxAngle != 12.5 {
		t.Fatalf("unexpected max-angle opts=%+v err=%v help=%v", opts, err, help)
	}
	for _, bad := range [][]string{
		{"--deskew-max-angle", "0"},
		{"--deskew-max-angle", "30"},
		{"--deskew-max-angle", "abc"},
	} {
		if _, _, err := parseArgs(bad); err == nil {
			t.Fatalf("expected error for %v", bad)
		}
	}
}

func TestParseFolioArgs(t *testing.T) {
	opts, help, err := parseArgs([]string{
		"--strip-folio",
		"--strip-folio-mode=folio",
		"--strip-margin", "top=6,bottom=8",
		"--folio-json=mark",
		"--folio-suffix=.clean",
		"--folio-min-pages", "4",
		"--folio-report", "rep.txt",
		"--merge-text=book.txt",
		"--page-sep", `\n---\n`,
		"--dry-run",
		"p1.json",
	})
	if err != nil || help {
		t.Fatalf("unexpected err=%v help=%v", err, help)
	}
	if !opts.stripFolio || !opts.stripFolioModeSet || opts.stripFolioMode != folio.ModeFolio ||
		!opts.stripMarginSet || opts.stripMargin.Top != 0.06 || opts.stripMargin.Bottom != 0.08 ||
		!opts.folioJSONSet || opts.folioJSON != folio.JSONMark ||
		opts.folioSuffix != ".clean" || opts.folioMinPages != 4 ||
		opts.folioReport != "rep.txt" || opts.mergeText != "book.txt" ||
		!opts.pageSepSet || opts.pageSep != `\n---\n` || !opts.dryRun {
		t.Fatalf("unexpected folio opts: %+v", opts)
	}

	for _, bad := range [][]string{
		{"--strip-folio-mode", "invalid"},
		{"--folio-json", "invalid"},
		{"--strip-margin", "99"},
		{"--folio-min-pages", "-1"},
	} {
		if _, _, err := parseArgs(bad); err == nil {
			t.Fatalf("expected parse error for %v", bad)
		}
	}
}

func writeSyntheticBookJSONs(t *testing.T, dir string, count int) []string {
	t.Helper()
	var paths []string
	for i := range count {
		res := &ocr.Result{}
		for l := range 5 {
			x2 := float32(1050 - l*160)
			txt := fmt.Sprintf("本文の文章です。ページ%dの%d行目。", i+1, l+1)
			res.Line = append(res.Line, ocr.LineInfo{
				BlockIdx: 0, LineIdx: l, Text: txt, Vertical: 1,
				X1: x2 - 36, Y1: 180, X2: x2, Y2: 1480,
			})
			var rs []rune
			for _, r := range txt {
				if !unicode.IsSpace(r) {
					rs = append(rs, r)
				}
			}
			for si, r := range rs {
				h := float32(1300) / float32(len(rs))
				res.Box = append(res.Box, ocr.BoxInfo{
					BlockIdx: 0, LineIdx: l, SubIdx: si, Text: string(r), Vertical: 1,
					CX: x2 - 18, CY: 180 + h*(float32(si)+0.5), W: 36, H: h,
				})
			}
		}
		num := 17 + i
		folioText := fmt.Sprintf("%03d", num)
		x1, x2 := float32(940), float32(1060)
		if i%2 == 0 {
			folioText = fmt.Sprintf("%03d 献 辞", num)
			x1, x2 = 90, 260
		}
		res.Line = append(res.Line, ocr.LineInfo{
			BlockIdx: 1, LineIdx: 0, Text: folioText, Vertical: 0,
			X1: x1, Y1: 1610, X2: x2, Y2: 1645,
		})
		var rs []rune
		for _, r := range folioText {
			if !unicode.IsSpace(r) {
				rs = append(rs, r)
			}
		}
		for si, r := range rs {
			w := (x2 - x1) / float32(len(rs))
			res.Box = append(res.Box, ocr.BoxInfo{
				BlockIdx: 1, LineIdx: 0, SubIdx: si, Text: string(r), Vertical: 0,
				CX: x1 + w*(float32(si)+0.5), CY: 1627.5, W: w, H: 35,
			})
		}
		res.Block = []ocr.BlockInfo{
			{BlockIdx: 0, Text: "本文\n", Vertical: 1, X1: 374, Y1: 180, X2: 1050, Y2: 1480},
			{BlockIdx: 1, Text: folioText + "\n", Vertical: 0, X1: x1, Y1: 1610, X2: x2, Y2: 1645},
		}
		res.Text = "本文\n\n" + folioText

		p := filepath.Join(dir, fmt.Sprintf("page-%03d.jpg.json", i+1))
		if err := ocr.WriteJSON(p, res); err != nil {
			t.Fatal(err)
		}
		paths = append(paths, p)
	}
	return paths
}

func TestJSONDirectModeE2E(t *testing.T) {
	inDir := t.TempDir()
	outDir := t.TempDir()
	jsonPaths := writeSyntheticBookJSONs(t, inDir, 6)

	// 1. Mixed image + JSON rejected.
	if code := run([]string{"--strip-folio", jsonPaths[0], "other.jpg"}); code != 2 {
		t.Fatalf("mixed inputs exit code got %d, want 2", code)
	}

	// 2. Dry-run writes report and no output files.
	repPath := filepath.Join(outDir, "dry.report.txt")
	args := append([]string{"--strip-folio", "--dry-run", "--folio-report", repPath, "--output-dir", outDir}, jsonPaths...)
	if code := run(args); code != 0 {
		t.Fatalf("dry-run failed: code=%d", code)
	}
	repBytes, err := os.ReadFile(repPath)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(repBytes), "除去件数: 6") {
		t.Fatalf("unexpected dry-run report:\n%s", repBytes)
	}
	if _, err := os.Stat(filepath.Join(outDir, "page-001.jpg.json")); !os.IsNotExist(err) {
		t.Fatalf("dry-run should not write output json")
	}

	// 3. Full remove + suffix + merge-text.
	mergedPath := filepath.Join(outDir, "book.txt")
	args = append([]string{
		"--strip-folio",
		"--folio-suffix", ".clean",
		"--output-dir", outDir,
		"--merge-text", mergedPath,
		"--page-sep", `\n===\n`,
	}, jsonPaths...)
	if code := run(args); code != 0 {
		t.Fatalf("strip-folio run failed: code=%d", code)
	}
	cleanedJSON := filepath.Join(outDir, "page-001.jpg.clean.json")
	cr, err := ocr.ReadJSON(cleanedJSON)
	if err != nil {
		t.Fatal(err)
	}
	if len(cr.Block) != 1 || strings.Contains(cr.Text, "献 辞") || strings.Contains(cr.Text, "017") {
		t.Fatalf("cleaned json unexpected: %+v", cr.Text)
	}
	merged, err := os.ReadFile(mergedPath)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(merged), "献 辞") || !strings.Contains(string(merged), "\n===\n") {
		t.Fatalf("unexpected merged text: %q", merged)
	}

	// 4. Folio-only mode with JSON mark.
	markDir := t.TempDir()
	args = append([]string{
		"--strip-folio-mode", "folio",
		"--folio-json", "mark",
		"--output-dir", markDir,
	}, jsonPaths...)
	if code := run(args); code != 0 {
		t.Fatalf("folio mark run failed: code=%d", code)
	}
	mr, err := ocr.ReadJSON(filepath.Join(markDir, "page-001.jpg.json"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(mr.Text, "献 辞") || strings.Contains(mr.Text, "017") {
		t.Fatalf("folio-only mark text unexpected: %q", mr.Text)
	}
	if mr.Line[len(mr.Line)-1].Folio != "folio" {
		t.Fatalf("folio-only mark line tag missing: %+v", mr.Line[len(mr.Line)-1])
	}
}

func TestParseVersionArg(t *testing.T) {
	opts, help, err := parseArgs([]string{"--version"})
	if err != nil || help || !opts.version {
		t.Fatalf("unexpected opts=%+v help=%v err=%v", opts, help, err)
	}
	if code := run([]string{"--version"}); code != 0 {
		t.Fatalf("run(--version) exit code got %d, want 0", code)
	}
}

func TestFormatVersion(t *testing.T) {
	cases := []struct {
		name     string
		explicit string
		bi       *debug.BuildInfo
		want     string
	}{
		{
			name:     "explicit ldflags",
			explicit: "v0.1.0",
			bi: &debug.BuildInfo{
				GoVersion: "go1.27.5",
				Main:      debug.Module{Version: "(devel)"},
			},
			want: "shahon v0.1.0 (go1.27.5 linux/amd64)",
		},
		{
			name: "module version tag",
			bi: &debug.BuildInfo{
				GoVersion: "go1.26.0",
				Main:      debug.Module{Version: "v0.2.3"},
			},
			want: "shahon v0.2.3 (go1.26.0 linux/amd64)",
		},
		{
			name: "devel clean vcs",
			bi: &debug.BuildInfo{
				GoVersion: "go1.27.5",
				Main:      debug.Module{Version: "(devel)"},
				Settings: []debug.BuildSetting{
					{Key: "vcs.revision", Value: "9ed9faf1234567890abcdef"},
					{Key: "vcs.modified", Value: "false"},
				},
			},
			want: "shahon dev (9ed9faf, go1.27.5 linux/amd64)",
		},
		{
			name: "devel dirty vcs",
			bi: &debug.BuildInfo{
				GoVersion: "go1.27.5",
				Main:      debug.Module{Version: "(devel)"},
				Settings: []debug.BuildSetting{
					{Key: "vcs.revision", Value: "9ed9faf1234567890abcdef"},
					{Key: "vcs.modified", Value: "true"},
				},
			},
			want: "shahon dev (9ed9faf+dirty, go1.27.5 linux/amd64)",
		},
		{
			name: "nil build info",
			bi:   nil,
			want: "shahon dev (",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := formatVersion(tc.explicit, tc.bi, "linux", "amd64")
			if tc.bi == nil {
				if !strings.HasPrefix(got, tc.want) || !strings.HasSuffix(got, " linux/amd64)") {
					t.Fatalf("got %q, want prefix %q", got, tc.want)
				}
				return
			}
			if got != tc.want {
				t.Fatalf("got %q, want %q", got, tc.want)
			}
		})
	}
}

func writeFakeModelsForCLI(t *testing.T, dir string, files ...string) {
	t.Helper()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, f := range files {
		if err := os.WriteFile(filepath.Join(dir, f), []byte(f), 0o600); err != nil {
			t.Fatal(err)
		}
	}
}

func TestModelDirAutoDiscoveryAndDoctor(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("HOME", tmp)
	t.Setenv("XDG_CACHE_HOME", filepath.Join(tmp, "xdg"))
	t.Setenv("HF_HOME", filepath.Join(tmp, "hf"))
	t.Setenv("SHAHON_MODEL_DIR", "")

	// No models anywhere: doctorCheckModels reports all 3 missing, JSON mode still succeeds.
	if got := doctorCheckModels(""); got != len(modelpath.RequiredFiles) {
		t.Fatalf("doctorCheckModels(empty) = %d, want %d", got, len(modelpath.RequiredFiles))
	}
	jsonDir := t.TempDir()
	outDir := t.TempDir()
	jsonPaths := writeSyntheticBookJSONs(t, jsonDir, 6)
	args := append([]string{"--strip-folio", "--dry-run", "--output-dir", outDir}, jsonPaths...)
	if code := run(args); code != 0 {
		t.Fatalf("JSON direct mode without models failed: code=%d", code)
	}

	// Populate HF cache refs/main snapshot.
	repoBase := filepath.Join(tmp, "hf", "hub", modelpath.HFRepoDir)
	snapDir := filepath.Join(repoBase, "snapshots", "rev1")
	writeFakeModelsForCLI(t, snapDir, modelpath.RequiredFiles...)
	if err := os.MkdirAll(filepath.Join(repoBase, "refs"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repoBase, "refs", "main"), []byte("rev1\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	opts, _, err := parseArgs([]string{"--doctor"})
	if err != nil {
		t.Fatal(err)
	}
	rc, _ := buildRunContext(opts)
	if rc.modelDirErr != nil || rc.modelDir != snapDir || rc.configDir != snapDir {
		t.Fatalf("buildRunContext(HF cache) = (modelDir=%q, configDir=%q, err=%v), want %q",
			rc.modelDir, rc.configDir, rc.modelDirErr, snapDir)
	}
	if got := doctorCheckModels(""); got != 0 {
		t.Fatalf("doctorCheckModels(HF cache) = %d, want 0", got)
	}

	// Explicit --model-dir takes precedence over HF cache.
	cliDir := filepath.Join(tmp, "cli-models")
	writeFakeModelsForCLI(t, cliDir, modelpath.RequiredFiles...)
	opts, _, err = parseArgs([]string{"--doctor", "--model-dir", cliDir})
	if err != nil {
		t.Fatal(err)
	}
	rc, _ = buildRunContext(opts)
	if rc.modelDirErr != nil || rc.modelDir != cliDir || rc.configDir != cliDir {
		t.Fatalf("buildRunContext(--model-dir) = (modelDir=%q, configDir=%q, err=%v), want %q",
			rc.modelDir, rc.configDir, rc.modelDirErr, cliDir)
	}

	// Explicit directory with 1 missing file reports missing=1 without falling back.
	partialDir := filepath.Join(tmp, "partial")
	writeFakeModelsForCLI(t, partialDir, "TextDetector.onnx", "TransformerEncoder.onnx")
	if got := doctorCheckModels(partialDir); got != 1 {
		t.Fatalf("doctorCheckModels(partial) = %d, want 1", got)
	}
}
