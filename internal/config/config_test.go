package config

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLoadConfigsAndIgnoredKeys(t *testing.T) {
	dir := t.TempDir()
	param := "detect_cut_off:0.45\nblank_cutoff:15\nresize:1.5\nuse_TensorRT:1\nuse_DirectML:1\nDML_GPU_id:-1\n"
	if err := os.WriteFile(filepath.Join(dir, "param.config"), []byte(param), 0o644); err != nil {
		t.Fatal(err)
	}
	ruby := "raw_output:0\noutput_text:0\noutput_ruby:1\nbefore_ruby:[\nseparator_ruby::\nafter_ruby:]\n"
	if err := os.WriteFile(filepath.Join(dir, "ruby.config"), []byte(ruby), 0o644); err != nil {
		t.Fatal(err)
	}
	path := "output_dir:/tmp/out\noverride:1\n"
	if err := os.WriteFile(filepath.Join(dir, "path.config"), []byte(path), 0o644); err != nil {
		t.Fatal(err)
	}

	p := LoadParamConfig(dir)
	if p.DetectCutOff != 0.45 || p.BlankCutoff != 15 || p.Resize != 1.5 {
		t.Fatalf("unexpected param config: %+v", p)
	}
	if len(p.IgnoredKeys) != 3 {
		t.Fatalf("expected 3 ignored Windows keys, got %v", p.IgnoredKeys)
	}
	r := LoadRubyConfig(dir)
	if r.OutputText || r.BeforeRuby != "[" || r.SeparatorRuby != ":" || r.AfterRuby != "]" {
		t.Fatalf("unexpected ruby config: %+v", r)
	}
	pc := LoadPathConfig(dir)
	if pc.OutputDir != "/tmp/out" || !pc.Override {
		t.Fatalf("unexpected path config: %+v", pc)
	}
}

func TestApplyRuby(t *testing.T) {
	raw := "日本語の\uFFF9漢字\uFFFAかんじ\uFFFBは\uFFF9難\uFFFAむずか\uFFFBしい。"
	if got := ApplyRuby(raw, DefaultRubyConfig()); got != "日本語の｜漢字《かんじ》は｜難《むずか》しい。" {
		t.Fatalf("default ruby: got %q", got)
	}
	noRuby := DefaultRubyConfig()
	noRuby.OutputRuby = false
	if got := ApplyRuby(raw, noRuby); got != "日本語の｜漢字》は｜難》しい。" {
		t.Fatalf("no ruby: got %q", got)
	}
	rawCfg := DefaultRubyConfig()
	rawCfg.RawOutput = true
	if got := ApplyRuby(raw, rawCfg); got != raw {
		t.Fatalf("raw ruby: got %q", got)
	}
}

func TestResolveOutputPathCollision(t *testing.T) {
	dir := t.TempDir()
	in := filepath.Join(dir, "a.png")
	p0, err := ResolveOutputPath(in, dir, false)
	if err != nil {
		t.Fatal(err)
	}
	if p0 != filepath.Join(dir, "a.png.json") {
		t.Fatalf("got %s", p0)
	}
	if err := os.WriteFile(p0, []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
	p1, err := ResolveOutputPath(in, dir, false)
	if err != nil {
		t.Fatal(err)
	}
	if p1 != filepath.Join(dir, "a.png.1.json") {
		t.Fatalf("got %s", p1)
	}
	pOver, err := ResolveOutputPath(in, dir, true)
	if err != nil {
		t.Fatal(err)
	}
	if pOver != filepath.Join(dir, "a.png.json") {
		t.Fatalf("override got %s", pOver)
	}
}

func TestResolveOutputPathWithSuffixAndJSONInput(t *testing.T) {
	dir := t.TempDir()
	inJSON := filepath.Join(dir, "page001.jpg.json")
	p0, err := ResolveOutputPathWithSuffix(inJSON, dir, ".clean", false)
	if err != nil {
		t.Fatal(err)
	}
	want0 := filepath.Join(dir, "page001.jpg.clean.json")
	if p0 != want0 {
		t.Fatalf("got %s, want %s", p0, want0)
	}
	if err := os.WriteFile(p0, []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
	p1, err := ResolveOutputPathWithSuffix(inJSON, dir, ".clean", false)
	if err != nil {
		t.Fatal(err)
	}
	want1 := filepath.Join(dir, "page001.jpg.clean.1.json")
	if p1 != want1 {
		t.Fatalf("collision got %s, want %s", p1, want1)
	}
	pOver, err := ResolveOutputPathWithSuffix(inJSON, "", "", true)
	if err != nil {
		t.Fatal(err)
	}
	if pOver != inJSON {
		t.Fatalf("override json input got %s, want %s", pOver, inJSON)
	}
}
