package modelpath

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func isolateEnv(t *testing.T, tmp string) {
	t.Helper()
	t.Setenv("HOME", tmp)
	t.Setenv("XDG_CACHE_HOME", filepath.Join(tmp, "xdg"))
	t.Setenv("HF_HOME", filepath.Join(tmp, "hf"))
	t.Setenv("SHAHON_MODEL_DIR", "")
}

func writeFakeModels(t *testing.T, dir string, files ...string) {
	t.Helper()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if len(files) == 0 {
		files = RequiredFiles
	}
	for _, name := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(name), 0o600); err != nil {
			t.Fatal(err)
		}
	}
}

func writeRefMain(t *testing.T, repoBase, rev string) {
	t.Helper()
	refsDir := filepath.Join(repoBase, "refs")
	if err := os.MkdirAll(refsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(refsDir, "main"), []byte(rev+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
}

func setDirModelsTime(t *testing.T, dir string, mt time.Time) {
	t.Helper()
	for _, name := range RequiredFiles {
		p := filepath.Join(dir, name)
		if _, err := os.Stat(p); err != nil {
			continue
		}
		if err := os.Chtimes(p, mt, mt); err != nil {
			t.Fatal(err)
		}
	}
}

func TestResolveDirPrecedenceAndHFCache(t *testing.T) {
	tmp := t.TempDir()
	isolateEnv(t, tmp)

	repoBase := filepath.Join(tmp, "hf", "hub", HFRepoDir)
	snapOld := filepath.Join(repoBase, "snapshots", "aaa")
	snapMain := filepath.Join(repoBase, "snapshots", "bbb")
	writeFakeModels(t, snapOld)
	writeFakeModels(t, snapMain)
	writeRefMain(t, repoBase, "bbb")

	got, err := ResolveDir(Options{})
	if err != nil || got != snapMain {
		t.Fatalf("ResolveDir(HF refs/main) = (%q, %v), want %q", got, err, snapMain)
	}

	// SHAHON_MODEL_DIR takes precedence over HF cache.
	envDir := filepath.Join(tmp, "env-models")
	writeFakeModels(t, envDir)
	t.Setenv("SHAHON_MODEL_DIR", envDir)
	got, err = ResolveDir(Options{})
	if err != nil || got != envDir {
		t.Fatalf("ResolveDir(SHAHON_MODEL_DIR) = (%q, %v), want %q", got, err, envDir)
	}

	// Options.ModelDir takes precedence over SHAHON_MODEL_DIR and HF cache.
	cliDir := filepath.Join(tmp, "cli-models")
	writeFakeModels(t, cliDir)
	got, err = ResolveDir(Options{ModelDir: cliDir})
	if err != nil || got != cliDir {
		t.Fatalf("ResolveDir(Options.ModelDir) = (%q, %v), want %q", got, err, cliDir)
	}

	// Incomplete explicit Options.ModelDir must error without falling back.
	incompleteCLI := filepath.Join(tmp, "incomplete-cli")
	writeFakeModels(t, incompleteCLI, "TextDetector.onnx")
	if _, err := ResolveDir(Options{ModelDir: incompleteCLI}); err == nil ||
		!strings.Contains(err.Error(), "TransformerEncoder.onnx") ||
		!strings.Contains(err.Error(), DownloadHint) {
		t.Fatalf("incomplete CLI dir error = %v, want missing file and download hint", err)
	}

	// Incomplete SHAHON_MODEL_DIR must error without falling back.
	incompleteEnv := filepath.Join(tmp, "incomplete-env")
	writeFakeModels(t, incompleteEnv, "TextDetector.onnx", "TransformerEncoder.onnx")
	t.Setenv("SHAHON_MODEL_DIR", incompleteEnv)
	if _, err := ResolveDir(Options{}); err == nil ||
		!strings.Contains(err.Error(), "TransformerDecoder.onnx") ||
		!strings.Contains(err.Error(), DownloadHint) {
		t.Fatalf("incomplete env dir error = %v, want missing file and download hint", err)
	}
}

func TestResolveDirHFSnapshotFallbackAndSymlinks(t *testing.T) {
	tmp := t.TempDir()
	isolateEnv(t, tmp)

	repoBase := filepath.Join(tmp, "hf", "hub", HFRepoDir)
	snapOld := filepath.Join(repoBase, "snapshots", "old")
	snapNew := filepath.Join(repoBase, "snapshots", "new")
	snapPartial := filepath.Join(repoBase, "snapshots", "partial")
	snapBrokenLink := filepath.Join(repoBase, "snapshots", "broken")
	blobsDir := filepath.Join(repoBase, "blobs")

	writeFakeModels(t, snapOld)
	t1 := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	setDirModelsTime(t, snapOld, t1)

	// snapNew uses symlinks into blobs/ (standard HF cache layout).
	if err := os.MkdirAll(blobsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(snapNew, 0o755); err != nil {
		t.Fatal(err)
	}
	t2 := time.Date(2026, 2, 1, 0, 0, 0, 0, time.UTC)
	for _, name := range RequiredFiles {
		blob := filepath.Join(blobsDir, "blob-"+name)
		if err := os.WriteFile(blob, []byte(name), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Chtimes(blob, t2, t2); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(filepath.Join("..", "..", "blobs", "blob-"+name), filepath.Join(snapNew, name)); err != nil {
			t.Fatal(err)
		}
	}

	// Partial snapshot with newer mtime must be skipped.
	writeFakeModels(t, snapPartial, "TextDetector.onnx")
	t3 := time.Date(2026, 3, 1, 0, 0, 0, 0, time.UTC)
	setDirModelsTime(t, snapPartial, t3)

	// Snapshot with a broken symlink must be skipped even when referenced by refs/main.
	writeFakeModels(t, snapBrokenLink, "TextDetector.onnx", "TransformerEncoder.onnx")
	if err := os.Symlink(filepath.Join("..", "..", "blobs", "nonexistent"), filepath.Join(snapBrokenLink, "TransformerDecoder.onnx")); err != nil {
		t.Fatal(err)
	}
	writeRefMain(t, repoBase, "broken")

	got, err := ResolveDir(Options{})
	if err != nil || got != snapNew {
		t.Fatalf("ResolveDir(fallback/symlink) = (%q, %v), want %q", got, err, snapNew)
	}

	// refs/main pointing to symlinked snapshot works directly.
	writeRefMain(t, repoBase, "new")
	got, err = ResolveDir(Options{})
	if err != nil || got != snapNew {
		t.Fatalf("ResolveDir(refs/main symlink) = (%q, %v), want %q", got, err, snapNew)
	}
}

func TestResolveDirXDGAndHomeCacheFallback(t *testing.T) {
	tmp := t.TempDir()
	isolateEnv(t, tmp)
	t.Setenv("HF_HOME", "")

	xdgSnap := filepath.Join(tmp, "xdg", "huggingface", "hub", HFRepoDir, "snapshots", "xdg-rev")
	homeSnap := filepath.Join(tmp, ".cache", "huggingface", "hub", HFRepoDir, "snapshots", "home-rev")
	writeFakeModels(t, homeSnap)

	got, err := ResolveDir(Options{})
	if err != nil || got != homeSnap {
		t.Fatalf("ResolveDir(HOME fallback) = (%q, %v), want %q", got, err, homeSnap)
	}

	writeFakeModels(t, xdgSnap)
	got, err = ResolveDir(Options{})
	if err != nil || got != xdgSnap {
		t.Fatalf("ResolveDir(XDG preferred over HOME) = (%q, %v), want %q", got, err, xdgSnap)
	}

	// Verify HFCacheHubDirs deduplicates identical paths.
	t.Setenv("XDG_CACHE_HOME", filepath.Join(tmp, ".cache"))
	t.Setenv("HF_HOME", filepath.Join(tmp, ".cache", "huggingface"))
	dirs := HFCacheHubDirs()
	seen := make(map[string]bool)
	for _, d := range dirs {
		if seen[d] {
			t.Fatalf("duplicate dir %q in HFCacheHubDirs() = %v", d, dirs)
		}
		seen[d] = true
	}
}

func TestResolveDirExeDirFallbackAndNotFound(t *testing.T) {
	tmp := t.TempDir()
	isolateEnv(t, tmp)

	hubDirs := []string{filepath.Join(tmp, "empty-hub")}
	exeDir := filepath.Join(tmp, "bin")
	writeFakeModels(t, exeDir)

	got, err := resolveDir(Options{}, hubDirs, exeDir)
	if err != nil || got != exeDir {
		t.Fatalf("resolveDir(exeDir fallback) = (%q, %v), want %q", got, err, exeDir)
	}

	if _, err := resolveDir(Options{}, hubDirs, filepath.Join(tmp, "no-models-bin")); err == nil ||
		!strings.Contains(err.Error(), DownloadHint) {
		t.Fatalf("resolveDir(not found) error = %v, want download hint", err)
	}
}
