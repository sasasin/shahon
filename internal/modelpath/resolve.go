package modelpath

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

const (
	// HFRepoID is the upstream Hugging Face repository ID for findtextCenterNet ONNX models.
	HFRepoID = "lithium0003/findtextCenterNet"
	// HFRepoDir is the Hugging Face hub cache folder name for HFRepoID.
	HFRepoDir = "models--lithium0003--findtextCenterNet"
	// DownloadHint is the CLI command shown when required model files cannot be located.
	DownloadHint = "uvx hf download lithium0003/findtextCenterNet TextDetector.onnx TransformerEncoder.onnx TransformerDecoder.onnx"
)

// RequiredFiles enumerates the ONNX model files required by shahon.
var RequiredFiles = []string{
	"TextDetector.onnx",
	"TransformerEncoder.onnx",
	"TransformerDecoder.onnx",
}

// Options configures model directory resolution.
type Options struct {
	ModelDir string // explicit directory override (--model-dir / --engine-dir)
}

// ExplicitDir returns the trimmed explicit model directory from modelDir or SHAHON_MODEL_DIR.
func ExplicitDir(modelDir string) string {
	if d := strings.TrimSpace(modelDir); d != "" {
		return d
	}
	return strings.TrimSpace(os.Getenv("SHAHON_MODEL_DIR"))
}

// MissingFiles returns the subset of RequiredFiles not present as regular files (following symlinks) in dir.
func MissingFiles(dir string) []string {
	var missing []string
	for _, name := range RequiredFiles {
		if !fileExists(filepath.Join(dir, name)) {
			missing = append(missing, name)
		}
	}
	return missing
}

// HasAllModels reports whether all RequiredFiles exist as regular files (following symlinks) in dir.
func HasAllModels(dir string) bool {
	return len(MissingFiles(dir)) == 0
}

// HFCacheHubDirs returns candidate Hugging Face hub cache directories in search order without duplicates.
func HFCacheHubDirs() []string {
	var dirs []string
	add := func(cand string) {
		if cand != "" && !slices.Contains(dirs, cand) {
			dirs = append(dirs, cand)
		}
	}
	if hf := strings.TrimSpace(os.Getenv("HF_HOME")); hf != "" {
		add(filepath.Join(hf, "hub"))
	}
	if cacheDir, err := os.UserCacheDir(); err == nil && cacheDir != "" {
		add(filepath.Join(cacheDir, "huggingface", "hub"))
	}
	if home, err := os.UserHomeDir(); err == nil && home != "" {
		add(filepath.Join(home, ".cache", "huggingface", "hub"))
	}
	return dirs
}

// ResolveDir locates a directory containing all RequiredFiles using precedence:
// 1. Explicit opts.ModelDir
// 2. SHAHON_MODEL_DIR
// 3. Hugging Face hub cache auto-discovery
// 4. Executable directory
func ResolveDir(opts Options) (string, error) {
	return resolveDir(opts, HFCacheHubDirs(), executableDir())
}

func resolveDir(opts Options, hubDirs []string, exeDir string) (string, error) {
	if dir := ExplicitDir(opts.ModelDir); dir != "" {
		missing := MissingFiles(dir)
		if len(missing) == 0 {
			return dir, nil
		}
		return "", fmt.Errorf("model files not found in %s (missing: %s); download with: %s",
			dir, strings.Join(missing, ", "), DownloadHint)
	}
	if cand, ok := findInHFCache(hubDirs); ok {
		return cand, nil
	}
	if exeDir != "" && HasAllModels(exeDir) {
		return exeDir, nil
	}
	return "", fmt.Errorf("ONNX models (%s) not found in Hugging Face cache or executable directory; download with: %s",
		strings.Join(RequiredFiles, ", "), DownloadHint)
}

func findInHFCache(hubDirs []string) (string, bool) {
	for _, hub := range hubDirs {
		base := filepath.Join(hub, HFRepoDir)
		if refBytes, err := os.ReadFile(filepath.Join(base, "refs", "main")); err == nil {
			rev := strings.TrimSpace(string(refBytes))
			if rev != "" {
				cand := filepath.Join(base, "snapshots", rev)
				if HasAllModels(cand) {
					return cand, true
				}
			}
		}
		if cand, ok := newestSnapshotDir(filepath.Join(base, "snapshots")); ok {
			return cand, true
		}
	}
	return "", false
}

func newestSnapshotDir(snapshotsDir string) (string, bool) {
	entries, err := os.ReadDir(snapshotsDir)
	if err != nil {
		return "", false
	}
	var bestDir string
	var bestMod int64
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		cand := filepath.Join(snapshotsDir, e.Name())
		mt, ok := snapshotModTime(cand)
		if !ok {
			continue
		}
		if bestDir == "" || mt > bestMod {
			bestDir = cand
			bestMod = mt
		}
	}
	return bestDir, bestDir != ""
}

func snapshotModTime(dir string) (int64, bool) {
	var maxMod int64
	for i, name := range RequiredFiles {
		st, err := os.Stat(filepath.Join(dir, name))
		if err != nil || st.IsDir() {
			return 0, false
		}
		mt := st.ModTime().UnixNano()
		if i == 0 || mt > maxMod {
			maxMod = mt
		}
	}
	return maxMod, true
}

func executableDir() string {
	exe, err := os.Executable()
	if err != nil {
		return ""
	}
	return filepath.Dir(exe)
}

func fileExists(path string) bool {
	st, err := os.Stat(path)
	return err == nil && !st.IsDir()
}
