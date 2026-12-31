package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestQualityScannersSynthetic(t *testing.T) {
	tmp := t.TempDir()

	// 1. nolint directive detection (comments only, string literals ignored)
	nlDirective := "//" + "nolint:errcheck"
	nlSrc := "package p\n" + nlDirective + "\nfunc f() { _ = \"" + nlDirective + "\" }\n"
	if err := os.WriteFile(filepath.Join(tmp, "nl.go"), []byte(nlSrc), 0o600); err != nil {
		t.Fatal(err)
	}
	nlHits, err := findNolintViolations(tmp)
	if err != nil {
		t.Fatal(err)
	}
	if len(nlHits) != 1 || !strings.Contains(nlHits[0], "nl.go:2") {
		t.Fatalf("findNolintViolations = %v, want single hit at nl.go:2", nlHits)
	}

	// 2. internal/ fmt.Print* detection
	intDir := filepath.Join(tmp, "internal", "pkg")
	if err := os.MkdirAll(intDir, 0o755); err != nil {
		t.Fatal(err)
	}
	prtSrc := "package pkg\nimport \"fmt\"\nfunc f() { fmt.Println(\"hi\") }\n"
	if err := os.WriteFile(filepath.Join(intDir, "a.go"), []byte(prtSrc), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(intDir, "a_test.go"), []byte(prtSrc), 0o600); err != nil {
		t.Fatal(err)
	}
	prtHits, err := findInternalFmtPrintViolations(tmp)
	if err != nil {
		t.Fatal(err)
	}
	if len(prtHits) != 1 || !strings.Contains(prtHits[0], "internal/pkg/a.go:3") {
		t.Fatalf("findInternalFmtPrintViolations = %v, want single hit at internal/pkg/a.go:3", prtHits)
	}

	// 3. Structural ratchet catches new violations and regressions.
	structDir := t.TempDir()
	deepSrc := `package p
func deep(a, b, c, d, e, f, g int) int {
	if a > 0 {
		if b > 0 {
			if c > 0 {
				if d > 0 {
					if e > 0 {
						return f + g
					}
				}
			}
		}
	}
	return 0
}
`
	if err := os.WriteFile(filepath.Join(structDir, "s.go"), []byte(deepSrc), 0o600); err != nil {
		t.Fatal(err)
	}
	v, err := checkStructuralRatchet(structDir, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(v) != 1 || !strings.Contains(v[0], "s.go::deep") {
		t.Fatalf("deep func = %v, want 1 hit", v)
	}
}

func TestQualityNoNolint(t *testing.T) {
	violations, err := findNolintViolations(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}

func TestQualityNoInternalFmtPrint(t *testing.T) {
	violations, err := findInternalFmtPrintViolations(filepath.Join("..", ".."))
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}

func TestQualityStructuralLimits(t *testing.T) {
	root := filepath.Join("..", "..")
	if os.Getenv("SHAHON_UPDATE_QUALITY_BASELINE") == "1" {
		snap, err := collectQualitySnapshot(root)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile("quality_baseline.go", []byte(formatBaselineGo(snap)), 0o600); err != nil {
			t.Fatal(err)
		}
		t.Log("updated quality_baseline.go")
		return
	}
	violations, err := checkStructuralRatchet(root, qualityBaselineFiles, qualityBaselineFuncs)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}
