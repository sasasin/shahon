package ocr

import "strings"

// NormalizeOCRText normalizes line endings and trims surrounding whitespace for text comparisons.
func NormalizeOCRText(s string) string {
	return strings.TrimSpace(strings.ReplaceAll(s, "\r\n", "\n"))
}

// EditDistanceRunes computes Levenshtein edit distance over rune slices using O(min(len(a), len(b))) memory.
func EditDistanceRunes(a, b []rune) int {
	if len(a) == 0 {
		return len(b)
	}
	if len(b) == 0 {
		return len(a)
	}
	// Ensure b is the shorter slice to minimize memory usage.
	if len(b) > len(a) {
		a, b = b, a
	}
	prev := make([]int, len(b)+1)
	curr := make([]int, len(b)+1)
	for j := 0; j <= len(b); j++ {
		prev[j] = j
	}
	for i := 1; i <= len(a); i++ {
		curr[0] = i
		ai := a[i-1]
		for j := 1; j <= len(b); j++ {
			cost := 0
			if ai != b[j-1] {
				cost = 1
			}
			del := prev[j] + 1
			ins := curr[j-1] + 1
			sub := prev[j-1] + cost
			m := del
			if ins < m {
				m = ins
			}
			if sub < m {
				m = sub
			}
			curr[j] = m
		}
		prev, curr = curr, prev
	}
	return prev[len(b)]
}

// ComputeCER computes rune-level Character Error Rate after text normalization.
func ComputeCER(got, want string) (edits int, refRunes int, cer float64) {
	gr := []rune(NormalizeOCRText(got))
	wr := []rune(NormalizeOCRText(want))
	refRunes = len(wr)
	edits = EditDistanceRunes(gr, wr)
	if refRunes == 0 {
		if len(gr) == 0 {
			return 0, 0, 0
		}
		return edits, 0, 1.0
	}
	return edits, refRunes, float64(edits) / float64(refRunes)
}
