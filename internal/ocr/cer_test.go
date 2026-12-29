package ocr

import (
	"math"
	"testing"
)

func TestComputeCER(t *testing.T) {
	cases := []struct {
		name      string
		got, want string
		edits     int
		refRunes  int
		cer       float64
	}{
		{"exact_match", "｜漢字《かんじ》\n", "｜漢字《かんじ》", 0, 8, 0.0},
		{"crlf_normalized", "あいう\r\nえお", "あいう\nえお", 0, 6, 0.0},
		{"one_sub", "日本語の漢字", "日本語の漢宇", 1, 6, 1.0 / 6.0},
		{"one_ins", "あいうえ", "あいう", 1, 3, 1.0 / 3.0},
		{"one_del", "あい", "あいう", 1, 3, 1.0 / 3.0},
		{"both_empty", "  \n", "", 0, 0, 0.0},
		{"empty_ref_nonempty_got", "abc", "", 3, 0, 1.0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			edits, ref, cer := ComputeCER(tc.got, tc.want)
			if edits != tc.edits || ref != tc.refRunes || math.Abs(cer-tc.cer) > 1e-12 {
				t.Fatalf("ComputeCER(%q, %q) = (%d, %d, %.12f), want (%d, %d, %.12f)",
					tc.got, tc.want, edits, ref, cer, tc.edits, tc.refRunes, tc.cer)
			}
		})
	}
}
