package ocr

import (
	"bytes"
	"encoding/json"
	"math"
	"testing"
)

func TestMarshalResultPrettyExactParity(t *testing.T) {
	cases := []*Result{
		{
			Text: "empty",
		},
		{
			Block: []BlockInfo{
				{BlockIdx: 0, Text: "日本語\"\\\n\t\r\x01\u2028\u2029<>", Vertical: 1, X1: 0, X2: 123.456, Y1: -0, Y2: 1e-7, Folio: "head"},
				{BlockIdx: 1, Text: "plain", Vertical: 0, X1: 1e22, X2: 0.5, Y1: 100, Y2: 200},
			},
			Box: []BoxInfo{
				{BlockIdx: 0, LineIdx: 0, SubIdx: 0, Text: "あ", Vertical: 1, CX: 10.25, CY: 20.5, W: 30, H: 40, Ruby: 0, RubyBase: 1, Emphasis: 0, Folio: "folio"},
				{BlockIdx: 0, LineIdx: 0, SubIdx: 1, Text: "\xff", Vertical: 1, CX: 1e-9, CY: float32(math.Copysign(0, -1)), W: 1, H: 1},
			},
			Line: []LineInfo{
				{BlockIdx: 0, LineIdx: 0, Text: "あ\x1fい", Vertical: 1, X1: 1, X2: 2, Y1: 3, Y2: 4, Folio: "folio+head"},
			},
			Text: "あ\x1fい",
		},
	}
	for i, tc := range cases {
		var std bytes.Buffer
		enc := json.NewEncoder(&std)
		enc.SetEscapeHTML(false)
		enc.SetIndent("", "  ")
		if err := enc.Encode(tc); err != nil {
			t.Fatal(err)
		}
		got, err := marshalResultPretty(tc)
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got, std.Bytes()) {
			t.Fatalf("case %d mismatch:\nGOT:\n%q\nWANT:\n%q", i, string(got), std.String())
		}
	}
}
