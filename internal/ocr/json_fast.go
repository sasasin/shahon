package ocr

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"
	"unicode/utf8"
)

const hexLower = "0123456789abcdef"

func appendEscapedASCII(dst []byte, b byte) []byte {
	switch b {
	case '\\', '"':
		return append(dst, '\\', b)
	case '\n':
		return append(dst, '\\', 'n')
	case '\r':
		return append(dst, '\\', 'r')
	case '\t':
		return append(dst, '\\', 't')
	default:
		return append(dst, '\\', 'u', '0', '0', hexLower[b>>4], hexLower[b&0xF])
	}
}

// appendJSONString appends s encoded as a JSON string matching encoding/json with SetEscapeHTML(false).
func appendJSONString(dst []byte, s string) []byte {
	dst = append(dst, '"')
	start := 0
	for i := 0; i < len(s); {
		if b := s[i]; b < utf8.RuneSelf {
			if b >= 0x20 && b != '\\' && b != '"' {
				i++
				continue
			}
			dst = appendEscapedASCII(append(dst, s[start:i]...), b)
			i++
			start = i
			continue
		}
		c, size := utf8.DecodeRuneInString(s[i:])
		switch {
		case c == utf8.RuneError && size == 1:
			dst = append(append(dst, s[start:i]...), "\xef\xbf\xbd"...)
			start = i + size
		case c == '\u2028' || c == '\u2029':
			dst = append(append(append(dst, s[start:i]...), `\u202`...), hexLower[c&0xF])
			start = i + size
		}
		i += size
	}
	return append(append(dst, s[start:]...), '"')
}

// appendJSONFloat32 matches Go encoding/json float32 formatting exactly.
func appendJSONFloat32(dst []byte, f float32) ([]byte, bool) {
	f64 := float64(f)
	if math.IsInf(f64, 0) || math.IsNaN(f64) {
		return dst, false
	}
	abs := math.Abs(f64)
	fmtByte := byte('f')
	if abs != 0 && (abs < 1e-6 || abs >= 1e21) {
		fmtByte = 'e'
	}
	dst = strconv.AppendFloat(dst, f64, fmtByte, -1, 32)
	if fmtByte == 'e' {
		n := len(dst)
		if n >= 4 && dst[n-4] == 'e' && dst[n-3] == '-' && dst[n-2] == '0' {
			dst[n-2] = dst[n-1]
			dst = dst[:n-1]
		}
	}
	return dst, true
}

func appendF32Field(dst []byte, sep string, v float32) ([]byte, bool) {
	dst = append(dst, sep...)
	return appendJSONFloat32(dst, v)
}

func appendBlocksJSON(buf []byte, blocks []BlockInfo) ([]byte, bool) {
	if blocks == nil {
		return append(buf, "null"...), true
	}
	if len(blocks) == 0 {
		return append(buf, "[]"...), true
	}
	buf = append(buf, "[\n"...)
	var ok bool
	for i := range blocks {
		blk := &blocks[i]
		buf = strconv.AppendInt(append(buf, "    {\n      \"blockidx\": "...), int64(blk.BlockIdx), 10)
		buf = appendJSONString(append(buf, ",\n      \"text\": "...), blk.Text)
		buf = strconv.AppendInt(append(buf, ",\n      \"vertical\": "...), int64(blk.Vertical), 10)
		if buf, ok = appendF32Field(buf, ",\n      \"x1\": ", blk.X1); !ok {
			return nil, false
		}
		if buf, ok = appendF32Field(buf, ",\n      \"x2\": ", blk.X2); !ok {
			return nil, false
		}
		if buf, ok = appendF32Field(buf, ",\n      \"y1\": ", blk.Y1); !ok {
			return nil, false
		}
		if buf, ok = appendF32Field(buf, ",\n      \"y2\": ", blk.Y2); !ok {
			return nil, false
		}
		if blk.Folio != "" {
			buf = appendJSONString(append(buf, ",\n      \"folio\": "...), blk.Folio)
		}
		buf = append(buf, "\n    }"...)
		if i+1 < len(blocks) {
			buf = append(buf, ',')
		}
		buf = append(buf, '\n')
	}
	return append(buf, "  ]"...), true
}

func appendBoxesJSON(buf []byte, boxes []BoxInfo) ([]byte, bool) {
	if boxes == nil {
		return append(buf, "null"...), true
	}
	if len(boxes) == 0 {
		return append(buf, "[]"...), true
	}
	buf = append(buf, "[\n"...)
	var ok bool
	for i := range boxes {
		bx := &boxes[i]
		buf = strconv.AppendInt(append(buf, "    {\n      \"blockidx\": "...), int64(bx.BlockIdx), 10)
		buf = strconv.AppendInt(append(buf, ",\n      \"lineidx\": "...), int64(bx.LineIdx), 10)
		buf = strconv.AppendInt(append(buf, ",\n      \"subidx\": "...), int64(bx.SubIdx), 10)
		buf = appendJSONString(append(buf, ",\n      \"text\": "...), bx.Text)
		buf = strconv.AppendInt(append(buf, ",\n      \"vertical\": "...), int64(bx.Vertical), 10)
		if buf, ok = appendF32Field(buf, ",\n      \"cx\": ", bx.CX); !ok {
			return nil, false
		}
		if buf, ok = appendF32Field(buf, ",\n      \"cy\": ", bx.CY); !ok {
			return nil, false
		}
		if buf, ok = appendF32Field(buf, ",\n      \"w\": ", bx.W); !ok {
			return nil, false
		}
		if buf, ok = appendF32Field(buf, ",\n      \"h\": ", bx.H); !ok {
			return nil, false
		}
		buf = strconv.AppendInt(append(buf, ",\n      \"ruby\": "...), int64(bx.Ruby), 10)
		buf = strconv.AppendInt(append(buf, ",\n      \"rubybase\": "...), int64(bx.RubyBase), 10)
		buf = strconv.AppendInt(append(buf, ",\n      \"emphasis\": "...), int64(bx.Emphasis), 10)
		if bx.Folio != "" {
			buf = appendJSONString(append(buf, ",\n      \"folio\": "...), bx.Folio)
		}
		buf = append(buf, "\n    }"...)
		if i+1 < len(boxes) {
			buf = append(buf, ',')
		}
		buf = append(buf, '\n')
	}
	return append(buf, "  ]"...), true
}

func appendLinesJSON(buf []byte, lines []LineInfo) ([]byte, bool) {
	if lines == nil {
		return append(buf, "null"...), true
	}
	if len(lines) == 0 {
		return append(buf, "[]"...), true
	}
	buf = append(buf, "[\n"...)
	var ok bool
	for i := range lines {
		ln := &lines[i]
		buf = strconv.AppendInt(append(buf, "    {\n      \"blockidx\": "...), int64(ln.BlockIdx), 10)
		buf = strconv.AppendInt(append(buf, ",\n      \"lineidx\": "...), int64(ln.LineIdx), 10)
		buf = appendJSONString(append(buf, ",\n      \"text\": "...), ln.Text)
		buf = strconv.AppendInt(append(buf, ",\n      \"vertical\": "...), int64(ln.Vertical), 10)
		if buf, ok = appendF32Field(buf, ",\n      \"x1\": ", ln.X1); !ok {
			return nil, false
		}
		if buf, ok = appendF32Field(buf, ",\n      \"x2\": ", ln.X2); !ok {
			return nil, false
		}
		if buf, ok = appendF32Field(buf, ",\n      \"y1\": ", ln.Y1); !ok {
			return nil, false
		}
		if buf, ok = appendF32Field(buf, ",\n      \"y2\": ", ln.Y2); !ok {
			return nil, false
		}
		if ln.Folio != "" {
			buf = appendJSONString(append(buf, ",\n      \"folio\": "...), ln.Folio)
		}
		buf = append(buf, "\n    }"...)
		if i+1 < len(lines) {
			buf = append(buf, ',')
		}
		buf = append(buf, '\n')
	}
	return append(buf, "  ]"...), true
}

func marshalResultPretty(res *Result) ([]byte, error) {
	fallback := func() ([]byte, error) {
		var b bytes.Buffer
		enc := json.NewEncoder(&b)
		enc.SetEscapeHTML(false)
		enc.SetIndent("", "  ")
		if err := enc.Encode(res); err != nil {
			return nil, fmt.Errorf("encode json: %w", err)
		}
		return b.Bytes(), nil
	}
	if res == nil {
		return fallback()
	}
	est := 64 + len(res.Block)*96 + len(res.Box)*160 + len(res.Line)*128 + len(res.Text)
	buf := make([]byte, 0, est)
	var ok bool
	if buf, ok = appendBlocksJSON(append(buf, "{\n  \"block\": "...), res.Block); !ok {
		return fallback()
	}
	if buf, ok = appendBoxesJSON(append(buf, ",\n  \"box\": "...), res.Box); !ok {
		return fallback()
	}
	if buf, ok = appendLinesJSON(append(buf, ",\n  \"line\": "...), res.Line); !ok {
		return fallback()
	}
	buf = appendJSONString(append(buf, ",\n  \"text\": "...), res.Text)
	return append(buf, "\n}\n"...), nil
}

// WriteJSON writes res as formatted UTF-8 JSON without HTML escaping.
func WriteJSON(path string, res *Result) error {
	data, err := marshalResultPretty(res)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}
