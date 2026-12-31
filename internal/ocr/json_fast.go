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

// appendJSONString appends s encoded as a JSON string matching encoding/json with SetEscapeHTML(false).
func appendJSONString(dst []byte, s string) []byte {
	dst = append(dst, '"')
	start := 0
	for i := 0; i < len(s); {
		b := s[i]
		if b < utf8.RuneSelf {
			if b >= 0x20 && b != '\\' && b != '"' {
				i++
				continue
			}
			if start < i {
				dst = append(dst, s[start:i]...)
			}
			switch b {
			case '\\', '"':
				dst = append(dst, '\\', b)
			case '\n':
				dst = append(dst, '\\', 'n')
			case '\r':
				dst = append(dst, '\\', 'r')
			case '\t':
				dst = append(dst, '\\', 't')
			default:
				dst = append(dst, '\\', 'u', '0', '0', hexLower[b>>4], hexLower[b&0xF])
			}
			i++
			start = i
			continue
		}
		c, size := utf8.DecodeRuneInString(s[i:])
		if c == utf8.RuneError && size == 1 {
			if start < i {
				dst = append(dst, s[start:i]...)
			}
			dst = append(dst, "\xef\xbf\xbd"...)
			i += size
			start = i
			continue
		}
		if c == '\u2028' || c == '\u2029' {
			if start < i {
				dst = append(dst, s[start:i]...)
			}
			dst = append(dst, `\u202`...)
			dst = append(dst, hexLower[c&0xF])
			i += size
			start = i
			continue
		}
		i += size
	}
	if start < len(s) {
		dst = append(dst, s[start:]...)
	}
	return append(dst, '"')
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

func marshalResultPretty(res *Result) ([]byte, error) {
	est := 64 + len(res.Block)*96 + len(res.Box)*160 + len(res.Line)*128 + len(res.Text)
	buf := make([]byte, 0, est)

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

	var ok bool
	buf = append(buf, "{\n  \"block\": "...)
	switch {
	case res.Block == nil:
		buf = append(buf, "null"...)
	case len(res.Block) == 0:
		buf = append(buf, "[]"...)
	default:
		buf = append(buf, "[\n"...)
		for i := range res.Block {
			blk := &res.Block[i]
			buf = append(buf, "    {\n      \"blockidx\": "...)
			buf = strconv.AppendInt(buf, int64(blk.BlockIdx), 10)
			buf = append(buf, ",\n      \"text\": "...)
			buf = appendJSONString(buf, blk.Text)
			buf = append(buf, ",\n      \"vertical\": "...)
			buf = strconv.AppendInt(buf, int64(blk.Vertical), 10)
			buf = append(buf, ",\n      \"x1\": "...)
			if buf, ok = appendJSONFloat32(buf, blk.X1); !ok {
				return fallback()
			}
			buf = append(buf, ",\n      \"x2\": "...)
			if buf, ok = appendJSONFloat32(buf, blk.X2); !ok {
				return fallback()
			}
			buf = append(buf, ",\n      \"y1\": "...)
			if buf, ok = appendJSONFloat32(buf, blk.Y1); !ok {
				return fallback()
			}
			buf = append(buf, ",\n      \"y2\": "...)
			if buf, ok = appendJSONFloat32(buf, blk.Y2); !ok {
				return fallback()
			}
			if blk.Folio != "" {
				buf = append(buf, ",\n      \"folio\": "...)
				buf = appendJSONString(buf, blk.Folio)
			}
			buf = append(buf, "\n    }"...)
			if i+1 < len(res.Block) {
				buf = append(buf, ',')
			}
			buf = append(buf, '\n')
		}
		buf = append(buf, "  ]"...)
	}

	buf = append(buf, ",\n  \"box\": "...)
	switch {
	case res.Box == nil:
		buf = append(buf, "null"...)
	case len(res.Box) == 0:
		buf = append(buf, "[]"...)
	default:
		buf = append(buf, "[\n"...)
		for i := range res.Box {
			bx := &res.Box[i]
			buf = append(buf, "    {\n      \"blockidx\": "...)
			buf = strconv.AppendInt(buf, int64(bx.BlockIdx), 10)
			buf = append(buf, ",\n      \"lineidx\": "...)
			buf = strconv.AppendInt(buf, int64(bx.LineIdx), 10)
			buf = append(buf, ",\n      \"subidx\": "...)
			buf = strconv.AppendInt(buf, int64(bx.SubIdx), 10)
			buf = append(buf, ",\n      \"text\": "...)
			buf = appendJSONString(buf, bx.Text)
			buf = append(buf, ",\n      \"vertical\": "...)
			buf = strconv.AppendInt(buf, int64(bx.Vertical), 10)
			buf = append(buf, ",\n      \"cx\": "...)
			if buf, ok = appendJSONFloat32(buf, bx.CX); !ok {
				return fallback()
			}
			buf = append(buf, ",\n      \"cy\": "...)
			if buf, ok = appendJSONFloat32(buf, bx.CY); !ok {
				return fallback()
			}
			buf = append(buf, ",\n      \"w\": "...)
			if buf, ok = appendJSONFloat32(buf, bx.W); !ok {
				return fallback()
			}
			buf = append(buf, ",\n      \"h\": "...)
			if buf, ok = appendJSONFloat32(buf, bx.H); !ok {
				return fallback()
			}
			buf = append(buf, ",\n      \"ruby\": "...)
			buf = strconv.AppendInt(buf, int64(bx.Ruby), 10)
			buf = append(buf, ",\n      \"rubybase\": "...)
			buf = strconv.AppendInt(buf, int64(bx.RubyBase), 10)
			buf = append(buf, ",\n      \"emphasis\": "...)
			buf = strconv.AppendInt(buf, int64(bx.Emphasis), 10)
			if bx.Folio != "" {
				buf = append(buf, ",\n      \"folio\": "...)
				buf = appendJSONString(buf, bx.Folio)
			}
			buf = append(buf, "\n    }"...)
			if i+1 < len(res.Box) {
				buf = append(buf, ',')
			}
			buf = append(buf, '\n')
		}
		buf = append(buf, "  ]"...)
	}

	buf = append(buf, ",\n  \"line\": "...)
	switch {
	case res.Line == nil:
		buf = append(buf, "null"...)
	case len(res.Line) == 0:
		buf = append(buf, "[]"...)
	default:
		buf = append(buf, "[\n"...)
		for i := range res.Line {
			ln := &res.Line[i]
			buf = append(buf, "    {\n      \"blockidx\": "...)
			buf = strconv.AppendInt(buf, int64(ln.BlockIdx), 10)
			buf = append(buf, ",\n      \"lineidx\": "...)
			buf = strconv.AppendInt(buf, int64(ln.LineIdx), 10)
			buf = append(buf, ",\n      \"text\": "...)
			buf = appendJSONString(buf, ln.Text)
			buf = append(buf, ",\n      \"vertical\": "...)
			buf = strconv.AppendInt(buf, int64(ln.Vertical), 10)
			buf = append(buf, ",\n      \"x1\": "...)
			if buf, ok = appendJSONFloat32(buf, ln.X1); !ok {
				return fallback()
			}
			buf = append(buf, ",\n      \"x2\": "...)
			if buf, ok = appendJSONFloat32(buf, ln.X2); !ok {
				return fallback()
			}
			buf = append(buf, ",\n      \"y1\": "...)
			if buf, ok = appendJSONFloat32(buf, ln.Y1); !ok {
				return fallback()
			}
			buf = append(buf, ",\n      \"y2\": "...)
			if buf, ok = appendJSONFloat32(buf, ln.Y2); !ok {
				return fallback()
			}
			if ln.Folio != "" {
				buf = append(buf, ",\n      \"folio\": "...)
				buf = appendJSONString(buf, ln.Folio)
			}
			buf = append(buf, "\n    }"...)
			if i+1 < len(res.Line) {
				buf = append(buf, ',')
			}
			buf = append(buf, '\n')
		}
		buf = append(buf, "  ]"...)
	}

	buf = append(buf, ",\n  \"text\": "...)
	buf = appendJSONString(buf, res.Text)
	buf = append(buf, "\n}\n"...)
	return buf, nil
}

// WriteJSON writes res as formatted UTF-8 JSON without HTML escaping.
func WriteJSON(path string, res *Result) error {
	data, err := marshalResultPretty(res)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}
