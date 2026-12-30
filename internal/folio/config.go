package folio

import (
	"fmt"
	"strconv"
	"strings"
)

// Mode controls which marginal elements are removed.
type Mode string

const (
	ModeBoth   Mode = "both"
	ModeFolio  Mode = "folio"
	ModeHead   Mode = "head"
	ModeMargin Mode = "margin"
)

// ParseMode parses a strip-folio mode string.
func ParseMode(s string) (Mode, error) {
	switch Mode(strings.ToLower(strings.TrimSpace(s))) {
	case ModeBoth:
		return ModeBoth, nil
	case ModeFolio:
		return ModeFolio, nil
	case ModeHead:
		return ModeHead, nil
	case ModeMargin:
		return ModeMargin, nil
	default:
		return "", fmt.Errorf("不正な strip-folio-mode: %q (both | folio | head | margin)", s)
	}
}

// JSONMode controls how removals are reflected in output JSON files.
type JSONMode string

const (
	JSONRemove JSONMode = "remove"
	JSONMark   JSONMode = "mark"
	JSONKeep   JSONMode = "keep"
)

// ParseJSONMode parses a folio-json mode string.
func ParseJSONMode(s string) (JSONMode, error) {
	switch JSONMode(strings.ToLower(strings.TrimSpace(s))) {
	case JSONRemove:
		return JSONRemove, nil
	case JSONMark:
		return JSONMark, nil
	case JSONKeep:
		return JSONKeep, nil
	default:
		return "", fmt.Errorf("不正な folio-json: %q (remove | mark | keep)", s)
	}
}

// MarginSpec holds forced margin exclusion ratios (0.0..0.5) for each page edge.
type MarginSpec struct {
	Top    float64
	Right  float64
	Bottom float64
	Left   float64
}

// IsZero reports whether all margin values are zero.
func (m MarginSpec) IsZero() bool {
	return m.Top == 0 && m.Right == 0 && m.Bottom == 0 && m.Left == 0
}

func parsePercent(raw string) (float64, error) {
	t := strings.TrimSpace(raw)
	t = strings.TrimSuffix(t, "%")
	t = strings.TrimSpace(t)
	if t == "" {
		return 0, fmt.Errorf("空のマージン値")
	}
	v, err := strconv.ParseFloat(t, 64)
	if err != nil {
		return 0, fmt.Errorf("不正なマージン値: %q", raw)
	}
	if v < 0 || v > 50 {
		return 0, fmt.Errorf("マージン値は 0〜50%% の範囲で指定してください: %q", raw)
	}
	return v / 100.0, nil
}

// ParseMarginSpec parses a margin specification in either keyword form
// (e.g. "top=6,bottom=8" or "top=6%,right=0%,bottom=8%,left=0%") or CSS-like
// positional percentage form (1 value: all, 2 values: v,h, 4 values: t,r,b,l).
func ParseMarginSpec(s string) (MarginSpec, error) {
	var spec MarginSpec
	s = strings.TrimSpace(s)
	if s == "" {
		return spec, nil
	}
	parts := strings.Split(s, ",")
	if strings.Contains(s, "=") {
		for _, part := range parts {
			part = strings.TrimSpace(part)
			if part == "" {
				continue
			}
			k, v, ok := strings.Cut(part, "=")
			if !ok {
				return MarginSpec{}, fmt.Errorf("不正なマージン指定: %q", part)
			}
			ratio, err := parsePercent(v)
			if err != nil {
				return MarginSpec{}, err
			}
			switch strings.ToLower(strings.TrimSpace(k)) {
			case "top", "t":
				spec.Top = ratio
			case "right", "r":
				spec.Right = ratio
			case "bottom", "b":
				spec.Bottom = ratio
			case "left", "l":
				spec.Left = ratio
			default:
				return MarginSpec{}, fmt.Errorf("不明なマージンキー: %q (top | right | bottom | left)", k)
			}
		}
		return spec, nil
	}

	vals := make([]float64, 0, len(parts))
	for _, part := range parts {
		v, err := parsePercent(part)
		if err != nil {
			return MarginSpec{}, err
		}
		vals = append(vals, v)
	}
	switch len(vals) {
	case 1:
		spec = MarginSpec{Top: vals[0], Right: vals[0], Bottom: vals[0], Left: vals[0]}
	case 2:
		spec = MarginSpec{Top: vals[0], Right: vals[1], Bottom: vals[0], Left: vals[1]}
	case 4:
		spec = MarginSpec{Top: vals[0], Right: vals[1], Bottom: vals[2], Left: vals[3]}
	default:
		return MarginSpec{}, fmt.Errorf("マージン値の個数は 1, 2, 4 個または key=val 形式で指定してください: %q", s)
	}
	return spec, nil
}

// Options configures folio and running-header detection and application.
type Options struct {
	Mode     Mode
	Margin   MarginSpec
	JSONMode JSONMode
	MinPages int // 0 uses the automatic default (3).
}

func (o Options) normalized() Options {
	if o.Mode == "" {
		o.Mode = ModeBoth
	}
	if o.JSONMode == "" {
		o.JSONMode = JSONRemove
	}
	return o
}
