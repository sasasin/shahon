package textline

/*
#cgo CXXFLAGS: -std=c++20 -O2 -I${SRCDIR}
#cgo LDFLAGS: -lstdc++ -lm
#include "bridge.h"
*/
import "C"

import (
	"fmt"
	"unsafe"
)

// Params mirrors the tunable line/ruby/block segmentation parameters used by bunkoOCR.
type Params struct {
	RubyCutoff     float64
	RubyBaseCutoff float64
	SpaceCutoff    float64
	EmphasisCutoff float64
	LineValueTh    float32
	SepValueTh     float32
	SepValueTh2    float32
	AllowWidthNext float64
	Verbose        bool
}

// DefaultParams returns the default parameters from bunkoOCR-py.
func DefaultParams() Params {
	return Params{
		RubyCutoff:     0.25,
		RubyBaseCutoff: 0.75,
		SpaceCutoff:    0.5,
		EmphasisCutoff: 0.5,
		LineValueTh:    0.25,
		SepValueTh:     0.15,
		SepValueTh2:    0.2,
		AllowWidthNext: 1.0,
	}
}

// InputBox is a single detected character box passed into textline_detect.
type InputBox struct {
	CX    float32
	CY    float32
	W     float32
	H     float32
	Code1 float32 // ruby probability
	Code2 float32 // rubybase probability
	Code4 float32 // emphasis probability
	Code8 float32 // space probability
}

// OutputBox holds the reading-order assignment produced by textline_detect.
type OutputBox struct {
	ID      int32
	Block   int32
	Idx     int32
	SubIdx  int32
	SubType int32 // bit0: vertical, bit1: rubybase, bit1|bit2: ruby, bit3: space, bit4: emphasis
}

// Detect runs textline_detect in-process via CGo (serialized with an internal mutex).
func Detect(params Params, imWidth, imHeight int, lineImage, sepImage []float32, boxes []InputBox) ([]OutputBox, error) {
	if len(boxes) == 0 {
		return nil, nil
	}
	if imWidth <= 0 || imHeight <= 0 {
		return nil, fmt.Errorf("invalid image map size: %dx%d", imWidth, imHeight)
	}
	want := imWidth * imHeight
	if len(lineImage) != want || len(sepImage) != want {
		return nil, fmt.Errorf("line/sep map size mismatch: got %d/%d, want %d", len(lineImage), len(sepImage), want)
	}

	verbose := C.int32_t(0)
	if params.Verbose {
		verbose = 1
	}
	cp := C.ftcn_textline_params{
		ruby_cutoff:     C.double(params.RubyCutoff),
		rubybase_cutoff: C.double(params.RubyBaseCutoff),
		space_cutoff:    C.double(params.SpaceCutoff),
		emphasis_cutoff: C.double(params.EmphasisCutoff),
		line_valueth:    C.float(params.LineValueTh),
		sep_valueth:     C.float(params.SepValueTh),
		sep_valueth2:    C.float(params.SepValueTh2),
		allowwidth_next: C.double(params.AllowWidthNext),
		verbose:         verbose,
	}

	inBuf := make([]C.ftcn_textline_input_box, len(boxes))
	for i, b := range boxes {
		inBuf[i] = C.ftcn_textline_input_box{
			cx:    C.float(b.CX),
			cy:    C.float(b.CY),
			w:     C.float(b.W),
			h:     C.float(b.H),
			code1: C.float(b.Code1),
			code2: C.float(b.Code2),
			code4: C.float(b.Code4),
			code8: C.float(b.Code8),
		}
	}

	outBuf := make([]C.ftcn_textline_output_box, len(boxes))
	n := int(C.ftcn_textline_detect(
		&cp,
		C.int32_t(imWidth),
		C.int32_t(imHeight),
		(*C.float)(unsafe.Pointer(&lineImage[0])),
		(*C.float)(unsafe.Pointer(&sepImage[0])),
		C.int32_t(len(inBuf)),
		&inBuf[0],
		C.int32_t(len(outBuf)),
		&outBuf[0],
	))
	if n < 0 {
		return nil, fmt.Errorf("ftcn_textline_detect failed: %d", n)
	}
	if n > len(outBuf) {
		outBuf = make([]C.ftcn_textline_output_box, n)
		n2 := int(C.ftcn_textline_detect(
			&cp,
			C.int32_t(imWidth),
			C.int32_t(imHeight),
			(*C.float)(unsafe.Pointer(&lineImage[0])),
			(*C.float)(unsafe.Pointer(&sepImage[0])),
			C.int32_t(len(inBuf)),
			&inBuf[0],
			C.int32_t(len(outBuf)),
			&outBuf[0],
		))
		if n2 < 0 {
			return nil, fmt.Errorf("ftcn_textline_detect retry failed: %d", n2)
		}
		n = min(n2, len(outBuf))
	}

	out := make([]OutputBox, n)
	for i := 0; i < n; i++ {
		out[i] = OutputBox{
			ID:      int32(outBuf[i].id),
			Block:   int32(outBuf[i].block),
			Idx:     int32(outBuf[i].idx),
			SubIdx:  int32(outBuf[i].subidx),
			SubType: int32(outBuf[i].subtype),
		}
	}
	return out, nil
}
