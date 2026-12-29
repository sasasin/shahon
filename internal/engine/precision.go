package engine

import (
	"fmt"
	"os"
	"strings"

	"github.com/sasasin/ftcn-ocr/internal/vk"
)

const (
	PrecisionAuto = "auto"
	PrecisionFP32 = "fp32"
)

// ResolvePrecisionMode resolves the active compute precision mode from environment variables.
// Unknown or unsupported modes return an explicit error instead of silently falling back.
func ResolvePrecisionMode(ctx *vk.Context) (string, error) {
	_ = ctx
	raw := strings.ToLower(strings.TrimSpace(os.Getenv("FTCN_OCR_PRECISION")))
	if strings.TrimSpace(os.Getenv("FTCN_OCR_FP32")) == "1" {
		if raw != "" && raw != PrecisionAuto && raw != PrecisionFP32 {
			return "", fmt.Errorf("conflicting precision env: FTCN_OCR_FP32=1 with FTCN_OCR_PRECISION=%q", raw)
		}
		return PrecisionFP32, nil
	}
	switch raw {
	case "", PrecisionAuto:
		// Currently the default active backend is FP32.
		return PrecisionFP32, nil
	case PrecisionFP32:
		return PrecisionFP32, nil
	default:
		return "", fmt.Errorf("unsupported FTCN_OCR_PRECISION=%q (supported: auto, fp32)", raw)
	}
}
