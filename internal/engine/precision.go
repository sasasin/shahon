package engine

import (
	"fmt"
	"os"
	"strings"

	"github.com/sasasin/ftcn-ocr/internal/vk"
)

const (
	PrecisionAuto     = "auto"
	PrecisionFP32     = "fp32"
	PrecisionFP16Coop = "fp16_coop"
)

// SupportsCoopF16 reports whether the device supports 16x16x16 F16 x F16 -> F32 Subgroup CoopMat.
func SupportsCoopF16(ctx *vk.Context) bool {
	if ctx == nil || !ctx.Info.HasCoopMatrix {
		return false
	}
	props, err := ctx.QueryCoopMatrixProps()
	if err != nil {
		return false
	}
	for _, p := range props {
		if p.M == 16 && p.N == 16 && p.K == 16 &&
			p.AType == vk.CompFloat16 && p.BType == vk.CompFloat16 &&
			p.CType == vk.CompFloat32 && p.ResultType == vk.CompFloat32 &&
			p.Scope == vk.ScopeSubgroup {
			return true
		}
	}
	return false
}

// ResolvePrecisionMode resolves the active compute precision mode from environment variables.
// Unknown or unsupported modes return an explicit error instead of silently falling back.
func ResolvePrecisionMode(ctx *vk.Context) (string, error) {
	raw := strings.ToLower(strings.TrimSpace(os.Getenv("FTCN_OCR_PRECISION")))
	if strings.TrimSpace(os.Getenv("FTCN_OCR_FP32")) == "1" {
		if raw != "" && raw != PrecisionAuto && raw != PrecisionFP32 {
			return "", fmt.Errorf("conflicting precision env: FTCN_OCR_FP32=1 with FTCN_OCR_PRECISION=%q", raw)
		}
		return PrecisionFP32, nil
	}
	switch raw {
	case "", PrecisionAuto:
		if SupportsCoopF16(ctx) {
			return PrecisionFP16Coop, nil
		}
		return PrecisionFP32, nil
	case PrecisionFP32:
		return PrecisionFP32, nil
	case PrecisionFP16Coop:
		if !SupportsCoopF16(ctx) {
			return "", fmt.Errorf("FTCN_OCR_PRECISION=%q requested but 16x16x16 F16->F32 Subgroup CoopMat is unavailable", raw)
		}
		return PrecisionFP16Coop, nil
	default:
		return "", fmt.Errorf("unsupported FTCN_OCR_PRECISION=%q (supported: auto, fp32, fp16_coop)", raw)
	}
}
