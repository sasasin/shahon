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
	PrecisionFP8Coop  = "fp8_coop"
)

// SupportsCoopFP8E4M3 reports whether the device supports 16x16x16 FP8_E4M3 x FP8_E4M3 -> F32 Subgroup CoopMat.
func SupportsCoopFP8E4M3(ctx *vk.Context) bool {
	if ctx == nil || !ctx.Info.HasCoopMatrix || !ctx.Info.HasFloat8 || !ctx.Info.HasFloat8CoopMatrix {
		return false
	}
	props, err := ctx.QueryCoopMatrixProps()
	if err != nil {
		return false
	}
	for _, p := range props {
		if p.M == 16 && p.N == 16 && p.K == 16 &&
			p.AType == vk.CompFloat8E4M3 && p.BType == vk.CompFloat8E4M3 &&
			p.CType == vk.CompFloat32 && p.ResultType == vk.CompFloat32 &&
			p.Scope == vk.ScopeSubgroup {
			return true
		}
	}
	return false
}

// useFP8Transformer reports whether FP8_E4M3 CoopMat should be enabled for Transformer MatMuls.
func useFP8Transformer(ctx *vk.Context, precMode string) bool {
	if precMode == PrecisionFP32 {
		return false
	}
	if !SupportsCoopFP8E4M3(ctx) {
		return false
	}
	raw := strings.ToLower(strings.TrimSpace(os.Getenv("FTCN_OCR_FP8_TR")))
	if raw == "0" || raw == "false" || raw == "off" {
		return false
	}
	if raw == "1" || raw == "true" || raw == "on" || precMode == PrecisionFP8Coop {
		return true
	}
	return false
}

// useFP8DetectorScope returns the FP8_E4M3 Conv1x1 scope for TextDetector ("", "24", or "48").
func useFP8DetectorScope(ctx *vk.Context, precMode string) string {
	if precMode == PrecisionFP32 || !SupportsCoopFP8E4M3(ctx) {
		return ""
	}
	raw := strings.ToLower(strings.TrimSpace(os.Getenv("FTCN_OCR_FP8_DET")))
	switch raw {
	case "", "0", "false", "off":
		return ""
	case "24":
		return "24"
	case "48", "1", "true", "on", "all":
		return "48"
	default:
		return ""
	}
}

func fp8DetConvEligible(scope string, M, N, K int) bool {
	if scope == "" || K < 256 {
		return false
	}
	switch scope {
	case "24":
		return N == 576 && M >= 256
	case "48":
		return N <= 2304 && M >= 192
	default:
		return false
	}
}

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
	case PrecisionFP8Coop:
		if !SupportsCoopFP8E4M3(ctx) || !SupportsCoopF16(ctx) {
			return "", fmt.Errorf("FTCN_OCR_PRECISION=%q requested but FP8_E4M3/F16 CoopMat is unavailable", raw)
		}
		return PrecisionFP8Coop, nil
	default:
		return "", fmt.Errorf("unsupported FTCN_OCR_PRECISION=%q (supported: auto, fp32, fp16_coop, fp8_coop)", raw)
	}
}
