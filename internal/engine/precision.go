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

func useFP8Transformer(ctx *vk.Context, precMode string) bool {
	return precMode == PrecisionFP8Coop && SupportsCoopFP8E4M3(ctx)
}

func fp8TrMatMulEligible(enabled bool, K, N int) bool {
	return enabled && K >= 256 && N >= 256
}

// SupportsCoopF16 reports whether the device supports 16x16x16 F16 x F16 -> F32 Subgroup CoopMat.
func SupportsCoopF16(ctx *vk.Context) bool {
	if ctx == nil || !ctx.Info.HasShaderFloat16 || !ctx.Info.HasCoopMatrix {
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

// ResolvePrecisionMode resolves the active compute precision mode from FTCN_OCR_PRECISION.
// Unknown or unsupported modes return an explicit error instead of silently falling back.
func ResolvePrecisionMode(ctx *vk.Context) (string, error) {
	raw := strings.ToLower(strings.TrimSpace(os.Getenv("FTCN_OCR_PRECISION")))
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
