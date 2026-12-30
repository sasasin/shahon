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

// useFP8TransformerScope returns the FP8_E4M3 MatMul scope for Transformer models ("", "dec_ffn", "dec_inner", or "all").
func useFP8TransformerScope(ctx *vk.Context, precMode string) string {
	if precMode == PrecisionFP32 {
		return ""
	}
	if !SupportsCoopFP8E4M3(ctx) {
		return ""
	}
	raw := strings.ToLower(strings.TrimSpace(os.Getenv("FTCN_OCR_FP8_TR")))
	switch raw {
	case "0", "false", "off":
		return ""
	case "dec_ffn", "dec_inner":
		return raw
	case "1", "true", "on", "all":
		return "all"
	default:
		if precMode == PrecisionFP8Coop {
			return "all"
		}
		return ""
	}
}

func fp8TrMatMulEligible(scope string, isDecoder bool, K, N int) bool {
	if scope == "" || K < 256 || N < 256 {
		return false
	}
	switch scope {
	case "all":
		return true
	case "dec_ffn":
		return isDecoder && ((K == 512 && N == 1024) || (K == 1024 && N == 512))
	case "dec_inner":
		return isDecoder && K >= 512 && N <= 1024
	default:
		return false
	}
}

// winograd4Scope returns the Winograd F(4x4, 3x3) scope from FTCN_OCR_WINO4.
// Defaults to "ge48_cin96" (F(4x4) FP16 for oH>=48 && cin>=96, keeping M=256/C=64 and 24x24 on F(2x2)).
// Supported: ""/"0" (off), "1"/"all" (all eligible), "ge48" (oH>=48), "ge48_m32" (oH>=48 with FP32 M),
// "all_m32" (all eligible with FP32 M), "ge48_c128m32", "ge48_c64m32", "ge48_cin96",
// "24"/"48"/"96" (oH<=N), "192" (oH>=96).
func winograd4Scope() string {
	raw := strings.ToLower(strings.TrimSpace(os.Getenv("FTCN_OCR_WINO4")))
	switch raw {
	case "":
		return "ge48_cin96"
	case "0", "false", "off":
		return ""
	case "1", "true", "on", "all":
		return "all"
	case "24", "48", "96", "192", "ge48", "ge48_m32", "all_m32", "192_m32", "ge48_192m32", "ge48_c128m32", "192_c128m32", "ge48_cin96", "ge48_c64m32":
		return raw
	default:
		return ""
	}
}

func winograd4UseFP32M(scope string, oH, cin int) bool {
	switch scope {
	case "ge48_m32", "all_m32":
		return true
	case "192_m32", "ge48_192m32":
		return oH >= 192
	case "ge48_c128m32", "192_c128m32":
		return oH >= 192 && cin >= 128
	case "ge48_c64m32":
		return oH >= 192 && cin < 128
	default:
		return false
	}
}

// useFP8DetectorScope returns the FP8_E4M3 Conv1x1 scope for TextDetector ("", "24", "48", "expand24", or "expand48").
func useFP8DetectorScope(ctx *vk.Context, precMode string) string {
	if precMode == PrecisionFP32 || !SupportsCoopFP8E4M3(ctx) {
		return ""
	}
	raw := strings.ToLower(strings.TrimSpace(os.Getenv("FTCN_OCR_FP8_DET")))
	switch raw {
	case "", "0", "false", "off":
		return ""
	case "24", "expand24", "expand48":
		return raw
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
	case "expand24":
		return M >= 1536 && N == 576
	case "expand48":
		return M >= 1536 && N <= 2304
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
