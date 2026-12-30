package spirv

import (
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestAllKernelsPassSpirvVal(t *testing.T) {
	spirvVal, err := exec.LookPath("spirv-val")
	if err != nil {
		t.Skip("spirv-val not installed")
	}

	cases := []struct {
		name  string
		build func() []uint32
	}{
		// kernels_onnx.go
		{"broadcast_add", func() []uint32 { return BuildBroadcastBinOp("add") }},
		{"broadcast_sub", func() []uint32 { return BuildBroadcastBinOp("sub") }},
		{"broadcast_mul", func() []uint32 { return BuildBroadcastBinOp("mul") }},
		{"broadcast_div", func() []uint32 { return BuildBroadcastBinOp("div") }},
		{"broadcast_less", func() []uint32 { return BuildBroadcastBinOp("less") }},
		{"unary_sigmoid", func() []uint32 { return BuildUnaryOp("sigmoid") }},
		{"unary_silu", func() []uint32 { return BuildUnaryOp("silu") }},
		{"unary_gelu", func() []uint32 { return BuildUnaryOp("gelu") }},
		{"unary_exp", func() []uint32 { return BuildUnaryOp("exp") }},
		{"unary_erf", func() []uint32 { return BuildUnaryOp("erf") }},
		{"where_f32", BuildWhereF32},
		{"batched_gemm", BuildBatchedGEMM},
		{"im2col_3x3", BuildIm2Col3x3},
		{"dw_conv3x3", BuildDepthwiseConv3x3},
		{"channel_affine", BuildChannelAffine},
		{"reduce_mean_hw", BuildReduceMeanHW},
		{"resize_bilinear", BuildResizeBilinearAlignCorners},
		{"pad2d_constant", BuildPad2DConstant},
		{"maxpool_3x3", BuildMaxPool3x3},
		{"layer_norm", BuildLayerNorm},
		{"softmax_last_axis", BuildSoftmaxLastAxis},
		{"transpose_4d", BuildTranspose4D},
		{"mod_i64", BuildModI64},
		{"gather_axis0_i64", BuildGatherAxis0I64},
		{"gather_scalar_axis", BuildGatherScalarAxis},

		// kernels_fused.go
		{"contig_add", func() []uint32 { return BuildContiguousBinOp("add") }},
		{"contig_sub", func() []uint32 { return BuildContiguousBinOp("sub") }},
		{"contig_mul", func() []uint32 { return BuildContiguousBinOp("mul") }},
		{"contig_div", func() []uint32 { return BuildContiguousBinOp("div") }},
		{"channel_mul", BuildChannelMul},
		{"fast_copy", BuildFastCopy},
		{"softmax_topk5", BuildSoftmaxTopK5},
		{"unpack_bgr_u8", BuildUnpackBGRU8ToCHWF32},
		{"pack_det_peaks", BuildPackDetectorPeaks},

		// kernels_coop_gemm.go
		{"cast_f32_to_f16_pad", BuildCastF32ToF16Pad},
		{"im2col_3x3_f16", BuildIm2Col3x3F16},
		{"coop_gemm_f16_64", BuildCoopGEMMF16xF16_64x64},
		{"coop_gemm_f16_128", BuildCoopGEMMF16xF16_128x128},
		{"row_gemv_f16", BuildRowGEMVF16},
		{"gemv", BuildGEMV},
		{"gemv_v4_f16", BuildGEMVVec4F16},
		{"gemv_v4_w32_f16", BuildGEMVVec4Wave32F16},

		// kernels_conv3x3.go
		{"conv3x3_f16_32x128", BuildImplicitConv3x3F16_32x128},
		{"conv3x3_f16_32x128_f16", BuildImplicitConv3x3F16_32x128_F16},
		{"conv3x3_f16_64", BuildImplicitConv3x3F16_64},
		{"conv3x3_f16_128", BuildImplicitConv3x3F16_128},
		{"conv3x3_f16_sk_64", BuildImplicitConv3x3F16SplitK_64},
		{"conv3x3_f16_sk_128", BuildImplicitConv3x3F16SplitK_128},
		{"reduce_splitk", BuildReduceSplitK},
		{"conv3x3_smallm", BuildDirectConv3x3SmallM},
		{"dw_conv3x3_t16", BuildDepthwiseConv3x3Tile16},
		{"conv3x3_smallm_t16", BuildDirectConv3x3SmallMTile16},

		// Stage 2.6A lossless vec4 & tiled kernels
		{"cast_f32_to_f16_pad_v4", BuildCastF32ToF16PadVec4},
		{"dw_conv3x3_t24", BuildDepthwiseConv3x3Tile24},
		{"gemv_v4", BuildGEMVVec4},
		{"flash_diff_attn", BuildFlashDiffAttn},
		{"flash_diff_attn_coop_f16", BuildFlashDiffAttnCoopF16},
		{"swiglu_split_v4", func() []uint32 { return BuildSwiGLUSplitVec4(false) }},
		{"swiglu_split_v4_f16", func() []uint32 { return BuildSwiGLUSplitVec4(true) }},
		{"cast_f32_to_fp8_row", BuildCastF32ToFP8PerRow},
		{"cast_f16_mul_to_fp8_col", BuildCastF16MulToFP8PerCol},
		{"cast_f32_mul_to_fp8_col", BuildCastF32MulToFP8PerCol},
		{"coop_gemm_fp8_64", BuildCoopGEMMFP8xFP8_64x64},
		{"coop_gemm_fp8_128x64", BuildCoopGEMMFP8xFP8_128x64},
		{"coop_gemm_fp8_64x128", BuildCoopGEMMFP8xFP8_64x128},
		{"coop_gemm_fp8_64_f16_epi", BuildCoopGEMMFP8xFP8_64x64_OutF16Epi},
		{"coop_gemm_fp8_128x64_f16_epi", BuildCoopGEMMFP8xFP8_128x64_OutF16Epi},
		{"coop_gemm_fp8_64x128_f16_epi", BuildCoopGEMMFP8xFP8_64x128_OutF16Epi},
		{"coop_gemm_fp8_sk_64", BuildCoopGEMMFP8xFP8SplitK_64x64},
		{"fast_copy_v4", BuildFastCopyVec4},
		{"contig_add_v4", func() []uint32 { return BuildContiguousBinOpVec4("add") }},
		{"add_bcast_inner_v4", BuildBroadcastInnerAddVec4},
		{"contig_mul_v4", func() []uint32 { return BuildContiguousBinOpVec4("mul") }},
		{"channel_mul_v4", BuildChannelMulVec4},
		{"channel_affine_v4", BuildChannelAffineVec4},
		{"reduce_mean_hw_v4", BuildReduceMeanHWVec4},

		// Stage 2.6B kernels
		{"conv3x3_f16_64x128", BuildImplicitConv3x3F16_64x128},
		{"conv3x3_f16_96x128", BuildImplicitConv3x3F16_96x128},
		{"conv3x3_f16_sk_64x128", BuildImplicitConv3x3F16SplitK_64x128},
		{"coop_gemm_f16_128x64", BuildCoopGEMMF16xF16_128x64},
		{"coop_gemm_f16_64x128", BuildCoopGEMMF16xF16_64x128},
		{"coop_gemm_f16_64_f16", BuildCoopGEMMF16xF16_64x64_OutF16},
		{"coop_gemm_f16_64x128_f16", BuildCoopGEMMF16xF16_64x128_OutF16},
		{"coop_gemm_f16_128_f16", BuildCoopGEMMF16xF16_128x128_OutF16},
		{"coop_gemm_f16_sk_64", BuildCoopGEMMF16xF16SplitK_64x64},
		{"coop_gemm_f16_sk_64_inscale", BuildCoopGEMMF16xF16SplitK_64x64_InScale},
		{"reduce_splitk_v4", BuildReduceSplitKVec4},
		{"gemv_v4_w32", BuildGEMVVec4Wave32},

		// Winograd F(2x2, 3x3) kernels
		{"winograd_in_f2x2", BuildWinogradInF2x2},
		{"winograd_in_f2x2_in16", BuildWinogradInF2x2InF16},
		{"winograd_out_f2x2", BuildWinogradOutF2x2},
		{"winograd_out_f2x2_out16", BuildWinogradOutF2x2OutF16},
		{"winograd_in_f4x4", BuildWinogradInF4x4},
		{"winograd_in_f4x4_in16", BuildWinogradInF4x4InF16},
		{"winograd_out_f4x4", BuildWinogradOutF4x4},
		{"winograd_out_f4x4_out16", BuildWinogradOutF4x4OutF16},
		{"winograd_out_f4x4_in32", BuildWinogradOutF4x4In32},
		{"winograd_out_f4x4_in32_out16", BuildWinogradOutF4x4In32OutF16},

		// Native FP16 intermediate arena kernels
		{"coop_gemm_f16_64_f16_epi", BuildCoopGEMMF16xF16_64x64_OutF16Epi},
		{"coop_gemm_f16_128_f16_epi", BuildCoopGEMMF16xF16_128x128_OutF16Epi},
		{"coop_gemm_f16_128x64_f16_epi", BuildCoopGEMMF16xF16_128x64_OutF16Epi},
		{"coop_gemm_f16_64x128_f16_epi", BuildCoopGEMMF16xF16_64x128_OutF16Epi},
		{"conv3x3_f16_64_out16", BuildImplicitConv3x3F16_64_OutF16},
		{"conv3x3_f16_64_f16", BuildImplicitConv3x3F16_64_F16},
		{"conv3x3_f16_128_f16", BuildImplicitConv3x3F16_128_F16},
		{"conv3x3_f16_64x128_f16", BuildImplicitConv3x3F16_64x128_F16},
		{"conv3x3_f16_96x128_f16", BuildImplicitConv3x3F16_96x128_F16},
		{"conv3x3_f16_sk_64_in16", BuildImplicitConv3x3F16SplitK_64_InF16},
		{"conv3x3_f16_sk_128_in16", BuildImplicitConv3x3F16SplitK_128_InF16},
		{"conv3x3_f16_sk_64x128_in16", BuildImplicitConv3x3F16SplitK_64x128_InF16},
		{"reduce_splitk_v4_f16", BuildReduceSplitKVec4F16},
		{"dw_conv3x3_t24_f16", BuildDepthwiseConv3x3Tile24F16},
		{"dw_conv3x3_t24_f16_mean", BuildDepthwiseConv3x3Tile24F16Mean},
		{"conv3x3_smallm_t16_in16", BuildDirectConv3x3SmallMTile16InF16},
		{"conv3x3_smallm_t8_in16", BuildDirectConv3x3SmallMTile8InF16},
		{"channel_mul_v4_f16", BuildChannelMulVec4F16},
		{"channel_affine_v4_f16", BuildChannelAffineVec4F16},
		{"channel_affine_v4_out16", BuildChannelAffineVec4OutF16},
		{"reduce_mean_hw_v4_in16", BuildReduceMeanHWVec4InF16},
		{"resize_bilinear_f16", BuildResizeBilinearAlignCornersF16},

		// Wave32 Transformer fast kernels
		{"layernorm_w32", BuildLayerNormWave32},
		{"layernorm_v4_d512_w32", BuildLayerNormVec4D512Wave32},
		{"softmax_d128_w32", BuildSoftmaxLastAxisD128Wave32},
	}

	tmpDir := t.TempDir()
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			words := tc.build()
			buf := make([]byte, len(words)*4)
			for i, w := range words {
				binary.LittleEndian.PutUint32(buf[i*4:i*4+4], w)
			}
			spvPath := filepath.Join(tmpDir, tc.name+".spv")
			if err := os.WriteFile(spvPath, buf, 0o600); err != nil {
				t.Fatalf("write %s: %v", spvPath, err)
			}
			cmd := exec.Command(spirvVal,
				"--relax-block-layout",
				"--workgroup-scalar-block-layout",
				"--target-env", "vulkan1.4",
				spvPath,
			)
			if out, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("spirv-val failed for %s: %v\n%s", tc.name, err, string(out))
			}
		})
	}
}
