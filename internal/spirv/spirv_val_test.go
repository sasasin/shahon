package spirv

import (
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

type prodKernelCase struct {
	name   string
	build  func() []uint32
	sample any
}

func allProdKernelCases() []prodKernelCase {
	return []prodKernelCase{
		// kernels_onnx.go
		{"broadcast_add", func() []uint32 { return BuildBroadcastBinOp("add") }, BroadcastBinPC{}},
		{"broadcast_sub", func() []uint32 { return BuildBroadcastBinOp("sub") }, BroadcastBinPC{}},
		{"broadcast_mul", func() []uint32 { return BuildBroadcastBinOp("mul") }, BroadcastBinPC{}},
		{"broadcast_div", func() []uint32 { return BuildBroadcastBinOp("div") }, BroadcastBinPC{}},
		{"broadcast_less", func() []uint32 { return BuildBroadcastBinOp("less") }, BroadcastBinPC{}},
		{"unary_sigmoid", func() []uint32 { return BuildUnaryOp("sigmoid") }, UnaryPC{}},
		{"unary_silu", func() []uint32 { return BuildUnaryOp("silu") }, UnaryPC{}},
		{"unary_gelu", func() []uint32 { return BuildUnaryOp("gelu") }, UnaryPC{}},
		{"unary_exp", func() []uint32 { return BuildUnaryOp("exp") }, UnaryPC{}},
		{"unary_erf", func() []uint32 { return BuildUnaryOp("erf") }, UnaryPC{}},
		{"where_f32", BuildWhereF32, WherePC{}},
		{"batched_gemm", BuildBatchedGEMM, BatchedGEMMPC{}},
		{"im2col_3x3", BuildIm2Col3x3, Im2Col3x3PC{}},
		{"dw_conv3x3", BuildDepthwiseConv3x3, DepthwiseConv3x3PC{}},
		{"channel_affine", BuildChannelAffine, ChannelAffinePC{}},
		{"reduce_mean_hw", BuildReduceMeanHW, ReduceMeanHWPC{}},
		{"resize_bilinear", BuildResizeBilinearAlignCorners, ResizePC{}},
		{"pad2d_constant", BuildPad2DConstant, Pad2DPC{}},
		{"maxpool_3x3", BuildMaxPool3x3, MaxPool3x3PC{}},
		{"softmax_last_axis", BuildSoftmaxLastAxis, SoftmaxPC{}},
		{"transpose_4d", BuildTranspose4D, Transpose4DPC{}},
		{"mod_i64", BuildModI64, ModI64PC{}},
		{"gather_axis0_i64", BuildGatherAxis0I64, GatherAxis0I64PC{}},
		{"gather_scalar_axis", BuildGatherScalarAxis, GatherScalarAxisPC{}},

		// kernels_fused.go
		{"contig_add", func() []uint32 { return BuildContiguousBinOp("add") }, ContigBinPC{}},
		{"contig_sub", func() []uint32 { return BuildContiguousBinOp("sub") }, ContigBinPC{}},
		{"contig_mul", func() []uint32 { return BuildContiguousBinOp("mul") }, ContigBinPC{}},
		{"contig_div", func() []uint32 { return BuildContiguousBinOp("div") }, ContigBinPC{}},
		{"channel_mul", BuildChannelMul, ChannelMulPC{}},
		{"fast_copy", BuildFastCopy, FastCopyPC{}},
		{"softmax_topk5", BuildSoftmaxTopK5, SoftmaxTopK5PC{}},
		{"unpack_bgr_u8", BuildUnpackBGRU8ToCHWF32, UnpackBGRU8PC{}},
		{"pack_det_peaks", BuildPackDetectorPeaks, PackDetPeaksPC{}},

		// kernels_coop_gemm.go
		{"cast_f32_to_f16_pad", BuildCastF32ToF16Pad, CastF16PadPC{}},
		{"coop_gemm_f16_64", BuildCoopGEMMF16xF16_64x64, CoopGEMMF16PC{}},
		{"coop_gemm_f16_128", BuildCoopGEMMF16xF16_128x128, CoopGEMMF16PC{}},
		{"row_gemv_f16", BuildRowGEMVF16, RowGEMVF16PC{}},
		{"gemv", BuildGEMV, GEMVPC{}},
		{"gemv_v4_f16", BuildGEMVVec4F16, GEMVPC{}},
		{"gemv_v4_w32_f16", BuildGEMVVec4Wave32F16, GEMVPC{}},

		// kernels_conv3x3.go
		{"conv3x3_f16_32x128", BuildImplicitConv3x3F16_32x128, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_32x128_f16", BuildImplicitConv3x3F16_32x128_F16, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_64", BuildImplicitConv3x3F16_64, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_128", BuildImplicitConv3x3F16_128, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_sk_64", BuildImplicitConv3x3F16SplitK_64, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_sk_128", BuildImplicitConv3x3F16SplitK_128, ImplicitConv3x3F16PC{}},
		{"reduce_splitk", BuildReduceSplitK, ReduceSplitKPC{}},
		{"conv3x3_smallm", BuildDirectConv3x3SmallM, ImplicitConv3x3F16PC{}},
		{"dw_conv3x3_t16", BuildDepthwiseConv3x3Tile16, DepthwiseConv3x3PC{}},
		{"conv3x3_smallm_t16", BuildDirectConv3x3SmallMTile16, ImplicitConv3x3F16PC{}},

		// vectorized & tiled kernels
		{"cast_f32_to_f16_pad_v4", BuildCastF32ToF16PadVec4, CastF16PadPC{}},
		{"dw_conv3x3_t24", BuildDepthwiseConv3x3Tile24, DepthwiseConv3x3PC{}},
		{"gemv_v4", BuildGEMVVec4, GEMVPC{}},
		{"flash_diff_attn", BuildFlashDiffAttn, FlashDiffAttnPC{}},
		{"flash_diff_attn_coop_f16", BuildFlashDiffAttnCoopF16, FlashDiffAttnPC{}},
		{"swiglu_split_v4", func() []uint32 { return BuildSwiGLUSplitVec4(false) }, SwiGLUSplitPC{}},
		{"swiglu_split_v4_f16", func() []uint32 { return BuildSwiGLUSplitVec4(true) }, SwiGLUSplitPC{}},
		{"cast_f32_to_fp8_row", BuildCastF32ToFP8PerRow, CastFP8RowPC{}},
		{"coop_gemm_fp8_64", BuildCoopGEMMFP8xFP8_64x64, CoopGEMMFP8PC{}},
		{"coop_gemm_fp8_128x64", BuildCoopGEMMFP8xFP8_128x64, CoopGEMMFP8PC{}},
		{"coop_gemm_fp8_64x128", BuildCoopGEMMFP8xFP8_64x128, CoopGEMMFP8PC{}},
		{"fast_copy_v4", BuildFastCopyVec4, FastCopyPC{}},
		{"contig_add_v4", func() []uint32 { return BuildContiguousBinOpVec4("add") }, ContigBinPC{}},
		{"add_bcast_inner_v4", BuildBroadcastInnerAddVec4, BcastInnerAddV4PC{}},
		{"contig_mul_v4", func() []uint32 { return BuildContiguousBinOpVec4("mul") }, ContigBinPC{}},
		{"channel_mul_v4", BuildChannelMulVec4, ChannelMulPC{}},
		{"channel_affine_v4", BuildChannelAffineVec4, ChannelAffinePC{}},
		{"reduce_mean_hw_v4", BuildReduceMeanHWVec4, ReduceMeanHWPC{}},

		// Split-K & asymmetric tiles
		{"conv3x3_f16_64x128", BuildImplicitConv3x3F16_64x128, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_96x128", BuildImplicitConv3x3F16_96x128, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_sk_64x128", BuildImplicitConv3x3F16SplitK_64x128, ImplicitConv3x3F16PC{}},
		{"coop_gemm_f16_128x64", BuildCoopGEMMF16xF16_128x64, CoopGEMMF16PC{}},
		{"coop_gemm_f16_64x128", BuildCoopGEMMF16xF16_64x128, CoopGEMMF16PC{}},
		{"coop_gemm_f16_64_f16", BuildCoopGEMMF16xF16_64x64_OutF16, CoopGEMMF16PC{}},
		{"coop_gemm_f16_64x128_f16", BuildCoopGEMMF16xF16_64x128_OutF16, CoopGEMMF16PC{}},
		{"coop_gemm_f16_128_f16", BuildCoopGEMMF16xF16_128x128_OutF16, CoopGEMMF16PC{}},
		{"coop_gemm_f16_sk_64", BuildCoopGEMMF16xF16SplitK_64x64, CoopGEMMF16PC{}},
		{"coop_gemm_f16_sk_64_inscale", BuildCoopGEMMF16xF16SplitK_64x64_InScale, CoopGEMMF16PC{}},
		{"reduce_splitk_v4", BuildReduceSplitKVec4, ReduceSplitKPC{}},
		{"gemv_v4_w32", BuildGEMVVec4Wave32, GEMVPC{}},

		// Winograd F(2x2, 3x3) and F(4x4, 3x3) kernels
		{"winograd_in_f2x2", BuildWinogradInF2x2, WinogradInF2x2PC{}},
		{"winograd_in_f2x2_in16", BuildWinogradInF2x2InF16, WinogradInF2x2PC{}},
		{"winograd_out_f2x2", BuildWinogradOutF2x2, WinogradOutF2x2PC{}},
		{"winograd_out_f2x2_out16", BuildWinogradOutF2x2OutF16, WinogradOutF2x2PC{}},
		{"winograd_in_f4x4", BuildWinogradInF4x4, WinogradInF2x2PC{}},
		{"winograd_in_f4x4_in16", BuildWinogradInF4x4InF16, WinogradInF2x2PC{}},
		{"winograd_out_f4x4", BuildWinogradOutF4x4, WinogradOutF2x2PC{}},
		{"winograd_out_f4x4_out16", BuildWinogradOutF4x4OutF16, WinogradOutF2x2PC{}},

		// Native FP16 intermediate arena kernels
		{"coop_gemm_f16_64_f16_epi", BuildCoopGEMMF16xF16_64x64_OutF16Epi, CoopGEMMF16PC{}},
		{"coop_gemm_f16_128_f16_epi", BuildCoopGEMMF16xF16_128x128_OutF16Epi, CoopGEMMF16PC{}},
		{"coop_gemm_f16_128x64_f16_epi", BuildCoopGEMMF16xF16_128x64_OutF16Epi, CoopGEMMF16PC{}},
		{"coop_gemm_f16_64x128_f16_epi", BuildCoopGEMMF16xF16_64x128_OutF16Epi, CoopGEMMF16PC{}},
		{"conv3x3_f16_64_out16", BuildImplicitConv3x3F16_64_OutF16, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_64_f16", BuildImplicitConv3x3F16_64_F16, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_128_f16", BuildImplicitConv3x3F16_128_F16, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_64x128_f16", BuildImplicitConv3x3F16_64x128_F16, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_96x128_f16", BuildImplicitConv3x3F16_96x128_F16, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_sk_64_in16", BuildImplicitConv3x3F16SplitK_64_InF16, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_sk_128_in16", BuildImplicitConv3x3F16SplitK_128_InF16, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_sk_64x128_in16", BuildImplicitConv3x3F16SplitK_64x128_InF16, ImplicitConv3x3F16PC{}},
		{"reduce_splitk_v4_f16", BuildReduceSplitKVec4F16, ReduceSplitKPC{}},
		{"dw_conv3x3_t24_f16", BuildDepthwiseConv3x3Tile24F16, DepthwiseConv3x3PC{}},
		{"dw_conv3x3_t24_f16_mean", BuildDepthwiseConv3x3Tile24F16Mean, DepthwiseConv3x3MeanPC{}},
		{"conv3x3_smallm_t8_in16", BuildDirectConv3x3SmallMTile8InF16, ImplicitConv3x3F16PC{}},
		{"channel_mul_v4_f16", BuildChannelMulVec4F16, ChannelMulPC{}},
		{"channel_affine_v4_f16", BuildChannelAffineVec4F16, ChannelAffinePC{}},
		{"channel_affine_v4_out16", BuildChannelAffineVec4OutF16, ChannelAffinePC{}},
		{"reduce_mean_hw_v4_in16", BuildReduceMeanHWVec4InF16, ReduceMeanHWPC{}},
		{"resize_bilinear_f16", BuildResizeBilinearAlignCornersF16, ResizePC{}},

		// Wave32 Transformer fast kernels
		{"layernorm_w32", BuildLayerNormWave32, LayerNormPC{}},
		{"layernorm_v4_d512_w32", BuildLayerNormVec4D512Wave32, LayerNormPC{}},
		{"softmax_d128_w32", BuildSoftmaxLastAxisD128Wave32, SoftmaxPC{}},
	}
}

func TestAllKernelsPassSpirvVal(t *testing.T) {
	spirvVal, err := exec.LookPath("spirv-val")
	if err != nil {
		t.Skip("spirv-val not installed")
	}

	tmpDir := t.TempDir()
	for _, tc := range allProdKernelCases() {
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
			cmd := exec.CommandContext(t.Context(), spirvVal,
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
