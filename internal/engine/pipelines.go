package engine

import (
	"fmt"
	"unsafe"

	"github.com/sasasin/shahon/internal/spirv"
	"github.com/sasasin/shahon/internal/vk"
)

// Pipelines holds the shared set of compiled SPIR-V compute pipelines for all ONNX ops.
type Pipelines struct {
	ctx                          *vk.Context
	add                          *vk.ComputePipeline
	sub                          *vk.ComputePipeline
	mul                          *vk.ComputePipeline
	div                          *vk.ComputePipeline
	addFast                      *vk.ComputePipeline
	subFast                      *vk.ComputePipeline
	mulFast                      *vk.ComputePipeline
	divFast                      *vk.ComputePipeline
	addFastV4                    *vk.ComputePipeline
	addBcastInnerV4              *vk.ComputePipeline
	mulFastV4                    *vk.ComputePipeline
	chanMul                      *vk.ComputePipeline
	chanMulV4                    *vk.ComputePipeline
	chanMulV4F16                 *vk.ComputePipeline
	fastCopy                     *vk.ComputePipeline
	fastCopyV4                   *vk.ComputePipeline
	less                         *vk.ComputePipeline
	where                        *vk.ComputePipeline
	sigmoid                      *vk.ComputePipeline
	silu                         *vk.ComputePipeline
	gelu                         *vk.ComputePipeline
	exp                          *vk.ComputePipeline
	erf                          *vk.ComputePipeline
	gemm                         *vk.ComputePipeline
	gemmCoopF16_64               *vk.ComputePipeline
	gemmCoopF16_128              *vk.ComputePipeline
	gemmCoopF16_128x64           *vk.ComputePipeline
	gemmCoopF16_64x128           *vk.ComputePipeline
	gemmCoopF16_64_F16           *vk.ComputePipeline
	gemmCoopF16_64x128_F16       *vk.ComputePipeline
	gemmCoopF16_128_F16          *vk.ComputePipeline
	gemmCoopF16_64_F16Epi        *vk.ComputePipeline
	gemmCoopF16_128_F16Epi       *vk.ComputePipeline
	gemmCoopF16_128x64_F16Epi    *vk.ComputePipeline
	gemmCoopF16_64x128_F16Epi    *vk.ComputePipeline
	gemmCoopF16SplitK_64         *vk.ComputePipeline
	gemmCoopF16SplitK_64_InScale *vk.ComputePipeline
	castF32ToFP8Row              *vk.ComputePipeline
	gemmCoopFP8_64               *vk.ComputePipeline
	gemmCoopFP8_128x64           *vk.ComputePipeline
	gemmCoopFP8_64x128           *vk.ComputePipeline
	winogradInF2x2               *vk.ComputePipeline
	winogradInF2x2In16           *vk.ComputePipeline
	winogradOutF2x2              *vk.ComputePipeline
	winogradOutF2x2Out16         *vk.ComputePipeline
	winogradInF4x4               *vk.ComputePipeline
	winogradInF4x4In16           *vk.ComputePipeline
	winogradOutF4x4              *vk.ComputePipeline
	winogradOutF4x4Out16         *vk.ComputePipeline
	conv3x3F16_32x128            *vk.ComputePipeline
	conv3x3F16_32x128_F16        *vk.ComputePipeline
	conv3x3F16_64                *vk.ComputePipeline
	conv3x3F16_128               *vk.ComputePipeline
	conv3x3F16_64x128            *vk.ComputePipeline
	conv3x3F16_96x128            *vk.ComputePipeline
	conv3x3F16_64_Out16          *vk.ComputePipeline
	conv3x3F16_64_F16            *vk.ComputePipeline
	conv3x3F16_128_F16           *vk.ComputePipeline
	conv3x3F16_64x128_F16        *vk.ComputePipeline
	conv3x3F16_96x128_F16        *vk.ComputePipeline
	conv3x3F16SplitK_64          *vk.ComputePipeline
	conv3x3F16SplitK_128         *vk.ComputePipeline
	conv3x3F16SplitK_64x128      *vk.ComputePipeline
	conv3x3F16SplitK_64_In16     *vk.ComputePipeline
	conv3x3F16SplitK_128_In16    *vk.ComputePipeline
	conv3x3F16SplitK_64x128_In16 *vk.ComputePipeline
	reduceSplitK                 *vk.ComputePipeline
	reduceSplitKV4               *vk.ComputePipeline
	reduceSplitKV4F16            *vk.ComputePipeline
	conv3x3SmallM                *vk.ComputePipeline
	conv3x3SmallMT16             *vk.ComputePipeline
	conv3x3SmallMT8In16          *vk.ComputePipeline
	castF16Pad                   *vk.ComputePipeline
	castF16PadV4                 *vk.ComputePipeline
	rowGemvF16                   *vk.ComputePipeline
	gemv                         *vk.ComputePipeline
	gemvV4                       *vk.ComputePipeline
	gemvV4W32                    *vk.ComputePipeline
	gemvV4F16                    *vk.ComputePipeline
	gemvV4W32F16                 *vk.ComputePipeline
	hasCoopF16                   bool
	hasCoopFP8                   bool
	im2col3x3                    *vk.ComputePipeline
	dwConv3x3                    *vk.ComputePipeline
	dwConv3x3Tile16              *vk.ComputePipeline
	dwConv3x3Tile24              *vk.ComputePipeline
	dwConv3x3Tile24F16           *vk.ComputePipeline
	dwConv3x3Tile24F16Mean       *vk.ComputePipeline
	chanAffine                   *vk.ComputePipeline
	chanAffineV4                 *vk.ComputePipeline
	chanAffineV4F16              *vk.ComputePipeline
	chanAffineV4Out16            *vk.ComputePipeline
	reduceMean                   *vk.ComputePipeline
	reduceMeanV4                 *vk.ComputePipeline
	reduceMeanV4In16             *vk.ComputePipeline
	resize                       *vk.ComputePipeline
	resizeF16                    *vk.ComputePipeline
	pad2d                        *vk.ComputePipeline
	maxPool3x3                   *vk.ComputePipeline
	layerNormW32                 *vk.ComputePipeline
	layerNormV4D512W32           *vk.ComputePipeline
	softmax                      *vk.ComputePipeline
	softmaxD128W32               *vk.ComputePipeline
	softmaxTopK5                 *vk.ComputePipeline
	flashDiffAttn                *vk.ComputePipeline
	flashDiffAttnCoopF16         *vk.ComputePipeline
	swiGLUSplitV4                *vk.ComputePipeline
	swiGLUSplitV4F16             *vk.ComputePipeline
	unpackBGRU8                  *vk.ComputePipeline
	packDetPeaks                 *vk.ComputePipeline
	transpose                    *vk.ComputePipeline
	modI64                       *vk.ComputePipeline
	gatherA0                     *vk.ComputePipeline
	gatherSc                     *vk.ComputePipeline
	named                        []*vk.ComputePipeline
}

type pipelineSpec struct {
	dst  **vk.ComputePipeline
	spv  []uint32
	size uint32
	sg   uint32
	name string
}

func (p *Pipelines) compileSpecs(specs []pipelineSpec) error {
	for _, s := range specs {
		cp, err := p.ctx.CreateComputePipeline(s.spv, s.size, s.sg)
		if err != nil {
			return fmt.Errorf("compile pipeline %s: %w", s.name, err)
		}
		p.ctx.SetPipelineName(cp, s.name)
		p.named = append(p.named, cp)
		*s.dst = cp
	}
	return nil
}

func initPipelinesBase(p *Pipelines) error {
	return p.compileSpecs([]pipelineSpec{
		{&p.add, spirv.BuildBroadcastBinOp("add"), uint32(unsafe.Sizeof(spirv.BroadcastBinPC{})), 0, "add"},
		{&p.sub, spirv.BuildBroadcastBinOp("sub"), uint32(unsafe.Sizeof(spirv.BroadcastBinPC{})), 0, "sub"},
		{&p.mul, spirv.BuildBroadcastBinOp("mul"), uint32(unsafe.Sizeof(spirv.BroadcastBinPC{})), 0, "mul"},
		{&p.div, spirv.BuildBroadcastBinOp("div"), uint32(unsafe.Sizeof(spirv.BroadcastBinPC{})), 0, "div"},
		{&p.addFast, spirv.BuildContiguousBinOp("add"), uint32(unsafe.Sizeof(spirv.ContigBinPC{})), 0, "add_fast"},
		{&p.subFast, spirv.BuildContiguousBinOp("sub"), uint32(unsafe.Sizeof(spirv.ContigBinPC{})), 0, "sub_fast"},
		{&p.mulFast, spirv.BuildContiguousBinOp("mul"), uint32(unsafe.Sizeof(spirv.ContigBinPC{})), 0, "mul_fast"},
		{&p.divFast, spirv.BuildContiguousBinOp("div"), uint32(unsafe.Sizeof(spirv.ContigBinPC{})), 0, "div_fast"},
		{&p.addFastV4, spirv.BuildContiguousBinOpVec4("add"), uint32(unsafe.Sizeof(spirv.ContigBinPC{})), 0, "add_fast_v4"},
		{&p.addBcastInnerV4, spirv.BuildBroadcastInnerAddVec4(), uint32(unsafe.Sizeof(spirv.BcastInnerAddV4PC{})), 0, "add_bcast_inner_v4"},
		{&p.mulFastV4, spirv.BuildContiguousBinOpVec4("mul"), uint32(unsafe.Sizeof(spirv.ContigBinPC{})), 0, "mul_fast_v4"},
		{&p.chanMul, spirv.BuildChannelMul(), uint32(unsafe.Sizeof(spirv.ChannelMulPC{})), 0, "chan_mul"},
		{&p.chanMulV4, spirv.BuildChannelMulVec4(), uint32(unsafe.Sizeof(spirv.ChannelMulPC{})), 0, "chan_mul_v4"},
		{&p.chanMulV4F16, spirv.BuildChannelMulVec4F16(), uint32(unsafe.Sizeof(spirv.ChannelMulPC{})), 0, "chan_mul_v4_f16"},
		{&p.fastCopy, spirv.BuildFastCopy(), uint32(unsafe.Sizeof(spirv.FastCopyPC{})), 0, "fast_copy"},
		{&p.fastCopyV4, spirv.BuildFastCopyVec4(), uint32(unsafe.Sizeof(spirv.FastCopyPC{})), 0, "fast_copy_v4"},
		{&p.less, spirv.BuildBroadcastBinOp("less"), uint32(unsafe.Sizeof(spirv.BroadcastBinPC{})), 0, "less"},
		{&p.where, spirv.BuildWhereF32(), uint32(unsafe.Sizeof(spirv.WherePC{})), 0, "where"},
		{&p.sigmoid, spirv.BuildUnaryOp("sigmoid"), uint32(unsafe.Sizeof(spirv.UnaryPC{})), 0, "sigmoid"},
		{&p.silu, spirv.BuildUnaryOp("silu"), uint32(unsafe.Sizeof(spirv.UnaryPC{})), 0, "silu"},
		{&p.gelu, spirv.BuildUnaryOp("gelu"), uint32(unsafe.Sizeof(spirv.UnaryPC{})), 0, "gelu"},
		{&p.exp, spirv.BuildUnaryOp("exp"), uint32(unsafe.Sizeof(spirv.UnaryPC{})), 0, "exp"},
		{&p.erf, spirv.BuildUnaryOp("erf"), uint32(unsafe.Sizeof(spirv.UnaryPC{})), 0, "erf"},
		{&p.gemm, spirv.BuildBatchedGEMM(), uint32(unsafe.Sizeof(spirv.BatchedGEMMPC{})), 0, "gemm"},
		{&p.im2col3x3, spirv.BuildIm2Col3x3(), uint32(unsafe.Sizeof(spirv.Im2Col3x3PC{})), 0, "im2col3x3"},
		{&p.dwConv3x3, spirv.BuildDepthwiseConv3x3(), uint32(unsafe.Sizeof(spirv.DepthwiseConv3x3PC{})), 0, "dw_conv3x3"},
		{&p.dwConv3x3Tile16, spirv.BuildDepthwiseConv3x3Tile16(), uint32(unsafe.Sizeof(spirv.DepthwiseConv3x3PC{})), 0, "dw_conv3x3_t16"},
		{&p.dwConv3x3Tile24, spirv.BuildDepthwiseConv3x3Tile24(), uint32(unsafe.Sizeof(spirv.DepthwiseConv3x3PC{})), 0, "dw_conv3x3_t24"},
		{&p.dwConv3x3Tile24F16, spirv.BuildDepthwiseConv3x3Tile24F16(), uint32(unsafe.Sizeof(spirv.DepthwiseConv3x3PC{})), 0, "dw_conv3x3_t24_f16"},
		{&p.chanAffine, spirv.BuildChannelAffine(), uint32(unsafe.Sizeof(spirv.ChannelAffinePC{})), 0, "chan_affine"},
		{&p.chanAffineV4, spirv.BuildChannelAffineVec4(), uint32(unsafe.Sizeof(spirv.ChannelAffinePC{})), 0, "chan_affine_v4"},
		{&p.chanAffineV4F16, spirv.BuildChannelAffineVec4F16(), uint32(unsafe.Sizeof(spirv.ChannelAffinePC{})), 0, "chan_affine_v4_f16"},
		{&p.chanAffineV4Out16, spirv.BuildChannelAffineVec4OutF16(), uint32(unsafe.Sizeof(spirv.ChannelAffinePC{})), 0, "chan_affine_v4_out16"},
		{&p.reduceMean, spirv.BuildReduceMeanHW(), uint32(unsafe.Sizeof(spirv.ReduceMeanHWPC{})), 0, "reduce_mean_hw"},
		{&p.resize, spirv.BuildResizeBilinearAlignCorners(), uint32(unsafe.Sizeof(spirv.ResizePC{})), 0, "resize"},
		{&p.resizeF16, spirv.BuildResizeBilinearAlignCornersF16(), uint32(unsafe.Sizeof(spirv.ResizePC{})), 0, "resize_f16"},
		{&p.pad2d, spirv.BuildPad2DConstant(), uint32(unsafe.Sizeof(spirv.Pad2DPC{})), 0, "pad2d"},
		{&p.maxPool3x3, spirv.BuildMaxPool3x3(), uint32(unsafe.Sizeof(spirv.MaxPool3x3PC{})), 0, "maxpool3x3"},
		{&p.softmax, spirv.BuildSoftmaxLastAxis(), uint32(unsafe.Sizeof(spirv.SoftmaxPC{})), 0, "softmax"},
		{&p.transpose, spirv.BuildTranspose4D(), uint32(unsafe.Sizeof(spirv.Transpose4DPC{})), 0, "transpose4d"},
		{&p.modI64, spirv.BuildModI64(), uint32(unsafe.Sizeof(spirv.ModI64PC{})), 0, "mod_i64"},
		{&p.gatherA0, spirv.BuildGatherAxis0I64(), uint32(unsafe.Sizeof(spirv.GatherAxis0I64PC{})), 0, "gather_axis0"},
		{&p.gatherSc, spirv.BuildGatherScalarAxis(), uint32(unsafe.Sizeof(spirv.GatherScalarAxisPC{})), 0, "gather_scalar"},
	})
}

func initPipelinesWave32(p *Pipelines) error {
	return p.compileSpecs([]pipelineSpec{
		{&p.gemv, spirv.BuildGEMV(), uint32(unsafe.Sizeof(spirv.GEMVPC{})), 32, "gemv"},
		{&p.gemvV4, spirv.BuildGEMVVec4(), uint32(unsafe.Sizeof(spirv.GEMVPC{})), 32, "gemv_v4"},
		{&p.gemvV4W32, spirv.BuildGEMVVec4Wave32(), uint32(unsafe.Sizeof(spirv.GEMVPC{})), 32, "gemv_v4_w32"},
		{&p.gemvV4F16, spirv.BuildGEMVVec4F16(), uint32(unsafe.Sizeof(spirv.GEMVPC{})), 32, "gemv_v4_f16"},
		{&p.gemvV4W32F16, spirv.BuildGEMVVec4Wave32F16(), uint32(unsafe.Sizeof(spirv.GEMVPC{})), 0, "gemv_v4_w32_f16"},
		{&p.reduceMeanV4, spirv.BuildReduceMeanHWVec4(), uint32(unsafe.Sizeof(spirv.ReduceMeanHWPC{})), 32, "reduce_mean_hw_v4"},
		{&p.reduceMeanV4In16, spirv.BuildReduceMeanHWVec4InF16(), uint32(unsafe.Sizeof(spirv.ReduceMeanHWPC{})), 32, "reduce_mean_hw_v4_in16"},
		{&p.layerNormW32, spirv.BuildLayerNormWave32(), uint32(unsafe.Sizeof(spirv.LayerNormPC{})), 32, "layernorm_w32"},
		{&p.layerNormV4D512W32, spirv.BuildLayerNormVec4D512Wave32(), uint32(unsafe.Sizeof(spirv.LayerNormPC{})), 32, "layernorm_v4_d512_w32"},
		{&p.softmaxD128W32, spirv.BuildSoftmaxLastAxisD128Wave32(), uint32(unsafe.Sizeof(spirv.SoftmaxPC{})), 32, "softmax_d128_w32"},
		{&p.softmaxTopK5, spirv.BuildSoftmaxTopK5(), uint32(unsafe.Sizeof(spirv.SoftmaxTopK5PC{})), 32, "softmax_topk5"},
		{&p.flashDiffAttn, spirv.BuildFlashDiffAttn(), uint32(unsafe.Sizeof(spirv.FlashDiffAttnPC{})), 32, "flash_diff_attn"},
		{&p.swiGLUSplitV4, spirv.BuildSwiGLUSplitVec4(false), uint32(unsafe.Sizeof(spirv.SwiGLUSplitPC{})), 0, "swiglu_split_v4"},
		{&p.swiGLUSplitV4F16, spirv.BuildSwiGLUSplitVec4(true), uint32(unsafe.Sizeof(spirv.SwiGLUSplitPC{})), 0, "swiglu_split_v4_f16"},
		{&p.unpackBGRU8, spirv.BuildUnpackBGRU8ToCHWF32(), uint32(unsafe.Sizeof(spirv.UnpackBGRU8PC{})), 0, "unpack_bgr_u8"},
		{&p.packDetPeaks, spirv.BuildPackDetectorPeaks(), uint32(unsafe.Sizeof(spirv.PackDetPeaksPC{})), 32, "pack_det_peaks"},
	})
}

func initPipelinesCoopF16A(p *Pipelines) error {
	return p.compileSpecs([]pipelineSpec{
		{&p.castF16Pad, spirv.BuildCastF32ToF16Pad(), uint32(unsafe.Sizeof(spirv.CastF16PadPC{})), 0, "cast_f16_pad"},
		{&p.castF16PadV4, spirv.BuildCastF32ToF16PadVec4(), uint32(unsafe.Sizeof(spirv.CastF16PadPC{})), 0, "cast_f16_pad_v4"},
		{&p.rowGemvF16, spirv.BuildRowGEMVF16(), uint32(unsafe.Sizeof(spirv.RowGEMVF16PC{})), 0, "row_gemv_f16"},
		{&p.gemmCoopF16_64, spirv.BuildCoopGEMMF16xF16_64x64(), uint32(unsafe.Sizeof(spirv.CoopGEMMF16PC{})), 32, "gemm_coop_f16_64"},
		{&p.gemmCoopF16_128, spirv.BuildCoopGEMMF16xF16_128x128(), uint32(unsafe.Sizeof(spirv.CoopGEMMF16PC{})), 32, "gemm_coop_f16_128"},
		{&p.gemmCoopF16_128x64, spirv.BuildCoopGEMMF16xF16_128x64(), uint32(unsafe.Sizeof(spirv.CoopGEMMF16PC{})), 32, "gemm_coop_f16_128x64"},
		{&p.gemmCoopF16_64x128, spirv.BuildCoopGEMMF16xF16_64x128(), uint32(unsafe.Sizeof(spirv.CoopGEMMF16PC{})), 32, "gemm_coop_f16_64x128"},
		{&p.gemmCoopF16_64_F16, spirv.BuildCoopGEMMF16xF16_64x64_OutF16(), uint32(unsafe.Sizeof(spirv.CoopGEMMF16PC{})), 32, "gemm_coop_f16_64_f16"},
		{&p.gemmCoopF16_64x128_F16, spirv.BuildCoopGEMMF16xF16_64x128_OutF16(), uint32(unsafe.Sizeof(spirv.CoopGEMMF16PC{})), 32, "gemm_coop_f16_64x128_f16"},
		{&p.gemmCoopF16_128_F16, spirv.BuildCoopGEMMF16xF16_128x128_OutF16(), uint32(unsafe.Sizeof(spirv.CoopGEMMF16PC{})), 32, "gemm_coop_f16_128_f16"},
		{&p.gemmCoopF16_64_F16Epi, spirv.BuildCoopGEMMF16xF16_64x64_OutF16Epi(), uint32(unsafe.Sizeof(spirv.CoopGEMMF16PC{})), 32, "gemm_coop_f16_64_f16_epi"},
		{&p.gemmCoopF16_128_F16Epi, spirv.BuildCoopGEMMF16xF16_128x128_OutF16Epi(), uint32(unsafe.Sizeof(spirv.CoopGEMMF16PC{})), 32, "gemm_coop_f16_128_f16_epi"},
		{&p.gemmCoopF16_128x64_F16Epi, spirv.BuildCoopGEMMF16xF16_128x64_OutF16Epi(), uint32(unsafe.Sizeof(spirv.CoopGEMMF16PC{})), 32, "gemm_coop_f16_128x64_f16_epi"},
		{&p.gemmCoopF16_64x128_F16Epi, spirv.BuildCoopGEMMF16xF16_64x128_OutF16Epi(), uint32(unsafe.Sizeof(spirv.CoopGEMMF16PC{})), 32, "gemm_coop_f16_64x128_f16_epi"},
		{&p.dwConv3x3Tile24F16Mean, spirv.BuildDepthwiseConv3x3Tile24F16Mean(), uint32(unsafe.Sizeof(spirv.DepthwiseConv3x3MeanPC{})), 0, "dw_conv3x3_t24_f16_mean"},
		{&p.gemmCoopF16SplitK_64, spirv.BuildCoopGEMMF16xF16SplitK_64x64(), uint32(unsafe.Sizeof(spirv.CoopGEMMF16PC{})), 32, "gemm_coop_f16_sk_64"},
		{&p.gemmCoopF16SplitK_64_InScale, spirv.BuildCoopGEMMF16xF16SplitK_64x64_InScale(), uint32(unsafe.Sizeof(spirv.CoopGEMMF16PC{})), 32, "gemm_coop_f16_sk_64_inscale"},
		{&p.winogradInF2x2, spirv.BuildWinogradInF2x2(), uint32(unsafe.Sizeof(spirv.WinogradInF2x2PC{})), 0, "winograd_in_f2x2"},
		{&p.winogradInF2x2In16, spirv.BuildWinogradInF2x2InF16(), uint32(unsafe.Sizeof(spirv.WinogradInF2x2PC{})), 0, "winograd_in_f2x2_in16"},
		{&p.winogradOutF2x2, spirv.BuildWinogradOutF2x2(), uint32(unsafe.Sizeof(spirv.WinogradOutF2x2PC{})), 0, "winograd_out_f2x2"},
		{&p.winogradOutF2x2Out16, spirv.BuildWinogradOutF2x2OutF16(), uint32(unsafe.Sizeof(spirv.WinogradOutF2x2PC{})), 0, "winograd_out_f2x2_out16"},
		{&p.winogradInF4x4, spirv.BuildWinogradInF4x4(), uint32(unsafe.Sizeof(spirv.WinogradInF2x2PC{})), 0, "winograd_in_f4x4"},
		{&p.winogradInF4x4In16, spirv.BuildWinogradInF4x4InF16(), uint32(unsafe.Sizeof(spirv.WinogradInF2x2PC{})), 0, "winograd_in_f4x4_in16"},
		{&p.winogradOutF4x4, spirv.BuildWinogradOutF4x4(), uint32(unsafe.Sizeof(spirv.WinogradOutF2x2PC{})), 0, "winograd_out_f4x4"},
		{&p.winogradOutF4x4Out16, spirv.BuildWinogradOutF4x4OutF16(), uint32(unsafe.Sizeof(spirv.WinogradOutF2x2PC{})), 0, "winograd_out_f4x4_out16"},
	})
}

func initPipelinesCoopF16B(p *Pipelines) error {
	return p.compileSpecs([]pipelineSpec{
		{&p.conv3x3F16_32x128, spirv.BuildImplicitConv3x3F16_32x128(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 32, "conv3x3_f16_32x128"},
		{&p.conv3x3F16_32x128_F16, spirv.BuildImplicitConv3x3F16_32x128_F16(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 32, "conv3x3_f16_32x128_f16"},
		{&p.conv3x3F16_64, spirv.BuildImplicitConv3x3F16_64(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 32, "conv3x3_f16_64"},
		{&p.conv3x3F16_128, spirv.BuildImplicitConv3x3F16_128(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 32, "conv3x3_f16_128"},
		{&p.conv3x3F16_64x128, spirv.BuildImplicitConv3x3F16_64x128(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 32, "conv3x3_f16_64x128"},
		{&p.conv3x3F16_96x128, spirv.BuildImplicitConv3x3F16_96x128(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 32, "conv3x3_f16_96x128"},
		{&p.conv3x3F16_64_Out16, spirv.BuildImplicitConv3x3F16_64_OutF16(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 32, "conv3x3_f16_64_out16"},
		{&p.conv3x3F16_64_F16, spirv.BuildImplicitConv3x3F16_64_F16(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 32, "conv3x3_f16_64_f16"},
		{&p.conv3x3F16_128_F16, spirv.BuildImplicitConv3x3F16_128_F16(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 32, "conv3x3_f16_128_f16"},
		{&p.conv3x3F16_64x128_F16, spirv.BuildImplicitConv3x3F16_64x128_F16(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 32, "conv3x3_f16_64x128_f16"},
		{&p.conv3x3F16_96x128_F16, spirv.BuildImplicitConv3x3F16_96x128_F16(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 32, "conv3x3_f16_96x128_f16"},
		{&p.conv3x3F16SplitK_64, spirv.BuildImplicitConv3x3F16SplitK_64(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 32, "conv3x3_f16_sk_64"},
		{&p.conv3x3F16SplitK_128, spirv.BuildImplicitConv3x3F16SplitK_128(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 32, "conv3x3_f16_sk_128"},
		{&p.conv3x3F16SplitK_64x128, spirv.BuildImplicitConv3x3F16SplitK_64x128(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 32, "conv3x3_f16_sk_64x128"},
		{&p.conv3x3F16SplitK_64_In16, spirv.BuildImplicitConv3x3F16SplitK_64_InF16(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 32, "conv3x3_f16_sk_64_in16"},
		{&p.conv3x3F16SplitK_128_In16, spirv.BuildImplicitConv3x3F16SplitK_128_InF16(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 32, "conv3x3_f16_sk_128_in16"},
		{&p.conv3x3F16SplitK_64x128_In16, spirv.BuildImplicitConv3x3F16SplitK_64x128_InF16(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 32, "conv3x3_f16_sk_64x128_in16"},
		{&p.reduceSplitK, spirv.BuildReduceSplitK(), uint32(unsafe.Sizeof(spirv.ReduceSplitKPC{})), 0, "reduce_splitk"},
		{&p.reduceSplitKV4, spirv.BuildReduceSplitKVec4(), uint32(unsafe.Sizeof(spirv.ReduceSplitKPC{})), 0, "reduce_splitk_v4"},
		{&p.reduceSplitKV4F16, spirv.BuildReduceSplitKVec4F16(), uint32(unsafe.Sizeof(spirv.ReduceSplitKPC{})), 0, "reduce_splitk_v4_f16"},
		{&p.conv3x3SmallM, spirv.BuildDirectConv3x3SmallM(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 0, "conv3x3_smallm"},
		{&p.conv3x3SmallMT16, spirv.BuildDirectConv3x3SmallMTile16(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 0, "conv3x3_smallm_t16"},
		{&p.conv3x3SmallMT8In16, spirv.BuildDirectConv3x3SmallMTile8InF16(), uint32(unsafe.Sizeof(spirv.ImplicitConv3x3F16PC{})), 0, "conv3x3_smallm_t8_in16"},
		{&p.flashDiffAttnCoopF16, spirv.BuildFlashDiffAttnCoopF16(), uint32(unsafe.Sizeof(spirv.FlashDiffAttnPC{})), 32, "flash_diff_attn_coop_f16"},
	})
}

func initPipelinesCoopFP8(p *Pipelines) error {
	return p.compileSpecs([]pipelineSpec{
		{&p.castF32ToFP8Row, spirv.BuildCastF32ToFP8PerRow(), uint32(unsafe.Sizeof(spirv.CastFP8RowPC{})), 32, "cast_f32_to_fp8_row"},
		{&p.gemmCoopFP8_64, spirv.BuildCoopGEMMFP8xFP8_64x64(), uint32(unsafe.Sizeof(spirv.CoopGEMMFP8PC{})), 32, "gemm_coop_fp8_64"},
		{&p.gemmCoopFP8_128x64, spirv.BuildCoopGEMMFP8xFP8_128x64(), uint32(unsafe.Sizeof(spirv.CoopGEMMFP8PC{})), 32, "gemm_coop_fp8_128x64"},
		{&p.gemmCoopFP8_64x128, spirv.BuildCoopGEMMFP8xFP8_64x128(), uint32(unsafe.Sizeof(spirv.CoopGEMMFP8PC{})), 32, "gemm_coop_fp8_64x128"},
	})
}

// NewPipelines compiles all SPIR-V compute shaders once for reuse across models.
func NewPipelines(ctx *vk.Context) (*Pipelines, error) {
	p := &Pipelines{ctx: ctx}
	if err := initPipelinesBase(p); err != nil {
		p.Close()
		return nil, err
	}
	if err := initPipelinesWave32(p); err != nil {
		p.Close()
		return nil, err
	}
	if SupportsCoopF16(ctx) {
		if err := initPipelinesCoopF16A(p); err != nil {
			p.Close()
			return nil, err
		}
		if err := initPipelinesCoopF16B(p); err != nil {
			p.Close()
			return nil, err
		}
		p.hasCoopF16 = true
	}
	if SupportsCoopFP8E4M3(ctx) {
		if err := initPipelinesCoopFP8(p); err != nil {
			p.Close()
			return nil, err
		}
		p.hasCoopFP8 = true
	}
	return p, nil
}

func (p *Pipelines) Close() {
	if p == nil || p.ctx == nil {
		return
	}
	for _, pipe := range []*vk.ComputePipeline{
		p.add, p.sub, p.mul, p.div,
		p.addFast, p.subFast, p.mulFast, p.divFast, p.addFastV4, p.addBcastInnerV4, p.mulFastV4, p.chanMul, p.chanMulV4, p.chanMulV4F16, p.fastCopy, p.fastCopyV4,
		p.less, p.where, p.sigmoid, p.silu, p.gelu, p.exp, p.erf,
		p.gemm, p.gemmCoopF16_64, p.gemmCoopF16_128, p.gemmCoopF16_128x64, p.gemmCoopF16_64x128,
		p.gemmCoopF16_64_F16, p.gemmCoopF16_64x128_F16, p.gemmCoopF16_128_F16,
		p.gemmCoopF16_64_F16Epi, p.gemmCoopF16_128_F16Epi, p.gemmCoopF16_128x64_F16Epi, p.gemmCoopF16_64x128_F16Epi,
		p.gemmCoopF16SplitK_64, p.gemmCoopF16SplitK_64_InScale, p.castF32ToFP8Row,
		p.gemmCoopFP8_64, p.gemmCoopFP8_128x64, p.gemmCoopFP8_64x128,
		p.winogradInF2x2, p.winogradInF2x2In16, p.winogradOutF2x2, p.winogradOutF2x2Out16,
		p.winogradInF4x4, p.winogradInF4x4In16, p.winogradOutF4x4, p.winogradOutF4x4Out16,
		p.conv3x3F16_32x128, p.conv3x3F16_32x128_F16, p.conv3x3F16_64, p.conv3x3F16_128, p.conv3x3F16_64x128, p.conv3x3F16_96x128,
		p.conv3x3F16_64_Out16, p.conv3x3F16_64_F16, p.conv3x3F16_128_F16, p.conv3x3F16_64x128_F16, p.conv3x3F16_96x128_F16,
		p.conv3x3F16SplitK_64, p.conv3x3F16SplitK_128, p.conv3x3F16SplitK_64x128,
		p.conv3x3F16SplitK_64_In16, p.conv3x3F16SplitK_128_In16, p.conv3x3F16SplitK_64x128_In16,
		p.reduceSplitK, p.reduceSplitKV4, p.reduceSplitKV4F16, p.conv3x3SmallM, p.conv3x3SmallMT16, p.conv3x3SmallMT8In16, p.castF16Pad, p.castF16PadV4, p.rowGemvF16,
		p.gemv, p.gemvV4, p.gemvV4W32, p.gemvV4F16, p.gemvV4W32F16, p.im2col3x3, p.dwConv3x3, p.dwConv3x3Tile16, p.dwConv3x3Tile24, p.dwConv3x3Tile24F16, p.dwConv3x3Tile24F16Mean, p.chanAffine, p.chanAffineV4, p.chanAffineV4F16, p.chanAffineV4Out16, p.reduceMean, p.reduceMeanV4, p.reduceMeanV4In16,
		p.resize, p.resizeF16, p.pad2d, p.maxPool3x3, p.layerNormW32, p.layerNormV4D512W32, p.softmax, p.softmaxD128W32, p.softmaxTopK5, p.flashDiffAttn, p.flashDiffAttnCoopF16, p.swiGLUSplitV4, p.swiGLUSplitV4F16,
		p.unpackBGRU8, p.packDetPeaks,
		p.transpose, p.modI64, p.gatherA0, p.gatherSc,
	} {
		p.ctx.DestroyComputePipeline(pipe)
	}
}
