package engine

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"
	"unsafe"

	"github.com/sasasin/ftcn-ocr/internal/onnx"
	"github.com/sasasin/ftcn-ocr/internal/spirv"
	"github.com/sasasin/ftcn-ocr/internal/vk"
)

const alignBytes = 256

func alignUp(n uint64, a uint64) uint64 {
	return (n + a - 1) &^ (a - 1)
}

func numElems(shape []int64) int64 {
	n := int64(1)
	for _, d := range shape {
		n *= d
	}
	return n
}

func winogradChunkRows(batch, cout, cin, oH, oW int) (tilesH, tilesW, chunkRows int) {
	tilesH = (oH + 1) / 2
	tilesW = (oW + 1) / 2
	if batch < 1 {
		batch = 1
	}
	cinPad := alignUpInt(cin, 32)
	ntPad := alignUpInt(tilesH*tilesW, 8) * batch
	totalVM := uint64(16) * uint64(cinPad+cout) * uint64(ntPad) * 2
	const l2Target = 56 << 20 // 56 MiB inside 64 MiB L2 Infinity Cache
	if totalVM <= l2Target {
		return tilesH, tilesW, tilesH
	}
	nChunks := int((totalVM + l2Target - 1) / l2Target)
	chunkRows = (tilesH + nChunks - 1) / nChunks
	if chunkRows < 8 {
		chunkRows = 8
	}
	return tilesH, tilesW, chunkRows
}

func winograd4ChunkRows(batch, cout, cin, oH, oW, mElem int) (tilesH, tilesW, chunkRows int) {
	tilesH = (oH + 3) / 4
	tilesW = (oW + 3) / 4
	if batch < 1 {
		batch = 1
	}
	if mElem <= 0 {
		mElem = 2
	}
	cinPad := alignUpInt(cin, 32)
	ntPad := alignUpInt(tilesH*tilesW, 8) * batch
	totalVM := uint64(36) * (uint64(cinPad)*2 + uint64(cout)*uint64(mElem)) * uint64(ntPad)
	const l2Target = 56 << 20 // 56 MiB inside 64 MiB L2 Infinity Cache
	if totalVM <= l2Target {
		return tilesH, tilesW, tilesH
	}
	nChunks := int((totalVM + l2Target - 1) / l2Target)
	chunkRows = (tilesH + nChunks - 1) / nChunks
	if chunkRows < 4 {
		chunkRows = 4
	}
	return tilesH, tilesW, chunkRows
}

func isWinogradF4x4Eligible(scope string, n *onnx.Node, xVI, wVI, outVI onnx.ValueInfo) bool {
	if scope == "" || !isWinogradF2x2Eligible(n, xVI, wVI, outVI) {
		return false
	}
	oH, oW := outVI.Shape[2], outVI.Shape[3]
	if oW%2 != 0 {
		return false
	}
	switch scope {
	case "all", "all_m32":
		return true
	case "ge48", "ge48_m32", "ge48_192m32", "ge48_c128m32", "ge48_c64m32":
		return oH >= 48
	case "ge48_cin96":
		return oH >= 48 && xVI.Shape[1] >= 96
	case "24":
		return oH <= 24
	case "48":
		return oH <= 48
	case "96":
		return oH <= 96
	case "192", "192_m32", "192_c128m32":
		return oH >= 96
	default:
		return false
	}
}

func isWinogradF2x2Eligible(n *onnx.Node, xVI, wVI, outVI onnx.ValueInfo) bool {
	if n.OpType != "Conv" || n.AttrInt("group", 1) != 1 {
		return false
	}
	if wVI.Shape[2] != 3 || wVI.Shape[3] != 3 {
		return false
	}
	strides := n.AttrInts("strides")
	if len(strides) >= 1 && strides[0] != 1 {
		return false
	}
	if len(strides) >= 2 && strides[1] != 1 {
		return false
	}
	pads := n.AttrInts("pads")
	if len(pads) != 4 || pads[0] != 1 || pads[1] != 1 || pads[2] != 1 || pads[3] != 1 {
		return false
	}
	dils := n.AttrInts("dilations")
	if len(dils) >= 1 && dils[0] != 1 {
		return false
	}
	if len(dils) >= 2 && dils[1] != 1 {
		return false
	}
	cout := wVI.Shape[0]
	cin := xVI.Shape[1]
	oH, oW := outVI.Shape[2], outVI.Shape[3]
	if xVI.Shape[2] != oH || xVI.Shape[3] != oW {
		return false
	}
	// Restrict Winograd to high-channel layers where arithmetic intensity pays off.
	return cout >= 128 && cin >= 64 && oH >= 16 && oW >= 16
}

// chooseConv3x3Plan returns (tileMode, splitK) for implicit 3x3 FP16 CoopMat Conv.
// tileMode: 0 = 64x64, 1 = 128x128, 2 = 64x128, 3 = 96x128, 4 = 32x128.
func chooseConv3x3Plan(cout, N, cinPad uint32) (tileMode int, splitK uint32) {
	if cout <= 32 && N >= 128 && (N+127)/128 >= 64 {
		return 4, 1
	}
	if cout >= 96 && cout < 128 && N >= 128 && ((N+127)/128)*((cout+127)/128) >= 64 {
		return 1, 1
	}
	if cout >= 96 && N >= 128 && cout%96 == 0 && cout%128 != 0 {
		wgs96 := ((N + 127) / 128) * ((cout + 95) / 96)
		if wgs96 >= 64 {
			return 3, 1
		}
		if N >= 1024 && cinPad >= 256 {
			wgs64x128 := ((N + 127) / 128) * ((cout + 63) / 64)
			sk := min(uint32(4), (64+wgs64x128-1)/wgs64x128)
			sk = min(sk, cinPad/64)
			if sk < 2 {
				sk = 2
			}
			return 2, sk
		}
	}
	wgs128 := ((N + 127) / 128) * ((cout + 127) / 128)
	wgs64 := ((N + 63) / 64) * ((cout + 63) / 64)
	if cout >= 128 && N >= 128 && wgs128 >= 64 {
		return 1, 1
	}
	if wgs64 < 64 && cinPad >= 256 {
		if cinPad >= 512 && wgs64 <= 32 {
			return 0, 4
		}
		sk := min(uint32(4), (64+wgs64-1)/wgs64)
		sk = min(sk, cinPad/64)
		if sk < 2 {
			sk = 2
		}
		return 0, sk
	}
	if cout >= 128 && N >= 128 && wgs128 >= 32 && cinPad >= 256 {
		return 1, 2
	}
	return 0, 1
}

// chooseConv1x1SplitK selects a Split-K factor for 64x64 FP16 CoopMat Conv1x1 layers
// that under-occupy the 64 CUs on gfx1201.
func chooseConv1x1SplitK(M, N, kPad uint32) uint32 {
	if M >= 128 && N >= 128 && ((N+127)/128)*((M+127)/128) >= 64 {
		return 1
	}
	wgs64 := ((N + 63) / 64) * ((M + 63) / 64)
	if wgs64 <= 96 && kPad >= 2048 {
		return 4
	}
	if wgs64 <= 160 && kPad >= 1024 {
		return 2
	}
	return 1
}

func dtypeBytes(dt onnx.DataType) int64 {
	// GPU kernels (encodeBoolU32, BuildBroadcastBinOp("less"), BuildWhereF32) store bool tensors as 4-byte uint32 words.
	if dt == onnx.DTypeBool {
		return 4
	}
	b := dt.ByteSize()
	if b <= 0 {
		return 4
	}
	return int64(b)
}

func planConcatZeroCopy(
	g *onnx.Graph,
	si *onnx.ShapeInfo,
	wtLocs map[string]tensorLoc,
	tensorF16 map[string]bool,
	entries map[string]*allocEntry,
	aliases map[string]aliasInfo,
) {
	useCounts := buildUseCounts(g)
	prodByOut := make(map[string]*onnx.Node, len(g.Nodes))
	for _, n := range g.Nodes {
		if len(n.Outputs) == 1 && n.Outputs[0] != "" {
			prodByOut[n.Outputs[0]] = n
		}
	}
	graphIns := make(map[string]bool, len(g.Inputs))
	for _, inp := range g.Inputs {
		graphIns[inp.Name] = true
	}
	graphOuts := make(map[string]bool, len(g.Outputs))
	for _, out := range g.Outputs {
		graphOuts[out.Name] = true
	}

	for _, n := range g.Nodes {
		if n.OpType != "Concat" || n.AttrInt("axis", 0) != 1 || len(n.Outputs) != 1 {
			continue
		}
		outName := n.Outputs[0]
		outVI, okO := si.Values[outName]
		if !okO || len(outVI.Shape) != 4 || outVI.Shape[0] < 1 {
			continue
		}
		B := uint64(outVI.Shape[0])
		if _, isW := wtLocs[outName]; isW {
			continue
		}
		if _, isA := aliases[outName]; isA {
			continue
		}
		outE, okE := entries[outName]
		if !okE {
			continue
		}
		outBatchSz := outE.size / B
		if B > 1 && outBatchSz%16 != 0 {
			continue
		}
		subOff := uint64(0)
		for _, inp := range n.Inputs {
			inVI, okI := si.Values[inp]
			if !okI {
				break
			}
			sz := uint64(numElems(inVI.Shape)*tensorElemBytes(tensorF16, inp, inVI.DataType)) / B
			if subOff%16 == 0 && !graphIns[inp] && !graphOuts[inp] && useCounts[inp] == 1 {
				_, isW := wtLocs[inp]
				_, isA := aliases[inp]
				inE, hasE := entries[inp]
				prod := prodByOut[inp]
				if !isW && !isA && hasE && prod != nil && subOff+sz <= outBatchSz {
					canAlias := false
					if B == 1 {
						switch prod.OpType {
						case "Concat", "Identity", "Reshape", "Cast", "Slice":
						default:
							canAlias = true
						}
					} else {
						switch prod.OpType {
						case "Conv", "BatchNormalization", "Resize":
							canAlias = true
						case "Mul":
							if len(prod.Inputs) >= 2 {
								aVI := si.Values[prod.Inputs[0]]
								bVI := si.Values[prod.Inputs[1]]
								_, _, _, canAlias = isChanMulShape(aVI.Shape, bVI.Shape)
							}
						}
					}
					if canAlias {
						bs := uint64(0)
						if B > 1 {
							bs = outBatchSz
						}
						aliases[inp] = aliasInfo{root: outName, relOff: subOff, batchStride: bs}
						if inE.firstUse < outE.firstUse {
							outE.firstUse = inE.firstUse
						}
						delete(entries, inp)
					}
				}
			}
			subOff += sz
		}
	}
}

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
	castF16MulToFP8Col           *vk.ComputePipeline
	castF32MulToFP8Col           *vk.ComputePipeline
	gemmCoopFP8_64               *vk.ComputePipeline
	gemmCoopFP8_128x64           *vk.ComputePipeline
	gemmCoopFP8_64x128           *vk.ComputePipeline
	gemmCoopFP8_64_F16Epi        *vk.ComputePipeline
	gemmCoopFP8_128x64_F16Epi    *vk.ComputePipeline
	gemmCoopFP8_64x128_F16Epi    *vk.ComputePipeline
	gemmCoopFP8SplitK_64         *vk.ComputePipeline
	winogradInF2x2               *vk.ComputePipeline
	winogradInF2x2In16           *vk.ComputePipeline
	winogradOutF2x2              *vk.ComputePipeline
	winogradOutF2x2Out16         *vk.ComputePipeline
	winogradInF4x4               *vk.ComputePipeline
	winogradInF4x4In16           *vk.ComputePipeline
	winogradOutF4x4          *vk.ComputePipeline
	winogradOutF4x4Out16     *vk.ComputePipeline
	winogradOutF4x4In32      *vk.ComputePipeline
	winogradOutF4x4In32Out16 *vk.ComputePipeline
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
	im2col3x3F16                 *vk.ComputePipeline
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
	layerNorm                    *vk.ComputePipeline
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

// NewPipelines compiles all SPIR-V compute shaders once for reuse across models.
func NewPipelines(ctx *vk.Context) (*Pipelines, error) {
	p := &Pipelines{ctx: ctx}
	specs := []struct {
		dst  **vk.ComputePipeline
		spv  []uint32
		size uint32
		name string
	}{
		{&p.add, spirv.BuildBroadcastBinOp("add"), uint32(unsafe.Sizeof(spirv.BroadcastBinPC{})), "add"},
		{&p.sub, spirv.BuildBroadcastBinOp("sub"), uint32(unsafe.Sizeof(spirv.BroadcastBinPC{})), "sub"},
		{&p.mul, spirv.BuildBroadcastBinOp("mul"), uint32(unsafe.Sizeof(spirv.BroadcastBinPC{})), "mul"},
		{&p.div, spirv.BuildBroadcastBinOp("div"), uint32(unsafe.Sizeof(spirv.BroadcastBinPC{})), "div"},
		{&p.addFast, spirv.BuildContiguousBinOp("add"), uint32(unsafe.Sizeof(spirv.ContigBinPC{})), "add_fast"},
		{&p.subFast, spirv.BuildContiguousBinOp("sub"), uint32(unsafe.Sizeof(spirv.ContigBinPC{})), "sub_fast"},
		{&p.mulFast, spirv.BuildContiguousBinOp("mul"), uint32(unsafe.Sizeof(spirv.ContigBinPC{})), "mul_fast"},
		{&p.divFast, spirv.BuildContiguousBinOp("div"), uint32(unsafe.Sizeof(spirv.ContigBinPC{})), "div_fast"},
		{&p.addFastV4, spirv.BuildContiguousBinOpVec4("add"), uint32(unsafe.Sizeof(spirv.ContigBinPC{})), "add_fast_v4"},
		{&p.addBcastInnerV4, spirv.BuildBroadcastInnerAddVec4(), uint32(unsafe.Sizeof(spirv.BcastInnerAddV4PC{})), "add_bcast_inner_v4"},
		{&p.mulFastV4, spirv.BuildContiguousBinOpVec4("mul"), uint32(unsafe.Sizeof(spirv.ContigBinPC{})), "mul_fast_v4"},
		{&p.chanMul, spirv.BuildChannelMul(), uint32(unsafe.Sizeof(spirv.ChannelMulPC{})), "chan_mul"},
		{&p.chanMulV4, spirv.BuildChannelMulVec4(), uint32(unsafe.Sizeof(spirv.ChannelMulPC{})), "chan_mul_v4"},
		{&p.chanMulV4F16, spirv.BuildChannelMulVec4F16(), uint32(unsafe.Sizeof(spirv.ChannelMulPC{})), "chan_mul_v4_f16"},
		{&p.fastCopy, spirv.BuildFastCopy(), uint32(unsafe.Sizeof(spirv.FastCopyPC{})), "fast_copy"},
		{&p.fastCopyV4, spirv.BuildFastCopyVec4(), uint32(unsafe.Sizeof(spirv.FastCopyPC{})), "fast_copy_v4"},
		{&p.less, spirv.BuildBroadcastBinOp("less"), uint32(unsafe.Sizeof(spirv.BroadcastBinPC{})), "less"},
		{&p.where, spirv.BuildWhereF32(), uint32(unsafe.Sizeof(spirv.WherePC{})), "where"},
		{&p.sigmoid, spirv.BuildUnaryOp("sigmoid"), uint32(unsafe.Sizeof(spirv.UnaryPC{})), "sigmoid"},
		{&p.silu, spirv.BuildUnaryOp("silu"), uint32(unsafe.Sizeof(spirv.UnaryPC{})), "silu"},
		{&p.gelu, spirv.BuildUnaryOp("gelu"), uint32(unsafe.Sizeof(spirv.UnaryPC{})), "gelu"},
		{&p.exp, spirv.BuildUnaryOp("exp"), uint32(unsafe.Sizeof(spirv.UnaryPC{})), "exp"},
		{&p.erf, spirv.BuildUnaryOp("erf"), uint32(unsafe.Sizeof(spirv.UnaryPC{})), "erf"},
		{&p.gemm, spirv.BuildBatchedGEMM(), uint32(unsafe.Sizeof(spirv.BatchedGEMMPC{})), "gemm"},
		{&p.im2col3x3, spirv.BuildIm2Col3x3(), uint32(unsafe.Sizeof(spirv.Im2Col3x3PC{})), "im2col3x3"},
		{&p.dwConv3x3, spirv.BuildDepthwiseConv3x3(), uint32(unsafe.Sizeof(spirv.DepthwiseConv3x3PC{})), "dw_conv3x3"},
		{&p.dwConv3x3Tile16, spirv.BuildDepthwiseConv3x3Tile16(), uint32(unsafe.Sizeof(spirv.DepthwiseConv3x3PC{})), "dw_conv3x3_t16"},
		{&p.dwConv3x3Tile24, spirv.BuildDepthwiseConv3x3Tile24(), uint32(unsafe.Sizeof(spirv.DepthwiseConv3x3PC{})), "dw_conv3x3_t24"},
		{&p.dwConv3x3Tile24F16, spirv.BuildDepthwiseConv3x3Tile24F16(), uint32(unsafe.Sizeof(spirv.DepthwiseConv3x3PC{})), "dw_conv3x3_t24_f16"},
		{&p.chanAffine, spirv.BuildChannelAffine(), uint32(unsafe.Sizeof(spirv.ChannelAffinePC{})), "chan_affine"},
		{&p.chanAffineV4, spirv.BuildChannelAffineVec4(), uint32(unsafe.Sizeof(spirv.ChannelAffinePC{})), "chan_affine_v4"},
		{&p.chanAffineV4F16, spirv.BuildChannelAffineVec4F16(), uint32(unsafe.Sizeof(spirv.ChannelAffinePC{})), "chan_affine_v4_f16"},
		{&p.chanAffineV4Out16, spirv.BuildChannelAffineVec4OutF16(), uint32(unsafe.Sizeof(spirv.ChannelAffinePC{})), "chan_affine_v4_out16"},
		{&p.reduceMean, spirv.BuildReduceMeanHW(), uint32(unsafe.Sizeof(spirv.ReduceMeanHWPC{})), "reduce_mean_hw"},
		{&p.resize, spirv.BuildResizeBilinearAlignCorners(), uint32(unsafe.Sizeof(spirv.ResizePC{})), "resize"},
		{&p.resizeF16, spirv.BuildResizeBilinearAlignCornersF16(), uint32(unsafe.Sizeof(spirv.ResizePC{})), "resize_f16"},
		{&p.pad2d, spirv.BuildPad2DConstant(), uint32(unsafe.Sizeof(spirv.Pad2DPC{})), "pad2d"},
		{&p.maxPool3x3, spirv.BuildMaxPool3x3(), uint32(unsafe.Sizeof(spirv.MaxPool3x3PC{})), "maxpool3x3"},
		{&p.layerNorm, spirv.BuildLayerNorm(), uint32(unsafe.Sizeof(spirv.LayerNormPC{})), "layernorm"},
		{&p.softmax, spirv.BuildSoftmaxLastAxis(), uint32(unsafe.Sizeof(spirv.SoftmaxPC{})), "softmax"},
		{&p.transpose, spirv.BuildTranspose4D(), uint32(unsafe.Sizeof(spirv.Transpose4DPC{})), "transpose4d"},
		{&p.modI64, spirv.BuildModI64(), uint32(unsafe.Sizeof(spirv.ModI64PC{})), "mod_i64"},
		{&p.gatherA0, spirv.BuildGatherAxis0I64(), uint32(unsafe.Sizeof(spirv.GatherAxis0I64PC{})), "gather_axis0"},
		{&p.gatherSc, spirv.BuildGatherScalarAxis(), uint32(unsafe.Sizeof(spirv.GatherScalarAxisPC{})), "gather_scalar"},
	}
	for _, s := range specs {
		pipe, err := ctx.CreateComputePipeline(s.spv, s.size, 0)
		if err != nil {
			p.Close()
			return nil, fmt.Errorf("compile pipeline %s: %w", s.name, err)
		}
		ctx.SetPipelineName(pipe, s.name)
		p.named = append(p.named, pipe)
		*s.dst = pipe
	}
	gemvPipe, err := ctx.CreateComputePipeline(spirv.BuildGEMV(), uint32(unsafe.Sizeof(spirv.GEMVPC{})), 32)
	if err != nil {
		p.Close()
		return nil, fmt.Errorf("compile pipeline gemv: %w", err)
	}
	ctx.SetPipelineName(gemvPipe, "gemv")
	p.named = append(p.named, gemvPipe)
	p.gemv = gemvPipe

	gemvV4Pipe, err := ctx.CreateComputePipeline(spirv.BuildGEMVVec4(), uint32(unsafe.Sizeof(spirv.GEMVPC{})), 32)
	if err != nil {
		p.Close()
		return nil, fmt.Errorf("compile pipeline gemv_v4: %w", err)
	}
	ctx.SetPipelineName(gemvV4Pipe, "gemv_v4")
	p.named = append(p.named, gemvV4Pipe)
	p.gemvV4 = gemvV4Pipe

	gemvV4W32Pipe, err := ctx.CreateComputePipeline(spirv.BuildGEMVVec4Wave32(), uint32(unsafe.Sizeof(spirv.GEMVPC{})), 32)
	if err != nil {
		p.Close()
		return nil, fmt.Errorf("compile pipeline gemv_v4_w32: %w", err)
	}
	ctx.SetPipelineName(gemvV4W32Pipe, "gemv_v4_w32")
	p.named = append(p.named, gemvV4W32Pipe)
	p.gemvV4W32 = gemvV4W32Pipe

	gemvV4F16Pipe, err := ctx.CreateComputePipeline(spirv.BuildGEMVVec4F16(), uint32(unsafe.Sizeof(spirv.GEMVPC{})), 32)
	if err != nil {
		p.Close()
		return nil, fmt.Errorf("compile pipeline gemv_v4_f16: %w", err)
	}
	ctx.SetPipelineName(gemvV4F16Pipe, "gemv_v4_f16")
	p.named = append(p.named, gemvV4F16Pipe)
	p.gemvV4F16 = gemvV4F16Pipe

	gemvV4W32F16Pipe, err := ctx.CreateComputePipeline(spirv.BuildGEMVVec4Wave32F16(), uint32(unsafe.Sizeof(spirv.GEMVPC{})), 0)
	if err != nil {
		p.Close()
		return nil, fmt.Errorf("compile pipeline gemv_v4_w32_f16: %w", err)
	}
	ctx.SetPipelineName(gemvV4W32F16Pipe, "gemv_v4_w32_f16")
	p.named = append(p.named, gemvV4W32F16Pipe)
	p.gemvV4W32F16 = gemvV4W32F16Pipe

	reduceMeanV4Pipe, err := ctx.CreateComputePipeline(spirv.BuildReduceMeanHWVec4(), uint32(unsafe.Sizeof(spirv.ReduceMeanHWPC{})), 32)
	if err != nil {
		p.Close()
		return nil, fmt.Errorf("compile pipeline reduce_mean_hw_v4: %w", err)
	}
	ctx.SetPipelineName(reduceMeanV4Pipe, "reduce_mean_hw_v4")
	p.named = append(p.named, reduceMeanV4Pipe)
	p.reduceMeanV4 = reduceMeanV4Pipe

	reduceMeanV4In16Pipe, err := ctx.CreateComputePipeline(spirv.BuildReduceMeanHWVec4InF16(), uint32(unsafe.Sizeof(spirv.ReduceMeanHWPC{})), 32)
	if err != nil {
		p.Close()
		return nil, fmt.Errorf("compile pipeline reduce_mean_hw_v4_in16: %w", err)
	}
	ctx.SetPipelineName(reduceMeanV4In16Pipe, "reduce_mean_hw_v4_in16")
	p.named = append(p.named, reduceMeanV4In16Pipe)
	p.reduceMeanV4In16 = reduceMeanV4In16Pipe

	layerNormW32Pipe, err := ctx.CreateComputePipeline(spirv.BuildLayerNormWave32(), uint32(unsafe.Sizeof(spirv.LayerNormPC{})), 32)
	if err != nil {
		p.Close()
		return nil, fmt.Errorf("compile pipeline layernorm_w32: %w", err)
	}
	ctx.SetPipelineName(layerNormW32Pipe, "layernorm_w32")
	p.named = append(p.named, layerNormW32Pipe)
	p.layerNormW32 = layerNormW32Pipe

	layerNormD512Pipe, err := ctx.CreateComputePipeline(spirv.BuildLayerNormVec4D512Wave32(), uint32(unsafe.Sizeof(spirv.LayerNormPC{})), 32)
	if err != nil {
		p.Close()
		return nil, fmt.Errorf("compile pipeline layernorm_v4_d512_w32: %w", err)
	}
	ctx.SetPipelineName(layerNormD512Pipe, "layernorm_v4_d512_w32")
	p.named = append(p.named, layerNormD512Pipe)
	p.layerNormV4D512W32 = layerNormD512Pipe

	softmaxD128Pipe, err := ctx.CreateComputePipeline(spirv.BuildSoftmaxLastAxisD128Wave32(), uint32(unsafe.Sizeof(spirv.SoftmaxPC{})), 32)
	if err != nil {
		p.Close()
		return nil, fmt.Errorf("compile pipeline softmax_d128_w32: %w", err)
	}
	ctx.SetPipelineName(softmaxD128Pipe, "softmax_d128_w32")
	p.named = append(p.named, softmaxD128Pipe)
	p.softmaxD128W32 = softmaxD128Pipe

	topKPipe, err := ctx.CreateComputePipeline(spirv.BuildSoftmaxTopK5(), uint32(unsafe.Sizeof(spirv.SoftmaxTopK5PC{})), 32)
	if err != nil {
		p.Close()
		return nil, fmt.Errorf("compile pipeline softmax_topk5: %w", err)
	}
	ctx.SetPipelineName(topKPipe, "softmax_topk5")
	p.named = append(p.named, topKPipe)
	p.softmaxTopK5 = topKPipe

	fdaPipe, err := ctx.CreateComputePipeline(spirv.BuildFlashDiffAttn(), uint32(unsafe.Sizeof(spirv.FlashDiffAttnPC{})), 32)
	if err != nil {
		p.Close()
		return nil, fmt.Errorf("compile pipeline flash_diff_attn: %w", err)
	}
	ctx.SetPipelineName(fdaPipe, "flash_diff_attn")
	p.named = append(p.named, fdaPipe)
	p.flashDiffAttn = fdaPipe

	swiPipe, err := ctx.CreateComputePipeline(spirv.BuildSwiGLUSplitVec4(false), uint32(unsafe.Sizeof(spirv.SwiGLUSplitPC{})), 0)
	if err != nil {
		p.Close()
		return nil, fmt.Errorf("compile pipeline swiglu_split_v4: %w", err)
	}
	ctx.SetPipelineName(swiPipe, "swiglu_split_v4")
	p.named = append(p.named, swiPipe)
	p.swiGLUSplitV4 = swiPipe

	swiF16Pipe, err := ctx.CreateComputePipeline(spirv.BuildSwiGLUSplitVec4(true), uint32(unsafe.Sizeof(spirv.SwiGLUSplitPC{})), 0)
	if err != nil {
		p.Close()
		return nil, fmt.Errorf("compile pipeline swiglu_split_v4_f16: %w", err)
	}
	ctx.SetPipelineName(swiF16Pipe, "swiglu_split_v4_f16")
	p.named = append(p.named, swiF16Pipe)
	p.swiGLUSplitV4F16 = swiF16Pipe

	unpackPipe, err := ctx.CreateComputePipeline(spirv.BuildUnpackBGRU8ToCHWF32(), uint32(unsafe.Sizeof(spirv.UnpackBGRU8PC{})), 0)
	if err != nil {
		p.Close()
		return nil, fmt.Errorf("compile pipeline unpack_bgr_u8: %w", err)
	}
	ctx.SetPipelineName(unpackPipe, "unpack_bgr_u8")
	p.named = append(p.named, unpackPipe)
	p.unpackBGRU8 = unpackPipe

	packPeaksPipe, err := ctx.CreateComputePipeline(spirv.BuildPackDetectorPeaks(), uint32(unsafe.Sizeof(spirv.PackDetPeaksPC{})), 32)
	if err != nil {
		p.Close()
		return nil, fmt.Errorf("compile pipeline pack_det_peaks: %w", err)
	}
	ctx.SetPipelineName(packPeaksPipe, "pack_det_peaks")
	p.named = append(p.named, packPeaksPipe)
	p.packDetPeaks = packPeaksPipe

	if SupportsCoopF16(ctx) {
		coopSpecs := []struct {
			dst  **vk.ComputePipeline
			spv  []uint32
			size uint32
			sg   uint32
			name string
		}{
			{&p.castF16Pad, spirv.BuildCastF32ToF16Pad(), uint32(unsafe.Sizeof(spirv.CastF16PadPC{})), 0, "cast_f16_pad"},
			{&p.castF16PadV4, spirv.BuildCastF32ToF16PadVec4(), uint32(unsafe.Sizeof(spirv.CastF16PadPC{})), 0, "cast_f16_pad_v4"},
			{&p.im2col3x3F16, spirv.BuildIm2Col3x3F16(), uint32(unsafe.Sizeof(spirv.Im2Col3x3F16PC{})), 0, "im2col3x3_f16"},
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
			{&p.winogradOutF4x4In32, spirv.BuildWinogradOutF4x4In32(), uint32(unsafe.Sizeof(spirv.WinogradOutF2x2PC{})), 0, "winograd_out_f4x4_in32"},
			{&p.winogradOutF4x4In32Out16, spirv.BuildWinogradOutF4x4In32OutF16(), uint32(unsafe.Sizeof(spirv.WinogradOutF2x2PC{})), 0, "winograd_out_f4x4_in32_out16"},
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
		}
		for _, cs := range coopSpecs {
			cp, err := ctx.CreateComputePipeline(cs.spv, cs.size, cs.sg)
			if err != nil {
				p.Close()
				return nil, fmt.Errorf("compile pipeline %s: %w", cs.name, err)
			}
			ctx.SetPipelineName(cp, cs.name)
			p.named = append(p.named, cp)
			*cs.dst = cp
		}
		p.hasCoopF16 = true
	}
	if SupportsCoopFP8E4M3(ctx) {
		fp8Specs := []struct {
			dst  **vk.ComputePipeline
			spv  []uint32
			size uint32
			sg   uint32
			name string
		}{
			{&p.castF32ToFP8Row, spirv.BuildCastF32ToFP8PerRow(), uint32(unsafe.Sizeof(spirv.CastFP8RowPC{})), 32, "cast_f32_to_fp8_row"},
			{&p.castF16MulToFP8Col, spirv.BuildCastF16MulToFP8PerCol(), uint32(unsafe.Sizeof(spirv.CastFP8ColPC{})), 32, "cast_f16_mul_to_fp8_col"},
			{&p.castF32MulToFP8Col, spirv.BuildCastF32MulToFP8PerCol(), uint32(unsafe.Sizeof(spirv.CastFP8ColPC{})), 32, "cast_f32_mul_to_fp8_col"},
			{&p.gemmCoopFP8_64, spirv.BuildCoopGEMMFP8xFP8_64x64(), uint32(unsafe.Sizeof(spirv.CoopGEMMFP8PC{})), 32, "gemm_coop_fp8_64"},
			{&p.gemmCoopFP8_128x64, spirv.BuildCoopGEMMFP8xFP8_128x64(), uint32(unsafe.Sizeof(spirv.CoopGEMMFP8PC{})), 32, "gemm_coop_fp8_128x64"},
			{&p.gemmCoopFP8_64x128, spirv.BuildCoopGEMMFP8xFP8_64x128(), uint32(unsafe.Sizeof(spirv.CoopGEMMFP8PC{})), 32, "gemm_coop_fp8_64x128"},
			{&p.gemmCoopFP8_64_F16Epi, spirv.BuildCoopGEMMFP8xFP8_64x64_OutF16Epi(), uint32(unsafe.Sizeof(spirv.CoopGEMMFP8PC{})), 32, "gemm_coop_fp8_64_f16_epi"},
			{&p.gemmCoopFP8_128x64_F16Epi, spirv.BuildCoopGEMMFP8xFP8_128x64_OutF16Epi(), uint32(unsafe.Sizeof(spirv.CoopGEMMFP8PC{})), 32, "gemm_coop_fp8_128x64_f16_epi"},
			{&p.gemmCoopFP8_64x128_F16Epi, spirv.BuildCoopGEMMFP8xFP8_64x128_OutF16Epi(), uint32(unsafe.Sizeof(spirv.CoopGEMMFP8PC{})), 32, "gemm_coop_fp8_64x128_f16_epi"},
			{&p.gemmCoopFP8SplitK_64, spirv.BuildCoopGEMMFP8xFP8SplitK_64x64(), uint32(unsafe.Sizeof(spirv.CoopGEMMFP8PC{})), 32, "gemm_coop_fp8_sk_64"},
		}
		for _, cs := range fp8Specs {
			cp, err := ctx.CreateComputePipeline(cs.spv, cs.size, cs.sg)
			if err != nil {
				p.Close()
				return nil, fmt.Errorf("compile pipeline %s: %w", cs.name, err)
			}
			ctx.SetPipelineName(cp, cs.name)
			p.named = append(p.named, cp)
			*cs.dst = cp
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
		p.gemmCoopF16SplitK_64, p.gemmCoopF16SplitK_64_InScale, p.castF32ToFP8Row, p.castF16MulToFP8Col, p.castF32MulToFP8Col,
		p.gemmCoopFP8_64, p.gemmCoopFP8_128x64, p.gemmCoopFP8_64x128,
		p.gemmCoopFP8_64_F16Epi, p.gemmCoopFP8_128x64_F16Epi, p.gemmCoopFP8_64x128_F16Epi, p.gemmCoopFP8SplitK_64,
		p.winogradInF2x2, p.winogradInF2x2In16, p.winogradOutF2x2, p.winogradOutF2x2Out16,
		p.winogradInF4x4, p.winogradInF4x4In16, p.winogradOutF4x4, p.winogradOutF4x4Out16,
		p.winogradOutF4x4In32, p.winogradOutF4x4In32Out16,
		p.conv3x3F16_32x128, p.conv3x3F16_32x128_F16, p.conv3x3F16_64, p.conv3x3F16_128, p.conv3x3F16_64x128, p.conv3x3F16_96x128,
		p.conv3x3F16_64_Out16, p.conv3x3F16_64_F16, p.conv3x3F16_128_F16, p.conv3x3F16_64x128_F16, p.conv3x3F16_96x128_F16,
		p.conv3x3F16SplitK_64, p.conv3x3F16SplitK_128, p.conv3x3F16SplitK_64x128,
		p.conv3x3F16SplitK_64_In16, p.conv3x3F16SplitK_128_In16, p.conv3x3F16SplitK_64x128_In16,
		p.reduceSplitK, p.reduceSplitKV4, p.reduceSplitKV4F16, p.conv3x3SmallM, p.conv3x3SmallMT16, p.conv3x3SmallMT8In16, p.castF16Pad, p.castF16PadV4, p.im2col3x3F16, p.rowGemvF16,
		p.gemv, p.gemvV4, p.gemvV4W32, p.gemvV4F16, p.gemvV4W32F16, p.im2col3x3, p.dwConv3x3, p.dwConv3x3Tile16, p.dwConv3x3Tile24, p.dwConv3x3Tile24F16, p.dwConv3x3Tile24F16Mean, p.chanAffine, p.chanAffineV4, p.chanAffineV4F16, p.chanAffineV4Out16, p.reduceMean, p.reduceMeanV4, p.reduceMeanV4In16,
		p.resize, p.resizeF16, p.pad2d, p.maxPool3x3, p.layerNorm, p.layerNormW32, p.layerNormV4D512W32, p.softmax, p.softmaxD128W32, p.softmaxTopK5, p.flashDiffAttn, p.flashDiffAttnCoopF16, p.swiGLUSplitV4, p.swiGLUSplitV4F16,
		p.unpackBGRU8, p.packDetPeaks,
		p.transpose, p.modI64, p.gatherA0, p.gatherSc,
	} {
		p.ctx.DestroyComputePipeline(pipe)
	}
}

type ioBinding struct {
	name      string
	dtype     onnx.DataType
	shape     []int64
	byteSize  uint64
	stageOff  uint64
	actBuf    *vk.Buffer
	actOffset uint64
}

// TopK5Result holds zero-copy views of top-5 (index, probability) pairs per row.
type TopK5Result struct {
	Idx  []uint32
	Prob []float32
}

// DetectorCompactResult holds zero-copy views from compact GPU TextDetector execution.
type DetectorCompactResult struct {
	LineSep    []float32 // [2 * 192 * 192]: line (ch4) then sep (ch5) logits
	TotalPeaks uint32
	PeakIdx    []uint32  // ascending pixel indices [0..StoredPeaks-1]
	PeakFeat   []float32 // [StoredPeaks * 100] contiguous per peak
	PeakHM     []float32 // [StoredPeaks * 10] all heatmap channels contiguous per peak
}

type aliasInfo struct {
	root        string
	relOff      uint64
	batchStride uint64 // >0 when per-batch stride differs from contiguous C*H*W (e.g. Concat zero-copy with B>1)
}

type topKBinding struct {
	name    string
	rows    uint32
	d       uint32
	srcBuf  *vk.Buffer
	srcOff  uint64
	idxOff  uint64
	probOff uint64
}

type sessionPlan struct {
	g             *onnx.Graph
	si            *onnx.ShapeInfo
	wtLocs        map[string]tensorLoc
	wtF16Locs     map[string]tensorLoc
	wtFP8Locs     map[string]tensorLoc
	wtFP8ScaleLoc map[string]tensorLoc
	fusedInScale  map[string]string // convOutName -> scaleK tensor name (fused SE ChanMul)
	fusedMeanOut  map[string]string // dwOutName -> meanOutName (fused 24x24 DWConv3x3 + ReduceMean)
	bnScaleLoc    map[string]tensorLoc
	bnBiasLoc     map[string]tensorLoc
	tensorF16     map[string]bool
	entries       map[string]*allocEntry
	aliases       map[string]aliasInfo
	outOrder      []string
	inStageSz     uint64
	outStageSz    uint64
}

func (pl *sessionPlan) resolveRoot(name string) (string, uint64) {
	rel := uint64(0)
	cur := name
	for {
		a, ok := pl.aliases[cur]
		if !ok {
			return cur, rel
		}
		rel += a.relOff
		cur = a.root
	}
}

// Session is a compiled, statically planned Vulkan ONNX model with a pre-recorded command buffer.
type Session struct {
	ctx          *vk.Context
	pipes        *Pipelines
	plan         *sessionPlan
	queueIdx     uint32
	ownsWeights  bool
	pool         *vk.CommandPool
	cb           *vk.CommandBuffer
	profCB       *vk.CommandBuffer
	recordBody   func(cb *vk.CommandBuffer, prof *GPUProfiler) error
	weightBuf    *vk.Buffer
	actBuf       *vk.Buffer
	scratchBuf   *vk.Buffer
	stageInBuf   *vk.Buffer
	stageOutBuf  *vk.Buffer
	stageInPtr   unsafe.Pointer
	stageOutPtr  unsafe.Pointer
	inputs       map[string]ioBinding
	outputs      map[string]ioBinding
	outOrder     []string
	topKOutNames []string
	topKBindings map[string]topKBinding
	topKDevBuf   *vk.Buffer
	topKStageBuf *vk.Buffer
	topKStagePtr unsafe.Pointer
	topKTotalSz  uint64
	topKCB       *vk.CommandBuffer
	topKProfCB   *vk.CommandBuffer

	detCompactMaxPeaks uint32
	detNumPix          uint32
	detMapPlane        uint32
	detFeatDim         uint32
	detRawBGRBytes     uint64
	detCutOffOff       uint64
	detLUTOff          uint64
	detInCopySz        uint64
	detHMBytes         uint64
	detHMStageOff      uint64
	detPeakStageOff    uint64
	detMetaOff         uint64
	detIdxOff          uint64
	detFeatOff         uint64
	detRegOff          uint64
	detPeakTotalSz     uint64
	detInDevBuf        *vk.Buffer
	detInStageBuf      *vk.Buffer
	detInStagePtr      unsafe.Pointer
	detPeakDevBuf      *vk.Buffer
	detOutStageBuf     *vk.Buffer
	detOutStagePtr     unsafe.Pointer
	detCompactCB       *vk.CommandBuffer
	detCompactProfCB   *vk.CommandBuffer

	WeightBytes   uint64
	ActBytes      uint64
	ScratchBytes  uint64
	NodeCount     int
	BatchSize     int
	PrecisionMode string
	useFP8Tr      bool
	wino4Scope    string
}

type tensorLoc struct {
	buf    *vk.Buffer
	offset uint64
	bda    uint64
	size   uint64
	root   string // canonical root tensor name for alias lifetime tracking
	isWt   bool
}

type allocEntry struct {
	name     string
	size     uint64
	firstUse int
	lastUse  int
	offset   uint64
}

// LoadSession parses an ONNX model, folds BatchNorm and constants, plans VRAM buffers,
// uploads weights, and pre-records a single reusable Vulkan command buffer.
func LoadSession(ctx *vk.Context, pipes *Pipelines, modelPath string) (*Session, error) {
	return LoadSessionWithBatch(ctx, pipes, modelPath, 1)
}

// LoadSessionWithBatch is like LoadSession but rewrites leading batch-1 dimensions to batch (>1).
func LoadSessionWithBatch(ctx *vk.Context, pipes *Pipelines, modelPath string, batch int64) (*Session, error) {
	return LoadSessionWithBatchOnQueue(ctx, pipes, modelPath, batch, 0)
}

// LoadSessionWithBatchOnQueue is like LoadSessionWithBatch and binds execution resources to queueIdx.
func LoadSessionWithBatchOnQueue(ctx *vk.Context, pipes *Pipelines, modelPath string, batch int64, queueIdx uint32) (*Session, error) {
	m, err := onnx.LoadFile(modelPath)
	if err != nil {
		return nil, fmt.Errorf("load %s: %w", modelPath, err)
	}
	if _, err := onnx.FoldBatchNorm(&m.Graph); err != nil {
		return nil, fmt.Errorf("fold bn %s: %w", modelPath, err)
	}
	if _, err := onnx.FoldConstants(&m.Graph); err != nil {
		return nil, fmt.Errorf("fold const %s: %w", modelPath, err)
	}
	if batch > 1 {
		if err := onnx.SetBatchSize(&m.Graph, batch); err != nil {
			return nil, fmt.Errorf("set batch %d %s: %w", batch, modelPath, err)
		}
	}
	si, err := onnx.InferShapes(&m.Graph)
	if err != nil {
		return nil, fmt.Errorf("infer shapes %s: %w", modelPath, err)
	}
	FuseGraph(&m.Graph, si)

	precMode, err := ResolvePrecisionMode(ctx)
	if err != nil {
		return nil, err
	}

	effBatch := 1
	if batch > 1 {
		effBatch = int(batch)
	}

	g := &m.Graph
	s := &Session{
		ctx:           ctx,
		pipes:         pipes,
		inputs:        make(map[string]ioBinding, len(g.Inputs)),
		outputs:       make(map[string]ioBinding, len(g.Outputs)),
		NodeCount:     len(g.Nodes),
		BatchSize:     effBatch,
		PrecisionMode: precMode,
	}

	// 1. Collect all constant/weight data into one packed host slice.
	var wtData []byte
	wtLocs := make(map[string]tensorLoc, len(g.Initializers)+64)
	addWeight := func(name string, raw []byte) tensorLoc {
		off := alignUp(uint64(len(wtData)), alignBytes)
		if off > uint64(len(wtData)) {
			wtData = append(wtData, make([]byte, int(off)-len(wtData))...)
		}
		wtData = append(wtData, raw...)
		loc := tensorLoc{offset: off, size: uint64(len(raw)), root: name, isWt: true}
		if name != "" {
			wtLocs[name] = loc
		}
		return loc
	}

	encodeF32 := func(vals []float32) []byte {
		b := make([]byte, len(vals)*4)
		for i, v := range vals {
			binary.LittleEndian.PutUint32(b[i*4:i*4+4], math.Float32bits(v))
		}
		return b
	}
	encodeI64 := func(vals []int64) []byte {
		b := make([]byte, len(vals)*8)
		for i, v := range vals {
			binary.LittleEndian.PutUint64(b[i*8:i*8+8], uint64(v))
		}
		return b
	}
	encodeBoolU32 := func(raw []byte) []byte {
		b := make([]byte, len(raw)*4)
		for i, v := range raw {
			if v != 0 {
				binary.LittleEndian.PutUint32(b[i*4:i*4+4], 1)
			}
		}
		return b
	}

	useCoopF16 := (precMode == PrecisionFP16Coop || precMode == PrecisionFP8Coop) && pipes.hasCoopF16
	fp8TrScope := ""
	if pipes.hasCoopFP8 {
		fp8TrScope = useFP8TransformerScope(ctx, precMode)
	}
	isDecoder := strings.Contains(modelPath, "Decoder")
	fp8DetScope := ""
	if pipes.hasCoopFP8 {
		fp8DetScope = useFP8DetectorScope(ctx, precMode)
	}
	s.useFP8Tr = fp8TrScope != ""
	wino4Scope := winograd4Scope()
	s.wino4Scope = wino4Scope
	fusedInScale := make(map[string]string)
	fusedMeanOut := make(map[string]string)
	if useCoopF16 {
		uses := buildUseCounts(g)
		byOut, _ := buildNodeIndex(g)
		removed := make([]bool, len(g.Nodes))
		// 1. Dynamically fuse SE ChanMul(x, s) -> FP8 Conv1x1 or FP16 Split-K Conv1x1.
		for _, n := range g.Nodes {
			if n.OpType != "Conv" || len(n.Outputs) != 1 || len(n.Inputs) < 2 {
				continue
			}
			xVI := si.Values[n.Inputs[0]]
			wVI := si.Values[n.Inputs[1]]
			outVI := si.Values[n.Outputs[0]]
			if n.AttrInt("group", 1) != 1 || wVI.Shape[2] != 1 || wVI.Shape[3] != 1 {
				continue
			}
			M := int(wVI.Shape[0])
			K := int(xVI.Shape[1])
			N := int(outVI.Shape[2] * outVI.Shape[3])
			fp8Elig := fp8DetConvEligible(fp8DetScope, M, N, K)
			fp16SK := !fp8Elig && K%32 == 0 && N%8 == 0 && chooseConv1x1SplitK(uint32(M), uint32(N), uint32(K)) > 1
			if !fp8Elig && !fp16SK {
				continue
			}
			mulIdx, ok := byOut[n.Inputs[0]]
			if !ok || uses[n.Inputs[0]] != 1 {
				continue
			}
			mn := g.Nodes[mulIdx]
			if mn.OpType != "Mul" || len(mn.Inputs) != 2 {
				continue
			}
			if _, _, swap, isCM := isChanMulShape(si.Values[mn.Inputs[0]].Shape, si.Values[mn.Inputs[1]].Shape); isCM {
				xName, sName := mn.Inputs[0], mn.Inputs[1]
				if swap {
					xName, sName = mn.Inputs[1], mn.Inputs[0]
				}
				// For FP16 Split-K InScale, require producer to stay FP16 (DWConv3x3 24x24/48x48).
				if fp16SK {
					pIdx, hasP := byOut[xName]
					if !hasP {
						continue
					}
					pn := g.Nodes[pIdx]
					if pn.OpType != "Conv" || len(pn.Inputs) < 2 {
						continue
					}
					pxVI := si.Values[pn.Inputs[0]]
					pwVI := si.Values[pn.Inputs[1]]
					poVI := si.Values[pn.Outputs[0]]
					if pn.AttrInt("group", 1) != pxVI.Shape[1] || pxVI.Shape[1] != pwVI.Shape[0] || pwVI.Shape[2] != 3 || pwVI.Shape[3] != 3 {
						continue
					}
					psH := int64(1)
					if st := pn.AttrInts("strides"); len(st) >= 1 {
						psH = st[0]
					}
					ppT := int64(0)
					if pd := pn.AttrInts("pads"); len(pd) >= 1 {
						ppT = pd[0]
					}
					if psH != 1 || ppT != 1 || poVI.Shape[2] != pxVI.Shape[2] || poVI.Shape[3] != pxVI.Shape[3] ||
						pxVI.Shape[2] < 24 || pxVI.Shape[3] < 24 || pxVI.Shape[3]%2 != 0 || (poVI.Shape[2]*poVI.Shape[3])%8 != 0 {
						continue
					}
				}
				n.Inputs[0] = xName
				fusedInScale[n.Outputs[0]] = sName
				removed[mulIdx] = true
			}
		}
		// 2. Dynamically fuse DWConv3x3(24x24, s=1, p=1) -> ReduceMean(HW).
		for i, n := range g.Nodes {
			if removed[i] || n.OpType != "ReduceMean" || len(n.Outputs) != 1 || len(n.Inputs) < 1 {
				continue
			}
			inName := n.Inputs[0]
			inVI := si.Values[inName]
			if len(inVI.Shape) != 4 || inVI.Shape[2] != 24 || inVI.Shape[3] != 24 {
				continue
			}
			dwIdx, ok := byOut[inName]
			if !ok || removed[dwIdx] {
				continue
			}
			dn := g.Nodes[dwIdx]
			if dn.OpType != "Conv" || len(dn.Outputs) != 1 || len(dn.Inputs) < 2 {
				continue
			}
			if _, already := fusedMeanOut[inName]; already {
				continue
			}
			xVI := si.Values[dn.Inputs[0]]
			wVI := si.Values[dn.Inputs[1]]
			cin := xVI.Shape[1]
			sH := dn.AttrInt("strides", 1)
			if st := dn.AttrInts("strides"); len(st) >= 1 {
				sH = st[0]
			}
			pT := int64(0)
			if pd := dn.AttrInts("pads"); len(pd) >= 1 {
				pT = pd[0]
			}
			if dn.AttrInt("group", 1) == cin && cin == wVI.Shape[0] && wVI.Shape[2] == 3 && wVI.Shape[3] == 3 &&
				sH == 1 && pT == 1 && xVI.Shape[2] == 24 && xVI.Shape[3] == 24 {
				fusedMeanOut[inName] = n.Outputs[0]
				removed[i] = true
			}
		}
		compactNodes(g, removed)
	}
	// Identify constant weights consumed exclusively by FP16/FP8 CoopMat paths so we skip duplicate FP32 uploads.
	type f16Spec struct {
		isConv3x3                    bool
		isWinograd                   bool
		isWinograd4                  bool
		fp8PerRow                    bool
		rows, cols, rowsPad, colsPad int
		cout, cin, cinPad            int
	}
	f16Specs := make(map[string]f16Spec)
	fp8Specs := make(map[string]f16Spec)
	usedFP32 := make(map[string]bool, len(g.Nodes)*2)
	for _, n := range g.Nodes {
		if useCoopF16 && n.OpType == "Conv" {
			xVI := si.Values[n.Inputs[0]]
			wVI := si.Values[n.Inputs[1]]
			outVI := si.Values[n.Outputs[0]]
			group := n.AttrInt("group", 1)
			oHW := int(outVI.Shape[2] * outVI.Shape[3])
			kH, kW := wVI.Shape[2], wVI.Shape[3]
			if group == 1 && oHW == 1 && kH == 1 && kW == 1 && int(xVI.Shape[1])%8 == 0 {
				usedFP32[n.Inputs[0]] = true
				if len(n.Inputs) >= 3 && n.Inputs[2] != "" {
					usedFP32[n.Inputs[2]] = true
				}
				if len(n.Inputs) >= 4 && n.Inputs[3] != "" {
					usedFP32[n.Inputs[3]] = true
				}
				M := int(wVI.Shape[0])
				K := int(xVI.Shape[1])
				f16Specs[n.Inputs[1]] = f16Spec{rows: M, cols: K, rowsPad: M, colsPad: K}
				continue
			}
			if group == 1 && oHW > 1 && kH == 1 && kW == 1 {
				usedFP32[n.Inputs[0]] = true
				if len(n.Inputs) >= 3 && n.Inputs[2] != "" {
					usedFP32[n.Inputs[2]] = true
				}
				if len(n.Inputs) >= 4 && n.Inputs[3] != "" {
					usedFP32[n.Inputs[3]] = true
				}
				if skName, ok := fusedInScale[n.Outputs[0]]; ok {
					usedFP32[skName] = true
				}
				M := int(wVI.Shape[0])
				K := int(xVI.Shape[1])
				if fp8DetConvEligible(fp8DetScope, M, oHW, K) {
					kPad8 := alignUpInt(K, 64)
					fp8Specs[n.Inputs[1]] = f16Spec{fp8PerRow: true, rows: M, cols: K, rowsPad: M, colsPad: kPad8}
					continue
				}
				kPad := alignUpInt(K, 32)
				f16Specs[n.Inputs[1]] = f16Spec{rows: M, cols: K, rowsPad: M, colsPad: kPad}
				continue
			}
			if group == 1 && oHW > 1 && kH == 3 && kW == 3 {
				usedFP32[n.Inputs[0]] = true
				if len(n.Inputs) >= 3 && n.Inputs[2] != "" {
					usedFP32[n.Inputs[2]] = true
				}
				if len(n.Inputs) >= 4 && n.Inputs[3] != "" {
					usedFP32[n.Inputs[3]] = true
				}
				M := int(wVI.Shape[0])
				cin := int(xVI.Shape[1])
				isWino := isWinogradF2x2Eligible(n, xVI, wVI, outVI)
				isWino4 := isWinogradF4x4Eligible(wino4Scope, n, xVI, wVI, outVI)
				f16Specs[n.Inputs[1]] = f16Spec{isConv3x3: !isWino, isWinograd: isWino && !isWino4, isWinograd4: isWino4, cout: M, cin: cin, cinPad: alignUpInt(cin, 32)}
				continue
			}
		}
		if useCoopF16 && n.OpType == "MatMul" {
			bName := n.Inputs[1]
			if _, isConst := si.Constants[bName]; isConst {
				bVI := si.Values[bName]
				if len(bVI.Shape) == 2 {
					usedFP32[n.Inputs[0]] = true
					if len(n.Inputs) >= 3 && n.Inputs[2] != "" {
						usedFP32[n.Inputs[2]] = true
					}
					if len(n.Inputs) >= 4 && n.Inputs[3] != "" {
						usedFP32[n.Inputs[3]] = true
					}
					K := int(bVI.Shape[0])
					N := int(bVI.Shape[1])
					if fp8TrMatMulEligible(fp8TrScope, isDecoder, K, N) {
						kPad := alignUpInt(K, 64)
						nPad := alignUpInt(N, 16)
						fp8Specs[bName] = f16Spec{rows: K, cols: N, rowsPad: kPad, colsPad: nPad}
						continue
					}
					kPad := alignUpInt(K, 32)
					nPad := alignUpInt(N, 8)
					f16Specs[bName] = f16Spec{rows: K, cols: N, rowsPad: kPad, colsPad: nPad}
					continue
				}
			}
		}
		for _, inp := range n.Inputs {
			if inp != "" {
				usedFP32[inp] = true
			}
		}
	}
	for _, out := range g.Outputs {
		usedFP32[out.Name] = true
	}

	wtF16Locs := make(map[string]tensorLoc, len(f16Specs))
	wtFP8Locs := make(map[string]tensorLoc, len(fp8Specs))
	wtFP8ScaleLoc := make(map[string]tensorLoc, len(fp8Specs))
	for _, init := range g.Initializers {
		spec, wantF16 := f16Specs[init.Name]
		spec8, wantF8 := fp8Specs[init.Name]
		wantF32 := usedFP32[init.Name]
		if !wantF16 && !wantF8 && !wantF32 {
			continue
		}
		switch init.DataType {
		case onnx.DTypeFloat:
			fs, err := init.AsFloat32()
			if err != nil {
				return nil, err
			}
			if wantF8 {
				var raw8 []byte
				var scales []float32
				if spec8.fp8PerRow {
					raw8, scales = packMatrixFP8PerRow(fs, spec8.rows, spec8.cols, spec8.rowsPad, spec8.colsPad)
				} else {
					raw8, scales = packMatrixFP8PerCol(fs, spec8.rows, spec8.cols, spec8.rowsPad, spec8.colsPad)
				}
				off8 := alignUp(uint64(len(wtData)), alignBytes)
				if off8 > uint64(len(wtData)) {
					wtData = append(wtData, make([]byte, int(off8)-len(wtData))...)
				}
				wtData = append(wtData, raw8...)
				wtFP8Locs[init.Name] = tensorLoc{offset: off8, size: uint64(len(raw8)), root: init.Name, isWt: true}

				scRaw := encodeFloat32Slice(scales)
				offSc := alignUp(uint64(len(wtData)), alignBytes)
				if offSc > uint64(len(wtData)) {
					wtData = append(wtData, make([]byte, int(offSc)-len(wtData))...)
				}
				wtData = append(wtData, scRaw...)
				wtFP8ScaleLoc[init.Name] = tensorLoc{offset: offSc, size: uint64(len(scRaw)), root: init.Name, isWt: true}
			}
			if wantF16 {
				var raw16 []byte
				if spec.isWinograd4 {
					raw16 = packConv3x3WinogradF4x4F16(fs, spec.cout, spec.cin, spec.cinPad)
				} else if spec.isWinograd {
					raw16 = packConv3x3WinogradF16(fs, spec.cout, spec.cin, spec.cinPad)
				} else if spec.isConv3x3 {
					raw16 = packConv3x3WeightF16(fs, spec.cout, spec.cin, spec.cinPad)
				} else {
					raw16 = packMatrixF16(fs, spec.rows, spec.cols, spec.rowsPad, spec.colsPad)
				}
				off := alignUp(uint64(len(wtData)), alignBytes)
				if off > uint64(len(wtData)) {
					wtData = append(wtData, make([]byte, int(off)-len(wtData))...)
				}
				wtData = append(wtData, raw16...)
				wtF16Locs[init.Name] = tensorLoc{offset: off, size: uint64(len(raw16)), root: init.Name, isWt: true}
			}
			if wantF32 {
				addWeight(init.Name, encodeF32(fs))
			}
		case onnx.DTypeInt64:
			is, err := init.AsInt64()
			if err != nil {
				return nil, err
			}
			addWeight(init.Name, encodeI64(is))
		case onnx.DTypeBool:
			if len(init.RawData) > 0 {
				addWeight(init.Name, encodeBoolU32(init.RawData))
			} else {
				is, err := init.AsInt64()
				if err != nil {
					return nil, err
				}
				u := make([]byte, len(is)*4)
				for i, v := range is {
					if v != 0 {
						binary.LittleEndian.PutUint32(u[i*4:i*4+4], 1)
					}
				}
				addWeight(init.Name, u)
			}
		default:
			addWeight(init.Name, init.RawData)
		}
	}

	// Precompute scaleEff and biasEff for any remaining unfolded BatchNormalization nodes.
	bnScaleLoc := make(map[string]tensorLoc)
	bnBiasLoc := make(map[string]tensorLoc)
	for _, n := range g.Nodes {
		if n.OpType != "BatchNormalization" {
			continue
		}
		scale, err := si.Constants[n.Inputs[1]].AsFloat32()
		if err != nil {
			return nil, err
		}
		bias, err := si.Constants[n.Inputs[2]].AsFloat32()
		if err != nil {
			return nil, err
		}
		mean, err := si.Constants[n.Inputs[3]].AsFloat32()
		if err != nil {
			return nil, err
		}
		variance, err := si.Constants[n.Inputs[4]].AsFloat32()
		if err != nil {
			return nil, err
		}
		eps := float64(n.AttrFloat("epsilon", 1e-5))
		sEff := make([]float32, len(scale))
		bEff := make([]float32, len(scale))
		for c := range scale {
			f := float64(scale[c]) / math.Sqrt(float64(variance[c])+eps)
			sEff[c] = float32(f)
			bEff[c] = float32(float64(bias[c]) - float64(mean[c])*f)
		}
		bnScaleLoc[n.Outputs[0]] = addWeight("", encodeF32(sEff))
		bnBiasLoc[n.Outputs[0]] = addWeight("", encodeF32(bEff))
	}

	if len(wtData) == 0 {
		wtData = make([]byte, alignBytes)
	}
	s.WeightBytes = alignUp(uint64(len(wtData)), alignBytes)

	// 2. Plan tensor aliases and lifetimes for activation arena.
	aliases := make(map[string]aliasInfo, len(g.Nodes))
	resolveRoot := func(name string) (string, uint64) {
		rel := uint64(0)
		cur := name
		for {
			a, ok := aliases[cur]
			if !ok {
				return cur, rel
			}
			rel += a.relOff
			cur = a.root
		}
	}

	entries := make(map[string]*allocEntry, len(g.Inputs)+len(g.Nodes))
	touchUse := func(name string, step int) {
		if _, isW := wtLocs[name]; isW {
			return
		}
		root, _ := resolveRoot(name)
		if _, isW := wtLocs[root]; isW {
			return
		}
		if e, ok := entries[root]; ok {
			if step > e.lastUse {
				e.lastUse = step
			}
		}
	}
	ensureAlloc := func(name string, size uint64, step int) {
		if size == 0 {
			size = 4
		}
		entries[name] = &allocEntry{
			name:     name,
			size:     alignUp(size, alignBytes),
			firstUse: step,
			lastUse:  step,
		}
	}

	for _, inp := range g.Inputs {
		vi := si.Values[inp.Name]
		sz := uint64(numElems(vi.Shape) * dtypeBytes(vi.DataType))
		ensureAlloc(inp.Name, sz, 0)
	}

	maxScratch := uint64(0)
	tensorF16 := planTensorF16(g, si, useCoopF16, len(wtFP8Locs) == 0)
	for step, n := range g.Nodes {
		stepIdx := step + 1
		for _, inp := range n.Inputs {
			if inp != "" {
				touchUse(inp, stepIdx)
			}
		}
		outName := n.Outputs[0]
		outVI := si.Values[outName]
		outSize := uint64(numElems(outVI.Shape) * tensorElemBytes(tensorF16, outName, outVI.DataType))

		// Check zero-cost alias ops.
		if n.OpType == "Identity" || n.OpType == "Reshape" {
			root, rel := resolveRoot(n.Inputs[0])
			aliases[outName] = aliasInfo{root: root, relOff: rel}
			touchUse(root, stepIdx)
			continue
		}
		if n.OpType == "Cast" {
			inVI := si.Values[n.Inputs[0]]
			if inVI.DataType == outVI.DataType {
				root, rel := resolveRoot(n.Inputs[0])
				aliases[outName] = aliasInfo{root: root, relOff: rel}
				touchUse(root, stepIdx)
				continue
			}
			return nil, fmt.Errorf("unsupported Cast %s -> %s in node %q", inVI.DataType, outVI.DataType, n.Name)
		}
		if n.OpType == "Slice" {
			inVI := si.Values[n.Inputs[0]]
			starts, _ := si.Constants[n.Inputs[1]].AsInt64()
			ends, _ := si.Constants[n.Inputs[2]].AsInt64()
			var axes []int64
			if len(n.Inputs) > 3 && n.Inputs[3] != "" {
				axes, _ = si.Constants[n.Inputs[3]].AsInt64()
			} else {
				axes = make([]int64, len(starts))
				for i := range axes {
					axes[i] = int64(i)
				}
			}
			steps := make([]int64, len(starts))
			for i := range steps {
				steps[i] = 1
			}
			if len(n.Inputs) > 4 && n.Inputs[4] != "" {
				steps, _ = si.Constants[n.Inputs[4]].AsInt64()
			}
			// Check full-range no-op slice or NCHW axis=1 slice (contiguous).
			if slices.Equal(inVI.Shape, outVI.Shape) && steps[0] == 1 {
				root, rel := resolveRoot(n.Inputs[0])
				aliases[outName] = aliasInfo{root: root, relOff: rel}
				touchUse(root, stepIdx)
				continue
			}
			if len(axes) == 1 && len(inVI.Shape) == 4 && inVI.Shape[0] == 1 && (axes[0] == 1 || axes[0] == -3) && steps[0] == 1 {
				dim := inVI.Shape[1]
				st := starts[0]
				if st < 0 {
					st += dim
				}
				if st < 0 {
					st = 0
				}
				_ = ends
				byteOff := uint64(st*inVI.Shape[2]*inVI.Shape[3]) * uint64(dtypeBytes(inVI.DataType))
				root, rel := resolveRoot(n.Inputs[0])
				aliases[outName] = aliasInfo{root: root, relOff: rel + byteOff}
				touchUse(root, stepIdx)
				continue
			}
			if len(axes) == 1 && len(inVI.Shape) == 4 && inVI.Shape[0] > 1 && (axes[0] == 1 || axes[0] == -3) && steps[0] == 1 {
				ensureAlloc(outName, outSize, stepIdx)
				continue
			}
			return nil, fmt.Errorf("unsupported Slice %v -> %v axes=%v in node %q", inVI.Shape, outVI.Shape, axes, n.Name)
		}

		if n.OpType == "Conv" {
			xVI := si.Values[n.Inputs[0]]
			wVI := si.Values[n.Inputs[1]]
			group := n.AttrInt("group", 1)
			kH, kW := wVI.Shape[2], wVI.Shape[3]
			cin := int(xVI.Shape[1])
			bSize := max(1, int(xVI.Shape[0]))
			oHW := int(outVI.Shape[2] * outVI.Shape[3])
			if meanName, ok := fusedMeanOut[outName]; ok {
				if mVI, okM := si.Values[meanName]; okM {
					ensureAlloc(meanName, uint64(numElems(mVI.Shape)*tensorElemBytes(tensorF16, meanName, mVI.DataType)), stepIdx)
				}
			}
			if group == 1 {
				if kH == 1 && kW == 1 {
					if useCoopF16 && oHW > 1 {
						cout := int(wVI.Shape[0])
						if skName, ok := fusedInScale[outName]; ok {
							touchUse(skName, stepIdx)
						}
						if _, ok8 := wtFP8Locs[n.Inputs[1]]; ok8 {
							kPad8 := alignUpInt(cin, 64)
							nPad16 := alignUpInt(oHW, 16)
							sc := alignUp(uint64(bSize*kPad8*nPad16), alignBytes) + alignUp(uint64(bSize*oHW*4), alignBytes)
							sk := chooseConv1x1SplitK(uint32(cout), uint32(oHW), uint32(kPad8))
							if sk > 1 {
								sc += alignUp(uint64(bSize)*uint64(sk)*uint64(cout)*uint64(oHW)*4, alignBytes)
							}
							if sc > maxScratch {
								maxScratch = sc
							}
						} else {
							kPad := alignUpInt(cin, 32)
							nPad := alignUpInt(oHW, 8)
							sc := alignUp(uint64(bSize*kPad*nPad*2), alignBytes)
							sk := chooseConv1x1SplitK(uint32(cout), uint32(oHW), uint32(kPad))
							if sk > 1 {
								sc += alignUp(uint64(bSize)*uint64(sk)*uint64(cout)*uint64(oHW)*4, alignBytes)
							}
							if sc > maxScratch {
								maxScratch = sc
							}
						}
					}
				} else if kH == 3 && kW == 3 {
					cout := int(wVI.Shape[0])
					if useCoopF16 && oHW > 1 {
						if isWinogradF4x4Eligible(wino4Scope, n, xVI, wVI, outVI) {
							oH := int(outVI.Shape[2])
							oW := int(outVI.Shape[3])
							mElem := uint64(2)
							if winograd4UseFP32M(wino4Scope, oH, cin) {
								mElem = 4
							}
							_, tilesW, chunkRows := winograd4ChunkRows(bSize, cout, cin, oH, oW, int(mElem))
							ntPadTotal := alignUpInt(chunkRows*tilesW, 8) * bSize
							cinPad := alignUpInt(cin, 32)
							sc := alignUp(uint64(36)*uint64(cinPad)*uint64(ntPadTotal)*2, alignBytes) +
								alignUp(uint64(36)*uint64(cout)*uint64(ntPadTotal)*mElem, alignBytes)
							if sc > maxScratch {
								maxScratch = sc
							}
						} else if isWinogradF2x2Eligible(n, xVI, wVI, outVI) {
							oH := int(outVI.Shape[2])
							oW := int(outVI.Shape[3])
							_, tilesW, chunkRows := winogradChunkRows(bSize, cout, cin, oH, oW)
							ntPadTotal := alignUpInt(chunkRows*tilesW, 8) * bSize
							cinPad := alignUpInt(cin, 32)
							sc := alignUp(uint64(16)*uint64(cinPad)*uint64(ntPadTotal)*2, alignBytes) +
								alignUp(uint64(16)*uint64(cout)*uint64(ntPadTotal)*2, alignBytes)
							if sc > maxScratch {
								maxScratch = sc
							}
						} else if cout > 8 {
							_, splitK := chooseConv3x3Plan(uint32(cout), uint32(oHW), uint32(alignUpInt(cin, 32)))
							if splitK > 1 {
								sc := alignUp(uint64(splitK)*uint64(cout)*uint64(oHW)*4, alignBytes)
								if sc > maxScratch {
									maxScratch = sc
								}
							}
						}
					} else {
						sc := alignUp(uint64(cin*9*oHW*4), alignBytes)
						if sc > maxScratch {
							maxScratch = sc
						}
					}
				} else {
					return nil, fmt.Errorf("unsupported Conv kernel %dx%d group=%d", kH, kW, group)
				}
			}
		} else if useCoopF16 && n.OpType == "MatMul" {
			aVI := si.Values[n.Inputs[0]]
			bVI := si.Values[n.Inputs[1]]
			M := int(aVI.Shape[len(aVI.Shape)-2])
			K := int(aVI.Shape[len(aVI.Shape)-1])
			N := int(bVI.Shape[len(bVI.Shape)-1])
			batch := int(numElems(outVI.Shape)) / (M * N)
			kPad := alignUpInt(K, 32)
			nPad := alignUpInt(N, 8)
			batchA := batch
			if int(numElems(aVI.Shape)) <= M*K {
				batchA = 1
			}
			var sc uint64
			if _, ok8 := wtFP8Locs[n.Inputs[1]]; ok8 {
				kPad8 := alignUpInt(K, 64)
				sc = alignUp(uint64(batchA*M*kPad8), alignBytes) + alignUp(uint64(batchA*M*4), alignBytes)
			} else {
				sc = alignUp(uint64(batchA*M*kPad*2), alignBytes)
				if _, ok := wtF16Locs[n.Inputs[1]]; !ok {
					batchB := batch
					if int(numElems(bVI.Shape)) <= K*N {
						batchB = 1
					}
					sc += alignUp(uint64(batchB*kPad*nPad*2), alignBytes)
				}
			}
			if sc > maxScratch {
				maxScratch = sc
			}
		}

		// Ensure graph outputs remain live until end of graph.
		ensureAlloc(outName, outSize, stepIdx)
	}
	endStep := len(g.Nodes) + 1
	for _, out := range g.Outputs {
		touchUse(out.Name, endStep)
	}
	planConcatZeroCopy(g, si, wtLocs, tensorF16, entries, aliases)

	// Greedy interval packing into activation arena.
	list := make([]*allocEntry, 0, len(entries))
	for _, e := range entries {
		list = append(list, e)
	}
	slices.SortFunc(list, func(a, b *allocEntry) int {
		if a.firstUse != b.firstUse {
			return a.firstUse - b.firstUse
		}
		if a.lastUse != b.lastUse {
			return b.lastUse - a.lastUse
		}
		return int(int64(b.size) - int64(a.size))
	})

	type interval struct {
		start, end uint64
		lastUse    int
	}
	var active []interval
	totalAct := uint64(0)
	for _, e := range list {
		// Reclaim expired intervals.
		kept := active[:0]
		for _, iv := range active {
			if iv.lastUse >= e.firstUse {
				kept = append(kept, iv)
			}
		}
		active = kept
		slices.SortFunc(active, func(a, b interval) int {
			if a.start < b.start {
				return -1
			}
			if a.start > b.start {
				return 1
			}
			return 0
		})
		pos := uint64(0)
		for _, iv := range active {
			if pos+e.size <= iv.start {
				break
			}
			if iv.end > pos {
				pos = iv.end
			}
		}
		e.offset = pos
		active = append(active, interval{start: pos, end: pos + e.size, lastUse: e.lastUse})
		if pos+e.size > totalAct {
			totalAct = pos + e.size
		}
	}
	if totalAct == 0 {
		totalAct = alignBytes
	}
	s.ActBytes = alignUp(totalAct, alignBytes)
	s.ScratchBytes = maxScratch

	// 3. Allocate GPU buffers and upload weights.
	var errAlloc error
	s.weightBuf, errAlloc = ctx.CreateBuffer(s.WeightBytes, vk.BufUsageTransferDst|vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if errAlloc != nil {
		s.Close()
		return nil, fmt.Errorf("create weightBuf: %w", errAlloc)
	}

	s.pool, errAlloc = ctx.CreateCommandPool()
	if errAlloc != nil {
		s.Close()
		return nil, errAlloc
	}

	// Upload weights via temporary staging buffer.
	{
		wtStage, err := ctx.CreateBuffer(s.WeightBytes, vk.BufUsageTransferSrc, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			s.Close()
			return nil, fmt.Errorf("create weight staging: %w", err)
		}
		defer ctx.DestroyBuffer(wtStage)
		ptr, err := ctx.MapBuffer(wtStage)
		if err != nil {
			s.Close()
			return nil, err
		}
		copy(unsafe.Slice((*byte)(ptr), len(wtData)), wtData)
		upCB, err := ctx.AllocCommandBuffer(s.pool)
		if err != nil {
			s.Close()
			return nil, err
		}
		if err := ctx.BeginCmd(upCB, vk.CmdUsageOneTime); err != nil {
			s.Close()
			return nil, err
		}
		ctx.CmdCopyBuffer(upCB, wtStage, 0, s.weightBuf, 0, uint64(len(wtData)))
		ctx.CmdBarrierAll(upCB)
		if err := ctx.EndCmd(upCB); err != nil {
			s.Close()
			return nil, err
		}
		if err := ctx.SubmitAndWait(0, upCB); err != nil {
			s.Close()
			return nil, fmt.Errorf("upload weights: %w", err)
		}
	}

	// Create persistent per-session execution resources (act/scratch/staging/pool/cb).
	s.ownsWeights = true
	s.plan = &sessionPlan{
		g:             g,
		si:            si,
		wtLocs:        wtLocs,
		wtF16Locs:     wtF16Locs,
		wtFP8Locs:     wtFP8Locs,
		wtFP8ScaleLoc: wtFP8ScaleLoc,
		fusedInScale:  fusedInScale,
		fusedMeanOut:  fusedMeanOut,
		bnScaleLoc:    bnScaleLoc,
		bnBiasLoc:     bnBiasLoc,
		tensorF16:     tensorF16,
		entries:       entries,
		aliases:       aliases,
	}
	if err := s.initExecutionResources(queueIdx); err != nil {
		s.Close()
		return nil, err
	}
	return s, nil
}

// QueueIdx returns the Vulkan hardware queue index bound to this session.
func (s *Session) QueueIdx() uint32 {
	if s == nil {
		return 0
	}
	return s.queueIdx
}

func (s *Session) initExecutionResources(queueIdx uint32) error {
	ctx := s.ctx
	pl := s.plan
	g, si := pl.g, pl.si
	s.queueIdx = queueIdx
	s.inputs = make(map[string]ioBinding, len(g.Inputs))
	s.outputs = make(map[string]ioBinding, len(g.Outputs))
	s.outOrder = s.outOrder[:0]

	var err error
	s.actBuf, err = ctx.CreateBuffer(s.ActBytes, vk.BufUsageTransferSrc|vk.BufUsageTransferDst|vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		return fmt.Errorf("create actBuf: %w", err)
	}
	if s.ScratchBytes > 0 {
		s.scratchBuf, err = ctx.CreateBuffer(s.ScratchBytes, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
		if err != nil {
			return fmt.Errorf("create scratchBuf: %w", err)
		}
	}
	if s.pool == nil {
		s.pool, err = ctx.CreateCommandPool()
		if err != nil {
			return err
		}
	}

	inStageSize := uint64(0)
	for _, inp := range g.Inputs {
		vi := si.Values[inp.Name]
		sz := uint64(numElems(vi.Shape) * dtypeBytes(vi.DataType))
		off := alignUp(inStageSize, alignBytes)
		root, rel := pl.resolveRoot(inp.Name)
		s.inputs[inp.Name] = ioBinding{
			name:      inp.Name,
			dtype:     vi.DataType,
			shape:     slices.Clone(vi.Shape),
			byteSize:  sz,
			stageOff:  off,
			actBuf:    s.actBuf,
			actOffset: pl.entries[root].offset + rel,
		}
		inStageSize = off + sz
	}
	if inStageSize == 0 {
		inStageSize = alignBytes
	}
	s.stageInBuf, err = ctx.CreateBuffer(alignUp(inStageSize, alignBytes), vk.BufUsageTransferSrc, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		return err
	}
	s.stageInPtr, err = ctx.MapBuffer(s.stageInBuf)
	if err != nil {
		return err
	}

	outStageSize := uint64(0)
	for _, out := range g.Outputs {
		vi := si.Values[out.Name]
		sz := uint64(numElems(vi.Shape) * dtypeBytes(vi.DataType))
		off := alignUp(outStageSize, alignBytes)
		root, rel := pl.resolveRoot(out.Name)
		actB, actOff := s.actBuf, uint64(0)
		if wl, isW := pl.wtLocs[root]; isW {
			actB = s.weightBuf
			actOff = wl.offset + rel
		} else {
			actOff = pl.entries[root].offset + rel
		}
		s.outputs[out.Name] = ioBinding{
			name:      out.Name,
			dtype:     vi.DataType,
			shape:     slices.Clone(vi.Shape),
			byteSize:  sz,
			stageOff:  off,
			actBuf:    actB,
			actOffset: actOff,
		}
		s.outOrder = append(s.outOrder, out.Name)
		outStageSize = off + sz
	}
	if outStageSize == 0 {
		outStageSize = alignBytes
	}
	pl.inStageSz = inStageSize
	pl.outStageSz = outStageSize
	pl.outOrder = slices.Clone(s.outOrder)

	s.stageOutBuf, err = allocHostCachedStage(ctx, alignUp(outStageSize, alignBytes))
	if err != nil {
		return err
	}
	s.stageOutPtr, err = ctx.MapBuffer(s.stageOutBuf)
	if err != nil {
		return err
	}

	locOf := func(name string) tensorLoc {
		if wl, ok := pl.wtLocs[name]; ok {
			return tensorLoc{buf: s.weightBuf, offset: wl.offset, bda: s.weightBuf.BDA + wl.offset, size: wl.size, isWt: true}
		}
		root, rel := pl.resolveRoot(name)
		if wl, ok := pl.wtLocs[root]; ok {
			return tensorLoc{buf: s.weightBuf, offset: wl.offset + rel, bda: s.weightBuf.BDA + wl.offset + rel, size: wl.size - rel, isWt: true}
		}
		e := pl.entries[root]
		return tensorLoc{buf: s.actBuf, offset: e.offset + rel, bda: s.actBuf.BDA + e.offset + rel, size: e.size - rel}
	}

	s.cb, err = ctx.AllocCommandBuffer(s.pool)
	if err != nil {
		return err
	}
	if err := ctx.BeginCmd(s.cb, vk.CmdUsageSimultaneous); err != nil {
		return err
	}
	for _, inp := range g.Inputs {
		b := s.inputs[inp.Name]
		ctx.CmdCopyBuffer(s.cb, s.stageInBuf, b.stageOff, b.actBuf, b.actOffset, b.byteSize)
	}
	ctx.CmdBarrierAll(s.cb)

	s.recordBody = func(cb *vk.CommandBuffer, prof *GPUProfiler) error {
		return s.recordNodes(cb, prof, g, si, locOf, pl.wtF16Locs, pl.bnScaleLoc, pl.bnBiasLoc)
	}
	if err := s.recordBody(s.cb, nil); err != nil {
		return err
	}

	ctx.CmdBarrierAll(s.cb)
	for _, outName := range s.outOrder {
		b := s.outputs[outName]
		ctx.CmdCopyBuffer(s.cb, b.actBuf, b.actOffset, s.stageOutBuf, b.stageOff, b.byteSize)
	}
	ctx.CmdBarrierAll(s.cb)
	if err := ctx.EndCmd(s.cb); err != nil {
		return err
	}
	return nil
}

func allocHostCachedStage(ctx *vk.Context, size uint64) (*vk.Buffer, error) {
	// Prefer SysRAM HOST_CACHED memory so CPU readbacks run at DDR speed instead of uncached WC BAR.
	buf, err := ctx.CreateBuffer(size, vk.BufUsageTransferDst,
		vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, vk.MemPropDeviceLocal)
	if err == nil {
		return buf, nil
	}
	buf, err = ctx.CreateBuffer(size, vk.BufUsageTransferDst,
		vk.MemPropHostVisible|vk.MemPropHostCoherent|vk.MemPropHostCached, 0)
	if err == nil {
		return buf, nil
	}
	return ctx.CreateBuffer(size, vk.BufUsageTransferDst,
		vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
}

// Clone creates an independent execution session sharing the parent's read-only weights,
// compiled pipelines, and graph plan, bound to queueIdx.
func (s *Session) Clone(queueIdx uint32) (*Session, error) {
	cl := &Session{
		ctx:           s.ctx,
		pipes:         s.pipes,
		plan:          s.plan,
		ownsWeights:   false,
		weightBuf:     s.weightBuf,
		WeightBytes:   s.WeightBytes,
		ActBytes:      s.ActBytes,
		ScratchBytes:  s.ScratchBytes,
		NodeCount:     s.NodeCount,
		BatchSize:     s.BatchSize,
		PrecisionMode: s.PrecisionMode,
		useFP8Tr:      s.useFP8Tr,
		wino4Scope:    s.wino4Scope,
	}
	if err := cl.initExecutionResources(queueIdx); err != nil {
		cl.Close()
		return nil, err
	}
	if len(s.topKOutNames) > 0 {
		if err := cl.EnableTopK5(s.topKOutNames); err != nil {
			cl.Close()
			return nil, err
		}
	}
	if s.detCompactMaxPeaks > 0 {
		if err := cl.EnableDetectorCompact(s.detCompactMaxPeaks); err != nil {
			cl.Close()
			return nil, err
		}
	}
	return cl, nil
}

func pad4DAndStrides(in, out []int64) (d [4]uint32, s [4]uint32) {
	for i := 0; i < 4; i++ {
		d[i] = 1
		s[i] = 0
	}
	outOff := 4 - len(out)
	for i := range out {
		d[outOff+i] = uint32(out[i])
	}
	inStrides := make([]uint32, len(in))
	if len(in) > 0 {
		st := uint32(1)
		for i := len(in) - 1; i >= 0; i-- {
			inStrides[i] = st
			st *= uint32(in[i])
		}
	}
	inOff := 4 - len(in)
	for i := range in {
		if in[i] == out[len(out)-len(in)+i] && in[i] > 1 {
			s[inOff+i] = inStrides[i]
		}
	}
	return d, s
}

func (s *Session) recordNodes(
	cb *vk.CommandBuffer,
	prof *GPUProfiler,
	g *onnx.Graph,
	si *onnx.ShapeInfo,
	locOf func(string) tensorLoc,
	wtF16Locs map[string]tensorLoc,
	bnScaleLoc, bnBiasLoc map[string]tensorLoc,
) error {
	ctx := s.ctx
	p := s.pipes
	useCoop := (s.PrecisionMode == PrecisionFP16Coop || s.PrecisionMode == PrecisionFP8Coop) && p.hasCoopF16
	tensorF16 := s.plan.tensorF16
	bt := newBarrierTracker()

	type castCacheEntry struct {
		valid      bool
		isFP8      bool
		srcName    string
		srcRange   memRange
		rows, cols uint32
		rowsPad    uint32
		colsPad    uint32
		batch      uint32
		scrRange   memRange
		scrScaleR  memRange
		scaleAddr  uint64
	}
	var castCache castCacheEntry

	beforeDispatch := func(reads, writes []memRange) {
		bt.BeforeDispatch(ctx, cb, reads, writes)
		if castCache.valid {
			for _, w := range writes {
				if w.overlaps(castCache.scrRange) || (castCache.isFP8 && w.overlaps(castCache.scrScaleR)) || w.overlaps(castCache.srcRange) {
					castCache.valid = false
					break
				}
			}
		}
	}

	emitReduceSplitK := func(partAddr, biasBDA, outBDA, resBDA uint64, M, N, sk, hasBias, actMode uint32, outF16 bool, reads, writes []memRange) {
		rpc := spirv.ReduceSplitKPC{
			AddrPartial: partAddr, AddrBias: biasBDA, AddrY: outBDA,
			Cout: M, OHW: N, SplitK: sk, HasBias: hasBias, ActMode: actMode,
			AddrRes: resBDA,
		}
		outElem := uint64(4)
		if outF16 {
			outElem = 2
		}
		if prof != nil {
			partBytes := uint64(sk) * uint64(M) * uint64(N) * 4
			resBytes := uint64(0)
			if resBDA != 0 {
				resBytes = uint64(M*N) * outElem
			}
			prof.SetDetail(fmt.Sprintf("reduce_sk%d[M=%d,N=%d]", sk, M, N), 0, partBytes+uint64(M*N)*outElem+resBytes)
		}
		beforeDispatch(reads, writes)
		if outF16 {
			ctx.CmdBindDispatch(cb, p.reduceSplitKV4F16, unsafe.Pointer(&rpc), uint32(unsafe.Sizeof(rpc)), (M*(N/4)+255)/256, 1, 1)
		} else if N%4 == 0 && partAddr%16 == 0 && outBDA%16 == 0 && (resBDA == 0 || resBDA%16 == 0) {
			ctx.CmdBindDispatch(cb, p.reduceSplitKV4, unsafe.Pointer(&rpc), uint32(unsafe.Sizeof(rpc)), (M*(N/4)+255)/256, 1, 1)
		} else {
			ctx.CmdBindDispatch(cb, p.reduceSplitK, unsafe.Pointer(&rpc), uint32(unsafe.Sizeof(rpc)), (M*N+255)/256, 1, 1)
		}
	}

	batchStrideBytes := func(name string, defaultBytes uint64) uint64 {
		if a, ok := s.plan.aliases[name]; ok && a.batchStride > 0 {
			return a.batchStride
		}
		return defaultBytes
	}

	tRange := func(name string) memRange {
		if name == "" {
			return memRange{}
		}
		loc := locOf(name)
		if loc.isWt {
			return memRange{}
		}
		if vi, ok := si.Values[name]; ok {
			sz := uint64(numElems(vi.Shape) * tensorElemBytes(tensorF16, name, vi.DataType))
			if sz == 0 {
				sz = 4
			}
			if a, okA := s.plan.aliases[name]; okA && a.batchStride > 0 && len(vi.Shape) >= 1 && vi.Shape[0] > 1 {
				B := uint64(vi.Shape[0])
				perB := sz / B
				sz = (B-1)*a.batchStride + perB
			}
			return rangeFor(loc.buf, loc.offset, sz, false)
		}
		return rangeFor(loc.buf, loc.offset, loc.size, false)
	}

	isChanMul := isChanMulShape

	emitCoopF16 := func(addrA, addrB, addrBias, addrC, addrRes uint64, M, N, kPad, nPad, strideA16, strideB16, strideC, batch, biasMode, actMode uint32, outF16 bool, reads, writes []memRange) {
		beforeDispatch(reads, writes)
		if !outF16 && M == 1 && batch == 1 && biasMode <= 1 && addrRes == 0 {
			rpc := spirv.RowGEMVF16PC{
				AddrA: addrA, AddrB: addrB, AddrBias: addrBias, AddrC: addrC,
				N: N, KPad: kPad, NPad: nPad, HasBias: biasMode, ActMode: actMode,
			}
			ctx.CmdBindDispatch(cb, p.rowGemvF16, unsafe.Pointer(&rpc), uint32(unsafe.Sizeof(rpc)), (N+255)/256, 1, 1)
			return
		}
		pc := spirv.CoopGEMMF16PC{
			AddrA: addrA, AddrB: addrB, AddrBias: addrBias, AddrC: addrC,
			M: M, N: N, KPad: kPad, NPad: nPad,
			StrideA: strideA16, StrideB: strideB16, StrideC: strideC,
			BiasMode: biasMode, ActMode: actMode, AddrRes: addrRes,
		}
		pipe64, pipe128, pipe128x64, pipe64x128 := p.gemmCoopF16_64, p.gemmCoopF16_128, p.gemmCoopF16_128x64, p.gemmCoopF16_64x128
		if outF16 {
			pipe64, pipe128, pipe128x64, pipe64x128 = p.gemmCoopF16_64_F16Epi, p.gemmCoopF16_128_F16Epi, p.gemmCoopF16_128x64_F16Epi, p.gemmCoopF16_64x128_F16Epi
		}
		if M >= 128 && N >= 128 && M%128 != 0 && M%64 == 0 && N%128 == 0 && ((N+127)/128)*((M+63)/64)*batch >= 64 {
			ctx.CmdBindDispatch(cb, pipe64x128, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+127)/128, (M+63)/64, batch)
		} else if M >= 128 && N >= 64 && N%128 != 0 && N%64 == 0 && ((N+63)/64)*((M+127)/128)*batch >= 64 {
			ctx.CmdBindDispatch(cb, pipe128x64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+63)/64, (M+127)/128, batch)
		} else if M >= 128 && N >= 128 && ((N+127)/128)*((M+127)/128)*batch >= 64 {
			if outF16 && kPad <= 256 {
				ctx.CmdBindDispatch(cb, pipe128x64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+63)/64, (M+127)/128, batch)
			} else {
				ctx.CmdBindDispatch(cb, pipe128, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+127)/128, (M+127)/128, batch)
			}
		} else if M >= 64 && N >= 128 && ((N+127)/128)*((M+63)/64)*batch >= 64 {
			ctx.CmdBindDispatch(cb, pipe64x128, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+127)/128, (M+63)/64, batch)
		} else {
			ctx.CmdBindDispatch(cb, pipe64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+63)/64, (M+63)/64, batch)
		}
	}

	emitFP32GEMM := func(addrA, addrB, addrBias, addrC, addrRes uint64, M, N, K, strideA, strideB, strideC, batch, biasMode, actMode uint32, reads, writes []memRange) {
		beforeDispatch(reads, writes)
		pc := spirv.BatchedGEMMPC{
			AddrA: addrA, AddrB: addrB, AddrBias: addrBias, AddrC: addrC,
			M: M, N: N, K: K,
			StrideA: strideA, StrideB: strideB, StrideC: strideC,
			BiasMode: biasMode, ActMode: actMode, AddrRes: addrRes,
		}
		ctx.CmdBindDispatch(cb, p.gemm, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+15)/16, (M+15)/16, batch)
	}

	for _, n := range g.Nodes {
		outName := n.Outputs[0]
		outVI := si.Values[outName]
		outL := locOf(outName)
		outN := uint32(numElems(outVI.Shape))
		outR := tRange(outName)
		actMode := uint32(n.AttrInt(attrFusedAct, 0))

		switch n.OpType {
		case "Identity", "Reshape", "Cast":
			// Zero-cost alias; no GPU work needed.
			continue

		case "Slice":
			if _, isAlias := s.plan.aliases[outName]; isAlias {
				continue
			}
			inVI := si.Values[n.Inputs[0]]
			inL := locOf(n.Inputs[0])
			starts, _ := si.Constants[n.Inputs[1]].AsInt64()
			dim := inVI.Shape[1]
			st := starts[0]
			if st < 0 {
				st += dim
			}
			if st < 0 {
				st = 0
			}
			elemB := uint64(tensorElemBytes(tensorF16, n.Inputs[0], inVI.DataType))
			B := uint64(inVI.Shape[0])
			hw := uint64(inVI.Shape[2] * inVI.Shape[3])
			inBatchBytes := uint64(dim) * hw * elemB
			outBatchBytes := uint64(outVI.Shape[1]) * hw * elemB
			stOff := uint64(st) * hw * elemB
			for bi := uint64(0); bi < B; bi++ {
				srcOff := inL.offset + bi*inBatchBytes + stOff
				srcBDA := inL.bda + bi*inBatchBytes + stOff
				dstOff := outL.offset + bi*outBatchBytes
				dstBDA := outL.bda + bi*outBatchBytes
				if outBatchBytes%4 == 0 {
					cnt := uint32(outBatchBytes / 4)
					cpc := spirv.FastCopyPC{AddrSrc: srcBDA, AddrDst: dstBDA, CountU32: cnt}
					beforeDispatch([]memRange{rangeFor(inL.buf, srcOff, outBatchBytes, inL.isWt)}, []memRange{rangeFor(outL.buf, dstOff, outBatchBytes, false)})
					if outBatchBytes%16 == 0 && srcBDA%16 == 0 && dstBDA%16 == 0 {
						ctx.CmdBindDispatch(cb, p.fastCopyV4, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), (cnt/4+255)/256, 1, 1)
					} else {
						ctx.CmdBindDispatch(cb, p.fastCopy, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), (cnt+255)/256, 1, 1)
					}
				} else {
					ctx.CmdBarrierAll(cb)
					bt.Reset()
					castCache.valid = false
					ctx.CmdCopyBuffer(cb, inL.buf, srcOff, outL.buf, dstOff, outBatchBytes)
					ctx.CmdBarrierAll(cb)
					bt.Reset()
					castCache.valid = false
				}
			}
			continue

		case "Add", "Sub", "Mul", "Div", "Less":
			aVI := si.Values[n.Inputs[0]]
			bVI := si.Values[n.Inputs[1]]
			aL := locOf(n.Inputs[0])
			bL := locOf(n.Inputs[1])
			reads := []memRange{tRange(n.Inputs[0]), tRange(n.Inputs[1])}
			writes := []memRange{outR}

			if n.OpType == "Mul" {
				if c, hw, swap, ok := isChanMul(aVI.Shape, bVI.Shape); ok {
					xName, sName := n.Inputs[0], n.Inputs[1]
					xAddr, sAddr := aL.bda, bL.bda
					B := uint32(aVI.Shape[0])
					if swap {
						xName, sName = n.Inputs[1], n.Inputs[0]
						xAddr, sAddr = bL.bda, aL.bda
						B = uint32(bVI.Shape[0])
					}
					if B < 1 {
						B = 1
					}
					useF16 := tensorF16[xName] && tensorF16[outName]
					elemB := uint64(4)
					if useF16 {
						elemB = 2
					}
					xStrideB := batchStrideBytes(xName, uint64(c*hw)*elemB)
					yStrideB := batchStrideBytes(outName, uint64(c*hw)*elemB)
					sStrideB := uint64(c) * uint64(tensorElemBytes(tensorF16, sName, si.Values[sName].DataType))
					if prof != nil {
						bytes := uint64(B) * (uint64(c*hw)*2*elemB + uint64(c)*4)
						prof.SetDetail(fmt.Sprintf("chan_mul[C=%d,HW=%d]", c, hw), 0, bytes)
					}
					beforeDispatch(reads, writes)
					for bi := uint64(0); bi < uint64(B); bi++ {
						xa := xAddr + bi*xStrideB
						sa := sAddr + bi*sStrideB
						ya := outL.bda + bi*yStrideB
						pc := spirv.ChannelMulPC{
							AddrX: xa, AddrScale: sa, AddrY: ya, C: c, HW: hw,
						}
						if useF16 && hw%8 == 0 && xa%16 == 0 && ya%16 == 0 {
							ctx.CmdBindDispatch(cb, p.chanMulV4F16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (hw/8+255)/256, c, 1)
						} else if hw%4 == 0 && xa%16 == 0 && ya%16 == 0 {
							ctx.CmdBindDispatch(cb, p.chanMulV4, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (hw/4+255)/256, c, 1)
						} else {
							ctx.CmdBindDispatch(cb, p.chanMul, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (hw+255)/256, c, 1)
						}
					}
					continue
				}
			}

			if n.OpType != "Less" && slices.Equal(aVI.Shape, bVI.Shape) {
				pc := spirv.ContigBinPC{
					AddrA: aL.bda, AddrB: bL.bda, AddrOut: outL.bda, N: outN,
				}
				var pipe *vk.ComputePipeline
				gx := (outN + 255) / 256
				vecOK := outN%4 == 0 && aL.bda%16 == 0 && bL.bda%16 == 0 && outL.bda%16 == 0
				switch n.OpType {
				case "Add":
					if vecOK {
						pipe = p.addFastV4
						gx = (outN/4 + 255) / 256
					} else {
						pipe = p.addFast
					}
				case "Sub":
					pipe = p.subFast
				case "Mul":
					if vecOK {
						pipe = p.mulFastV4
						gx = (outN/4 + 255) / 256
					} else {
						pipe = p.mulFast
					}
				case "Div":
					pipe = p.divFast
				}
				if prof != nil {
					bytes := uint64(outN) * 12
					prof.SetDetail(fmt.Sprintf("%s[N=%d]", n.OpType, outN), 0, bytes)
				}
				beforeDispatch(reads, writes)
				ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), gx, 1, 1)
				continue
			}

			if n.OpType == "Add" && outN%4 == 0 && outL.bda%16 == 0 && aL.bda%16 == 0 && bL.bda%16 == 0 {
				isInnerBcast := func(fullSh, smallSh []int64) bool {
					if len(smallSh) == 0 || len(smallSh) > len(fullSh) {
						return false
					}
					off := len(fullSh) - len(smallSh)
					for i, sd := range smallSh {
						if i == 0 && sd == 1 {
							continue
						}
						if sd != fullSh[off+i] {
							return false
						}
					}
					sm := numElems(smallSh)
					return sm > 0 && sm%4 == 0 && int64(outN)%sm == 0
				}
				// Also handle leading 1s: e.g. [1, 100, 512] into [8, 100, 512] (or [1, 1, 512]).
				isTrailingMatch := func(fullSh, smallSh []int64) (int64, bool) {
					if !isInnerBcast(fullSh, smallSh) {
						// Generalize leading ones.
						if len(smallSh) == 0 || len(smallSh) > len(fullSh) {
							return 0, false
						}
						off := len(fullSh) - len(smallSh)
						leadOnes := true
						for i, sd := range smallSh {
							if leadOnes && sd == 1 {
								continue
							}
							leadOnes = false
							if sd != fullSh[off+i] {
								return 0, false
							}
						}
						sm := numElems(smallSh)
						if sm > 0 && sm%4 == 0 && int64(outN)%sm == 0 && numElems(fullSh) == int64(outN) {
							return sm, true
						}
						return 0, false
					}
					return numElems(smallSh), numElems(fullSh) == int64(outN)
				}
				var fullAddr, smallAddr uint64
				var smallElems int64
				var okBcast bool
				if sm, ok := isTrailingMatch(aVI.Shape, bVI.Shape); ok {
					fullAddr, smallAddr, smallElems, okBcast = aL.bda, bL.bda, sm, true
				} else if sm, ok := isTrailingMatch(bVI.Shape, aVI.Shape); ok {
					fullAddr, smallAddr, smallElems, okBcast = bL.bda, aL.bda, sm, true
				}
				if okBcast {
					totalV4 := outN / 4
					innerV4 := uint32(smallElems / 4)
					bpc := spirv.BcastInnerAddV4PC{
						AddrA: fullAddr, AddrB: smallAddr, AddrOut: outL.bda,
						TotalV4: totalV4, InnerV4: innerV4,
					}
					if prof != nil {
						prof.SetDetail(fmt.Sprintf("add_bcast_v4[N=%d,inner=%d]", outN, smallElems), 0, uint64(outN)*8+uint64(smallElems)*4)
					}
					beforeDispatch(reads, writes)
					ctx.CmdBindDispatch(cb, p.addBcastInnerV4, unsafe.Pointer(&bpc), uint32(unsafe.Sizeof(bpc)), (totalV4+255)/256, 1, 1)
					continue
				}
			}

			d, sa := pad4DAndStrides(aVI.Shape, outVI.Shape)
			_, sb := pad4DAndStrides(bVI.Shape, outVI.Shape)
			pc := spirv.BroadcastBinPC{
				AddrA: aL.bda, AddrB: bL.bda, AddrOut: outL.bda,
				Total: outN, D: d, SA: sa, SB: sb,
			}
			var pipe *vk.ComputePipeline
			switch n.OpType {
			case "Add":
				pipe = p.add
			case "Sub":
				pipe = p.sub
			case "Mul":
				pipe = p.mul
			case "Div":
				pipe = p.div
			case "Less":
				pipe = p.less
			}
			if prof != nil {
				bytes := uint64(numElems(aVI.Shape)+numElems(bVI.Shape)+int64(outN)) * 4
				prof.SetDetail(fmt.Sprintf("%s[N=%d]", n.OpType, outN), 0, bytes)
			}
			beforeDispatch(reads, writes)
			ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (outN+255)/256, 1, 1)

		case "Where":
			cVI := si.Values[n.Inputs[0]]
			xVI := si.Values[n.Inputs[1]]
			yVI := si.Values[n.Inputs[2]]
			d, sc := pad4DAndStrides(cVI.Shape, outVI.Shape)
			_, sx := pad4DAndStrides(xVI.Shape, outVI.Shape)
			_, sy := pad4DAndStrides(yVI.Shape, outVI.Shape)
			pc := spirv.WherePC{
				AddrCond: locOf(n.Inputs[0]).bda,
				AddrX:    locOf(n.Inputs[1]).bda,
				AddrY:    locOf(n.Inputs[2]).bda,
				AddrOut:  outL.bda,
				Total:    outN, D: d, SC: sc, SX: sx, SY: sy,
			}
			if prof != nil {
				bytes := uint64(numElems(cVI.Shape)+numElems(xVI.Shape)+numElems(yVI.Shape)+int64(outN)) * 4
				prof.SetDetail(fmt.Sprintf("where[N=%d]", outN), 0, bytes)
			}
			beforeDispatch([]memRange{tRange(n.Inputs[0]), tRange(n.Inputs[1]), tRange(n.Inputs[2])}, []memRange{outR})
			ctx.CmdBindDispatch(cb, p.where, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (outN+255)/256, 1, 1)

		case "Sigmoid", "SiLU", "GELU", "Exp", "Erf":
			inL := locOf(n.Inputs[0])
			pc := spirv.UnaryPC{AddrIn: inL.bda, AddrOut: outL.bda, N: outN}
			var pipe *vk.ComputePipeline
			switch n.OpType {
			case "Sigmoid":
				pipe = p.sigmoid
			case "SiLU":
				pipe = p.silu
			case "GELU":
				pipe = p.gelu
			case "Exp":
				pipe = p.exp
			case "Erf":
				pipe = p.erf
			}
			if prof != nil {
				prof.SetDetail(fmt.Sprintf("%s[N=%d]", n.OpType, outN), 0, uint64(outN)*8)
			}
			beforeDispatch([]memRange{tRange(n.Inputs[0])}, []memRange{outR})
			ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (outN+255)/256, 1, 1)

		case "BatchNormalization":
			xVI := si.Values[n.Inputs[0]]
			B := uint64(max(1, int(xVI.Shape[0])))
			C := uint32(xVI.Shape[1])
			HW := uint32(xVI.Shape[2] * xVI.Shape[3])
			scL := bnScaleLoc[outName]
			biL := bnBiasLoc[outName]
			xAddr := locOf(n.Inputs[0]).bda
			inF16 := tensorF16[n.Inputs[0]]
			outF16 := tensorF16[outName]
			inB := uint64(4)
			if inF16 {
				inB = 2
			}
			outB := uint64(4)
			if outF16 {
				outB = 2
			}
			if prof != nil {
				bytes := B * (uint64(C*HW)*(inB+outB) + uint64(C)*8)
				prof.SetDetail(fmt.Sprintf("bn[C=%d,HW=%d]", C, HW), B*uint64(C*HW)*2, bytes)
			}
			xBatchStride := batchStrideBytes(n.Inputs[0], uint64(C*HW)*inB)
			yBatchStride := batchStrideBytes(outName, uint64(C*HW)*outB)
			beforeDispatch([]memRange{tRange(n.Inputs[0])}, []memRange{outR})
			for bi := uint64(0); bi < B; bi++ {
				xa := xAddr + bi*xBatchStride
				ya := outL.bda + bi*yBatchStride
				pc := spirv.ChannelAffinePC{
					AddrX:     xa,
					AddrScale: s.weightBuf.BDA + scL.offset,
					AddrBias:  s.weightBuf.BDA + biL.offset,
					AddrY:     ya,
					C:         C, HW: HW, ActMode: actMode,
				}
				if inF16 && outF16 && HW%8 == 0 && xa%16 == 0 && ya%16 == 0 {
					ctx.CmdBindDispatch(cb, p.chanAffineV4F16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (HW/8+255)/256, C, 1)
				} else if !inF16 && outF16 && HW%4 == 0 && xa%16 == 0 && ya%8 == 0 {
					ctx.CmdBindDispatch(cb, p.chanAffineV4Out16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (HW/4+255)/256, C, 1)
				} else if HW%4 == 0 && xa%16 == 0 && ya%16 == 0 {
					ctx.CmdBindDispatch(cb, p.chanAffineV4, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (HW/4+255)/256, C, 1)
				} else {
					ctx.CmdBindDispatch(cb, p.chanAffine, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (C*HW+255)/256, 1, 1)
				}
			}

		case "Concat":
			// All Concats in TextDetector are axis=1 over [B, C_i, H, W].
			if n.AttrInt("axis", 0) != 1 {
				return fmt.Errorf("unsupported Concat axis %d in %q", n.AttrInt("axis", 0), n.Name)
			}
			B := uint64(max(1, int(outVI.Shape[0])))
			outBatchSz := uint64(numElems(outVI.Shape)*tensorElemBytes(tensorF16, outName, outVI.DataType)) / B
			for bi := uint64(0); bi < B; bi++ {
				dstOff := outL.offset + bi*outBatchSz
				dstBDA := outL.bda + bi*outBatchSz
				for _, inp := range n.Inputs {
					inVI := si.Values[inp]
					inL := locOf(inp)
					sz := uint64(numElems(inVI.Shape)*tensorElemBytes(tensorF16, inp, inVI.DataType)) / B
					inBatchStride := batchStrideBytes(inp, sz)
					srcOff := inL.offset + bi*inBatchStride
					srcBDA := inL.bda + bi*inBatchStride
					if inL.buf == outL.buf && srcOff == dstOff {
						dstOff += sz
						dstBDA += sz
						continue
					}
					if sz%4 == 0 {
						cnt := uint32(sz / 4)
						if prof != nil {
							prof.SetDetail(fmt.Sprintf("concat[%dB]", sz), 0, sz*2)
						}
						cpc := spirv.FastCopyPC{
							AddrSrc: srcBDA, AddrDst: dstBDA, CountU32: cnt,
						}
						beforeDispatch([]memRange{rangeFor(inL.buf, srcOff, sz, inL.isWt)}, []memRange{rangeFor(outL.buf, dstOff, sz, false)})
						if sz%16 == 0 && srcBDA%16 == 0 && dstBDA%16 == 0 {
							ctx.CmdBindDispatch(cb, p.fastCopyV4, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), (cnt/4+255)/256, 1, 1)
						} else {
							ctx.CmdBindDispatch(cb, p.fastCopy, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), (cnt+255)/256, 1, 1)
						}
					} else {
						ctx.CmdBarrierAll(cb)
						bt.Reset()
						castCache.valid = false
						if prof != nil {
							prof.SetDetail(fmt.Sprintf("concat[%dB]", sz), 0, sz*2)
						}
						ctx.CmdCopyBuffer(cb, inL.buf, srcOff, outL.buf, dstOff, sz)
						ctx.CmdBarrierAll(cb)
						bt.Reset()
						castCache.valid = false
					}
					dstOff += sz
					dstBDA += sz
				}
			}

		case "Conv":
			xVI := si.Values[n.Inputs[0]]
			wVI := si.Values[n.Inputs[1]]
			xL := locOf(n.Inputs[0])
			xR := tRange(n.Inputs[0])
			hasBias := uint32(0)
			biasBDA := s.weightBuf.BDA
			var biasR memRange
			if len(n.Inputs) >= 3 && n.Inputs[2] != "" {
				hasBias = 1
				biasBDA = locOf(n.Inputs[2]).bda
				biasR = tRange(n.Inputs[2])
			}
			var resBDA uint64
			var resR memRange
			if n.AttrInt(attrFusedRes, 0) != 0 && len(n.Inputs) >= 4 && n.Inputs[3] != "" {
				resBDA = locOf(n.Inputs[3]).bda
				resR = tRange(n.Inputs[3])
			}
			inF16 := tensorF16[n.Inputs[0]]
			outF16 := tensorF16[outName]
			inElemB := uint64(4)
			if inF16 {
				inElemB = 2
			}
			outElemB := uint64(4)
			if outF16 {
				outElemB = 2
			}
			resReadBytes := func(elems uint64) uint64 {
				if resBDA != 0 {
					return elems * outElemB
				}
				return 0
			}
			group := n.AttrInt("group", 1)
			B := uint32(max(1, int(xVI.Shape[0])))
			cin := uint32(xVI.Shape[1])
			iH, iW := uint32(xVI.Shape[2]), uint32(xVI.Shape[3])
			cout := uint32(wVI.Shape[0])
			kH, kW := wVI.Shape[2], wVI.Shape[3]
			oH, oW := uint32(outVI.Shape[2]), uint32(outVI.Shape[3])
			strides := n.AttrInts("strides")
			sH := uint32(1)
			if len(strides) >= 1 {
				sH = uint32(strides[0])
			}
			pads := n.AttrInts("pads")
			pT := uint32(0)
			if len(pads) >= 1 {
				pT = uint32(pads[0])
			}

			if group == 1 && kH == 1 && kW == 1 {
				M, N, K := cout, oH*oW, cin
				yBatchBytes := batchStrideBytes(outName, uint64(M*N)*outElemB)
				resBatchBytes := uint64(M*N) * outElemB
				if resBDA != 0 {
					resBatchBytes = batchStrideBytes(n.Inputs[3], resBatchBytes)
				}
				if N == 1 {
					if w16, ok16 := wtF16Locs[n.Inputs[1]]; ok16 && useCoop && K%8 == 0 && xL.bda%16 == 0 {
						if prof != nil {
							flops := uint64(B) * 2 * uint64(M) * uint64(N) * uint64(K)
							bytes := uint64(B) * (2*uint64(M)*uint64(K) + 4*(uint64(K)*uint64(N)+uint64(M)*uint64(N)))
							prof.SetDetail(fmt.Sprintf("conv1x1_f16[M=%d,N=%d,K=%d]", M, N, K), flops, bytes)
						}
						beforeDispatch([]memRange{xR, biasR}, []memRange{outR})
						for bi := uint64(0); bi < uint64(B); bi++ {
							gpc := spirv.GEMVPC{
								AddrA: s.weightBuf.BDA + w16.offset, AddrX: xL.bda + bi*uint64(K)*4, AddrBias: biasBDA, AddrY: outL.bda + bi*yBatchBytes,
								M: M, K: K, HasBias: hasBias, ActMode: actMode,
							}
							if K <= 256 {
								ctx.CmdBindDispatch(cb, p.gemvV4W32F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), (M+3)/4, 1, 1)
							} else {
								ctx.CmdBindDispatch(cb, p.gemvV4F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), M, 1, 1)
							}
						}
					} else {
						wL := locOf(n.Inputs[1])
						if prof != nil {
							flops := uint64(B) * 2 * uint64(M) * uint64(N) * uint64(K)
							bytes := uint64(B) * 4 * (uint64(M)*uint64(K) + uint64(K)*uint64(N) + uint64(M)*uint64(N))
							prof.SetDetail(fmt.Sprintf("conv1x1[M=%d,N=%d,K=%d]", M, N, K), flops, bytes)
						}
						beforeDispatch([]memRange{xR, tRange(n.Inputs[1]), biasR}, []memRange{outR})
						for bi := uint64(0); bi < uint64(B); bi++ {
							gpc := spirv.GEMVPC{
								AddrA: wL.bda, AddrX: xL.bda + bi*uint64(K)*4, AddrBias: biasBDA, AddrY: outL.bda + bi*yBatchBytes,
								M: M, K: K, HasBias: hasBias, ActMode: actMode,
							}
							if K%4 == 0 && wL.bda%16 == 0 && xL.bda%16 == 0 {
								if K <= 256 {
									ctx.CmdBindDispatch(cb, p.gemvV4W32, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), M, 1, 1)
								} else {
									ctx.CmdBindDispatch(cb, p.gemvV4, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), M, 1, 1)
								}
							} else {
								ctx.CmdBindDispatch(cb, p.gemv, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), M, 1, 1)
							}
						}
					}
				} else if w8, ok8 := s.plan.wtFP8Locs[n.Inputs[1]]; ok8 && useCoop && p.hasCoopFP8 {
					kPad8 := uint32(alignUpInt(int(K), 64))
					nPad16 := uint32(alignUpInt(int(N), 16))
					castSz := alignUp(uint64(B)*uint64(kPad8)*uint64(nPad16), alignBytes)
					scaleSz := alignUp(uint64(B)*uint64(N)*4, alignBytes)
					bAddr := s.scratchBuf.BDA
					scaleBAddr := s.scratchBuf.BDA + castSz
					scrBR := rangeFor(s.scratchBuf, 0, uint64(B)*uint64(kPad8)*uint64(nPad16), false)
					scrScR := rangeFor(s.scratchBuf, castSz, uint64(B)*uint64(N)*4, false)

					skName := s.plan.fusedInScale[outName]
					var skAddr uint64
					var skR memRange
					if skName != "" {
						skAddr = locOf(skName).bda
						skR = tRange(skName)
					}
					if skName != "" || !(castCache.valid && castCache.isFP8 && castCache.srcName == n.Inputs[0] &&
						castCache.rows == K && castCache.cols == N &&
						castCache.rowsPad == kPad8 && castCache.colsPad == nPad16 && castCache.batch == B) {
						if prof != nil {
							prof.SetDetail(fmt.Sprintf("cast_fp8_c1x1[K=%d,N=%d]", K, N), 0, uint64(B)*(uint64(K*N)*inElemB+uint64(kPad8*nPad16)))
						}
						cpc := spirv.CastFP8ColPC{
							AddrSrc: xL.bda, AddrDst: bAddr, AddrScale: scaleBAddr, AddrScaleK: skAddr,
							Rows: K, Cols: N, RowsPad: kPad8, ColsPad: nPad16,
						}
						reads := []memRange{xR}
						if skName != "" {
							reads = append(reads, skR)
						}
						beforeDispatch(reads, []memRange{scrBR, scrScR})
						if inF16 {
							ctx.CmdBindDispatch(cb, p.castF16MulToFP8Col, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), (N+15)/16, B, 1)
						} else {
							ctx.CmdBindDispatch(cb, p.castF32MulToFP8Col, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), (N+15)/16, B, 1)
						}
						if skName == "" {
							castCache = castCacheEntry{
								valid: true, isFP8: true, srcName: n.Inputs[0], srcRange: xR,
								rows: K, cols: N, rowsPad: kPad8, colsPad: nPad16, batch: B,
								scrRange: scrBR, scrScaleR: scrScR, scaleAddr: scaleBAddr,
							}
						}
					}

					scA := s.plan.wtFP8ScaleLoc[n.Inputs[1]]
					strideB8 := uint32(0)
					if B > 1 {
						strideB8 = kPad8 * nPad16
					}
					sk := uint32(1)
					if hasBias <= 1 {
						sk = chooseConv1x1SplitK(M, N, kPad8)
					}
					if sk > 1 {
						partOff := castSz + scaleSz
						partStride := sk * M * N
						partBytes := uint64(B) * uint64(partStride) * 4
						partAddr := s.scratchBuf.BDA + partOff
						partR := rangeFor(s.scratchBuf, partOff, partBytes, false)
						if prof != nil {
							flops := uint64(B) * 2 * uint64(M) * uint64(N) * uint64(K)
							bytes := uint64(M)*uint64(kPad8) + uint64(B)*uint64(kPad8)*uint64(nPad16) + partBytes
							prof.SetDetail(fmt.Sprintf("conv1x1_fp8_sk%d[M=%d,N=%d,K=%d]", sk, M, N, K), flops, bytes)
						}
						pcSplitK := sk
						pcStrideC := M * N
						if B > 1 {
							pcSplitK = (B << 16) | sk
							pcStrideC = partStride
						}
						gpc := spirv.CoopGEMMFP8PC{
							AddrA: s.weightBuf.BDA + w8.offset, AddrB: bAddr,
							AddrBias: biasBDA, AddrC: partAddr,
							M: M, N: N, KPad: kPad8, NPad: nPad16,
							StrideA: 0, StrideB: strideB8, StrideC: pcStrideC,
							BiasMode: hasBias, ActMode: actMode, SplitK: pcSplitK,
							AddrScaleA: s.weightBuf.BDA + scA.offset, AddrScaleB: scaleBAddr, ScaleScalar: 1.0,
						}
						beforeDispatch([]memRange{scrBR, scrScR}, []memRange{partR})
						ctx.CmdBindDispatch(cb, p.gemmCoopFP8SplitK_64, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), (N+63)/64, (M+63)/64, sk*B)
						for bi := uint64(0); bi < uint64(B); bi++ {
							yOffI := bi * yBatchBytes
							yAddrI := outL.bda + yOffI
							yRI := rangeFor(outL.buf, outL.offset+yOffI, uint64(M*N)*outElemB, false)
							partRI := rangeFor(s.scratchBuf, partOff+bi*uint64(partStride)*4, uint64(partStride)*4, false)
							resAddrI := uint64(0)
							var resRI memRange
							if resBDA != 0 {
								resOffI := bi * resBatchBytes
								resAddrI = resBDA + resOffI
								resRI = rangeFor(locOf(n.Inputs[3]).buf, locOf(n.Inputs[3]).offset+resOffI, uint64(M*N)*outElemB, false)
							}
							emitReduceSplitK(partAddr+bi*uint64(partStride)*4, biasBDA, yAddrI, resAddrI, M, N, sk, hasBias, actMode, outF16, []memRange{partRI, biasR, resRI}, []memRange{yRI})
						}
					} else {
						strideC := uint32(yBatchBytes / outElemB)
						if prof != nil {
							flops := uint64(B) * 2 * uint64(M) * uint64(N) * uint64(K)
							bytes := uint64(M)*uint64(kPad8) + uint64(B)*(uint64(kPad8)*uint64(nPad16)+outElemB*uint64(M)*uint64(N)+resReadBytes(uint64(M)*uint64(N)))
							prof.SetDetail(fmt.Sprintf("conv1x1_fp8[M=%d,N=%d,K=%d]", M, N, K), flops, bytes)
						}
						pc := spirv.CoopGEMMFP8PC{
							AddrA: s.weightBuf.BDA + w8.offset, AddrB: bAddr,
							AddrBias: biasBDA, AddrC: outL.bda,
							M: M, N: N, KPad: kPad8, NPad: nPad16,
							StrideA: 0, StrideB: strideB8, StrideC: strideC,
							BiasMode: hasBias, ActMode: actMode, AddrRes: resBDA,
							AddrScaleA: s.weightBuf.BDA + scA.offset, AddrScaleB: scaleBAddr, ScaleScalar: 1.0,
						}
						pipe64, pipe128x64, pipe64x128 := p.gemmCoopFP8_64, p.gemmCoopFP8_128x64, p.gemmCoopFP8_64x128
						if outF16 {
							pipe64, pipe128x64, pipe64x128 = p.gemmCoopFP8_64_F16Epi, p.gemmCoopFP8_128x64_F16Epi, p.gemmCoopFP8_64x128_F16Epi
						}
						beforeDispatch([]memRange{scrBR, scrScR, biasR, resR}, []memRange{outR})
						if M >= 128 && N >= 64 && N%128 != 0 && N%64 == 0 && ((N+63)/64)*((M+127)/128)*B >= 64 {
							ctx.CmdBindDispatch(cb, pipe128x64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+63)/64, (M+127)/128, B)
						} else if M >= 64 && N >= 128 && ((N+127)/128)*((M+63)/64)*B >= 64 {
							ctx.CmdBindDispatch(cb, pipe64x128, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+127)/128, (M+63)/64, B)
						} else if M >= 128 && N >= 64 && ((N+63)/64)*((M+127)/128)*B >= 64 {
							ctx.CmdBindDispatch(cb, pipe128x64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+63)/64, (M+127)/128, B)
						} else {
							ctx.CmdBindDispatch(cb, pipe64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+63)/64, (M+63)/64, B)
						}
					}
				} else if useCoop {
					kPad := uint32(alignUpInt(int(K), 32))
					nPad := uint32(alignUpInt(int(N), 8))
					directF16 := inF16 && K%32 == 0 && N%8 == 0 && xL.bda%16 == 0
					var addrB uint64
					var castSz uint64
					var bReadR memRange
					strideB16 := uint32(0)
					if directF16 {
						addrB = xL.bda
						bReadR = xR
						if B > 1 {
							strideB16 = K * N
						}
					} else {
						addrB = s.scratchBuf.BDA
						castSz = alignUp(uint64(B)*uint64(kPad*nPad*2), alignBytes)
						scrR := rangeFor(s.scratchBuf, 0, uint64(B)*uint64(kPad*nPad*2), false)
						bReadR = scrR
						if B > 1 {
							strideB16 = kPad * nPad
						}
						if !(castCache.valid && !castCache.isFP8 && castCache.srcName == n.Inputs[0] &&
							castCache.rows == K && castCache.cols == N &&
							castCache.rowsPad == kPad && castCache.colsPad == nPad && castCache.batch == B) {
							if prof != nil {
								prof.SetDetail(fmt.Sprintf("cast_x[K=%d,N=%d]", K, N), 0, uint64(B)*uint64(K*N*4+kPad*nPad*2))
							}
							cpc := spirv.CastF16PadPC{
								AddrSrc: xL.bda, AddrDst: s.scratchBuf.BDA,
								Rows: K, Cols: N, RowsPad: kPad, ColsPad: nPad, Batch: B,
							}
							beforeDispatch([]memRange{xR}, []memRange{scrR})
							if N%4 == 0 && nPad%8 == 0 && xL.bda%16 == 0 && s.scratchBuf.BDA%8 == 0 {
								ctx.CmdBindDispatch(cb, p.castF16PadV4, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), (kPad*(nPad/4)+255)/256, B, 1)
							} else {
								ctx.CmdBindDispatch(cb, p.castF16Pad, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), (kPad*(nPad/2)+255)/256, B, 1)
							}
							castCache = castCacheEntry{
								valid: true, isFP8: false, srcName: n.Inputs[0], srcRange: xR,
								rows: K, cols: N, rowsPad: kPad, colsPad: nPad, batch: B, scrRange: scrR,
							}
						}
					}
					w16 := wtF16Locs[n.Inputs[1]]
					sk := uint32(1)
					if hasBias <= 1 {
						sk = chooseConv1x1SplitK(M, N, kPad)
					}
					if sk > 1 {
						skName := s.plan.fusedInScale[outName]
						partStride := sk * M * N
						partBytes := uint64(B) * uint64(partStride) * 4
						partAddr := s.scratchBuf.BDA + castSz
						partR := rangeFor(s.scratchBuf, castSz, partBytes, false)
						var skAddr uint64
						reads := []memRange{bReadR}
						pipeSK := p.gemmCoopF16SplitK_64
						if skName != "" {
							if !directF16 {
								return fmt.Errorf("fusedInScale on FP16 SplitK Conv1x1 requires directF16 for %q", outName)
							}
							skAddr = locOf(skName).bda
							reads = append(reads, tRange(skName))
							pipeSK = p.gemmCoopF16SplitK_64_InScale
						}
						if prof != nil {
							flops := uint64(B) * 2 * uint64(M) * uint64(N) * uint64(K)
							bytes := 2*uint64(M)*uint64(kPad) + uint64(B)*2*uint64(kPad)*uint64(nPad) + partBytes
							prof.SetDetail(fmt.Sprintf("conv1x1_sk%d[M=%d,N=%d,K=%d]", sk, M, N, K), flops, bytes)
						}
						pcStrideB := uint32(0)
						pcStrideC := M * N
						pcSplitK := sk
						if B > 1 {
							pcStrideB = strideB16
							pcStrideC = partStride
							pcSplitK = (B << 16) | sk
						}
						gpc := spirv.CoopGEMMF16PC{
							AddrA: s.weightBuf.BDA + w16.offset, AddrB: addrB,
							AddrBias: biasBDA, AddrC: partAddr,
							M: M, N: N, KPad: kPad, NPad: nPad,
							StrideA: 0, StrideB: pcStrideB, StrideC: pcStrideC,
							BiasMode: hasBias, ActMode: actMode, SplitK: pcSplitK,
							AddrRes: skAddr,
						}
						beforeDispatch(reads, []memRange{partR})
						ctx.CmdBindDispatch(cb, pipeSK, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), (N+63)/64, (M+63)/64, sk*B)
						for bi := uint64(0); bi < uint64(B); bi++ {
							yOffI := bi * yBatchBytes
							yAddrI := outL.bda + yOffI
							yRI := rangeFor(outL.buf, outL.offset+yOffI, uint64(M*N)*outElemB, false)
							partRI := rangeFor(s.scratchBuf, castSz+bi*uint64(partStride)*4, uint64(partStride)*4, false)
							resAddrI := uint64(0)
							var resRI memRange
							if resBDA != 0 {
								resOffI := bi * resBatchBytes
								resAddrI = resBDA + resOffI
								resRI = rangeFor(locOf(n.Inputs[3]).buf, locOf(n.Inputs[3]).offset+resOffI, uint64(M*N)*outElemB, false)
							}
							emitReduceSplitK(partAddr+bi*uint64(partStride)*4, biasBDA, yAddrI, resAddrI, M, N, sk, hasBias, actMode, outF16, []memRange{partRI, biasR, resRI}, []memRange{yRI})
						}
					} else {
						strideC := uint32(yBatchBytes / outElemB)
						if prof != nil {
							flops := uint64(B) * 2 * uint64(M) * uint64(N) * uint64(K)
							bytes := 2*uint64(M)*uint64(kPad) + uint64(B)*(2*uint64(kPad)*uint64(nPad)+outElemB*uint64(M)*uint64(N)+resReadBytes(uint64(M)*uint64(N)))
							prof.SetDetail(fmt.Sprintf("conv1x1[M=%d,N=%d,K=%d]", M, N, K), flops, bytes)
						}
						emitCoopF16(s.weightBuf.BDA+w16.offset, addrB, biasBDA, outL.bda, resBDA, M, N, kPad, nPad, 0, strideB16, strideC, B, hasBias, actMode, outF16, []memRange{bReadR, biasR, resR}, []memRange{outR})
					}
				} else {
					wL := locOf(n.Inputs[1])
					if prof != nil {
						flops := uint64(B) * 2 * uint64(M) * uint64(N) * uint64(K)
						bytes := 4*(uint64(M)*uint64(K)+uint64(B)*(uint64(K)*uint64(N)+uint64(M)*uint64(N))) + uint64(B)*resReadBytes(uint64(M)*uint64(N))
						prof.SetDetail(fmt.Sprintf("conv1x1[M=%d,N=%d,K=%d]", M, N, K), flops, bytes)
					}
					emitFP32GEMM(wL.bda, xL.bda, biasBDA, outL.bda, resBDA, M, N, K, 0, K*N, uint32(yBatchBytes/4), B, hasBias, actMode, []memRange{tRange(n.Inputs[1]), xR, biasR, resR}, []memRange{outR})
				}
			} else if group == int64(cin) && cin == cout && kH == 3 && kW == 3 {
				wL := locOf(n.Inputs[1])
				tot := cout * oH * oW
				xBatchBytes := batchStrideBytes(n.Inputs[0], uint64(cin)*uint64(iH)*uint64(iW)*inElemB)
				yBatchBytes := batchStrideBytes(outName, uint64(cout)*uint64(oH)*uint64(oW)*outElemB)
				meanName := s.plan.fusedMeanOut[outName]
				if meanName != "" && inF16 && outF16 && sH == 1 && pT == 1 && oH == 24 && oW == 24 && iH == 24 && iW == 24 {
					meanL := locOf(meanName)
					if prof != nil {
						flops := uint64(B) * 2 * uint64(cin) * 9 * uint64(oH) * uint64(oW)
						bytes := uint64(B)*inElemB*uint64(cin)*uint64(iH)*uint64(iW) + 4*uint64(cin)*9 + uint64(B)*outElemB*uint64(cin)*uint64(oH)*uint64(oW) + uint64(B)*uint64(cin)*4
						prof.SetDetail(fmt.Sprintf("dw3x3_mean[C=%d,24x24]", cin), flops, bytes)
					}
					beforeDispatch([]memRange{xR, tRange(n.Inputs[1]), biasR}, []memRange{outR, tRange(meanName)})
					for bi := uint64(0); bi < uint64(B); bi++ {
						pc := spirv.DepthwiseConv3x3MeanPC{
							DepthwiseConv3x3PC: spirv.DepthwiseConv3x3PC{
								AddrX: xL.bda + bi*xBatchBytes,
								AddrW: wL.bda, AddrBias: biasBDA,
								AddrY: outL.bda + bi*yBatchBytes,
								C:     cin, IH: iH, IW: iW, OH: oH, OW: oW, Stride: sH, Pad: pT, HasBias: hasBias, ActMode: actMode,
							},
							AddrMean: meanL.bda + bi*uint64(cin)*4,
						}
						ctx.CmdBindDispatch(cb, p.dwConv3x3Tile24F16Mean, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), 1, 1, cin)
					}
					continue
				}
				if meanName != "" {
					return fmt.Errorf("fusedMeanOut requires FP16 24x24 DWConv3x3 for %q (inF16=%v outF16=%v)", outName, inF16, outF16)
				}
				if prof != nil {
					flops := uint64(B) * 2 * uint64(cin) * 9 * uint64(oH) * uint64(oW)
					bytes := uint64(B)*inElemB*uint64(cin)*uint64(iH)*uint64(iW) + 4*uint64(cin)*9 + uint64(B)*outElemB*uint64(cin)*uint64(oH)*uint64(oW)
					prof.SetDetail(fmt.Sprintf("dw3x3[C=%d,OH=%d,OW=%d]", cin, oH, oW), flops, bytes)
				}
				beforeDispatch([]memRange{xR, tRange(n.Inputs[1]), biasR}, []memRange{outR})
				for bi := uint64(0); bi < uint64(B); bi++ {
					pc := spirv.DepthwiseConv3x3PC{
						AddrX: xL.bda + bi*xBatchBytes,
						AddrW: wL.bda, AddrBias: biasBDA,
						AddrY: outL.bda + bi*yBatchBytes,
						C:     cin, IH: iH, IW: iW, OH: oH, OW: oW, Stride: sH, Pad: pT, HasBias: hasBias, ActMode: actMode,
					}
					if inF16 && outF16 && sH == 1 && pT == 1 && oH == iH && oW == iW && iH >= 24 && iW >= 24 && iW%2 == 0 {
						ctx.CmdBindDispatch(cb, p.dwConv3x3Tile24F16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (oW+23)/24, (oH+23)/24, cin)
					} else if sH == 1 && pT == 1 && oH == iH && oW == iW && iH >= 24 && iW >= 24 {
						ctx.CmdBindDispatch(cb, p.dwConv3x3Tile24, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (oW+23)/24, (oH+23)/24, cin)
					} else if sH == 1 && pT == 1 && oH == iH && oW == iW {
						ctx.CmdBindDispatch(cb, p.dwConv3x3Tile16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (oW+15)/16, (oH+15)/16, cin)
					} else {
						ctx.CmdBindDispatch(cb, p.dwConv3x3, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (tot+255)/256, 1, 1)
					}
				}
			} else if group == 1 && kH == 3 && kW == 3 {
				M, N, K := cout, oH*oW, cin*9
				if useCoop && isWinogradF4x4Eligible(s.wino4Scope, n, xVI, wVI, outVI) {
					cinPad := uint32(alignUpInt(int(cin), 32))
					useM32 := winograd4UseFP32M(s.wino4Scope, int(oH), int(cin))
					mElemB := uint64(2)
					if useM32 {
						mElemB = 4
					}
					tilesH, tilesW, chunkRows := winograd4ChunkRows(int(B), int(cout), int(cin), int(oH), int(oW), int(mElemB))
					w16 := wtF16Locs[n.Inputs[1]]
					xBatchBytes := batchStrideBytes(n.Inputs[0], uint64(cin)*uint64(iH)*uint64(iW)*inElemB)
					yBatchBytes := batchStrideBytes(outName, uint64(cout)*uint64(oH)*uint64(oW)*outElemB)
					resBatchBytes := uint64(cout) * uint64(oH) * uint64(oW) * outElemB
					if resBDA != 0 {
						resBatchBytes = batchStrideBytes(n.Inputs[3], resBatchBytes)
					}

					for ty0 := 0; ty0 < tilesH; ty0 += chunkRows {
						chH := min(chunkRows, tilesH-ty0)
						numTiles := uint32(chH * tilesW)
						ntPad := uint32(alignUpInt(int(numTiles), 8))
						ntPadTotal := ntPad * B
						vBytes := uint64(36) * uint64(cinPad) * uint64(ntPadTotal) * 2
						mOff := alignUp(vBytes, alignBytes)
						mBytes := uint64(36) * uint64(cout) * uint64(ntPadTotal) * mElemB
						scrVR := rangeFor(s.scratchBuf, 0, vBytes, false)
						scrMR := rangeFor(s.scratchBuf, mOff, mBytes, false)

						if prof != nil {
							prof.SetDetail(fmt.Sprintf("wino4_in[C=%d,%dx%d]", cin, iH, iW), 0, uint64(B)*uint64(cin)*uint64(chH*4)*uint64(iW)*inElemB+vBytes)
						}
						beforeDispatch([]memRange{xR}, []memRange{scrVR})
						inPipe := p.winogradInF4x4
						if inF16 {
							inPipe = p.winogradInF4x4In16
						}
						for bi := uint32(0); bi < B; bi++ {
							baseCol := uint32(0)
							cs := uint32(0)
							if B > 1 {
								cs = ntPadTotal
								baseCol = bi * ntPad
							}
							inPC := spirv.WinogradInF2x2PC{
								AddrX: xL.bda + uint64(bi)*xBatchBytes, AddrV: s.scratchBuf.BDA,
								Cin: cin, CinPad: cinPad, H: iH, W: iW,
								TilesH: uint32(chH), TilesW: uint32(tilesW), NumTilesPad: ntPad,
								TileYStart: uint32(ty0), ColStrideU32: cs, BaseColU32: baseCol,
							}
							ctx.CmdBindDispatch(cb, inPipe, unsafe.Pointer(&inPC), uint32(unsafe.Sizeof(inPC)), (cinPad*ntPad+255)/256, 1, 1)
						}

						if prof != nil {
							flops := 2 * uint64(36) * uint64(cout) * uint64(ntPadTotal) * uint64(cin)
							bytes := uint64(36)*uint64(cout)*uint64(cinPad)*2 + vBytes + mBytes
							prof.SetDetail(fmt.Sprintf("wino4_gemm_f16[M=%d,N=%d,C=%d]", cout, ntPadTotal, cin), flops, bytes)
						}
						gemmN := numTiles
						if B > 1 || useM32 {
							gemmN = ntPadTotal
						}
						gpc := spirv.CoopGEMMF16PC{
							AddrA: s.weightBuf.BDA + w16.offset, AddrB: s.scratchBuf.BDA,
							AddrBias: biasBDA, AddrC: s.scratchBuf.BDA + mOff,
							M: cout, N: gemmN, KPad: cinPad, NPad: ntPadTotal,
							StrideA: cout * cinPad, StrideB: cinPad * ntPadTotal, StrideC: cout * ntPadTotal,
						}
						beforeDispatch([]memRange{scrVR}, []memRange{scrMR})
						if useM32 {
							if cout >= 64 && gemmN >= 128 && cout%64 == 0 && ((gemmN+127)/128)*((cout+63)/64)*36 >= 64 {
								ctx.CmdBindDispatch(cb, p.gemmCoopF16_64x128, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), (gemmN+127)/128, (cout+63)/64, 36)
							} else if cout >= 128 && gemmN >= 128 && ((gemmN+127)/128)*((cout+127)/128)*36 >= 64 {
								ctx.CmdBindDispatch(cb, p.gemmCoopF16_128, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), (gemmN+127)/128, (cout+127)/128, 36)
							} else {
								ctx.CmdBindDispatch(cb, p.gemmCoopF16_64, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), (gemmN+63)/64, (cout+63)/64, 36)
							}
						} else if cout >= 64 && gemmN >= 128 && cout%64 == 0 && ((gemmN+127)/128)*((cout+63)/64)*36 >= 64 {
							ctx.CmdBindDispatch(cb, p.gemmCoopF16_64x128_F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), (gemmN+127)/128, (cout+63)/64, 36)
						} else if cout >= 128 && gemmN >= 128 && ((gemmN+127)/128)*((cout+127)/128)*36 >= 64 {
							ctx.CmdBindDispatch(cb, p.gemmCoopF16_128_F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), (gemmN+127)/128, (cout+127)/128, 36)
						} else {
							ctx.CmdBindDispatch(cb, p.gemmCoopF16_64_F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), (gemmN+63)/64, (cout+63)/64, 36)
						}

						if prof != nil {
							elems := uint64(B) * uint64(cout) * uint64(chH*4) * uint64(oW)
							prof.SetDetail(fmt.Sprintf("wino4_out_f16[M=%d,%dx%d]", cout, oH, oW), 0, mBytes+elems*outElemB+uint64(B)*resReadBytes(uint64(cout)*uint64(chH*4)*uint64(oW)))
						}
						beforeDispatch([]memRange{scrMR, biasR, resR}, []memRange{outR})
						outPipe := p.winogradOutF4x4
						if useM32 {
							outPipe = p.winogradOutF4x4In32
							if outF16 {
								outPipe = p.winogradOutF4x4In32Out16
							}
						} else if outF16 {
							outPipe = p.winogradOutF4x4Out16
						}
						for bi := uint32(0); bi < B; bi++ {
							baseCol := uint32(0)
							cs := uint32(0)
							if B > 1 {
								cs = ntPadTotal
								baseCol = bi * ntPad
							}
							resAddrI := uint64(0)
							if resBDA != 0 {
								resAddrI = resBDA + uint64(bi)*resBatchBytes
							}
							outPC := spirv.WinogradOutF2x2PC{
								AddrM: s.scratchBuf.BDA + mOff, AddrBias: biasBDA, AddrY: outL.bda + uint64(bi)*yBatchBytes,
								Cout: cout, H: oH, W: oW,
								TilesH: uint32(chH), TilesW: uint32(tilesW), NumTilesPad: ntPad,
								HasBias: hasBias, ActMode: actMode,
								TileYStart: uint32(ty0),
								AddrRes:    resAddrI, ColStrideU32: cs, BaseColU32: baseCol,
							}
							ctx.CmdBindDispatch(cb, outPipe, unsafe.Pointer(&outPC), uint32(unsafe.Sizeof(outPC)), (cout*ntPad+255)/256, 1, 1)
						}
					}
				} else if useCoop && isWinogradF2x2Eligible(n, xVI, wVI, outVI) {
					cinPad := uint32(alignUpInt(int(cin), 32))
					tilesH, tilesW, chunkRows := winogradChunkRows(int(B), int(cout), int(cin), int(oH), int(oW))
					w16 := wtF16Locs[n.Inputs[1]]
					xBatchBytes := batchStrideBytes(n.Inputs[0], uint64(cin)*uint64(iH)*uint64(iW)*inElemB)
					yBatchBytes := batchStrideBytes(outName, uint64(cout)*uint64(oH)*uint64(oW)*outElemB)
					resBatchBytes := uint64(cout) * uint64(oH) * uint64(oW) * outElemB
					if resBDA != 0 {
						resBatchBytes = batchStrideBytes(n.Inputs[3], resBatchBytes)
					}

					for ty0 := 0; ty0 < tilesH; ty0 += chunkRows {
						chH := min(chunkRows, tilesH-ty0)
						numTiles := uint32(chH * tilesW)
						ntPad := uint32(alignUpInt(int(numTiles), 8))
						ntPadTotal := ntPad * B
						colStrideU32 := ntPadTotal / 2
						vBytes := uint64(16) * uint64(cinPad) * uint64(ntPadTotal) * 2
						mOff := alignUp(vBytes, alignBytes)
						mBytes := uint64(16) * uint64(cout) * uint64(ntPadTotal) * 2
						scrVR := rangeFor(s.scratchBuf, 0, vBytes, false)
						scrMR := rangeFor(s.scratchBuf, mOff, mBytes, false)

						// 1. Input transform V = B^T d B -> [16, CinPad, B*ntPad] FP16.
						if prof != nil {
							prof.SetDetail(fmt.Sprintf("wino_in[C=%d,%dx%d]", cin, iH, iW), 0, uint64(B)*uint64(cin)*uint64(chH*2)*uint64(iW)*inElemB+vBytes)
						}
						beforeDispatch([]memRange{xR}, []memRange{scrVR})
						inPipe := p.winogradInF2x2
						if inF16 {
							inPipe = p.winogradInF2x2In16
						}
						for bi := uint32(0); bi < B; bi++ {
							baseColU32 := uint32(0)
							csU32 := uint32(0)
							if B > 1 {
								csU32 = colStrideU32
								baseColU32 = bi * (ntPad / 2)
							}
							inPC := spirv.WinogradInF2x2PC{
								AddrX: xL.bda + uint64(bi)*xBatchBytes, AddrV: s.scratchBuf.BDA,
								Cin: cin, CinPad: cinPad, H: iH, W: iW,
								TilesH: uint32(chH), TilesW: uint32(tilesW), NumTilesPad: ntPad,
								TileYStart: uint32(ty0), ColStrideU32: csU32, BaseColU32: baseColU32,
							}
							ctx.CmdBindDispatch(cb, inPipe, unsafe.Pointer(&inPC), uint32(unsafe.Sizeof(inPC)), (cinPad*(ntPad/2)+255)/256, 1, 1)
						}

						// 2. 16-batch FP16 CoopMat GEMM M = U * V -> [16, Cout, B*ntPad] FP16 (TRUE B*N reuse!).
						if prof != nil {
							flops := 2 * uint64(16) * uint64(cout) * uint64(ntPadTotal) * uint64(cin)
							bytes := uint64(16)*uint64(cout)*uint64(cinPad)*2 + vBytes + mBytes
							prof.SetDetail(fmt.Sprintf("wino_gemm_f16[M=%d,N=%d,C=%d]", cout, ntPadTotal, cin), flops, bytes)
						}
						gemmN := numTiles
						if B > 1 {
							gemmN = ntPadTotal
						}
						gpc := spirv.CoopGEMMF16PC{
							AddrA: s.weightBuf.BDA + w16.offset, AddrB: s.scratchBuf.BDA,
							AddrBias: biasBDA, AddrC: s.scratchBuf.BDA + mOff,
							M: cout, N: gemmN, KPad: cinPad, NPad: ntPadTotal,
							StrideA: cout * cinPad, StrideB: cinPad * ntPadTotal, StrideC: cout * ntPadTotal,
						}
						beforeDispatch([]memRange{scrVR}, []memRange{scrMR})
						if cout >= 64 && gemmN >= 128 && cout%64 == 0 && ((gemmN+127)/128)*((cout+63)/64)*16 >= 64 {
							ctx.CmdBindDispatch(cb, p.gemmCoopF16_64x128_F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), (gemmN+127)/128, (cout+63)/64, 16)
						} else if cout >= 128 && gemmN >= 128 && ((gemmN+127)/128)*((cout+127)/128)*16 >= 64 {
							ctx.CmdBindDispatch(cb, p.gemmCoopF16_128_F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), (gemmN+127)/128, (cout+127)/128, 16)
						} else {
							ctx.CmdBindDispatch(cb, p.gemmCoopF16_64_F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), (gemmN+63)/64, (cout+63)/64, 16)
						}

						// 3. Output transform Y = A^T M A + bias + act -> chunk of [Cout, H, W] per batch.
						if prof != nil {
							elems := uint64(B) * uint64(cout) * uint64(chH*2) * uint64(oW)
							prof.SetDetail(fmt.Sprintf("wino_out_f16[M=%d,%dx%d]", cout, oH, oW), 0, mBytes+elems*outElemB+uint64(B)*resReadBytes(uint64(cout)*uint64(chH*2)*uint64(oW)))
						}
						beforeDispatch([]memRange{scrMR, biasR, resR}, []memRange{outR})
						outPipe := p.winogradOutF2x2
						if outF16 {
							outPipe = p.winogradOutF2x2Out16
						}
						for bi := uint32(0); bi < B; bi++ {
							baseColU32 := uint32(0)
							csU32 := uint32(0)
							if B > 1 {
								csU32 = colStrideU32
								baseColU32 = bi * (ntPad / 2)
							}
							resAddrI := uint64(0)
							if resBDA != 0 {
								resAddrI = resBDA + uint64(bi)*resBatchBytes
							}
							outPC := spirv.WinogradOutF2x2PC{
								AddrM: s.scratchBuf.BDA + mOff, AddrBias: biasBDA, AddrY: outL.bda + uint64(bi)*yBatchBytes,
								Cout: cout, H: oH, W: oW,
								TilesH: uint32(chH), TilesW: uint32(tilesW), NumTilesPad: ntPad,
								HasBias: hasBias, ActMode: actMode,
								TileYStart: uint32(ty0),
								AddrRes:    resAddrI, ColStrideU32: csU32, BaseColU32: baseColU32,
							}
							ctx.CmdBindDispatch(cb, outPipe, unsafe.Pointer(&outPC), uint32(unsafe.Sizeof(outPC)), (cout*(ntPad/2)+255)/256, 1, 1)
						}
					}
				} else if useCoop && N > 1 {
					cinPad := uint32(alignUpInt(int(cin), 32))
					w16 := wtF16Locs[n.Inputs[1]]
					xBatchBytes := batchStrideBytes(n.Inputs[0], uint64(cin)*uint64(iH)*uint64(iW)*inElemB)
					yBatchBytes := batchStrideBytes(outName, uint64(cout)*uint64(N)*outElemB)
					resBatchBytes := uint64(cout) * uint64(N) * outElemB
					if resBDA != 0 {
						resBatchBytes = batchStrideBytes(n.Inputs[3], resBatchBytes)
					}
					if cout <= 8 {
						if prof != nil {
							flops := uint64(B) * 2 * uint64(M) * uint64(N) * uint64(K)
							bytes := 2*uint64(cout)*9*uint64(cinPad) + uint64(B)*(inElemB*uint64(cin)*uint64(iH)*uint64(iW)+outElemB*uint64(cout)*uint64(N))
							prof.SetDetail(fmt.Sprintf("conv3x3[M=%d,N=%d,C=%d]", cout, N, cin), flops, bytes)
						}
						beforeDispatch([]memRange{xR, biasR}, []memRange{outR})
						for bi := uint64(0); bi < uint64(B); bi++ {
							ipc := spirv.ImplicitConv3x3F16PC{
								AddrW: s.weightBuf.BDA + w16.offset, AddrX: xL.bda + bi*xBatchBytes,
								AddrBias: biasBDA, AddrY: outL.bda + bi*yBatchBytes,
								Cout: cout, Cin: cin, CinPad: cinPad,
								IH: iH, IW: iW, OH: oH, OW: oW, Stride: sH, Pad: pT,
								HasBias: hasBias, ActMode: actMode,
							}
							if sH == 1 && pT == 1 && oH == iH && oW == iW {
								if inF16 {
									ctx.CmdBindDispatch(cb, p.conv3x3SmallMT8In16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (oW+7)/8, (oH+7)/8, cout)
								} else {
									ctx.CmdBindDispatch(cb, p.conv3x3SmallMT16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (oW+15)/16, (oH+15)/16, cout)
								}
							} else {
								ctx.CmdBindDispatch(cb, p.conv3x3SmallM, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (N+255)/256, cout, 1)
							}
						}
					} else {
						tileMode, splitK := chooseConv3x3Plan(cout, N, cinPad)
						if splitK == 1 {
							if prof != nil {
								flops := uint64(B) * 2 * uint64(M) * uint64(N) * uint64(K)
								bytes := 2*uint64(cout)*9*uint64(cinPad) + uint64(B)*(inElemB*uint64(cin)*uint64(iH)*uint64(iW)+outElemB*uint64(cout)*uint64(N)+resReadBytes(uint64(cout)*uint64(N)))
								prof.SetDetail(fmt.Sprintf("conv3x3[M=%d,N=%d,C=%d]", cout, N, cin), flops, bytes)
							}
							beforeDispatch([]memRange{xR, biasR, resR}, []memRange{outR})
							for bi := uint64(0); bi < uint64(B); bi++ {
								resAddrI := uint64(0)
								if resBDA != 0 {
									resAddrI = resBDA + bi*resBatchBytes
								}
								ipc := spirv.ImplicitConv3x3F16PC{
									AddrW: s.weightBuf.BDA + w16.offset, AddrX: xL.bda + bi*xBatchBytes,
									AddrBias: biasBDA, AddrY: outL.bda + bi*yBatchBytes,
									Cout: cout, Cin: cin, CinPad: cinPad,
									IH: iH, IW: iW, OH: oH, OW: oW, Stride: sH, Pad: pT,
									HasBias: hasBias, ActMode: actMode, AddrRes: resAddrI,
								}
								if inF16 && outF16 {
									switch tileMode {
									case 4:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_32x128_F16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (N+127)/128, (cout+31)/32, 1)
									case 1:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_128_F16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (N+127)/128, (cout+127)/128, 1)
									case 2:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_64x128_F16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (N+127)/128, (cout+63)/64, 1)
									case 3:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_96x128_F16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (N+127)/128, (cout+95)/96, 1)
									default:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_64_F16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (N+63)/64, (cout+63)/64, 1)
									}
								} else if !inF16 && outF16 && tileMode == 0 {
									ctx.CmdBindDispatch(cb, p.conv3x3F16_64_Out16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (N+63)/64, (cout+63)/64, 1)
								} else {
									switch tileMode {
									case 4:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_32x128, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (N+127)/128, (cout+31)/32, 1)
									case 1:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_128, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (N+127)/128, (cout+127)/128, 1)
									case 2:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_64x128, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (N+127)/128, (cout+63)/64, 1)
									case 3:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_96x128, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (N+127)/128, (cout+95)/96, 1)
									default:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_64, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (N+63)/64, (cout+63)/64, 1)
									}
								}
							}
						} else {
							scrBytes := uint64(splitK) * uint64(cout) * uint64(N) * 4
							scrR := rangeFor(s.scratchBuf, 0, scrBytes, false)
							for bi := uint64(0); bi < uint64(B); bi++ {
								resAddrI := uint64(0)
								if resBDA != 0 {
									resAddrI = resBDA + bi*resBatchBytes
								}
								ipc := spirv.ImplicitConv3x3F16PC{
									AddrW: s.weightBuf.BDA + w16.offset, AddrX: xL.bda + bi*xBatchBytes,
									AddrBias: biasBDA, AddrY: s.scratchBuf.BDA,
									Cout: cout, Cin: cin, CinPad: cinPad,
									IH: iH, IW: iW, OH: oH, OW: oW, Stride: sH, Pad: pT,
									HasBias: hasBias, ActMode: actMode, SplitK: splitK,
								}
								if prof != nil {
									flops := 2 * uint64(M) * uint64(N) * uint64(K)
									bytes := 2*uint64(cout)*9*uint64(cinPad) + inElemB*uint64(cin)*uint64(iH)*uint64(iW) + scrBytes
									prof.SetDetail(fmt.Sprintf("conv3x3_sk%d[M=%d,N=%d,C=%d]", splitK, cout, N, cin), flops, bytes)
								}
								beforeDispatch([]memRange{xR}, []memRange{scrR})
								if inF16 {
									switch tileMode {
									case 1:
										ctx.CmdBindDispatch(cb, p.conv3x3F16SplitK_128_In16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (N+127)/128, (cout+127)/128, splitK)
									case 2:
										ctx.CmdBindDispatch(cb, p.conv3x3F16SplitK_64x128_In16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (N+127)/128, (cout+63)/64, splitK)
									default:
										ctx.CmdBindDispatch(cb, p.conv3x3F16SplitK_64_In16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (N+63)/64, (cout+63)/64, splitK)
									}
								} else {
									switch tileMode {
									case 1:
										ctx.CmdBindDispatch(cb, p.conv3x3F16SplitK_128, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (N+127)/128, (cout+127)/128, splitK)
									case 2:
										ctx.CmdBindDispatch(cb, p.conv3x3F16SplitK_64x128, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (N+127)/128, (cout+63)/64, splitK)
									default:
										ctx.CmdBindDispatch(cb, p.conv3x3F16SplitK_64, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), (N+63)/64, (cout+63)/64, splitK)
									}
								}
								emitReduceSplitK(s.scratchBuf.BDA, biasBDA, outL.bda+bi*yBatchBytes, resAddrI, cout, N, splitK, hasBias, actMode, outF16, []memRange{scrR, biasR, resR}, []memRange{outR})
							}
						}
					}
				} else {
					wL := locOf(n.Inputs[1])
					colTot := cin * 9 * oH * oW
					scrR := rangeFor(s.scratchBuf, 0, uint64(colTot*4), false)
					xBatchBytes := batchStrideBytes(n.Inputs[0], uint64(cin)*uint64(iH)*uint64(iW)*4)
					yBatchBytes := batchStrideBytes(outName, uint64(M)*uint64(N)*4)
					resBatchBytes := uint64(M) * uint64(N) * 4
					if resBDA != 0 {
						resBatchBytes = batchStrideBytes(n.Inputs[3], resBatchBytes)
					}
					for bi := uint64(0); bi < uint64(B); bi++ {
						colPC := spirv.Im2Col3x3PC{
							AddrX: xL.bda + bi*xBatchBytes, AddrCol: s.scratchBuf.BDA,
							Cin: cin, IH: iH, IW: iW, OH: oH, OW: oW, Stride: sH, Pad: pT,
						}
						if prof != nil {
							bytes := 4 * (uint64(cin)*uint64(iH)*uint64(iW) + uint64(colTot))
							prof.SetDetail(fmt.Sprintf("im2col[C=%d,OH=%d,OW=%d]", cin, oH, oW), 0, bytes)
						}
						beforeDispatch([]memRange{xR}, []memRange{scrR})
						ctx.CmdBindDispatch(cb, p.im2col3x3, unsafe.Pointer(&colPC), uint32(unsafe.Sizeof(colPC)), (colTot+255)/256, 1, 1)
						resAddrI := uint64(0)
						if resBDA != 0 {
							resAddrI = resBDA + bi*resBatchBytes
						}
						if prof != nil {
							flops := 2 * uint64(M) * uint64(N) * uint64(K)
							bytes := 4*(uint64(M)*uint64(K)+uint64(K)*uint64(N)+uint64(M)*uint64(N)) + resReadBytes(uint64(M)*uint64(N))
							prof.SetDetail(fmt.Sprintf("conv3x3_gemm[M=%d,N=%d,K=%d]", M, N, K), flops, bytes)
						}
						emitFP32GEMM(wL.bda, s.scratchBuf.BDA, biasBDA, outL.bda+bi*yBatchBytes, resAddrI, M, N, K, 0, 0, 0, 1, hasBias, actMode, []memRange{tRange(n.Inputs[1]), scrR, biasR, resR}, []memRange{outR})
					}
				}
			} else {
				return fmt.Errorf("unsupported Conv group=%d k=%dx%d in %q", group, kH, kW, n.Name)
			}

		case "ReduceMean":
			xVI := si.Values[n.Inputs[0]]
			if len(xVI.Shape) != 4 {
				return fmt.Errorf("unsupported ReduceMean shape %v in %q", xVI.Shape, n.Name)
			}
			B := uint64(max(1, int(xVI.Shape[0])))
			C := uint32(xVI.Shape[1])
			HW := uint32(xVI.Shape[2] * xVI.Shape[3])
			xAddr := locOf(n.Inputs[0]).bda
			useF16 := tensorF16[n.Inputs[0]]
			inB := uint64(4)
			if useF16 {
				inB = 2
			}
			if prof != nil {
				prof.SetDetail(fmt.Sprintf("reduce[C=%d,HW=%d]", C, HW), 0, B*(uint64(C*HW)*inB+uint64(C)*4))
			}
			beforeDispatch([]memRange{tRange(n.Inputs[0])}, []memRange{outR})
			for bi := uint64(0); bi < B; bi++ {
				xa := xAddr + bi*uint64(C*HW)*inB
				ya := outL.bda + bi*uint64(C)*4
				pc := spirv.ReduceMeanHWPC{
					AddrX: xa, AddrY: ya, C: C, HW: HW,
				}
				if useF16 && HW%8 == 0 && xa%16 == 0 {
					ctx.CmdBindDispatch(cb, p.reduceMeanV4In16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), C, 1, 1)
				} else if HW%4 == 0 && xa%16 == 0 {
					ctx.CmdBindDispatch(cb, p.reduceMeanV4, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), C, 1, 1)
				} else {
					ctx.CmdBindDispatch(cb, p.reduceMean, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), C, 1, 1)
				}
			}

		case "Resize":
			xVI := si.Values[n.Inputs[0]]
			xAddr := locOf(n.Inputs[0]).bda
			B := uint64(max(1, int(xVI.Shape[0])))
			oH := uint32(outVI.Shape[2])
			oW := uint32(outVI.Shape[3])
			iH := uint32(xVI.Shape[2])
			iW := uint32(xVI.Shape[3])
			C := uint32(xVI.Shape[1])
			useF16 := tensorF16[n.Inputs[0]] && tensorF16[outName]
			elemB := uint64(4)
			if useF16 {
				elemB = 2
			}
			if prof != nil {
				bytes := uint64(numElems(xVI.Shape)+int64(outN)) * elemB
				prof.SetDetail(fmt.Sprintf("resize[C=%d,%dx%d->%dx%d]", C, iH, iW, oH, oW), 0, bytes)
			}
			xBatchBytes := batchStrideBytes(n.Inputs[0], uint64(C)*uint64(iH)*uint64(iW)*elemB)
			yBatchBytes := batchStrideBytes(outName, uint64(C)*uint64(oH)*uint64(oW)*elemB)
			beforeDispatch([]memRange{tRange(n.Inputs[0])}, []memRange{outR})
			for bi := uint64(0); bi < B; bi++ {
				xa := xAddr + bi*xBatchBytes
				ya := outL.bda + bi*yBatchBytes
				pc := spirv.ResizePC{
					AddrX: xa, AddrY: ya,
					C: C, IH: iH, IW: iW, OH: oH, OW: oW,
				}
				if useF16 && oW%2 == 0 && xa%4 == 0 && ya%4 == 0 {
					ctx.CmdBindDispatch(cb, p.resizeF16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), ((oW/2)+15)/16, (oH+15)/16, C)
				} else {
					ctx.CmdBindDispatch(cb, p.resize, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (oW+15)/16, (oH+15)/16, C)
				}
			}

		case "Pad":
			xVI := si.Values[n.Inputs[0]]
			pads, _ := si.Constants[n.Inputs[1]].AsInt64()
			padVal := float32(0)
			if len(n.Inputs) >= 3 && n.Inputs[2] != "" {
				fs, _ := si.Constants[n.Inputs[2]].AsFloat32()
				padVal = fs[0]
			}
			B := uint64(max(1, int(xVI.Shape[0])))
			C := uint32(xVI.Shape[1])
			iH, iW := uint32(xVI.Shape[2]), uint32(xVI.Shape[3])
			oH, oW := uint32(outVI.Shape[2]), uint32(outVI.Shape[3])
			outPerBatch := C * oH * oW
			if prof != nil {
				prof.SetDetail(fmt.Sprintf("pad[C=%d,%dx%d]", C, oH, oW), 0, uint64(numElems(xVI.Shape)+int64(outN))*4)
			}
			beforeDispatch([]memRange{tRange(n.Inputs[0])}, []memRange{outR})
			for bi := uint64(0); bi < B; bi++ {
				pc := spirv.Pad2DPC{
					AddrX: locOf(n.Inputs[0]).bda + bi*uint64(C*iH*iW)*4,
					AddrY: outL.bda + bi*uint64(outPerBatch)*4,
					C:     C, IH: iH, IW: iW, OH: oH, OW: oW,
					PT: uint32(pads[2]), PL: uint32(pads[3]), PadVal: padVal,
				}
				ctx.CmdBindDispatch(cb, p.pad2d, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (outPerBatch+255)/256, 1, 1)
			}

		case "MaxPool":
			xVI := si.Values[n.Inputs[0]]
			B := uint64(max(1, int(xVI.Shape[0])))
			C := uint32(xVI.Shape[1])
			iH, iW := uint32(xVI.Shape[2]), uint32(xVI.Shape[3])
			oH, oW := uint32(outVI.Shape[2]), uint32(outVI.Shape[3])
			outPerBatch := C * oH * oW
			if prof != nil {
				prof.SetDetail(fmt.Sprintf("maxpool[C=%d,%dx%d]", C, oH, oW), 0, uint64(numElems(xVI.Shape)+int64(outN))*4)
			}
			beforeDispatch([]memRange{tRange(n.Inputs[0])}, []memRange{outR})
			for bi := uint64(0); bi < B; bi++ {
				pc := spirv.MaxPool3x3PC{
					AddrX: locOf(n.Inputs[0]).bda + bi*uint64(C*iH*iW)*4,
					AddrY: outL.bda + bi*uint64(outPerBatch)*4,
					C:     C, IH: iH, IW: iW, OH: oH, OW: oW,
				}
				ctx.CmdBindDispatch(cb, p.maxPool3x3, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (outPerBatch+255)/256, 1, 1)
			}

		case "LayerNormalization":
			xVI := si.Values[n.Inputs[0]]
			D := uint32(xVI.Shape[len(xVI.Shape)-1])
			rows := outN / D
			xL := locOf(n.Inputs[0])
			gL := locOf(n.Inputs[1])
			bL := locOf(n.Inputs[2])
			var addBDA uint64
			var addR memRange
			reads := []memRange{tRange(n.Inputs[0]), tRange(n.Inputs[1]), tRange(n.Inputs[2])}
			if n.AttrInt(attrFusedAdd, 0) != 0 && len(n.Inputs) >= 4 && n.Inputs[3] != "" {
				addBDA = locOf(n.Inputs[3]).bda
				addR = tRange(n.Inputs[3])
				reads = append(reads, addR)
			}
			pc := spirv.LayerNormPC{
				AddrX:     xL.bda,
				AddrGamma: gL.bda,
				AddrBeta:  bL.bda,
				AddrY:     outL.bda,
				Rows:      rows, D: D, Eps: n.AttrFloat("epsilon", 1e-5),
				AddrAdd: addBDA,
			}
			if prof != nil {
				addB := uint64(0)
				if addBDA != 0 {
					addB = uint64(outN) * 4
				}
				prof.SetDetail(fmt.Sprintf("ln[R=%d,D=%d]", rows, D), 0, uint64(outN)*8+uint64(D)*8+addB)
			}
			beforeDispatch(reads, []memRange{outR})
			if D == 512 && xL.bda%16 == 0 && gL.bda%16 == 0 && bL.bda%16 == 0 && outL.bda%16 == 0 && (addBDA == 0 || addBDA%16 == 0) {
				ctx.CmdBindDispatch(cb, p.layerNormV4D512W32, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), rows, 1, 1)
			} else {
				ctx.CmdBindDispatch(cb, p.layerNormW32, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), rows, 1, 1)
			}

		case "Softmax":
			xVI := si.Values[n.Inputs[0]]
			D := uint32(xVI.Shape[len(xVI.Shape)-1])
			rows := outN / D
			var maskBDA uint64
			var rowsPerMask uint32
			reads := []memRange{tRange(n.Inputs[0])}
			if n.AttrInt(attrFusedMask, 0) != 0 && len(n.Inputs) >= 2 && n.Inputs[1] != "" {
				maskVI := si.Values[n.Inputs[1]]
				maskBDA = locOf(n.Inputs[1]).bda
				maskRows := uint32(numElems(maskVI.Shape)) / D
				if maskRows > 0 {
					rowsPerMask = rows / maskRows
				}
				reads = append(reads, tRange(n.Inputs[1]))
			}
			pc := spirv.SoftmaxPC{
				AddrX: locOf(n.Inputs[0]).bda, AddrY: outL.bda, Rows: rows, D: D,
				AddrMask: maskBDA, RowsPerMask: rowsPerMask,
			}
			if prof != nil {
				maskB := uint64(0)
				if maskBDA != 0 {
					maskB = uint64(numElems(si.Values[n.Inputs[1]].Shape)) * 4
				}
				prof.SetDetail(fmt.Sprintf("softmax[R=%d,D=%d]", rows, D), 0, uint64(outN)*8+maskB)
			}
			beforeDispatch(reads, []memRange{outR})
			if D <= 128 {
				ctx.CmdBindDispatch(cb, p.softmaxD128W32, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), rows, 1, 1)
			} else {
				ctx.CmdBindDispatch(cb, p.softmax, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), rows, 1, 1)
			}

		case "Transpose":
			inVI := si.Values[n.Inputs[0]]
			if len(inVI.Shape) != 4 {
				return fmt.Errorf("unsupported Transpose rank %d in %q", len(inVI.Shape), n.Name)
			}
			perm := n.AttrInts("perm")
			inS := make([]uint32, 4)
			st := uint32(1)
			for i := 3; i >= 0; i-- {
				inS[i] = st
				st *= uint32(inVI.Shape[i])
			}
			var od, is [4]uint32
			for i := 0; i < 4; i++ {
				od[i] = uint32(outVI.Shape[i])
				is[i] = inS[perm[i]]
			}
			pc := spirv.Transpose4DPC{
				AddrIn: locOf(n.Inputs[0]).bda, AddrOut: outL.bda,
				Total: outN, OD: od, IS: is,
			}
			if prof != nil {
				prof.SetDetail(fmt.Sprintf("transpose[N=%d]", outN), 0, uint64(outN)*8)
			}
			beforeDispatch([]memRange{tRange(n.Inputs[0])}, []memRange{outR})
			ctx.CmdBindDispatch(cb, p.transpose, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (outN+255)/256, 1, 1)

		case "MatMul":
			aVI := si.Values[n.Inputs[0]]
			bVI := si.Values[n.Inputs[1]]
			M := uint32(aVI.Shape[len(aVI.Shape)-2])
			K := uint32(aVI.Shape[len(aVI.Shape)-1])
			N := uint32(bVI.Shape[len(bVI.Shape)-1])
			batch := outN / (M * N)
			var strideA, strideB uint32
			if len(aVI.Shape) >= 3 && uint32(numElems(aVI.Shape)) > M*K {
				strideA = M * K
			}
			if len(bVI.Shape) >= 3 && uint32(numElems(bVI.Shape)) > K*N {
				strideB = K * N
			}
			// Fold batch into M when B is 2D/broadcast (strideB == 0) and A is contiguous across batch.
			// Turns [B, 100, 512] x [512, 512] into [B*100, 512] x [512, 512], eliminating per-batch
			// M-tile padding waste and unlocking 128x128 CoopMat tiling.
			if batch > 1 && strideB == 0 && strideA == M*K {
				M *= batch
				batch = 1
				strideA = 0
			}
			var resBDA uint64
			var resR memRange
			if n.AttrInt(attrFusedRes, 0) != 0 && len(n.Inputs) >= 4 && n.Inputs[3] != "" {
				resBDA = locOf(n.Inputs[3]).bda
				resR = tRange(n.Inputs[3])
			}
			biasMode := uint32(0)
			biasBDA := s.weightBuf.BDA
			var biasR memRange
			if len(n.Inputs) >= 3 && n.Inputs[2] != "" {
				biasMode = 2
				biasBDA = locOf(n.Inputs[2]).bda
				biasR = tRange(n.Inputs[2])
			}
			if b8, ok8 := s.plan.wtFP8Locs[n.Inputs[1]]; ok8 && useCoop && p.hasCoopFP8 {
				kPad := uint32(alignUpInt(int(K), 64))
				nPad := uint32(alignUpInt(int(N), 16))
				batchA := uint32(1)
				if strideA > 0 {
					batchA = batch
				}
				addrA := s.scratchBuf.BDA
				szA := alignUp(uint64(batchA*M*kPad), alignBytes)
				addrScaleA := s.scratchBuf.BDA + szA
				szScaleA := uint64(batchA * M * 4)
				scrRA := rangeFor(s.scratchBuf, 0, uint64(batchA*M*kPad), false)
				scrScaleR := rangeFor(s.scratchBuf, szA, szScaleA, false)
				if !(castCache.valid && castCache.isFP8 && castCache.srcName == n.Inputs[0] &&
					castCache.rows == M && castCache.cols == K &&
					castCache.rowsPad == M && castCache.colsPad == kPad && castCache.batch == batchA) {
					if prof != nil {
						prof.SetDetail(fmt.Sprintf("cast_fp8[B=%d,M=%d,K=%d]", batchA, M, K), 0, uint64(batchA*M*K*4)+uint64(batchA*M*kPad)+szScaleA)
					}
					srcAR := tRange(n.Inputs[0])
					cpc := spirv.CastFP8RowPC{
						AddrSrc: locOf(n.Inputs[0]).bda, AddrDst: addrA, AddrScale: addrScaleA,
						Rows: M, Cols: K, ColsPad: kPad,
					}
					beforeDispatch([]memRange{srcAR}, []memRange{scrRA, scrScaleR})
					ctx.CmdBindDispatch(cb, p.castF32ToFP8Row, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), M, batchA, 1)
					castCache = castCacheEntry{
						valid: true, isFP8: true, srcName: n.Inputs[0], srcRange: srcAR,
						rows: M, cols: K, rowsPad: M, colsPad: kPad, batch: batchA,
						scrRange: scrRA, scrScaleR: scrScaleR, scaleAddr: addrScaleA,
					}
				}
				scB := s.plan.wtFP8ScaleLoc[n.Inputs[1]]
				strideA8 := uint32(0)
				if strideA > 0 {
					strideA8 = M * kPad
				}
				if prof != nil {
					flops := 2 * uint64(batch) * uint64(M) * uint64(N) * uint64(K)
					bytes := uint64(batchA*M*kPad) + uint64(kPad*nPad)*uint64(max(1, int(batch))) + 4*uint64(outN)
					if resBDA != 0 {
						bytes += 4 * uint64(outN)
					}
					prof.SetDetail(fmt.Sprintf("matmul_fp8[B=%d,M=%d,N=%d,K=%d]", batch, M, N, K), flops, bytes)
				}
				pc := spirv.CoopGEMMFP8PC{
					AddrA: addrA, AddrB: s.weightBuf.BDA + b8.offset,
					AddrBias: biasBDA, AddrC: outL.bda,
					M: M, N: N, KPad: kPad, NPad: nPad,
					StrideA: strideA8, StrideB: 0, StrideC: M * N,
					BiasMode: biasMode, ActMode: actMode,
					AddrRes: resBDA, AddrScaleA: addrScaleA, AddrScaleB: s.weightBuf.BDA + scB.offset,
					ScaleScalar: 1.0,
				}
				beforeDispatch([]memRange{scrRA, scrScaleR, biasR, resR}, []memRange{outR})
				wgs128x64 := ((N + 63) / 64) * ((M + 127) / 128) * batch
				wgs64x128 := ((N + 127) / 128) * ((M + 63) / 64) * batch
				if M >= 128 && N >= 64 && N%128 != 0 && N%64 == 0 && wgs128x64 >= 64 {
					ctx.CmdBindDispatch(cb, p.gemmCoopFP8_128x64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+63)/64, (M+127)/128, batch)
				} else if M >= 64 && N >= 128 && wgs64x128 >= 64 {
					ctx.CmdBindDispatch(cb, p.gemmCoopFP8_64x128, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+127)/128, (M+63)/64, batch)
				} else if M >= 128 && N >= 64 && wgs128x64 >= 32 {
					ctx.CmdBindDispatch(cb, p.gemmCoopFP8_128x64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+63)/64, (M+127)/128, batch)
				} else {
					ctx.CmdBindDispatch(cb, p.gemmCoopFP8_64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (N+63)/64, (M+63)/64, batch)
				}
			} else if useCoop {
				kPad := uint32(alignUpInt(int(K), 32))
				nPad := uint32(alignUpInt(int(N), 8))
				batchA := uint32(1)
				if strideA > 0 {
					batchA = batch
				}
				addrA := s.scratchBuf.BDA
				szA := uint64(batchA * M * kPad * 2)
				scrRA := rangeFor(s.scratchBuf, 0, szA, false)
				if tensorF16 != nil && tensorF16[n.Inputs[0]] && K == kPad {
					addrA = locOf(n.Inputs[0]).bda
					scrRA = tRange(n.Inputs[0])
					szA = 0
				} else if !(castCache.valid && !castCache.isFP8 && castCache.srcName == n.Inputs[0] &&
					castCache.rows == M && castCache.cols == K &&
					castCache.rowsPad == M && castCache.colsPad == kPad && castCache.batch == batchA) {
					if prof != nil {
						prof.SetDetail(fmt.Sprintf("cast_a[B=%d,M=%d,K=%d]", batchA, M, K), 0, uint64(batchA*M*K*4+batchA*M*kPad*2))
					}
					srcAR := tRange(n.Inputs[0])
					caPC := spirv.CastF16PadPC{
						AddrSrc: locOf(n.Inputs[0]).bda, AddrDst: addrA,
						Rows: M, Cols: K, RowsPad: M, ColsPad: kPad, Batch: batchA,
					}
					beforeDispatch([]memRange{srcAR}, []memRange{scrRA})
					if K%4 == 0 && kPad%8 == 0 && locOf(n.Inputs[0]).bda%16 == 0 && addrA%8 == 0 {
						ctx.CmdBindDispatch(cb, p.castF16PadV4, unsafe.Pointer(&caPC), uint32(unsafe.Sizeof(caPC)), (M*(kPad/4)+255)/256, batchA, 1)
					} else {
						ctx.CmdBindDispatch(cb, p.castF16Pad, unsafe.Pointer(&caPC), uint32(unsafe.Sizeof(caPC)), (M*(kPad/2)+255)/256, batchA, 1)
					}
					castCache = castCacheEntry{
						valid: true, isFP8: false, srcName: n.Inputs[0], srcRange: srcAR,
						rows: M, cols: K, rowsPad: M, colsPad: kPad, batch: batchA, scrRange: scrRA,
					}
				}

				var addrB uint64
				strideB16 := uint32(0)
				gemmReads := []memRange{scrRA, biasR, resR}
				if b16, ok := wtF16Locs[n.Inputs[1]]; ok {
					addrB = s.weightBuf.BDA + b16.offset
				} else {
					batchB := uint32(1)
					if strideB > 0 {
						batchB = batch
						strideB16 = kPad * nPad
					}
					offB := alignUp(szA, alignBytes)
					addrB = s.scratchBuf.BDA + offB
					szB := uint64(batchB * kPad * nPad * 2)
					scrRB := rangeFor(s.scratchBuf, offB, szB, false)
					if prof != nil {
						prof.SetDetail(fmt.Sprintf("cast_b[B=%d,K=%d,N=%d]", batchB, K, N), 0, uint64(batchB*K*N*4+batchB*kPad*nPad*2))
					}
					cbPC := spirv.CastF16PadPC{
						AddrSrc: locOf(n.Inputs[1]).bda, AddrDst: addrB,
						Rows: K, Cols: N, RowsPad: kPad, ColsPad: nPad, Batch: batchB,
					}
					beforeDispatch([]memRange{tRange(n.Inputs[1])}, []memRange{scrRB})
					if N%4 == 0 && nPad%8 == 0 && locOf(n.Inputs[1]).bda%16 == 0 && addrB%8 == 0 {
						ctx.CmdBindDispatch(cb, p.castF16PadV4, unsafe.Pointer(&cbPC), uint32(unsafe.Sizeof(cbPC)), (kPad*(nPad/4)+255)/256, batchB, 1)
					} else {
						ctx.CmdBindDispatch(cb, p.castF16Pad, unsafe.Pointer(&cbPC), uint32(unsafe.Sizeof(cbPC)), (kPad*(nPad/2)+255)/256, batchB, 1)
					}
					gemmReads = append(gemmReads, scrRB)
				}

				strideA16 := uint32(0)
				if strideA > 0 {
					strideA16 = M * kPad
				}
				if prof != nil {
					flops := 2 * uint64(batch) * uint64(M) * uint64(N) * uint64(K)
					bytes := 2*uint64(batchA*M*kPad) + 2*uint64(kPad*nPad)*uint64(max(1, int(batch))) + 4*uint64(outN)
					if resBDA != 0 {
						bytes += 4 * uint64(outN)
					}
					prof.SetDetail(fmt.Sprintf("matmul[B=%d,M=%d,N=%d,K=%d]", batch, M, N, K), flops, bytes)
				}
				emitCoopF16(addrA, addrB, biasBDA, outL.bda, resBDA, M, N, kPad, nPad, strideA16, strideB16, M*N, batch, biasMode, actMode, false, gemmReads, []memRange{outR})
			} else {
				if prof != nil {
					flops := 2 * uint64(batch) * uint64(M) * uint64(N) * uint64(K)
					bytes := 4 * uint64(numElems(aVI.Shape)+numElems(bVI.Shape)+int64(outN))
					if resBDA != 0 {
						bytes += 4 * uint64(outN)
					}
					prof.SetDetail(fmt.Sprintf("matmul[B=%d,M=%d,N=%d,K=%d]", batch, M, N, K), flops, bytes)
				}
				emitFP32GEMM(locOf(n.Inputs[0]).bda, locOf(n.Inputs[1]).bda, biasBDA, outL.bda, resBDA, M, N, K, strideA, strideB, M*N, batch, biasMode, actMode, []memRange{tRange(n.Inputs[0]), tRange(n.Inputs[1]), biasR, resR}, []memRange{outR})
			}

		case "SwiGLUSplit":
			halfDim := uint32(outVI.Shape[len(outVI.Shape)-1])
			rows := outN / halfDim
			outF16 := tensorF16 != nil && tensorF16[outName]
			spc := spirv.SwiGLUSplitPC{
				AddrSrc: locOf(n.Inputs[0]).bda, AddrDst: outL.bda,
				Rows: rows, HalfDim: halfDim,
			}
			if prof != nil {
				outB := uint64(outN) * 4
				if outF16 {
					outB = uint64(outN) * 2
				}
				prof.SetDetail(fmt.Sprintf("swiglu_split[R=%d,D=%d]", rows, halfDim), 0, uint64(outN)*8+outB)
			}
			beforeDispatch([]memRange{tRange(n.Inputs[0])}, []memRange{outR})
			pipe := p.swiGLUSplitV4
			if outF16 {
				pipe = p.swiGLUSplitV4F16
			}
			ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&spc), uint32(unsafe.Sizeof(spc)), (rows*(halfDim/4)+255)/256, 1, 1)

		case "FlashDiffAttn":
			B := uint32(outVI.Shape[0])
			S := uint32(outVI.Shape[1])
			H := uint32(n.AttrInt(attrDiffHeads, outVI.Shape[2]/32))
			lambda := n.AttrFloat(attrDiffLambda, 0)
			eps := n.AttrFloat(attrDiffEps, 1e-5)
			qL := locOf(n.Inputs[0])
			kL := locOf(n.Inputs[1])
			vL := locOf(n.Inputs[2])
			reads := []memRange{tRange(n.Inputs[0]), tRange(n.Inputs[1]), tRange(n.Inputs[2])}
			maskBDA := uint64(0)
			if len(n.Inputs) >= 4 && n.Inputs[3] != "" {
				maskBDA = locOf(n.Inputs[3]).bda
				reads = append(reads, tRange(n.Inputs[3]))
			}
			gL := locOf(n.Inputs[4])
			bL := locOf(n.Inputs[5])
			qCol := uint32(n.AttrInt(attrDiffQCol, 0))
			kCol := uint32(n.AttrInt(attrDiffKCol, 0))
			vCol := uint32(n.AttrInt(attrDiffVCol, 0))
			qStride := uint32(n.AttrInt(attrDiffQStride, 0))
			kStride := uint32(n.AttrInt(attrDiffKStride, 0))
			vStride := uint32(n.AttrInt(attrDiffVStride, 0))
			pc := spirv.FlashDiffAttnPC{
				AddrQ: qL.bda + uint64(qCol)*4, AddrK: kL.bda + uint64(kCol)*4, AddrV: vL.bda + uint64(vCol)*4, AddrMask: maskBDA,
				AddrGamma: gL.bda, AddrBeta: bL.bda, AddrOut: outL.bda,
				S: S, H: H, Lambda: lambda, Eps: eps, QScale: 1.0,
				QStride: qStride, KStride: kStride, VStride: vStride,
			}
			if prof != nil {
				// 2*B*H*S*S*(16+16) + 2*B*H*S*S*32 = 128*B*H*S*S FLOPs
				flops := 128 * uint64(B) * uint64(H) * uint64(S) * uint64(S)
				bytes := uint64(B) * uint64(S) * uint64(H) * 32 * 4 * 4
				if maskBDA != 0 {
					bytes += uint64(B) * uint64(S) * 4
				}
				prof.SetDetail(fmt.Sprintf("flash_diff_attn[B=%d,H=%d,S=%d]", B, H, S), flops, bytes)
			}
			beforeDispatch(reads, []memRange{outR})
			if useCoop && p.flashDiffAttnCoopF16 != nil {
				ctx.CmdBindDispatch(cb, p.flashDiffAttnCoopF16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (S+31)/32, H, B)
			} else {
				ctx.CmdBindDispatch(cb, p.flashDiffAttn, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (S+7)/8, H, B)
			}

		case "Mod":
			mVals, err := si.Constants[n.Inputs[1]].AsInt64()
			if err != nil {
				return fmt.Errorf("Mod divisor not constant in %q: %w", n.Name, err)
			}
			pc := spirv.ModI64PC{
				AddrIn: locOf(n.Inputs[0]).bda, AddrOut: outL.bda,
				N: outN, ModVal: uint64(mVals[0]),
			}
			if prof != nil {
				prof.SetDetail(fmt.Sprintf("mod[N=%d]", outN), 0, uint64(outN)*16)
			}
			beforeDispatch([]memRange{tRange(n.Inputs[0])}, []memRange{outR})
			ctx.CmdBindDispatch(cb, p.modI64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (outN+63)/64, 1, 1)

		case "Gather":
			dataVI := si.Values[n.Inputs[0]]
			idxName := n.Inputs[1]
			axis := int(n.AttrInt("axis", 0))
			if axis < 0 {
				axis += len(dataVI.Shape)
			}
			if cIdx, ok := si.Constants[idxName]; ok {
				idxs, err := cIdx.AsInt64()
				if err != nil || len(idxs) != 1 {
					return fmt.Errorf("unsupported constant Gather indices in %q", n.Name)
				}
				ix := idxs[0]
				if ix < 0 {
					ix += dataVI.Shape[axis]
				}
				outer := int64(1)
				for i := 0; i < axis; i++ {
					outer *= dataVI.Shape[i]
				}
				inner := int64(1)
				for i := axis + 1; i < len(dataVI.Shape); i++ {
					inner *= dataVI.Shape[i]
				}
				pc := spirv.GatherScalarAxisPC{
					AddrData: locOf(n.Inputs[0]).bda, AddrOut: outL.bda,
					Outer: uint32(outer), AxisDim: uint32(dataVI.Shape[axis]), Inner: uint32(inner), Idx: uint32(ix),
				}
				if prof != nil {
					prof.SetDetail(fmt.Sprintf("gather_sc[N=%d]", outN), 0, uint64(outN)*8)
				}
				beforeDispatch([]memRange{tRange(n.Inputs[0])}, []memRange{outR})
				ctx.CmdBindDispatch(cb, p.gatherSc, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (outN+255)/256, 1, 1)
			} else if axis == 0 && len(dataVI.Shape) == 2 {
				M := uint32(dataVI.Shape[0])
				D := uint32(dataVI.Shape[1])
				N := uint32(numElems(si.Values[idxName].Shape))
				pc := spirv.GatherAxis0I64PC{
					AddrTable: locOf(n.Inputs[0]).bda, AddrIndices: locOf(idxName).bda, AddrOut: outL.bda,
					N: N, D: D, M: M,
				}
				if prof != nil {
					prof.SetDetail(fmt.Sprintf("gather_a0[N=%d,D=%d]", N, D), 0, uint64(outN)*4+uint64(N)*8)
				}
				beforeDispatch([]memRange{tRange(n.Inputs[0]), tRange(idxName)}, []memRange{outR})
				ctx.CmdBindDispatch(cb, p.gatherA0, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (outN+255)/256, 1, 1)
			} else {
				return fmt.Errorf("unsupported dynamic Gather axis=%d shape=%v in %q", axis, dataVI.Shape, n.Name)
			}

		default:
			return fmt.Errorf("unsupported op %q in node %q", n.OpType, n.Name)
		}
	}
	return nil
}

// Run executes the pre-recorded command buffer with the supplied inputs ([]float32 or []int64)
// and returns copies of all model outputs as []float32.
func (s *Session) Run(inputs map[string]any) (map[string][]float32, error) {
	for name, b := range s.inputs {
		val, ok := inputs[name]
		if !ok {
			return nil, fmt.Errorf("missing input %q", name)
		}
		dst := unsafe.Slice((*byte)(unsafe.Add(s.stageInPtr, b.stageOff)), b.byteSize)
		switch v := val.(type) {
		case []float32:
			if uint64(len(v)*4) != b.byteSize {
				return nil, fmt.Errorf("input %q size mismatch: got %d bytes, want %d", name, len(v)*4, b.byteSize)
			}
			copy(dst, unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4))
		case []int64:
			if uint64(len(v)*8) != b.byteSize {
				return nil, fmt.Errorf("input %q size mismatch: got %d bytes, want %d", name, len(v)*8, b.byteSize)
			}
			copy(dst, unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*8))
		default:
			return nil, fmt.Errorf("input %q unsupported Go type %T", name, val)
		}
	}

	if err := s.ctx.SubmitAndWait(s.queueIdx, s.cb); err != nil {
		return nil, err
	}

	out := make(map[string][]float32, len(s.outOrder))
	for _, name := range s.outOrder {
		b := s.outputs[name]
		n := int(b.byteSize / 4)
		src := unsafe.Slice((*float32)(unsafe.Add(s.stageOutPtr, b.stageOff)), n)
		cp := make([]float32, n)
		copy(cp, src)
		out[name] = cp
	}
	return out, nil
}

// RunView executes the pre-recorded command buffer and returns zero-copy slices backed by stageOutBuf.
// The returned slices stay valid until the next Run/RunView/Close call on this session.
func (s *Session) RunView(inputs map[string]any) (map[string][]float32, error) {
	if err := s.copyInputs(inputs); err != nil {
		return nil, err
	}
	if err := s.ctx.SubmitAndWait(s.queueIdx, s.cb); err != nil {
		return nil, err
	}
	out := make(map[string][]float32, len(s.outOrder))
	for _, name := range s.outOrder {
		b := s.outputs[name]
		n := int(b.byteSize / 4)
		out[name] = unsafe.Slice((*float32)(unsafe.Add(s.stageOutPtr, b.stageOff)), n)
	}
	return out, nil
}

func (s *Session) copyInputs(inputs map[string]any) error {
	for name, b := range s.inputs {
		val, ok := inputs[name]
		if !ok {
			return fmt.Errorf("missing input %q", name)
		}
		dst := unsafe.Slice((*byte)(unsafe.Add(s.stageInPtr, b.stageOff)), b.byteSize)
		switch v := val.(type) {
		case []float32:
			if uint64(len(v)*4) != b.byteSize {
				return fmt.Errorf("input %q size mismatch: got %d bytes, want %d", name, len(v)*4, b.byteSize)
			}
			copy(dst, unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4))
		case []int64:
			if uint64(len(v)*8) != b.byteSize {
				return fmt.Errorf("input %q size mismatch: got %d bytes, want %d", name, len(v)*8, b.byteSize)
			}
			copy(dst, unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*8))
		default:
			return fmt.Errorf("input %q unsupported Go type %T", name, val)
		}
	}
	return nil
}

// RunProfiled executes the graph while recording 10 ns GPU dispatch timestamps and CPU copy/wait times.
// When prof is nil it falls back to Run with zero overhead.
func (s *Session) RunProfiled(prof *GPUProfiler, scope string, inputs map[string]any) (map[string][]float32, error) {
	return s.runProfiled(prof, scope, inputs, true)
}

// RunViewProfiled is the zero-copy variant of RunProfiled. Returned slices remain valid until the next call.
func (s *Session) RunViewProfiled(prof *GPUProfiler, scope string, inputs map[string]any) (map[string][]float32, error) {
	if prof == nil {
		return s.RunView(inputs)
	}
	return s.runProfiled(prof, scope, inputs, false)
}

func (s *Session) runProfiled(prof *GPUProfiler, scope string, inputs map[string]any, copyOut bool) (map[string][]float32, error) {
	if prof == nil {
		return s.Run(inputs)
	}
	if s.profCB == nil {
		var err error
		s.profCB, err = s.ctx.AllocCommandBuffer(s.pool)
		if err != nil {
			return nil, err
		}
	}

	tCopyIn := time.Now()
	if err := s.copyInputs(inputs); err != nil {
		return nil, err
	}
	prof.RecordCPU(scope, "CopyIn", float64(time.Since(tCopyIn).Nanoseconds())/1000.0)

	prevHook := s.ctx.Hook
	s.ctx.Hook = prof
	defer func() { s.ctx.Hook = prevHook }()

	tRec := time.Now()
	if err := s.ctx.BeginCmd(s.profCB, vk.CmdUsageOneTime); err != nil {
		return nil, err
	}
	prof.BeginCB(s.profCB, scope)

	for _, b := range s.inputs {
		prof.SetDetail(fmt.Sprintf("copyIn[%s]", b.name), 0, b.byteSize*2)
		s.ctx.CmdCopyBuffer(s.profCB, s.stageInBuf, b.stageOff, b.actBuf, b.actOffset, b.byteSize)
	}
	s.ctx.CmdBarrierAll(s.profCB)

	if err := s.recordBody(s.profCB, prof); err != nil {
		prof.EndCB(s.profCB)
		_ = s.ctx.EndCmd(s.profCB)
		return nil, err
	}

	s.ctx.CmdBarrierAll(s.profCB)
	for _, outName := range s.outOrder {
		b := s.outputs[outName]
		prof.SetDetail(fmt.Sprintf("copyOut[%s]", b.name), 0, b.byteSize*2)
		s.ctx.CmdCopyBuffer(s.profCB, b.actBuf, b.actOffset, s.stageOutBuf, b.stageOff, b.byteSize)
	}
	s.ctx.CmdBarrierAll(s.profCB)
	prof.EndCB(s.profCB)
	if err := s.ctx.EndCmd(s.profCB); err != nil {
		return nil, err
	}
	prof.RecordCPU(scope, "RecordCB", float64(time.Since(tRec).Nanoseconds())/1000.0)

	tSub := time.Now()
	if err := s.ctx.SubmitAndWait(s.queueIdx, s.profCB); err != nil {
		return nil, err
	}
	prof.RecordCPU(scope, "SubmitWait", float64(time.Since(tSub).Nanoseconds())/1000.0)

	if err := prof.Flush(); err != nil {
		return nil, err
	}

	tCopyOut := time.Now()
	out := make(map[string][]float32, len(s.outOrder))
	for _, name := range s.outOrder {
		b := s.outputs[name]
		n := int(b.byteSize / 4)
		src := unsafe.Slice((*float32)(unsafe.Add(s.stageOutPtr, b.stageOff)), n)
		if copyOut {
			cp := make([]float32, n)
			copy(cp, src)
			out[name] = cp
		} else {
			out[name] = src
		}
	}
	prof.RecordCPU(scope, "CopyOut", float64(time.Since(tCopyOut).Nanoseconds())/1000.0)
	return out, nil
}

// EnableTopK5 pre-records a fused command buffer that runs the graph followed by GPU
// SoftmaxTopK5 on the specified output tensors, reading back only the compact top-5 buffers.
// Standard Run/RunView command buffers remain untouched.
func (s *Session) EnableTopK5(outNames []string) error {
	if len(outNames) == 0 {
		return fmt.Errorf("EnableTopK5: empty outNames")
	}
	s.topKBindings = make(map[string]topKBinding, len(outNames))
	total := uint64(0)
	for _, name := range outNames {
		b, ok := s.outputs[name]
		if !ok {
			return fmt.Errorf("EnableTopK5: unknown output %q", name)
		}
		if len(b.shape) < 1 || b.dtype != onnx.DTypeFloat {
			return fmt.Errorf("EnableTopK5: unsupported output %q (dtype=%s shape=%v)", name, b.dtype, b.shape)
		}
		d := uint32(b.shape[len(b.shape)-1])
		rows := uint32(b.byteSize/4) / d
		idxOff := alignUp(total, alignBytes)
		total = idxOff + uint64(rows*5*4)
		probOff := alignUp(total, alignBytes)
		total = probOff + uint64(rows*5*4)
		s.topKBindings[name] = topKBinding{
			name:    name,
			rows:    rows,
			d:       d,
			srcBuf:  b.actBuf,
			srcOff:  b.actOffset,
			idxOff:  idxOff,
			probOff: probOff,
		}
	}
	allocSz := alignUp(total, alignBytes)
	var err error
	s.topKDevBuf, err = s.ctx.CreateBuffer(allocSz, vk.BufUsageTransferSrc|vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		return fmt.Errorf("EnableTopK5 create dev buf: %w", err)
	}
	s.topKStageBuf, err = allocHostCachedStage(s.ctx, allocSz)
	if err != nil {
		return fmt.Errorf("EnableTopK5 create stage buf: %w", err)
	}
	s.topKStagePtr, err = s.ctx.MapBuffer(s.topKStageBuf)
	if err != nil {
		return err
	}
	s.topKTotalSz = total
	s.topKOutNames = slices.Clone(outNames)

	s.topKCB, err = s.ctx.AllocCommandBuffer(s.pool)
	if err != nil {
		return err
	}
	if err := s.ctx.BeginCmd(s.topKCB, vk.CmdUsageSimultaneous); err != nil {
		return err
	}
	for _, inp := range s.plan.g.Inputs {
		b := s.inputs[inp.Name]
		s.ctx.CmdCopyBuffer(s.topKCB, s.stageInBuf, b.stageOff, b.actBuf, b.actOffset, b.byteSize)
	}
	s.ctx.CmdBarrierAll(s.topKCB)
	if err := s.recordBody(s.topKCB, nil); err != nil {
		return err
	}
	s.ctx.CmdBarrierCompute(s.topKCB)
	for _, name := range s.topKOutNames {
		kb := s.topKBindings[name]
		pc := spirv.SoftmaxTopK5PC{
			AddrIn:      kb.srcBuf.BDA + kb.srcOff,
			AddrOutIdx:  s.topKDevBuf.BDA + kb.idxOff,
			AddrOutProb: s.topKDevBuf.BDA + kb.probOff,
			Rows:        kb.rows,
			D:           kb.d,
		}
		s.ctx.CmdBindDispatch(s.topKCB, s.pipes.softmaxTopK5, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), kb.rows, 1, 1)
	}
	s.ctx.CmdBarrierAll(s.topKCB)
	s.ctx.CmdCopyBuffer(s.topKCB, s.topKDevBuf, 0, s.topKStageBuf, 0, total)
	s.ctx.CmdBarrierAll(s.topKCB)
	return s.ctx.EndCmd(s.topKCB)
}

func (s *Session) topKViews() map[string]TopK5Result {
	out := make(map[string]TopK5Result, len(s.topKOutNames))
	for _, name := range s.topKOutNames {
		kb := s.topKBindings[name]
		n := int(kb.rows * 5)
		out[name] = TopK5Result{
			Idx:  unsafe.Slice((*uint32)(unsafe.Add(s.topKStagePtr, kb.idxOff)), n),
			Prob: unsafe.Slice((*float32)(unsafe.Add(s.topKStagePtr, kb.probOff)), n),
		}
	}
	return out
}

// RunTopK5View executes the pre-recorded graph + GPU SoftmaxTopK5 command buffer
// and returns zero-copy slices backed by topKStageBuf.
func (s *Session) RunTopK5View(inputs map[string]any) (map[string]TopK5Result, error) {
	if s.topKCB == nil {
		return nil, fmt.Errorf("EnableTopK5 has not been called on this session")
	}
	if err := s.copyInputs(inputs); err != nil {
		return nil, err
	}
	if err := s.ctx.SubmitAndWait(s.queueIdx, s.topKCB); err != nil {
		return nil, err
	}
	return s.topKViews(), nil
}

// RunTopK5ViewProfiled is the GPU-profiled variant of RunTopK5View.
func (s *Session) RunTopK5ViewProfiled(prof *GPUProfiler, scope string, inputs map[string]any) (map[string]TopK5Result, error) {
	if prof == nil {
		return s.RunTopK5View(inputs)
	}
	if s.topKCB == nil {
		return nil, fmt.Errorf("EnableTopK5 has not been called on this session")
	}
	if s.topKProfCB == nil {
		var err error
		s.topKProfCB, err = s.ctx.AllocCommandBuffer(s.pool)
		if err != nil {
			return nil, err
		}
	}

	tCopyIn := time.Now()
	if err := s.copyInputs(inputs); err != nil {
		return nil, err
	}
	prof.RecordCPU(scope, "CopyIn", float64(time.Since(tCopyIn).Nanoseconds())/1000.0)

	prevHook := s.ctx.Hook
	s.ctx.Hook = prof
	defer func() { s.ctx.Hook = prevHook }()

	tRec := time.Now()
	if err := s.ctx.BeginCmd(s.topKProfCB, vk.CmdUsageOneTime); err != nil {
		return nil, err
	}
	prof.BeginCB(s.topKProfCB, scope)

	for _, b := range s.inputs {
		prof.SetDetail(fmt.Sprintf("copyIn[%s]", b.name), 0, b.byteSize*2)
		s.ctx.CmdCopyBuffer(s.topKProfCB, s.stageInBuf, b.stageOff, b.actBuf, b.actOffset, b.byteSize)
	}
	s.ctx.CmdBarrierAll(s.topKProfCB)
	if err := s.recordBody(s.topKProfCB, prof); err != nil {
		prof.EndCB(s.topKProfCB)
		_ = s.ctx.EndCmd(s.topKProfCB)
		return nil, err
	}
	s.ctx.CmdBarrierCompute(s.topKProfCB)
	for _, name := range s.topKOutNames {
		kb := s.topKBindings[name]
		prof.SetDetail(fmt.Sprintf("topk5[R=%d,D=%d]", kb.rows, kb.d), 0, uint64(kb.rows*kb.d*4+kb.rows*5*8))
		pc := spirv.SoftmaxTopK5PC{
			AddrIn:      kb.srcBuf.BDA + kb.srcOff,
			AddrOutIdx:  s.topKDevBuf.BDA + kb.idxOff,
			AddrOutProb: s.topKDevBuf.BDA + kb.probOff,
			Rows:        kb.rows,
			D:           kb.d,
		}
		s.ctx.CmdBindDispatch(s.topKProfCB, s.pipes.softmaxTopK5, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), kb.rows, 1, 1)
	}
	s.ctx.CmdBarrierAll(s.topKProfCB)
	prof.SetDetail("copyOut[topk5]", 0, s.topKTotalSz*2)
	s.ctx.CmdCopyBuffer(s.topKProfCB, s.topKDevBuf, 0, s.topKStageBuf, 0, s.topKTotalSz)
	s.ctx.CmdBarrierAll(s.topKProfCB)
	prof.EndCB(s.topKProfCB)
	if err := s.ctx.EndCmd(s.topKProfCB); err != nil {
		return nil, err
	}
	prof.RecordCPU(scope, "RecordCB", float64(time.Since(tRec).Nanoseconds())/1000.0)

	tSub := time.Now()
	if err := s.ctx.SubmitAndWait(s.queueIdx, s.topKProfCB); err != nil {
		return nil, err
	}
	prof.RecordCPU(scope, "SubmitWait", float64(time.Since(tSub).Nanoseconds())/1000.0)

	if err := prof.Flush(); err != nil {
		return nil, err
	}
	return s.topKViews(), nil
}

// EnableDetectorCompact pre-records a compact TextDetector command buffer that uploads
// raw uint8 BGR pixels (1.77 MB instead of 7.08 MB FP32), unpacks them on the GPU, runs
// TextDetector, compacts peak indices and feature vectors on the GPU, and reads back only
// heatmap + compact peaks (~1.89 MB instead of 16.22 MB).
func (s *Session) EnableDetectorCompact(maxPeaks uint32) error {
	if maxPeaks == 0 || maxPeaks > 1024 {
		return fmt.Errorf("EnableDetectorCompact: maxPeaks=%d out of range [1, 1024]", maxPeaks)
	}
	imgB, ok := s.inputs["image"]
	if !ok {
		return fmt.Errorf("EnableDetectorCompact: missing input %q", "image")
	}
	hmB, ok := s.outputs["heatmap"]
	if !ok {
		return fmt.Errorf("EnableDetectorCompact: missing output %q", "heatmap")
	}
	featB, ok := s.outputs["feature"]
	if !ok {
		return fmt.Errorf("EnableDetectorCompact: missing output %q", "feature")
	}
	if len(imgB.shape) != 4 || imgB.shape[0] < 1 || imgB.shape[1] != 3 {
		return fmt.Errorf("EnableDetectorCompact: unsupported image shape %v", imgB.shape)
	}
	if len(hmB.shape) != 4 || hmB.shape[0] != imgB.shape[0] || hmB.shape[1] != 10 {
		return fmt.Errorf("EnableDetectorCompact: unsupported heatmap shape %v", hmB.shape)
	}
	if len(featB.shape) != 4 || featB.shape[0] != imgB.shape[0] {
		return fmt.Errorf("EnableDetectorCompact: unsupported feature shape %v", featB.shape)
	}
	B := uint64(imgB.shape[0])
	numPix := uint32(imgB.shape[2] * imgB.shape[3])
	mapPlane := uint32(hmB.shape[2] * hmB.shape[3])
	featDim := uint32(featB.shape[1])
	if uint32(featB.shape[2]*featB.shape[3]) != mapPlane {
		return fmt.Errorf("EnableDetectorCompact: heatmap/feature spatial mismatch")
	}

	rawBGRBytes := uint64(numPix) * 3
	cutOffOff := alignUp(B*rawBGRBytes, 4)
	inCopySz := cutOffOff + 4
	lutOff := alignUp(inCopySz, alignBytes)
	inAllocSz := alignUp(lutOff+256*4, alignBytes)

	metaOff := uint64(0)
	idxOff := alignUp(8, alignBytes)
	featOff := alignUp(idxOff+uint64(maxPeaks)*4, alignBytes)
	regOff := alignUp(featOff+uint64(maxPeaks)*uint64(featDim)*4, alignBytes)
	peakSlotSz := alignUp(regOff+uint64(maxPeaks)*10*4, alignBytes)
	peakTotalSz := B * peakSlotSz

	hmTileBytes := hmB.byteSize / B
	lineSepBytes := uint64(2) * uint64(mapPlane) * 4
	hmStageOff := uint64(0)
	peakStageOff := alignUp(B*lineSepBytes, alignBytes)
	outAllocSz := alignUp(peakStageOff+peakTotalSz, alignBytes)

	var err error
	s.detInDevBuf, err = s.ctx.CreateBuffer(inAllocSz, vk.BufUsageTransferDst|vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		return fmt.Errorf("EnableDetectorCompact create in dev buf: %w", err)
	}
	s.detInStageBuf, err = s.ctx.CreateBuffer(inAllocSz, vk.BufUsageTransferSrc, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
	if err != nil {
		return fmt.Errorf("EnableDetectorCompact create in stage buf: %w", err)
	}
	s.detInStagePtr, err = s.ctx.MapBuffer(s.detInStageBuf)
	if err != nil {
		return err
	}
	// Upload the 256-entry exact float32(i)/255.0 LUT once into detInDevBuf+lutOff.
	lutSlice := unsafe.Slice((*float32)(unsafe.Add(s.detInStagePtr, lutOff)), 256)
	for i := 0; i < 256; i++ {
		lutSlice[i] = float32(i) / 255.0
	}
	{
		upCB, err := s.ctx.AllocCommandBuffer(s.pool)
		if err != nil {
			return err
		}
		if err := s.ctx.BeginCmd(upCB, vk.CmdUsageOneTime); err != nil {
			return err
		}
		s.ctx.CmdCopyBuffer(upCB, s.detInStageBuf, lutOff, s.detInDevBuf, lutOff, 256*4)
		s.ctx.CmdBarrierAll(upCB)
		if err := s.ctx.EndCmd(upCB); err != nil {
			return err
		}
		if err := s.ctx.SubmitAndWait(s.queueIdx, upCB); err != nil {
			return fmt.Errorf("EnableDetectorCompact upload LUT: %w", err)
		}
	}
	s.detPeakDevBuf, err = s.ctx.CreateBuffer(alignUp(peakTotalSz, alignBytes), vk.BufUsageTransferSrc|vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0)
	if err != nil {
		return fmt.Errorf("EnableDetectorCompact create peak dev buf: %w", err)
	}
	s.detOutStageBuf, err = allocHostCachedStage(s.ctx, outAllocSz)
	if err != nil {
		return fmt.Errorf("EnableDetectorCompact create out stage buf: %w", err)
	}
	s.detOutStagePtr, err = s.ctx.MapBuffer(s.detOutStageBuf)
	if err != nil {
		return err
	}

	s.detCompactMaxPeaks = maxPeaks
	s.detNumPix = numPix
	s.detMapPlane = mapPlane
	s.detFeatDim = featDim
	s.detRawBGRBytes = rawBGRBytes
	s.detCutOffOff = cutOffOff
	s.detLUTOff = lutOff
	s.detInCopySz = inCopySz
	s.detHMBytes = lineSepBytes
	s.detHMStageOff = hmStageOff
	s.detPeakStageOff = peakStageOff
	s.detMetaOff = metaOff
	s.detIdxOff = idxOff
	s.detFeatOff = featOff
	s.detRegOff = regOff
	s.detPeakTotalSz = peakTotalSz

	imgTileBytes := imgB.byteSize / B
	featTileBytes := featB.byteSize / B

	s.detCompactCB, err = s.ctx.AllocCommandBuffer(s.pool)
	if err != nil {
		return err
	}
	if err := s.ctx.BeginCmd(s.detCompactCB, vk.CmdUsageSimultaneous); err != nil {
		return err
	}
	s.ctx.CmdCopyBuffer(s.detCompactCB, s.detInStageBuf, 0, s.detInDevBuf, 0, s.detInCopySz)
	s.ctx.CmdBarrierAll(s.detCompactCB)

	for bi := uint64(0); bi < B; bi++ {
		upc := spirv.UnpackBGRU8PC{
			AddrSrcU8:  s.detInDevBuf.BDA + bi*rawBGRBytes,
			AddrDstF32: imgB.actBuf.BDA + imgB.actOffset + bi*imgTileBytes,
			AddrLUT:    s.detInDevBuf.BDA + s.detLUTOff,
			NumPix:     s.detNumPix,
		}
		s.ctx.CmdBindDispatch(s.detCompactCB, s.pipes.unpackBGRU8, unsafe.Pointer(&upc), uint32(unsafe.Sizeof(upc)), (s.detNumPix+255)/256, 1, 1)
	}
	s.ctx.CmdBarrierCompute(s.detCompactCB)

	if err := s.recordBody(s.detCompactCB, nil); err != nil {
		return err
	}
	s.ctx.CmdBarrierCompute(s.detCompactCB)

	for bi := uint64(0); bi < B; bi++ {
		ppc := spirv.PackDetPeaksPC{
			AddrHeatmap: hmB.actBuf.BDA + hmB.actOffset + bi*hmTileBytes,
			AddrFeature: featB.actBuf.BDA + featB.actOffset + bi*featTileBytes,
			AddrCutOff:  s.detInDevBuf.BDA + s.detCutOffOff,
			AddrOutMeta: s.detPeakDevBuf.BDA + bi*peakSlotSz + s.detMetaOff,
			AddrOutIdx:  s.detPeakDevBuf.BDA + bi*peakSlotSz + s.detIdxOff,
			AddrOutFeat: s.detPeakDevBuf.BDA + bi*peakSlotSz + s.detFeatOff,
			AddrOutReg:  s.detPeakDevBuf.BDA + bi*peakSlotSz + s.detRegOff,
			MapPlane:    s.detMapPlane,
			FeatDim:     s.detFeatDim,
			MaxPeaks:    s.detCompactMaxPeaks,
		}
		s.ctx.CmdBindDispatch(s.detCompactCB, s.pipes.packDetPeaks, unsafe.Pointer(&ppc), uint32(unsafe.Sizeof(ppc)), 1, 1, 1)
	}
	s.ctx.CmdBarrierAll(s.detCompactCB)
	lineSepSrcOff := uint64(4) * uint64(s.detMapPlane) * 4
	for bi := uint64(0); bi < B; bi++ {
		s.ctx.CmdCopyBuffer(s.detCompactCB, hmB.actBuf, hmB.actOffset+bi*hmTileBytes+lineSepSrcOff, s.detOutStageBuf, s.detHMStageOff+bi*s.detHMBytes, s.detHMBytes)
	}
	s.ctx.CmdCopyBuffer(s.detCompactCB, s.detPeakDevBuf, 0, s.detOutStageBuf, s.detPeakStageOff, s.detPeakTotalSz)
	s.ctx.CmdBarrierAll(s.detCompactCB)
	return s.ctx.EndCmd(s.detCompactCB)
}

func (s *Session) detCompactSlotView(bi int) DetectorCompactResult {
	B := uint64(max(1, s.BatchSize))
	peakSlotSz := s.detPeakTotalSz / B
	lineSep := unsafe.Slice((*float32)(unsafe.Add(s.detOutStagePtr, s.detHMStageOff+uint64(bi)*s.detHMBytes)), int(s.detHMBytes/4))
	peakBase := unsafe.Add(s.detOutStagePtr, s.detPeakStageOff+uint64(bi)*peakSlotSz)
	meta := unsafe.Slice((*uint32)(unsafe.Add(peakBase, s.detMetaOff)), 2)
	total := meta[0]
	stored := min(meta[1], s.detCompactMaxPeaks)
	idx := unsafe.Slice((*uint32)(unsafe.Add(peakBase, s.detIdxOff)), int(stored))
	feat := unsafe.Slice((*float32)(unsafe.Add(peakBase, s.detFeatOff)), int(stored*s.detFeatDim))
	hm := unsafe.Slice((*float32)(unsafe.Add(peakBase, s.detRegOff)), int(stored*10))
	return DetectorCompactResult{
		LineSep:    lineSep,
		TotalPeaks: total,
		PeakIdx:    idx,
		PeakFeat:   feat,
		PeakHM:     hm,
	}
}

func (s *Session) detCompactViews() DetectorCompactResult {
	return s.detCompactSlotView(0)
}

func (s *Session) copyDetCompactIn(bgrU8 []byte, cutOff float32) error {
	if uint64(len(bgrU8)) != s.detRawBGRBytes {
		return fmt.Errorf("RunDetectorCompactView: bgrU8 size=%d want=%d", len(bgrU8), s.detRawBGRBytes)
	}
	copy(unsafe.Slice((*byte)(s.detInStagePtr), len(bgrU8)), bgrU8)
	*(*float32)(unsafe.Add(s.detInStagePtr, s.detCutOffOff)) = cutOff
	return nil
}

func (s *Session) copyDetCompactBatchIn(bgrTiles [][]byte, cutOff float32) error {
	B := max(1, s.BatchSize)
	if len(bgrTiles) == 0 || len(bgrTiles) > B {
		return fmt.Errorf("RunDetectorCompactBatchView: got %d tiles, want 1..%d", len(bgrTiles), B)
	}
	for bi := 0; bi < B; bi++ {
		src := bgrTiles[0]
		if bi < len(bgrTiles) {
			src = bgrTiles[bi]
		}
		if uint64(len(src)) != s.detRawBGRBytes {
			return fmt.Errorf("RunDetectorCompactBatchView: tile[%d] size=%d want=%d", bi, len(src), s.detRawBGRBytes)
		}
		copy(unsafe.Slice((*byte)(unsafe.Add(s.detInStagePtr, uint64(bi)*s.detRawBGRBytes)), len(src)), src)
	}
	*(*float32)(unsafe.Add(s.detInStagePtr, s.detCutOffOff)) = cutOff
	return nil
}

// RunDetectorCompactBatchView executes the pre-recorded compact batched TextDetector command buffer
// for up to s.BatchSize tiles (repeating tile 0 for padding if len(bgrTiles) < BatchSize).
func (s *Session) RunDetectorCompactBatchView(bgrTiles [][]byte, cutOff float32) ([]DetectorCompactResult, error) {
	if s.detCompactCB == nil {
		return nil, fmt.Errorf("EnableDetectorCompact has not been called on this session")
	}
	if err := s.copyDetCompactBatchIn(bgrTiles, cutOff); err != nil {
		return nil, err
	}
	if err := s.ctx.SubmitAndWait(s.queueIdx, s.detCompactCB); err != nil {
		return nil, err
	}
	out := make([]DetectorCompactResult, len(bgrTiles))
	for i := range bgrTiles {
		out[i] = s.detCompactSlotView(i)
	}
	return out, nil
}

// RunDetectorCompactBatchViewProfiled is the GPU-profiled variant of RunDetectorCompactBatchView.
func (s *Session) RunDetectorCompactBatchViewProfiled(prof *GPUProfiler, scope string, bgrTiles [][]byte, cutOff float32) ([]DetectorCompactResult, error) {
	if prof == nil {
		return s.RunDetectorCompactBatchView(bgrTiles, cutOff)
	}
	if s.detCompactCB == nil {
		return nil, fmt.Errorf("EnableDetectorCompact has not been called on this session")
	}
	if s.detCompactProfCB == nil {
		var err error
		s.detCompactProfCB, err = s.ctx.AllocCommandBuffer(s.pool)
		if err != nil {
			return nil, err
		}
	}
	tCopyIn := time.Now()
	if err := s.copyDetCompactBatchIn(bgrTiles, cutOff); err != nil {
		return nil, err
	}
	prof.RecordCPU(scope, "CopyIn", float64(time.Since(tCopyIn).Nanoseconds())/1000.0)

	prevHook := s.ctx.Hook
	s.ctx.Hook = prof
	defer func() { s.ctx.Hook = prevHook }()

	tRec := time.Now()
	if err := s.ctx.BeginCmd(s.detCompactProfCB, vk.CmdUsageOneTime); err != nil {
		return nil, err
	}
	prof.BeginCB(s.detCompactProfCB, scope)

	prof.SetDetail("copyIn[bgr_u8]", 0, s.detInCopySz*2)
	s.ctx.CmdCopyBuffer(s.detCompactProfCB, s.detInStageBuf, 0, s.detInDevBuf, 0, s.detInCopySz)
	s.ctx.CmdBarrierAll(s.detCompactProfCB)

	imgB := s.inputs["image"]
	hmB := s.outputs["heatmap"]
	featB := s.outputs["feature"]
	B := uint64(max(1, s.BatchSize))
	imgTileBytes := imgB.byteSize / B
	hmTileBytes := hmB.byteSize / B
	featTileBytes := featB.byteSize / B
	peakSlotSz := s.detPeakTotalSz / B

	for bi := uint64(0); bi < B; bi++ {
		prof.SetDetail("unpack_bgr_u8", 0, s.detRawBGRBytes+imgTileBytes)
		upc := spirv.UnpackBGRU8PC{
			AddrSrcU8:  s.detInDevBuf.BDA + bi*s.detRawBGRBytes,
			AddrDstF32: imgB.actBuf.BDA + imgB.actOffset + bi*imgTileBytes,
			AddrLUT:    s.detInDevBuf.BDA + s.detLUTOff,
			NumPix:     s.detNumPix,
		}
		s.ctx.CmdBindDispatch(s.detCompactProfCB, s.pipes.unpackBGRU8, unsafe.Pointer(&upc), uint32(unsafe.Sizeof(upc)), (s.detNumPix+255)/256, 1, 1)
	}
	s.ctx.CmdBarrierCompute(s.detCompactProfCB)

	if err := s.recordBody(s.detCompactProfCB, prof); err != nil {
		prof.EndCB(s.detCompactProfCB)
		_ = s.ctx.EndCmd(s.detCompactProfCB)
		return nil, err
	}
	s.ctx.CmdBarrierCompute(s.detCompactProfCB)

	for bi := uint64(0); bi < B; bi++ {
		prof.SetDetail("pack_det_peaks", 0, uint64(s.detMapPlane)*4+peakSlotSz)
		ppc := spirv.PackDetPeaksPC{
			AddrHeatmap: hmB.actBuf.BDA + hmB.actOffset + bi*hmTileBytes,
			AddrFeature: featB.actBuf.BDA + featB.actOffset + bi*featTileBytes,
			AddrCutOff:  s.detInDevBuf.BDA + s.detCutOffOff,
			AddrOutMeta: s.detPeakDevBuf.BDA + bi*peakSlotSz + s.detMetaOff,
			AddrOutIdx:  s.detPeakDevBuf.BDA + bi*peakSlotSz + s.detIdxOff,
			AddrOutFeat: s.detPeakDevBuf.BDA + bi*peakSlotSz + s.detFeatOff,
			AddrOutReg:  s.detPeakDevBuf.BDA + bi*peakSlotSz + s.detRegOff,
			MapPlane:    s.detMapPlane,
			FeatDim:     s.detFeatDim,
			MaxPeaks:    s.detCompactMaxPeaks,
		}
		s.ctx.CmdBindDispatch(s.detCompactProfCB, s.pipes.packDetPeaks, unsafe.Pointer(&ppc), uint32(unsafe.Sizeof(ppc)), 1, 1, 1)
	}
	s.ctx.CmdBarrierAll(s.detCompactProfCB)
	prof.SetDetail("copyOut[linesep]", 0, B*s.detHMBytes*2)
	lineSepSrcOff := uint64(4) * uint64(s.detMapPlane) * 4
	for bi := uint64(0); bi < B; bi++ {
		s.ctx.CmdCopyBuffer(s.detCompactProfCB, hmB.actBuf, hmB.actOffset+bi*hmTileBytes+lineSepSrcOff, s.detOutStageBuf, s.detHMStageOff+bi*s.detHMBytes, s.detHMBytes)
	}
	prof.SetDetail("copyOut[peaks]", 0, s.detPeakTotalSz*2)
	s.ctx.CmdCopyBuffer(s.detCompactProfCB, s.detPeakDevBuf, 0, s.detOutStageBuf, s.detPeakStageOff, s.detPeakTotalSz)
	s.ctx.CmdBarrierAll(s.detCompactProfCB)
	prof.EndCB(s.detCompactProfCB)
	if err := s.ctx.EndCmd(s.detCompactProfCB); err != nil {
		return nil, err
	}
	prof.RecordCPU(scope, "RecordCB", float64(time.Since(tRec).Nanoseconds())/1000.0)

	tSub := time.Now()
	if err := s.ctx.SubmitAndWait(s.queueIdx, s.detCompactProfCB); err != nil {
		return nil, err
	}
	prof.RecordCPU(scope, "SubmitWait", float64(time.Since(tSub).Nanoseconds())/1000.0)

	if err := prof.Flush(); err != nil {
		return nil, err
	}
	out := make([]DetectorCompactResult, len(bgrTiles))
	for i := range bgrTiles {
		out[i] = s.detCompactSlotView(i)
	}
	return out, nil
}

// RunDetectorCompactView executes the pre-recorded compact TextDetector command buffer
// and returns zero-copy views backed by detOutStageBuf.
func (s *Session) RunDetectorCompactView(bgrU8 []byte, cutOff float32) (DetectorCompactResult, error) {
	if s.detCompactCB == nil {
		return DetectorCompactResult{}, fmt.Errorf("EnableDetectorCompact has not been called on this session")
	}
	if err := s.copyDetCompactIn(bgrU8, cutOff); err != nil {
		return DetectorCompactResult{}, err
	}
	if err := s.ctx.SubmitAndWait(s.queueIdx, s.detCompactCB); err != nil {
		return DetectorCompactResult{}, err
	}
	return s.detCompactViews(), nil
}

// RunDetectorCompactViewProfiled is the GPU-profiled variant of RunDetectorCompactView.
func (s *Session) RunDetectorCompactViewProfiled(prof *GPUProfiler, scope string, bgrU8 []byte, cutOff float32) (DetectorCompactResult, error) {
	res, err := s.RunDetectorCompactBatchViewProfiled(prof, scope, [][]byte{bgrU8}, cutOff)
	if err != nil {
		return DetectorCompactResult{}, err
	}
	return res[0], nil
}

// Close releases all Vulkan buffers and command pools owned by the session.
func (s *Session) Close() {
	if s == nil {
		return
	}
	if s.ctx != nil {
		if s.ownsWeights {
			_ = s.ctx.DeviceWaitIdle()
		} else {
			_ = s.ctx.QueueWaitIdle(s.queueIdx)
		}
		s.ctx.DestroyBuffer(s.detOutStageBuf)
		s.ctx.DestroyBuffer(s.detPeakDevBuf)
		s.ctx.DestroyBuffer(s.detInStageBuf)
		s.ctx.DestroyBuffer(s.detInDevBuf)
		s.ctx.DestroyBuffer(s.topKStageBuf)
		s.ctx.DestroyBuffer(s.topKDevBuf)
		s.ctx.DestroyBuffer(s.stageOutBuf)
		s.ctx.DestroyBuffer(s.stageInBuf)
		s.ctx.DestroyBuffer(s.scratchBuf)
		s.ctx.DestroyBuffer(s.actBuf)
		if s.ownsWeights {
			s.ctx.DestroyBuffer(s.weightBuf)
		}
		s.ctx.DestroyCommandPool(s.pool)
	}
	s.detOutStageBuf = nil
	s.detPeakDevBuf = nil
	s.detInStageBuf = nil
	s.detInDevBuf = nil
	s.topKStageBuf = nil
	s.topKDevBuf = nil
	s.stageOutBuf = nil
	s.stageInBuf = nil
	s.scratchBuf = nil
	s.actBuf = nil
	s.weightBuf = nil
	s.pool = nil
}
