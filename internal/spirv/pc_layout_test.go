package spirv

import (
	"fmt"
	"reflect"
	"strings"
	"testing"
)

type spvScalarType struct {
	kind  string // "int" or "float"
	width uint32 // bits
}

type spvPCField struct {
	offset uint32
	typ    spvScalarType
}

type spvPCLayout struct {
	fields []spvPCField
}

func extractPushConstantLayout(words []uint32) (spvPCLayout, error) {
	if len(words) < 5 {
		return spvPCLayout{}, fmt.Errorf("SPIR-V too short: %d words", len(words))
	}
	if words[0] != 0x07230203 {
		return spvPCLayout{}, fmt.Errorf("bad SPIR-V magic: 0x%08x", words[0])
	}

	types := make(map[uint32]spvScalarType)
	structs := make(map[uint32][]uint32)
	ptrs := make(map[uint32]struct {
		storage uint32
		pointee uint32
	})
	memberOffsets := make(map[uint32]map[uint32]uint32)
	var pcStructID uint32

	for i := 5; i < len(words); {
		hdr := words[i]
		wc := int(hdr >> 16)
		op := uint16(hdr & 0xFFFF)
		if wc <= 0 || i+wc > len(words) {
			return spvPCLayout{}, fmt.Errorf("invalid instruction word count %d at offset %d", wc, i)
		}
		ins := words[i : i+wc]
		i += wc

		switch op {
		case OpTypeInt:
			if len(ins) >= 4 {
				types[ins[1]] = spvScalarType{kind: "int", width: ins[2]}
			}
		case OpTypeFloat:
			if len(ins) >= 3 {
				types[ins[1]] = spvScalarType{kind: "float", width: ins[2]}
			}
		case OpTypeStruct:
			if len(ins) >= 2 {
				members := make([]uint32, len(ins)-2)
				copy(members, ins[2:])
				structs[ins[1]] = members
			}
		case OpTypePointer:
			if len(ins) >= 4 {
				ptrs[ins[1]] = struct {
					storage uint32
					pointee uint32
				}{storage: ins[2], pointee: ins[3]}
			}
		case OpMemberDecorate:
			if len(ins) >= 5 && ins[3] == DecOffset {
				if memberOffsets[ins[1]] == nil {
					memberOffsets[ins[1]] = make(map[uint32]uint32)
				}
				memberOffsets[ins[1]][ins[2]] = ins[4]
			}
		case OpVariable:
			if len(ins) >= 4 && ins[3] == StoragePushConstant {
				p, ok := ptrs[ins[1]]
				if !ok {
					return spvPCLayout{}, fmt.Errorf("missing pointer type %d for push constant var", ins[1])
				}
				if pcStructID != 0 && pcStructID != p.pointee {
					return spvPCLayout{}, fmt.Errorf("multiple push constant structs found: %d and %d", pcStructID, p.pointee)
				}
				pcStructID = p.pointee
			}
		}
	}

	if pcStructID == 0 {
		return spvPCLayout{}, fmt.Errorf("no StoragePushConstant variable found")
	}
	members, ok := structs[pcStructID]
	if !ok {
		return spvPCLayout{}, fmt.Errorf("push constant struct %d not defined", pcStructID)
	}
	offs := memberOffsets[pcStructID]
	out := spvPCLayout{fields: make([]spvPCField, len(members))}
	for idx, mid := range members {
		t, ok := types[mid]
		if !ok {
			return spvPCLayout{}, fmt.Errorf("unsupported/unknown push constant field %d type id %d", idx, mid)
		}
		off, ok := offs[uint32(idx)]
		if !ok {
			return spvPCLayout{}, fmt.Errorf("missing Offset decoration for push constant field %d", idx)
		}
		out.fields[idx] = spvPCField{offset: off, typ: t}
	}
	return out, nil
}

func goFieldToSPVScalar(t reflect.Type) (spvScalarType, error) {
	switch t.Kind() {
	case reflect.Uint32, reflect.Int32:
		return spvScalarType{kind: "int", width: 32}, nil
	case reflect.Uint64, reflect.Int64:
		return spvScalarType{kind: "int", width: 64}, nil
	case reflect.Float32:
		return spvScalarType{kind: "float", width: 32}, nil
	default:
		return spvScalarType{}, fmt.Errorf("unsupported Go PC field type %s", t)
	}
}

type flattenedGoField struct {
	name   string
	offset uintptr
	typ    reflect.Type
}

func flattenGoPCFields(rt reflect.Type, base uintptr, prefix string) ([]flattenedGoField, error) {
	var out []flattenedGoField
	for i := 0; i < rt.NumField(); i++ {
		f := rt.Field(i)
		if f.Name == "_" {
			continue
		}
		name := f.Name
		if prefix != "" {
			name = prefix + "." + f.Name
		}
		off := base + f.Offset
		switch f.Type.Kind() {
		case reflect.Struct:
			nested, err := flattenGoPCFields(f.Type, off, name)
			if err != nil {
				return nil, err
			}
			out = append(out, nested...)
		case reflect.Array:
			elemSize := f.Type.Elem().Size()
			for j := 0; j < f.Type.Len(); j++ {
				out = append(out, flattenedGoField{
					name:   fmt.Sprintf("%s[%d]", name, j),
					offset: off + uintptr(j)*elemSize,
					typ:    f.Type.Elem(),
				})
			}
		default:
			out = append(out, flattenedGoField{name: name, offset: off, typ: f.Type})
		}
	}
	return out, nil
}

func isPaddingFieldName(name string) bool {
	if idx := strings.LastIndexByte(name, '.'); idx >= 0 {
		name = name[idx+1:]
	}
	return name == "Pad" || strings.HasPrefix(name, "Pad")
}

func verifyPCMatchesSPIRV(t *testing.T, name string, words []uint32, sample any) {
	t.Helper()
	layout, err := extractPushConstantLayout(words)
	if err != nil {
		t.Fatalf("%s: extract push constant layout: %v", name, err)
	}
	rt := reflect.TypeOf(sample)
	if rt.Kind() != reflect.Struct {
		t.Fatalf("%s: sample must be struct, got %s", name, rt.Kind())
	}
	if size := rt.Size(); size%4 != 0 || size > 128 {
		t.Errorf("%s (%s): struct size %d must be multiple of 4 and <= 128 bytes", name, rt.Name(), size)
	}

	goFields, err := flattenGoPCFields(rt, 0, "")
	if err != nil {
		t.Fatalf("%s (%s): flatten fields: %v", name, rt.Name(), err)
	}
	byOffset := make(map[uint32]flattenedGoField, len(goFields))
	for _, gf := range goFields {
		byOffset[uint32(gf.offset)] = gf
	}
	matchedOffsets := make(map[uint32]bool, len(layout.fields))
	for i, sf := range layout.fields {
		gf, ok := byOffset[sf.offset]
		if !ok {
			t.Errorf("%s (%s): spirv field[%d] at offset %d has no matching Go field", name, rt.Name(), i, sf.offset)
			continue
		}
		matchedOffsets[sf.offset] = true
		wantType, err := goFieldToSPVScalar(gf.typ)
		if err != nil {
			t.Errorf("%s (%s.%s): %v", name, rt.Name(), gf.name, err)
			continue
		}
		if wantType != sf.typ {
			t.Errorf("%s (%s.%s): type mismatch at offset %d: spirv=%+v go=%+v", name, rt.Name(), gf.name, sf.offset, sf.typ, wantType)
		}
	}
	for _, gf := range goFields {
		if matchedOffsets[uint32(gf.offset)] {
			continue
		}
		if !isPaddingFieldName(gf.name) {
			t.Errorf("%s (%s.%s): Go field at offset %d is unused by SPIR-V push constant struct", name, rt.Name(), gf.name, gf.offset)
		}
	}
}

func TestPushConstantLayoutParity(t *testing.T) {
	cases := []struct {
		name   string
		build  func() []uint32
		sample any
	}{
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
		{"dw_conv3x3_t16", BuildDepthwiseConv3x3Tile16, DepthwiseConv3x3PC{}},
		{"dw_conv3x3_t24", BuildDepthwiseConv3x3Tile24, DepthwiseConv3x3PC{}},
		{"dw_conv3x3_t24_f16", BuildDepthwiseConv3x3Tile24F16, DepthwiseConv3x3PC{}},
		{"dw_conv3x3_t24_f16_mean", BuildDepthwiseConv3x3Tile24F16Mean, DepthwiseConv3x3MeanPC{}},
		{"channel_affine", BuildChannelAffine, ChannelAffinePC{}},
		{"channel_affine_v4", BuildChannelAffineVec4, ChannelAffinePC{}},
		{"channel_affine_v4_f16", BuildChannelAffineVec4F16, ChannelAffinePC{}},
		{"channel_affine_v4_out16", BuildChannelAffineVec4OutF16, ChannelAffinePC{}},
		{"reduce_mean_hw", BuildReduceMeanHW, ReduceMeanHWPC{}},
		{"reduce_mean_hw_v4", BuildReduceMeanHWVec4, ReduceMeanHWPC{}},
		{"reduce_mean_hw_v4_in16", BuildReduceMeanHWVec4InF16, ReduceMeanHWPC{}},
		{"resize_bilinear", BuildResizeBilinearAlignCorners, ResizePC{}},
		{"resize_bilinear_f16", BuildResizeBilinearAlignCornersF16, ResizePC{}},
		{"pad2d_constant", BuildPad2DConstant, Pad2DPC{}},
		{"maxpool_3x3", BuildMaxPool3x3, MaxPool3x3PC{}},
		{"softmax_last_axis", BuildSoftmaxLastAxis, SoftmaxPC{}},
		{"softmax_d128_w32", BuildSoftmaxLastAxisD128Wave32, SoftmaxPC{}},
		{"layernorm_w32", BuildLayerNormWave32, LayerNormPC{}},
		{"layernorm_v4_d512_w32", BuildLayerNormVec4D512Wave32, LayerNormPC{}},
		{"transpose_4d", BuildTranspose4D, Transpose4DPC{}},
		{"mod_i64", BuildModI64, ModI64PC{}},
		{"gather_axis0_i64", BuildGatherAxis0I64, GatherAxis0I64PC{}},
		{"gather_scalar_axis", BuildGatherScalarAxis, GatherScalarAxisPC{}},
		{"contig_add", func() []uint32 { return BuildContiguousBinOp("add") }, ContigBinPC{}},
		{"contig_sub", func() []uint32 { return BuildContiguousBinOp("sub") }, ContigBinPC{}},
		{"contig_mul", func() []uint32 { return BuildContiguousBinOp("mul") }, ContigBinPC{}},
		{"contig_div", func() []uint32 { return BuildContiguousBinOp("div") }, ContigBinPC{}},
		{"contig_add_v4", func() []uint32 { return BuildContiguousBinOpVec4("add") }, ContigBinPC{}},
		{"contig_mul_v4", func() []uint32 { return BuildContiguousBinOpVec4("mul") }, ContigBinPC{}},
		{"add_bcast_inner_v4", BuildBroadcastInnerAddVec4, BcastInnerAddV4PC{}},
		{"channel_mul", BuildChannelMul, ChannelMulPC{}},
		{"channel_mul_v4", BuildChannelMulVec4, ChannelMulPC{}},
		{"channel_mul_v4_f16", BuildChannelMulVec4F16, ChannelMulPC{}},
		{"fast_copy", BuildFastCopy, FastCopyPC{}},
		{"fast_copy_v4", BuildFastCopyVec4, FastCopyPC{}},
		{"softmax_topk5", BuildSoftmaxTopK5, SoftmaxTopK5PC{}},
		{"unpack_bgr_u8", BuildUnpackBGRU8ToCHWF32, UnpackBGRU8PC{}},
		{"pack_det_peaks", BuildPackDetectorPeaks, PackDetPeaksPC{}},
		{"cast_f32_to_f16_pad", BuildCastF32ToF16Pad, CastF16PadPC{}},
		{"cast_f32_to_f16_pad_v4", BuildCastF32ToF16PadVec4, CastF16PadPC{}},
		{"coop_gemm_f16_64", BuildCoopGEMMF16xF16_64x64, CoopGEMMF16PC{}},
		{"coop_gemm_f16_128", BuildCoopGEMMF16xF16_128x128, CoopGEMMF16PC{}},
		{"coop_gemm_f16_128x64", BuildCoopGEMMF16xF16_128x64, CoopGEMMF16PC{}},
		{"coop_gemm_f16_64x128", BuildCoopGEMMF16xF16_64x128, CoopGEMMF16PC{}},
		{"coop_gemm_f16_64_f16", BuildCoopGEMMF16xF16_64x64_OutF16, CoopGEMMF16PC{}},
		{"coop_gemm_f16_64x128_f16", BuildCoopGEMMF16xF16_64x128_OutF16, CoopGEMMF16PC{}},
		{"coop_gemm_f16_128_f16", BuildCoopGEMMF16xF16_128x128_OutF16, CoopGEMMF16PC{}},
		{"coop_gemm_f16_64_f16_epi", BuildCoopGEMMF16xF16_64x64_OutF16Epi, CoopGEMMF16PC{}},
		{"coop_gemm_f16_128_f16_epi", BuildCoopGEMMF16xF16_128x128_OutF16Epi, CoopGEMMF16PC{}},
		{"coop_gemm_f16_128x64_f16_epi", BuildCoopGEMMF16xF16_128x64_OutF16Epi, CoopGEMMF16PC{}},
		{"coop_gemm_f16_64x128_f16_epi", BuildCoopGEMMF16xF16_64x128_OutF16Epi, CoopGEMMF16PC{}},
		{"coop_gemm_f16_sk_64", BuildCoopGEMMF16xF16SplitK_64x64, CoopGEMMF16PC{}},
		{"coop_gemm_f16_sk_64_inscale", BuildCoopGEMMF16xF16SplitK_64x64_InScale, CoopGEMMF16PC{}},
		{"row_gemv_f16", BuildRowGEMVF16, RowGEMVF16PC{}},
		{"gemv", BuildGEMV, GEMVPC{}},
		{"gemv_v4", BuildGEMVVec4, GEMVPC{}},
		{"gemv_v4_w32", BuildGEMVVec4Wave32, GEMVPC{}},
		{"gemv_v4_f16", BuildGEMVVec4F16, GEMVPC{}},
		{"gemv_v4_w32_f16", BuildGEMVVec4Wave32F16, GEMVPC{}},
		{"cast_f32_to_fp8_row", BuildCastF32ToFP8PerRow, CastFP8RowPC{}},
		{"coop_gemm_fp8_64", BuildCoopGEMMFP8xFP8_64x64, CoopGEMMFP8PC{}},
		{"coop_gemm_fp8_128x64", BuildCoopGEMMFP8xFP8_128x64, CoopGEMMFP8PC{}},
		{"coop_gemm_fp8_64x128", BuildCoopGEMMFP8xFP8_64x128, CoopGEMMFP8PC{}},
		{"conv3x3_f16_32x128", BuildImplicitConv3x3F16_32x128, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_32x128_f16", BuildImplicitConv3x3F16_32x128_F16, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_64", BuildImplicitConv3x3F16_64, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_128", BuildImplicitConv3x3F16_128, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_64x128", BuildImplicitConv3x3F16_64x128, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_96x128", BuildImplicitConv3x3F16_96x128, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_64_out16", BuildImplicitConv3x3F16_64_OutF16, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_64_f16", BuildImplicitConv3x3F16_64_F16, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_128_f16", BuildImplicitConv3x3F16_128_F16, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_64x128_f16", BuildImplicitConv3x3F16_64x128_F16, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_96x128_f16", BuildImplicitConv3x3F16_96x128_F16, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_sk_64", BuildImplicitConv3x3F16SplitK_64, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_sk_128", BuildImplicitConv3x3F16SplitK_128, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_sk_64x128", BuildImplicitConv3x3F16SplitK_64x128, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_sk_64_in16", BuildImplicitConv3x3F16SplitK_64_InF16, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_sk_128_in16", BuildImplicitConv3x3F16SplitK_128_InF16, ImplicitConv3x3F16PC{}},
		{"conv3x3_f16_sk_64x128_in16", BuildImplicitConv3x3F16SplitK_64x128_InF16, ImplicitConv3x3F16PC{}},
		{"reduce_splitk", BuildReduceSplitK, ReduceSplitKPC{}},
		{"reduce_splitk_v4", BuildReduceSplitKVec4, ReduceSplitKPC{}},
		{"reduce_splitk_v4_f16", BuildReduceSplitKVec4F16, ReduceSplitKPC{}},
		{"conv3x3_smallm", BuildDirectConv3x3SmallM, ImplicitConv3x3F16PC{}},
		{"conv3x3_smallm_t16", BuildDirectConv3x3SmallMTile16, ImplicitConv3x3F16PC{}},
		{"conv3x3_smallm_t8_in16", BuildDirectConv3x3SmallMTile8InF16, ImplicitConv3x3F16PC{}},
		{"flash_diff_attn", BuildFlashDiffAttn, FlashDiffAttnPC{}},
		{"flash_diff_attn_coop_f16", BuildFlashDiffAttnCoopF16, FlashDiffAttnPC{}},
		{"swiglu_split_v4", func() []uint32 { return BuildSwiGLUSplitVec4(false) }, SwiGLUSplitPC{}},
		{"swiglu_split_v4_f16", func() []uint32 { return BuildSwiGLUSplitVec4(true) }, SwiGLUSplitPC{}},
		{"winograd_in_f2x2", BuildWinogradInF2x2, WinogradInF2x2PC{}},
		{"winograd_in_f2x2_in16", BuildWinogradInF2x2InF16, WinogradInF2x2PC{}},
		{"winograd_out_f2x2", BuildWinogradOutF2x2, WinogradOutF2x2PC{}},
		{"winograd_out_f2x2_out16", BuildWinogradOutF2x2OutF16, WinogradOutF2x2PC{}},
		{"winograd_in_f4x4", BuildWinogradInF4x4, WinogradInF2x2PC{}},
		{"winograd_in_f4x4_in16", BuildWinogradInF4x4InF16, WinogradInF2x2PC{}},
		{"winograd_out_f4x4", BuildWinogradOutF4x4, WinogradOutF2x2PC{}},
		{"winograd_out_f4x4_out16", BuildWinogradOutF4x4OutF16, WinogradOutF2x2PC{}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			verifyPCMatchesSPIRV(t, tc.name, tc.build(), tc.sample)
		})
	}
}
