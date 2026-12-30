package engine

import (
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/sasasin/ftcn-ocr/internal/spirv"
	"github.com/sasasin/ftcn-ocr/internal/vk"
)

func f32ToF16Bits(f float32) uint16 {
	b := math.Float32bits(f)
	sign := (b >> 16) & 0x8000
	exp := int((b>>23)&0xff) - 127 + 15
	mant := b & 0x7fffff
	if exp <= 0 {
		return uint16(sign)
	}
	if exp >= 31 {
		return uint16(sign | 0x7bff)
	}
	// Round-to-nearest-even.
	lsb := (mant >> 13) & 1
	mant += 0xfff + lsb
	if mant >= 0x800000 {
		mant = 0
		exp++
		if exp >= 31 {
			return uint16(sign | 0x7bff)
		}
	}
	return uint16(sign | (uint32(exp) << 10) | (mant >> 13))
}

func f16BitsToF32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32((h >> 10) & 0x1f)
	mant := uint32(h & 0x3ff)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		for mant&0x400 == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= 0x3ff
		return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 13))
	case 31:
		return math.Float32frombits(sign | 0x7f800000 | (mant << 13))
	default:
		return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 13))
	}
}

func packF32ToF16Bytes(src []float32) []byte {
	out := make([]byte, len(src)*2)
	for i, v := range src {
		h := f32ToF16Bits(v)
		out[i*2] = byte(h)
		out[i*2+1] = byte(h >> 8)
	}
	return out
}

func unpackF16BytesToF32(b []byte) []float32 {
	n := len(b) / 2
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		h := uint16(b[i*2]) | (uint16(b[i*2+1]) << 8)
		out[i] = f16BitsToF32(h)
	}
	return out
}

func f32ToBytes(src []float32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(&src[0])), len(src)*4)
}

func maxDiff(a, b []float32) float64 {
	m := 0.0
	for i := range a {
		d := math.Abs(float64(a[i] - b[i]))
		if math.IsNaN(d) || d > m {
			m = d
		}
	}
	return m
}

func TestF16IntermediateKernelsMatchFP32(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short mode")
	}
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()
	if !SupportsCoopF16(ctx) {
		t.Skip("CoopF16 not supported")
	}
	p, err := NewPipelines(ctx)
	if err != nil {
		t.Fatalf("NewPipelines: %v", err)
	}
	defer p.Close()
	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyCommandPool(pool)

	uploadBuf := func(data []byte) *vk.Buffer {
		sz := alignUp(uint64(max(len(data), 16)), 256)
		b, err := ctx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			t.Fatal(err)
		}
		ptr, err := ctx.MapBuffer(b)
		if err != nil {
			t.Fatal(err)
		}
		copy(unsafe.Slice((*byte)(ptr), len(data)), data)
		return b
	}
	zeroBuf := func(nBytes uint64) *vk.Buffer {
		sz := alignUp(max(nBytes, 16), 256)
		b, err := ctx.CreateBuffer(sz, vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	readBytes := func(b *vk.Buffer, n int) []byte {
		ptr, err := ctx.MapBuffer(b)
		if err != nil {
			t.Fatal(err)
		}
		out := make([]byte, n)
		copy(out, unsafe.Slice((*byte)(ptr), n))
		return out
	}
	run := func(pipe *vk.ComputePipeline, pc unsafe.Pointer, pcSz uint32, gx, gy, gz uint32) {
		cb, err := ctx.AllocCommandBuffer(pool)
		if err != nil {
			t.Fatal(err)
		}
		if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
			t.Fatal(err)
		}
		ctx.CmdBindDispatch(cb, pipe, pc, pcSz, gx, gy, gz)
		ctx.CmdBarrierAll(cb)
		if err := ctx.EndCmd(cb); err != nil {
			t.Fatal(err)
		}
		if err := ctx.SubmitAndWait(0, cb); err != nil {
			t.Fatal(err)
		}
	}

	rng := rand.New(rand.NewSource(42))
	randF32 := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.Float64()*2 - 1)
		}
		return s
	}

	t.Run("ChannelMulVec4F16", func(t *testing.T) {
		const C, HW = 32, 576
		x := randF32(C * HW)
		sc := randF32(C)
		xb := uploadBuf(packF32ToF16Bytes(x))
		sb := uploadBuf(f32ToBytes(sc))
		yb := zeroBuf(C * HW * 2)
		defer ctx.DestroyBuffer(xb)
		defer ctx.DestroyBuffer(sb)
		defer ctx.DestroyBuffer(yb)
		pc := spirv.ChannelMulPC{AddrX: xb.BDA, AddrScale: sb.BDA, AddrY: yb.BDA, C: C, HW: HW}
		run(p.chanMulV4F16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (HW/8+255)/256, C, 1)
		got := unpackF16BytesToF32(readBytes(yb, C*HW*2))
		want := make([]float32, C*HW)
		for c := 0; c < C; c++ {
			for i := 0; i < HW; i++ {
				want[c*HW+i] = x[c*HW+i] * sc[c]
			}
		}
		if d := maxDiff(got, want); d > 2e-3 {
			t.Fatalf("chan_mul_v4_f16 max_diff=%g", d)
		}
	})

	t.Run("ChannelAffineVec4OutF16", func(t *testing.T) {
		const C, HW = 32, 576
		x := randF32(C * HW)
		sc := randF32(C)
		bi := randF32(C)
		xb := uploadBuf(f32ToBytes(x))
		sb := uploadBuf(f32ToBytes(sc))
		bb := uploadBuf(f32ToBytes(bi))
		yb := zeroBuf(C * HW * 2)
		defer ctx.DestroyBuffer(xb)
		defer ctx.DestroyBuffer(sb)
		defer ctx.DestroyBuffer(bb)
		defer ctx.DestroyBuffer(yb)
		pc := spirv.ChannelAffinePC{AddrX: xb.BDA, AddrScale: sb.BDA, AddrBias: bb.BDA, AddrY: yb.BDA, C: C, HW: HW, ActMode: spirv.ActGELU}
		run(p.chanAffineV4Out16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (HW/4+255)/256, C, 1)
		got := unpackF16BytesToF32(readBytes(yb, C*HW*2))
		want := make([]float32, C*HW)
		for c := 0; c < C; c++ {
			for i := 0; i < HW; i++ {
				v := x[c*HW+i]*sc[c] + bi[c]
				want[c*HW+i] = v * 0.5 * (1 + float32(math.Erf(float64(v)/math.Sqrt2)))
			}
		}
		if d := maxDiff(got, want); d > 2e-3 {
			t.Fatalf("chan_affine_v4_out16 max_diff=%g", d)
		}
	})

	t.Run("ChannelAffineVec4F16", func(t *testing.T) {
		const C, HW = 32, 576
		x := randF32(C * HW)
		sc := randF32(C)
		bi := randF32(C)
		xb := uploadBuf(packF32ToF16Bytes(x))
		sb := uploadBuf(f32ToBytes(sc))
		bb := uploadBuf(f32ToBytes(bi))
		yb := zeroBuf(C * HW * 2)
		defer ctx.DestroyBuffer(xb)
		defer ctx.DestroyBuffer(sb)
		defer ctx.DestroyBuffer(bb)
		defer ctx.DestroyBuffer(yb)
		pc := spirv.ChannelAffinePC{AddrX: xb.BDA, AddrScale: sb.BDA, AddrBias: bb.BDA, AddrY: yb.BDA, C: C, HW: HW, ActMode: spirv.ActSiLU}
		run(p.chanAffineV4F16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (HW/8+255)/256, C, 1)
		got := unpackF16BytesToF32(readBytes(yb, C*HW*2))
		want := make([]float32, C*HW)
		for c := 0; c < C; c++ {
			for i := 0; i < HW; i++ {
				v := x[c*HW+i]*sc[c] + bi[c]
				want[c*HW+i] = v / (1 + float32(math.Exp(float64(-v))))
			}
		}
		if d := maxDiff(got, want); d > 2e-3 {
			t.Fatalf("chan_affine_v4_f16 max_diff=%g", d)
		}
	})

	t.Run("ReduceMeanHWVec4InF16", func(t *testing.T) {
		const C, HW = 64, 576
		x := randF32(C * HW)
		xb := uploadBuf(packF32ToF16Bytes(x))
		yb := zeroBuf(C * 4)
		defer ctx.DestroyBuffer(xb)
		defer ctx.DestroyBuffer(yb)
		pc := spirv.ReduceMeanHWPC{AddrX: xb.BDA, AddrY: yb.BDA, C: C, HW: HW}
		run(p.reduceMeanV4In16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), C, 1, 1)
		raw := readBytes(yb, C*4)
		got := unsafe.Slice((*float32)(unsafe.Pointer(&raw[0])), C)
		want := make([]float32, C)
		for c := 0; c < C; c++ {
			s := 0.0
			for i := 0; i < HW; i++ {
				s += float64(x[c*HW+i])
			}
			want[c] = float32(s / float64(HW))
		}
		if d := maxDiff(got, want); d > 1e-3 {
			t.Fatalf("reduce_mean_hw_v4_in16 max_diff=%g", d)
		}
	})

	t.Run("ResizeBilinearF16", func(t *testing.T) {
		const C, iH, iW, oH, oW = 16, 24, 24, 48, 48
		x := randF32(C * iH * iW)
		xb := uploadBuf(packF32ToF16Bytes(x))
		yb := zeroBuf(C * oH * oW * 2)
		xb32 := uploadBuf(f32ToBytes(x))
		yb32 := zeroBuf(C * oH * oW * 4)
		defer ctx.DestroyBuffer(xb)
		defer ctx.DestroyBuffer(yb)
		defer ctx.DestroyBuffer(xb32)
		defer ctx.DestroyBuffer(yb32)
		pc := spirv.ResizePC{AddrX: xb.BDA, AddrY: yb.BDA, C: C, IH: iH, IW: iW, OH: oH, OW: oW}
		run(p.resizeF16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), ((oW/2)+15)/16, (oH+15)/16, C)
		pc32 := spirv.ResizePC{AddrX: xb32.BDA, AddrY: yb32.BDA, C: C, IH: iH, IW: iW, OH: oH, OW: oW}
		run(p.resize, unsafe.Pointer(&pc32), uint32(unsafe.Sizeof(pc32)), (oW+15)/16, (oH+15)/16, C)
		got := unpackF16BytesToF32(readBytes(yb, C*oH*oW*2))
		raw32 := readBytes(yb32, C*oH*oW*4)
		want := unsafe.Slice((*float32)(unsafe.Pointer(&raw32[0])), C*oH*oW)
		if d := maxDiff(got, want); d > 2e-3 {
			t.Fatalf("resize_f16 max_diff=%g", d)
		}
	})

	t.Run("DWConv3x3Tile24F16", func(t *testing.T) {
		const C, H, W = 16, 48, 48
		x := randF32(C * H * W)
		w := randF32(C * 9)
		bi := randF32(C)
		xb := uploadBuf(packF32ToF16Bytes(x))
		xb32 := uploadBuf(f32ToBytes(x))
		wb := uploadBuf(f32ToBytes(w))
		bb := uploadBuf(f32ToBytes(bi))
		yb := zeroBuf(C * H * W * 2)
		yb32 := zeroBuf(C * H * W * 4)
		defer ctx.DestroyBuffer(xb)
		defer ctx.DestroyBuffer(xb32)
		defer ctx.DestroyBuffer(wb)
		defer ctx.DestroyBuffer(bb)
		defer ctx.DestroyBuffer(yb)
		defer ctx.DestroyBuffer(yb32)
		pc := spirv.DepthwiseConv3x3PC{AddrX: xb.BDA, AddrW: wb.BDA, AddrBias: bb.BDA, AddrY: yb.BDA, C: C, IH: H, IW: W, OH: H, OW: W, Stride: 1, Pad: 1, HasBias: 1, ActMode: spirv.ActSiLU}
		run(p.dwConv3x3Tile24F16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (W+23)/24, (H+23)/24, C)
		pc32 := pc
		pc32.AddrX, pc32.AddrY = xb32.BDA, yb32.BDA
		run(p.dwConv3x3Tile24, unsafe.Pointer(&pc32), uint32(unsafe.Sizeof(pc32)), (W+23)/24, (H+23)/24, C)
		got := unpackF16BytesToF32(readBytes(yb, C*H*W*2))
		raw32 := readBytes(yb32, C*H*W*4)
		want := unsafe.Slice((*float32)(unsafe.Pointer(&raw32[0])), C*H*W)
		if d := maxDiff(got, want); d > 5e-3 {
			t.Fatalf("dw_conv3x3_t24_f16 max_diff=%g", d)
		}
	})

	t.Run("ReduceSplitKVec4F16", func(t *testing.T) {
		const cout, oHW, sk = 16, 64, 4
		part := randF32(sk * cout * oHW)
		bi := randF32(cout)
		res := randF32(cout * oHW)
		pb := uploadBuf(f32ToBytes(part))
		bb := uploadBuf(f32ToBytes(bi))
		rb := uploadBuf(packF32ToF16Bytes(res))
		rb32 := uploadBuf(f32ToBytes(res))
		yb := zeroBuf(cout * oHW * 2)
		yb32 := zeroBuf(cout * oHW * 4)
		defer ctx.DestroyBuffer(pb)
		defer ctx.DestroyBuffer(bb)
		defer ctx.DestroyBuffer(rb)
		defer ctx.DestroyBuffer(rb32)
		defer ctx.DestroyBuffer(yb)
		defer ctx.DestroyBuffer(yb32)
		pc := spirv.ReduceSplitKPC{AddrPartial: pb.BDA, AddrBias: bb.BDA, AddrY: yb.BDA, Cout: cout, OHW: oHW, SplitK: sk, HasBias: 1, ActMode: spirv.ActSiLU, AddrRes: rb.BDA}
		run(p.reduceSplitKV4F16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), (cout*(oHW/4)+255)/256, 1, 1)
		pc32 := pc
		pc32.AddrY, pc32.AddrRes = yb32.BDA, rb32.BDA
		run(p.reduceSplitKV4, unsafe.Pointer(&pc32), uint32(unsafe.Sizeof(pc32)), (cout*(oHW/4)+255)/256, 1, 1)
		got := unpackF16BytesToF32(readBytes(yb, cout*oHW*2))
		raw32 := readBytes(yb32, cout*oHW*4)
		want := unsafe.Slice((*float32)(unsafe.Pointer(&raw32[0])), cout*oHW)
		if d := maxDiff(got, want); d > 5e-3 {
			t.Fatalf("reduce_splitk_v4_f16 max_diff=%g", d)
		}
	})

	t.Run("WinogradInOutF16", func(t *testing.T) {
		const cin, cout, H, W = 32, 32, 16, 16
		cinPad := uint32(32)
		tilesH, tilesW := uint32(H/2), uint32(W/2)
		nt := tilesH * tilesW
		ntPad := uint32(alignUpInt(int(nt), 8))
		x := randF32(cin * H * W)
		w := randF32(cout * cin * 9)
		bi := randF32(cout)
		res := randF32(cout * H * W)
		xb := uploadBuf(packF32ToF16Bytes(x))
		xb32 := uploadBuf(f32ToBytes(x))
		ub := uploadBuf(packConv3x3WinogradF16(w, cout, cin, int(cinPad)))
		bb := uploadBuf(f32ToBytes(bi))
		rb := uploadBuf(packF32ToF16Bytes(res))
		rb32 := uploadBuf(f32ToBytes(res))
		vb := zeroBuf(uint64(16) * uint64(cinPad) * uint64(ntPad) * 2)
		mb := zeroBuf(uint64(16) * uint64(cout) * uint64(ntPad) * 2)
		yb := zeroBuf(cout * H * W * 2)
		yb32 := zeroBuf(cout * H * W * 4)
		defer ctx.DestroyBuffer(xb)
		defer ctx.DestroyBuffer(xb32)
		defer ctx.DestroyBuffer(ub)
		defer ctx.DestroyBuffer(bb)
		defer ctx.DestroyBuffer(rb)
		defer ctx.DestroyBuffer(rb32)
		defer ctx.DestroyBuffer(vb)
		defer ctx.DestroyBuffer(mb)
		defer ctx.DestroyBuffer(yb)
		defer ctx.DestroyBuffer(yb32)

		runWino := func(xAddr, yAddr, rAddr uint64, inP, outP *vk.ComputePipeline) {
			inPC := spirv.WinogradInF2x2PC{AddrX: xAddr, AddrV: vb.BDA, Cin: cin, CinPad: cinPad, H: H, W: W, TilesH: tilesH, TilesW: tilesW, NumTilesPad: ntPad}
			run(inP, unsafe.Pointer(&inPC), uint32(unsafe.Sizeof(inPC)), (cinPad*(ntPad/2)+255)/256, 1, 1)
			gPC := spirv.CoopGEMMF16PC{AddrA: ub.BDA, AddrB: vb.BDA, AddrC: mb.BDA, M: cout, N: nt, KPad: cinPad, NPad: ntPad, StrideA: cout * cinPad, StrideB: cinPad * ntPad, StrideC: cout * ntPad}
			run(p.gemmCoopF16_64_F16, unsafe.Pointer(&gPC), uint32(unsafe.Sizeof(gPC)), (nt+63)/64, (cout+63)/64, 16)
			outPC := spirv.WinogradOutF2x2PC{AddrM: mb.BDA, AddrBias: bb.BDA, AddrY: yAddr, Cout: cout, H: H, W: W, TilesH: tilesH, TilesW: tilesW, NumTilesPad: ntPad, HasBias: 1, ActMode: spirv.ActSiLU, AddrRes: rAddr}
			run(outP, unsafe.Pointer(&outPC), uint32(unsafe.Sizeof(outPC)), (cout*(ntPad/2)+255)/256, 1, 1)
		}
		runWino(xb.BDA, yb.BDA, rb.BDA, p.winogradInF2x2In16, p.winogradOutF2x2Out16)
		runWino(xb32.BDA, yb32.BDA, rb32.BDA, p.winogradInF2x2, p.winogradOutF2x2)
		got := unpackF16BytesToF32(readBytes(yb, cout*H*W*2))
		raw32 := readBytes(yb32, cout*H*W*4)
		want := unsafe.Slice((*float32)(unsafe.Pointer(&raw32[0])), cout*H*W)
		if d := maxDiff(got, want); d > 2e-2 {
			t.Fatalf("winograd_in16_out16 max_diff=%g", d)
		}
	})

	t.Run("CoopGEMMF16OutF16Epi", func(t *testing.T) {
		const M, N, K = 128, 128, 64
		a := randF32(M * K)
		b := randF32(K * N)
		bi := randF32(M)
		res := randF32(M * N)
		ab := uploadBuf(packF32ToF16Bytes(a))
		bb := uploadBuf(packF32ToF16Bytes(b))
		bib := uploadBuf(f32ToBytes(bi))
		rb := uploadBuf(packF32ToF16Bytes(res))
		rb32 := uploadBuf(f32ToBytes(res))
		cb16 := zeroBuf(M * N * 2)
		cb32 := zeroBuf(M * N * 4)
		defer ctx.DestroyBuffer(ab)
		defer ctx.DestroyBuffer(bb)
		defer ctx.DestroyBuffer(bib)
		defer ctx.DestroyBuffer(rb)
		defer ctx.DestroyBuffer(rb32)
		defer ctx.DestroyBuffer(cb16)
		defer ctx.DestroyBuffer(cb32)
		for _, tc := range []struct {
			name    string
			p16     *vk.ComputePipeline
			p32     *vk.ComputePipeline
			gx, gy  uint32
		}{
			{"64x64", p.gemmCoopF16_64_F16Epi, p.gemmCoopF16_64, 2, 2},
			{"128x128", p.gemmCoopF16_128_F16Epi, p.gemmCoopF16_128, 1, 1},
			{"128x64", p.gemmCoopF16_128x64_F16Epi, p.gemmCoopF16_128x64, 2, 1},
			{"64x128", p.gemmCoopF16_64x128_F16Epi, p.gemmCoopF16_64x128, 1, 2},
		} {
			t.Run(tc.name, func(t *testing.T) {
				pc16 := spirv.CoopGEMMF16PC{AddrA: ab.BDA, AddrB: bb.BDA, AddrBias: bib.BDA, AddrC: cb16.BDA, M: M, N: N, KPad: K, NPad: N, BiasMode: 1, ActMode: spirv.ActSiLU, AddrRes: rb.BDA}
				run(tc.p16, unsafe.Pointer(&pc16), uint32(unsafe.Sizeof(pc16)), tc.gx, tc.gy, 1)
				pc32 := pc16
				pc32.AddrC, pc32.AddrRes = cb32.BDA, rb32.BDA
				run(tc.p32, unsafe.Pointer(&pc32), uint32(unsafe.Sizeof(pc32)), tc.gx, tc.gy, 1)
				got := unpackF16BytesToF32(readBytes(cb16, M*N*2))
				raw32 := readBytes(cb32, M*N*4)
				want := unsafe.Slice((*float32)(unsafe.Pointer(&raw32[0])), M*N)
				if d := maxDiff(got, want); d > 1e-2 {
					t.Fatalf("%s max_diff=%g", tc.name, d)
				}
			})
		}
	})

	t.Run("ImplicitConv3x3F16", func(t *testing.T) {
		const cin, cout, H, W = 32, 128, 16, 16
		x := randF32(cin * H * W)
		w := randF32(cout * cin * 9)
		bi := randF32(cout)
		res := randF32(cout * H * W)
		xb := uploadBuf(packF32ToF16Bytes(x))
		xb32 := uploadBuf(f32ToBytes(x))
		wb := uploadBuf(packConv3x3WeightF16(w, cout, cin, cin))
		bb := uploadBuf(f32ToBytes(bi))
		rb := uploadBuf(packF32ToF16Bytes(res))
		rb32 := uploadBuf(f32ToBytes(res))
		yb := zeroBuf(cout * H * W * 2)
		yb32 := zeroBuf(cout * H * W * 4)
		defer ctx.DestroyBuffer(xb)
		defer ctx.DestroyBuffer(xb32)
		defer ctx.DestroyBuffer(wb)
		defer ctx.DestroyBuffer(bb)
		defer ctx.DestroyBuffer(rb)
		defer ctx.DestroyBuffer(rb32)
		defer ctx.DestroyBuffer(yb)
		defer ctx.DestroyBuffer(yb32)
		pc16 := spirv.ImplicitConv3x3F16PC{AddrW: wb.BDA, AddrX: xb.BDA, AddrBias: bb.BDA, AddrY: yb.BDA, Cout: cout, Cin: cin, CinPad: cin, IH: H, IW: W, OH: H, OW: W, Stride: 1, Pad: 1, HasBias: 1, ActMode: spirv.ActSiLU, AddrRes: rb.BDA}
		run(p.conv3x3F16_128_F16, unsafe.Pointer(&pc16), uint32(unsafe.Sizeof(pc16)), (H*W+127)/128, (cout+127)/128, 1)
		pc32 := pc16
		pc32.AddrX, pc32.AddrY, pc32.AddrRes = xb32.BDA, yb32.BDA, rb32.BDA
		run(p.conv3x3F16_128, unsafe.Pointer(&pc32), uint32(unsafe.Sizeof(pc32)), (H*W+127)/128, (cout+127)/128, 1)
		got := unpackF16BytesToF32(readBytes(yb, cout*H*W*2))
		raw32 := readBytes(yb32, cout*H*W*4)
		want := unsafe.Slice((*float32)(unsafe.Pointer(&raw32[0])), cout*H*W)
		if d := maxDiff(got, want); d > 2e-2 {
			t.Fatalf("conv3x3_f16_128_f16 max_diff=%g", d)
		}
	})

	t.Run("DirectConv3x3SmallMTile16InF16", func(t *testing.T) {
		const cin, cout, H, W = 32, 1, 32, 32
		x := randF32(cin * H * W)
		w := randF32(cout * cin * 9)
		bi := randF32(cout)
		xb := uploadBuf(packF32ToF16Bytes(x))
		xb32 := uploadBuf(f32ToBytes(x))
		wb := uploadBuf(packConv3x3WeightF16(w, cout, cin, cin))
		bb := uploadBuf(f32ToBytes(bi))
		yb := zeroBuf(cout * H * W * 4)
		yb32 := zeroBuf(cout * H * W * 4)
		defer ctx.DestroyBuffer(xb)
		defer ctx.DestroyBuffer(xb32)
		defer ctx.DestroyBuffer(wb)
		defer ctx.DestroyBuffer(bb)
		defer ctx.DestroyBuffer(yb)
		defer ctx.DestroyBuffer(yb32)
		pc16 := spirv.ImplicitConv3x3F16PC{AddrW: wb.BDA, AddrX: xb.BDA, AddrBias: bb.BDA, AddrY: yb.BDA, Cout: cout, Cin: cin, CinPad: cin, IH: H, IW: W, OH: H, OW: W, Stride: 1, Pad: 1, HasBias: 1, ActMode: spirv.ActNone}
		run(p.conv3x3SmallMT16In16, unsafe.Pointer(&pc16), uint32(unsafe.Sizeof(pc16)), (W+15)/16, (H+15)/16, cout)
		pc32 := pc16
		pc32.AddrX, pc32.AddrY = xb32.BDA, yb32.BDA
		run(p.conv3x3SmallMT16, unsafe.Pointer(&pc32), uint32(unsafe.Sizeof(pc32)), (W+15)/16, (H+15)/16, cout)
		raw16 := readBytes(yb, cout*H*W*4)
		raw32 := readBytes(yb32, cout*H*W*4)
		got := unsafe.Slice((*float32)(unsafe.Pointer(&raw16[0])), cout*H*W)
		want := unsafe.Slice((*float32)(unsafe.Pointer(&raw32[0])), cout*H*W)
		if d := maxDiff(got, want); d > 5e-3 {
			t.Fatalf("conv3x3_smallm_t16_in16 max_diff=%g", d)
		}
	})
}
