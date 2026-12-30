package engine

import (
	"encoding/binary"
	"math"
	"testing"
	"unsafe"

	"github.com/sasasin/ftcn-ocr/internal/spirv"
	"github.com/sasasin/ftcn-ocr/internal/vk"
)

func refConv3x3(x, w, bias []float32, cin, cout, h, wDim int, hasBias bool, actMode uint32) []float32 {
	out := make([]float32, cout*h*wDim)
	for oc := 0; oc < cout; oc++ {
		for oh := 0; oh < h; oh++ {
			for ow := 0; ow < wDim; ow++ {
				sum := float32(0)
				for ic := 0; ic < cin; ic++ {
					for kh := 0; kh < 3; kh++ {
						ih := oh + kh - 1
						if ih < 0 || ih >= h {
							continue
						}
						for kw := 0; kw < 3; kw++ {
							iw := ow + kw - 1
							if iw < 0 || iw >= wDim {
								continue
							}
							sum += x[(ic*h+ih)*wDim+iw] * w[((oc*cin+ic)*3+kh)*3+kw]
						}
					}
				}
				if hasBias {
					sum += bias[oc]
				}
				switch actMode {
				case spirv.ActSiLU:
					sum = sum / float32(1.0+math.Exp(-float64(sum)))
				case spirv.ActGELU:
					sum = 0.5 * sum * float32(1.0+math.Erf(float64(sum)/math.Sqrt2))
				case spirv.ActSigmoid:
					sum = float32(1.0 / (1.0 + math.Exp(-float64(sum))))
				}
				out[(oc*h+oh)*wDim+ow] = sum
			}
		}
	}
	return out
}

func TestWinogradConv3x3MatchesDirect(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU Winograd test in -short mode")
	}
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()
	if !SupportsCoopF16(ctx) {
		t.Skip("FP16 CoopMat unavailable")
	}
	pipes, err := NewPipelines(ctx)
	if err != nil {
		t.Fatalf("NewPipelines: %v", err)
	}
	defer pipes.Close()

	shapes := []struct {
		name    string
		cin     int
		cout    int
		h, w    int
		hasBias bool
		act     uint32
	}{
		{"32x32_16x16_none", 32, 32, 16, 16, true, spirv.ActNone},
		{"64x192_24x24_silu", 64, 192, 24, 24, true, spirv.ActSiLU},
		{"48x35_19x21_gelu", 48, 35, 19, 21, true, spirv.ActGELU},
		{"96x128_48x48_silu", 96, 128, 48, 48, false, spirv.ActSiLU},
	}

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.DestroyCommandPool(pool)

	for _, tc := range shapes {
		t.Run(tc.name, func(t *testing.T) {
			cinPad := alignUpInt(tc.cin, 32)
			tilesH := (tc.h + 1) / 2
			tilesW := (tc.w + 1) / 2
			numTiles := tilesH * tilesW
			ntPad := alignUpInt(numTiles, 8)

			x := make([]float32, tc.cin*tc.h*tc.w)
			for i := range x {
				x[i] = float32(((i*17+3)%29)-14) * 0.05
			}
			w := make([]float32, tc.cout*tc.cin*9)
			for i := range w {
				w[i] = float32(((i*13+7)%23)-11) * 0.04
			}
			bias := make([]float32, tc.cout)
			for i := range bias {
				bias[i] = float32((i%11)-5) * 0.1
			}

			want := refConv3x3(x, w, bias, tc.cin, tc.cout, tc.h, tc.w, tc.hasBias, tc.act)
			u16 := packConv3x3WinogradF16(w, tc.cout, tc.cin, cinPad)

			xBytes := uint64(len(x) * 4)
			bBytes := uint64(len(bias) * 4)
			yBytes := uint64(len(want) * 4)
			vBytes := uint64(16 * cinPad * ntPad * 2)
			mBytes := uint64(16 * tc.cout * ntPad * 2)

			makeBuf := func(sz uint64, host bool) *vk.Buffer {
				prop := vk.MemPropDeviceLocal
				usage := vk.BufUsageStorage | vk.BufUsageBDA | vk.BufUsageTransferSrc | vk.BufUsageTransferDst
				if host {
					prop = vk.MemPropHostVisible | vk.MemPropHostCoherent
				}
				b, err := ctx.CreateBuffer(alignUp(sz, 256), usage, prop, 0)
				if err != nil {
					t.Fatal(err)
				}
				return b
			}
			bX := makeBuf(xBytes, true)
			defer ctx.DestroyBuffer(bX)
			bU := makeBuf(uint64(len(u16)), true)
			defer ctx.DestroyBuffer(bU)
			bBias := makeBuf(bBytes, true)
			defer ctx.DestroyBuffer(bBias)
			bV := makeBuf(vBytes, false)
			defer ctx.DestroyBuffer(bV)
			bM := makeBuf(mBytes, false)
			defer ctx.DestroyBuffer(bM)
			bY := makeBuf(yBytes, true)
			defer ctx.DestroyBuffer(bY)

			px, _ := ctx.MapBuffer(bX)
			for i, v := range x {
				binary.LittleEndian.PutUint32(unsafe.Slice((*byte)(px), xBytes)[i*4:], math.Float32bits(v))
			}
			pu, _ := ctx.MapBuffer(bU)
			copy(unsafe.Slice((*byte)(pu), len(u16)), u16)
			pb, _ := ctx.MapBuffer(bBias)
			for i, v := range bias {
				binary.LittleEndian.PutUint32(unsafe.Slice((*byte)(pb), bBytes)[i*4:], math.Float32bits(v))
			}

			cb, err := ctx.AllocCommandBuffer(pool)
			if err != nil {
				t.Fatal(err)
			}
			if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
				t.Fatal(err)
			}
			inPC := spirv.WinogradInF2x2PC{
				AddrX: bX.BDA, AddrV: bV.BDA,
				Cin: uint32(tc.cin), CinPad: uint32(cinPad),
				H: uint32(tc.h), W: uint32(tc.w),
				TilesH: uint32(tilesH), TilesW: uint32(tilesW), NumTilesPad: uint32(ntPad),
			}
			ctx.CmdBindDispatch(cb, pipes.winogradInF2x2, unsafe.Pointer(&inPC), uint32(unsafe.Sizeof(inPC)), uint32((cinPad*(ntPad/2)+255)/256), 1, 1)
			ctx.CmdBarrierCompute(cb)

			gpc := spirv.CoopGEMMF16PC{
				AddrA: bU.BDA, AddrB: bV.BDA, AddrBias: bBias.BDA, AddrC: bM.BDA,
				M: uint32(tc.cout), N: uint32(numTiles), KPad: uint32(cinPad), NPad: uint32(ntPad),
				StrideA: uint32(tc.cout * cinPad), StrideB: uint32(cinPad * ntPad), StrideC: uint32(tc.cout * ntPad),
			}
			ctx.CmdBindDispatch(cb, pipes.gemmCoopF16_64_F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), uint32((numTiles+63)/64), uint32((tc.cout+63)/64), 16)
			ctx.CmdBarrierCompute(cb)

			hasB := uint32(0)
			if tc.hasBias {
				hasB = 1
			}
			outPC := spirv.WinogradOutF2x2PC{
				AddrM: bM.BDA, AddrBias: bBias.BDA, AddrY: bY.BDA,
				Cout: uint32(tc.cout), H: uint32(tc.h), W: uint32(tc.w),
				TilesH: uint32(tilesH), TilesW: uint32(tilesW), NumTilesPad: uint32(ntPad),
				HasBias: hasB, ActMode: tc.act,
			}
			ctx.CmdBindDispatch(cb, pipes.winogradOutF2x2, unsafe.Pointer(&outPC), uint32(unsafe.Sizeof(outPC)), uint32((tc.cout*(ntPad/2)+255)/256), 1, 1)
			ctx.CmdBarrierAll(cb)
			if err := ctx.EndCmd(cb); err != nil {
				t.Fatal(err)
			}
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatal(err)
			}

			py, _ := ctx.MapBuffer(bY)
			got := unsafe.Slice((*float32)(py), len(want))
			maxDiff := 0.0
			for i := range want {
				d := math.Abs(float64(got[i] - want[i]))
				if d > maxDiff {
					maxDiff = d
				}
			}
			t.Logf("max_abs_diff=%.6g", maxDiff)
			if maxDiff > 0.02 {
				t.Fatalf("Winograd mismatch: max_abs_diff=%g > 0.02", maxDiff)
			}
		})
	}
}
