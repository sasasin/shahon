package engine

import (
	"encoding/binary"
	"math"
	"testing"
	"unsafe"

	"github.com/sasasin/ftcn-ocr/internal/spirv"
	"github.com/sasasin/ftcn-ocr/internal/vk"
)

func TestWinogradF4x4GPU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in short mode")
	}
	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()

	pipes, err := NewPipelines(ctx)
	if err != nil {
		t.Fatalf("NewPipelines: %v", err)
	}
	defer pipes.Close()

	inF32, err := ctx.CreateComputePipeline(spirv.BuildWinogradInF4x4(), uint32(unsafe.Sizeof(spirv.WinogradInF2x2PC{})), 0)
	if err != nil {
		t.Fatalf("inF32: %v", err)
	}
	defer ctx.DestroyComputePipeline(inF32)
	inF16, err := ctx.CreateComputePipeline(spirv.BuildWinogradInF4x4InF16(), uint32(unsafe.Sizeof(spirv.WinogradInF2x2PC{})), 0)
	if err != nil {
		t.Fatalf("inF16: %v", err)
	}
	defer ctx.DestroyComputePipeline(inF16)
	outF32, err := ctx.CreateComputePipeline(spirv.BuildWinogradOutF4x4(), uint32(unsafe.Sizeof(spirv.WinogradOutF2x2PC{})), 0)
	if err != nil {
		t.Fatalf("outF32: %v", err)
	}
	defer ctx.DestroyComputePipeline(outF32)
	outF16, err := ctx.CreateComputePipeline(spirv.BuildWinogradOutF4x4OutF16(), uint32(unsafe.Sizeof(spirv.WinogradOutF2x2PC{})), 0)
	if err != nil {
		t.Fatalf("outF16: %v", err)
	}
	defer ctx.DestroyComputePipeline(outF16)
	outIn32F16, err := ctx.CreateComputePipeline(spirv.BuildWinogradOutF4x4In32OutF16(), uint32(unsafe.Sizeof(spirv.WinogradOutF2x2PC{})), 0)
	if err != nil {
		t.Fatalf("outIn32F16: %v", err)
	}
	defer ctx.DestroyComputePipeline(outIn32F16)

	for _, tc := range []struct {
		name    string
		B       int
		cin     int
		cout    int
		h, w    int
		useF16  bool
		useM32  bool
		actMode uint32
		useRes  bool
	}{
		{"F32_B1_C64x128_24x24", 1, 64, 128, 24, 24, false, false, 0, false},
		{"F16_B1_C96x192_24x24_SiLU_Res", 1, 96, 192, 24, 24, true, false, 1, true},
		{"F16_B1_C96x192_24x24_M32_SiLU_Res", 1, 96, 192, 24, 24, true, true, 1, true},
		{"F16_B2_C64x128_16x16_Bias", 2, 64, 128, 16, 16, true, false, 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cinPad := alignUpInt(tc.cin, 32)
			tilesH := (tc.h + 3) / 4
			tilesW := (tc.w + 3) / 4
			numTiles := tilesH * tilesW
			ntPad := alignUpInt(numTiles, 8)
			ntPadTotal := ntPad * tc.B

			x := make([]float32, tc.B*tc.cin*tc.h*tc.w)
			for i := range x {
				v := float32(((i*37+13)%101)-50) * 0.02
				if tc.useF16 {
					v = float16ToFloat32(float32ToFloat16(v))
				}
				x[i] = v
			}
			wt := make([]float32, tc.cout*tc.cin*9)
			for i := range wt {
				wt[i] = float32(((i*29+7)%89)-44) * 0.01
			}
			bias := make([]float32, tc.cout)
			for i := range bias {
				bias[i] = float32((i%17)-8) * 0.03
			}
			res := make([]float32, tc.B*tc.cout*tc.h*tc.w)
			for i := range res {
				v := float32(((i*19+5)%53)-26) * 0.02
				if tc.useF16 {
					v = float16ToFloat32(float32ToFloat16(v))
				}
				res[i] = v
			}

			// Reference naive 3x3 conv (pad=1, stride=1) + bias + act + res.
			ref := make([]float32, tc.B*tc.cout*tc.h*tc.w)
			hw := tc.h * tc.w
			for b := 0; b < tc.B; b++ {
				for oc := 0; oc < tc.cout; oc++ {
					for y := 0; y < tc.h; y++ {
						for x0 := 0; x0 < tc.w; x0++ {
							sum := float64(bias[oc])
							for ic := 0; ic < tc.cin; ic++ {
								for ky := 0; ky < 3; ky++ {
									iy := y + ky - 1
									if iy < 0 || iy >= tc.h {
										continue
									}
									for kx := 0; kx < 3; kx++ {
										ix := x0 + kx - 1
										if ix < 0 || ix >= tc.w {
											continue
										}
										sum += float64(x[(b*tc.cin+ic)*hw+iy*tc.w+ix]) * float64(wt[(oc*tc.cin+ic)*9+ky*3+kx])
									}
								}
							}
							v := float32(sum)
							if tc.actMode == 1 {
								v = float32(float64(v) / (1.0 + math.Exp(-float64(v))))
							}
							if tc.useRes {
								v += res[(b*tc.cout+oc)*hw+y*tc.w+x0]
							}
							ref[(b*tc.cout+oc)*hw+y*tc.w+x0] = v
						}
					}
				}
			}

			encodeTensor := func(fs []float32) []byte {
				if tc.useF16 {
					b := make([]byte, len(fs)*2)
					for i, v := range fs {
						binary.LittleEndian.PutUint16(b[i*2:], float32ToFloat16(v))
					}
					return b
				}
				return encodeFloat32Slice(fs)
			}

			xBytes := encodeTensor(x)
			resBytes := encodeTensor(res)
			biasBytes := encodeFloat32Slice(bias)
			uBytes := packConv3x3WinogradF4x4F16(wt, tc.cout, tc.cin, cinPad)
			vBytes := uint64(36) * uint64(cinPad) * uint64(ntPadTotal) * 2
			mElem := uint64(2)
			if tc.useM32 {
				mElem = 4
			}
			mBytes := uint64(36) * uint64(tc.cout) * uint64(ntPadTotal) * mElem

			allocUpload := func(data []byte) *vk.Buffer {
				buf, err := ctx.CreateBuffer(alignUp(uint64(len(data)), 256), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
				if err != nil {
					t.Fatal(err)
				}
				ptr, err := ctx.MapBuffer(buf)
				if err != nil {
					t.Fatal(err)
				}
				copy(unsafe.Slice((*byte)(ptr), len(data)), data)
				return buf
			}
			allocZero := func(sz uint64) (*vk.Buffer, unsafe.Pointer) {
				buf, err := ctx.CreateBuffer(alignUp(sz, 256), vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0)
				if err != nil {
					t.Fatal(err)
				}
				ptr, err := ctx.MapBuffer(buf)
				if err != nil {
					t.Fatal(err)
				}
				clear(unsafe.Slice((*byte)(ptr), alignUp(sz, 256)))
				return buf, ptr
			}

			xBuf := allocUpload(xBytes)
			defer ctx.DestroyBuffer(xBuf)
			uBuf := allocUpload(uBytes)
			defer ctx.DestroyBuffer(uBuf)
			biasBuf := allocUpload(biasBytes)
			defer ctx.DestroyBuffer(biasBuf)
			resBuf := allocUpload(resBytes)
			defer ctx.DestroyBuffer(resBuf)
			vBuf, _ := allocZero(vBytes)
			defer ctx.DestroyBuffer(vBuf)
			mBuf, _ := allocZero(mBytes)
			defer ctx.DestroyBuffer(mBuf)
			yBuf, yPtr := allocZero(uint64(len(xBytes)/tc.cin*tc.cout))
			defer ctx.DestroyBuffer(yBuf)

			pool, err := ctx.CreateCommandPool()
			if err != nil {
				t.Fatal(err)
			}
			defer ctx.DestroyCommandPool(pool)
			cb, err := ctx.AllocCommandBuffer(pool)
			if err != nil {
				t.Fatal(err)
			}
			if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
				t.Fatal(err)
			}
			inPipe := inF32
			outPipe := outF32
			elemB := uint64(4)
			if tc.useF16 {
				inPipe = inF16
				if tc.useM32 {
					outPipe = outIn32F16
				} else {
					outPipe = outF16
				}
				elemB = 2
			}
			for bi := 0; bi < tc.B; bi++ {
				inPC := spirv.WinogradInF2x2PC{
					AddrX: xBuf.BDA + uint64(bi)*uint64(tc.cin*hw)*elemB, AddrV: vBuf.BDA,
					Cin: uint32(tc.cin), CinPad: uint32(cinPad), H: uint32(tc.h), W: uint32(tc.w),
					TilesH: uint32(tilesH), TilesW: uint32(tilesW), NumTilesPad: uint32(ntPad),
					TileYStart: 0, ColStrideU32: uint32(ntPadTotal), BaseColU32: uint32(bi * ntPad),
				}
				ctx.CmdBindDispatch(cb, inPipe, unsafe.Pointer(&inPC), uint32(unsafe.Sizeof(inPC)), uint32((cinPad*ntPad+255)/256), 1, 1)
			}
			ctx.CmdBarrierAll(cb)
			gpc := spirv.CoopGEMMF16PC{
				AddrA: uBuf.BDA, AddrB: vBuf.BDA, AddrBias: 0, AddrC: mBuf.BDA,
				M: uint32(tc.cout), N: uint32(ntPadTotal), KPad: uint32(cinPad), NPad: uint32(ntPadTotal),
				StrideA: uint32(tc.cout * cinPad), StrideB: uint32(cinPad * ntPadTotal), StrideC: uint32(tc.cout * ntPadTotal),
			}
			if tc.useM32 {
				if ntPadTotal >= 128 {
					ctx.CmdBindDispatch(cb, pipes.gemmCoopF16_64x128, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), uint32((ntPadTotal+127)/128), uint32((tc.cout+63)/64), 36)
				} else {
					ctx.CmdBindDispatch(cb, pipes.gemmCoopF16_64, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), uint32((ntPadTotal+63)/64), uint32((tc.cout+63)/64), 36)
				}
			} else if ntPadTotal >= 128 {
				ctx.CmdBindDispatch(cb, pipes.gemmCoopF16_64x128_F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), uint32((ntPadTotal+127)/128), uint32((tc.cout+63)/64), 36)
			} else {
				ctx.CmdBindDispatch(cb, pipes.gemmCoopF16_64_F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), uint32((ntPadTotal+63)/64), uint32((tc.cout+63)/64), 36)
			}
			ctx.CmdBarrierAll(cb)
			for bi := 0; bi < tc.B; bi++ {
				resAddr := uint64(0)
				if tc.useRes {
					resAddr = resBuf.BDA + uint64(bi)*uint64(tc.cout*hw)*elemB
				}
				outPC := spirv.WinogradOutF2x2PC{
					AddrM: mBuf.BDA, AddrBias: biasBuf.BDA, AddrY: yBuf.BDA + uint64(bi)*uint64(tc.cout*hw)*elemB,
					Cout: uint32(tc.cout), H: uint32(tc.h), W: uint32(tc.w),
					TilesH: uint32(tilesH), TilesW: uint32(tilesW), NumTilesPad: uint32(ntPad),
					HasBias: 1, ActMode: tc.actMode, TileYStart: 0,
					AddrRes: resAddr, ColStrideU32: uint32(ntPadTotal), BaseColU32: uint32(bi * ntPad),
				}
				ctx.CmdBindDispatch(cb, outPipe, unsafe.Pointer(&outPC), uint32(unsafe.Sizeof(outPC)), uint32((tc.cout*ntPad+255)/256), 1, 1)
			}
			ctx.CmdBarrierAll(cb)
			if err := ctx.EndCmd(cb); err != nil {
				t.Fatal(err)
			}
			if err := ctx.SubmitAndWait(0, cb); err != nil {
				t.Fatal(err)
			}

			var maxDiff, sumSq, refSq float64
			if tc.useF16 {
				gotRaw := unsafe.Slice((*uint16)(yPtr), len(ref))
				for i, w := range ref {
					g := float16ToFloat32(gotRaw[i])
					d := math.Abs(float64(g - w))
					if d > maxDiff {
						maxDiff = d
					}
					sumSq += d * d
					refSq += float64(w) * float64(w)
				}
			} else {
				got := unsafe.Slice((*float32)(yPtr), len(ref))
				for i, w := range ref {
					d := math.Abs(float64(got[i] - w))
					if d > maxDiff {
						maxDiff = d
					}
					sumSq += d * d
					refSq += float64(w) * float64(w)
				}
			}
			relRMSE := math.Sqrt(sumSq / math.Max(refSq, 1e-12))
			t.Logf("[WINO4] %s max_diff=%.4e rel_rmse=%.4e", tc.name, maxDiff, relRMSE)
			if relRMSE > 1e-2 || maxDiff > 0.1 {
				t.Fatalf("accuracy fail: max_diff=%g rel_rmse=%g", maxDiff, relRMSE)
			}
		})
	}
}
