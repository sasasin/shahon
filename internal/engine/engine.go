package engine

import (
	"fmt"
	"slices"
	"unsafe"

	"github.com/sasasin/shahon/internal/onnx"
	"github.com/sasasin/shahon/internal/spirv"
	"github.com/sasasin/shahon/internal/vk"
)

func pad4DAndStrides(in, out []int64) (d [4]uint32, s [4]uint32) {
	for i := range 4 {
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
		switch {
		case outF16:
			ctx.CmdBindDispatch(cb, p.reduceSplitKV4F16, unsafe.Pointer(&rpc), uint32(unsafe.Sizeof(rpc)), [3]uint32{(M*(N/4) + 255) / 256, 1, 1})
		case N%4 == 0 && partAddr%16 == 0 && outBDA%16 == 0 && (resBDA == 0 || resBDA%16 == 0):
			ctx.CmdBindDispatch(cb, p.reduceSplitKV4, unsafe.Pointer(&rpc), uint32(unsafe.Sizeof(rpc)), [3]uint32{(M*(N/4) + 255) / 256, 1, 1})
		default:
			ctx.CmdBindDispatch(cb, p.reduceSplitK, unsafe.Pointer(&rpc), uint32(unsafe.Sizeof(rpc)), [3]uint32{(M*N + 255) / 256, 1, 1})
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
			ctx.CmdBindDispatch(cb, p.rowGemvF16, unsafe.Pointer(&rpc), uint32(unsafe.Sizeof(rpc)), [3]uint32{(N + 255) / 256, 1, 1})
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
		switch {
		case M >= 128 && N >= 128 && M%128 != 0 && M%64 == 0 && N%128 == 0 && ((N+127)/128)*((M+63)/64)*batch >= 64:
			ctx.CmdBindDispatch(cb, pipe64x128, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(N + 127) / 128, (M + 63) / 64, batch})
		case M >= 128 && N >= 64 && N%128 != 0 && N%64 == 0 && ((N+63)/64)*((M+127)/128)*batch >= 64:
			ctx.CmdBindDispatch(cb, pipe128x64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(N + 63) / 64, (M + 127) / 128, batch})
		case M >= 128 && N >= 128 && ((N+127)/128)*((M+127)/128)*batch >= 64:
			if outF16 && kPad <= 256 {
				ctx.CmdBindDispatch(cb, pipe128x64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(N + 63) / 64, (M + 127) / 128, batch})
			} else {
				ctx.CmdBindDispatch(cb, pipe128, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(N + 127) / 128, (M + 127) / 128, batch})
			}
		case M >= 64 && N >= 128 && ((N+127)/128)*((M+63)/64)*batch >= 64:
			ctx.CmdBindDispatch(cb, pipe64x128, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(N + 127) / 128, (M + 63) / 64, batch})
		default:
			ctx.CmdBindDispatch(cb, pipe64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(N + 63) / 64, (M + 63) / 64, batch})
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
		ctx.CmdBindDispatch(cb, p.gemm, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(N + 15) / 16, (M + 15) / 16, batch})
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
			for bi := range B {
				srcOff := inL.offset + bi*inBatchBytes + stOff
				srcBDA := inL.bda + bi*inBatchBytes + stOff
				dstOff := outL.offset + bi*outBatchBytes
				dstBDA := outL.bda + bi*outBatchBytes
				if outBatchBytes%4 == 0 {
					cnt := uint32(outBatchBytes / 4)
					cpc := spirv.FastCopyPC{AddrSrc: srcBDA, AddrDst: dstBDA, CountU32: cnt}
					beforeDispatch([]memRange{rangeFor(inL.buf, srcOff, outBatchBytes, inL.isWt)}, []memRange{rangeFor(outL.buf, dstOff, outBatchBytes, false)})
					if outBatchBytes%16 == 0 && srcBDA%16 == 0 && dstBDA%16 == 0 {
						ctx.CmdBindDispatch(cb, p.fastCopyV4, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), [3]uint32{(cnt/4 + 255) / 256, 1, 1})
					} else {
						ctx.CmdBindDispatch(cb, p.fastCopy, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), [3]uint32{(cnt + 255) / 256, 1, 1})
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
						switch {
						case useF16 && hw%8 == 0 && xa%16 == 0 && ya%16 == 0:
							ctx.CmdBindDispatch(cb, p.chanMulV4F16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(hw/8 + 255) / 256, c, 1})
						case hw%4 == 0 && xa%16 == 0 && ya%16 == 0:
							ctx.CmdBindDispatch(cb, p.chanMulV4, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(hw/4 + 255) / 256, c, 1})
						default:
							ctx.CmdBindDispatch(cb, p.chanMul, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(hw + 255) / 256, c, 1})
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
				ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{gx, 1, 1})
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
					ctx.CmdBindDispatch(cb, p.addBcastInnerV4, unsafe.Pointer(&bpc), uint32(unsafe.Sizeof(bpc)), [3]uint32{(totalV4 + 255) / 256, 1, 1})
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
			ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(outN + 255) / 256, 1, 1})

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
			ctx.CmdBindDispatch(cb, p.where, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(outN + 255) / 256, 1, 1})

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
			ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(outN + 255) / 256, 1, 1})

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
			for bi := range B {
				xa := xAddr + bi*xBatchStride
				ya := outL.bda + bi*yBatchStride
				pc := spirv.ChannelAffinePC{
					AddrX:     xa,
					AddrScale: s.weightBuf.BDA + scL.offset,
					AddrBias:  s.weightBuf.BDA + biL.offset,
					AddrY:     ya,
					C:         C, HW: HW, ActMode: actMode,
				}
				switch {
				case inF16 && outF16 && HW%8 == 0 && xa%16 == 0 && ya%16 == 0:
					ctx.CmdBindDispatch(cb, p.chanAffineV4F16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(HW/8 + 255) / 256, C, 1})
				case !inF16 && outF16 && HW%4 == 0 && xa%16 == 0 && ya%8 == 0:
					ctx.CmdBindDispatch(cb, p.chanAffineV4Out16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(HW/4 + 255) / 256, C, 1})
				case HW%4 == 0 && xa%16 == 0 && ya%16 == 0:
					ctx.CmdBindDispatch(cb, p.chanAffineV4, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(HW/4 + 255) / 256, C, 1})
				default:
					ctx.CmdBindDispatch(cb, p.chanAffine, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(C*HW + 255) / 256, 1, 1})
				}
			}

		case "Concat":
			// All Concats in TextDetector are axis=1 over [B, C_i, H, W].
			if n.AttrInt("axis", 0) != 1 {
				return fmt.Errorf("unsupported Concat axis %d in %q", n.AttrInt("axis", 0), n.Name)
			}
			B := uint64(max(1, int(outVI.Shape[0])))
			outBatchSz := uint64(numElems(outVI.Shape)*tensorElemBytes(tensorF16, outName, outVI.DataType)) / B
			for bi := range B {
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
							ctx.CmdBindDispatch(cb, p.fastCopyV4, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), [3]uint32{(cnt/4 + 255) / 256, 1, 1})
						} else {
							ctx.CmdBindDispatch(cb, p.fastCopy, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), [3]uint32{(cnt + 255) / 256, 1, 1})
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

			switch {
			case group == 1 && kH == 1 && kW == 1:
				M, N, K := cout, oH*oW, cin
				yBatchBytes := batchStrideBytes(outName, uint64(M*N)*outElemB)
				resBatchBytes := uint64(M*N) * outElemB
				if resBDA != 0 {
					resBatchBytes = batchStrideBytes(n.Inputs[3], resBatchBytes)
				}
				switch {
				case N == 1:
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
								ctx.CmdBindDispatch(cb, p.gemvV4W32F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), [3]uint32{(M + 3) / 4, 1, 1})
							} else {
								ctx.CmdBindDispatch(cb, p.gemvV4F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), [3]uint32{M, 1, 1})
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
									ctx.CmdBindDispatch(cb, p.gemvV4W32, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), [3]uint32{M, 1, 1})
								} else {
									ctx.CmdBindDispatch(cb, p.gemvV4, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), [3]uint32{M, 1, 1})
								}
							} else {
								ctx.CmdBindDispatch(cb, p.gemv, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), [3]uint32{M, 1, 1})
							}
						}
					}
				case useCoop:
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
						if !castCache.valid || castCache.isFP8 || castCache.srcName != n.Inputs[0] ||
							castCache.rows != K || castCache.cols != N ||
							castCache.rowsPad != kPad || castCache.colsPad != nPad || castCache.batch != B {
							if prof != nil {
								prof.SetDetail(fmt.Sprintf("cast_x[K=%d,N=%d]", K, N), 0, uint64(B)*uint64(K*N*4+kPad*nPad*2))
							}
							cpc := spirv.CastF16PadPC{
								AddrSrc: xL.bda, AddrDst: s.scratchBuf.BDA,
								Rows: K, Cols: N, RowsPad: kPad, ColsPad: nPad, Batch: B,
							}
							beforeDispatch([]memRange{xR}, []memRange{scrR})
							if N%4 == 0 && nPad%8 == 0 && xL.bda%16 == 0 && s.scratchBuf.BDA%8 == 0 {
								ctx.CmdBindDispatch(cb, p.castF16PadV4, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), [3]uint32{(kPad*(nPad/4) + 255) / 256, B, 1})
							} else {
								ctx.CmdBindDispatch(cb, p.castF16Pad, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), [3]uint32{(kPad*(nPad/2) + 255) / 256, B, 1})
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
						ctx.CmdBindDispatch(cb, pipeSK, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), [3]uint32{(N + 63) / 64, (M + 63) / 64, sk * B})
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
				default:
					wL := locOf(n.Inputs[1])
					if prof != nil {
						flops := uint64(B) * 2 * uint64(M) * uint64(N) * uint64(K)
						bytes := 4*(uint64(M)*uint64(K)+uint64(B)*(uint64(K)*uint64(N)+uint64(M)*uint64(N))) + uint64(B)*resReadBytes(uint64(M)*uint64(N))
						prof.SetDetail(fmt.Sprintf("conv1x1[M=%d,N=%d,K=%d]", M, N, K), flops, bytes)
					}
					emitFP32GEMM(wL.bda, xL.bda, biasBDA, outL.bda, resBDA, M, N, K, 0, K*N, uint32(yBatchBytes/4), B, hasBias, actMode, []memRange{tRange(n.Inputs[1]), xR, biasR, resR}, []memRange{outR})
				}
			case group == int64(cin) && cin == cout && kH == 3 && kW == 3:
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
						ctx.CmdBindDispatch(cb, p.dwConv3x3Tile24F16Mean, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{1, 1, cin})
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
					switch {
					case inF16 && outF16 && sH == 1 && pT == 1 && oH == iH && oW == iW && iH >= 24 && iW >= 24 && iW%2 == 0:
						ctx.CmdBindDispatch(cb, p.dwConv3x3Tile24F16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(oW + 23) / 24, (oH + 23) / 24, cin})
					case sH == 1 && pT == 1 && oH == iH && oW == iW && iH >= 24 && iW >= 24:
						ctx.CmdBindDispatch(cb, p.dwConv3x3Tile24, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(oW + 23) / 24, (oH + 23) / 24, cin})
					case sH == 1 && pT == 1 && oH == iH && oW == iW:
						ctx.CmdBindDispatch(cb, p.dwConv3x3Tile16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(oW + 15) / 16, (oH + 15) / 16, cin})
					default:
						ctx.CmdBindDispatch(cb, p.dwConv3x3, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(tot + 255) / 256, 1, 1})
					}
				}
			case group == 1 && kH == 3 && kW == 3:
				M, N, K := cout, oH*oW, cin*9
				switch {
				case useCoop && isWinogradF4x4Eligible(n, xVI, wVI, outVI):
					cinPad := uint32(alignUpInt(int(cin), 32))
					const mElemB = uint64(2)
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
						for bi := range B {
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
							ctx.CmdBindDispatch(cb, inPipe, unsafe.Pointer(&inPC), uint32(unsafe.Sizeof(inPC)), [3]uint32{(cinPad*ntPad + 255) / 256, 1, 1})
						}

						if prof != nil {
							flops := 2 * uint64(36) * uint64(cout) * uint64(ntPadTotal) * uint64(cin)
							bytes := uint64(36)*uint64(cout)*uint64(cinPad)*2 + vBytes + mBytes
							prof.SetDetail(fmt.Sprintf("wino4_gemm_f16[M=%d,N=%d,C=%d]", cout, ntPadTotal, cin), flops, bytes)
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
						switch {
						case cout >= 64 && gemmN >= 128 && cout%64 == 0 && ((gemmN+127)/128)*((cout+63)/64)*36 >= 64:
							ctx.CmdBindDispatch(cb, p.gemmCoopF16_64x128_F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), [3]uint32{(gemmN + 127) / 128, (cout + 63) / 64, 36})
						case cout >= 128 && gemmN >= 128 && ((gemmN+127)/128)*((cout+127)/128)*36 >= 64:
							ctx.CmdBindDispatch(cb, p.gemmCoopF16_128_F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), [3]uint32{(gemmN + 127) / 128, (cout + 127) / 128, 36})
						default:
							ctx.CmdBindDispatch(cb, p.gemmCoopF16_64_F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), [3]uint32{(gemmN + 63) / 64, (cout + 63) / 64, 36})
						}

						if prof != nil {
							elems := uint64(B) * uint64(cout) * uint64(chH*4) * uint64(oW)
							prof.SetDetail(fmt.Sprintf("wino4_out_f16[M=%d,%dx%d]", cout, oH, oW), 0, mBytes+elems*outElemB+uint64(B)*resReadBytes(uint64(cout)*uint64(chH*4)*uint64(oW)))
						}
						beforeDispatch([]memRange{scrMR, biasR, resR}, []memRange{outR})
						outPipe := p.winogradOutF4x4
						if outF16 {
							outPipe = p.winogradOutF4x4Out16
						}
						for bi := range B {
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
							ctx.CmdBindDispatch(cb, outPipe, unsafe.Pointer(&outPC), uint32(unsafe.Sizeof(outPC)), [3]uint32{(cout*ntPad + 255) / 256, 1, 1})
						}
					}
				case useCoop && isWinogradF2x2Eligible(n, xVI, wVI, outVI):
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
						for bi := range B {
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
							ctx.CmdBindDispatch(cb, inPipe, unsafe.Pointer(&inPC), uint32(unsafe.Sizeof(inPC)), [3]uint32{(cinPad*(ntPad/2) + 255) / 256, 1, 1})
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
						switch {
						case cout >= 64 && gemmN >= 128 && cout%64 == 0 && ((gemmN+127)/128)*((cout+63)/64)*16 >= 64:
							ctx.CmdBindDispatch(cb, p.gemmCoopF16_64x128_F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), [3]uint32{(gemmN + 127) / 128, (cout + 63) / 64, 16})
						case cout >= 128 && gemmN >= 128 && ((gemmN+127)/128)*((cout+127)/128)*16 >= 64:
							ctx.CmdBindDispatch(cb, p.gemmCoopF16_128_F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), [3]uint32{(gemmN + 127) / 128, (cout + 127) / 128, 16})
						default:
							ctx.CmdBindDispatch(cb, p.gemmCoopF16_64_F16, unsafe.Pointer(&gpc), uint32(unsafe.Sizeof(gpc)), [3]uint32{(gemmN + 63) / 64, (cout + 63) / 64, 16})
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
						for bi := range B {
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
							ctx.CmdBindDispatch(cb, outPipe, unsafe.Pointer(&outPC), uint32(unsafe.Sizeof(outPC)), [3]uint32{(cout*(ntPad/2) + 255) / 256, 1, 1})
						}
					}
				case useCoop && N > 1:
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
									ctx.CmdBindDispatch(cb, p.conv3x3SmallMT8In16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(oW + 7) / 8, (oH + 7) / 8, cout})
								} else {
									ctx.CmdBindDispatch(cb, p.conv3x3SmallMT16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(oW + 15) / 16, (oH + 15) / 16, cout})
								}
							} else {
								ctx.CmdBindDispatch(cb, p.conv3x3SmallM, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(N + 255) / 256, cout, 1})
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
								switch {
								case inF16 && outF16:
									switch tileMode {
									case 4:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_32x128_F16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(N + 127) / 128, (cout + 31) / 32, 1})
									case 1:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_128_F16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(N + 127) / 128, (cout + 127) / 128, 1})
									case 2:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_64x128_F16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(N + 127) / 128, (cout + 63) / 64, 1})
									case 3:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_96x128_F16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(N + 127) / 128, (cout + 95) / 96, 1})
									default:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_64_F16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(N + 63) / 64, (cout + 63) / 64, 1})
									}
								case !inF16 && outF16 && tileMode == 0:
									ctx.CmdBindDispatch(cb, p.conv3x3F16_64_Out16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(N + 63) / 64, (cout + 63) / 64, 1})
								default:
									switch tileMode {
									case 4:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_32x128, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(N + 127) / 128, (cout + 31) / 32, 1})
									case 1:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_128, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(N + 127) / 128, (cout + 127) / 128, 1})
									case 2:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_64x128, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(N + 127) / 128, (cout + 63) / 64, 1})
									case 3:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_96x128, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(N + 127) / 128, (cout + 95) / 96, 1})
									default:
										ctx.CmdBindDispatch(cb, p.conv3x3F16_64, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(N + 63) / 64, (cout + 63) / 64, 1})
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
										ctx.CmdBindDispatch(cb, p.conv3x3F16SplitK_128_In16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(N + 127) / 128, (cout + 127) / 128, splitK})
									case 2:
										ctx.CmdBindDispatch(cb, p.conv3x3F16SplitK_64x128_In16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(N + 127) / 128, (cout + 63) / 64, splitK})
									default:
										ctx.CmdBindDispatch(cb, p.conv3x3F16SplitK_64_In16, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(N + 63) / 64, (cout + 63) / 64, splitK})
									}
								} else {
									switch tileMode {
									case 1:
										ctx.CmdBindDispatch(cb, p.conv3x3F16SplitK_128, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(N + 127) / 128, (cout + 127) / 128, splitK})
									case 2:
										ctx.CmdBindDispatch(cb, p.conv3x3F16SplitK_64x128, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(N + 127) / 128, (cout + 63) / 64, splitK})
									default:
										ctx.CmdBindDispatch(cb, p.conv3x3F16SplitK_64, unsafe.Pointer(&ipc), uint32(unsafe.Sizeof(ipc)), [3]uint32{(N + 63) / 64, (cout + 63) / 64, splitK})
									}
								}
								emitReduceSplitK(s.scratchBuf.BDA, biasBDA, outL.bda+bi*yBatchBytes, resAddrI, cout, N, splitK, hasBias, actMode, outF16, []memRange{scrR, biasR, resR}, []memRange{outR})
							}
						}
					}
				default:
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
						ctx.CmdBindDispatch(cb, p.im2col3x3, unsafe.Pointer(&colPC), uint32(unsafe.Sizeof(colPC)), [3]uint32{(colTot + 255) / 256, 1, 1})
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
			default:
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
			for bi := range B {
				xa := xAddr + bi*uint64(C*HW)*inB
				ya := outL.bda + bi*uint64(C)*4
				pc := spirv.ReduceMeanHWPC{
					AddrX: xa, AddrY: ya, C: C, HW: HW,
				}
				switch {
				case useF16 && HW%8 == 0 && xa%16 == 0:
					ctx.CmdBindDispatch(cb, p.reduceMeanV4In16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{C, 1, 1})
				case HW%4 == 0 && xa%16 == 0:
					ctx.CmdBindDispatch(cb, p.reduceMeanV4, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{C, 1, 1})
				default:
					ctx.CmdBindDispatch(cb, p.reduceMean, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{C, 1, 1})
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
			for bi := range B {
				xa := xAddr + bi*xBatchBytes
				ya := outL.bda + bi*yBatchBytes
				pc := spirv.ResizePC{
					AddrX: xa, AddrY: ya,
					C: C, IH: iH, IW: iW, OH: oH, OW: oW,
				}
				if useF16 && oW%2 == 0 && xa%4 == 0 && ya%4 == 0 {
					ctx.CmdBindDispatch(cb, p.resizeF16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{((oW / 2) + 15) / 16, (oH + 15) / 16, C})
				} else {
					ctx.CmdBindDispatch(cb, p.resize, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(oW + 15) / 16, (oH + 15) / 16, C})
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
			for bi := range B {
				pc := spirv.Pad2DPC{
					AddrX: locOf(n.Inputs[0]).bda + bi*uint64(C*iH*iW)*4,
					AddrY: outL.bda + bi*uint64(outPerBatch)*4,
					C:     C, IH: iH, IW: iW, OH: oH, OW: oW,
					PT: uint32(pads[2]), PL: uint32(pads[3]), PadVal: padVal,
				}
				ctx.CmdBindDispatch(cb, p.pad2d, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(outPerBatch + 255) / 256, 1, 1})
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
			for bi := range B {
				pc := spirv.MaxPool3x3PC{
					AddrX: locOf(n.Inputs[0]).bda + bi*uint64(C*iH*iW)*4,
					AddrY: outL.bda + bi*uint64(outPerBatch)*4,
					C:     C, IH: iH, IW: iW, OH: oH, OW: oW,
				}
				ctx.CmdBindDispatch(cb, p.maxPool3x3, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(outPerBatch + 255) / 256, 1, 1})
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
				ctx.CmdBindDispatch(cb, p.layerNormV4D512W32, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{rows, 1, 1})
			} else {
				ctx.CmdBindDispatch(cb, p.layerNormW32, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{rows, 1, 1})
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
				ctx.CmdBindDispatch(cb, p.softmaxD128W32, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{rows, 1, 1})
			} else {
				ctx.CmdBindDispatch(cb, p.softmax, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{rows, 1, 1})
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
			for i := range 4 {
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
			ctx.CmdBindDispatch(cb, p.transpose, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(outN + 255) / 256, 1, 1})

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
				if !castCache.valid || !castCache.isFP8 || castCache.srcName != n.Inputs[0] ||
					castCache.rows != M || castCache.cols != K ||
					castCache.rowsPad != M || castCache.colsPad != kPad || castCache.batch != batchA {
					if prof != nil {
						prof.SetDetail(fmt.Sprintf("cast_fp8[B=%d,M=%d,K=%d]", batchA, M, K), 0, uint64(batchA*M*K*4)+uint64(batchA*M*kPad)+szScaleA)
					}
					srcAR := tRange(n.Inputs[0])
					cpc := spirv.CastFP8RowPC{
						AddrSrc: locOf(n.Inputs[0]).bda, AddrDst: addrA, AddrScale: addrScaleA,
						Rows: M, Cols: K, ColsPad: kPad,
					}
					beforeDispatch([]memRange{srcAR}, []memRange{scrRA, scrScaleR})
					ctx.CmdBindDispatch(cb, p.castF32ToFP8Row, unsafe.Pointer(&cpc), uint32(unsafe.Sizeof(cpc)), [3]uint32{M, batchA, 1})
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
				switch {
				case M >= 128 && N >= 64 && N%128 != 0 && N%64 == 0 && wgs128x64 >= 64:
					ctx.CmdBindDispatch(cb, p.gemmCoopFP8_128x64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(N + 63) / 64, (M + 127) / 128, batch})
				case M >= 64 && N >= 128 && wgs64x128 >= 64:
					ctx.CmdBindDispatch(cb, p.gemmCoopFP8_64x128, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(N + 127) / 128, (M + 63) / 64, batch})
				case M >= 128 && N >= 64 && wgs128x64 >= 32:
					ctx.CmdBindDispatch(cb, p.gemmCoopFP8_128x64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(N + 63) / 64, (M + 127) / 128, batch})
				default:
					ctx.CmdBindDispatch(cb, p.gemmCoopFP8_64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(N + 63) / 64, (M + 63) / 64, batch})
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
				} else if !castCache.valid || castCache.isFP8 || castCache.srcName != n.Inputs[0] ||
					castCache.rows != M || castCache.cols != K ||
					castCache.rowsPad != M || castCache.colsPad != kPad || castCache.batch != batchA {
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
						ctx.CmdBindDispatch(cb, p.castF16PadV4, unsafe.Pointer(&caPC), uint32(unsafe.Sizeof(caPC)), [3]uint32{(M*(kPad/4) + 255) / 256, batchA, 1})
					} else {
						ctx.CmdBindDispatch(cb, p.castF16Pad, unsafe.Pointer(&caPC), uint32(unsafe.Sizeof(caPC)), [3]uint32{(M*(kPad/2) + 255) / 256, batchA, 1})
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
						ctx.CmdBindDispatch(cb, p.castF16PadV4, unsafe.Pointer(&cbPC), uint32(unsafe.Sizeof(cbPC)), [3]uint32{(kPad*(nPad/4) + 255) / 256, batchB, 1})
					} else {
						ctx.CmdBindDispatch(cb, p.castF16Pad, unsafe.Pointer(&cbPC), uint32(unsafe.Sizeof(cbPC)), [3]uint32{(kPad*(nPad/2) + 255) / 256, batchB, 1})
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
			ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&spc), uint32(unsafe.Sizeof(spc)), [3]uint32{(rows*(halfDim/4) + 255) / 256, 1, 1})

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
				ctx.CmdBindDispatch(cb, p.flashDiffAttnCoopF16, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(S + 31) / 32, H, B})
			} else {
				ctx.CmdBindDispatch(cb, p.flashDiffAttn, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(S + 7) / 8, H, B})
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
			ctx.CmdBindDispatch(cb, p.modI64, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(outN + 63) / 64, 1, 1})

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
				ctx.CmdBindDispatch(cb, p.gatherSc, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(outN + 255) / 256, 1, 1})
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
				ctx.CmdBindDispatch(cb, p.gatherA0, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(outN + 255) / 256, 1, 1})
			} else {
				return fmt.Errorf("unsupported dynamic Gather axis=%d shape=%v in %q", axis, dataVI.Shape, n.Name)
			}

		default:
			return fmt.Errorf("unsupported op %q in node %q", n.OpType, n.Name)
		}
	}
	return nil
}
