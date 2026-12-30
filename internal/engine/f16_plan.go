package engine

import (
	"github.com/sasasin/ftcn-ocr/internal/onnx"
)

func isChanMulShape(aSh, bSh []int64) (c, hw uint32, swap bool, ok bool) {
	if len(aSh) == 4 && len(bSh) == 4 && aSh[0] == bSh[0] && aSh[0] >= 1 && aSh[1] == bSh[1] && aSh[1] > 1 {
		if bSh[2] == 1 && bSh[3] == 1 && aSh[2]*aSh[3] > 1 {
			return uint32(aSh[1]), uint32(aSh[2] * aSh[3]), false, true
		}
		if aSh[2] == 1 && aSh[3] == 1 && bSh[2]*bSh[3] > 1 {
			return uint32(bSh[1]), uint32(bSh[2] * bSh[3]), true, true
		}
	}
	return 0, 0, false, false
}

// tensorElemBytes returns 2 for FP16 intermediate tensors, otherwise dtypeBytes(vi.DataType).
func tensorElemBytes(tensorF16 map[string]bool, name string, dt onnx.DataType) int64 {
	if tensorF16 != nil && tensorF16[name] {
		return 2
	}
	return dtypeBytes(dt)
}

// planTensorF16 computes the maximal safe set of intermediate FP32 tensors that can be stored
// as packed FP16 in the activation arena (internal math in every kernel remains FP32).
// Returns nil when useCoopF16 is false so PrecisionFP32 stays 100% untouched.
func planTensorF16(g *onnx.Graph, si *onnx.ShapeInfo, useCoopF16 bool, allowSwiGLUF16 bool) map[string]bool {
	if !useCoopF16 {
		return nil
	}
	isInit := make(map[string]bool, len(g.Initializers))
	for _, init := range g.Initializers {
		isInit[init.Name] = true
	}
	graphIns := make(map[string]bool, len(g.Inputs))
	for _, inp := range g.Inputs {
		graphIns[inp.Name] = true
	}
	graphOuts := make(map[string]bool, len(g.Outputs))
	for _, out := range g.Outputs {
		graphOuts[out.Name] = true
	}

	f16 := make(map[string]bool, len(g.Nodes))
	// Mark SwiGLUSplit outputs as FP16 when every consumer is MatMul input[0] with K%32==0.
	if allowSwiGLUF16 {
		for _, n := range g.Nodes {
			if n.OpType != "SwiGLUSplit" || len(n.Outputs) != 1 {
				continue
			}
			outName := n.Outputs[0]
			if outName == "" || isInit[outName] || graphIns[outName] || graphOuts[outName] {
				continue
			}
			outVI, ok := si.Values[outName]
			if !ok || outVI.DataType != onnx.DTypeFloat || len(outVI.Shape) < 2 {
				continue
			}
			halfDim := outVI.Shape[len(outVI.Shape)-1]
			if halfDim <= 0 || halfDim%32 != 0 {
				continue
			}
			f16[outName] = true
		}
	}
	// Initial optimistic marking based on producer capability.
	for _, n := range g.Nodes {
		if len(n.Outputs) != 1 {
			continue
		}
		outName := n.Outputs[0]
		if outName == "" || isInit[outName] || graphIns[outName] || graphOuts[outName] {
			continue
		}
		outVI, ok := si.Values[outName]
		if !ok || outVI.DataType != onnx.DTypeFloat || len(outVI.Shape) != 4 || outVI.Shape[0] < 1 {
			continue
		}
		switch n.OpType {
		case "Conv":
			xVI := si.Values[n.Inputs[0]]
			wVI := si.Values[n.Inputs[1]]
			if len(xVI.Shape) != 4 || len(wVI.Shape) != 4 {
				continue
			}
			group := n.AttrInt("group", 1)
			cin := xVI.Shape[1]
			iH, iW := xVI.Shape[2], xVI.Shape[3]
			cout := wVI.Shape[0]
			kH, kW := wVI.Shape[2], wVI.Shape[3]
			oH, oW := outVI.Shape[2], outVI.Shape[3]
			oHW := oH * oW
			sH := int64(1)
			if st := n.AttrInts("strides"); len(st) >= 1 {
				sH = st[0]
			}
			pT := int64(0)
			if pd := n.AttrInts("pads"); len(pd) >= 1 {
				pT = pd[0]
			}
			if group == 1 && kH == 1 && kW == 1 && oHW > 1 && oHW%8 == 0 && cout%2 == 0 {
				// Keep residual spines (attrFusedRes != 0) in FP32 to prevent compounding rounding drift.
				if n.AttrInt(attrFusedRes, 0) == 0 {
					f16[outName] = true
				}
			} else if group == cin && cin == cout && kH == 3 && kW == 3 && sH == 1 && pT == 1 && oH == iH && oW == iW && iH >= 24 && iW >= 24 && iW%2 == 0 {
				f16[outName] = true
			} else if group == 1 && kH == 3 && kW == 3 {
				// Keep Winograd residual spines and non-Winograd Conv3x3 outputs in FP32 for accuracy.
				if isWinogradF2x2Eligible(n, xVI, wVI, outVI) {
					if oW%2 == 0 && n.AttrInt(attrFusedRes, 0) == 0 {
						f16[outName] = true
					}
				}
			}
		case "BatchNormalization":
			hw := outVI.Shape[2] * outVI.Shape[3]
			if hw%8 == 0 {
				f16[outName] = true
			}
		case "Mul":
			aVI := si.Values[n.Inputs[0]]
			bVI := si.Values[n.Inputs[1]]
			if _, hw, _, ok := isChanMulShape(aVI.Shape, bVI.Shape); ok && hw%8 == 0 {
				f16[outName] = true
			}
		case "Resize":
			if outVI.Shape[3]%2 == 0 {
				f16[outName] = true
			}
		case "Concat":
			if n.AttrInt("axis", 0) != 1 {
				continue
			}
			allAligned := true
			for _, inp := range n.Inputs {
				inVI, okI := si.Values[inp]
				if !okI || inVI.DataType != onnx.DTypeFloat || numElems(inVI.Shape)%8 != 0 {
					allAligned = false
					break
				}
			}
			if allAligned {
				f16[outName] = true
			}
		}
	}

	clearT := func(name string) bool {
		if f16[name] {
			delete(f16, name)
			return true
		}
		return false
	}

	// Fixed-point narrowing so every producer/consumer edge matches supported kernel I/O precision.
	for changed := true; changed; {
		changed = false
		for _, n := range g.Nodes {
			outName := ""
			if len(n.Outputs) == 1 {
				outName = n.Outputs[0]
			}
			switch n.OpType {
			case "Conv":
				xName := n.Inputs[0]
				xVI := si.Values[xName]
				wVI := si.Values[n.Inputs[1]]
				outVI := si.Values[outName]
				group := n.AttrInt("group", 1)
				cin := xVI.Shape[1]
				iH, iW := xVI.Shape[2], xVI.Shape[3]
				cout := wVI.Shape[0]
				kH, kW := wVI.Shape[2], wVI.Shape[3]
				oH, oW := outVI.Shape[2], outVI.Shape[3]
				oHW := oH * oW
				sH := int64(1)
				if st := n.AttrInts("strides"); len(st) >= 1 {
					sH = st[0]
				}
				pT := int64(0)
				if pd := n.AttrInts("pads"); len(pd) >= 1 {
					pT = pd[0]
				}
				resName := ""
				if n.AttrInt(attrFusedRes, 0) != 0 && len(n.Inputs) >= 4 {
					resName = n.Inputs[3]
				}
				syncRes := func() {
					if resName == "" {
						return
					}
					if f16[outName] != f16[resName] {
						if clearT(outName) {
							changed = true
						}
						if clearT(resName) {
							changed = true
						}
					}
				}
				if group == 1 && kH == 1 && kW == 1 && oHW > 1 {
					// Direct FP16 B requires K % 32 == 0 and N % 8 == 0.
					if !(cin%32 == 0 && oHW%8 == 0 && cout%2 == 0) {
						if clearT(xName) {
							changed = true
						}
					}
					syncRes()
				} else if group == 1 && kH == 1 && kW == 1 {
					// N == 1 GEMV path is FP32.
					if clearT(xName) {
						changed = true
					}
					if clearT(outName) {
						changed = true
					}
				} else if group == cin && cin == cout && kH == 3 && kW == 3 {
					elig := sH == 1 && pT == 1 && oH == iH && oW == iW && iH >= 24 && iW >= 24 && iW%2 == 0
					if !elig || f16[xName] != f16[outName] {
						if clearT(xName) {
							changed = true
						}
						if clearT(outName) {
							changed = true
						}
					}
				} else if group == 1 && kH == 3 && kW == 3 {
					if isWinogradF2x2Eligible(n, xVI, wVI, outVI) {
						syncRes()
					} else if cout <= 8 {
						if clearT(outName) {
							changed = true
						}
						if !(sH == 1 && pT == 1 && oH == iH && oW == iW) {
							if clearT(xName) {
								changed = true
							}
						}
					} else {
						tileMode, splitK := chooseConv3x3Plan(uint32(cout), uint32(oHW), uint32(alignUpInt(int(cin), 32)))
						if splitK == 1 {
							xf, yf := f16[xName], f16[outName]
							ok := (!xf && !yf) || (xf && yf) || (!xf && yf && tileMode == 0)
							if !ok {
								if clearT(xName) {
									changed = true
								}
								if clearT(outName) {
									changed = true
								}
							}
						}
						syncRes()
					}
				} else {
					if clearT(xName) {
						changed = true
					}
					if clearT(outName) {
						changed = true
					}
				}

			case "BatchNormalization":
				xName := n.Inputs[0]
				// Supports FP32->FP32, FP16->FP16, and FP32->FP16 bridge (chanAffineV4Out16).
				if f16[xName] && !f16[outName] {
					if clearT(xName) {
						changed = true
					}
				}

			case "Mul":
				aName, bName := n.Inputs[0], n.Inputs[1]
				aVI, bVI := si.Values[aName], si.Values[bName]
				if _, hw, swap, ok := isChanMulShape(aVI.Shape, bVI.Shape); ok && hw%8 == 0 {
					xName, sName := aName, bName
					if swap {
						xName, sName = bName, aName
					}
					if clearT(sName) {
						changed = true
					}
					if f16[xName] != f16[outName] {
						if clearT(xName) {
							changed = true
						}
						if clearT(outName) {
							changed = true
						}
					}
				} else {
					for _, inp := range n.Inputs {
						if clearT(inp) {
							changed = true
						}
					}
					if clearT(outName) {
						changed = true
					}
				}

			case "ReduceMean":
				xName := n.Inputs[0]
				xVI := si.Values[xName]
				if clearT(outName) {
					changed = true
				}
				if !(len(xVI.Shape) == 4 && (xVI.Shape[2]*xVI.Shape[3])%8 == 0) {
					if clearT(xName) {
						changed = true
					}
				}

			case "Resize":
				xName := n.Inputs[0]
				if f16[xName] != f16[outName] {
					if clearT(xName) {
						changed = true
					}
					if clearT(outName) {
						changed = true
					}
				}

			case "Concat":
				allF16 := f16[outName]
				for _, inp := range n.Inputs {
					if !f16[inp] {
						allF16 = false
						break
					}
				}
				if !allF16 {
					if clearT(outName) {
						changed = true
					}
					for _, inp := range n.Inputs {
						if clearT(inp) {
							changed = true
						}
					}
				}

			case "SwiGLUSplit":
				// Input is always FP32 from fused MatMul; output may be FP16 for direct MatMul handoff.
				if clearT(n.Inputs[0]) {
					changed = true
				}

			case "MatMul":
				// Only input[0] may be FP16 when K % 32 == 0 (direct handoff from SwiGLUSplit).
				for ii, inp := range n.Inputs {
					if inp == "" {
						continue
					}
					if ii == 0 {
						aVI, okA := si.Values[inp]
						if okA && len(aVI.Shape) >= 2 && aVI.Shape[len(aVI.Shape)-1]%32 == 0 {
							continue
						}
					}
					if clearT(inp) {
						changed = true
					}
				}
				if outName != "" && clearT(outName) {
					changed = true
				}

			default:
				for _, inp := range n.Inputs {
					if inp != "" && clearT(inp) {
						changed = true
					}
				}
				if outName != "" && clearT(outName) {
					changed = true
				}
			}
		}
	}

	return f16
}
