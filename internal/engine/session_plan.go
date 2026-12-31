package engine

import (
	"fmt"
	"slices"

	"github.com/sasasin/shahon/internal/onnx"
)

type actPlanner struct {
	si           *onnx.ShapeInfo
	wtLocs       map[string]tensorLoc
	wtF16Locs    map[string]tensorLoc
	wtFP8Locs    map[string]tensorLoc
	fusedInScale map[string]string
	fusedMeanOut map[string]string
	tensorF16    map[string]bool
	entries      map[string]*allocEntry
	aliases      map[string]aliasInfo
	maxScratch   uint64
}

func (ap *actPlanner) resolveRoot(name string) (string, uint64) {
	rel, cur := uint64(0), name
	for {
		a, ok := ap.aliases[cur]
		if !ok {
			return cur, rel
		}
		rel += a.relOff
		cur = a.root
	}
}

func (ap *actPlanner) touchUse(name string, step int) {
	if _, isW := ap.wtLocs[name]; isW {
		return
	}
	root, _ := ap.resolveRoot(name)
	if _, isW := ap.wtLocs[root]; isW {
		return
	}
	if e, ok := ap.entries[root]; ok && step > e.lastUse {
		e.lastUse = step
	}
}

func (ap *actPlanner) ensureAlloc(name string, size uint64, step int) {
	if size == 0 {
		size = 4
	}
	ap.entries[name] = &allocEntry{name: name, size: alignUp(size, alignBytes), firstUse: step, lastUse: step}
}

func (ap *actPlanner) planSliceAlias(n *onnx.Node, outName string, stepIdx int) (handled bool, err error) {
	inVI, outVI := ap.si.Values[n.Inputs[0]], ap.si.Values[outName]
	starts, _ := ap.si.Constants[n.Inputs[1]].AsInt64()
	axes := make([]int64, len(starts))
	for i := range axes {
		axes[i] = int64(i)
	}
	if len(n.Inputs) > 3 && n.Inputs[3] != "" {
		axes, _ = ap.si.Constants[n.Inputs[3]].AsInt64()
	}
	steps := make([]int64, len(starts))
	for i := range steps {
		steps[i] = 1
	}
	if len(n.Inputs) > 4 && n.Inputs[4] != "" {
		steps, _ = ap.si.Constants[n.Inputs[4]].AsInt64()
	}
	if slices.Equal(inVI.Shape, outVI.Shape) && steps[0] == 1 {
		root, rel := ap.resolveRoot(n.Inputs[0])
		ap.aliases[outName] = aliasInfo{root: root, relOff: rel}
		ap.touchUse(root, stepIdx)
		return true, nil
	}
	if len(axes) == 1 && len(inVI.Shape) == 4 && (axes[0] == 1 || axes[0] == -3) && steps[0] == 1 {
		if inVI.Shape[0] > 1 {
			return false, nil
		}
		st := max(int64(0), starts[0])
		if starts[0] < 0 {
			st = max(int64(0), starts[0]+inVI.Shape[1])
		}
		byteOff := uint64(st*inVI.Shape[2]*inVI.Shape[3]) * uint64(dtypeBytes(inVI.DataType))
		root, rel := ap.resolveRoot(n.Inputs[0])
		ap.aliases[outName] = aliasInfo{root: root, relOff: rel + byteOff}
		ap.touchUse(root, stepIdx)
		return true, nil
	}
	return false, fmt.Errorf("unsupported Slice %v -> %v axes=%v in node %q", inVI.Shape, outVI.Shape, axes, n.Name)
}

func (ap *actPlanner) planConvScratch(n *onnx.Node, outName string, stepIdx int, useCoopF16 bool) error {
	xVI, wVI, outVI := ap.si.Values[n.Inputs[0]], ap.si.Values[n.Inputs[1]], ap.si.Values[outName]
	group, kH, kW := n.AttrInt("group", 1), wVI.Shape[2], wVI.Shape[3]
	cin, cout, bSize, oHW := int(xVI.Shape[1]), int(wVI.Shape[0]), max(1, int(xVI.Shape[0])), int(outVI.Shape[2]*outVI.Shape[3])
	if meanName, ok := ap.fusedMeanOut[outName]; ok {
		if mVI, okM := ap.si.Values[meanName]; okM {
			ap.ensureAlloc(meanName, uint64(numElems(mVI.Shape)*tensorElemBytes(ap.tensorF16, meanName, mVI.DataType)), stepIdx)
		}
	}
	if group != 1 {
		return nil
	}
	switch {
	case kH == 1 && kW == 1:
		if useCoopF16 && oHW > 1 {
			if skName, ok := ap.fusedInScale[outName]; ok {
				ap.touchUse(skName, stepIdx)
			}
			kPad, nPad := alignUpInt(cin, 32), alignUpInt(oHW, 8)
			sc := alignUp(uint64(bSize*kPad*nPad*2), alignBytes)
			if sk := chooseConv1x1SplitK(uint32(cout), uint32(oHW), uint32(kPad)); sk > 1 {
				sc += alignUp(uint64(bSize)*uint64(sk)*uint64(cout)*uint64(oHW)*4, alignBytes)
			}
			ap.maxScratch = max(ap.maxScratch, sc)
		}
	case kH == 3 && kW == 3:
		ap.planConv3x3Scratch(n, xVI, wVI, outVI, useCoopF16)
	default:
		return fmt.Errorf("unsupported Conv kernel %dx%d group=%d", kH, kW, group)
	}
	return nil
}

func (ap *actPlanner) planConv3x3Scratch(n *onnx.Node, xVI, wVI, outVI onnx.ValueInfo, useCoopF16 bool) {
	cin, cout, bSize := int(xVI.Shape[1]), int(wVI.Shape[0]), max(1, int(xVI.Shape[0]))
	oH, oW := int(outVI.Shape[2]), int(outVI.Shape[3])
	oHW := oH * oW
	if !useCoopF16 || oHW <= 1 {
		ap.maxScratch = max(ap.maxScratch, alignUp(uint64(cin*9*oHW*4), alignBytes))
		return
	}
	switch {
	case isWinogradF4x4Eligible(n, xVI, wVI, outVI):
		_, tilesW, chunkRows := winograd4ChunkRows(bSize, cout, cin, oH, oW, 2)
		ntPadTotal, cinPad := alignUpInt(chunkRows*tilesW, 8)*bSize, alignUpInt(cin, 32)
		sc := alignUp(uint64(36)*uint64(cinPad)*uint64(ntPadTotal)*2, alignBytes) + alignUp(uint64(36)*uint64(cout)*uint64(ntPadTotal)*2, alignBytes)
		ap.maxScratch = max(ap.maxScratch, sc)
	case isWinogradF2x2Eligible(n, xVI, wVI, outVI):
		_, tilesW, chunkRows := winogradChunkRows(bSize, cout, cin, oH, oW)
		ntPadTotal, cinPad := alignUpInt(chunkRows*tilesW, 8)*bSize, alignUpInt(cin, 32)
		sc := alignUp(uint64(16)*uint64(cinPad)*uint64(ntPadTotal)*2, alignBytes) + alignUp(uint64(16)*uint64(cout)*uint64(ntPadTotal)*2, alignBytes)
		ap.maxScratch = max(ap.maxScratch, sc)
	case cout > 8:
		if _, splitK := chooseConv3x3Plan(uint32(cout), uint32(oHW), uint32(alignUpInt(cin, 32))); splitK > 1 {
			ap.maxScratch = max(ap.maxScratch, alignUp(uint64(splitK)*uint64(cout)*uint64(oHW)*4, alignBytes))
		}
	}
}

func (ap *actPlanner) planMatMulScratch(n *onnx.Node, outVI onnx.ValueInfo) {
	aVI, bVI := ap.si.Values[n.Inputs[0]], ap.si.Values[n.Inputs[1]]
	M, K, N := int(aVI.Shape[len(aVI.Shape)-2]), int(aVI.Shape[len(aVI.Shape)-1]), int(bVI.Shape[len(bVI.Shape)-1])
	batch := int(numElems(outVI.Shape)) / (M * N)
	batchA := batch
	if int(numElems(aVI.Shape)) <= M*K {
		batchA = 1
	}
	if _, ok8 := ap.wtFP8Locs[n.Inputs[1]]; ok8 {
		kPad8 := alignUpInt(K, 64)
		ap.maxScratch = max(ap.maxScratch, alignUp(uint64(batchA*M*kPad8), alignBytes)+alignUp(uint64(batchA*M*4), alignBytes))
		return
	}
	kPad, nPad := alignUpInt(K, 32), alignUpInt(N, 8)
	sc := alignUp(uint64(batchA*M*kPad*2), alignBytes)
	if _, ok := ap.wtF16Locs[n.Inputs[1]]; !ok {
		batchB := batch
		if int(numElems(bVI.Shape)) <= K*N {
			batchB = 1
		}
		sc += alignUp(uint64(batchB*kPad*nPad*2), alignBytes)
	}
	ap.maxScratch = max(ap.maxScratch, sc)
}

func (ap *actPlanner) tryPlanAlias(n *onnx.Node, outName string, stepIdx int) (bool, error) {
	switch n.OpType {
	case "Identity", "Reshape":
		root, rel := ap.resolveRoot(n.Inputs[0])
		ap.aliases[outName] = aliasInfo{root: root, relOff: rel}
		ap.touchUse(root, stepIdx)
		return true, nil
	case "Cast":
		inVI, outVI := ap.si.Values[n.Inputs[0]], ap.si.Values[outName]
		if inVI.DataType != outVI.DataType {
			return false, fmt.Errorf("unsupported Cast %s -> %s in node %q", inVI.DataType, outVI.DataType, n.Name)
		}
		root, rel := ap.resolveRoot(n.Inputs[0])
		ap.aliases[outName] = aliasInfo{root: root, relOff: rel}
		ap.touchUse(root, stepIdx)
		return true, nil
	case "Slice":
		return ap.planSliceAlias(n, outName, stepIdx)
	}
	return false, nil
}

func packArenaIntervals(entries map[string]*allocEntry) uint64 {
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
			pos = max(pos, iv.end)
		}
		e.offset = pos
		active = append(active, interval{start: pos, end: pos + e.size, lastUse: e.lastUse})
		totalAct = max(totalAct, pos+e.size)
	}
	if totalAct == 0 {
		return alignBytes
	}
	return alignUp(totalAct, alignBytes)
}

func planActivations(g *onnx.Graph, si *onnx.ShapeInfo, pw packedWeights, fusedInScale, fusedMeanOut map[string]string, useCoopF16 bool) (actBytes, scratchBytes uint64, tensorF16 map[string]bool, entries map[string]*allocEntry, aliases map[string]aliasInfo, err error) {
	tensorF16 = planTensorF16(g, si, useCoopF16, len(pw.wtFP8Locs) == 0)
	ap := actPlanner{
		si: si, wtLocs: pw.wtLocs, wtF16Locs: pw.wtF16Locs, wtFP8Locs: pw.wtFP8Locs,
		fusedInScale: fusedInScale, fusedMeanOut: fusedMeanOut, tensorF16: tensorF16,
		entries: make(map[string]*allocEntry, len(g.Inputs)+len(g.Nodes)),
		aliases: make(map[string]aliasInfo, len(g.Nodes)),
	}
	for _, inp := range g.Inputs {
		vi := si.Values[inp.Name]
		ap.ensureAlloc(inp.Name, uint64(numElems(vi.Shape)*dtypeBytes(vi.DataType)), 0)
	}
	for step, n := range g.Nodes {
		stepIdx := step + 1
		for _, inp := range n.Inputs {
			if inp != "" {
				ap.touchUse(inp, stepIdx)
			}
		}
		outName := n.Outputs[0]
		if aliased, err := ap.tryPlanAlias(n, outName, stepIdx); err != nil {
			return 0, 0, nil, nil, nil, err
		} else if aliased {
			continue
		}
		outVI := si.Values[outName]
		if n.OpType == "Conv" {
			if err := ap.planConvScratch(n, outName, stepIdx, useCoopF16); err != nil {
				return 0, 0, nil, nil, nil, err
			}
		} else if useCoopF16 && n.OpType == "MatMul" {
			ap.planMatMulScratch(n, outVI)
		}
		ap.ensureAlloc(outName, uint64(numElems(outVI.Shape)*tensorElemBytes(tensorF16, outName, outVI.DataType)), stepIdx)
	}
	endStep := len(g.Nodes) + 1
	for _, out := range g.Outputs {
		ap.touchUse(out.Name, endStep)
	}
	planConcatZeroCopy(g, si, pw.wtLocs, tensorF16, ap.entries, ap.aliases)
	return packArenaIntervals(ap.entries), ap.maxScratch, tensorF16, ap.entries, ap.aliases, nil
}
