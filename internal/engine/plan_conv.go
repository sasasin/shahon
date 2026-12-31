package engine

import (
	"github.com/sasasin/shahon/internal/onnx"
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
	tilesH, tilesW = (oH+1)/2, (oW+1)/2
	batch = max(batch, 1)
	cinPad := alignUpInt(cin, 32)
	ntPad := alignUpInt(tilesH*tilesW, 8) * batch
	totalVM := uint64(16) * uint64(cinPad+cout) * uint64(ntPad) * 2
	const l2Target = 56 << 20
	if totalVM <= l2Target {
		return tilesH, tilesW, tilesH
	}
	nChunks := int((totalVM + l2Target - 1) / l2Target)
	return tilesH, tilesW, max((tilesH+nChunks-1)/nChunks, 8)
}

func winograd4ChunkRows(batch, cout, cin, oH, oW, mElem int) (tilesH, tilesW, chunkRows int) {
	tilesH, tilesW = (oH+3)/4, (oW+3)/4
	batch = max(batch, 1)
	if mElem <= 0 {
		mElem = 2
	}
	cinPad := alignUpInt(cin, 32)
	ntPad := alignUpInt(tilesH*tilesW, 8) * batch
	totalVM := uint64(36) * (uint64(cinPad)*2 + uint64(cout)*uint64(mElem)) * uint64(ntPad)
	const l2Target = 56 << 20
	if totalVM <= l2Target {
		return tilesH, tilesW, tilesH
	}
	nChunks := int((totalVM + l2Target - 1) / l2Target)
	return tilesH, tilesW, max((tilesH+nChunks-1)/nChunks, 4)
}

func isWinogradF4x4Eligible(n *onnx.Node, xVI, wVI, outVI onnx.ValueInfo) bool {
	if !isWinogradF2x2Eligible(n, xVI, wVI, outVI) {
		return false
	}
	return outVI.Shape[3]%2 == 0 && outVI.Shape[2] >= 48 && xVI.Shape[1] >= 96
}

func isWinogradF2x2Eligible(n *onnx.Node, xVI, wVI, outVI onnx.ValueInfo) bool {
	if n.OpType != "Conv" || n.AttrInt("group", 1) != 1 || wVI.Shape[2] != 3 || wVI.Shape[3] != 3 {
		return false
	}
	if st := n.AttrInts("strides"); (len(st) >= 1 && st[0] != 1) || (len(st) >= 2 && st[1] != 1) {
		return false
	}
	pads := n.AttrInts("pads")
	if len(pads) != 4 || pads[0] != 1 || pads[1] != 1 || pads[2] != 1 || pads[3] != 1 {
		return false
	}
	if dils := n.AttrInts("dilations"); (len(dils) >= 1 && dils[0] != 1) || (len(dils) >= 2 && dils[1] != 1) {
		return false
	}
	cout, cin, oH, oW := wVI.Shape[0], xVI.Shape[1], outVI.Shape[2], outVI.Shape[3]
	return xVI.Shape[2] == oH && xVI.Shape[3] == oW && cout >= 128 && cin >= 64 && oH >= 16 && oW >= 16
}

func chooseConv3x396Plan(cout, N, cinPad uint32) (int, uint32, bool) {
	if cout < 96 || N < 128 || cout%96 != 0 || cout%128 == 0 {
		return 0, 0, false
	}
	if ((N+127)/128)*((cout+95)/96) >= 64 {
		return 3, 1, true
	}
	if N >= 1024 && cinPad >= 256 {
		wgs64x128 := ((N + 127) / 128) * ((cout + 63) / 64)
		sk := min(uint32(4), (64+wgs64x128-1)/wgs64x128)
		return 2, max(min(sk, cinPad/64), 2), true
	}
	return 0, 0, false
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
	if tm, sk, ok := chooseConv3x396Plan(cout, N, cinPad); ok {
		return tm, sk
	}
	wgs128 := ((N + 127) / 128) * ((cout + 127) / 128)
	if cout >= 128 && N >= 128 && wgs128 >= 64 {
		return 1, 1
	}
	wgs64 := ((N + 63) / 64) * ((cout + 63) / 64)
	if wgs64 < 64 && cinPad >= 256 {
		if cinPad >= 512 && wgs64 <= 32 {
			return 0, 4
		}
		sk := min(uint32(4), (64+wgs64-1)/wgs64)
		return 0, max(min(sk, cinPad/64), 2)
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
	if dt == onnx.DTypeBool {
		return 4
	}
	if b := dt.ByteSize(); b > 0 {
		return int64(b)
	}
	return 4
}

type concatAliasCtx struct {
	si        *onnx.ShapeInfo
	wtLocs    map[string]tensorLoc
	tensorF16 map[string]bool
	entries   map[string]*allocEntry
	aliases   map[string]aliasInfo
	useCounts map[string]int
	prodByOut map[string]*onnx.Node
	graphIns  map[string]bool
	graphOuts map[string]bool
}

func (c *concatAliasCtx) canAliasProducer(prod *onnx.Node, batch uint64) bool {
	if batch == 1 {
		switch prod.OpType {
		case "Concat", "Identity", "Reshape", "Cast", "Slice":
			return false
		default:
			return true
		}
	}
	switch prod.OpType {
	case "Conv", "BatchNormalization", "Resize":
		return true
	case "Mul":
		if len(prod.Inputs) >= 2 {
			_, _, _, ok := isChanMulShape(c.si.Values[prod.Inputs[0]].Shape, c.si.Values[prod.Inputs[1]].Shape)
			return ok
		}
	}
	return false
}

func (c *concatAliasCtx) aliasNode(n *onnx.Node) {
	if n.OpType != "Concat" || n.AttrInt("axis", 0) != 1 || len(n.Outputs) != 1 {
		return
	}
	outName := n.Outputs[0]
	outVI, okO := c.si.Values[outName]
	if !okO || len(outVI.Shape) != 4 || outVI.Shape[0] < 1 {
		return
	}
	B := uint64(outVI.Shape[0])
	if _, isW := c.wtLocs[outName]; isW {
		return
	}
	if _, isA := c.aliases[outName]; isA {
		return
	}
	outE, okE := c.entries[outName]
	if !okE || (B > 1 && (outE.size/B)%16 != 0) {
		return
	}
	outBatchSz, subOff := outE.size/B, uint64(0)
	for _, inp := range n.Inputs {
		inVI, okI := c.si.Values[inp]
		if !okI {
			return
		}
		sz := uint64(numElems(inVI.Shape)*tensorElemBytes(c.tensorF16, inp, inVI.DataType)) / B
		c.tryAliasInput(aliasInputSpec{inp: inp, outName: outName, batch: B, outBatchSz: outBatchSz, subOff: subOff, sz: sz, outE: outE})
		subOff += sz
	}
}

type aliasInputSpec struct {
	inp, outName      string
	batch, outBatchSz uint64
	subOff, sz        uint64
	outE              *allocEntry
}

func (c *concatAliasCtx) tryAliasInput(s aliasInputSpec) {
	if s.subOff%16 != 0 || c.graphIns[s.inp] || c.graphOuts[s.inp] || c.useCounts[s.inp] != 1 {
		return
	}
	if _, isW := c.wtLocs[s.inp]; isW {
		return
	}
	if _, isA := c.aliases[s.inp]; isA {
		return
	}
	inE, hasE := c.entries[s.inp]
	prod := c.prodByOut[s.inp]
	if !hasE || prod == nil || s.subOff+s.sz > s.outBatchSz || !c.canAliasProducer(prod, s.batch) {
		return
	}
	bs := uint64(0)
	if s.batch > 1 {
		bs = s.outBatchSz
	}
	c.aliases[s.inp] = aliasInfo{root: s.outName, relOff: s.subOff, batchStride: bs}
	s.outE.firstUse = min(s.outE.firstUse, inE.firstUse)
	delete(c.entries, s.inp)
}

func planConcatZeroCopy(
	g *onnx.Graph,
	si *onnx.ShapeInfo,
	wtLocs map[string]tensorLoc,
	tensorF16 map[string]bool,
	entries map[string]*allocEntry,
	aliases map[string]aliasInfo,
) {
	ctx := concatAliasCtx{
		si: si, wtLocs: wtLocs, tensorF16: tensorF16, entries: entries, aliases: aliases,
		useCounts: buildUseCounts(g),
		prodByOut: make(map[string]*onnx.Node, len(g.Nodes)),
		graphIns:  make(map[string]bool, len(g.Inputs)),
		graphOuts: make(map[string]bool, len(g.Outputs)),
	}
	for _, n := range g.Nodes {
		if len(n.Outputs) == 1 && n.Outputs[0] != "" {
			ctx.prodByOut[n.Outputs[0]] = n
		}
	}
	for _, inp := range g.Inputs {
		ctx.graphIns[inp.Name] = true
	}
	for _, out := range g.Outputs {
		ctx.graphOuts[out.Name] = true
	}
	for _, n := range g.Nodes {
		ctx.aliasNode(n)
	}
}
