package textline

import (
	"math"
	"slices"
)

type blockLineParam struct {
	d          int
	doubleline int
	size       float32
}

type blockParam struct {
	d, p, count int
	size        float32
	xMin, xMax  float32
	yMin, yMax  float32
}

const allowSizeDiff = 0.5

type blockLinkCtx struct {
	d              *detector
	boxes          []charbox
	chainNext      [][]int
	chainPrev      [][]int
	chainIDMap     []int32
	lineBoxChain   [][]int
	lineparams     []blockLineParam
	lineBlocker    []bool
	bw, bh         int
	allowWidthNext float64
}

func (c *blockLinkCtx) tryLinkNeighbor(chainid, otherChain int, hori bool) bool {
	if otherChain < 0 || otherChain == chainid {
		return false
	}
	if (hori && c.lineparams[otherChain].d == 1) || (!hori && c.lineparams[otherChain].d == 2) {
		return true
	}
	avgSize := 0.5 * float64(c.lineparams[chainid].size+c.lineparams[otherChain].size)
	if math.Abs(float64(c.lineparams[otherChain].size-c.lineparams[chainid].size))/avgSize > allowSizeDiff {
		return false
	}
	if slices.Contains(c.chainNext[chainid], otherChain) {
		return false
	}
	_, w2, h2, startCX2, startCY2, _, _ := c.d.searchChainScratch(c.lineBoxChain[otherChain], c.boxes)
	_, w1, h1, startCX1, startCY1, _, _ := c.d.searchChainScratch(c.lineBoxChain[chainid], c.boxes)
	closeEnough := false
	if hori {
		maxH := max(h1, h2)
		closeEnough = float64(startCY2)-maxH-float64(startCY1) < maxH*c.allowWidthNext
	} else {
		maxW := max(w1, w2)
		closeEnough = (float64(startCX1)-maxW/2)-(float64(startCX2)+maxW/2) < maxW*c.allowWidthNext
	}
	if !closeEnough {
		return true
	}
	c.chainNext[chainid] = append(c.chainNext[chainid], otherChain)
	c.chainPrev[otherChain] = append(c.chainPrev[otherChain], chainid)
	return false
}

func (c *blockLinkCtx) scanRay(chainid, xi, yi int, stepLimit float64, hori bool) {
	if xi < 0 || yi < 0 || xi >= c.bw || yi >= c.bh || c.lineBlocker[yi*c.bw+xi] {
		return
	}
	if hori {
		ypLim := float64(yi) + stepLimit
		for yp := yi; float64(yp) < ypLim; yp++ {
			if yp < 0 || yp >= c.bh {
				continue
			}
			idx := yp*c.bw + xi
			if c.lineBlocker[idx] || c.tryLinkNeighbor(chainid, int(c.chainIDMap[idx]), true) {
				break
			}
		}
		return
	}
	row, xpLim := yi*c.bw, float64(xi)-stepLimit
	for xp := xi; float64(xp) > xpLim; xp-- {
		if xp < 0 || xp >= c.bw {
			continue
		}
		idx := row + xp
		if c.lineBlocker[idx] || c.tryLinkNeighbor(chainid, int(c.chainIDMap[idx]), false) {
			break
		}
	}
}

func (c *blockLinkCtx) processLines(idMax int) {
	scanwidthNextBlock := 1.0 + c.allowWidthNext
	for chainid := range idMax {
		if len(c.lineBoxChain[chainid]) < 2 || len(c.chainNext[chainid]) > 0 {
			continue
		}
		x, y, _, w, h := c.d.makeTrackLine(c.boxes, c.lineBoxChain, c.lineBlocker, chainid, 1)
		if len(x) == 0 || len(y) == 0 {
			continue
		}
		dir := c.lineparams[chainid].d
		if dir != 1 && dir != 2 {
			continue
		}
		stepLimit := max(w, h) / float64(boxScale) * scanwidthNextBlock
		hori := dir == 2
		for i := range x {
			c.scanRay(chainid, x[i]/boxScale, y[i]/boxScale, stepLimit, hori)
		}
	}
}

type rootSearchCtx struct {
	chainPrev [][]int
	inRoot    []bool
	inTmp     []bool
	inStack   []bool
	tmpIDs    []int
	stack     []int
}

func (r *rootSearchCtx) findRoot(curID int) bool {
	r.stack = r.stack[:0]
	for _, id := range r.chainPrev[curID] {
		r.stack = append(r.stack, id)
		r.inStack[id] = true
	}
	r.tmpIDs = r.tmpIDs[:0]
	foundRoot := false
	for len(r.stack) > 0 {
		j := r.stack[len(r.stack)-1]
		r.stack = r.stack[:len(r.stack)-1]
		r.inStack[j] = false
		if len(r.chainPrev[j]) == 0 || r.inRoot[j] {
			foundRoot = true
			break
		}
		if r.inTmp[j] {
			continue
		}
		r.inTmp[j] = true
		r.tmpIDs = append(r.tmpIDs, j)
		for _, id := range r.chainPrev[j] {
			if !r.inStack[id] {
				r.inStack[id] = true
				r.stack = append(r.stack, id)
			}
		}
	}
	for _, id := range r.stack {
		r.inStack[id] = false
	}
	for _, id := range r.tmpIDs {
		r.inTmp[id] = false
	}
	return foundRoot
}

func collectChainBlock(curID int, chainNext [][]int, doneBlock, inTmpBlock, inStack []bool, stack []int) ([]int, []int) {
	stack = append(stack[:0], curID)
	inStack[curID] = true
	var tmpBlock []int
	for len(stack) > 0 {
		j := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		inStack[j] = false
		if doneBlock[j] || inTmpBlock[j] {
			continue
		}
		inTmpBlock[j] = true
		tmpBlock = append(tmpBlock, j)
		for _, cid := range chainNext[j] {
			if !inStack[cid] {
				inStack[cid] = true
				stack = append(stack, cid)
			}
		}
	}
	for _, id := range tmpBlock {
		inTmpBlock[id] = false
		doneBlock[id] = true
	}
	slices.Sort(tmpBlock)
	return slices.Compact(tmpBlock), stack
}

func (d *detector) blockChainSearch(idMax int, chainNext, chainPrev [][]int) [][]int {
	d.logf("block chain check\n")
	rc := rootSearchCtx{
		chainPrev: chainPrev,
		inRoot:    make([]bool, idMax),
		inTmp:     make([]bool, idMax),
		inStack:   make([]bool, idMax),
	}
	var chainRoot []int
	for curID := range idMax {
		if len(chainPrev[curID]) == 0 {
			if !rc.inRoot[curID] {
				rc.inRoot[curID] = true
				chainRoot = append(chainRoot, curID)
			}
			continue
		}
		if !rc.findRoot(curID) {
			rc.inRoot[curID] = true
			chainRoot = append(chainRoot, curID)
		}
	}
	doneBlock, inTmpBlock := make([]bool, idMax), make([]bool, idMax)
	blockChain := make([][]int, 0, len(chainRoot))
	stack := rc.stack
	for _, curID := range chainRoot {
		var tmpBlock []int
		tmpBlock, stack = collectChainBlock(curID, chainNext, doneBlock, inTmpBlock, rc.inStack, stack)
		blockChain = append(blockChain, tmpBlock)
	}
	return blockChain
}

func computeLineHeadPos(idMax int, boxes []charbox, lineBoxChain [][]int) []float32 {
	headP := make([]float32, idMax)
	for chainid := range idMax {
		ch := lineBoxChain[chainid]
		if len(ch) < 2 {
			continue
		}
		hori := (boxes[ch[0]].subtype & 1) == 0
		var sum float32
		count := 0
		for _, idx := range ch {
			if (boxes[idx].subtype & (2 + 4)) == (2 + 4) {
				continue
			}
			if hori {
				sum += boxes[idx].cy
			} else {
				sum += boxes[idx].cx
			}
			count++
		}
		headP[chainid] = sum / float32(max(count, 1))
	}
	return headP
}

func splitBlock(idMax int, blockChain [][]int, boxes []charbox, lineBoxChain [][]int) [][]int {
	headP := computeLineHeadPos(idMax, boxes, lineBoxChain)
	var result [][]int
	for _, block := range blockChain {
		if len(block) < 4 {
			result = append(result, block)
			continue
		}
		var sumDiff float32
		headDiff := make([]float32, len(block)-1)
		for i := 0; i < len(block)-1; i++ {
			df := float32(math.Abs(float64(headP[block[i+1]] - headP[block[i]])))
			headDiff[i] = df
			sumDiff += df
		}
		thresh := float32(float64(sumDiff/float32(len(headDiff))) * 2.5)
		start := 0
		for i := 1; i < len(block); i++ {
			if headDiff[i-1] > thresh {
				result = append(result, slices.Clone(block[start:i]))
				start = i
			}
		}
		result = append(result, slices.Clone(block[start:]))
	}
	return result
}

func countDoubleLineRuns(ch []int, bs []charbox) (chainid, count int) {
	count1, count2, chainid := 0, 0, -1
	for _, boxid := range ch {
		chainid = int(bs[boxid].idx)
		if chainid < 0 {
			continue
		}
		switch bs[boxid].doubleLine {
		case 0:
			if count1 > 1 || count2 > 1 {
				count++
			}
			count1, count2 = 0, 0
		case 1:
			count1++
		case 2:
			count2++
		}
	}
	if count1 > 1 || count2 > 1 {
		count++
	}
	return chainid, count
}

func buildBlockLineChains(idMax int, bs []charbox) ([][]int, []blockLineParam) {
	lineBoxChain := make([][]int, idMax)
	lineparams := make([]blockLineParam, idMax)
	for i := range bs {
		box := &bs[i]
		if box.idx < 0 || (box.subtype&(2+4)) == (2+4) || (box.subtype&32) == 32 {
			continue
		}
		idx := int(box.idx)
		lineBoxChain[idx] = append(lineBoxChain[idx], int(box.id))
		lineparams[idx].size = max(lineparams[idx].size, max(box.w, box.h))
		switch {
		case len(lineBoxChain[idx]) <= 1:
			lineparams[idx].d = 0
		case (box.subtype & 1) == 0:
			lineparams[idx].d = 2
		default:
			lineparams[idx].d = 1
		}
	}
	for _, ch := range lineBoxChain {
		if len(ch) == 0 {
			continue
		}
		if chainid, count := countDoubleLineRuns(ch, bs); chainid >= 0 {
			lineparams[chainid].doubleline = count
		}
		sortChain(ch, bs)
	}
	return lineBoxChain, lineparams
}

func computeBlockParams(bs []charbox, blockChain [][]int, idMax, w, h int) []blockParam {
	blockparams := make([]blockParam, len(blockChain))
	maxWX, maxWY := float32(w*boxScale), float32(h*boxScale)
	for i := range blockparams {
		blockparams[i] = blockParam{p: -1, xMin: maxWX, yMin: maxWY}
	}
	blockIDOfChain := make([]int, idMax)
	for i := range blockIDOfChain {
		blockIDOfChain[i] = -1
	}
	for i, bc := range blockChain {
		for _, c := range bc {
			blockIDOfChain[c] = i
		}
	}
	for i := range bs {
		box := &bs[i]
		if box.idx < 0 || (box.subtype&32) == 32 {
			continue
		}
		bp := &blockparams[blockIDOfChain[box.idx]]
		if (box.subtype & 1) == 0 {
			bp.d = 0
		} else {
			bp.d = 1
		}
		bp.count++
		bp.size = max(bp.size, max(box.w, box.h))
		bp.xMin = min(bp.xMin, box.cx-box.w/2)
		bp.yMin = min(bp.yMin, box.cy-box.h/2)
		bp.xMax = max(bp.xMax, box.cx+box.w/2)
		bp.yMax = max(bp.yMax, box.cy+box.h/2)
	}
	for i := range blockparams {
		bp := &blockparams[i]
		if bp.xMin > bp.xMax {
			bp.xMin, bp.xMax = bp.xMax, bp.xMin
		}
		if bp.yMin > bp.yMax {
			bp.yMin, bp.yMax = bp.yMax, bp.yMin
		}
	}
	return blockparams
}

func cmpPageParams(pageparams []blockParam, a, b int) int {
	pa, pb := &pageparams[a], &pageparams[b]
	if pa.d*pb.d <= 0 {
		if pa.d > pb.d {
			return -1
		}
		if pa.d < pb.d {
			return 1
		}
		return 0
	}
	hori := pb.d > 0
	if pa.count > pb.count {
		hori = pa.d > 0
	}
	if hori {
		return cmpParamHori(pa, pb, a, b)
	}
	return cmpParamVert(pa, pb, a, b)
}

func cmpParamHori(pa, pb *blockParam, a, b int) int {
	if pa.xMax < pb.xMin {
		return -1
	}
	if pb.xMax < pa.xMin {
		return 1
	}
	if pa.yMax < pb.yMin {
		return -1
	}
	if pb.yMax < pa.yMin {
		return 1
	}
	if c := cmpF32(pa.yMin, pb.yMin); c != 0 {
		return c
	}
	return a - b
}

func cmpParamVert(pa, pb *blockParam, a, b int) int {
	if pa.xMin > pb.xMax {
		return -1
	}
	if pb.xMin > pa.xMax {
		return 1
	}
	if pa.yMax < pb.yMin {
		return -1
	}
	if pb.yMax < pa.yMin {
		return 1
	}
	if c := cmpF32(pb.xMax, pa.xMax); c != 0 {
		return c
	}
	return a - b
}

func assignBlocksToPages(blockparams []blockParam) ([]blockParam, []int) {
	blockIdx := make([]int, len(blockparams))
	for i := range blockIdx {
		blockIdx[i] = i
	}
	slices.SortFunc(blockIdx, func(a, b int) int {
		if a == b {
			return 0
		}
		areaA := (blockparams[a].xMax - blockparams[a].xMin) * (blockparams[a].yMax - blockparams[a].yMin)
		areaB := (blockparams[b].xMax - blockparams[b].xMin) * (blockparams[b].yMax - blockparams[b].yMin)
		if c := cmpF32(areaB, areaA); c != 0 {
			return c
		}
		return a - b
	})
	var pageparams []blockParam
	for _, bid := range blockIdx {
		bp := &blockparams[bid]
		pageidx := slices.IndexFunc(pageparams, func(pp blockParam) bool {
			return bp.xMax > pp.xMin && pp.xMax > bp.xMin
		})
		delta := -bp.count
		if bp.d == 0 {
			delta = bp.count
		}
		if pageidx < 0 {
			pageparams = append(pageparams, blockParam{d: delta, count: bp.count, xMin: bp.xMin, xMax: bp.xMax, yMin: bp.yMin, yMax: bp.yMax})
		} else {
			pp := &pageparams[pageidx]
			pp.d += delta
			pp.count += bp.count
			pp.xMin, pp.xMax = min(pp.xMin, bp.xMin), max(pp.xMax, bp.xMax)
			pp.yMin, pp.yMax = min(pp.yMin, bp.yMin), max(pp.yMax, bp.yMax)
		}
	}
	pageIdx := make([]int, len(pageparams))
	for i := range pageIdx {
		pageIdx[i] = i
	}
	slices.SortFunc(pageIdx, func(a, b int) int { return cmpPageParams(pageparams, a, b) })
	for i := range blockparams {
		bp := &blockparams[i]
		for j, pid := range pageIdx {
			pp := &pageparams[pid]
			if pp.xMin <= bp.xMin && pp.xMax >= bp.xMax && pp.yMin <= bp.yMin && pp.yMax >= bp.yMax {
				bp.p = j
				break
			}
		}
	}
	return pageparams, blockIdx
}

func sortPageBlocksHori(group []int, blockparams []blockParam) {
	slices.SortFunc(group, func(a, b int) int {
		if c := cmpF32(blockparams[a].xMin, blockparams[b].xMin); c != 0 {
			return c
		}
		if c := cmpF32(blockparams[a].yMin, blockparams[b].yMin); c != 0 {
			return c
		}
		return a - b
	})
	for it3 := 0; it3 < len(group); {
		it4 := it3 + 1
		xMin, xMax := blockparams[group[it3]].xMin, blockparams[group[it3]].xMax
		for it4 < len(group) {
			bp4 := &blockparams[group[it4]]
			if min(xMax, bp4.xMax)-max(xMin, bp4.xMin) <= 0 {
				break
			}
			xMin = min(xMin, bp4.xMin)
			// Preserve C++ quirk: uses min for xMax (make_block.cpp:489).
			xMax = min(xMax, bp4.xMax)
			it4++
		}
		if it4-it3 > 1 {
			slices.SortFunc(group[it3:it4], func(a, b int) int {
				if c := cmpF32(blockparams[a].yMin, blockparams[b].yMin); c != 0 {
					return c
				}
				if c := cmpF32(blockparams[a].xMin, blockparams[b].xMin); c != 0 {
					return c
				}
				return a - b
			})
		}
		it3 = it4
	}
}

func sortPageBlocksVert(group []int, blockparams []blockParam) {
	slices.SortFunc(group, func(a, b int) int {
		if c := cmpF32(blockparams[a].yMin, blockparams[b].yMin); c != 0 {
			return c
		}
		if c := cmpF32(blockparams[b].xMax, blockparams[a].xMax); c != 0 {
			return c
		}
		return a - b
	})
	for it3 := 0; it3 < len(group); {
		it4 := it3 + 1
		yMin, yMax := blockparams[group[it3]].yMin, blockparams[group[it3]].yMax
		for it4 < len(group) {
			bp4 := &blockparams[group[it4]]
			if min(yMax, bp4.yMax)-max(yMin, bp4.yMin) <= 0 {
				break
			}
			yMin = min(yMin, bp4.yMin)
			// Preserve C++ quirk: uses min for yMax (make_block.cpp:515).
			yMax = min(yMax, bp4.yMax)
			it4++
		}
		if it4-it3 > 1 {
			slices.SortFunc(group[it3:it4], func(a, b int) int {
				if c := cmpF32(blockparams[b].xMax, blockparams[a].xMax); c != 0 {
					return c
				}
				if c := cmpF32(blockparams[a].yMin, blockparams[b].yMin); c != 0 {
					return c
				}
				return a - b
			})
		}
		it3 = it4
	}
}

func sortBlocksInPages(blockIdx []int, blockparams, pageparams []blockParam) {
	for i := range blockIdx {
		blockIdx[i] = i
	}
	slices.SortFunc(blockIdx, func(a, b int) int {
		if blockparams[a].p != blockparams[b].p {
			return blockparams[a].p - blockparams[b].p
		}
		return a - b
	})
	for it := 0; it < len(blockIdx); {
		p := blockparams[blockIdx[it]].p
		it2 := it + 1
		for it2 < len(blockIdx) && blockparams[blockIdx[it2]].p == p {
			it2++
		}
		if it2-it > 1 {
			// Preserve C++ quirk: indexes pageparams[p] directly (make_block.cpp:476).
			if p >= 0 && pageparams[p].d >= 0 {
				sortPageBlocksHori(blockIdx[it:it2], blockparams)
			} else {
				sortPageBlocksVert(blockIdx[it:it2], blockparams)
			}
		}
		it = it2
	}
}

func (d *detector) sortBoxesByPos(bs []charbox) {
	d.logf("sort idx\n")
	slices.SortFunc(bs, func(a, b charbox) int {
		if a.block != b.block {
			return int(a.block - b.block)
		}
		if a.idx != b.idx {
			return int(a.idx - b.idx)
		}
		if a.subidx != b.subidx {
			return int(a.subidx - b.subidx)
		}
		return int(a.subtype - b.subtype)
	})
}

func collectDoubleLineRuns(bs []charbox) [][]int {
	var tmp []int
	var doubleIdx [][]int
	prevBlock, prevLine := int32(-1), int32(-1)
	flushTmp := func() {
		if len(tmp) > 2 {
			doubleIdx = append(doubleIdx, tmp)
			tmp = nil
		} else {
			tmp = tmp[:0]
		}
	}
	for i := range bs {
		b := &bs[i]
		if prevBlock != b.block || prevLine != b.idx {
			flushTmp()
		}
		prevBlock, prevLine = b.block, b.idx
		if b.doubleLine > 0 {
			tmp = append(tmp, i)
		} else {
			flushTmp()
		}
	}
	flushTmp()
	return doubleIdx
}

func sortDoubleLineRuns(bs []charbox) {
	for _, idxlist := range collectDoubleLineRuns(bs) {
		sortIdx := make([]int, len(idxlist))
		subidx := make([]int32, len(idxlist))
		for i, id := range idxlist {
			sortIdx[i], subidx[i] = i, bs[id].subidx
		}
		hori := (bs[idxlist[0]].subtype & 1) == 0
		slices.SortFunc(sortIdx, func(a, b int) int {
			if a == b {
				return 0
			}
			ba, bb := &bs[idxlist[a]], &bs[idxlist[b]]
			if ba.doubleLine != bb.doubleLine {
				return int(ba.doubleLine - bb.doubleLine)
			}
			if hori {
				if c := cmpF32(ba.cx, bb.cx); c != 0 {
					return c
				}
			} else if c := cmpF32(ba.cy, bb.cy); c != 0 {
				return c
			}
			return a - b
		})
		slices.Sort(subidx)
		for j, si := range sortIdx {
			bs[idxlist[si]].subidx = subidx[j]
		}
	}
}

func (d *detector) makeBlock(idMax int, boxes *[]charbox, lineBlocker []bool) {
	bs := *boxes
	lineBoxChain, lineparams := buildBlockLineChains(idMax, bs)
	chainIDMap := d.createChainIDMap(bs, lineBoxChain, lineBlocker, 1.5, 1)
	ctx := blockLinkCtx{
		d: d, boxes: bs,
		chainNext: make([][]int, idMax), chainPrev: make([][]int, idMax),
		chainIDMap: chainIDMap, lineBoxChain: lineBoxChain,
		lineparams: lineparams, lineBlocker: lineBlocker,
		bw: d.width, bh: d.height, allowWidthNext: d.params.AllowWidthNext,
	}
	ctx.processLines(idMax)
	blockChain := splitBlock(idMax, d.blockChainSearch(idMax, ctx.chainNext, ctx.chainPrev), bs, lineBoxChain)
	blockparams := computeBlockParams(bs, blockChain, idMax, d.width, d.height)
	pageparams, blockIdx := assignBlocksToPages(blockparams)
	sortBlocksInPages(blockIdx, blockparams, pageparams)

	var mainBlockSize float32
	maxBlockCount := 0
	for i := range blockparams {
		if blockparams[i].count > maxBlockCount {
			mainBlockSize, maxBlockCount = blockparams[i].size, blockparams[i].count
		}
	}
	d.logf("block size %g\n", mainBlockSize)
	d.logf("id renumber %d\n", len(blockIdx))

	chainRemap := make([]int32, idMax)
	for i := range chainRemap {
		chainRemap[i] = -1
	}
	for i, bid := range blockIdx {
		for _, chainid := range blockChain[bid] {
			chainRemap[chainid] = int32(i)
		}
	}
	for i := range bs {
		if bs[i].idx >= 0 {
			bs[i].block = chainRemap[bs[i].idx]
		}
	}
	d.logf("fix idx\n")
	idxInBlock := make([][]int32, len(blockIdx))
	for i := range bs {
		if bs[i].idx >= 0 && bs[i].block >= 0 {
			idxInBlock[bs[i].block] = append(idxInBlock[bs[i].block], bs[i].idx)
		}
	}
	localIdxRemap := make([]int32, idMax)
	for _, list := range idxInBlock {
		if len(list) >= 2 {
			slices.Sort(list)
			list = slices.Compact(list)
		}
		for pos, oldIdx := range list {
			localIdxRemap[oldIdx] = int32(pos)
		}
	}
	dst := 0
	for i := range bs {
		if bs[i].idx < 0 || bs[i].block < 0 {
			continue
		}
		bs[i].idx = localIdxRemap[bs[i].idx]
		bs[dst] = bs[i]
		dst++
	}
	bs = bs[:dst]
	d.sortBoxesByPos(bs)
	d.logf("process split\n")
	sortDoubleLineRuns(bs)
	d.sortBoxesByPos(bs)
	*boxes = bs
}
