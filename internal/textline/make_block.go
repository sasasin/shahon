package textline

import (
	"math"
	"slices"
)

type blockLineParam struct {
	d          int
	doubleline int
	count      int
	size       float32
}

const allowSizeDiff = 0.5

func (d *detector) processBlockLines(
	idMax int,
	boxes []charbox,
	chainNext [][]int,
	chainPrev [][]int,
	chainIDMap []int32,
	lineBoxChain [][]int,
	lineparams []blockLineParam,
	lineBlocker []bool,
) {
	bw, bh := d.width, d.height
	allowWidthNext := d.params.AllowWidthNext
	scanwidthNextBlock := 1.0 + allowWidthNext

	for chainid := 0; chainid < idMax; chainid++ {
		if len(lineBoxChain[chainid]) < 2 {
			continue
		}
		if len(chainNext[chainid]) > 0 {
			continue
		}
		x, y, _, w, h := d.makeTrackLine(boxes, lineBoxChain, lineBlocker, chainid, 1)
		if len(x) == 0 || len(y) == 0 {
			continue
		}
		sS := max(w, h)
		stepLimit := sS / float64(boxScale) * scanwidthNextBlock

		if lineparams[chainid].d == 2 {
			// Horizontal
			for i := range x {
				xi := x[i] / boxScale
				yi := y[i] / boxScale
				if xi < 0 || yi < 0 || xi >= bw || yi >= bh {
					continue
				}
				if lineBlocker[yi*bw+xi] {
					continue
				}
				ypLim := float64(yi) + stepLimit
				for yp := yi; float64(yp) < ypLim; yp++ {
					if yp < 0 || yp >= bh {
						continue
					}
					idx := yp*bw + xi
					if lineBlocker[idx] {
						break
					}
					otherChain := int(chainIDMap[idx])
					if otherChain < 0 || otherChain == chainid {
						continue
					}
					if lineparams[otherChain].d == 1 {
						break
					}
					avgSize := 0.5 * float64(lineparams[chainid].size+lineparams[otherChain].size)
					if math.Abs(float64(lineparams[otherChain].size-lineparams[chainid].size))/avgSize > allowSizeDiff {
						continue
					}
					if !slices.Contains(chainNext[chainid], otherChain) {
						_, _, h2, _, startCY2, _, _ := d.searchChainScratch(lineBoxChain[otherChain], boxes)
						_, _, h1, _, startCY1, _, _ := d.searchChainScratch(lineBoxChain[chainid], boxes)
						maxH := max(h1, h2)
						if float64(startCY2)-maxH-float64(startCY1) < maxH*allowWidthNext {
							chainNext[chainid] = append(chainNext[chainid], otherChain)
							chainPrev[otherChain] = append(chainPrev[otherChain], chainid)
						} else {
							break
						}
					}
				}
			}
		} else if lineparams[chainid].d == 1 {
			// Vertical
			for i := range x {
				xi := x[i] / boxScale
				yi := y[i] / boxScale
				if xi < 0 || yi < 0 || xi >= bw || yi >= bh {
					continue
				}
				row := yi * bw
				if lineBlocker[row+xi] {
					continue
				}
				xpLim := float64(xi) - stepLimit
				for xp := xi; float64(xp) > xpLim; xp-- {
					if xp < 0 || xp >= bw {
						continue
					}
					idx := row + xp
					if lineBlocker[idx] {
						break
					}
					otherChain := int(chainIDMap[idx])
					if otherChain < 0 || otherChain == chainid {
						continue
					}
					if lineparams[otherChain].d == 2 {
						break
					}
					avgSize := 0.5 * float64(lineparams[chainid].size+lineparams[otherChain].size)
					if math.Abs(float64(lineparams[otherChain].size-lineparams[chainid].size))/avgSize > allowSizeDiff {
						continue
					}
					if !slices.Contains(chainNext[chainid], otherChain) {
						_, w2, _, startCX2, _, _, _ := d.searchChainScratch(lineBoxChain[otherChain], boxes)
						_, w1, _, startCX1, _, _, _ := d.searchChainScratch(lineBoxChain[chainid], boxes)
						maxW := max(w1, w2)
						if (float64(startCX1)-maxW/2)-(float64(startCX2)+maxW/2) < maxW*allowWidthNext {
							chainNext[chainid] = append(chainNext[chainid], otherChain)
							chainPrev[otherChain] = append(chainPrev[otherChain], chainid)
						} else {
							break
						}
					}
				}
			}
		}
	}
}

func (d *detector) blockChainSearch(idMax int, chainNext, chainPrev [][]int) [][]int {
	d.logf("block chain check\n")
	inRoot := make([]bool, idMax)
	var chainRoot []int

	inTmp := make([]bool, idMax)
	inStack := make([]bool, idMax)
	var tmpIDs []int
	var stack []int

	for curID := 0; curID < idMax; curID++ {
		if len(chainPrev[curID]) == 0 {
			if !inRoot[curID] {
				inRoot[curID] = true
				chainRoot = append(chainRoot, curID)
			}
			continue
		}
		stack = stack[:0]
		for _, id := range chainPrev[curID] {
			stack = append(stack, id)
			inStack[id] = true
		}
		tmpIDs = tmpIDs[:0]
		foundRoot := false
		for len(stack) > 0 {
			j := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			inStack[j] = false

			if len(chainPrev[j]) == 0 || inRoot[j] {
				foundRoot = true
				break
			}
			if inTmp[j] {
				continue
			}
			inTmp[j] = true
			tmpIDs = append(tmpIDs, j)
			for _, id := range chainPrev[j] {
				if !inStack[id] {
					inStack[id] = true
					stack = append(stack, id)
				}
			}
		}
		for _, id := range stack {
			inStack[id] = false
		}
		for _, id := range tmpIDs {
			inTmp[id] = false
		}
		if !foundRoot {
			inRoot[curID] = true
			chainRoot = append(chainRoot, curID)
		}
	}

	doneBlock := make([]bool, idMax)
	inTmpBlock := make([]bool, idMax)
	blockChain := make([][]int, 0, len(chainRoot))
	for _, curID := range chainRoot {
		stack = stack[:0]
		stack = append(stack, curID)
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
		tmpBlock = slices.Compact(tmpBlock)
		blockChain = append(blockChain, tmpBlock)
	}
	return blockChain
}

func splitBlock(idMax int, blockChain [][]int, boxes []charbox, lineBoxChain [][]int) [][]int {
	headP := make([]float32, idMax)
	for chainid := 0; chainid < idMax; chainid++ {
		ch := lineBoxChain[chainid]
		if len(ch) < 2 {
			continue
		}
		headIdx := ch[0]
		if (boxes[headIdx].subtype & 1) == 0 {
			var cy float32
			count := 0
			for _, idx := range ch {
				if (boxes[idx].subtype & (2 + 4)) == (2 + 4) {
					continue
				}
				cy += boxes[idx].cy
				count++
			}
			if count < 1 {
				count = 1
			}
			headP[chainid] = cy / float32(count)
		} else {
			var cx float32
			count := 0
			for _, idx := range ch {
				if (boxes[idx].subtype & (2 + 4)) == (2 + 4) {
					continue
				}
				cx += boxes[idx].cx
				count++
			}
			if count < 1 {
				count = 1
			}
			headP[chainid] = cx / float32(count)
		}
	}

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
		meanDiff := sumDiff / float32(len(headDiff))
		thresh := float32(float64(meanDiff) * 2.5)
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

func (d *detector) makeBlock(idMax int, boxes *[]charbox, lineBlocker []bool) {
	bs := *boxes
	chainNext := make([][]int, idMax)
	chainPrev := make([][]int, idMax)
	lineBoxChain := make([][]int, idMax)
	lineparams := make([]blockLineParam, idMax)

	for i := range bs {
		box := &bs[i]
		if box.idx < 0 {
			continue
		}
		if (box.subtype & (2 + 4)) == (2 + 4) {
			continue
		}
		if (box.subtype & 32) == 32 {
			continue
		}
		idx := int(box.idx)
		lineBoxChain[idx] = append(lineBoxChain[idx], int(box.id))
		sz := max(box.w, box.h)
		if sz > lineparams[idx].size {
			lineparams[idx].size = sz
		}
		if len(lineBoxChain[idx]) > 1 {
			if (box.subtype & 1) == 0 {
				lineparams[idx].d = 2
			} else {
				lineparams[idx].d = 1
			}
		} else {
			lineparams[idx].d = 0
		}
	}

	for i := range lineBoxChain {
		ch := lineBoxChain[i]
		if len(ch) == 0 {
			continue
		}
		count, count1, count2 := 0, 0, 0
		chainid := -1
		for _, boxid := range ch {
			chainid = int(bs[boxid].idx)
			if chainid < 0 {
				continue
			}
			dl := bs[boxid].doubleLine
			if dl == 0 {
				if count1 > 1 || count2 > 1 {
					count++
				}
				count1, count2 = 0, 0
			} else if dl == 1 {
				count1++
			} else if dl == 2 {
				count2++
			}
		}
		if count1 > 1 || count2 > 1 {
			count++
		}
		if chainid >= 0 {
			lineparams[chainid].doubleline = count
		}
		sortChain(ch, bs)
	}

	chainIDMap := d.createChainIDMap(bs, lineBoxChain, lineBlocker, 1.5, 1)
	d.processBlockLines(idMax, bs, chainNext, chainPrev, chainIDMap, lineBoxChain, lineparams, lineBlocker)
	blockChain := d.blockChainSearch(idMax, chainNext, chainPrev)
	blockChain = splitBlock(idMax, blockChain, bs, lineBoxChain)

	type blockParam struct {
		d, p, count int
		size        float32
		xMin, xMax  float32
		yMin, yMax  float32
	}
	nBlocks := len(blockChain)
	blockparams := make([]blockParam, nBlocks)
	maxWX := float32(d.width * boxScale)
	maxWY := float32(d.height * boxScale)
	for i := range blockparams {
		blockparams[i] = blockParam{
			p:    -1,
			xMin: maxWX,
			yMin: maxWY,
		}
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
		blk := blockIDOfChain[box.idx]
		bp := &blockparams[blk]
		if (box.subtype & 1) == 0 {
			bp.d = 0
		} else {
			bp.d = 1
		}
		bp.count++
		sz := max(box.w, box.h)
		if sz > bp.size {
			bp.size = sz
		}
		if bp.xMin > box.cx-box.w/2 {
			bp.xMin = box.cx - box.w/2
		}
		if bp.yMin > box.cy-box.h/2 {
			bp.yMin = box.cy - box.h/2
		}
		if bp.xMax < box.cx+box.w/2 {
			bp.xMax = box.cx + box.w/2
		}
		if bp.yMax < box.cy+box.h/2 {
			bp.yMax = box.cy + box.h/2
		}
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

	blockIdx := make([]int, nBlocks)
	for i := range blockIdx {
		blockIdx[i] = i
	}
	slices.SortFunc(blockIdx, func(a, b int) int {
		if a == b {
			return 0
		}
		areaA := (blockparams[a].xMax - blockparams[a].xMin) * (blockparams[a].yMax - blockparams[a].yMin)
		areaB := (blockparams[b].xMax - blockparams[b].xMin) * (blockparams[b].yMax - blockparams[b].yMin)
		if areaA > areaB {
			return -1
		}
		if areaA < areaB {
			return 1
		}
		return a - b
	})

	var pageparams []blockParam
	for _, bid := range blockIdx {
		bp := &blockparams[bid]
		pageidx := -1
		for i := range pageparams {
			if bp.xMax > pageparams[i].xMin && pageparams[i].xMax > bp.xMin {
				pageidx = i
				break
			}
		}
		delta := -bp.count
		if bp.d == 0 {
			delta = bp.count
		}
		if pageidx < 0 {
			pageparams = append(pageparams, blockParam{
				d:     delta,
				count: bp.count,
				xMin:  bp.xMin,
				xMax:  bp.xMax,
				yMin:  bp.yMin,
				yMax:  bp.yMax,
			})
		} else {
			pp := &pageparams[pageidx]
			pp.d += delta
			pp.count += bp.count
			if bp.xMin < pp.xMin {
				pp.xMin = bp.xMin
			}
			if bp.xMax > pp.xMax {
				pp.xMax = bp.xMax
			}
			if bp.yMin < pp.yMin {
				pp.yMin = bp.yMin
			}
			if bp.yMax > pp.yMax {
				pp.yMax = bp.yMax
			}
		}
	}

	pageIdx := make([]int, len(pageparams))
	for i := range pageIdx {
		pageIdx[i] = i
	}
	slices.SortFunc(pageIdx, func(a, b int) int {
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
		var hori bool
		if pa.count > pb.count {
			hori = pa.d > 0
		} else {
			hori = pb.d > 0
		}
		if hori {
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
			if pa.yMin == pb.yMin {
				return a - b
			}
			if pa.yMin < pb.yMin {
				return -1
			}
			return 1
		}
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
		if pa.xMax == pb.xMax {
			return a - b
		}
		if pa.xMax > pb.xMax {
			return -1
		}
		return 1
	})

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

	for i := range blockIdx {
		blockIdx[i] = i
	}
	slices.SortFunc(blockIdx, func(a, b int) int {
		if blockparams[a].p != blockparams[b].p {
			return blockparams[a].p - blockparams[b].p
		}
		return a - b
	})
	{
		it := 0
		for it < len(blockIdx) {
			p := blockparams[blockIdx[it]].p
			it2 := it + 1
			for it2 < len(blockIdx) && blockparams[blockIdx[it2]].p == p {
				it2++
			}
			if it2-it > 1 {
				// Preserve C++ quirk: indexes pageparams[p] directly (make_block.cpp:476).
				isHori := p >= 0 && pageparams[p].d >= 0
				if isHori {
					slices.SortFunc(blockIdx[it:it2], func(a, b int) int {
						if blockparams[a].xMin < blockparams[b].xMin {
							return -1
						}
						if blockparams[a].xMin > blockparams[b].xMin {
							return 1
						}
						if blockparams[a].yMin < blockparams[b].yMin {
							return -1
						}
						if blockparams[a].yMin > blockparams[b].yMin {
							return 1
						}
						return a - b
					})
					it3 := it
					for it3 < it2 {
						it4 := it3 + 1
						xMin := blockparams[blockIdx[it3]].xMin
						xMax := blockparams[blockIdx[it3]].xMax
						for it4 < it2 {
							bp4 := &blockparams[blockIdx[it4]]
							if min(xMax, bp4.xMax)-max(xMin, bp4.xMin) > 0 {
								xMin = min(xMin, bp4.xMin)
								// Preserve C++ quirk: uses min for xMax (make_block.cpp:489).
								xMax = min(xMax, bp4.xMax)
								it4++
								continue
							}
							break
						}
						if it4-it3 > 1 {
							slices.SortFunc(blockIdx[it3:it4], func(a, b int) int {
								if blockparams[a].yMin < blockparams[b].yMin {
									return -1
								}
								if blockparams[a].yMin > blockparams[b].yMin {
									return 1
								}
								if blockparams[a].xMin < blockparams[b].xMin {
									return -1
								}
								if blockparams[a].xMin > blockparams[b].xMin {
									return 1
								}
								return a - b
							})
						}
						it3 = it4
					}
				} else {
					slices.SortFunc(blockIdx[it:it2], func(a, b int) int {
						if blockparams[a].yMin < blockparams[b].yMin {
							return -1
						}
						if blockparams[a].yMin > blockparams[b].yMin {
							return 1
						}
						if blockparams[a].xMax > blockparams[b].xMax {
							return -1
						}
						if blockparams[a].xMax < blockparams[b].xMax {
							return 1
						}
						return a - b
					})
					it3 := it
					for it3 < it2 {
						it4 := it3 + 1
						yMin := blockparams[blockIdx[it3]].yMin
						yMax := blockparams[blockIdx[it3]].yMax
						for it4 < it2 {
							bp4 := &blockparams[blockIdx[it4]]
							if min(yMax, bp4.yMax)-max(yMin, bp4.yMin) > 0 {
								yMin = min(yMin, bp4.yMin)
								// Preserve C++ quirk: uses min for yMax (make_block.cpp:515).
								yMax = min(yMax, bp4.yMax)
								it4++
								continue
							}
							break
						}
						if it4-it3 > 1 {
							slices.SortFunc(blockIdx[it3:it4], func(a, b int) int {
								if blockparams[a].xMax > blockparams[b].xMax {
									return -1
								}
								if blockparams[a].xMax < blockparams[b].xMax {
									return 1
								}
								if blockparams[a].yMin < blockparams[b].yMin {
									return -1
								}
								if blockparams[a].yMin > blockparams[b].yMin {
									return 1
								}
								return a - b
							})
						}
						it3 = it4
					}
				}
			}
			it = it2
		}
	}

	var mainBlockSize float32
	maxBlockCount := 0
	for i := range blockparams {
		if blockparams[i].count > maxBlockCount {
			mainBlockSize = blockparams[i].size
			maxBlockCount = blockparams[i].count
		}
	}
	d.logf("block size %g\n", mainBlockSize)

	// Assign block IDs.
	d.logf("id renumber %d\n", len(blockIdx))
	chainRemap := make([]int32, idMax)
	for i := range chainRemap {
		chainRemap[i] = -1
	}
	for i, bid := range blockIdx {
		renum := int32(i)
		for _, chainid := range blockChain[bid] {
			chainRemap[chainid] = renum
		}
	}
	for i := range bs {
		if bs[i].idx < 0 {
			continue
		}
		bs[i].block = chainRemap[bs[i].idx]
	}

	// Remap idx within each block.
	d.logf("fix idx\n")
	idxInBlock := make([][]int32, len(blockIdx))
	for i := range bs {
		if bs[i].idx < 0 || bs[i].block < 0 {
			continue
		}
		idxInBlock[bs[i].block] = append(idxInBlock[bs[i].block], bs[i].idx)
	}
	localIdxRemap := make([]int32, idMax)
	for _, list := range idxInBlock {
		if len(list) == 0 {
			continue
		}
		if len(list) >= 2 {
			slices.Sort(list)
			list = slices.Compact(list)
		}
		for pos, oldIdx := range list {
			localIdxRemap[oldIdx] = int32(pos)
		}
	}
	for i := range bs {
		if bs[i].idx < 0 || bs[i].block < 0 {
			continue
		}
		bs[i].idx = localIdxRemap[bs[i].idx]
	}

	// Keep only assigned boxes.
	dst := 0
	for i := range bs {
		if bs[i].block < 0 || bs[i].idx < 0 {
			continue
		}
		bs[dst] = bs[i]
		dst++
	}
	bs = bs[:dst]

	sortBoxesByPos := func() {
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

	sortBoxesByPos()

	// Process double-line (warichu).
	d.logf("process split\n")
	var tmp []int
	var doubleIdx [][]int
	prevBlock, prevLine := int32(-1), int32(-1)
	for i := range bs {
		b := &bs[i]
		if prevBlock != b.block || prevLine != b.idx {
			if len(tmp) > 2 {
				doubleIdx = append(doubleIdx, tmp)
				tmp = nil
			} else {
				tmp = tmp[:0]
			}
		}
		prevBlock = b.block
		prevLine = b.idx
		if b.doubleLine > 0 {
			tmp = append(tmp, i)
		} else {
			if len(tmp) > 2 {
				doubleIdx = append(doubleIdx, tmp)
				tmp = nil
			} else {
				tmp = tmp[:0]
			}
		}
	}
	if len(tmp) > 2 {
		doubleIdx = append(doubleIdx, tmp)
	}
	for _, idxlist := range doubleIdx {
		sortIdx := make([]int, len(idxlist))
		subidx := make([]int32, len(idxlist))
		for i, id := range idxlist {
			sortIdx[i] = i
			subidx[i] = bs[id].subidx
		}
		if (bs[idxlist[0]].subtype & 1) == 0 {
			slices.SortFunc(sortIdx, func(a, b int) int {
				if a == b {
					return 0
				}
				ba, bb := &bs[idxlist[a]], &bs[idxlist[b]]
				if ba.doubleLine == bb.doubleLine {
					if ba.cx < bb.cx {
						return -1
					}
					if ba.cx > bb.cx {
						return 1
					}
					return a - b
				}
				return int(ba.doubleLine - bb.doubleLine)
			})
		} else {
			slices.SortFunc(sortIdx, func(a, b int) int {
				if a == b {
					return 0
				}
				ba, bb := &bs[idxlist[a]], &bs[idxlist[b]]
				if ba.doubleLine == bb.doubleLine {
					if ba.cy < bb.cy {
						return -1
					}
					if ba.cy > bb.cy {
						return 1
					}
					return a - b
				}
				return int(ba.doubleLine - bb.doubleLine)
			})
		}
		slices.Sort(subidx)
		for j, si := range sortIdx {
			bs[idxlist[si]].subidx = subidx[j]
		}
	}

	sortBoxesByPos()
	*boxes = bs
}
