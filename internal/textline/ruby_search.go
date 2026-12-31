package textline

import (
	"math"
	"slices"
)

type rubyScanCtx struct {
	d           *detector
	boxes       []charbox
	lineBlocker []bool
	idImage     []int32
	chainMap    []int32
	chainid     int
	hori        bool
	kLimit      float64
	gen         uint32
}

func (rc *rubyScanCtx) scanRay(xi, yi int, out []int) []int {
	bw, bh := rc.d.width, rc.d.height
	if xi < 0 || yi < 0 || xi >= bw || yi >= bh {
		return out
	}
	for k := 1; float64(k) < rc.kLimit; k++ {
		xp, yp := xi, yi
		if rc.hori {
			yp -= k
		} else {
			xp += k
		}
		if xp < 0 || xp >= bw || yp < 0 || yp >= bh {
			continue
		}
		idx := yp*bw + xp
		if rc.lineBlocker[idx] {
			break
		}
		if otherChain := int(rc.chainMap[idx]); otherChain >= 0 && otherChain != rc.chainid {
			break
		}
		otherID := int(rc.idImage[idx])
		if otherID < 0 || (rc.boxes[otherID].subtype&(2+4)) != (2+4) {
			continue
		}
		if rc.d.memberMark[otherID] == rc.gen || rc.boxes[otherID].idx >= 0 {
			continue
		}
		rc.d.memberMark[otherID] = rc.gen
		out = append(out, otherID)
	}
	return out
}

func (d *detector) scanRubyAlongChain(boxes []charbox, chains [][]int, lineBlocker []bool, idImage []int32, chainMap []int32, chainid int) {
	if len(chains[chainid]) < 2 {
		return
	}
	sortChain(chains[chainid], boxes)
	x, y, direction, w, h := d.makeTrackLine(boxes, chains, lineBlocker, chainid, 1)
	hori := math.Abs(float64(direction)) < math.Pi/4
	kLimit := w * 1.25 / float64(boxScale)
	if hori {
		kLimit = h * 1.25 / float64(boxScale)
	}
	rc := rubyScanCtx{
		d: d, boxes: boxes, lineBlocker: lineBlocker, idImage: idImage, chainMap: chainMap,
		chainid: chainid, hori: hori, kLimit: kLimit, gen: d.nextMemberGen(),
	}
	var rubyBoxID []int
	for i := range x {
		rubyBoxID = rc.scanRay(x[i]/boxScale, y[i]/boxScale, rubyBoxID)
	}
	for _, id := range rubyBoxID {
		if boxes[id].idx >= 0 {
			oidx := boxes[id].idx
			chains[oidx] = slices.DeleteFunc(chains[oidx], func(v int) bool { return v == id })
		} else {
			boxes[id].idx = int32(chainid)
			boxes[id].direction = float64(direction)
		}
		chains[chainid] = append(chains[chainid], id)
	}
}

func rubyAxisCoord(b *charbox, hori bool) float32 {
	if hori {
		return b.cx
	}
	return b.cy
}

func rubyAxisDim(b *charbox, hori bool) float64 {
	if hori {
		return float64(b.w)
	}
	return float64(b.h)
}

func buildRubyBaseBlocks(boxes []charbox, baseID []int) [][]int {
	var blocks [][]int
	var tmp []int
	for _, boxid := range baseID {
		if (boxes[boxid].subtype & (2 + 4)) == 2 {
			tmp = append(tmp, boxid)
		} else if len(tmp) > 0 {
			blocks = append(blocks, tmp)
			tmp = nil
		}
	}
	if len(tmp) > 0 {
		blocks = append(blocks, tmp)
	}
	return blocks
}

func searchNeighborBaseBack(boxes []charbox, rubyID, rubyToBase []int, i int, lim float64, hori bool) int {
	for k := i - 1; k > 0; k-- {
		if float64(rubyAxisCoord(&boxes[rubyID[k]], hori)-rubyAxisCoord(&boxes[rubyID[k-1]], hori)) > lim {
			return -1
		}
		if rubyToBase[k-1] >= 0 {
			return rubyToBase[k-1]
		}
	}
	return -1
}

func searchNeighborBaseFwd(boxes []charbox, rubyID, rubyToBase []int, i int, lim float64, hori bool) int {
	for k := i + 1; k < len(rubyID)-1; k++ {
		if float64(rubyAxisCoord(&boxes[rubyID[k+1]], hori)-rubyAxisCoord(&boxes[rubyID[k]], hori)) > lim {
			return -1
		}
		if rubyToBase[k+1] >= 0 {
			return rubyToBase[k+1]
		}
	}
	return -1
}

func resolveUnmappedRubySlot(boxes []charbox, rubyID, rubyToBase []int, i int, lim float64, hori bool) int {
	inf := float32(math.Inf(1))
	d1, d2 := inf, inf
	if i > 0 {
		d1 = rubyAxisCoord(&boxes[rubyID[i]], hori) - rubyAxisCoord(&boxes[rubyID[i-1]], hori)
	}
	if i < len(rubyID)-1 {
		d2 = rubyAxisCoord(&boxes[rubyID[i+1]], hori) - rubyAxisCoord(&boxes[rubyID[i]], hori)
	}
	c1, c2 := float64(d1) <= lim, float64(d2) <= lim
	if !c1 && !c2 {
		return -1
	}
	if c1 && c2 {
		return resolveBothRubyNeighbors(boxes, rubyID, rubyToBase, rubyNeighborSpec{i: i, d1: d1, d2: d2, lim: lim, hori: hori})
	}
	if c1 {
		if rubyToBase[i-1] >= 0 {
			return rubyToBase[i-1]
		}
		return searchNeighborBaseBack(boxes, rubyID, rubyToBase, i, lim, hori)
	}
	if rubyToBase[i+1] >= 0 {
		return rubyToBase[i+1]
	}
	return searchNeighborBaseFwd(boxes, rubyID, rubyToBase, i, lim, hori)
}

type rubyNeighborSpec struct {
	i      int
	d1, d2 float32
	lim    float64
	hori   bool
}

func resolveBothRubyNeighbors(boxes []charbox, rubyID, rubyToBase []int, nb rubyNeighborSpec) int {
	if rubyToBase[nb.i-1] >= 0 && rubyToBase[nb.i+1] >= 0 {
		if rubyToBase[nb.i-1] != rubyToBase[nb.i+1] && nb.d1 >= nb.d2 {
			return rubyToBase[nb.i+1]
		}
		return rubyToBase[nb.i-1]
	}
	if rubyToBase[nb.i-1] >= 0 {
		return rubyToBase[nb.i-1]
	}
	if rubyToBase[nb.i+1] >= 0 {
		return rubyToBase[nb.i+1]
	}
	if v := searchNeighborBaseBack(boxes, rubyID, rubyToBase, nb.i, nb.lim, nb.hori); v >= 0 {
		return v
	}
	return searchNeighborBaseFwd(boxes, rubyID, rubyToBase, nb.i, nb.lim, nb.hori)
}

func mapRubyToBase(boxes []charbox, baseID, rubyID []int, rubybaseBlock [][]int, hori bool) []int {
	var d1, d2 float64
	for _, id := range baseID {
		d1 = max(d1, rubyAxisDim(&boxes[id], hori))
	}
	for _, id := range rubyID {
		d2 = max(d2, rubyAxisDim(&boxes[id], hori))
	}
	type span struct{ lo, hi float32 }
	spans := make([]span, len(rubybaseBlock))
	for j, rb := range rubybaseBlock {
		spans[j] = span{
			lo: float32(float64(rubyAxisCoord(&boxes[rb[0]], hori)) - d1),
			hi: float32(float64(rubyAxisCoord(&boxes[rb[len(rb)-1]], hori)) + d1),
		}
	}
	rubyToBase := make([]int, len(rubyID))
	negCnt, posCnt := 0, 0
	for i, boxid := range rubyID {
		rubyToBase[i] = -1
		coord := rubyAxisCoord(&boxes[boxid], hori)
		for j, sp := range spans {
			if sp.lo < coord && coord < sp.hi {
				rubyToBase[i] = j
				break
			}
		}
		if rubyToBase[i] < 0 {
			negCnt++
		} else {
			posCnt++
		}
	}
	if negCnt > 0 && posCnt > 0 {
		lim := d2 * 2
		for i := range rubyID {
			if rubyToBase[i] < 0 {
				rubyToBase[i] = resolveUnmappedRubySlot(boxes, rubyID, rubyToBase, i, lim, hori)
			}
		}
	}
	return rubyToBase
}

func insertUnmappedRuby(fixlist []int, boxes []charbox, ridx int, hori bool) []int {
	boxes[ridx].subtype &^= (2 + 4)
	boxes[ridx].subtype |= 32
	// Preserve C++ quirk: vertical branch uses boxes[ridx].cx (ruby_search.cpp:614).
	rx := int(boxes[ridx].cx)
	pos := len(fixlist)
	for k, j := range fixlist {
		edge := boxes[j].cy - boxes[j].h/2
		if hori {
			edge = boxes[j].cx - boxes[j].w/2
		}
		if float32(rx) < edge {
			pos = k
			break
		}
	}
	return slices.Insert(fixlist, pos, ridx)
}

func buildRubyFixList(boxes []charbox, baseID, rubyID []int, rubybaseBlock [][]int, hori bool) []int {
	rubyToBase := mapRubyToBase(boxes, baseID, rubyID, rubybaseBlock, hori)
	baselast := make([]int, len(rubybaseBlock))
	for i, rb := range rubybaseBlock {
		baselast[i] = rb[len(rb)-1]
	}
	var fixlist []int
	for _, boxid := range baseID {
		fixlist = append(fixlist, boxid)
		if idx := slices.Index(baselast, boxid); idx >= 0 {
			for i := range rubyID {
				if rubyToBase[i] == idx {
					fixlist = append(fixlist, rubyID[i])
				}
			}
		}
	}
	for i := range rubybaseBlock {
		if !slices.Contains(rubyToBase, i) {
			for _, bidx := range rubybaseBlock[i] {
				boxes[bidx].subtype &^= (2 + 4)
			}
		}
	}
	for i := range rubyID {
		if rubyToBase[i] == -1 {
			fixlist = insertUnmappedRuby(fixlist, boxes, rubyID[i], hori)
		}
	}
	return fixlist
}

func assignRubyChain(boxes []charbox, chain []int, chainid int) {
	if len(chain) == 0 {
		return
	}
	sortChain(chain, boxes)
	var baseID, rubyID []int
	for _, boxid := range chain {
		if (boxes[boxid].subtype & (2 + 4)) == (2 + 4) {
			rubyID = append(rubyID, boxid)
		} else {
			baseID = append(baseID, boxid)
		}
	}
	if len(rubyID) == 0 {
		for subidx, boxid := range chain {
			boxes[boxid].subtype &^= (2 + 4)
			boxes[boxid].idx = int32(chainid)
			boxes[boxid].subidx = int32(subidx)
		}
		return
	}
	rubybaseBlock := buildRubyBaseBlocks(boxes, baseID)
	hori := math.Abs(boxes[chain[0]].direction) < math.Pi/4
	fixlist := buildRubyFixList(boxes, baseID, rubyID, rubybaseBlock, hori)
	for subidx, boxid := range fixlist {
		if hori {
			boxes[boxid].subtype &^= 1
		} else {
			boxes[boxid].subtype |= 1
		}
		boxes[boxid].idx = int32(chainid)
		boxes[boxid].subidx = int32(subidx)
	}
}

func (d *detector) searchRuby(boxes []charbox, lineBoxChain *[][]int, lineBlocker []bool, idImage []int32) {
	d.logf("search_ruby\n")
	chains := *lineBoxChain
	chainMap := d.createChainIDMap(boxes, chains, lineBlocker, 1.0, 0)
	d.ensureMemberMark(len(boxes))
	for chainid := range chains {
		d.scanRubyAlongChain(boxes, chains, lineBlocker, idImage, chainMap, chainid)
	}
	fixChainInfo(boxes, lineBoxChain)
	for chainid, chain := range *lineBoxChain {
		assignRubyChain(boxes, chain, chainid)
	}
	for i := range boxes {
		if boxes[i].idx < 0 {
			boxes[i].subtype &^= (2 + 4)
		}
	}
}
