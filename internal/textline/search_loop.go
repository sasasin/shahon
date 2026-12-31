package textline

import (
	"math"
	"slices"
)

func resolveMergeRoot(i int, mergeChain []int, chains *[][]int, rootID *[]int, loopCheck *[]int) int {
	*loopCheck = (*loopCheck)[:0]
	j := mergeChain[i]
	*loopCheck = append(*loopCheck, j)
	for mergeChain[j] != -1 && !slices.Contains(*loopCheck, mergeChain[j]) {
		j = mergeChain[j]
		*loopCheck = append(*loopCheck, j)
	}
	if mergeChain[j] == -1 {
		return j
	}
	for _, c := range *loopCheck {
		if (*rootID)[c] >= 0 {
			return (*rootID)[c]
		}
	}
	newID := len(*chains)
	*chains = append(*chains, nil)
	*rootID = append(*rootID, -1)
	return newID
}

func processMerge(lineBoxChain *[][]int, mergeChain []int) {
	chains := *lineBoxChain
	rootID := make([]int, len(chains))
	for i := range rootID {
		rootID[i] = -1
	}
	var loopCheck []int
	for i := range mergeChain {
		if mergeChain[i] != -1 {
			r := resolveMergeRoot(i, mergeChain, &chains, &rootID, &loopCheck)
			rootID[i] = r
		}
	}
	for i := range chains {
		if r := rootID[i]; r >= 0 {
			chains[r] = append(chains[r], chains[i]...)
			chains[i] = nil
		}
	}
	for i := range chains {
		if len(chains[i]) >= 2 {
			slices.Sort(chains[i])
			chains[i] = slices.Compact(chains[i])
		}
	}
	*lineBoxChain = chains
}

type combineCtx struct {
	d           *detector
	lineBlocker []bool
	boxes       []charbox
	chains      [][]int
	chainIDMap  []int32
	mergeChain  []int
	bw, bh      int
	doneGen     uint32
	oth1Gen     uint32
	oth2Gen     uint32
	other1      []int
	other2      []int
}

func avgChainGap(boxes []charbox, ch []int, hori bool) float64 {
	var spaceSum float64
	for i := 0; i < len(ch)-1; i++ {
		a, b := &boxes[ch[i]], &boxes[ch[i+1]]
		if hori {
			if gap := (b.cx - b.w/2) - (a.cx + a.w/2); gap > 0 {
				spaceSum += float64(gap)
			}
		} else if gap := (b.cy - b.h/2) - (a.cy + a.h/2); gap > 0 {
			spaceSum += float64(gap)
		}
	}
	return max(0, spaceSum/float64(len(ch)-1))
}

func chainMaxWH(boxes []charbox, ch []int) (w, h float64) {
	for _, id := range ch {
		w, h = max(w, float64(boxes[id].w)), max(h, float64(boxes[id].h))
	}
	return w, h
}

type candCheckSpec struct {
	chainid       int
	otherCID      int
	refDL         int32
	startOrEnd    float64
	endOrStartRef float64
	limitDim      float64
	isLeading     bool
}

func (c *combineCtx) checkHoriCandidate(s candCheckSpec) bool {
	if s.otherCID < 0 || s.otherCID == s.chainid || c.d.doneMark[s.otherCID] == c.doneGen {
		return false
	}
	if (s.isLeading && c.d.oth1Mark[s.otherCID] == c.oth1Gen) || (!s.isLeading && c.d.oth2Mark[s.otherCID] == c.oth2Gen) {
		return false
	}
	och := c.chains[s.otherCID]
	dlIdx := och[0]
	if s.isLeading {
		dlIdx = och[len(och)-1]
	}
	if math.Abs(c.boxes[och[len(och)-1]].direction) < math.Pi/4 && c.boxes[dlIdx].doubleLine == s.refDL {
		if !c.matchHoriCandidate(s, och) {
			return false
		}
	}
	c.d.doneMark[s.otherCID] = c.doneGen
	return true
}

func (c *combineCtx) matchHoriCandidate(s candCheckSpec, och []int) bool {
	_, h1 := chainMaxWH(c.boxes, och)
	if s.isLeading {
		// Preserve C++ quirk: uses end_cy0 on RHS (search_loop.cpp:676).
		endCY1 := float64(c.boxes[och[0]].cy)
		for i := range och {
			endCY1 = 0.25*s.endOrStartRef + 0.75*float64(c.boxes[och[i]].cy)
		}
		if math.Abs(s.startOrEnd-endCY1) < max(s.limitDim, h1) {
			c.other1 = append(c.other1, s.otherCID)
			c.d.oth1Mark[s.otherCID] = c.oth1Gen
			return false // Preserve C++ quirk: skip done_chain (search_loop.cpp:682).
		}
		return true
	}
	startCY1 := float64(c.boxes[och[0]].cy)
	for _, o := range slices.Backward(och) {
		startCY1 = 0.25*startCY1 + 0.75*float64(c.boxes[o].cy)
	}
	if math.Abs(s.startOrEnd-startCY1) < max(s.limitDim, h1) {
		c.other2 = append(c.other2, s.otherCID)
		c.d.oth2Mark[s.otherCID] = c.oth2Gen
	}
	return true
}

func (c *combineCtx) checkVertCandidate(s candCheckSpec) bool {
	if s.otherCID < 0 || s.otherCID == s.chainid || c.d.doneMark[s.otherCID] == c.doneGen {
		return false
	}
	if (s.isLeading && c.d.oth1Mark[s.otherCID] == c.oth1Gen) || (!s.isLeading && c.d.oth2Mark[s.otherCID] == c.oth2Gen) {
		return false
	}
	och := c.chains[s.otherCID]
	dlIdx := och[0]
	if s.isLeading {
		dlIdx = och[len(och)-1]
	}
	if math.Abs(c.boxes[och[len(och)-1]].direction) > math.Pi/4 && c.boxes[dlIdx].doubleLine == s.refDL {
		c.matchVertCandidate(s, och)
	}
	c.d.doneMark[s.otherCID] = c.doneGen
	return true
}

func (c *combineCtx) matchVertCandidate(s candCheckSpec, och []int) {
	w1, _ := chainMaxWH(c.boxes, och)
	if s.isLeading {
		// Preserve C++ quirk: uses end_cx0 on RHS (search_loop.cpp:785).
		endCX1 := float64(c.boxes[och[0]].cx)
		for i := range och {
			endCX1 = 0.25*s.endOrStartRef + 0.75*float64(c.boxes[och[i]].cx)
		}
		if math.Abs(s.startOrEnd-endCX1) < max(s.limitDim, w1) {
			c.other1 = append(c.other1, s.otherCID)
			c.d.oth1Mark[s.otherCID] = c.oth1Gen
		}
		return
	}
	startCX1 := float64(c.boxes[och[0]].cx)
	for _, o := range slices.Backward(och) {
		startCX1 = 0.25*startCX1 + 0.75*float64(c.boxes[o].cx)
	}
	if math.Abs(s.startOrEnd-startCX1) < max(s.limitDim, w1) {
		c.other2 = append(c.other2, s.otherCID)
		c.d.oth2Mark[s.otherCID] = c.oth2Gen
	}
}

func (c *combineCtx) chainEndpointsY(ch []int) (startCY0, endCY0 float64) {
	startCY0 = float64(c.boxes[ch[len(ch)-1]].cy)
	for _, id := range slices.Backward(ch) {
		startCY0 = 0.25*startCY0 + 0.75*float64(c.boxes[id].cy)
	}
	endCY0 = float64(c.boxes[ch[0]].cy)
	for _, id := range ch {
		endCY0 = 0.25*endCY0 + 0.75*float64(c.boxes[id].cy)
	}
	return startCY0, endCY0
}

func (c *combineCtx) chainEndpointsX(ch []int) (startCX0, endCX0 float64) {
	startCX0 = float64(c.boxes[ch[len(ch)-1]].cx)
	for _, id := range slices.Backward(ch) {
		startCX0 = 0.25*startCX0 + 0.75*float64(c.boxes[id].cx)
	}
	endCX0 = float64(c.boxes[ch[0]].cx)
	for _, id := range ch {
		endCX0 = 0.25*endCX0 + 0.75*float64(c.boxes[id].cx)
	}
	return startCX0, endCX0
}

func (c *combineCtx) clearOther(isLeading bool) {
	if isLeading {
		c.other1 = c.other1[:0]
	} else {
		c.other2 = c.other2[:0]
	}
}

func (c *combineCtx) scanHoriSide(chainid int, hasDone bool, w, h float64, isLeft bool) {
	ch := c.chains[chainid]
	startCY0, endCY0 := c.chainEndpointsY(ch)
	scanLimit := (w + avgChainGap(c.boxes, ch, true)) * 3.0
	anchor, yRef := ch[len(ch)-1], endCY0
	if isLeft {
		anchor, yRef = ch[0], startCY0
	}
	for xs := 0; float64(xs) < scanLimit; xs += boxScale {
		fx := float64(c.boxes[anchor].cx) + w/2 + float64(xs)
		if isLeft {
			fx = float64(c.boxes[anchor].cx) - w/2 - float64(xs)
		}
		x := int(fx) / boxScale
		if x < 0 || x >= c.bw {
			continue
		}
		for yk := -5; yk <= 5; yk++ {
			y := int(yRef+h/8.0*float64(yk)/5.0) / boxScale
			if y < 0 || y >= c.bh {
				continue
			}
			idx := y*c.bw + x
			if c.lineBlocker[idx] {
				c.clearOther(isLeft)
				return
			}
			if c.checkHoriCandidate(candCheckSpec{chainid: chainid, otherCID: int(c.chainIDMap[idx]), refDL: c.boxes[anchor].doubleLine, startOrEnd: yRef, endOrStartRef: endCY0, limitDim: h, isLeading: isLeft}) {
				hasDone = true
			}
		}
		if hasDone {
			return
		}
	}
}

func (c *combineCtx) scanVertSide(chainid int, hasDone bool, w, h float64, isUp bool) {
	ch := c.chains[chainid]
	startCX0, endCX0 := c.chainEndpointsX(ch)
	scanLimit := (h + avgChainGap(c.boxes, ch, false)) * 3.0
	anchor, xRef := ch[len(ch)-1], endCX0
	if isUp {
		anchor, xRef = ch[0], startCX0
	}
	for ys := 0; float64(ys) < scanLimit; ys += boxScale {
		fy := float64(c.boxes[anchor].cy) + h/2 + float64(ys)
		if isUp {
			fy = float64(c.boxes[anchor].cy) - h/2 - float64(ys)
		}
		y := int(fy) / boxScale
		if y < 0 || y >= c.bh {
			continue
		}
		row := y * c.bw
		for xk := -5; xk <= 5; xk++ {
			x := int(xRef+w/8.0*float64(xk)/5.0) / boxScale
			if x < 0 || x >= c.bw {
				continue
			}
			idx := row + x
			if c.lineBlocker[idx] {
				c.clearOther(isUp)
				return
			}
			if c.checkVertCandidate(candCheckSpec{chainid: chainid, otherCID: int(c.chainIDMap[idx]), refDL: c.boxes[anchor].doubleLine, startOrEnd: xRef, endOrStartRef: endCX0, limitDim: w, isLeading: isUp}) {
				hasDone = true
			}
		}
		if hasDone {
			return
		}
	}
}

func (c *combineCtx) processChain(chainid int) {
	ch := c.chains[chainid]
	w, h := chainMaxWH(c.boxes, ch)
	c.doneGen = c.d.nextChainMark(&c.d.doneMark, &c.d.doneGen)
	c.oth1Gen = c.d.nextChainMark(&c.d.oth1Mark, &c.d.oth1Gen)
	c.oth2Gen = c.d.nextChainMark(&c.d.oth2Mark, &c.d.oth2Gen)
	c.other1, c.other2 = c.other1[:0], c.other2[:0]
	if math.Abs(c.boxes[ch[0]].direction) < math.Pi/4 {
		c.scanHoriSide(chainid, false, w, h, true)
		if len(c.other1) == 1 {
			c.mergeChain[chainid] = c.other1[0]
		}
		c.scanHoriSide(chainid, c.hasDoneInMerge(chainid), w, h, false)
		if len(c.other2) == 1 {
			c.mergeChain[c.other2[0]] = chainid
		}
		return
	}
	c.scanVertSide(chainid, false, w, h, true)
	if len(c.other1) == 1 {
		c.mergeChain[chainid] = c.other1[0]
	}
	c.scanVertSide(chainid, c.hasDoneInMerge(chainid), w, h, false)
	if len(c.other2) == 1 {
		c.mergeChain[c.other2[0]] = chainid
	}
}

func (c *combineCtx) hasDoneInMerge(chainid int) bool {
	for i, m := range c.d.doneMark {
		if i != chainid && m == c.doneGen {
			return true
		}
	}
	return false
}

func (d *detector) combineChains(lineBlocker []bool, boxes []charbox, lineBoxChain *[][]int) {
	d.logf("combine_chains\n")
	var other1, other2 []int
	for {
		d.logf("process\n")
		fixChainInfo(boxes, lineBoxChain)
		chains := *lineBoxChain
		chainIDMap := d.createChainIDMap(boxes, chains, lineBlocker, 1.0, 0)
		d.ensureChainMarks(len(chains))
		mergeChain := make([]int, len(chains))
		for i := range mergeChain {
			mergeChain[i] = -1
		}
		ctx := combineCtx{
			d: d, lineBlocker: lineBlocker, boxes: boxes, chains: chains,
			chainIDMap: chainIDMap, mergeChain: mergeChain, bw: d.width, bh: d.height,
			other1: other1, other2: other2,
		}
		for chainid := range chains {
			ctx.processChain(chainid)
		}
		other1, other2 = ctx.other1, ctx.other2
		if !slices.ContainsFunc(mergeChain, func(m int) bool { return m != -1 }) {
			break
		}
		processMerge(lineBoxChain, mergeChain)
	}
}

func countUnbind(boxes []charbox, lineBoxChain [][]int) int {
	n := len(boxes)
	for _, ch := range lineBoxChain {
		n -= len(ch)
	}
	return n
}

func (a *attachScanCtx) scanAttachHori(b *charbox, bid int, right bool) bool {
	bw, bh := a.d.width, a.d.height
	hw, hh := b.w/2, b.h/2
	yStart, yLim := int(b.cy-hh), b.cy+hh
	xStart, xLim, step := int(b.cx-hw), b.cx-b.w*1.5, -boxScale
	if right {
		xStart, xLim, step = int(b.cx+hw), b.cx+b.w*1.5, boxScale
	}
	for xi := xStart; (right && float32(xi) < xLim) || (!right && float32(xi) > xLim); xi += step {
		x1 := xi / boxScale
		if x1 < 0 || x1 >= bw {
			break
		}
		for yi := yStart; float32(yi) < yLim; yi += boxScale {
			y1 := yi / boxScale
			if y1 < 0 || y1 >= bh {
				continue
			}
			idx := y1*bw + x1
			if a.lineBlocker[idx] {
				return false
			}
			if cid := int(a.chainIDMap[idx]); cid >= 0 && math.Abs(a.boxes[a.chains[cid][0]].direction) < math.Pi/4 {
				a.chains[cid] = append(a.chains[cid], bid)
				b.direction = a.boxes[a.chains[cid][0]].direction
				return true
			}
		}
	}
	return false
}

func (a *attachScanCtx) scanAttachVert(b *charbox, bid int, down bool) bool {
	bw, bh := a.d.width, a.d.height
	hw, hh := b.w/2, b.h/2
	xStart, xLim := int(b.cx-hw), b.cx+hw
	yStart, yLim, step := int(b.cy-hh), b.cy-b.h*1.5, -boxScale
	if down {
		yStart, yLim, step = int(b.cy+hh), b.cy+b.h*1.5, boxScale
	}
	for yi := yStart; (down && float32(yi) < yLim) || (!down && float32(yi) > yLim); yi += step {
		y2 := yi / boxScale
		if y2 < 0 || y2 >= bh {
			break
		}
		row := y2 * bw
		for xi := xStart; float32(xi) < xLim; xi += boxScale {
			x2 := xi / boxScale
			if x2 < 0 || x2 >= bw {
				continue
			}
			idx := row + x2
			if a.lineBlocker[idx] {
				return false
			}
			if cid := int(a.chainIDMap[idx]); cid >= 0 && math.Abs(a.boxes[a.chains[cid][0]].direction) > math.Pi/4 {
				a.chains[cid] = append(a.chains[cid], bid)
				b.direction = a.boxes[a.chains[cid][0]].direction
				return true
			}
		}
	}
	return false
}

type attachScanCtx struct {
	d           *detector
	boxes       []charbox
	chains      [][]int
	chainIDMap  []int32
	lineBlocker []bool
}

func (a *attachScanCtx) tryAttachUnbined(bid int) bool {
	b := &a.boxes[bid]
	bw, bh := a.d.width, a.d.height
	cx, cy, hw, hh, qw, qh := b.cx, b.cy, b.w/2, b.h/2, b.w/4, b.h/4
	pts := [9][2]int{
		{int(cx) / boxScale, int(cy) / boxScale},
		{int(cx-hw) / boxScale, int(cy-hh) / boxScale},
		{int(cx-qw) / boxScale, int(cy-qh) / boxScale},
		{int(cx+hw) / boxScale, int(cy-hh) / boxScale},
		{int(cx+qw) / boxScale, int(cy-qh) / boxScale},
		{int(cx-hw) / boxScale, int(cy+hh) / boxScale},
		{int(cx-qw) / boxScale, int(cy+qh) / boxScale},
		{int(cx+hw) / boxScale, int(cy+hh) / boxScale},
		{int(cx+qw) / boxScale, int(cy+qh) / boxScale},
	}
	for _, pt := range pts {
		if pt[0] < 0 || pt[0] >= bw || pt[1] < 0 || pt[1] >= bh {
			continue
		}
		if cid := int(a.chainIDMap[pt[1]*bw+pt[0]]); cid >= 0 {
			a.chains[cid] = append(a.chains[cid], bid)
			b.direction = a.boxes[a.chains[cid][0]].direction
			return true
		}
	}
	return a.scanAttachHori(b, bid, true) ||
		a.scanAttachHori(b, bid, false) ||
		a.scanAttachVert(b, bid, true) ||
		a.scanAttachVert(b, bid, false)
}

func (d *detector) fixUnbined(lineBlocker []bool, boxes []charbox, lineBoxChain *[][]int) bool {
	d.logf("fix_unbined\n")
	fixChainInfo(boxes, lineBoxChain)
	unbindCount := countUnbind(boxes, *lineBoxChain)
	nBoxes := len(boxes)
	if len(d.boundFlg) < nBoxes {
		d.boundFlg = make([]bool, nBoxes)
	}
	bound := d.boundFlg[:nBoxes]
	var unbined []int
	for {
		fixChainInfo(boxes, lineBoxChain)
		chains := *lineBoxChain
		clear(bound)
		for _, ch := range chains {
			for _, boxid := range ch {
				bound[boxid] = true
			}
		}
		unbined = unbined[:0]
		for i := range nBoxes {
			if !bound[i] && (boxes[i].subtype&(2+4)) != (2+4) {
				unbined = append(unbined, i)
			}
		}
		successCount, dirty := 0, true
		ctx := attachScanCtx{d: d, boxes: boxes, chains: chains, lineBlocker: lineBlocker}
		for _, bid := range unbined {
			if dirty {
				ctx.chainIDMap = d.createChainIDMap(boxes, chains, lineBlocker, 1.0, 0)
				dirty = false
			}
			if ctx.tryAttachUnbined(bid) {
				successCount++
				dirty = true
			}
		}
		if successCount == 0 {
			break
		}
	}
	return unbindCount != countUnbind(boxes, *lineBoxChain)
}

type spaceLinkCtx struct {
	boxes      []charbox
	chains     [][]int
	chainIDMap []int32
	sepImage   []float32
	idImage    []int32
	isUnbined  []bool
	chainCont  []int
	bw, bh     int
	sepTh2     float32
}

func (s *spaceLinkCtx) chainAveDist(ch []int, hori bool) float32 {
	if len(ch) <= 1 {
		if hori {
			return s.boxes[ch[0]].w
		}
		return s.boxes[ch[0]].h
	}
	var sum float32
	for i := 0; i < len(ch)-1; i++ {
		if hori {
			sum += s.boxes[ch[i+1]].cx - s.boxes[ch[i]].cx
		} else {
			sum += s.boxes[ch[i+1]].cy - s.boxes[ch[i]].cy
		}
	}
	return sum / float32(len(ch)-1)
}

func (s *spaceLinkCtx) probeCell(chainid, idx int, dir float32) bool {
	if s.sepImage[idx] > s.sepTh2 {
		return true
	}
	otherCID := int(s.chainIDMap[idx])
	if otherCID < 0 || otherCID == chainid {
		otherBID := int(s.idImage[idx])
		if otherBID >= 0 && s.isUnbined[otherBID] {
			s.chains[chainid] = append(s.chains[chainid], otherBID)
			s.isUnbined[otherBID] = false
			s.boxes[otherBID].direction = float64(dir)
			return true
		}
		return false
	}
	if s.chainCont[chainid] < 0 {
		s.chainCont[chainid] = otherCID
		return true
	}
	return false
}

func (s *spaceLinkCtx) linkChainHori(chainid int, first *charbox, dir, aveDist float32) {
	y0, h := int(first.cy), int(first.h)
	xStart := first.cx - first.w/2
	for x, xLim := int(xStart), xStart-aveDist*3; float32(x) > xLim; x -= boxScale {
		ix := x / boxScale
		if ix < 0 || ix >= s.bw {
			continue
		}
		for y := y0 - h/2; y < y0+h/2; y += boxScale {
			iy := y / boxScale
			if iy >= 0 && iy < s.bh && s.probeCell(chainid, iy*s.bw+ix, dir) {
				return
			}
		}
	}
}

func (s *spaceLinkCtx) linkChainVert(chainid int, first *charbox, dir, aveDist float32) {
	x0, w := int(first.cx), int(first.w)
	yStart := first.cy - first.h/2
	for y, yLim := int(yStart), yStart-aveDist*2; float32(y) > yLim; y -= boxScale {
		iy := y / boxScale
		if iy < 0 || iy >= s.bh {
			continue
		}
		row := iy * s.bw
		for x := x0 - w/2; x < x0+w/2; x += boxScale {
			ix := x / boxScale
			if ix >= 0 && ix < s.bw && s.probeCell(chainid, row+ix, dir) {
				return
			}
		}
	}
}

func (s *spaceLinkCtx) linkChain(chainid int) {
	ch := s.chains[chainid]
	if len(ch) == 0 || (s.boxes[ch[0]].subtype&8) != 8 {
		return
	}
	first := &s.boxes[ch[0]]
	dir := float32(first.direction)
	hori := math.Abs(float64(dir)) < math.Pi/4
	aveDist := s.chainAveDist(ch, hori)
	if hori {
		s.linkChainHori(chainid, first, dir, aveDist)
		return
	}
	s.linkChainVert(chainid, first, dir, aveDist)
}

func (d *detector) chainSpace(boxes []charbox, lineBoxChain *[][]int, lineBlocker []bool, sepImage []float32, idImage []int32) {
	d.logf("chain_space\n")
	fixChainInfo(boxes, lineBoxChain)
	chains, nBoxes := *lineBoxChain, len(boxes)
	if len(d.boundFlg) < nBoxes {
		d.boundFlg = make([]bool, nBoxes)
	}
	if len(d.unbinedFlg) < nBoxes {
		d.unbinedFlg = make([]bool, nBoxes)
	}
	bound, isUnbined := d.boundFlg[:nBoxes], d.unbinedFlg[:nBoxes]
	clear(bound)
	clear(isUnbined)
	for _, ch := range chains {
		for _, boxid := range ch {
			bound[boxid] = true
		}
	}
	for i := range nBoxes {
		if bound[i] || (boxes[i].subtype&(2+4)) == (2+4) {
			continue
		}
		if (boxes[i].subtype & 8) == 8 {
			chains = append(chains, []int{i})
			continue
		}
		isUnbined[i] = true
	}
	chainCont := make([]int, len(chains))
	for i := range chainCont {
		chainCont[i] = -1
	}
	ctx := spaceLinkCtx{
		boxes: boxes, chains: chains,
		chainIDMap: d.createChainIDMap(boxes, chains, lineBlocker, 1.0, 0),
		sepImage:   sepImage, idImage: idImage, isUnbined: isUnbined, chainCont: chainCont,
		bw: d.width, bh: d.height, sepTh2: d.params.SepValueTh2,
	}
	for chainid := range chains {
		ctx.linkChain(chainid)
	}
	var visited []int
	for chainid := range chains {
		if chainCont[chainid] < 0 {
			continue
		}
		visited = visited[:0]
		root := chainCont[chainid]
		for root >= 0 && !slices.Contains(visited, root) {
			visited = append(visited, root)
			root = chainCont[root]
		}
		chainCont[chainid] = root
	}
	for chainid := range chains {
		if root := chainCont[chainid]; root >= 0 {
			chains[root] = append(chains[root], chains[chainid]...)
			chains[chainid] = nil
		}
	}
	*lineBoxChain = chains
	fixChainInfo(boxes, lineBoxChain)
}

func (d *detector) searchLoop(boxes []charbox, lineBoxChain *[][]int, lineBlocker []bool, idImage []int32, sepImage []float32) {
	d.logf("loop\n")
	for {
		d.combineChains(lineBlocker, boxes, lineBoxChain)
		if !d.fixUnbined(lineBlocker, boxes, lineBoxChain) {
			break
		}
	}
	d.splitDoubleLine1(boxes, lineBoxChain)
	d.splitDoubleLine2(boxes, lineBoxChain)
	d.splitDoubleLine3(boxes, lineBoxChain)
	d.chainSpace(boxes, lineBoxChain, lineBlocker, sepImage, idImage)
	d.logf("loop done\n")
}
