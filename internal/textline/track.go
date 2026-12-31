package textline

import (
	"math"
	"slices"
)

func cmpBoxPair(boxes []charbox, a, b int, byX bool) int {
	if byX {
		if c := cmpF32(boxes[a].cx, boxes[b].cx); c != 0 {
			return c
		}
		if c := cmpF32(boxes[a].cy, boxes[b].cy); c != 0 {
			return c
		}
		return a - b
	}
	if c := cmpF32(boxes[a].cy, boxes[b].cy); c != 0 {
		return c
	}
	if c := cmpF32(boxes[a].cx, boxes[b].cx); c != 0 {
		return c
	}
	return a - b
}

func sortChainAxis(chain []int, boxes []charbox, hori bool) {
	slices.SortFunc(chain, func(a, b int) int { return cmpBoxPair(boxes, a, b, hori) })
	for it := 0; it < len(chain); {
		it2 := it + 1
		edge := boxes[chain[it]].cy + boxes[chain[it]].h/2
		if hori {
			edge = boxes[chain[it]].cx + boxes[chain[it]].w/2
		}
		for it2 < len(chain) {
			pos := boxes[chain[it2]].cy
			if hori {
				pos = boxes[chain[it2]].cx
			}
			if edge <= pos {
				break
			}
			it2++
		}
		if it2-it > 1 {
			slices.SortFunc(chain[it:it2], func(a, b int) int { return cmpBoxPair(boxes, a, b, !hori) })
		}
		it = it2
	}
}

func sortChain(chain []int, boxes []charbox) {
	if len(chain) < 2 {
		return
	}
	sortChainAxis(chain, boxes, math.Abs(boxes[chain[0]].direction) < math.Pi/4)
}

func fixChainInfo(boxes []charbox, lineBoxChain *[][]int) {
	chains := *lineBoxChain
	dst := 0
	for i := range chains {
		if len(chains[i]) >= 2 {
			chains[dst] = chains[i]
			dst++
		}
	}
	chains = chains[:dst]
	*lineBoxChain = chains
	for i := range chains {
		sortChain(chains[i], boxes)
		dir, _, _, _, _, _, _ := searchChain(chains[i], boxes)
		dirF64 := float64(dir)
		for _, boxid := range chains[i] {
			boxes[boxid].direction = dirF64
		}
	}
}

func searchChain(chain []int, boxes []charbox) (direction float32, w, h float64, startCX, startCY, endCX, endCY float32) {
	direction, w, h, startCX, startCY, endCX, endCY, _ = searchChainBuf(chain, boxes, nil)
	return
}

func (d *detector) searchChainScratch(chain []int, boxes []charbox) (direction float32, w, h float64, startCX, startCY, endCX, endCY float32) {
	var buf []int
	direction, w, h, startCX, startCY, endCX, endCY, buf = searchChainBuf(chain, boxes, d.nonrubyBuf)
	d.nonrubyBuf = buf
	return
}

func searchChainBuf(chain []int, boxes []charbox, scratch []int) (direction float32, w, h float64, startCX, startCY, endCX, endCY float32, outBuf []int) {
	outBuf = scratch[:0]
	if len(chain) == 0 {
		return 0, 0, 0, -1, -1, -1, -1, outBuf
	}
	nonruby := outBuf
	for _, id := range chain {
		b := &boxes[id]
		if (b.subtype&(2+4)) == (2+4) || b.doubleLine > 0 {
			continue
		}
		nonruby = append(nonruby, id)
		w, h = max(w, float64(b.w)), max(h, float64(b.h))
	}
	outBuf = nonruby
	if len(nonruby) == 0 {
		return 0, 0, 0, -1, -1, -1, -1, outBuf
	}
	direction = float32(boxes[nonruby[0]].direction)
	n := len(nonruby)
	var sum float64
	if math.Abs(float64(direction)) < math.Pi/4 {
		startCY, sum = 0, 0.0
		for i, id := range nonruby {
			b := &boxes[id]
			weight := float64(b.w*b.h) / float64(i+1)
			startCY = float32(float64(startCY) + float64(b.cy)*weight)
			sum += weight
		}
		startCY, startCX = float32(float64(startCY)/sum), boxes[nonruby[0]].cx
		endCY, sum = 0, 0.0
		for i, id := range nonruby {
			b := &boxes[id]
			weight := float64(b.w*b.h) / float64(n-i)
			endCY = float32(float64(endCY) + float64(b.cy)*weight)
			sum += weight
		}
		endCY, endCX = float32(float64(endCY)/sum), boxes[nonruby[n-1]].cx
		direction = float32(math.Atan2(float64(endCY-startCY), float64(endCX-startCX)))
		if float64(direction) > math.Pi/2 {
			direction = float32(float64(direction) - math.Pi)
		}
	} else {
		startCX, sum = 0, 0.0
		for i, id := range nonruby {
			b := &boxes[id]
			weight := float64(b.w*b.h) / float64(i+1)
			startCX = float32(float64(startCX) + float64(b.cx)*weight)
			sum += weight
		}
		startCX, startCY = float32(float64(startCX)/sum), boxes[nonruby[0]].cy
		endCX, sum = 0, 0.0
		for i, id := range nonruby {
			b := &boxes[id]
			weight := float64(b.w*b.h) / float64(n-i)
			endCX = float32(float64(endCX) + float64(b.cx)*weight)
			sum += weight
		}
		endCX, endCY = float32(float64(endCX)/sum), boxes[nonruby[n-1]].cy
		direction = float32(math.Atan2(float64(endCY-startCY), float64(endCX-startCX)))
	}
	return direction, w, h, startCX, startCY, endCX, endCY, outBuf
}

func isValidCenterBox(b *charbox, maxWH float64) bool {
	return (b.subtype&(2+4)) != (2+4) && b.doubleLine <= 0 && float64(max(b.w, b.h))/maxWH >= 0.4
}

func (d *detector) findLineCenterID(boxes []charbox, lineBoxChain [][]int, chainid int) (lineSelectID []int, gen uint32, direction float32, w, h float64, startCX, startCY, endCX, endCY float32) {
	d.ensureSelectMark(len(boxes))
	gen = d.nextSelectGen()
	sel := d.selectBuf[:0]
	direction, w, h, startCX, startCY, endCX, endCY = d.searchChainScratch(lineBoxChain[chainid], boxes)
	maxWH := max(w, h)
	var sumX, sumY float32
	count := 0
	for _, boxid := range lineBoxChain[chainid] {
		b := &boxes[boxid]
		if !isValidCenterBox(b, maxWH) {
			continue
		}
		sumX, sumY, count = sumX+b.cx, sumY+b.cy, count+1
	}
	if count == 0 {
		d.selectBuf = sel
		return sel, gen, direction, w, h, startCX, startCY, endCX, endCY
	}
	centerX, centerY, halfMax := sumX/float32(count), sumY/float32(count), float32(maxWH/2)
	hori := math.Abs(float64(direction)) < math.Pi/4
	tanD := float32(math.Tan(math.Pi/2 - float64(direction)))
	if hori {
		tanD = float32(math.Tan(float64(direction)))
	}
	for _, boxid := range lineBoxChain[chainid] {
		b := &boxes[boxid]
		if !isValidCenterBox(b, maxWH) {
			continue
		}
		off := float32(math.Abs(float64(tanD*(b.cy-centerY) + centerX - b.cx)))
		if hori {
			off = float32(math.Abs(float64(tanD*(b.cx-centerX) + centerY - b.cy)))
		}
		if off < halfMax {
			sel = append(sel, boxid)
			d.selectMark[boxid] = gen
		}
	}
	d.selectBuf = sel
	return sel, gen, direction, w, h, startCX, startCY, endCX, endCY
}

type trackExtCtx struct {
	bw, bh      int
	x, y        []int
	xi, yi      []float32
	lineBlocker []bool
}

func (t *trackExtCtx) appendHori(span float64, before bool) {
	if before {
		x1, y1, x2, y2 := float64(t.xi[0]), float64(t.yi[0]), float64(t.xi[1]), float64(t.yi[1])
		a, limit := (y2-y1)/(x2-x1), x1-span
		for xp := int(x1); float64(xp) > limit; xp -= boxScale {
			ypF := (float64(xp)-x1)*a + y1
			if math.IsNaN(ypF) || math.IsInf(ypF, 0) {
				continue
			}
			yp := int(ypF)
			xp1, yp1 := xp/boxScale, yp/boxScale
			if xp1 < 0 || xp1 >= t.bw || yp1 < 0 || yp1 >= t.bh {
				continue
			}
			if t.lineBlocker[yp1*t.bw+xp1] {
				break
			}
			t.x, t.y = append(t.x, xp), append(t.y, yp)
		}
		slices.Reverse(t.x)
		slices.Reverse(t.y)
		return
	}
	n := len(t.xi)
	x1, y1, x2, y2 := float64(t.xi[n-2]), float64(t.yi[n-2]), float64(t.xi[n-1]), float64(t.yi[n-1])
	a, limit := (y2-y1)/(x2-x1), x2+span
	for xp := int(x2); float64(xp) < limit; xp += boxScale {
		ypF := (float64(xp)-x1)*a + y1
		if math.IsNaN(ypF) || math.IsInf(ypF, 0) {
			continue
		}
		yp := int(ypF)
		xp1, yp1 := xp/boxScale, yp/boxScale
		if xp1 < 0 || xp1 >= t.bw || yp1 < 0 || yp1 >= t.bh {
			continue
		}
		if t.lineBlocker[yp1*t.bw+xp1] {
			break
		}
		t.x, t.y = append(t.x, xp), append(t.y, yp)
	}
}

func (t *trackExtCtx) appendVert(span float64, before bool) {
	if before {
		x1, y1, x2, y2 := float64(t.xi[0]), float64(t.yi[0]), float64(t.xi[1]), float64(t.yi[1])
		a, limit := (x2-x1)/(y2-y1), y1-span
		for yp := int(y1); float64(yp) > limit; yp -= boxScale {
			xpF := (float64(yp)-y1)*a + x1
			if math.IsNaN(xpF) || math.IsInf(xpF, 0) {
				continue
			}
			xp := int(xpF)
			xp1, yp1 := xp/boxScale, yp/boxScale
			if xp1 < 0 || xp1 >= t.bw || yp1 < 0 || yp1 >= t.bh {
				continue
			}
			if t.lineBlocker[yp1*t.bw+xp1] {
				break
			}
			t.x, t.y = append(t.x, xp), append(t.y, yp)
		}
		slices.Reverse(t.x)
		slices.Reverse(t.y)
		return
	}
	n := len(t.xi)
	x1, y1, x2, y2 := float64(t.xi[n-2]), float64(t.yi[n-2]), float64(t.xi[n-1]), float64(t.yi[n-1])
	a, limit := (x2-x1)/(y2-y1), y2+span
	for yp := int(y2); float64(yp) < limit; yp += boxScale {
		xpF := (float64(yp)-y1)*a + x1
		if math.IsNaN(xpF) || math.IsInf(xpF, 0) {
			continue
		}
		xp := int(xpF)
		xp1, yp1 := xp/boxScale, yp/boxScale
		if xp1 < 0 || xp1 >= t.bw || yp1 < 0 || yp1 >= t.bh {
			continue
		}
		if t.lineBlocker[yp1*t.bw+xp1] {
			break
		}
		t.x, t.y = append(t.x, xp), append(t.y, yp)
	}
}

func (t *trackExtCtx) buildHoriTrack(d *detector, boxes []charbox, chain, lineSelectID []int, gen uint32, span float64) {
	j := lineSelectID[0]
	trackCY := boxes[j].cy
	t.xi, t.yi = append(t.xi, boxes[j].cx-boxes[j].w/2), append(t.yi, trackCY)
	for _, boxid := range chain {
		if (boxes[boxid].subtype & (2 + 4)) == (2 + 4) {
			continue
		}
		if d.selectMark[boxid] == gen {
			trackCY = (trackCY + boxes[boxid].cy) / 2
		}
		t.xi, t.yi = append(t.xi, boxes[boxid].cx), append(t.yi, trackCY)
	}
	j = lineSelectID[len(lineSelectID)-1]
	t.xi, t.yi = append(t.xi, boxes[j].cx+boxes[j].w/2), append(t.yi, boxes[j].cy)
	if span >= 0 && len(t.xi) >= 2 {
		t.appendHori(span, true)
	}
	for i := 0; i < len(t.xi)-1; i++ {
		x1, y1, x2, y2 := float64(t.xi[i]), float64(t.yi[i]), float64(t.xi[i+1]), float64(t.yi[i+1])
		a := (y2 - y1) / (x2 - x1)
		if math.IsNaN(a) || math.IsInf(a, 0) {
			continue
		}
		for xp := int(x1); float64(xp) < x2; xp += boxScale {
			t.x, t.y = append(t.x, xp), append(t.y, int((float64(xp)-x1)*a+y1))
		}
	}
	if span >= 0 && len(t.xi) >= 2 {
		t.appendHori(span, false)
	}
}

func (t *trackExtCtx) buildVertTrack(d *detector, boxes []charbox, chain, lineSelectID []int, gen uint32, span float64) {
	j := lineSelectID[0]
	trackCX := boxes[j].cx
	t.xi, t.yi = append(t.xi, trackCX), append(t.yi, boxes[j].cy-boxes[j].h/2)
	for _, boxid := range chain {
		if (boxes[boxid].subtype & (2 + 4)) == (2 + 4) {
			continue
		}
		if d.selectMark[boxid] == gen {
			trackCX = (trackCX + boxes[boxid].cx) / 2
		}
		t.xi, t.yi = append(t.xi, trackCX), append(t.yi, boxes[boxid].cy)
	}
	j = lineSelectID[len(lineSelectID)-1]
	t.xi, t.yi = append(t.xi, boxes[j].cx), append(t.yi, boxes[j].cy+boxes[j].h/2)
	if span >= 0 && len(t.xi) >= 2 {
		t.appendVert(span, true)
	}
	for i := 0; i < len(t.xi)-1; i++ {
		x1, y1, x2, y2 := float64(t.xi[i]), float64(t.yi[i]), float64(t.xi[i+1]), float64(t.yi[i+1])
		a := (x2 - x1) / (y2 - y1)
		if math.IsNaN(a) || math.IsInf(a, 0) {
			continue
		}
		for yp := int(y1); float64(yp) < y2; yp += boxScale {
			t.x, t.y = append(t.x, int((float64(yp)-y1)*a+x1)), append(t.y, yp)
		}
	}
	if span >= 0 && len(t.xi) >= 2 {
		t.appendVert(span, false)
	}
}

func (d *detector) makeTrackLine(boxes []charbox, lineBoxChain [][]int, lineBlocker []bool, chainid, extraLen int) (x, y []int, direction float32, w, h float64) {
	tc := trackExtCtx{bw: d.width, bh: d.height, x: d.trackX[:0], y: d.trackY[:0], xi: d.trackXi[:0], yi: d.trackYi[:0], lineBlocker: lineBlocker}
	lineSelectID, gen, dir, cw, ch, _, _, _, _ := d.findLineCenterID(boxes, lineBoxChain, chainid)
	direction, w, h = dir, cw, ch
	if len(lineSelectID) > 0 {
		tc.buildTrackByDir(d, boxes, trackDirSpec{
			chain: lineBoxChain[chainid], lineSelectID: lineSelectID, gen: gen,
			direction: direction, w: w, h: h, extraLen: extraLen,
		})
	}
	d.trackX, d.trackY, d.trackXi, d.trackYi = tc.x, tc.y, tc.xi, tc.yi
	return tc.x, tc.y, direction, w, h
}

type trackDirSpec struct {
	chain        []int
	lineSelectID []int
	gen          uint32
	direction    float32
	w, h         float64
	extraLen     int
}

func (t *trackExtCtx) buildTrackByDir(d *detector, boxes []charbox, sp trackDirSpec) {
	span := -1.0
	if math.Abs(float64(sp.direction)) < math.Pi/4 {
		if sp.extraLen > 0 {
			span = float64(sp.extraLen) * sp.w * 2
		}
		t.buildHoriTrack(d, boxes, sp.chain, sp.lineSelectID, sp.gen, span)
		return
	}
	if sp.extraLen > 0 {
		span = float64(sp.extraLen) * sp.h * 2
	}
	t.buildVertTrack(d, boxes, sp.chain, sp.lineSelectID, sp.gen, span)
}

type trackStripCtx struct {
	m      []int32
	bw, bh int
	half   float64
	hori   bool
}

func (s trackStripCtx) fill(x, y []int, cid int32) {
	for i := range x {
		xi, yi := x[i]/boxScale, y[i]/boxScale
		if xi < 0 || yi < 0 || xi >= s.bw || yi >= s.bh {
			continue
		}
		if s.hori {
			for yp, ypLim := int(float64(yi)-s.half), float64(yi)+s.half; float64(yp) < ypLim; yp++ {
				if yp >= 0 && yp < s.bh && s.m[yp*s.bw+xi] < 0 {
					s.m[yp*s.bw+xi] = cid
				}
			}
			continue
		}
		row := yi * s.bw
		for xp, xpLim := int(float64(xi)-s.half), float64(xi)+s.half; float64(xp) < xpLim; xp++ {
			if xp >= 0 && xp < s.bw && s.m[row+xp] < 0 {
				s.m[row+xp] = cid
			}
		}
	}
}

func fillBoxRectInMap(m []int32, box *charbox, cid int32, bw, bh int) {
	if (box.subtype & (2 + 4)) == (2 + 4) {
		return
	}
	left := max(0, int((box.cx-box.w/3)/float32(boxScale)))
	right := min(bw, int((box.cx+box.w/3)/float32(boxScale)))
	top := max(0, int((box.cy-box.h/3)/float32(boxScale)))
	bottom := min(bh, int((box.cy+box.h/3)/float32(boxScale)))
	for yy := top; yy < bottom; yy++ {
		row := yy * bw
		for xx := left; xx < right; xx++ {
			if m[row+xx] < 0 {
				m[row+xx] = cid
			}
		}
	}
}

func (d *detector) createChainIDMap(boxes []charbox, lineBoxChain [][]int, lineBlocker []bool, ratio float64, extraLen int) []int32 {
	bw, bh := d.width, d.height
	m := d.chainIDMap[:bw*bh]
	for i := range m {
		m[i] = -1
	}
	for chainid := range lineBoxChain {
		if len(lineBoxChain[chainid]) == 0 {
			continue
		}
		x, y, direction, w, h := d.makeTrackLine(boxes, lineBoxChain, lineBlocker, chainid, extraLen)
		half := max(w, h) / 3 / float64(boxScale) * ratio
		trackStripCtx{m: m, bw: bw, bh: bh, half: half, hori: math.Abs(float64(direction)) < math.Pi/4}.fill(x, y, int32(chainid))
	}
	for chainid, ch := range lineBoxChain {
		cid := int32(chainid)
		for _, boxid := range ch {
			fillBoxRectInMap(m, &boxes[boxid], cid, bw, bh)
		}
	}
	return m
}
