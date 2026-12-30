package textline

import (
	"math"
	"slices"
)

func sortChain(chain []int, boxes []charbox) {
	if len(chain) < 2 {
		return
	}
	if math.Abs(boxes[chain[0]].direction) < math.Pi/4 {
		// Horizontal
		slices.SortFunc(chain, func(a, b int) int {
			ax, bx := boxes[a].cx, boxes[b].cx
			if ax < bx {
				return -1
			}
			if ax > bx {
				return 1
			}
			ay, by := boxes[a].cy, boxes[b].cy
			if ay < by {
				return -1
			}
			if ay > by {
				return 1
			}
			return a - b
		})
		it := 0
		for it < len(chain) {
			it2 := it + 1
			edge := boxes[chain[it]].cx + boxes[chain[it]].w/2
			for it2 < len(chain) {
				if edge > boxes[chain[it2]].cx {
					it2++
					continue
				}
				break
			}
			if it2-it > 1 {
				slices.SortFunc(chain[it:it2], func(a, b int) int {
					ay, by := boxes[a].cy, boxes[b].cy
					if ay < by {
						return -1
					}
					if ay > by {
						return 1
					}
					ax, bx := boxes[a].cx, boxes[b].cx
					if ax < bx {
						return -1
					}
					if ax > bx {
						return 1
					}
					return a - b
				})
			}
			it = it2
		}
	} else {
		// Vertical
		slices.SortFunc(chain, func(a, b int) int {
			ay, by := boxes[a].cy, boxes[b].cy
			if ay < by {
				return -1
			}
			if ay > by {
				return 1
			}
			ax, bx := boxes[a].cx, boxes[b].cx
			if ax < bx {
				return -1
			}
			if ax > bx {
				return 1
			}
			return a - b
		})
		it := 0
		for it < len(chain) {
			it2 := it + 1
			edge := boxes[chain[it]].cy + boxes[chain[it]].h/2
			for it2 < len(chain) {
				if edge > boxes[chain[it2]].cy {
					it2++
					continue
				}
				break
			}
			if it2-it > 1 {
				slices.SortFunc(chain[it:it2], func(a, b int) int {
					ax, bx := boxes[a].cx, boxes[b].cx
					if ax < bx {
						return -1
					}
					if ax > bx {
						return 1
					}
					ay, by := boxes[a].cy, boxes[b].cy
					if ay < by {
						return -1
					}
					if ay > by {
						return 1
					}
					return a - b
				})
			}
			it = it2
		}
	}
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
		if (b.subtype & (2 + 4)) == (2 + 4) {
			continue
		}
		if b.doubleLine > 0 {
			continue
		}
		nonruby = append(nonruby, id)
		if float64(b.w) > w {
			w = float64(b.w)
		}
		if float64(b.h) > h {
			h = float64(b.h)
		}
	}
	outBuf = nonruby
	if len(nonruby) == 0 {
		return 0, 0, 0, -1, -1, -1, -1, outBuf
	}
	direction = float32(boxes[nonruby[0]].direction)
	n := len(nonruby)
	if math.Abs(float64(direction)) < math.Pi/4 {
		// Horizontal
		startCY = 0
		sum := 0.0
		for i, id := range nonruby {
			b := &boxes[id]
			weight := float64(b.w*b.h) / float64(i+1)
			startCY = float32(float64(startCY) + float64(b.cy)*weight)
			sum += weight
		}
		startCY = float32(float64(startCY) / sum)
		startCX = boxes[nonruby[0]].cx

		endCY = 0
		sum = 0.0
		for i, id := range nonruby {
			b := &boxes[id]
			weight := float64(b.w*b.h) / float64(n-i)
			endCY = float32(float64(endCY) + float64(b.cy)*weight)
			sum += weight
		}
		endCY = float32(float64(endCY) / sum)
		endCX = boxes[nonruby[n-1]].cx
		direction = float32(math.Atan2(float64(endCY-startCY), float64(endCX-startCX)))
		if float64(direction) > math.Pi/2 {
			direction = float32(float64(direction) - math.Pi)
		}
	} else {
		// Vertical
		startCX = 0
		sum := 0.0
		for i, id := range nonruby {
			b := &boxes[id]
			weight := float64(b.w*b.h) / float64(i+1)
			startCX = float32(float64(startCX) + float64(b.cx)*weight)
			sum += weight
		}
		startCX = float32(float64(startCX) / sum)
		startCY = boxes[nonruby[0]].cy

		endCX = 0
		sum = 0.0
		for i, id := range nonruby {
			b := &boxes[id]
			weight := float64(b.w*b.h) / float64(n-i)
			endCX = float32(float64(endCX) + float64(b.cx)*weight)
			sum += weight
		}
		endCX = float32(float64(endCX) / sum)
		endCY = boxes[nonruby[n-1]].cy
		direction = float32(math.Atan2(float64(endCY-startCY), float64(endCX-startCX)))
	}
	return direction, w, h, startCX, startCY, endCX, endCY, outBuf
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
		if (b.subtype & (2 + 4)) == (2 + 4) {
			continue
		}
		if b.doubleLine > 0 {
			continue
		}
		if float64(max(b.w, b.h))/maxWH < 0.4 {
			continue
		}
		sumX += b.cx
		sumY += b.cy
		count++
	}
	if count == 0 {
		d.selectBuf = sel
		return sel, gen, direction, w, h, startCX, startCY, endCX, endCY
	}
	centerX := sumX / float32(count)
	centerY := sumY / float32(count)
	halfMax := float32(maxWH / 2)
	if math.Abs(float64(direction)) < math.Pi/4 {
		tanD := float32(math.Tan(float64(direction)))
		for _, boxid := range lineBoxChain[chainid] {
			b := &boxes[boxid]
			if (b.subtype & (2 + 4)) == (2 + 4) {
				continue
			}
			if b.doubleLine > 0 {
				continue
			}
			if float64(max(b.w, b.h))/maxWH < 0.4 {
				continue
			}
			xi := b.cx - centerX
			yi := tanD*xi + centerY
			if float32(math.Abs(float64(yi-b.cy))) < halfMax {
				sel = append(sel, boxid)
				d.selectMark[boxid] = gen
			}
		}
	} else {
		tanD := float32(math.Tan(math.Pi/2 - float64(direction)))
		for _, boxid := range lineBoxChain[chainid] {
			b := &boxes[boxid]
			if (b.subtype & (2 + 4)) == (2 + 4) {
				continue
			}
			if b.doubleLine > 0 {
				continue
			}
			if float64(max(b.w, b.h))/maxWH < 0.4 {
				continue
			}
			yi := b.cy - centerY
			xi := tanD*yi + centerX
			if float32(math.Abs(float64(xi-b.cx))) < halfMax {
				sel = append(sel, boxid)
				d.selectMark[boxid] = gen
			}
		}
	}
	d.selectBuf = sel
	return sel, gen, direction, w, h, startCX, startCY, endCX, endCY
}

func (d *detector) makeTrackLine(boxes []charbox, lineBoxChain [][]int, lineBlocker []bool, chainid, extraLen int) (x, y []int, direction float32, w, h float64) {
	x = d.trackX[:0]
	y = d.trackY[:0]
	xi := d.trackXi[:0]
	yi := d.trackYi[:0]

	lineSelectID, gen, dir, cw, ch, _, _, _, _ := d.findLineCenterID(boxes, lineBoxChain, chainid)
	direction = dir
	w = cw
	h = ch

	if len(lineSelectID) == 0 {
		d.trackX, d.trackY, d.trackXi, d.trackYi = x, y, xi, yi
		return x, y, direction, w, h
	}

	bw, bh := d.width, d.height
	if math.Abs(float64(direction)) < math.Pi/4 {
		// Horizontal
		j := lineSelectID[0]
		trackCY := boxes[j].cy
		xi = append(xi, boxes[j].cx-boxes[j].w/2)
		yi = append(yi, trackCY)

		for _, boxid := range lineBoxChain[chainid] {
			if (boxes[boxid].subtype & (2 + 4)) == (2 + 4) {
				continue
			}
			if d.selectMark[boxid] == gen {
				trackCY = (trackCY + boxes[boxid].cy) / 2
			}
			xi = append(xi, boxes[boxid].cx)
			yi = append(yi, trackCY)
		}

		j = lineSelectID[len(lineSelectID)-1]
		trackCY = boxes[j].cy
		xi = append(xi, boxes[j].cx+boxes[j].w/2)
		yi = append(yi, trackCY)

		if extraLen > 0 && len(xi) >= 2 {
			x1 := float64(xi[0])
			y1 := float64(yi[0])
			x2 := float64(xi[1])
			y2 := float64(yi[1])
			a := (y2 - y1) / (x2 - x1)
			limit := x1 - float64(extraLen)*w*2
			for xp := int(x1); float64(xp) > limit; xp -= boxScale {
				ypF := (float64(xp)-x1)*a + y1
				if math.IsNaN(ypF) || math.IsInf(ypF, 0) {
					continue
				}
				yp := int(ypF)
				xp1 := xp / boxScale
				yp1 := yp / boxScale
				if xp1 < 0 || xp1 >= bw || yp1 < 0 || yp1 >= bh {
					continue
				}
				if lineBlocker[yp1*bw+xp1] {
					break
				}
				x = append(x, xp)
				y = append(y, yp)
			}
			slices.Reverse(x)
			slices.Reverse(y)
		}

		for i := 0; i < len(xi)-1; i++ {
			x1 := float64(xi[i])
			y1 := float64(yi[i])
			x2 := float64(xi[i+1])
			y2 := float64(yi[i+1])
			a := (y2 - y1) / (x2 - x1)
			if math.IsNaN(a) || math.IsInf(a, 0) {
				continue
			}
			for xp := int(x1); float64(xp) < x2; xp += boxScale {
				yp := int((float64(xp)-x1)*a + y1)
				x = append(x, xp)
				y = append(y, yp)
			}
		}

		if extraLen > 0 && len(xi) >= 2 {
			x1 := float64(xi[len(xi)-2])
			y1 := float64(yi[len(xi)-2])
			x2 := float64(xi[len(xi)-1])
			y2 := float64(yi[len(xi)-1])
			a := (y2 - y1) / (x2 - x1)
			limit := x2 + float64(extraLen)*w*2
			for xp := int(x2); float64(xp) < limit; xp += boxScale {
				ypF := (float64(xp)-x1)*a + y1
				if math.IsNaN(ypF) || math.IsInf(ypF, 0) {
					continue
				}
				yp := int(ypF)
				xp1 := xp / boxScale
				yp1 := yp / boxScale
				if xp1 < 0 || xp1 >= bw || yp1 < 0 || yp1 >= bh {
					continue
				}
				if lineBlocker[yp1*bw+xp1] {
					break
				}
				x = append(x, xp)
				y = append(y, yp)
			}
		}
	} else {
		// Vertical
		j := lineSelectID[0]
		trackCX := boxes[j].cx
		xi = append(xi, trackCX)
		yi = append(yi, boxes[j].cy-boxes[j].h/2)

		for _, boxid := range lineBoxChain[chainid] {
			if (boxes[boxid].subtype & (2 + 4)) == (2 + 4) {
				continue
			}
			if d.selectMark[boxid] == gen {
				trackCX = (trackCX + boxes[boxid].cx) / 2
			}
			xi = append(xi, trackCX)
			yi = append(yi, boxes[boxid].cy)
		}

		j = lineSelectID[len(lineSelectID)-1]
		trackCX = boxes[j].cx
		xi = append(xi, trackCX)
		yi = append(yi, boxes[j].cy+boxes[j].h/2)

		if extraLen > 0 && len(xi) >= 2 {
			x1 := float64(xi[0])
			y1 := float64(yi[0])
			x2 := float64(xi[1])
			y2 := float64(yi[1])
			a := (x2 - x1) / (y2 - y1)
			limit := y1 - float64(extraLen)*h*2
			for yp := int(y1); float64(yp) > limit; yp -= boxScale {
				xpF := (float64(yp)-y1)*a + x1
				if math.IsNaN(xpF) || math.IsInf(xpF, 0) {
					continue
				}
				xp := int(xpF)
				xp1 := xp / boxScale
				yp1 := yp / boxScale
				if xp1 < 0 || xp1 >= bw || yp1 < 0 || yp1 >= bh {
					continue
				}
				if lineBlocker[yp1*bw+xp1] {
					break
				}
				x = append(x, xp)
				y = append(y, yp)
			}
			slices.Reverse(x)
			slices.Reverse(y)
		}

		for i := 0; i < len(xi)-1; i++ {
			x1 := float64(xi[i])
			y1 := float64(yi[i])
			x2 := float64(xi[i+1])
			y2 := float64(yi[i+1])
			a := (x2 - x1) / (y2 - y1)
			if math.IsNaN(a) || math.IsInf(a, 0) {
				continue
			}
			for yp := int(y1); float64(yp) < y2; yp += boxScale {
				xp := int((float64(yp)-y1)*a + x1)
				x = append(x, xp)
				y = append(y, yp)
			}
		}

		if extraLen > 0 && len(xi) >= 2 {
			x1 := float64(xi[len(xi)-2])
			y1 := float64(yi[len(xi)-2])
			x2 := float64(xi[len(xi)-1])
			y2 := float64(yi[len(xi)-1])
			a := (x2 - x1) / (y2 - y1)
			limit := y2 + float64(extraLen)*h*2
			for yp := int(y2); float64(yp) < limit; yp += boxScale {
				xpF := (float64(yp)-y1)*a + x1
				if math.IsNaN(xpF) || math.IsInf(xpF, 0) {
					continue
				}
				xp := int(xpF)
				xp1 := xp / boxScale
				yp1 := yp / boxScale
				if xp1 < 0 || xp1 >= bw || yp1 < 0 || yp1 >= bh {
					continue
				}
				if lineBlocker[yp1*bw+xp1] {
					break
				}
				x = append(x, xp)
				y = append(y, yp)
			}
		}
	}

	d.trackX, d.trackY, d.trackXi, d.trackYi = x, y, xi, yi
	return x, y, direction, w, h
}

func (d *detector) createChainIDMap(boxes []charbox, lineBoxChain [][]int, lineBlocker []bool, ratio float64, extraLen int) []int32 {
	bw, bh := d.width, d.height
	total := bw * bh
	m := d.chainIDMap[:total]
	for i := range m {
		m[i] = -1
	}

	for chainid := range lineBoxChain {
		if len(lineBoxChain[chainid]) == 0 {
			continue
		}
		x, y, direction, w, h := d.makeTrackLine(boxes, lineBoxChain, lineBlocker, chainid, extraLen)
		sS := max(w, h)
		half := sS / 3 / float64(boxScale) * ratio
		cid := int32(chainid)
		if math.Abs(float64(direction)) < math.Pi/4 {
			for i := range x {
				xi := x[i] / boxScale
				yi := y[i] / boxScale
				if xi < 0 || yi < 0 || xi >= bw || yi >= bh {
					continue
				}
				ypStart := int(float64(yi) - half)
				ypLimit := float64(yi) + half
				for yp := ypStart; float64(yp) < ypLimit; yp++ {
					if yp < 0 || yp >= bh {
						continue
					}
					idx := yp*bw + xi
					if m[idx] < 0 {
						m[idx] = cid
					}
				}
			}
		} else {
			for i := range x {
				xi := x[i] / boxScale
				yi := y[i] / boxScale
				if xi < 0 || yi < 0 || xi >= bw || yi >= bh {
					continue
				}
				xpStart := int(float64(xi) - half)
				xpLimit := float64(xi) + half
				row := yi * bw
				for xp := xpStart; float64(xp) < xpLimit; xp++ {
					if xp < 0 || xp >= bw {
						continue
					}
					idx := row + xp
					if m[idx] < 0 {
						m[idx] = cid
					}
				}
			}
		}
	}

	for chainid := range lineBoxChain {
		cid := int32(chainid)
		for _, boxid := range lineBoxChain[chainid] {
			box := &boxes[boxid]
			if (box.subtype & (2 + 4)) == (2 + 4) {
				continue
			}
			left := int((box.cx - box.w/3) / float32(boxScale))
			right := int((box.cx + box.w/3) / float32(boxScale))
			top := int((box.cy - box.h/3) / float32(boxScale))
			bottom := int((box.cy + box.h/3) / float32(boxScale))
			if top < 0 {
				top = 0
			}
			if bottom > bh {
				bottom = bh
			}
			if left < 0 {
				left = 0
			}
			if right > bw {
				right = bw
			}
			for yy := top; yy < bottom; yy++ {
				row := yy * bw
				for xx := left; xx < right; xx++ {
					idx := row + xx
					if m[idx] < 0 {
						m[idx] = cid
					}
				}
			}
		}
	}
	return m
}

func processMerge(lineBoxChain *[][]int, mergeChain []int) {
	chains := *lineBoxChain
	rootID := make([]int, len(chains))
	for i := range rootID {
		rootID[i] = -1
	}
	newID := len(chains)
	var loopCheck []int
	for i := 0; i < len(mergeChain); i++ {
		if mergeChain[i] == -1 {
			continue
		}
		loopCheck = loopCheck[:0]
		j := mergeChain[i]
		loopCheck = append(loopCheck, j)
		for mergeChain[j] != -1 && !slices.Contains(loopCheck, mergeChain[j]) {
			j = mergeChain[j]
			loopCheck = append(loopCheck, j)
		}
		if mergeChain[j] != -1 {
			k := -1
			for _, c := range loopCheck {
				if rootID[c] < 0 {
					continue
				}
				k = rootID[c]
				break
			}
			if k < 0 {
				chains = append(chains, nil)
				rootID = append(rootID, -1)
				rootID[i] = newID
				newID = len(chains)
			} else {
				rootID[i] = k
			}
		} else {
			rootID[i] = j
		}
	}
	for i := 0; i < len(chains); i++ {
		if rootID[i] < 0 {
			continue
		}
		r := rootID[i]
		chains[r] = append(chains[r], chains[i]...)
		chains[i] = nil
	}
	for i := range chains {
		if len(chains[i]) < 2 {
			continue
		}
		slices.Sort(chains[i])
		chains[i] = slices.Compact(chains[i])
	}
	*lineBoxChain = chains
}

func (d *detector) combineChains(lineBlocker []bool, boxes []charbox, lineBoxChain *[][]int) {
	d.logf("combine_chains\n")
	bw, bh := d.width, d.height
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

		for chainid := range chains {
			ch := chains[chainid]
			boxid1 := ch[0]
			boxid2 := ch[len(ch)-1]
			var w, h float64
			for _, id := range ch {
				if float64(boxes[id].w) > w {
					w = float64(boxes[id].w)
				}
				if float64(boxes[id].h) > h {
					h = float64(boxes[id].h)
				}
			}

			doneGen := d.nextChainMark(&d.doneMark, &d.doneGen)
			oth1Gen := d.nextChainMark(&d.oth1Mark, &d.oth1Gen)
			oth2Gen := d.nextChainMark(&d.oth2Mark, &d.oth2Gen)
			hasDone := false
			other1 = other1[:0]
			other2 = other2[:0]

			if math.Abs(boxes[boxid1].direction) < math.Pi/4 {
				// Horizontal
				startCY0 := float64(boxes[ch[len(ch)-1]].cy)
				for i := len(ch) - 1; i >= 0; i-- {
					startCY0 = 0.25*startCY0 + 0.75*float64(boxes[ch[i]].cy)
				}
				endCY0 := float64(boxes[ch[0]].cy)
				for i := 0; i < len(ch); i++ {
					endCY0 = 0.25*endCY0 + 0.75*float64(boxes[ch[i]].cy)
				}
				var spaceSum float64
				for i := 0; i < len(ch)-1; i++ {
					a, b := ch[i], ch[i+1]
					rightA := boxes[a].cx + boxes[a].w/2
					leftB := boxes[b].cx - boxes[b].w/2
					if leftB > rightA {
						spaceSum += float64(leftB - rightA)
					}
				}
				space := spaceSum / float64(len(ch)-1)
				if space < 0 {
					space = 0
				}
				scanLimit := (w + space) * 3.0

				// Left search
			find1:
				for xs := 0; float64(xs) < scanLimit; xs += boxScale {
					x := int(float64(boxes[boxid1].cx) - w/2 - float64(xs))
					x /= boxScale
					if x < 0 || x >= bw {
						continue
					}
					for yk := -5; yk <= 5; yk++ {
						y := int(startCY0 + h/8.0*float64(yk)/5.0)
						y /= boxScale
						if y < 0 || y >= bh {
							continue
						}
						idx := y*bw + x
						if lineBlocker[idx] {
							other1 = other1[:0]
							break find1
						}
						otherCID := int(chainIDMap[idx])
						if otherCID >= 0 && otherCID != chainid &&
							d.doneMark[otherCID] != doneGen &&
							d.oth1Mark[otherCID] != oth1Gen {
							och := chains[otherCID]
							if math.Abs(boxes[och[len(och)-1]].direction) < math.Pi/4 &&
								boxes[och[len(och)-1]].doubleLine == boxes[boxid1].doubleLine {
								var h1 float64
								for _, id := range och {
									if float64(boxes[id].h) > h1 {
										h1 = float64(boxes[id].h)
									}
								}
								// Preserve C++ quirk: uses end_cy0 on RHS (search_loop.cpp:676).
								endCY1 := float64(boxes[och[0]].cy)
								for i := 0; i < len(och); i++ {
									endCY1 = 0.25*endCY0 + 0.75*float64(boxes[och[i]].cy)
								}
								if math.Abs(startCY0-endCY1) < max(h, h1) {
									other1 = append(other1, otherCID)
									d.oth1Mark[otherCID] = oth1Gen
									continue // Preserve C++ quirk: skip done_chain (search_loop.cpp:682).
								}
							}
							d.doneMark[otherCID] = doneGen
							hasDone = true
						}
					}
					if hasDone {
						break
					}
				}
				if len(other1) == 1 {
					mergeChain[chainid] = other1[0]
				}

				// Right search (done_chain is intentionally preserved from left search).
			find2:
				for xs := 0; float64(xs) < scanLimit; xs += boxScale {
					x := int(float64(boxes[boxid2].cx) + w/2 + float64(xs))
					x /= boxScale
					if x < 0 || x >= bw {
						continue
					}
					for yk := -5; yk <= 5; yk++ {
						y := int(endCY0 + h/8.0*float64(yk)/5.0)
						y /= boxScale
						if y < 0 || y >= bh {
							continue
						}
						idx := y*bw + x
						if lineBlocker[idx] {
							other2 = other2[:0]
							break find2
						}
						otherCID := int(chainIDMap[idx])
						if otherCID >= 0 && otherCID != chainid &&
							d.doneMark[otherCID] != doneGen &&
							d.oth2Mark[otherCID] != oth2Gen {
							och := chains[otherCID]
							if math.Abs(boxes[och[len(och)-1]].direction) < math.Pi/4 &&
								boxes[och[0]].doubleLine == boxes[boxid2].doubleLine {
								var h1 float64
								for _, id := range och {
									if float64(boxes[id].h) > h1 {
										h1 = float64(boxes[id].h)
									}
								}
								startCY1 := float64(boxes[och[0]].cy)
								for i := len(och) - 1; i >= 0; i-- {
									startCY1 = 0.25*startCY1 + 0.75*float64(boxes[och[i]].cy)
								}
								if math.Abs(endCY0-startCY1) < max(h, h1) {
									other2 = append(other2, otherCID)
									d.oth2Mark[otherCID] = oth2Gen
								}
							}
							d.doneMark[otherCID] = doneGen
							hasDone = true
						}
					}
					if hasDone {
						break
					}
				}
				if len(other2) == 1 {
					mergeChain[other2[0]] = chainid
				}
			} else {
				// Vertical
				startCX0 := float64(boxes[ch[len(ch)-1]].cx)
				for i := len(ch) - 1; i >= 0; i-- {
					startCX0 = 0.25*startCX0 + 0.75*float64(boxes[ch[i]].cx)
				}
				endCX0 := float64(boxes[ch[0]].cx)
				for i := 0; i < len(ch); i++ {
					endCX0 = 0.25*endCX0 + 0.75*float64(boxes[ch[i]].cx)
				}
				var spaceSum float64
				for i := 0; i < len(ch)-1; i++ {
					a, b := ch[i], ch[i+1]
					botA := boxes[a].cy + boxes[a].h/2
					topB := boxes[b].cy - boxes[b].h/2
					if topB > botA {
						spaceSum += float64(topB - botA)
					}
				}
				space := spaceSum / float64(len(ch)-1)
				if space < 0 {
					space = 0
				}
				scanLimit := (h + space) * 3.0

				// Up search
			find3:
				for ys := 0; float64(ys) < scanLimit; ys += boxScale {
					y := int(float64(boxes[boxid1].cy) - h/2 - float64(ys))
					y /= boxScale
					if y < 0 || y >= bh {
						continue
					}
					row := y * bw
					for xk := -5; xk <= 5; xk++ {
						x := int(startCX0 + w/8.0*float64(xk)/5.0)
						x /= boxScale
						if x < 0 || x >= bw {
							continue
						}
						idx := row + x
						if lineBlocker[idx] {
							other1 = other1[:0]
							break find3
						}
						otherCID := int(chainIDMap[idx])
						if otherCID >= 0 && otherCID != chainid &&
							d.doneMark[otherCID] != doneGen &&
							d.oth1Mark[otherCID] != oth1Gen {
							och := chains[otherCID]
							if math.Abs(boxes[och[len(och)-1]].direction) > math.Pi/4 &&
								boxes[och[len(och)-1]].doubleLine == boxes[boxid1].doubleLine {
								var w1 float64
								for _, id := range och {
									if float64(boxes[id].w) > w1 {
										w1 = float64(boxes[id].w)
									}
								}
								// Preserve C++ quirk: uses end_cx0 on RHS (search_loop.cpp:785).
								endCX1 := float64(boxes[och[0]].cx)
								for i := 0; i < len(och); i++ {
									endCX1 = 0.25*endCX0 + 0.75*float64(boxes[och[i]].cx)
								}
								if math.Abs(startCX0-endCX1) < max(w, w1) {
									other1 = append(other1, otherCID)
									d.oth1Mark[otherCID] = oth1Gen
								}
							}
							d.doneMark[otherCID] = doneGen
							hasDone = true
						}
					}
					if hasDone {
						break
					}
				}
				if len(other1) == 1 {
					mergeChain[chainid] = other1[0]
				}

				// Down search (done_chain is intentionally preserved from up search).
			find4:
				for ys := 0; float64(ys) < scanLimit; ys += boxScale {
					y := int(float64(boxes[boxid2].cy) + h/2 + float64(ys))
					y /= boxScale
					if y < 0 || y >= bh {
						continue
					}
					row := y * bw
					for xk := -5; xk <= 5; xk++ {
						x := int(endCX0 + w/8.0*float64(xk)/5.0)
						x /= boxScale
						if x < 0 || x >= bw {
							continue
						}
						idx := row + x
						if lineBlocker[idx] {
							other2 = other2[:0]
							break find4
						}
						otherCID := int(chainIDMap[idx])
						if otherCID >= 0 && otherCID != chainid &&
							d.doneMark[otherCID] != doneGen &&
							d.oth2Mark[otherCID] != oth2Gen {
							och := chains[otherCID]
							if math.Abs(boxes[och[len(och)-1]].direction) > math.Pi/4 &&
								boxes[och[0]].doubleLine == boxes[boxid2].doubleLine {
								var w1 float64
								for _, id := range och {
									if float64(boxes[id].w) > w1 {
										w1 = float64(boxes[id].w)
									}
								}
								startCX1 := float64(boxes[och[0]].cx)
								for i := len(och) - 1; i >= 0; i-- {
									startCX1 = 0.25*startCX1 + 0.75*float64(boxes[och[i]].cx)
								}
								if math.Abs(endCX0-startCX1) < max(w, w1) {
									other2 = append(other2, otherCID)
									d.oth2Mark[otherCID] = oth2Gen
								}
							}
							d.doneMark[otherCID] = doneGen
							hasDone = true
						}
					}
					if hasDone {
						break
					}
				}
				if len(other2) == 1 {
					mergeChain[other2[0]] = chainid
				}
			}
		}

		allNeg := true
		for _, m := range mergeChain {
			if m != -1 {
				allNeg = false
				break
			}
		}
		if allNeg {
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

func (d *detector) fixUnbined(lineBlocker []bool, boxes []charbox, lineBoxChain *[][]int) bool {
	d.logf("fix_unbined\n")
	fixChainInfo(boxes, lineBoxChain)
	unbindCount := countUnbind(boxes, *lineBoxChain)
	bw, bh := d.width, d.height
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
		for i := 0; i < nBoxes; i++ {
			if !bound[i] && (boxes[i].subtype&(2+4)) != (2+4) {
				unbined = append(unbined, i)
			}
		}

		successCount := 0
		var chainIDMap []int32
		dirty := true

		for _, bid := range unbined {
			if dirty {
				chainIDMap = d.createChainIDMap(boxes, chains, lineBlocker, 1.0, 0)
				dirty = false
			}
			b := &boxes[bid]
			cx, cy, hw, hh := b.cx, b.cy, b.w/2, b.h/2
			qw, qh := b.w/4, b.h/4

			// 9 sample points in exact C++ order.
			var x0 [9]int
			var y0 [9]int
			x0[0], y0[0] = int(cx)/boxScale, int(cy)/boxScale
			x0[1], y0[1] = int(cx-hw)/boxScale, int(cy-hh)/boxScale
			x0[2], y0[2] = int(cx-qw)/boxScale, int(cy-qh)/boxScale
			x0[3], y0[3] = int(cx+hw)/boxScale, int(cy-hh)/boxScale
			x0[4], y0[4] = int(cx+qw)/boxScale, int(cy-qh)/boxScale
			x0[5], y0[5] = int(cx-hw)/boxScale, int(cy+hh)/boxScale
			x0[6], y0[6] = int(cx-qw)/boxScale, int(cy+qh)/boxScale
			x0[7], y0[7] = int(cx+hw)/boxScale, int(cy+hh)/boxScale
			x0[8], y0[8] = int(cx+qw)/boxScale, int(cy+qh)/boxScale

			attached := false
			for i := 0; i < 9; i++ {
				sx, sy := x0[i], y0[i]
				if sx < 0 || sx >= bw || sy < 0 || sy >= bh {
					continue
				}
				cid := int(chainIDMap[sy*bw+sx])
				if cid >= 0 {
					chains[cid] = append(chains[cid], bid)
					b.direction = boxes[chains[cid][0]].direction
					successCount++
					dirty = true
					attached = true
					break
				}
			}
			if attached {
				continue
			}

			// Right scan
			xLimR := cx + b.w*1.5
			yStart := int(cy - hh)
			yLim := cy + hh
		scanR:
			for xi := int(cx + hw); float32(xi) < xLimR; xi += boxScale {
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
					if lineBlocker[idx] {
						break scanR
					}
					cid := int(chainIDMap[idx])
					if cid >= 0 && math.Abs(boxes[chains[cid][0]].direction) < math.Pi/4 {
						chains[cid] = append(chains[cid], bid)
						b.direction = boxes[chains[cid][0]].direction
						successCount++
						dirty = true
						attached = true
						break scanR
					}
				}
			}
			if attached {
				continue
			}

			// Left scan
			xLimL := cx - b.w*1.5
		scanL:
			for xi := int(cx - hw); float32(xi) > xLimL; xi -= boxScale {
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
					if lineBlocker[idx] {
						break scanL
					}
					cid := int(chainIDMap[idx])
					if cid >= 0 && math.Abs(boxes[chains[cid][0]].direction) < math.Pi/4 {
						chains[cid] = append(chains[cid], bid)
						b.direction = boxes[chains[cid][0]].direction
						successCount++
						dirty = true
						attached = true
						break scanL
					}
				}
			}
			if attached {
				continue
			}

			// Down scan
			yLimD := cy + b.h*1.5
			xStart := int(cx - hw)
			xLim := cx + hw
		scanD:
			for yi := int(cy + hh); float32(yi) < yLimD; yi += boxScale {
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
					if lineBlocker[idx] {
						break scanD
					}
					cid := int(chainIDMap[idx])
					if cid >= 0 && math.Abs(boxes[chains[cid][0]].direction) > math.Pi/4 {
						chains[cid] = append(chains[cid], bid)
						b.direction = boxes[chains[cid][0]].direction
						successCount++
						dirty = true
						attached = true
						break scanD
					}
				}
			}
			if attached {
				continue
			}

			// Up scan
			yLimU := cy - b.h*1.5
		scanU:
			for yi := int(cy - hh); float32(yi) > yLimU; yi -= boxScale {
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
					if lineBlocker[idx] {
						break scanU
					}
					cid := int(chainIDMap[idx])
					if cid >= 0 && math.Abs(boxes[chains[cid][0]].direction) > math.Pi/4 {
						chains[cid] = append(chains[cid], bid)
						b.direction = boxes[chains[cid][0]].direction
						successCount++
						dirty = true
						break scanU
					}
				}
			}
		}

		if successCount == 0 {
			break
		}
	}
	return unbindCount != countUnbind(boxes, *lineBoxChain)
}

func (d *detector) chainSpace(boxes []charbox, lineBoxChain *[][]int, lineBlocker []bool, sepImage []float32, idImage []int32) {
	d.logf("chain_space\n")
	fixChainInfo(boxes, lineBoxChain)
	chains := *lineBoxChain
	nBoxes := len(boxes)
	bw, bh := d.width, d.height
	sepTh2 := d.params.SepValueTh2

	if len(d.boundFlg) < nBoxes {
		d.boundFlg = make([]bool, nBoxes)
	}
	if len(d.unbinedFlg) < nBoxes {
		d.unbinedFlg = make([]bool, nBoxes)
	}
	bound := d.boundFlg[:nBoxes]
	isUnbined := d.unbinedFlg[:nBoxes]
	clear(bound)
	clear(isUnbined)
	for _, ch := range chains {
		for _, boxid := range ch {
			bound[boxid] = true
		}
	}

	for i := 0; i < nBoxes; i++ {
		if bound[i] {
			continue
		}
		if (boxes[i].subtype & (2 + 4)) == (2 + 4) {
			continue
		}
		if (boxes[i].subtype & 8) == 8 {
			chains = append(chains, []int{i})
			continue
		}
		isUnbined[i] = true
	}

	chainIDMap := d.createChainIDMap(boxes, chains, lineBlocker, 1.0, 0)
	chainCont := make([]int, len(chains))
	for i := range chainCont {
		chainCont[i] = -1
	}

	for chainid := range chains {
		ch := chains[chainid]
		if len(ch) == 0 {
			continue
		}
		firstID := ch[0]
		if (boxes[firstID].subtype & 8) != 8 {
			continue
		}
		dir := float32(boxes[firstID].direction)
		var aveDist float32
		if len(ch) > 1 {
			if math.Abs(float64(dir)) < math.Pi/4 {
				for i := 0; i < len(ch)-1; i++ {
					aveDist += boxes[ch[i+1]].cx - boxes[ch[i]].cx
				}
			} else {
				for i := 0; i < len(ch)-1; i++ {
					aveDist += boxes[ch[i+1]].cy - boxes[ch[i]].cy
				}
			}
			aveDist /= float32(len(ch) - 1)
		} else {
			if math.Abs(float64(dir)) < math.Pi/4 {
				aveDist = boxes[firstID].w
			} else {
				aveDist = boxes[firstID].h
			}
		}

		if math.Abs(float64(dir)) < math.Pi/4 {
			y0 := int(boxes[firstID].cy)
			h := int(boxes[firstID].h)
			xStart := boxes[firstID].cx - boxes[firstID].w/2
			xLim := xStart - aveDist*3
		find1:
			for x := int(xStart); float32(x) > xLim; x -= boxScale {
				ix := x / boxScale
				if ix < 0 || ix >= bw {
					continue
				}
				for y := y0 - h/2; y < y0+h/2; y += boxScale {
					iy := y / boxScale
					if iy < 0 || iy >= bh {
						continue
					}
					idx := iy*bw + ix
					if sepImage[idx] > sepTh2 {
						break find1
					}
					otherCID := int(chainIDMap[idx])
					if otherCID < 0 || otherCID == chainid {
						otherBID := int(idImage[idx])
						if otherBID < 0 {
							continue
						}
						if isUnbined[otherBID] {
							chains[chainid] = append(chains[chainid], otherBID)
							isUnbined[otherBID] = false
							boxes[otherBID].direction = float64(dir)
							break find1
						}
						continue
					}
					if chainCont[chainid] < 0 {
						chainCont[chainid] = otherCID
						break find1
					}
				}
			}
		} else {
			x0 := int(boxes[firstID].cx)
			w := int(boxes[firstID].w)
			yStart := boxes[firstID].cy - boxes[firstID].h/2
			yLim := yStart - aveDist*2
		find2:
			for y := int(yStart); float32(y) > yLim; y -= boxScale {
				iy := y / boxScale
				if iy < 0 || iy >= bh {
					continue
				}
				row := iy * bw
				for x := x0 - w/2; x < x0+w/2; x += boxScale {
					ix := x / boxScale
					if ix < 0 || ix >= bw {
						continue
					}
					idx := row + ix
					if sepImage[idx] > sepTh2 {
						break find2
					}
					otherCID := int(chainIDMap[idx])
					if otherCID < 0 || otherCID == chainid {
						otherBID := int(idImage[idx])
						if otherBID < 0 {
							continue
						}
						if isUnbined[otherBID] {
							chains[chainid] = append(chains[chainid], otherBID)
							isUnbined[otherBID] = false
							boxes[otherBID].direction = float64(dir)
							break find2
						}
						continue
					}
					if chainCont[chainid] < 0 {
						chainCont[chainid] = otherCID
						break find2
					}
				}
			}
		}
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
		if chainCont[chainid] < 0 {
			continue
		}
		root := chainCont[chainid]
		chains[root] = append(chains[root], chains[chainid]...)
		chains[chainid] = nil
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
