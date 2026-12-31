package textline

import (
	"math"
	"slices"
)

func sortBoxIDsByCYCX(ids []int, boxes []charbox) {
	slices.SortFunc(ids, func(a, b int) int {
		if c := cmpF32(boxes[a].cy, boxes[b].cy); c != 0 {
			return c
		}
		if c := cmpF32(boxes[a].cx, boxes[b].cx); c != 0 {
			return c
		}
		return a - b
	})
}

func sortBoxIDsByCXCY(ids []int, boxes []charbox) {
	slices.SortFunc(ids, func(a, b int) int {
		if c := cmpF32(boxes[a].cx, boxes[b].cx); c != 0 {
			return c
		}
		if c := cmpF32(boxes[a].cy, boxes[b].cy); c != 0 {
			return c
		}
		return a - b
	})
}

func appendToChainList(list [][]int, id1, id2 int) [][]int {
	for j := range list {
		if slices.Contains(list[j], id1) {
			list[j] = append(list[j], id2)
			return list
		}
	}
	return append(list, []int{id1, id2})
}

func aggregateUnbindAxis(sorted []int, boxes []charbox, allowMainDiff float64, hori bool) [][]int {
	var aggIdx [][]int
	for i := 0; i < len(sorted)-1; i++ {
		id1, id2 := sorted[i], sorted[i+1]
		diff := boxes[id2].cx - boxes[id1].cx
		if hori {
			diff = boxes[id2].cy - boxes[id1].cy
		}
		s := max(max(boxes[id1].w, boxes[id1].h), max(boxes[id2].w, boxes[id2].h))
		if float64(diff) < float64(s)*allowMainDiff {
			aggIdx = appendToChainList(aggIdx, id1, id2)
		}
	}
	return aggIdx
}

func (d *detector) pairBlockedHori(b1, b2 *charbox, boxes []charbox, lineBlocker []bool) bool {
	bw, bh := d.width, d.height
	x1, x2, y1, y2 := b1.cx+b1.w/2, b2.cx-b2.w/2, b1.cy, b2.cy
	if math.Abs(float64(x1-x2)) > 0 {
		a := (y2 - y1) / (x2 - x1)
		for x := int(x1); float32(x) < x2; x += boxScale {
			xi, yi := x/boxScale, int(a*(float32(x)-x1)+y1)/boxScale
			if xi >= 0 && xi < bw && yi >= 0 && yi < bh && lineBlocker[yi*bw+xi] {
				return true
			}
		}
	}
	minY, maxY := min(b1.cy-b1.h/2, b2.cy-b2.h/2), max(b1.cy+b1.h/2, b2.cy+b2.h/2)
	for k := range boxes {
		bk := &boxes[k]
		if bk.idx >= 0 && b1.cx < bk.cx && bk.cx < b2.cx && minY < bk.cy && bk.cy < maxY {
			return true
		}
	}
	return false
}

func (d *detector) pairBlockedVert(b1, b2 *charbox, boxes []charbox, lineBlocker []bool) bool {
	bw, bh := d.width, d.height
	x1, x2, y1, y2 := b1.cx, b2.cx, b1.cy+b1.h/2, b2.cy-b2.h/2
	if math.Abs(float64(y1-y2)) > 0 {
		a := (x2 - x1) / (y2 - y1)
		// Preserve C++ quirk: loop bound compares y < x2 (number_unbind.cpp:213).
		for y := int(y1); float32(y) < x2; y += boxScale {
			xi, yi := int(a*(float32(y)-y1)+x1)/boxScale, y/boxScale
			if xi >= 0 && xi < bw && yi >= 0 && yi < bh && lineBlocker[yi*bw+xi] {
				return true
			}
		}
	}
	minX, maxX := min(b1.cx-b1.w/2, b2.cx-b2.w/2), max(b1.cx+b1.w/2, b2.cx+b2.w/2)
	for k := range boxes {
		bk := &boxes[k]
		if bk.idx >= 0 && b1.cy < bk.cy && bk.cy < b2.cy && minX < bk.cx && bk.cx < maxX {
			return true
		}
	}
	return false
}

func (d *detector) unbindPairValid(b1, b2 *charbox, boxes []charbox, lineBlocker []bool, hori bool) bool {
	const allowMainDiff = 1.0
	const allowSubDiff = 10.0
	s := max(b1.w, b1.h)
	if hori {
		if math.Abs(float64(b2.cy-b1.cy)) > float64(s)*allowMainDiff || float64(b2.cx-b1.cx) > float64(s)*allowSubDiff {
			return false
		}
		return !d.pairBlockedHori(b1, b2, boxes, lineBlocker)
	}
	if math.Abs(float64(b2.cx-b1.cx)) > float64(s)*allowMainDiff || float64(b2.cy-b1.cy) > float64(s)*allowSubDiff {
		return false
	}
	return !d.pairBlockedVert(b1, b2, boxes, lineBlocker)
}

func (d *detector) buildUnbindChains(unbindBoxes []int, boxes []charbox, lineBlocker []bool, hori bool) [][]int {
	const allowMainDiff = 1.0
	sorted := slices.Clone(unbindBoxes)
	if hori {
		sortBoxIDsByCYCX(sorted, boxes)
	} else {
		sortBoxIDsByCXCY(sorted, boxes)
	}
	aggIdx := aggregateUnbindAxis(sorted, boxes, allowMainDiff, hori)
	var out [][]int
	for _, chain := range aggIdx {
		inner := slices.Clone(chain)
		if hori {
			sortBoxIDsByCXCY(inner, boxes)
		} else {
			sortBoxIDsByCYCX(inner, boxes)
		}
		for i := 0; i < len(inner)-1; i++ {
			id1, id2 := inner[i], inner[i+1]
			if d.unbindPairValid(&boxes[id1], &boxes[id2], boxes, lineBlocker, hori) {
				out = appendToChainList(out, id1, id2)
			}
		}
	}
	return out
}

func resolveUnbindOverlap(horiLineBoxID, vertLineBoxID [][]int) ([][]int, [][]int) {
	var flatH, flatV []int
	for _, ch := range horiLineBoxID {
		flatH = append(flatH, ch...)
	}
	for _, ch := range vertLineBoxID {
		flatV = append(flatV, ch...)
	}
	slices.Sort(flatH)
	slices.Sort(flatV)
	var dupBox []int
	for ih, iv := 0, 0; ih < len(flatH) && iv < len(flatV); {
		switch {
		case flatH[ih] < flatV[iv]:
			ih++
		case flatH[ih] > flatV[iv]:
			iv++
		default:
			dupBox = append(dupBox, flatH[ih])
			ih++
			iv++
		}
	}
	for _, dupID := range dupBox {
		hi := slices.IndexFunc(horiLineBoxID, func(ch []int) bool { return slices.Contains(ch, dupID) })
		if hi < 0 {
			continue
		}
		vi := slices.IndexFunc(vertLineBoxID, func(ch []int) bool { return slices.Contains(ch, dupID) })
		if vi < 0 {
			continue
		}
		if len(horiLineBoxID[hi]) >= len(vertLineBoxID[vi]) {
			vertLineBoxID = slices.Delete(vertLineBoxID, vi, vi+1)
		} else {
			horiLineBoxID = slices.Delete(horiLineBoxID, hi, hi+1)
		}
	}
	return horiLineBoxID, vertLineBoxID
}

func assignUnbindChains(boxes []charbox, chains [][]int, nextID int, vert bool) int {
	for _, ch := range chains {
		lineIdx := int32(nextID)
		nextID++
		for subidx, boxid := range ch {
			b := &boxes[boxid]
			b.idx = lineIdx
			b.subidx = int32(subidx)
			if vert {
				b.subtype |= 1
				b.direction = math.Pi / 2
			} else {
				b.subtype &^= 1
				b.direction = 0
			}
		}
	}
	return nextID
}

func (d *detector) numberUnbind(boxes []charbox, lineBlocker []bool, nextID int) int {
	var unbindBoxes []int
	for i := range boxes {
		if boxes[i].idx < 0 {
			unbindBoxes = append(unbindBoxes, int(boxes[i].id))
		}
	}
	if len(unbindBoxes) == 0 {
		return nextID
	}
	d.logf("number_unbind %d\n", len(unbindBoxes))
	if len(unbindBoxes) > 1 {
		hori := d.buildUnbindChains(unbindBoxes, boxes, lineBlocker, true)
		vert := d.buildUnbindChains(unbindBoxes, boxes, lineBlocker, false)
		hori, vert = resolveUnbindOverlap(hori, vert)
		nextID = assignUnbindChains(boxes, hori, nextID, false)
		nextID = assignUnbindChains(boxes, vert, nextID, true)
	}
	direction := 0
	for i := range boxes {
		if boxes[i].idx < 0 {
			continue
		}
		if (boxes[i].subtype & 1) == 0 {
			direction++
		} else {
			direction--
		}
	}
	// Preserve C++ quirk: direction < 0 -> horizontal, else -> vertical (number_unbind.cpp:339-349).
	for _, boxid := range unbindBoxes {
		if boxes[boxid].idx >= 0 {
			continue
		}
		boxes[boxid].idx = int32(nextID)
		nextID++
		boxes[boxid].subidx = 0
		if direction < 0 {
			boxes[boxid].subtype &^= 1
			boxes[boxid].direction = 0
		} else {
			boxes[boxid].subtype |= 1
			boxes[boxid].direction = math.Pi / 2
		}
	}
	return nextID
}
