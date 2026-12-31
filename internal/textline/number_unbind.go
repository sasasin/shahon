package textline

import (
	"math"
	"slices"
)

func (d *detector) numberUnbind(boxes []charbox, lineBlocker []bool, nextID int) int {
	const allowMainDiff = 1.0
	const allowSubDiff = 10.0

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

	bw, bh := d.width, d.height
	if len(unbindBoxes) > 1 {
		// Horizontal candidate chains
		var horiLineBoxID [][]int
		sortedCY := slices.Clone(unbindBoxes)
		slices.SortFunc(sortedCY, func(a, b int) int {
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

		var aggIdx [][]int
		for i := 0; i < len(sortedCY)-1; i++ {
			id1, id2 := sortedCY[i], sortedCY[i+1]
			diffCY := boxes[id2].cy - boxes[id1].cy
			s1 := max(boxes[id1].w, boxes[id1].h)
			s2 := max(boxes[id2].w, boxes[id2].h)
			s := max(s1, s2)
			if float64(diffCY) < float64(s)*allowMainDiff {
				chainIdx := -1
				for j := range aggIdx {
					if slices.Contains(aggIdx[j], id1) {
						chainIdx = j
						break
					}
				}
				if chainIdx < 0 {
					aggIdx = append(aggIdx, []int{id1, id2})
				} else {
					aggIdx[chainIdx] = append(aggIdx[chainIdx], id2)
				}
			}
		}

		for _, chain := range aggIdx {
			sortedCX := slices.Clone(chain)
			slices.SortFunc(sortedCX, func(a, b int) int {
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
			for i := 0; i < len(sortedCX)-1; i++ {
				id1, id2 := sortedCX[i], sortedCX[i+1]
				b1, b2 := &boxes[id1], &boxes[id2]
				diffCX := b2.cx - b1.cx
				diffCY := b2.cy - b1.cy
				s := max(b1.w, b1.h)
				if math.Abs(float64(diffCY)) > float64(s)*allowMainDiff {
					continue
				}
				if float64(diffCX) > float64(s)*allowSubDiff {
					continue
				}

				x1 := b1.cx + b1.w/2
				x2 := b2.cx - b2.w/2
				y1 := b1.cy
				y2 := b2.cy
				blocked := false
				if math.Abs(float64(x1-x2)) > 0 {
					a := (y2 - y1) / (x2 - x1)
					for x := int(x1); float32(x) < x2; x += boxScale {
						y := a*(float32(x)-x1) + y1
						xi := x / boxScale
						yi := int(y) / boxScale
						if xi < 0 || xi >= bw || yi < 0 || yi >= bh {
							continue
						}
						if lineBlocker[yi*bw+xi] {
							blocked = true
							break
						}
					}
				}
				if blocked {
					continue
				}

				minY := min(b1.cy-b1.h/2, b2.cy-b2.h/2)
				maxY := max(b1.cy+b1.h/2, b2.cy+b2.h/2)
				for k := range boxes {
					bk := &boxes[k]
					if bk.idx < 0 {
						continue
					}
					if b1.cx < bk.cx && bk.cx < b2.cx && minY < bk.cy && bk.cy < maxY {
						blocked = true
						break
					}
				}
				if blocked {
					continue
				}

				chainIdx := -1
				for j := range horiLineBoxID {
					if slices.Contains(horiLineBoxID[j], id1) {
						chainIdx = j
						break
					}
				}
				if chainIdx < 0 {
					horiLineBoxID = append(horiLineBoxID, []int{id1, id2})
				} else {
					horiLineBoxID[chainIdx] = append(horiLineBoxID[chainIdx], id2)
				}
			}
		}

		// Vertical candidate chains
		var vertLineBoxID [][]int
		sortedCX := slices.Clone(unbindBoxes)
		slices.SortFunc(sortedCX, func(a, b int) int {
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

		aggIdx = aggIdx[:0]
		for i := 0; i < len(sortedCX)-1; i++ {
			id1, id2 := sortedCX[i], sortedCX[i+1]
			diffCX := boxes[id2].cx - boxes[id1].cx
			s1 := max(boxes[id1].w, boxes[id1].h)
			s2 := max(boxes[id2].w, boxes[id2].h)
			s := max(s1, s2)
			if float64(diffCX) < float64(s)*allowMainDiff {
				chainIdx := -1
				for j := range aggIdx {
					if slices.Contains(aggIdx[j], id1) {
						chainIdx = j
						break
					}
				}
				if chainIdx < 0 {
					aggIdx = append(aggIdx, []int{id1, id2})
				} else {
					aggIdx[chainIdx] = append(aggIdx[chainIdx], id2)
				}
			}
		}

		for _, chain := range aggIdx {
			sortedCY2 := slices.Clone(chain)
			slices.SortFunc(sortedCY2, func(a, b int) int {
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
			for i := 0; i < len(sortedCY2)-1; i++ {
				id1, id2 := sortedCY2[i], sortedCY2[i+1]
				b1, b2 := &boxes[id1], &boxes[id2]
				diffCX := b2.cx - b1.cx
				diffCY := b2.cy - b1.cy
				s := max(b1.w, b1.h)
				if math.Abs(float64(diffCX)) > float64(s)*allowMainDiff {
					continue
				}
				if float64(diffCY) > float64(s)*allowSubDiff {
					continue
				}

				x1 := b1.cx
				x2 := b2.cx
				y1 := b1.cy + b1.h/2
				y2 := b2.cy - b2.h/2
				blocked := false
				if math.Abs(float64(y1-y2)) > 0 {
					a := (x2 - x1) / (y2 - y1)
					// Preserve C++ quirk: loop bound compares y < x2 (number_unbind.cpp:213).
					for y := int(y1); float32(y) < x2; y += boxScale {
						x := a*(float32(y)-y1) + x1
						xi := int(x) / boxScale
						yi := y / boxScale
						if xi < 0 || xi >= bw || yi < 0 || yi >= bh {
							continue
						}
						if lineBlocker[yi*bw+xi] {
							blocked = true
							break
						}
					}
				}
				if blocked {
					continue
				}

				minX := min(b1.cx-b1.w/2, b2.cx-b2.w/2)
				maxX := max(b1.cx+b1.w/2, b2.cx+b2.w/2)
				for k := range boxes {
					bk := &boxes[k]
					if bk.idx < 0 {
						continue
					}
					if b1.cy < bk.cy && bk.cy < b2.cy && minX < bk.cx && bk.cx < maxX {
						blocked = true
						break
					}
				}
				if blocked {
					continue
				}

				chainIdx := -1
				for j := range vertLineBoxID {
					if slices.Contains(vertLineBoxID[j], id1) {
						chainIdx = j
						break
					}
				}
				if chainIdx < 0 {
					vertLineBoxID = append(vertLineBoxID, []int{id1, id2})
				} else {
					vertLineBoxID[chainIdx] = append(vertLineBoxID[chainIdx], id2)
				}
			}
		}

		// Resolve horizontal/vertical overlap by keeping the longer chain.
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
		ih, iv := 0, 0
		for ih < len(flatH) && iv < len(flatV) {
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
			hi := -1
			for i := range horiLineBoxID {
				if slices.Contains(horiLineBoxID[i], dupID) {
					hi = i
					break
				}
			}
			if hi < 0 {
				continue
			}
			vi := -1
			for i := range vertLineBoxID {
				if slices.Contains(vertLineBoxID[i], dupID) {
					vi = i
					break
				}
			}
			if vi < 0 {
				continue
			}
			if len(horiLineBoxID[hi]) >= len(vertLineBoxID[vi]) {
				vertLineBoxID = slices.Delete(vertLineBoxID, vi, vi+1)
			} else {
				horiLineBoxID = slices.Delete(horiLineBoxID, hi, hi+1)
			}
		}

		for _, ch := range horiLineBoxID {
			lineIdx := int32(nextID)
			nextID++
			subidx := int32(0)
			for _, boxid := range ch {
				boxes[boxid].idx = lineIdx
				boxes[boxid].subidx = subidx
				boxes[boxid].subtype &^= 1
				boxes[boxid].direction = 0
				subidx++
			}
		}
		for _, ch := range vertLineBoxID {
			lineIdx := int32(nextID)
			nextID++
			subidx := int32(0)
			for _, boxid := range ch {
				boxes[boxid].idx = lineIdx
				boxes[boxid].subidx = subidx
				boxes[boxid].subtype |= 1
				boxes[boxid].direction = math.Pi / 2
				subidx++
			}
		}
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
		if boxes[boxid].idx < 0 {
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
	}
	return nextID
}
