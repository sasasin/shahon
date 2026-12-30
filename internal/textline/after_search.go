package textline

import (
	"math"
	"slices"
)

func fixShortChain(boxes []charbox, lineBoxChain [][]int) {
	for _, ch := range lineBoxChain {
		if len(ch) == 0 || len(ch) >= 3 {
			continue
		}
		id1, id2 := ch[0], ch[len(ch)-1]
		diffX := math.Abs(float64(boxes[id1].cx - boxes[id2].cx))
		diffY := math.Abs(float64(boxes[id1].cy - boxes[id2].cy))
		dir := math.Pi / 2
		if diffX > diffY {
			dir = 0
		}
		for _, boxid := range ch {
			boxes[boxid].direction = dir
		}
	}
}

func registerChainID(boxes []charbox, lineBoxChain [][]int) {
	for chainid, ch := range lineBoxChain {
		cid := int32(chainid)
		for _, boxid := range ch {
			boxes[boxid].idx = cid
			if math.Abs(boxes[boxid].direction) < math.Pi/4 {
				boxes[boxid].subtype &^= 1
			} else {
				boxes[boxid].subtype |= 1
			}
		}
	}
}

func renumberChain(boxes []charbox) int {
	var maxIdx int32 = -1
	for i := range boxes {
		if boxes[i].idx > maxIdx {
			maxIdx = boxes[i].idx
		}
	}
	if maxIdx < 0 {
		return 0
	}
	seen := make([]bool, int(maxIdx)+1)
	var chainRemap []int32
	for i := range boxes {
		idx := boxes[i].idx
		if idx < 0 || seen[idx] {
			continue
		}
		seen[idx] = true
		chainRemap = append(chainRemap, idx)
	}
	slices.Sort(chainRemap)
	inv := make([]int32, int(maxIdx)+1)
	for newID, oldID := range chainRemap {
		inv[oldID] = int32(newID)
	}
	for i := range boxes {
		if boxes[i].idx >= 0 {
			boxes[i].idx = inv[boxes[i].idx]
		}
	}
	return len(chainRemap)
}

func (d *detector) renumberID(idMax int, boxes []charbox) int {
	type lineparam struct {
		d                  int
		cx1, cy1, cx2, cy2 float32
		count              int
		size               float32
		dl1, dl2, dl       int
	}
	d.logf("renumber id\n")
	lineparams := make([]lineparam, idMax)
	seen := make([]bool, idMax)
	var chainRemap []int
	for i := range boxes {
		b := &boxes[i]
		if b.idx < 0 {
			continue
		}
		idx := int(b.idx)
		if !seen[idx] {
			seen[idx] = true
			chainRemap = append(chainRemap, idx)
		}
		if (b.subtype & (2 + 4)) == (2 + 4) {
			continue
		}
		if (b.subtype & 32) == 32 {
			continue
		}
		lp := &lineparams[idx]
		if (b.subtype & 1) == 0 {
			lp.d = 0
			if lp.count == 0 || b.cx < lp.cx1 {
				lp.cx1 = b.cx
				lp.cy1 = b.cy
			}
			if lp.count == 0 || b.cx > lp.cx2 {
				lp.cx2 = b.cx
				lp.cy2 = b.cy
			}
		} else {
			lp.d = 1
			if lp.count == 0 || b.cy < lp.cy1 {
				lp.cx1 = b.cx
				lp.cy1 = b.cy
			}
			if lp.count == 0 || b.cy > lp.cy2 {
				lp.cx2 = b.cx
				lp.cy2 = b.cy
			}
		}
		if b.doubleLine == 1 {
			lp.dl1++
		} else if b.doubleLine == 2 {
			lp.dl2++
		}
		sz := max(b.w, b.h)
		if sz > lp.size {
			lp.size = sz
		}
		lp.count++
	}
	for i := range lineparams {
		lp := &lineparams[i]
		if lp.dl1 > lp.dl2 {
			if lp.dl1 > lp.count/2 {
				lp.dl = 1
			}
		} else if lp.dl2 > lp.count/2 {
			lp.dl = 2
		}
	}

	slices.SortFunc(chainRemap, func(a, b int) int {
		if lineparams[a].d != lineparams[b].d {
			return lineparams[a].d - lineparams[b].d
		}
		return a - b
	})

	it := 0
	for it < len(chainRemap) {
		it2 := it + 1
		dir := lineparams[chainRemap[it]].d
		for it2 < len(chainRemap) && lineparams[chainRemap[it2]].d == dir {
			it2++
		}
		if it2-it > 1 {
			if dir == 0 {
				slices.SortFunc(chainRemap[it:it2], func(a, b int) int {
					if lineparams[a].cy1 < lineparams[b].cy1 {
						return -1
					}
					if lineparams[a].cy1 > lineparams[b].cy1 {
						return 1
					}
					if lineparams[a].cx1 < lineparams[b].cx1 {
						return -1
					}
					if lineparams[a].cx1 > lineparams[b].cx1 {
						return 1
					}
					return a - b
				})
				it3 := it
				for it3 < it2 {
					it4 := it3 + 1
					cy1 := lineparams[chainRemap[it3]].cy1
					cy2 := lineparams[chainRemap[it3]].cy2
					// Preserve C++ quirk: unconditional break checks at most one neighbor (after_search.cpp:192).
					if it4 < it2 {
						lp4 := &lineparams[chainRemap[it4]]
						if min(cy2, lp4.cy2)-max(cy1, lp4.cy1) > 0 {
							it4++
						}
					}
					if it4-it3 > 1 {
						slices.SortFunc(chainRemap[it3:it4], func(a, b int) int {
							if lineparams[a].cx1 < lineparams[b].cx1 {
								return -1
							}
							if lineparams[a].cx1 > lineparams[b].cx1 {
								return 1
							}
							if lineparams[a].cy1 < lineparams[b].cy1 {
								return -1
							}
							if lineparams[a].cy1 > lineparams[b].cy1 {
								return 1
							}
							return a - b
						})
					}
					it3 = it4
				}
			} else {
				slices.SortFunc(chainRemap[it:it2], func(a, b int) int {
					if lineparams[a].cx1 > lineparams[b].cx1 {
						return -1
					}
					if lineparams[a].cx1 < lineparams[b].cx1 {
						return 1
					}
					if lineparams[a].cy1 < lineparams[b].cy1 {
						return -1
					}
					if lineparams[a].cy1 > lineparams[b].cy1 {
						return 1
					}
					return a - b
				})
				it3 := it
				for it3 < it2 {
					it4 := it3 + 1
					cx1 := lineparams[chainRemap[it3]].cx1
					cx2 := lineparams[chainRemap[it3]].cx2
					// Preserve C++ quirk: unconditional break checks at most one neighbor (after_search.cpp:220).
					if it4 < it2 {
						lp4 := &lineparams[chainRemap[it4]]
						if min(cx2, lp4.cx2)-max(cx1, lp4.cx1) > 0 {
							it4++
						}
					}
					if it4-it3 > 1 {
						slices.SortFunc(chainRemap[it3:it4], func(a, b int) int {
							if lineparams[a].cy1 < lineparams[b].cy1 {
								return -1
							}
							if lineparams[a].cy1 > lineparams[b].cy1 {
								return 1
							}
							if lineparams[a].cx1 > lineparams[b].cx1 {
								return -1
							}
							if lineparams[a].cx1 < lineparams[b].cx1 {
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

	inv := make([]int32, idMax)
	for newID, oldID := range chainRemap {
		inv[oldID] = int32(newID)
	}
	for i := range boxes {
		if boxes[i].idx >= 0 {
			boxes[i].idx = inv[boxes[i].idx]
		}
	}
	return len(chainRemap)
}

func (d *detector) filterBox(idMax int, boxes []charbox) {
	if len(boxes) < 20 {
		return
	}
	linecount := make([]int, idMax)
	lineSingle := make([]int, idMax)
	sizes := d.sizesBuf[:0]
	var sumSize float32
	for i := range boxes {
		b := &boxes[i]
		if b.idx < 0 {
			continue
		}
		idx := int(b.idx)
		linecount[idx]++
		lineSingle[idx] = int(b.id)
		sz := max(b.w, b.h)
		sizes = append(sizes, sz)
		sumSize += sz
	}
	d.sizesBuf = sizes
	mean1 := float32(float64(sumSize) / max(1.0, float64(len(sizes))))
	var sumL float32
	cntL := 0
	for _, s := range sizes {
		if s > mean1 {
			sumL += s
			cntL++
		}
	}
	mean2 := float32(float64(sumL) / max(1.0, float64(cntL)))
	distThresh := float32(float64(mean2) * 5.0)
	inf := float32(math.Inf(1))

	for i := 0; i < idMax; i++ {
		if linecount[i] != 1 {
			continue
		}
		idx := lineSingle[i]
		if max(boxes[idx].w, boxes[idx].h) > 25 {
			continue
		}
		cx, cy := boxes[idx].cx, boxes[idx].cy
		minDist := inf
		for j := range boxes {
			b := &boxes[j]
			if b.idx < 0 || int(b.id) == idx {
				continue
			}
			dx := b.cx - cx
			dy := b.cy - cy
			dist := float32(math.Sqrt(float64(dx*dx + dy*dy)))
			if dist < minDist {
				minDist = dist
			}
		}
		if minDist > distThresh {
			boxes[idx].idx = -1
		}
	}
}

func (d *detector) afterSearch(boxes *[]charbox, lineBoxChain *[][]int, lineBlocker []bool, idImage []int32) {
	d.logf("after_search\n")
	bs := *boxes
	fixShortChain(bs, *lineBoxChain)
	registerChainID(bs, *lineBoxChain)
	d.searchRuby(bs, lineBoxChain, lineBlocker, idImage)
	idMax := renumberChain(bs)
	idMax = d.numberUnbind(bs, lineBlocker, idMax)
	d.logf("id max %d\n", idMax)
	d.filterBox(idMax, bs)
	idMax = d.renumberID(idMax, bs)
	d.makeBlock(idMax, boxes, lineBlocker)
	d.logf("after_search done\n")
}
