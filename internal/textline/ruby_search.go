package textline

import (
	"math"
	"slices"
)

func (d *detector) searchRuby(boxes []charbox, lineBoxChain *[][]int, lineBlocker []bool, idImage []int32) {
	d.logf("search_ruby\n")
	chains := *lineBoxChain
	bw, bh := d.width, d.height
	chainMap := d.createChainIDMap(boxes, chains, lineBlocker, 1.0, 0)
	d.ensureMemberMark(len(boxes))

	for chainid := range chains {
		if len(chains[chainid]) < 2 {
			continue
		}
		sortChain(chains[chainid], boxes)
		x, y, direction, w, h := d.makeTrackLine(boxes, chains, lineBlocker, chainid, 1)

		var rubyBoxID []int
		gen := d.nextMemberGen()
		if math.Abs(float64(direction)) < math.Pi/4 {
			// Horizontal
			kLimit := h * 1.25 / float64(boxScale)
			for i := range x {
				xi := x[i] / boxScale
				yi := y[i] / boxScale
				if xi < 0 || yi < 0 || xi >= bw || yi >= bh {
					continue
				}
				for k := 1; float64(k) < kLimit; k++ {
					yp := yi - k
					if yp < 0 || yp >= bh {
						continue
					}
					idx := yp*bw + xi
					if lineBlocker[idx] {
						break
					}
					otherChain := int(chainMap[idx])
					if otherChain >= 0 && otherChain != chainid {
						break
					}
					otherID := int(idImage[idx])
					if otherID < 0 {
						continue
					}
					if (boxes[otherID].subtype & (2 + 4)) != (2 + 4) {
						continue
					}
					if d.memberMark[otherID] == gen {
						continue
					}
					if boxes[otherID].idx >= 0 {
						continue
					}
					d.memberMark[otherID] = gen
					rubyBoxID = append(rubyBoxID, otherID)
				}
			}
		} else {
			// Vertical
			kLimit := w * 1.25 / float64(boxScale)
			for i := range x {
				xi := x[i] / boxScale
				yi := y[i] / boxScale
				if xi < 0 || yi < 0 || xi >= bw || yi >= bh {
					continue
				}
				row := yi * bw
				for k := 1; float64(k) < kLimit; k++ {
					xp := xi + k
					if xp < 0 || xp >= bw {
						continue
					}
					idx := row + xp
					if lineBlocker[idx] {
						break
					}
					otherChain := int(chainMap[idx])
					if otherChain >= 0 && otherChain != chainid {
						break
					}
					otherID := int(idImage[idx])
					if otherID < 0 {
						continue
					}
					if (boxes[otherID].subtype & (2 + 4)) != (2 + 4) {
						continue
					}
					if d.memberMark[otherID] == gen {
						continue
					}
					if boxes[otherID].idx >= 0 {
						continue
					}
					d.memberMark[otherID] = gen
					rubyBoxID = append(rubyBoxID, otherID)
				}
			}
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

	fixChainInfo(boxes, lineBoxChain)
	chains = *lineBoxChain

	for chainid := range chains {
		if len(chains[chainid]) == 0 {
			continue
		}
		sortChain(chains[chainid], boxes)

		var baseID, rubyID []int
		for _, boxid := range chains[chainid] {
			if (boxes[boxid].subtype & (2 + 4)) == (2 + 4) {
				rubyID = append(rubyID, boxid)
			} else {
				baseID = append(baseID, boxid)
			}
		}

		if len(rubyID) == 0 {
			subidx := int32(0)
			for _, boxid := range chains[chainid] {
				boxes[boxid].subtype &^= (2 + 4)
				boxes[boxid].idx = int32(chainid)
				boxes[boxid].subidx = subidx
				subidx++
			}
			continue
		}

		var rubybaseBlock [][]int
		var tmp []int
		for _, boxid := range baseID {
			if (boxes[boxid].subtype & (2 + 4)) == 2 {
				tmp = append(tmp, boxid)
			} else if len(tmp) > 0 {
				rubybaseBlock = append(rubybaseBlock, tmp)
				tmp = nil
			}
		}
		if len(tmp) > 0 {
			rubybaseBlock = append(rubybaseBlock, tmp)
		}

		var fixlist []int
		horizontal := math.Abs(boxes[chains[chainid][0]].direction) < math.Pi/4
		if horizontal {
			var w1, w2 float64
			for _, id := range baseID {
				if float64(boxes[id].w) > w1 {
					w1 = float64(boxes[id].w)
				}
			}
			for _, id := range rubyID {
				if float64(boxes[id].w) > w2 {
					w2 = float64(boxes[id].w)
				}
			}

			type span struct{ lo, hi float32 }
			spans := make([]span, len(rubybaseBlock))
			for j, rb := range rubybaseBlock {
				spans[j] = span{
					lo: float32(float64(boxes[rb[0]].cx) - w1),
					hi: float32(float64(boxes[rb[len(rb)-1]].cx) + w1),
				}
			}

			rubyToBase := make([]int, len(rubyID))
			negCnt, posCnt := 0, 0
			for i, boxid := range rubyID {
				rubyToBase[i] = -1
				cx := boxes[boxid].cx
				for j, sp := range spans {
					if sp.lo < cx && cx < sp.hi {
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
				inf := float32(math.Inf(1))
				lim := w2 * 2
				for i := range rubyID {
					if rubyToBase[i] >= 0 {
						continue
					}
					dx1, dx2 := inf, inf
					if i > 0 {
						dx1 = boxes[rubyID[i]].cx - boxes[rubyID[i-1]].cx
					}
					if i < len(rubyID)-1 {
						dx2 = boxes[rubyID[i+1]].cx - boxes[rubyID[i]].cx
					}
					c1 := float64(dx1) <= lim
					c2 := float64(dx2) <= lim
					if c1 && c2 {
						if rubyToBase[i-1] < 0 && rubyToBase[i+1] < 0 {
							for k := i - 1; k > 0; k-- {
								if float64(boxes[rubyID[k]].cx-boxes[rubyID[k-1]].cx) <= lim {
									if rubyToBase[k-1] < 0 {
										continue
									}
									rubyToBase[i] = rubyToBase[k-1]
									break
								}
								break
							}
							if rubyToBase[i] < 0 {
								for k := i + 1; k < len(rubyID)-1; k++ {
									if float64(boxes[rubyID[k+1]].cx-boxes[rubyID[k]].cx) <= lim {
										if rubyToBase[k+1] < 0 {
											continue
										}
										rubyToBase[i] = rubyToBase[k+1]
										break
									}
									break
								}
							}
							continue
						}
						if rubyToBase[i-1] >= 0 && rubyToBase[i+1] >= 0 {
							if rubyToBase[i-1] != rubyToBase[i+1] {
								if dx1 < dx2 {
									rubyToBase[i] = rubyToBase[i-1]
								} else {
									rubyToBase[i] = rubyToBase[i+1]
								}
							} else {
								rubyToBase[i] = rubyToBase[i-1]
							}
							continue
						}
						if rubyToBase[i-1] >= 0 {
							rubyToBase[i] = rubyToBase[i-1]
							continue
						}
						if rubyToBase[i+1] >= 0 {
							rubyToBase[i] = rubyToBase[i+1]
							continue
						}
					}
					if !c1 && !c2 {
						continue
					}
					if c1 {
						if rubyToBase[i-1] >= 0 {
							rubyToBase[i] = rubyToBase[i-1]
							continue
						}
						for k := i - 1; k > 0; k-- {
							if float64(boxes[rubyID[k]].cx-boxes[rubyID[k-1]].cx) <= lim {
								if rubyToBase[k-1] < 0 {
									continue
								}
								rubyToBase[i] = rubyToBase[k-1]
								break
							}
							break
						}
						continue
					}
					if rubyToBase[i+1] >= 0 {
						rubyToBase[i] = rubyToBase[i+1]
						continue
					}
					for k := i + 1; k < len(rubyID)-1; k++ {
						if float64(boxes[rubyID[k+1]].cx-boxes[rubyID[k]].cx) <= lim {
							if rubyToBase[k+1] < 0 {
								continue
							}
							rubyToBase[i] = rubyToBase[k+1]
							break
						}
						break
					}
				}
			}

			baselast := make([]int, len(rubybaseBlock))
			for i, rb := range rubybaseBlock {
				baselast[i] = rb[len(rb)-1]
			}
			for _, boxid := range baseID {
				fixlist = append(fixlist, boxid)
				idx := slices.Index(baselast, boxid)
				if idx < 0 {
					continue
				}
				for i := range rubyID {
					if rubyToBase[i] == idx {
						fixlist = append(fixlist, rubyID[i])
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
					ridx := rubyID[i]
					boxes[ridx].subtype &^= (2 + 4)
					boxes[ridx].subtype |= 32
					rx := int(boxes[ridx].cx)
					pos := len(fixlist)
					for k, j := range fixlist {
						if float32(rx) < boxes[j].cx-boxes[j].w/2 {
							pos = k
							break
						}
					}
					fixlist = slices.Insert(fixlist, pos, ridx)
				}
			}
		} else {
			// Vertical
			var h1, h2 float64
			for _, id := range baseID {
				if float64(boxes[id].h) > h1 {
					h1 = float64(boxes[id].h)
				}
			}
			for _, id := range rubyID {
				if float64(boxes[id].h) > h2 {
					h2 = float64(boxes[id].h)
				}
			}

			type span struct{ lo, hi float32 }
			spans := make([]span, len(rubybaseBlock))
			for j, rb := range rubybaseBlock {
				spans[j] = span{
					lo: float32(float64(boxes[rb[0]].cy) - h1),
					hi: float32(float64(boxes[rb[len(rb)-1]].cy) + h1),
				}
			}

			rubyToBase := make([]int, len(rubyID))
			negCnt, posCnt := 0, 0
			for i, boxid := range rubyID {
				rubyToBase[i] = -1
				cy := boxes[boxid].cy
				for j, sp := range spans {
					if sp.lo < cy && cy < sp.hi {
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
				inf := float32(math.Inf(1))
				lim := h2 * 2
				for i := range rubyID {
					if rubyToBase[i] >= 0 {
						continue
					}
					dy1, dy2 := inf, inf
					if i > 0 {
						dy1 = boxes[rubyID[i]].cy - boxes[rubyID[i-1]].cy
					}
					if i < len(rubyID)-1 {
						dy2 = boxes[rubyID[i+1]].cy - boxes[rubyID[i]].cy
					}
					c1 := float64(dy1) <= lim
					c2 := float64(dy2) <= lim
					if c1 && c2 {
						if rubyToBase[i-1] < 0 && rubyToBase[i+1] < 0 {
							for k := i - 1; k > 0; k-- {
								if float64(boxes[rubyID[k]].cy-boxes[rubyID[k-1]].cy) <= lim {
									if rubyToBase[k-1] < 0 {
										continue
									}
									rubyToBase[i] = rubyToBase[k-1]
									break
								}
								break
							}
							if rubyToBase[i] < 0 {
								for k := i + 1; k < len(rubyID)-1; k++ {
									if float64(boxes[rubyID[k+1]].cy-boxes[rubyID[k]].cy) <= lim {
										if rubyToBase[k+1] < 0 {
											continue
										}
										rubyToBase[i] = rubyToBase[k+1]
										break
									}
									break
								}
							}
							continue
						}
						if rubyToBase[i-1] >= 0 && rubyToBase[i+1] >= 0 {
							if rubyToBase[i-1] != rubyToBase[i+1] {
								if dy1 < dy2 {
									rubyToBase[i] = rubyToBase[i-1]
								} else {
									rubyToBase[i] = rubyToBase[i+1]
								}
							} else {
								rubyToBase[i] = rubyToBase[i-1]
							}
							continue
						}
						if rubyToBase[i-1] >= 0 {
							rubyToBase[i] = rubyToBase[i-1]
							continue
						}
						if rubyToBase[i+1] >= 0 {
							rubyToBase[i] = rubyToBase[i+1]
							continue
						}
					}
					if !c1 && !c2 {
						continue
					}
					if c1 {
						if rubyToBase[i-1] >= 0 {
							rubyToBase[i] = rubyToBase[i-1]
							continue
						}
						for k := i - 1; k > 0; k-- {
							if float64(boxes[rubyID[k]].cy-boxes[rubyID[k-1]].cy) <= lim {
								if rubyToBase[k-1] < 0 {
									continue
								}
								rubyToBase[i] = rubyToBase[k-1]
								break
							}
							break
						}
						continue
					}
					if rubyToBase[i+1] >= 0 {
						rubyToBase[i] = rubyToBase[i+1]
						continue
					}
					for k := i + 1; k < len(rubyID)-1; k++ {
						if float64(boxes[rubyID[k+1]].cy-boxes[rubyID[k]].cy) <= lim {
							if rubyToBase[k+1] < 0 {
								continue
							}
							rubyToBase[i] = rubyToBase[k+1]
							break
						}
						break
					}
				}
			}

			baselast := make([]int, len(rubybaseBlock))
			for i, rb := range rubybaseBlock {
				baselast[i] = rb[len(rb)-1]
			}
			for _, boxid := range baseID {
				fixlist = append(fixlist, boxid)
				idx := slices.Index(baselast, boxid)
				if idx < 0 {
					continue
				}
				for i := range rubyID {
					if rubyToBase[i] == idx {
						fixlist = append(fixlist, rubyID[i])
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
					ridx := rubyID[i]
					boxes[ridx].subtype &^= (2 + 4)
					boxes[ridx].subtype |= 32
					// Preserve C++ quirk: vertical branch uses boxes[ridx].cx (ruby_search.cpp:614).
					x := int(boxes[ridx].cx)
					pos := len(fixlist)
					for k, j := range fixlist {
						if float32(x) < boxes[j].cy-boxes[j].h/2 {
							pos = k
							break
						}
					}
					fixlist = slices.Insert(fixlist, pos, ridx)
				}
			}
		}

		subidx := int32(0)
		for _, boxid := range fixlist {
			if horizontal {
				boxes[boxid].subtype &^= 1
			} else {
				boxes[boxid].subtype |= 1
			}
			boxes[boxid].idx = int32(chainid)
			boxes[boxid].subidx = subidx
			subidx++
		}
	}

	for i := range boxes {
		if boxes[i].idx < 0 {
			boxes[i].subtype &^= (2 + 4)
		}
	}
}
