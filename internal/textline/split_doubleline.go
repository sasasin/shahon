package textline

import (
	"math"
	"slices"
)

func (d *detector) splitDoubleLine1(boxes []charbox, lineBoxChain *[][]int) {
	d.logf("split_doubleline1\n")
	fixChainInfo(boxes, lineBoxChain)
	d.ensureMemberMark(len(boxes))
	chains := *lineBoxChain
	for ci := 0; ci < len(chains); ci++ {
		chain := chains[ci]
		if len(chain) < 3 {
			continue
		}
		frontID := chain[0]
		dir := float32(boxes[frontID].direction)
		frontHori := math.Abs(float64(dir)) < math.Pi/4

		var splited []int
		for _, boxid := range chain {
			boxHori := math.Abs(float64(float32(boxes[boxid].direction))) < math.Pi/4
			if frontHori {
				if !boxHori {
					splited = append(splited, boxid)
				}
			} else {
				if boxHori {
					splited = append(splited, boxid)
				}
			}
		}
		if len(splited) == len(chain) {
			continue
		}
		if len(splited) > 0 {
			gen := d.nextMemberGen()
			for _, id := range splited {
				d.memberMark[id] = gen
			}
			dst := 0
			for _, id := range chain {
				if d.memberMark[id] != gen {
					chain[dst] = id
					dst++
				}
			}
			chains[ci] = chain[:dst]
		}
		if len(splited) >= 2 {
			sortChain(splited, boxes)
			chains = slices.Insert(chains, ci, splited)
		}
	}
	*lineBoxChain = chains
}

func (d *detector) splitDoubleLine2(boxes []charbox, lineBoxChain *[][]int) {
	d.logf("split_doubleline2\n")
	fixChainInfo(boxes, lineBoxChain)
	d.ensureMemberMark(len(boxes))
	chains := *lineBoxChain
	for ci := 0; ci < len(chains); ci++ {
		chain := chains[ci]
		if len(chain) < 3 {
			continue
		}
		frontID := chain[0]
		var maxW, maxH float32
		for _, boxid := range chain {
			if boxes[boxid].w > maxW {
				maxW = boxes[boxid].w
			}
			if boxes[boxid].h > maxH {
				maxH = boxes[boxid].h
			}
		}
		maxDim := maxW
		if maxH > maxDim {
			maxDim = maxH
		}
		limit := 3 * maxDim

		dir := float32(boxes[frontID].direction)
		splitFlag := false
		var splited []int
		if math.Abs(float64(dir)) < math.Pi/4 {
			x1 := boxes[frontID].cx
			for _, boxid := range chain {
				x := boxes[boxid].cx
				if float32(math.Abs(float64(x-x1))) > limit {
					splitFlag = true
				}
				if splitFlag {
					splited = append(splited, boxid)
				}
				x1 = x
			}
		} else {
			y1 := boxes[frontID].cy
			for _, boxid := range chain {
				y := boxes[boxid].cy
				if float32(math.Abs(float64(y-y1))) > limit {
					splitFlag = true
				}
				if splitFlag {
					splited = append(splited, boxid)
				}
				y1 = y
			}
		}
		if len(splited) == len(chain) {
			continue
		}
		if len(splited) > 0 {
			gen := d.nextMemberGen()
			for _, id := range splited {
				d.memberMark[id] = gen
			}
			dst := 0
			for _, id := range chain {
				if d.memberMark[id] != gen {
					chain[dst] = id
					dst++
				}
			}
			chains[ci] = chain[:dst]
		}
		if len(splited) >= 2 {
			sortChain(splited, boxes)
			chains = slices.Insert(chains, ci, splited)
		}
	}
	*lineBoxChain = chains
}

func (d *detector) splitDoubleLine3(boxes []charbox, lineBoxChain *[][]int) {
	d.logf("split_doubleline3\n")
	fixChainInfo(boxes, lineBoxChain)
	chains := *lineBoxChain
	for ci := range chains {
		chain := chains[ci]
		if len(chain) < 3 {
			continue
		}
		hasDL := false
		for _, id := range chain {
			if boxes[id].doubleLine > 0 {
				hasDL = true
				break
			}
		}
		if hasDL {
			continue
		}

		frontID := chain[0]
		dir := float32(boxes[frontID].direction)
		if math.Abs(float64(dir)) < math.Pi/4 {
			// Horizontal
			lastSX := float32(-1)
			lastEX := float32(-1)
			lastIdx := -1
			for _, boxid := range chain {
				if (boxes[boxid].subtype & (2 + 4)) == (2 + 4) {
					continue
				}
				cx := boxes[boxid].cx
				w := boxes[boxid].w
				minx := max(lastSX, cx-w/2)
				maxx := min(lastEX, cx+w/2)
				if lastIdx >= 0 {
					if minx < maxx && float64(maxx-minx) > float64(w)*0.2 {
						if boxes[lastIdx].cy < boxes[boxid].cy {
							if boxes[lastIdx].cy+boxes[lastIdx].h/2*0.75 < boxes[boxid].cy-boxes[boxid].h/2*0.75 {
								boxes[lastIdx].doubleLine = 1
								boxes[boxid].doubleLine = 2
							}
						} else {
							if boxes[boxid].cy+boxes[boxid].h/2*0.75 < boxes[lastIdx].cy-boxes[lastIdx].h/2*0.75 {
								boxes[lastIdx].doubleLine = 2
								boxes[boxid].doubleLine = 1
							}
						}
					}
				}
				lastSX = cx - w/2
				lastEX = cx + w/2
				lastIdx = boxid
			}

			var sumH float64
			var cntH int
			var sumCY1, sumCY2 float64
			var cntCY1, cntCY2 int
			for _, boxid := range chain {
				if boxes[boxid].doubleLine == 1 {
					sumH += float64(boxes[boxid].h)
					cntH++
					sumCY1 += float64(boxes[boxid].cy)
					cntCY1++
				} else if boxes[boxid].doubleLine == 2 {
					sumH += float64(boxes[boxid].h)
					cntH++
					sumCY2 += float64(boxes[boxid].cy)
					cntCY2++
				}
			}
			if cntH > 0 {
				hS := float32(sumH / float64(cntH))
				cy1S := float32(-1)
				if cntCY1 > 0 {
					cy1S = float32(sumCY1 / float64(cntCY1))
				}
				cy2S := float32(-1)
				if cntCY2 > 0 {
					cy2S = float32(sumCY2 / float64(cntCY2))
				}
				splitCount := 0
				for _, boxid := range chain {
					if (boxes[boxid].subtype & (2 + 4)) == (2 + 4) {
						continue
					}
					if boxes[boxid].doubleLine > 0 {
						splitCount++
					}
					if splitCount > 1 && boxes[boxid].doubleLine == 0 {
						if float32(math.Abs(float64(boxes[boxid].cy-cy1S))) < hS/5 {
							boxes[boxid].doubleLine = 1
						} else if float32(math.Abs(float64(boxes[boxid].cy-cy2S))) < hS/5 {
							boxes[boxid].doubleLine = 2
						} else {
							splitCount = 0
						}
					}
				}
			}
		} else {
			// Vertical
			lastSY := float32(-1)
			lastEY := float32(-1)
			lastIdx := -1
			for _, boxid := range chain {
				if (boxes[boxid].subtype & (2 + 4)) == (2 + 4) {
					continue
				}
				cy := boxes[boxid].cy
				h := boxes[boxid].h
				miny := max(lastSY, cy-h/2)
				maxy := min(lastEY, cy+h/2)
				if lastIdx >= 0 {
					if miny < maxy && float64(maxy-miny) > float64(h)*0.2 {
						if boxes[lastIdx].cx > boxes[boxid].cx {
							if boxes[boxid].cx+boxes[boxid].w/2*0.75 < boxes[lastIdx].cx-boxes[lastIdx].w/2*0.75 {
								boxes[lastIdx].doubleLine = 1
								boxes[boxid].doubleLine = 2
							}
						} else {
							if boxes[lastIdx].cx+boxes[lastIdx].w/2*0.75 < boxes[boxid].cx-boxes[boxid].w/2*0.75 {
								boxes[lastIdx].doubleLine = 2
								boxes[boxid].doubleLine = 1
							}
						}
					}
				}
				lastSY = cy - h/2
				lastEY = cy + h/2
				lastIdx = boxid
			}

			var sumW, sumS float64
			var cntW int
			var sumCX1, sumCX2 float64
			var cntCX1, cntCX2 int
			for _, boxid := range chain {
				if boxes[boxid].doubleLine == 1 {
					sumW += float64(boxes[boxid].w)
					sumS += float64(max(boxes[boxid].h, boxes[boxid].w))
					cntW++
					sumCX1 += float64(boxes[boxid].cx)
					cntCX1++
				} else if boxes[boxid].doubleLine == 2 {
					sumW += float64(boxes[boxid].w)
					sumS += float64(max(boxes[boxid].h, boxes[boxid].w))
					cntW++
					sumCX2 += float64(boxes[boxid].cx)
					cntCX2++
				}
			}
			if cntW > 0 {
				wS := float32(sumW / float64(cntW))
				sS := float32(sumS / float64(cntW))
				cx1S := float32(-1)
				if cntCX1 > 0 {
					cx1S = float32(sumCX1 / float64(cntCX1))
				}
				cx2S := float32(-1)
				if cntCX2 > 0 {
					cx2S = float32(sumCX2 / float64(cntCX2))
				}
				splitCount := 0
				for _, boxid := range chain {
					if (boxes[boxid].subtype & (2 + 4)) == (2 + 4) {
						continue
					}
					if boxes[boxid].doubleLine > 0 {
						splitCount++
					} else if splitCount > 2 {
						if float64(max(boxes[boxid].h, boxes[boxid].w)) > float64(sS)*1.5 {
							splitCount = 0
							continue
						}
						if boxes[boxid].cx-boxes[boxid].w/2*0.75 > cx2S+wS/2*0.75 {
							boxes[boxid].doubleLine = 1
						} else if boxes[boxid].cx+boxes[boxid].w/2*0.75 < cx1S-wS/2*0.75 {
							boxes[boxid].doubleLine = 2
						} else {
							splitCount = 0
						}
					}
				}
			}
		}
	}
}
