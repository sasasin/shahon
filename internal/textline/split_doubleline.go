package textline

import (
	"math"
	"slices"
)

func (d *detector) applySplitChain(boxes []charbox, chains [][]int, ci int, splited []int) [][]int {
	chain := chains[ci]
	if len(splited) == len(chain) {
		return chains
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
	return chains
}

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
		frontHori := math.Abs(float64(float32(boxes[chain[0]].direction))) < math.Pi/4
		var splited []int
		for _, boxid := range chain {
			boxHori := math.Abs(float64(float32(boxes[boxid].direction))) < math.Pi/4
			if boxHori != frontHori {
				splited = append(splited, boxid)
			}
		}
		chains = d.applySplitChain(boxes, chains, ci, splited)
	}
	*lineBoxChain = chains
}

func collectGapSplit(chain []int, boxes []charbox, hori bool, limit float32) []int {
	splitFlag := false
	var splited []int
	prev := boxes[chain[0]].cy
	if hori {
		prev = boxes[chain[0]].cx
	}
	for _, boxid := range chain {
		cur := boxes[boxid].cy
		if hori {
			cur = boxes[boxid].cx
		}
		if float32(math.Abs(float64(cur-prev))) > limit {
			splitFlag = true
		}
		if splitFlag {
			splited = append(splited, boxid)
		}
		prev = cur
	}
	return splited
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
		var maxW, maxH float32
		for _, boxid := range chain {
			maxW = max(maxW, boxes[boxid].w)
			maxH = max(maxH, boxes[boxid].h)
		}
		limit := 3 * max(maxW, maxH)
		hori := math.Abs(float64(float32(boxes[chain[0]].direction))) < math.Pi/4
		splited := collectGapSplit(chain, boxes, hori, limit)
		chains = d.applySplitChain(boxes, chains, ci, splited)
	}
	*lineBoxChain = chains
}

func seedDoubleLine3Hori(chain []int, boxes []charbox) {
	lastSX, lastEX, lastIdx := float32(-1), float32(-1), -1
	for _, boxid := range chain {
		if (boxes[boxid].subtype & (2 + 4)) == (2 + 4) {
			continue
		}
		cx, w := boxes[boxid].cx, boxes[boxid].w
		minx, maxx := max(lastSX, cx-w/2), min(lastEX, cx+w/2)
		if lastIdx >= 0 && minx < maxx && float64(maxx-minx) > float64(w)*0.2 {
			if boxes[lastIdx].cy < boxes[boxid].cy {
				if boxes[lastIdx].cy+boxes[lastIdx].h/2*0.75 < boxes[boxid].cy-boxes[boxid].h/2*0.75 {
					boxes[lastIdx].doubleLine, boxes[boxid].doubleLine = 1, 2
				}
			} else if boxes[boxid].cy+boxes[boxid].h/2*0.75 < boxes[lastIdx].cy-boxes[lastIdx].h/2*0.75 {
				boxes[lastIdx].doubleLine, boxes[boxid].doubleLine = 2, 1
			}
		}
		lastSX, lastEX, lastIdx = cx-w/2, cx+w/2, boxid
	}
}

func markDoubleLine3Hori(chain []int, boxes []charbox) {
	seedDoubleLine3Hori(chain, boxes)
	var sumH, sumCY1, sumCY2 float64
	var cntH, cntCY1, cntCY2 int
	for _, boxid := range chain {
		switch boxes[boxid].doubleLine {
		case 1:
			sumH, cntH = sumH+float64(boxes[boxid].h), cntH+1
			sumCY1, cntCY1 = sumCY1+float64(boxes[boxid].cy), cntCY1+1
		case 2:
			sumH, cntH = sumH+float64(boxes[boxid].h), cntH+1
			sumCY2, cntCY2 = sumCY2+float64(boxes[boxid].cy), cntCY2+1
		}
	}
	if cntH == 0 {
		return
	}
	hS := float32(sumH / float64(cntH))
	cy1S, cy2S := float32(-1), float32(-1)
	if cntCY1 > 0 {
		cy1S = float32(sumCY1 / float64(cntCY1))
	}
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
			switch {
			case float32(math.Abs(float64(boxes[boxid].cy-cy1S))) < hS/5:
				boxes[boxid].doubleLine = 1
			case float32(math.Abs(float64(boxes[boxid].cy-cy2S))) < hS/5:
				boxes[boxid].doubleLine = 2
			default:
				splitCount = 0
			}
		}
	}
}

func seedDoubleLine3Vert(chain []int, boxes []charbox) {
	lastSY, lastEY, lastIdx := float32(-1), float32(-1), -1
	for _, boxid := range chain {
		if (boxes[boxid].subtype & (2 + 4)) == (2 + 4) {
			continue
		}
		cy, h := boxes[boxid].cy, boxes[boxid].h
		miny, maxy := max(lastSY, cy-h/2), min(lastEY, cy+h/2)
		if lastIdx >= 0 && miny < maxy && float64(maxy-miny) > float64(h)*0.2 {
			if boxes[lastIdx].cx > boxes[boxid].cx {
				if boxes[boxid].cx+boxes[boxid].w/2*0.75 < boxes[lastIdx].cx-boxes[lastIdx].w/2*0.75 {
					boxes[lastIdx].doubleLine, boxes[boxid].doubleLine = 1, 2
				}
			} else if boxes[lastIdx].cx+boxes[lastIdx].w/2*0.75 < boxes[boxid].cx-boxes[boxid].w/2*0.75 {
				boxes[lastIdx].doubleLine, boxes[boxid].doubleLine = 2, 1
			}
		}
		lastSY, lastEY, lastIdx = cy-h/2, cy+h/2, boxid
	}
}

func markDoubleLine3Vert(chain []int, boxes []charbox) {
	seedDoubleLine3Vert(chain, boxes)
	var sumW, sumS, sumCX1, sumCX2 float64
	var cntW, cntCX1, cntCX2 int
	for _, boxid := range chain {
		switch boxes[boxid].doubleLine {
		case 1:
			sumW, sumS, cntW = sumW+float64(boxes[boxid].w), sumS+float64(max(boxes[boxid].h, boxes[boxid].w)), cntW+1
			sumCX1, cntCX1 = sumCX1+float64(boxes[boxid].cx), cntCX1+1
		case 2:
			sumW, sumS, cntW = sumW+float64(boxes[boxid].w), sumS+float64(max(boxes[boxid].h, boxes[boxid].w)), cntW+1
			sumCX2, cntCX2 = sumCX2+float64(boxes[boxid].cx), cntCX2+1
		}
	}
	if cntW == 0 {
		return
	}
	wS, sS := float32(sumW/float64(cntW)), float32(sumS/float64(cntW))
	cx1S, cx2S := float32(-1), float32(-1)
	if cntCX1 > 0 {
		cx1S = float32(sumCX1 / float64(cntCX1))
	}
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
			switch {
			case boxes[boxid].cx-boxes[boxid].w/2*0.75 > cx2S+wS/2*0.75:
				boxes[boxid].doubleLine = 1
			case boxes[boxid].cx+boxes[boxid].w/2*0.75 < cx1S-wS/2*0.75:
				boxes[boxid].doubleLine = 2
			default:
				splitCount = 0
			}
		}
	}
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
		if math.Abs(float64(float32(boxes[chain[0]].direction))) < math.Pi/4 {
			markDoubleLine3Hori(chain, boxes)
		} else {
			markDoubleLine3Vert(chain, boxes)
		}
	}
}
