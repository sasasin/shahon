package textline

import (
	"math"
	"slices"
)

func (d *detector) detectLine(lineIDMap []int32, lineImage []float32, lineBlocker []bool) int {
	d.logf("detect line\n")
	w, h := d.width, d.height
	total := w * h
	th := d.params.LineValueTh

	cand := d.candBuf[:0]
	for i := 0; i < total; i++ {
		if lineImage[i] >= th && !lineBlocker[i] {
			cand = append(cand, int32(i))
		}
	}
	slices.SortFunc(cand, func(a, b int32) int {
		va, vb := lineImage[a], lineImage[b]
		if va > vb {
			return -1
		}
		if va < vb {
			return 1
		}
		if a < b {
			return -1
		}
		if a > b {
			return 1
		}
		return 0
	})
	d.candBuf = cand

	stack := d.dfsStack[:0]
	lineIDCount := 0
	for _, i := range cand {
		if lineIDMap[i] >= 0 {
			continue
		}
		lid := int32(lineIDCount)
		stack = append(stack, int(i))
		for len(stack) > 0 {
			i2 := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			if lineIDMap[i2] >= 0 || lineBlocker[i2] || lineImage[i2] < th {
				continue
			}
			lineIDMap[i2] = lid
			y0 := i2 / w
			x0 := i2 - y0*w

			yMin := y0 - 1
			if yMin < 0 {
				yMin = 0
			}
			yMax := y0 + 1
			if yMax >= h {
				yMax = h - 1
			}
			xMin := x0 - 1
			if xMin < 0 {
				xMin = 0
			}
			xMax := x0 + 1
			if xMax >= w {
				xMax = w - 1
			}
			for y := yMin; y <= yMax; y++ {
				row := y * w
				for x := xMin; x <= xMax; x++ {
					i3 := row + x
					if lineIDMap[i3] >= 0 || lineBlocker[i3] || lineImage[i3] < th {
						continue
					}
					stack = append(stack, i3)
				}
			}
		}
		lineIDCount++
	}
	d.dfsStack = stack
	return lineIDCount
}

const (
	angleUnset = int8(-1)
	angleHori  = int8(0)
	angleVert  = int8(1)
)

var vertAngleF64 = float64(float32(math.Pi / 2))

func (d *detector) setAngle(lineIDCount int, angleMap []int8, lineIDMap []int32) {
	if lineIDCount == 0 {
		return
	}
	w, h := d.width, d.height
	minX := make([]int, lineIDCount)
	maxX := make([]int, lineIDCount)
	minY := make([]int, lineIDCount)
	maxY := make([]int, lineIDCount)
	for i := 0; i < lineIDCount; i++ {
		minX[i] = w
		minY[i] = h
	}
	for y := 0; y < h; y++ {
		row := y * w
		for x := 0; x < w; x++ {
			id := lineIDMap[row+x]
			if id < 0 {
				continue
			}
			if x < minX[id] {
				minX[id] = x
			}
			if x > maxX[id] {
				maxX[id] = x
			}
			if y < minY[id] {
				minY[id] = y
			}
			if y > maxY[id] {
				maxY[id] = y
			}
		}
	}
	angleList := make([]int8, lineIDCount)
	for i := 0; i < lineIDCount; i++ {
		if maxX[i]-minX[i] < maxY[i]-minY[i] {
			angleList[i] = angleVert
		} else {
			angleList[i] = angleHori
		}
	}
	for i, id := range lineIDMap {
		if id < 0 {
			continue
		}
		angleMap[i] = angleList[id]
	}
}

func (d *detector) chainBoxes(lineIDCount int, boxes []charbox, angleMap []int8, lineIDMap []int32) [][]int {
	d.logf("chain boxes1\n")
	w, h := d.width, d.height
	chains := make([][]int, lineIDCount)
	for boxid := range boxes {
		box := &boxes[boxid]
		if (box.subtype & (2 + 4)) == (2 + 4) {
			continue
		}
		maxDim := box.w
		if box.h > maxDim {
			maxDim = box.h
		}
		limit := maxDim / 2
		for di := 0; float32(di) < limit; di += boxScale {
			fdi := float32(di)
			// (cx - di, cy)
			if d.tryAttachBox(chains, box, boxid, int(box.cx-fdi)/boxScale, int(box.cy)/boxScale, w, h, angleMap, lineIDMap) {
				break
			}
			// (cx + di, cy)
			if d.tryAttachBox(chains, box, boxid, int(box.cx+fdi)/boxScale, int(box.cy)/boxScale, w, h, angleMap, lineIDMap) {
				break
			}
			// (cx, cy - di)
			if d.tryAttachBox(chains, box, boxid, int(box.cx)/boxScale, int(box.cy-fdi)/boxScale, w, h, angleMap, lineIDMap) {
				break
			}
			// (cx, cy + di)
			if d.tryAttachBox(chains, box, boxid, int(box.cx)/boxScale, int(box.cy+fdi)/boxScale, w, h, angleMap, lineIDMap) {
				break
			}
		}
	}
	return chains
}

func (d *detector) tryAttachBox(chains [][]int, box *charbox, boxid, x, y, w, h int, angleMap []int8, lineIDMap []int32) bool {
	if y < 0 || y >= h || x < 0 || x >= w {
		return false
	}
	idx := y*w + x
	lineid := lineIDMap[idx]
	if lineid < 0 {
		return false
	}
	dir := angleMap[idx]
	if dir == angleUnset {
		return false
	}
	if dir == angleHori {
		if runMode == 2 {
			return false
		}
		box.direction = 0
	} else {
		if runMode == 1 {
			return false
		}
		box.direction = vertAngleF64
	}
	chains[lineid] = append(chains[lineid], boxid)
	return true
}

func (d *detector) lineGrow(lineIDCount int, angleMap []int8, lineIDMap []int32, boxes []charbox, lineBoxChain [][]int, lineBlocker []bool) []int32 {
	d.logf("line grow\n")
	w, h := d.width, d.height
	total := w * h
	lineWidth := make([]float32, lineIDCount)
	lineIDMap2 := make([]int32, total)
	for i := range lineIDMap2 {
		lineIDMap2[i] = -1
	}

	for i := 0; i < lineIDCount; i++ {
		var maxW float32
		for _, boxid := range lineBoxChain[i] {
			if math.Abs(boxes[boxid].direction) < math.Pi/4 {
				if boxes[boxid].h > maxW {
					maxW = boxes[boxid].h
				}
			} else {
				if boxes[boxid].w > maxW {
					maxW = boxes[boxid].w
				}
			}
		}
		lineWidth[i] = maxW / float32(boxScale)
	}

	for y := 0; y < h; y++ {
		row := y * w
		for x := 0; x < w; x++ {
			idx := row + x
			if lineBlocker[idx] {
				continue
			}
			lineid := lineIDMap[idx]
			if lineid < 0 {
				continue
			}
			lineIDMap2[idx] = lineid
			dir := angleMap[idx]
			if dir == angleHori {
				if runMode == 2 {
					continue
				}
				mw := int(lineWidth[lineid])
				yStart := y - mw
				if yStart < 0 {
					yStart = 0
				}
				for y2 := y; y2 >= yStart; y2-- {
					i2 := y2*w + x
					if lineBlocker[i2] {
						break
					}
					if lineIDMap2[i2] < 0 {
						lineIDMap2[i2] = lineid
						angleMap[i2] = dir
					}
				}
			} else {
				if runMode == 1 {
					continue
				}
				mw := int(lineWidth[lineid])
				half := mw / 2
				xStart := x - half
				if xStart < 0 {
					xStart = 0
				}
				for x2 := x; x2 >= xStart; x2-- {
					i2 := row + x2
					if lineBlocker[i2] {
						break
					}
					if lineIDMap2[i2] < 0 {
						lineIDMap2[i2] = lineid
						angleMap[i2] = dir
					}
				}
				xEnd := x + half + 1
				if xEnd > w {
					xEnd = w
				}
				for x2 := x; x2 < xEnd; x2++ {
					i2 := row + x2
					if lineBlocker[i2] {
						break
					}
					if lineIDMap2[i2] < 0 {
						lineIDMap2[i2] = lineid
						angleMap[i2] = dir
					}
				}
			}
		}
	}
	return lineIDMap2
}

func (d *detector) linefind(boxes []charbox, lineImage []float32, lineBlocker []bool) [][]int {
	total := d.width * d.height
	angleMap := make([]int8, total)
	for i := range angleMap {
		angleMap[i] = angleUnset
	}
	lineIDMap := d.chainIDMap[:total]
	for i := range lineIDMap {
		lineIDMap[i] = -1
	}

	lineIDCount := d.detectLine(lineIDMap, lineImage, lineBlocker)
	d.setAngle(lineIDCount, angleMap, lineIDMap)

	lineBoxChain := d.chainBoxes(lineIDCount, boxes, angleMap, lineIDMap)
	lineIDMap = d.lineGrow(lineIDCount, angleMap, lineIDMap, boxes, lineBoxChain, lineBlocker)

	lineBoxChain = d.chainBoxes(lineIDCount, boxes, angleMap, lineIDMap)
	fixChainInfo(boxes, &lineBoxChain)
	return lineBoxChain
}
