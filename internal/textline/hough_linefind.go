package textline

import (
	"math"
	"slices"
)

func (d *detector) floodLineComponent(start int, lid int32, lineIDMap []int32, lineImage []float32, lineBlocker []bool) {
	w, h, th := d.width, d.height, d.params.LineValueTh
	stack := d.dfsStack[:0]
	stack = append(stack, start)
	for len(stack) > 0 {
		i2 := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if lineIDMap[i2] >= 0 || lineBlocker[i2] || lineImage[i2] < th {
			continue
		}
		lineIDMap[i2] = lid
		y0 := i2 / w
		x0 := i2 - y0*w
		yMin, yMax := max(y0-1, 0), min(y0+1, h-1)
		xMin, xMax := max(x0-1, 0), min(x0+1, w-1)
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
	d.dfsStack = stack
}

func (d *detector) detectLine(lineIDMap []int32, lineImage []float32, lineBlocker []bool) int {
	d.logf("detect line\n")
	total, th := d.width*d.height, d.params.LineValueTh
	cand := d.candBuf[:0]
	for i := range total {
		if lineImage[i] >= th && !lineBlocker[i] {
			cand = append(cand, int32(i))
		}
	}
	slices.SortFunc(cand, func(a, b int32) int {
		if c := cmpF32(lineImage[b], lineImage[a]); c != 0 {
			return c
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

	lineIDCount := 0
	for _, i := range cand {
		if lineIDMap[i] >= 0 {
			continue
		}
		d.floodLineComponent(int(i), int32(lineIDCount), lineIDMap, lineImage, lineBlocker)
		lineIDCount++
	}
	return lineIDCount
}

const (
	angleUnset = int8(-1)
	angleHori  = int8(0)
	angleVert  = int8(1)
)

var vertAngleF64 = float64(float32(math.Pi / 2))

func (d *detector) lineBounds(lineIDCount int, lineIDMap []int32) (minX, maxX, minY, maxY []int) {
	w, h := d.width, d.height
	minX, maxX = make([]int, lineIDCount), make([]int, lineIDCount)
	minY, maxY = make([]int, lineIDCount), make([]int, lineIDCount)
	for i := range lineIDCount {
		minX[i], minY[i] = w, h
	}
	for y := range h {
		row := y * w
		for x := range w {
			id := lineIDMap[row+x]
			if id < 0 {
				continue
			}
			minX[id], maxX[id] = min(minX[id], x), max(maxX[id], x)
			minY[id], maxY[id] = min(minY[id], y), max(maxY[id], y)
		}
	}
	return minX, maxX, minY, maxY
}

func (d *detector) setAngle(lineIDCount int, angleMap []int8, lineIDMap []int32) {
	if lineIDCount == 0 {
		return
	}
	minX, maxX, minY, maxY := d.lineBounds(lineIDCount, lineIDMap)
	angleList := make([]int8, lineIDCount)
	for i := range lineIDCount {
		if maxX[i]-minX[i] < maxY[i]-minY[i] {
			angleList[i] = angleVert
		} else {
			angleList[i] = angleHori
		}
	}
	for i, id := range lineIDMap {
		if id >= 0 {
			angleMap[i] = angleList[id]
		}
	}
}

type attachCtx struct {
	chains    [][]int
	angleMap  []int8
	lineIDMap []int32
	w, h      int
}

func (d *detector) chainBoxes(lineIDCount int, boxes []charbox, angleMap []int8, lineIDMap []int32) [][]int {
	d.logf("chain boxes1\n")
	ac := attachCtx{chains: make([][]int, lineIDCount), angleMap: angleMap, lineIDMap: lineIDMap, w: d.width, h: d.height}
	for boxid := range boxes {
		box := &boxes[boxid]
		if (box.subtype & (2 + 4)) == (2 + 4) {
			continue
		}
		limit := max(box.w, box.h) / 2
		for di := 0; float32(di) < limit; di += boxScale {
			fdi := float32(di)
			if ac.tryAttach(box, boxid, int(box.cx-fdi)/boxScale, int(box.cy)/boxScale) ||
				ac.tryAttach(box, boxid, int(box.cx+fdi)/boxScale, int(box.cy)/boxScale) ||
				ac.tryAttach(box, boxid, int(box.cx)/boxScale, int(box.cy-fdi)/boxScale) ||
				ac.tryAttach(box, boxid, int(box.cx)/boxScale, int(box.cy+fdi)/boxScale) {
				break
			}
		}
	}
	return ac.chains
}

func (ac *attachCtx) tryAttach(box *charbox, boxid, x, y int) bool {
	if y < 0 || y >= ac.h || x < 0 || x >= ac.w {
		return false
	}
	idx := y*ac.w + x
	lineid := ac.lineIDMap[idx]
	if lineid < 0 {
		return false
	}
	dir := ac.angleMap[idx]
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
	ac.chains[lineid] = append(ac.chains[lineid], boxid)
	return true
}

func calcLineWidths(lineIDCount int, boxes []charbox, lineBoxChain [][]int) []float32 {
	lineWidth := make([]float32, lineIDCount)
	for i := range lineIDCount {
		var maxW float32
		for _, boxid := range lineBoxChain[i] {
			if math.Abs(boxes[boxid].direction) < math.Pi/4 {
				maxW = max(maxW, boxes[boxid].h)
			} else {
				maxW = max(maxW, boxes[boxid].w)
			}
		}
		lineWidth[i] = maxW / float32(boxScale)
	}
	return lineWidth
}

type lineGrowCtx struct {
	w           int
	lineIDMap2  []int32
	angleMap    []int8
	lineBlocker []bool
}

func (g *lineGrowCtx) growHoriAt(x, y, mw int, lineid int32, dir int8) {
	yStart := max(y-mw, 0)
	for y2 := y; y2 >= yStart; y2-- {
		i2 := y2*g.w + x
		if g.lineBlocker[i2] {
			break
		}
		if g.lineIDMap2[i2] < 0 {
			g.lineIDMap2[i2] = lineid
			g.angleMap[i2] = dir
		}
	}
}

func (g *lineGrowCtx) growVertAt(x, y, mw int, lineid int32, dir int8) {
	row, half := y*g.w, mw/2
	xStart := max(x-half, 0)
	for x2 := x; x2 >= xStart; x2-- {
		i2 := row + x2
		if g.lineBlocker[i2] {
			break
		}
		if g.lineIDMap2[i2] < 0 {
			g.lineIDMap2[i2] = lineid
			g.angleMap[i2] = dir
		}
	}
	xEnd := min(x+half+1, g.w)
	for x2 := x; x2 < xEnd; x2++ {
		i2 := row + x2
		if g.lineBlocker[i2] {
			break
		}
		if g.lineIDMap2[i2] < 0 {
			g.lineIDMap2[i2] = lineid
			g.angleMap[i2] = dir
		}
	}
}

func (d *detector) lineGrow(lineIDCount int, angleMap []int8, lineIDMap []int32, boxes []charbox, lineBoxChain [][]int, lineBlocker []bool) []int32 {
	d.logf("line grow\n")
	w, h := d.width, d.height
	lineWidth := calcLineWidths(lineIDCount, boxes, lineBoxChain)
	lineIDMap2 := make([]int32, w*h)
	for i := range lineIDMap2 {
		lineIDMap2[i] = -1
	}
	g := lineGrowCtx{w: w, lineIDMap2: lineIDMap2, angleMap: angleMap, lineBlocker: lineBlocker}
	for y := range h {
		row := y * w
		for x := range w {
			idx := row + x
			if lineBlocker[idx] || lineIDMap[idx] < 0 {
				continue
			}
			lineid := lineIDMap[idx]
			lineIDMap2[idx] = lineid
			dir := angleMap[idx]
			if dir == angleHori {
				if runMode != 2 {
					g.growHoriAt(x, y, int(lineWidth[lineid]), lineid, dir)
				}
			} else if runMode != 1 {
				g.growVertAt(x, y, int(lineWidth[lineid]), lineid, dir)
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
