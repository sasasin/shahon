package textline

type connFloodCtx struct {
	w, h  int
	immap []bool
	idmap []int32
	visit []uint8
	stack []int
}

func (c *connFloodCtx) tryVisit(ni int, cid int32) {
	if c.visit[ni] != 0 {
		return
	}
	c.visit[ni] = 1
	if c.immap[ni] {
		c.idmap[ni] = cid
		c.stack = append(c.stack, ni)
	}
}

func (c *connFloodCtx) flood(start int, cid int32) {
	c.visit[start] = 1
	c.idmap[start] = cid
	c.stack = append(c.stack[:0], start)
	for len(c.stack) > 0 {
		cur := c.stack[len(c.stack)-1]
		c.stack = c.stack[:len(c.stack)-1]
		cy := cur / c.w
		cx := cur - cy*c.w
		if cx > 0 {
			c.tryVisit(cur-1, cid)
		}
		if cy > 0 {
			c.tryVisit(cur-c.w, cid)
		}
		if cx+1 < c.w {
			c.tryVisit(cur+1, cid)
		}
		if cy+1 < c.h {
			c.tryVisit(cur+c.w, cid)
		}
	}
}

func (d *detector) searchConnection(immap []bool, idmap []int32) int {
	w, h := d.width, d.height
	total := w * h
	for i := range idmap {
		idmap[i] = -1
	}
	if len(d.visitBuf) < total {
		d.visitBuf = make([]uint8, total)
	} else {
		clear(d.visitBuf[:total])
	}
	fc := connFloodCtx{w: w, h: h, immap: immap, idmap: idmap, visit: d.visitBuf[:total], stack: d.dfsStack[:0]}

	clusterIdx := 0
	for y := range h {
		row := y * w
		for x := range w {
			idx := row + x
			if fc.visit[idx] != 0 {
				continue
			}
			if !immap[idx] {
				fc.visit[idx] = 1
				continue
			}
			fc.flood(idx, int32(clusterIdx))
			clusterIdx++
		}
	}
	d.dfsStack = fc.stack
	return clusterIdx
}

func (d *detector) prepareIDImage(boxes []charbox) (idImage, idImageMain []int32) {
	d.logf("prepare_id_image\n")
	w, h := d.width, d.height
	total := w * h
	idImage = make([]int32, total)
	idImageMain = make([]int32, total)
	for i := range idImage {
		idImage[i] = -1
		idImageMain[i] = -1
	}
	for i := range boxes {
		box := &boxes[i]
		left := int((box.cx - box.w/2) / 4)
		right := int((box.cx+box.w/2)/4) + 1
		top := int((box.cy - box.h/2) / 4)
		bottom := int((box.cy+box.h/2)/4) + 1
		if left < 0 || right >= w || top < 0 || bottom >= h {
			continue
		}
		isRuby := (box.subtype & (2 + 4)) == (2 + 4)
		id := box.id
		for y := top; y < bottom; y++ {
			row := y * w
			for x := left; x < right; x++ {
				if !isRuby {
					idImageMain[row+x] = id
				}
				idImage[row+x] = id
			}
		}
	}
	return idImage, idImageMain
}

func (d *detector) makeLineBlocker(sepImage []float32) []bool {
	d.logf("make_lineblocker\n")
	total := d.width * d.height
	lineBlocker := make([]bool, total)
	th := d.params.SepValueTh
	hasAny := false
	for i := range total {
		if sepImage[i] > th {
			lineBlocker[i] = true
			hasAny = true
		}
	}
	if !hasAny {
		return lineBlocker
	}
	blockerCluster := d.chainIDMap[:total]
	clusterCount := d.searchConnection(lineBlocker, blockerCluster)
	clusterWeight := make([]float64, clusterCount)
	for i := range total {
		if id := blockerCluster[i]; id >= 0 {
			clusterWeight[id] += float64(sepImage[i])
		}
	}
	limit := float64(sepClusterTh)
	for i := range total {
		if id := blockerCluster[i]; id >= 0 && clusterWeight[id] < limit {
			lineBlocker[i] = false
		}
	}
	return lineBlocker
}
