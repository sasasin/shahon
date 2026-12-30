package textline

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
	visit := d.visitBuf[:total]
	stack := d.dfsStack[:0]

	clusterIdx := 0
	for y := 0; y < h; y++ {
		row := y * w
		for x := 0; x < w; x++ {
			idx := row + x
			if visit[idx] != 0 {
				continue
			}
			if !immap[idx] {
				visit[idx] = 1
				continue
			}

			cid := int32(clusterIdx)
			visit[idx] = 1
			idmap[idx] = cid
			stack = append(stack, idx)
			for len(stack) > 0 {
				cur := stack[len(stack)-1]
				stack = stack[:len(stack)-1]
				cy := cur / w
				cx := cur - cy*w
				if cx > 0 {
					ni := cur - 1
					if visit[ni] == 0 {
						visit[ni] = 1
						if immap[ni] {
							idmap[ni] = cid
							stack = append(stack, ni)
						}
					}
				}
				if cy > 0 {
					ni := cur - w
					if visit[ni] == 0 {
						visit[ni] = 1
						if immap[ni] {
							idmap[ni] = cid
							stack = append(stack, ni)
						}
					}
				}
				if cx+1 < w {
					ni := cur + 1
					if visit[ni] == 0 {
						visit[ni] = 1
						if immap[ni] {
							idmap[ni] = cid
							stack = append(stack, ni)
						}
					}
				}
				if cy+1 < h {
					ni := cur + w
					if visit[ni] == 0 {
						visit[ni] = 1
						if immap[ni] {
							idmap[ni] = cid
							stack = append(stack, ni)
						}
					}
				}
			}
			clusterIdx++
		}
	}
	d.dfsStack = stack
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
		if left < 0 || right >= w {
			continue
		}
		if top < 0 || bottom >= h {
			continue
		}
		isRuby := (box.subtype & (2 + 4)) == (2 + 4)
		id := box.id
		if !isRuby {
			for y := top; y < bottom; y++ {
				row := y * w
				for x := left; x < right; x++ {
					idImageMain[row+x] = id
					idImage[row+x] = id
				}
			}
		} else {
			for y := top; y < bottom; y++ {
				row := y * w
				for x := left; x < right; x++ {
					idImage[row+x] = id
				}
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
	for i := 0; i < total; i++ {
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
	for i := 0; i < total; i++ {
		id := blockerCluster[i]
		if id < 0 {
			continue
		}
		clusterWeight[id] += float64(sepImage[i])
	}
	limit := float64(sepClusterTh)
	for i := 0; i < total; i++ {
		id := blockerCluster[i]
		if id < 0 {
			continue
		}
		if clusterWeight[id] < limit {
			lineBlocker[i] = false
		}
	}
	return lineBlocker
}
