package textline

import "math"

func removeDupSpace(boxes []charbox) {
	var spIdx []int
	for i := range boxes {
		if (boxes[i].subtype & 8) == 8 {
			spIdx = append(spIdx, i)
		}
	}
	if len(spIdx) < 2 {
		return
	}
	for i := 0; i < len(spIdx)-1; i++ {
		box1 := boxes[spIdx[i]]
		box2 := boxes[spIdx[i+1]]
		if (box1.subtype & 8) != 8 {
			continue
		}

		area1 := box1.w * box1.h
		area2 := box2.w * box2.h
		interXMin := max(box1.cx-box1.w/2, box2.cx-box2.w/2)
		interYMin := max(box1.cy-box1.h/2, box2.cy-box2.h/2)
		interXMax := min(box1.cx+box1.w/2, box2.cx+box2.w/2)
		interYMax := min(box1.cy+box1.h/2, box2.cy+box2.h/2)
		interW := max(interXMax-interXMin, 0)
		interH := max(interYMax-interYMin, 0)
		interVol := interW * interH
		unionVol := area1 + area2 - interVol
		var iou float32
		if unionVol > 0 {
			iou = interVol / unionVol
		}
		if iou > 0 {
			boxes[spIdx[i+1]].subtype &^= 8
		}
	}
}

func appendLostSpace(boxes []charbox) {
	var headIdx []int
	for i := range boxes {
		if boxes[i].subidx > 0 {
			continue
		}
		headIdx = append(headIdx, i)
	}
	if len(headIdx) < 2 {
		return
	}
	for i := 0; i < len(headIdx)-1; i++ {
		boxid1 := headIdx[i]
		if (boxes[boxid1].subtype & 8) != 8 {
			continue
		}
		boxid2 := headIdx[i+1]
		if (boxes[boxid2].subtype & 8) == 8 {
			continue
		}
		if boxes[boxid1].block != boxes[boxid2].block {
			continue
		}
		if (boxes[boxid1].subtype & 1) != (boxes[boxid2].subtype & 1) {
			continue
		}
		if (boxes[boxid1].subtype & 1) == 0 {
			allowdiff := float32(float64(min(boxes[boxid1].w, boxes[boxid2].w)) * 0.5)
			if math.Abs(float64((boxes[boxid1].cx-boxes[boxid1].w/2)-(boxes[boxid2].cx-boxes[boxid2].w/2))) < float64(allowdiff) {
				boxes[boxid2].subtype |= 8
			}
		} else {
			allowdiff := float32(float64(min(boxes[boxid1].h, boxes[boxid2].h)) * 0.5)
			if math.Abs(float64((boxes[boxid1].cy-boxes[boxid1].h/2)-(boxes[boxid2].cy-boxes[boxid2].h/2))) < float64(allowdiff) {
				boxes[boxid2].subtype |= 8
			}
		}
	}
	for i := len(headIdx) - 1; i > 0; i-- {
		boxid1 := headIdx[i]
		if (boxes[boxid1].subtype & 8) != 8 {
			continue
		}
		boxid2 := headIdx[i-1]
		if (boxes[boxid2].subtype & 8) == 8 {
			continue
		}
		if boxes[boxid1].block != boxes[boxid2].block {
			continue
		}
		if (boxes[boxid1].subtype & 1) != (boxes[boxid2].subtype & 1) {
			continue
		}
		if (boxes[boxid1].subtype & 1) == 0 {
			allowdiff := float32(float64(min(boxes[boxid1].w, boxes[boxid2].w)) * 0.5)
			if math.Abs(float64((boxes[boxid1].cx-boxes[boxid1].w/2)-(boxes[boxid2].cx-boxes[boxid2].w/2))) < float64(allowdiff) {
				boxes[boxid2].subtype |= 8
			}
		} else {
			allowdiff := float32(float64(min(boxes[boxid1].h, boxes[boxid2].h)) * 0.5)
			if math.Abs(float64((boxes[boxid1].cy-boxes[boxid1].h/2)-(boxes[boxid2].cy-boxes[boxid2].h/2))) < float64(allowdiff) {
				boxes[boxid2].subtype |= 8
			}
		}
	}
}

func spaceCheck(boxes []charbox) {
	removeDupSpace(boxes)
	appendLostSpace(boxes)
}
