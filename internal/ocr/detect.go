package ocr

import (
	"fmt"
	"math"
	"sort"
	"time"

	"github.com/sasasin/shahon/internal/config"
	"github.com/sasasin/shahon/internal/engine"
)

type detBox struct {
	score float32
	cx    float32
	cy    float32
	w     float32
	h     float32
	c1    float32
	c2    float32
	c4    float32
	c8    float32
	feat  [100]float32
}

type featIdxInfo struct {
	id      int
	block   int
	idx     int
	subIdx  int
	subType int
}

func sigmoid32(x float32) float32 {
	if x < -80 {
		return 0
	}
	if x > 80 {
		return 1
	}
	return float32(1.0 / (1.0 + math.Exp(-float64(x))))
}

func distHist(hist *[256]int) float64 {
	sum, mean := 0, 0.0
	for i := range 256 {
		sum += hist[i]
		mean += float64(i * hist[i])
	}
	if sum == 0 {
		return 0
	}
	mean /= float64(sum)
	k1Sum, k2Sum, k1Mean, k2Mean := 0, 0, 0.0, 0.0
	for i := range 256 {
		if float64(i) < mean {
			k1Sum += hist[i]
			k1Mean += float64(i * hist[i])
		} else {
			k2Sum += hist[i]
			k2Mean += float64(i * hist[i])
		}
	}
	if k1Sum == 0 || k2Sum == 0 {
		return 0
	}
	k1, k2 := k1Mean/float64(k1Sum), k2Mean/float64(k2Sum)
	dist1, dist2 := 256.0, math.Abs(k1-k2)
	for dist1 != dist2 {
		dist1 = dist2
		k1Sum, k2Sum, k1Mean, k2Mean = 0, 0, 0.0, 0.0
		for i := range 256 {
			if math.Abs(float64(i)-k1) < math.Abs(float64(i)-k2) {
				k1Sum += hist[i]
				k1Mean += float64(i * hist[i])
			} else {
				k2Sum += hist[i]
				k2Mean += float64(i * hist[i])
			}
		}
		if k1Sum == 0 || k2Sum == 0 {
			return 0
		}
		k1, k2 = k1Mean/float64(k1Sum), k2Mean/float64(k2Sum)
		dist2 = math.Abs(k1 - k2)
	}
	return dist1
}

// tileStarts returns the minimal covering tile origin coordinates along one axis.
func tileStarts(dim int) []int {
	starts := []int{0}
	for starts[len(starts)-1]+tileSize < dim {
		starts = append(starts, starts[len(starts)-1]+stepPixels)
	}
	return starts
}

func detectorGridSize(width, height int) (imW, imH int) {
	imW = mapSize
	if width >= tileSize {
		imW = (((width+tileSize)/stepPixels + 1) * stepPixels) / 4
	}
	imH = mapSize
	if height >= tileSize {
		imH = (((height+tileSize)/stepPixels + 1) * stepPixels) / 4
	}
	return imW, imH
}

func prepTileU8(tileU8, bgr []byte, width, height, xi, yi int) {
	validH := max(min(tileSize, height-yi), 0)
	validW := max(min(tileSize, width-xi), 0)
	validRowBytes := validW * 3
	const dstRowBytes = tileSize * 3
	for y := 0; y < validH; y++ {
		dstOff := y * dstRowBytes
		srcOff := (yi+y)*width*3 + xi*3
		copy(tileU8[dstOff:dstOff+validRowBytes], bgr[srcOff:srcOff+validRowBytes])
		if validRowBytes < dstRowBytes {
			copy(tileU8[dstOff+validRowBytes:dstOff+dstRowBytes], ffTileRow[:dstRowBytes-validRowBytes])
		}
	}
	for y := validH; y < tileSize; y++ {
		dstOff := y * dstRowBytes
		copy(tileU8[dstOff:dstOff+dstRowBytes], ffTileRow[:])
	}
}

func makeCutLogit(cutOff float32) (cutLogit float32, useLogitFilter bool) {
	if cutOff > 0 && cutOff < 1 {
		return float32(math.Log(float64(cutOff)/(1.0-float64(cutOff)))) - 1e-5, true
	}
	return 0, false
}

func initLogitPlane(n int) []float32 {
	out := make([]float32, n)
	negInf := float32(math.Inf(-1))
	for i := range out {
		out[i] = negInf
	}
	return out
}

func finalizeLineSepSigmoid(lineLogit, sepLogit []float32) {
	for i, v := range lineLogit {
		if v > -1e20 {
			lineLogit[i] = sigmoid32(v)
		} else {
			lineLogit[i] = 0
		}
	}
	for i, v := range sepLogit {
		if v > -1e20 {
			sepLogit[i] = sigmoid32(v)
		} else {
			sepLogit[i] = 0
		}
	}
}

type tilePeakCtx struct {
	maps, fullFeat      []float32
	compact             engine.DetectorCompactResult
	xi, yi              int
	width, height, imW  int
	edgeLow, edgeHigh   float64
	cutOff, cutLogit    float32
	useLogitFilter      bool
	lineLogit, sepLogit []float32
}

func tileAxisRange(origin, limit int, edgeLow, edgeHigh float64) (start, end int) {
	start, end = 0, mapSize
	if origin > 0 {
		start = int(math.Ceil(edgeLow))
	}
	if origin+tileSize < limit {
		end = min(end, int(math.Floor(edgeHigh))+1)
	}
	return start, min(end, (limit-origin+3)/4)
}

func extractCompactTilePeaks(c tilePeakCtx, rawBoxes []detBox) []detBox {
	const mapPlane = mapSize * mapSize
	lineSrc := c.compact.LineSep[:mapPlane]
	sepSrc := c.compact.LineSep[mapPlane : 2*mapPlane]
	yStart, yEnd := tileAxisRange(c.yi, c.height, c.edgeLow, c.edgeHigh)
	xStart, xEnd := tileAxisRange(c.xi, c.width, c.edgeLow, c.edgeHigh)
	xi4, yi4 := c.xi/4, c.yi/4
	for y := yStart; y < yEnd; y++ {
		srcRow, dstRow := y*mapSize, (yi4+y)*c.imW
		for x := xStart; x < xEnd; x++ {
			j, mi := srcRow+x, dstRow+xi4+x
			if lv := lineSrc[j]; lv > c.lineLogit[mi] {
				c.lineLogit[mi] = lv
			}
			if sv := sepSrc[j]; sv > c.sepLogit[mi] {
				c.sepLogit[mi] = sv
			}
		}
	}
	type cpeak struct {
		slot, idx int
		p         float32
	}
	var cpeaks []cpeak
	for slot, ju := range c.compact.PeakIdx {
		j := int(ju)
		y := j / mapSize
		x := j - y*mapSize
		if y < yStart || y >= yEnd || x < xStart || x >= xEnd {
			continue
		}
		pv := c.compact.PeakHM[slot*10+1]
		if c.useLogitFilter && pv <= c.cutLogit {
			continue
		}
		if pk := sigmoid32(pv); pk > c.cutOff {
			cpeaks = append(cpeaks, cpeak{slot: slot, idx: j, p: pk})
		}
	}
	sort.Slice(cpeaks, func(i, j int) bool { return cpeaks[i].p > cpeaks[j].p })
	for _, pk := range cpeaks {
		reg := c.compact.PeakHM[pk.slot*10 : pk.slot*10+10]
		w := float32(math.Exp(float64(reg[2])-3.0) * 1024.0)
		h := float32(math.Exp(float64(reg[3])-3.0) * 1024.0)
		if w*h <= 0 {
			continue
		}
		x, y := pk.idx%mapSize, pk.idx/mapSize
		db := detBox{
			score: pk.p, cx: float32(x*4 + c.xi), cy: float32(y*4 + c.yi), w: w, h: h,
			c1: sigmoid32(reg[6]), c2: sigmoid32(reg[7]), c4: sigmoid32(reg[8]), c8: sigmoid32(reg[9]),
		}
		copy(db.feat[:], c.compact.PeakFeat[pk.slot*100:(pk.slot+1)*100])
		rawBoxes = append(rawBoxes, db)
	}
	return rawBoxes
}

type fullPeakItem struct {
	idx int
	p   float32
}

func collectFullPeakCells(c tilePeakCtx) []fullPeakItem {
	const mapPlane = mapSize * mapSize
	var peaks []fullPeakItem
	yStart, yEnd := tileAxisRange(c.yi, c.height, c.edgeLow, c.edgeHigh)
	xStart, xEnd := tileAxisRange(c.xi, c.width, c.edgeLow, c.edgeHigh)
	for y := yStart; y < yEnd; y++ {
		rowBase := (c.yi/4 + y) * c.imW
		for x := xStart; x < xEnd; x++ {
			j, mi := y*mapSize+x, rowBase+(c.xi/4+x)
			if lv := c.maps[4*mapPlane+j]; lv > c.lineLogit[mi] {
				c.lineLogit[mi] = lv
			}
			if sv := c.maps[5*mapPlane+j]; sv > c.sepLogit[mi] {
				c.sepLogit[mi] = sv
			}
			pv := c.maps[1*mapPlane+j]
			if c.useLogitFilter && pv <= c.cutLogit {
				continue
			}
			if pk := sigmoid32(pv); pk > c.cutOff {
				peaks = append(peaks, fullPeakItem{idx: j, p: pk})
			}
		}
	}
	sort.Slice(peaks, func(i, j int) bool { return peaks[i].p > peaks[j].p })
	return peaks
}

func extractFullTilePeaks(c tilePeakCtx, rawBoxes []detBox) ([]detBox, error) {
	const mapPlane = mapSize * mapSize
	for _, pk := range collectFullPeakCells(c) {
		j := pk.idx
		w := float32(math.Exp(float64(c.maps[2*mapPlane+j])-3.0) * 1024.0)
		h := float32(math.Exp(float64(c.maps[3*mapPlane+j])-3.0) * 1024.0)
		if w*h <= 0 {
			continue
		}
		x, y := j%mapSize, j/mapSize
		db := detBox{
			score: pk.p, cx: float32(x*4 + c.xi), cy: float32(y*4 + c.yi), w: w, h: h,
			c1: sigmoid32(c.maps[6*mapPlane+j]), c2: sigmoid32(c.maps[7*mapPlane+j]),
			c4: sigmoid32(c.maps[8*mapPlane+j]), c8: sigmoid32(c.maps[9*mapPlane+j]),
		}
		if c.fullFeat != nil {
			for k := range 100 {
				db.feat[k] = c.fullFeat[k*mapPlane+j]
			}
		} else {
			ju := uint32(j)
			slot := sort.Search(len(c.compact.PeakIdx), func(i int) bool { return c.compact.PeakIdx[i] >= ju })
			if slot >= len(c.compact.PeakIdx) || c.compact.PeakIdx[slot] != ju {
				return rawBoxes, fmt.Errorf("compact peak missing idx=%d (score=%g)", j, pk.p)
			}
			copy(db.feat[:], c.compact.PeakFeat[slot*100:(slot+1)*100])
		}
		rawBoxes = append(rawBoxes, db)
	}
	return rawBoxes, nil
}

func extractTilePeaks(c tilePeakCtx, rawBoxes []detBox) ([]detBox, error) {
	if c.fullFeat == nil {
		return extractCompactTilePeaks(c, rawBoxes), nil
	}
	return extractFullTilePeaks(c, rawBoxes)
}

func boxMaxColorDist(bgr []byte, width, height int, b detBox) float64 {
	var rHist, gHist, bHist [256]int
	isColor := false
	minX, maxX := max(0, int(b.cx-b.w/2)), min(width, int(b.cx+b.w/2))
	minY, maxY := max(0, int(b.cy-b.h/2)), min(height-1, int(b.cy+b.h/2))
	for y := minY; y <= maxY; y++ {
		if y < 0 || y >= height {
			continue
		}
		row := y * width * 3
		for x := minX; x < maxX; x++ {
			si := row + x*3
			bv, gv, rv := bgr[si], bgr[si+1], bgr[si+2]
			if !isColor {
				if bv == gv && gv == rv {
					bHist[bv]++
					continue
				}
				gHist, rHist, isColor = bHist, bHist, true
			}
			bHist[bv]++
			gHist[gv]++
			rHist[rv]++
		}
	}
	if !isColor {
		return distHist(&bHist)
	}
	return math.Max(distHist(&rHist), math.Max(distHist(&gHist), distHist(&bHist)))
}

func filterBoxesBG(bgr []byte, width, height int, rawBoxes []detBox, blankCutoff float64) []detBox {
	bgFiltered := make([]detBox, 0, len(rawBoxes))
	for _, b := range rawBoxes {
		if boxMaxColorDist(bgr, width, height, b) > blankCutoff {
			bgFiltered = append(bgFiltered, b)
		}
	}
	return bgFiltered
}

func boxSuppressedBySelected(b detBox, selected []detBox) bool {
	area0 := b.w * b.h
	fw, fh := int(b.w+1), int(b.h+1)
	var fillMap []bool
	for _, s := range selected {
		ix0 := max(b.cx-b.w/2, s.cx-s.w/2)
		iy0 := max(b.cy-b.h/2, s.cy-s.h/2)
		ix1 := min(b.cx+b.w/2, s.cx+s.w/2)
		iy1 := min(b.cy+b.h/2, s.cy+s.h/2)
		inter := max(ix1-ix0, float32(0)) * max(iy1-iy0, float32(0))
		union := area0 + s.w*s.h - inter
		iou := float32(0)
		if union > 0 {
			iou = inter / union
		}
		if iou > 0.5 || inter > area0*0.75 {
			return true
		}
		if iou <= 0 || fw <= 0 || fh <= 0 {
			continue
		}
		if fillMap == nil {
			fillMap = make([]bool, fw*fh)
		}
		if markAndExceedsFill(fillMap, b, fw, fh, [4]float32{ix0, iy0, ix1, iy1}) {
			return true
		}
	}
	return false
}

func markAndExceedsFill(fillMap []bool, b detBox, fw, fh int, rect [4]float32) bool {
	p1x := max(0, int(rect[0]-(b.cx-b.w/2)))
	p2x := min(fw, int(rect[2]-(b.cx-b.w/2)+1))
	p1y := max(0, int(rect[1]-(b.cy-b.h/2)))
	p2y := min(fh, int(rect[3]-(b.cy-b.h/2)+1))
	for yy := p1y; yy < p2y; yy++ {
		for xx := p1x; xx < p2x; xx++ {
			fillMap[yy*fw+xx] = true
		}
	}
	filled := 0
	for _, v := range fillMap {
		if v {
			filled++
		}
	}
	return float64(filled)/float64(fw*fh) > 0.5
}

func filterBoxesNMS(imW, imH int, sepImg []float32, bgFiltered []detBox, cutOff float32) []detBox {
	sort.Slice(bgFiltered, func(i, j int) bool { return bgFiltered[i].score > bgFiltered[j].score })
	selected := make([]detBox, 0, len(bgFiltered))
	for _, b := range bgFiltered {
		if b.score < cutOff {
			break
		}
		if boxSuppressedBySelected(b, selected) {
			continue
		}
		x, y := int(b.cx/4), int(b.cy/4)
		if x >= 0 && x < imW && y >= 0 && y < imH && sepImg[y*imW+x] > 0.5 {
			continue
		}
		selected = append(selected, b)
	}
	return selected
}

func fillTilesF32(tileF32 []float32, tileBufs [][]byte) {
	const plane = tileSize * tileSize
	for sb, tb := range tileBufs {
		base := sb * 3 * plane
		for pix := range plane {
			si := pix * 3
			tileF32[base+pix] = u8NormLUT[tb[si]]
			tileF32[base+plane+pix] = u8NormLUT[tb[si+1]]
			tileF32[base+2*plane+pix] = u8NormLUT[tb[si+2]]
		}
	}
}

func packTilesF32(tileBufs [][]byte) []float32 {
	tileF32 := make([]float32, len(tileBufs)*3*tileSize*tileSize)
	fillTilesF32(tileF32, tileBufs)
	return tileF32
}

type detectorRunState struct {
	p              *Pipeline
	bgr            []byte
	width, height  int
	imW, imH       int
	lineImg        []float32
	sepImg         []float32
	edgeLow        float64
	edgeHigh       float64
	cutOff         float32
	cutLogit       float32
	useLogitFilter bool
	rawBoxes       []detBox
}

func (ds *detectorRunState) runFullFallback(tileBufs [][]byte, slot int) (maps, fullFeat []float32, err error) {
	tileF32 := packTilesF32(tileBufs)
	var outs map[string][]float32
	if ds.p.prof != nil {
		outs, err = ds.p.det.RunViewProfiled(ds.p.prof, "TextDetector", map[string]any{"image": tileF32})
	} else {
		outs, err = ds.p.det.RunView(map[string]any{"image": tileF32})
	}
	if err != nil {
		return nil, nil, err
	}
	const hmElems = 10 * mapSize * mapSize
	const featElems = 100 * mapSize * mapSize
	return outs["heatmap"][slot*hmElems : (slot+1)*hmElems], outs["feature"][slot*featElems : (slot+1)*featElems], nil
}

func (ds *detectorRunState) recordCPU(label string, dt time.Duration, stageFn func(ms float64)) {
	if ds.p.prof != nil {
		ds.p.prof.RecordCPU("CPU", label, float64(dt.Nanoseconds())/1000.0)
	}
	if ds.p.stageProf != nil && stageFn != nil {
		stageFn(float64(dt.Nanoseconds()) / 1e6)
	}
}

func (ds *detectorRunState) runBatch(coords [][2]int, tileBufs [][]byte) error {
	n := len(coords)
	tPrep := time.Now()
	for b, c := range coords {
		prepTileU8(tileBufs[b], ds.bgr, ds.width, ds.height, c[0], c[1])
	}
	for b := n; b < len(tileBufs); b++ {
		copy(tileBufs[b], tileBufs[0])
	}
	ds.recordCPU("DetTilePrep", time.Since(tPrep), func(ms float64) { ds.p.stageProf.Detector.TilePrepMS += ms })

	tInfer := time.Now()
	var compacts []engine.DetectorCompactResult
	var err error
	if ds.p.prof != nil {
		compacts, err = ds.p.det.RunDetectorCompactBatchViewProfiled(ds.p.prof, "TextDetector", tileBufs, ds.cutOff)
	} else {
		compacts, err = ds.p.det.RunDetectorCompactBatchView(tileBufs, ds.cutOff)
	}
	if err != nil {
		return err
	}
	if ds.p.stageProf != nil {
		ds.p.stageProf.Detector.InferMS += float64(time.Since(tInfer).Nanoseconds()) / 1e6
		ds.p.stageProf.Detector.Tiles += n
	}

	tPeak := time.Now()
	for b, c := range coords {
		compact := compacts[b]
		var maps, fullFeat []float32
		if compact.TotalPeaks > uint32(len(compact.PeakIdx)) {
			if maps, fullFeat, err = ds.runFullFallback(tileBufs, b); err != nil {
				return err
			}
		}
		ds.rawBoxes, err = extractTilePeaks(tilePeakCtx{
			maps: maps, fullFeat: fullFeat, compact: compact,
			xi: c[0], yi: c[1], width: ds.width, height: ds.height, imW: ds.imW,
			edgeLow: ds.edgeLow, edgeHigh: ds.edgeHigh,
			cutOff: ds.cutOff, cutLogit: ds.cutLogit, useLogitFilter: ds.useLogitFilter,
			lineLogit: ds.lineImg, sepLogit: ds.sepImg,
		}, ds.rawBoxes)
		if err != nil {
			return err
		}
	}
	ds.recordCPU("DetPeakPostProc", time.Since(tPeak), func(ms float64) { ds.p.stageProf.Detector.PeakExtractMS += ms })
	return nil
}

func (p *Pipeline) runDetector(bgr []byte, width, height int, params config.ParamConfig) (int, int, []float32, []float32, []detBox, int, error) {
	imW, imH := detectorGridSize(width, height)
	cutLogit, useLogitFilter := makeCutLogit(params.DetectCutOff)
	ds := &detectorRunState{
		p: p, bgr: bgr, width: width, height: height, imW: imW, imH: imH,
		lineImg: initLogitPlane(imW * imH), sepImg: initLogitPlane(imW * imH),
		edgeLow:  float64(mapSize) * (1.0 - stepRatio) / 2.0,
		edgeHigh: float64(mapSize) * (1.0 - (1.0-stepRatio)/2.0),
		cutOff:   params.DetectCutOff, cutLogit: cutLogit, useLogitFilter: useLogitFilter,
	}
	xs, ys := tileStarts(width), tileStarts(height)
	coords := make([][2]int, 0, len(xs)*len(ys))
	for _, yi := range ys {
		for _, xi := range xs {
			coords = append(coords, [2]int{xi, yi})
		}
	}
	detB := max(1, p.det.BatchSize)
	tileBufs := make([][]byte, detB)
	for b := range tileBufs {
		tileBufs[b] = make([]byte, 3*tileSize*tileSize)
	}
	tileCount := 0
	for i0 := 0; i0 < len(coords); i0 += detB {
		n := min(detB, len(coords)-i0)
		tileCount += n
		if err := ds.runBatch(coords[i0:i0+n], tileBufs); err != nil {
			return 0, 0, nil, nil, nil, tileCount, err
		}
	}
	tSig := time.Now()
	finalizeLineSepSigmoid(ds.lineImg, ds.sepImg)
	ds.recordCPU("DetPeakPostProc", time.Since(tSig), func(ms float64) { p.stageProf.Detector.PeakExtractMS += ms })

	tBG := time.Now()
	bgFiltered := filterBoxesBG(bgr, width, height, ds.rawBoxes, params.BlankCutoff)
	ds.recordCPU("DetBGFilter", time.Since(tBG), func(ms float64) {
		p.stageProf.Detector.BGFilterMS += ms
		p.stageProf.Detector.RawBoxes += len(ds.rawBoxes)
		p.stageProf.Detector.AfterBGBoxes += len(bgFiltered)
	})
	tNMS := time.Now()
	selected := filterBoxesNMS(imW, imH, ds.sepImg, bgFiltered, params.DetectCutOff)
	ds.recordCPU("DetNMSFilter", time.Since(tNMS), func(ms float64) {
		p.stageProf.Detector.NMSFilterMS += ms
		p.stageProf.Detector.SelectedBoxes += len(selected)
	})
	return imW, imH, ds.lineImg, ds.sepImg, selected, tileCount, nil
}
