package imgutil

import (
	"image"
	"math"
	"slices"
	"time"
)

const (
	defaultDeskewMaxAngle = 10.0
	defaultDeskewMinAngle = 0.2
	deskewMaxLongEdge     = 512
	deskewMaxInkPoints    = 60000
	deskewMinInkPoints    = 200
	deskewMinInkRatio     = 0.002
	deskewMinConfidence   = 1.06
	deskewEdgeConfidence  = 1.25
)

// DeskewOptions configures automatic skew detection and correction.
type DeskewOptions struct {
	MaxAngle float64 // maximum skew angle to search in degrees (default 10.0)
	MinAngle float64 // minimum angle threshold to trigger rotation (default 0.2)
}

// DefaultDeskewOptions returns default deskew parameters.
func DefaultDeskewOptions() DeskewOptions {
	return DeskewOptions{
		MaxAngle: defaultDeskewMaxAngle,
		MinAngle: defaultDeskewMinAngle,
	}
}

func (o DeskewOptions) normalized() DeskewOptions {
	if o.MaxAngle <= 0 {
		o.MaxAngle = defaultDeskewMaxAngle
	}
	if o.MinAngle <= 0 {
		o.MinAngle = defaultDeskewMinAngle
	}
	return o
}

// DeskewResult reports the estimated skew angle and whether correction was applied.
type DeskewResult struct {
	Angle      float64 // detected clockwise skew angle in degrees
	Applied    bool    // true if rotation was applied
	Confidence float64 // normalized projection energy peak ratio
	InkPoints  int     // number of ink points used for estimation
	EstimateMS float64 // time spent estimating skew angle
	RotateMS   float64 // time spent rotating (and optional fused resize/pack)
}

type inkPointsSoA struct {
	// Stored in 2x pixel offsets relative to image center: 2*x - (sw-1), 2*y - (sh-1).
	dx []int32
	dy []int32
}

func buildSpans(srcLen, dstLen int) (start, end []int) {
	start = make([]int, dstLen)
	end = make([]int, dstLen)
	scale := float64(srcLen) / float64(dstLen)
	for i := 0; i < dstLen; i++ {
		i0 := int(float64(i) * scale)
		i1 := int(math.Ceil(float64(i+1) * scale))
		if i1 <= i0 {
			i1 = i0 + 1
		}
		if i1 > srcLen {
			i1 = srcLen
		}
		start[i] = i0
		end[i] = i1
	}
	return start, end
}

func downsampleDims(w, h, maxLongEdge int) (sw, sh int) {
	if w <= 0 || h <= 0 {
		return 0, 0
	}
	longEdge := max(w, h)
	if longEdge <= maxLongEdge {
		return w, h
	}
	scale := float64(maxLongEdge) / float64(longEdge)
	return max(1, int(math.Round(float64(w)*scale))), max(1, int(math.Round(float64(h)*scale)))
}

func downsampleGray(src *image.RGBA, maxLongEdge int) (gray []uint8, sw, sh int) {
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	sw, sh = downsampleDims(w, h, maxLongEdge)
	if sw == 0 || sh == 0 {
		return nil, 0, 0
	}
	gray = make([]uint8, sw*sh)
	x0s, x1s := buildSpans(w, sw)
	y0s, y1s := buildSpans(h, sh)
	ox := (b.Min.X - src.Rect.Min.X) * 4
	oy := b.Min.Y - src.Rect.Min.Y
	stride := src.Stride
	pix := src.Pix

	for y := 0; y < sh; y++ {
		y0, y1 := y0s[y], y1s[y]
		ny := uint64(y1 - y0)
		dstRow := y * sw
		for x := 0; x < sw; x++ {
			x0, x1 := x0s[x], x1s[x]
			var sum uint64
			for yy := y0; yy < y1; yy++ {
				row := (oy+yy)*stride + ox
				for xx := x0; xx < x1; xx++ {
					i := row + xx*4
					sum += (77*uint64(pix[i]) + 150*uint64(pix[i+1]) + 29*uint64(pix[i+2])) >> 8
				}
			}
			cnt := ny * uint64(x1-x0)
			gray[dstRow+x] = uint8(sum / cnt)
		}
	}
	return gray, sw, sh
}

func downsampleGrayPlane(pix []uint8, stride, w, h, maxLongEdge int) (gray []uint8, sw, sh int) {
	sw, sh = downsampleDims(w, h, maxLongEdge)
	if sw == 0 || sh == 0 {
		return nil, 0, 0
	}
	gray = make([]uint8, sw*sh)
	if sw == w && sh == h {
		for y := 0; y < h; y++ {
			copy(gray[y*w:(y+1)*w], pix[y*stride:y*stride+w])
		}
		return gray, sw, sh
	}
	x0s, x1s := buildSpans(w, sw)
	y0s, y1s := buildSpans(h, sh)
	for y := 0; y < sh; y++ {
		y0, y1 := y0s[y], y1s[y]
		ny := uint32(y1 - y0)
		dstRow := y * sw
		for x := 0; x < sw; x++ {
			x0, x1 := x0s[x], x1s[x]
			var sum uint32
			for yy := y0; yy < y1; yy++ {
				row := yy * stride
				for xx := x0; xx < x1; xx++ {
					sum += uint32(pix[row+xx])
				}
			}
			gray[dstRow+x] = uint8(sum / (ny * uint32(x1-x0)))
		}
	}
	return gray, sw, sh
}

func extractInkPoints(gray []uint8, sw, sh int) (pts inkPointsSoA, rawInk int, innerPixels int) {
	satStride := sw + 1
	sat := make([]int32, (sh+1)*satStride)
	for y := 0; y < sh; y++ {
		var rowSum int32
		srcRow := y * sw
		dstRow := (y + 1) * satStride
		prevRow := y * satStride
		for x := 0; x < sw; x++ {
			rowSum += int32(gray[srcRow+x])
			sat[dstRow+x+1] = sat[prevRow+x+1] + rowSum
		}
	}

	rad := max(6, min(sw, sh)/30)
	xMin := int(math.Floor(float64(sw) * 0.05))
	xMax := int(math.Ceil(float64(sw) * 0.95))
	yMin := int(math.Floor(float64(sh) * 0.05))
	yMax := int(math.Ceil(float64(sh) * 0.95))
	cx2 := sw - 1
	cy2 := sh - 1

	var allDX, allDY []int32
	for y := yMin; y < yMax; y++ {
		ry0 := max(0, y-rad)
		ry1 := min(sh, y+rad+1)
		dy2 := int32(2*y - cy2)
		rowOff := y * sw
		satR0 := ry0 * satStride
		satR1 := ry1 * satStride
		rows := int32(ry1 - ry0)
		for x := xMin; x < xMax; x++ {
			innerPixels++
			val := int32(gray[rowOff+x])
			if val >= 210 {
				continue
			}
			rx0 := max(0, x-rad)
			rx1 := min(sw, x+rad+1)
			area := rows * int32(rx1-rx0)
			sum := sat[satR1+rx1] - sat[satR0+rx1] - sat[satR1+rx0] + sat[satR0+rx0]
			bg := sum / area
			if bg-val > 25 {
				rawInk++
				allDX = append(allDX, int32(2*x-cx2))
				allDY = append(allDY, dy2)
			}
		}
	}

	if len(allDX) <= deskewMaxInkPoints {
		return inkPointsSoA{dx: allDX, dy: allDY}, rawInk, innerPixels
	}
	// Uniformly stride-sample to cap compute cost while preserving spatial coverage.
	pts.dx = make([]int32, deskewMaxInkPoints)
	pts.dy = make([]int32, deskewMaxInkPoints)
	step := float64(len(allDX)) / float64(deskewMaxInkPoints)
	maxIdx := len(allDX) - 1
	for i := 0; i < deskewMaxInkPoints; i++ {
		idx := int(float64(i) * step)
		if idx > maxIdx {
			idx = maxIdx
		}
		pts.dx[i] = allDX[idx]
		pts.dy[i] = allDY[idx]
	}
	return pts, rawInk, innerPixels
}

func projectionEnergy(proj []int32) float64 {
	n := len(proj)
	if n == 0 {
		return 0
	}
	var sum float64
	if n == 1 {
		v := float64(proj[0]) * 4
		return v * v
	}
	// i = 0
	v0 := float64(3*proj[0] + proj[1])
	sum += v0 * v0
	for i := 1; i < n-1; i++ {
		v := float64(proj[i-1] + 2*proj[i] + proj[i+1])
		sum += v * v
	}
	// i = n - 1
	vn := float64(proj[n-2] + 3*proj[n-1])
	sum += vn * vn
	return sum
}

func evalProjectionScores(pts inkPointsSoA, angleDeg float64, maxRadius int, hProj, vProj []int32) (eh, ev float64) {
	clear(hProj)
	clear(vProj)
	rad := angleDeg * math.Pi / 180.0
	// Points are scaled by 2x, so (dx*cFix + dy*sFix + (1<<16)) >> 17 rounds to nearest integer bin.
	cFix := int32(math.Round(math.Cos(rad) * 65536.0))
	sFix := int32(math.Round(math.Sin(rad) * 65536.0))
	offset := int32(maxRadius)
	maxBin := int32(len(hProj) - 1)
	dx := pts.dx
	dy := pts.dy
	const bias = int32(1 << 16)
	for i := range dx {
		x := dx[i]
		y := dy[i]
		vi := ((x*cFix + y*sFix + bias) >> 17) + offset
		hi := ((-x*sFix + y*cFix + bias) >> 17) + offset
		if uint32(vi) <= uint32(maxBin) {
			vProj[vi]++
		}
		if uint32(hi) <= uint32(maxBin) {
			hProj[hi]++
		}
	}
	return projectionEnergy(hProj), projectionEnergy(vProj)
}

func evalProjectionSingle(pts inkPointsSoA, angleDeg float64, maxRadius int, useHoriz bool, proj []int32) float64 {
	clear(proj)
	rad := angleDeg * math.Pi / 180.0
	cFix := int32(math.Round(math.Cos(rad) * 65536.0))
	sFix := int32(math.Round(math.Sin(rad) * 65536.0))
	offset := int32(maxRadius)
	maxBin := int32(len(proj) - 1)
	dx := pts.dx
	dy := pts.dy
	const bias = int32(1 << 16)
	if useHoriz {
		for i := range dx {
			hi := ((-dx[i]*sFix + dy[i]*cFix + bias) >> 17) + offset
			if uint32(hi) <= uint32(maxBin) {
				proj[hi]++
			}
		}
	} else {
		for i := range dx {
			vi := ((dx[i]*cFix + dy[i]*sFix + bias) >> 17) + offset
			if uint32(vi) <= uint32(maxBin) {
				proj[vi]++
			}
		}
	}
	return projectionEnergy(proj)
}

func medianF64(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := slices.Clone(vals)
	slices.Sort(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid]
	}
	return (cp[mid-1] + cp[mid]) / 2.0
}

func estimateSkewFromGray(gray []uint8, sw, sh int, opts DeskewOptions) DeskewResult {
	pts, rawInk, innerPixels := extractInkPoints(gray, sw, sh)
	nPts := len(pts.dx)
	if nPts < deskewMinInkPoints || innerPixels == 0 || float64(rawInk)/float64(innerPixels) < deskewMinInkRatio {
		return DeskewResult{InkPoints: nPts}
	}

	maxRadius := int(math.Ceil(math.Hypot(float64(sw), float64(sh))/2.0)) + 2
	bufLen := maxRadius*2 + 1
	hProj := make([]int32, bufLen)
	vProj := make([]int32, bufLen)

	// Stage 1: coarse search at 0.5 deg step.
	const coarseStep = 0.5
	capCoarse := int(opts.MaxAngle*4) + 2
	coarseAngles := make([]float64, 0, capCoarse)
	coarseH := make([]float64, 0, capCoarse)
	coarseV := make([]float64, 0, capCoarse)
	for a := -opts.MaxAngle; a <= opts.MaxAngle+1e-9; a += coarseStep {
		if a > opts.MaxAngle {
			a = opts.MaxAngle
		}
		eh, ev := evalProjectionScores(pts, a, maxRadius, hProj, vProj)
		coarseAngles = append(coarseAngles, a)
		coarseH = append(coarseH, eh)
		coarseV = append(coarseV, ev)
	}

	medH := medianF64(coarseH)
	medV := medianF64(coarseV)
	if medH <= 0 {
		medH = 1
	}
	if medV <= 0 {
		medV = 1
	}

	coarseBest := 0.0
	coarseScore := -1.0
	useHoriz := true
	for i, a := range coarseAngles {
		nh := coarseH[i] / medH
		nv := coarseV[i] / medV
		if nh >= nv {
			if nh > coarseScore {
				coarseScore = nh
				coarseBest = a
				useHoriz = true
			}
		} else {
			if nv > coarseScore {
				coarseScore = nv
				coarseBest = a
				useHoriz = false
			}
		}
	}

	// Stage 2: fine search around coarseBest at 0.05 deg step (chosen axis only).
	const fineStep = 0.05
	fMin := max(-opts.MaxAngle, coarseBest-0.6)
	fMax := min(opts.MaxAngle, coarseBest+0.6)
	bestAngle := coarseBest
	bestConf := coarseScore
	med := medV
	projBuf := vProj
	if useHoriz {
		med = medH
		projBuf = hProj
	}
	for a := fMin; a <= fMax+1e-9; a += fineStep {
		if a > fMax {
			a = fMax
		}
		e := evalProjectionSingle(pts, a, maxRadius, useHoriz, projBuf)
		norm := e / med
		if norm > bestConf {
			bestConf = norm
			bestAngle = a
		}
	}

	if math.Abs(bestAngle) < 1e-6 {
		bestAngle = 0
	}

	applied := true
	if bestConf < deskewMinConfidence {
		applied = false
	} else if math.Abs(bestAngle) >= opts.MaxAngle-0.05 && bestConf < deskewEdgeConfidence {
		applied = false
	} else if math.Abs(bestAngle) < opts.MinAngle {
		applied = false
	}

	return DeskewResult{
		Angle:      bestAngle,
		Applied:    applied,
		Confidence: bestConf,
		InkPoints:  nPts,
	}
}

// EstimateSkew estimates the dominant clockwise skew angle of text lines in img.
// It supports both horizontal and vertical layouts as well as two-page spreads.
func EstimateSkew(img *image.RGBA, opts DeskewOptions) DeskewResult {
	opts = opts.normalized()
	if img == nil {
		return DeskewResult{}
	}
	gray, sw, sh := downsampleGray(img, deskewMaxLongEdge)
	if sw == 0 || sh == 0 {
		return DeskewResult{}
	}
	return estimateSkewFromGray(gray, sw, sh, opts)
}

// estimateSkewGrayPlane estimates skew directly from an 8-bit luminance plane (e.g. *image.Gray or YCbCr.Y).
func estimateSkewGrayPlane(pix []uint8, stride, w, h int, opts DeskewOptions) DeskewResult {
	opts = opts.normalized()
	gray, sw, sh := downsampleGrayPlane(pix, stride, w, h, deskewMaxLongEdge)
	if sw == 0 || sh == 0 {
		return DeskewResult{}
	}
	return estimateSkewFromGray(gray, sw, sh, opts)
}

// interiorSpan returns the half-open x range [xLo, xHi) where the Q16 DDA ray stays strictly
// inside [0, w-1) x [0, h-1) so bilinear loads need zero bounds checks.
func interiorSpan(w int, sx0, sy0, dxS, dyS, maxX, maxY int64) (int, int) {
	lo := 0
	hi := w
	if dxS > 0 {
		if sx0 < 0 {
			lo = max(lo, int((-sx0+dxS-1)/dxS))
		}
		if sx0 >= maxX {
			return 0, 0
		}
		hi = min(hi, int((maxX-1-sx0)/dxS)+1)
	} else if dxS < 0 {
		adx := -dxS
		if sx0 >= maxX {
			lo = max(lo, int((sx0-(maxX-1)+adx-1)/adx))
		}
		if sx0 < 0 {
			return 0, 0
		}
		hi = min(hi, int(sx0/adx)+1)
	} else {
		if sx0 < 0 || sx0 >= maxX {
			return 0, 0
		}
	}

	if dyS > 0 {
		if sy0 < 0 {
			lo = max(lo, int((-sy0+dyS-1)/dyS))
		}
		if sy0 >= maxY {
			return 0, 0
		}
		hi = min(hi, int((maxY-1-sy0)/dyS)+1)
	} else if dyS < 0 {
		ady := -dyS
		if sy0 >= maxY {
			lo = max(lo, int((sy0-(maxY-1)+ady-1)/ady))
		}
		if sy0 < 0 {
			return 0, 0
		}
		hi = min(hi, int(sy0/ady)+1)
	} else {
		if sy0 < 0 || sy0 >= maxY {
			return 0, 0
		}
	}

	if lo >= hi {
		return 0, 0
	}
	return lo, hi
}

func sampleBilinearBorderRGBA(pix []uint8, stride, ox, oy, w, h, x0, y0 int, fx, fy int32) (r, g, b uint8) {
	get := func(x, y int) (int32, int32, int32) {
		if uint(x) >= uint(w) || uint(y) >= uint(h) {
			return 255, 255, 255
		}
		i := (oy+y)*stride + ox + x*4
		return int32(pix[i]), int32(pix[i+1]), int32(pix[i+2])
	}
	r00, g00, b00 := get(x0, y0)
	r10, g10, b10 := get(x0+1, y0)
	r01, g01, b01 := get(x0, y0+1)
	r11, g11, b11 := get(x0+1, y0+1)
	ifx := 256 - fx
	ify := 256 - fy
	rt := r00*ifx + r10*fx
	rb := r01*ifx + r11*fx
	gt := g00*ifx + g10*fx
	gb := g01*ifx + g11*fx
	bt := b00*ifx + b10*fx
	bb := b01*ifx + b11*fx
	return uint8((rt*ify + rb*fy + 32768) >> 16),
		uint8((gt*ify + gb*fy + 32768) >> 16),
		uint8((bt*ify + bb*fy + 32768) >> 16)
}

func sampleBilinearBorderGray(pix []uint8, stride, w, h, x0, y0 int, fx, fy int32) uint8 {
	get := func(x, y int) int32 {
		if uint(x) >= uint(w) || uint(y) >= uint(h) {
			return 255
		}
		return int32(pix[y*stride+x])
	}
	p00 := get(x0, y0)
	p10 := get(x0+1, y0)
	p01 := get(x0, y0+1)
	p11 := get(x0+1, y0+1)
	ifx := 256 - fx
	ify := 256 - fy
	top := p00*ifx + p10*fx
	bot := p01*ifx + p11*fx
	return uint8((top*ify + bot*fy + 32768) >> 16)
}

// RotateRGBA rotates src counter-clockwise by angleDeg (undoing a clockwise skew)
// around the image center while preserving dimensions. Out-of-bounds areas are
// filled with white (255, 255, 255, 255).
func RotateRGBA(src *image.RGBA, angleDeg float64) *image.RGBA {
	if src == nil || angleDeg == 0 {
		return src
	}
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	dst := image.NewRGBA(image.Rect(0, 0, w, h))
	if w <= 0 || h <= 0 {
		return dst
	}

	const q = 65536.0
	rad := angleDeg * math.Pi / 180.0
	c := math.Cos(rad)
	s := math.Sin(rad)
	cFix := int64(math.Round(c * q))
	sFix := int64(math.Round(s * q))
	cx := float64(w-1) / 2.0
	cy := float64(h-1) / 2.0
	maxX := int64(w-1) << 16
	maxY := int64(h-1) << 16
	limXLow := int64(-1 << 16)
	limYLow := int64(-1 << 16)
	limXHigh := int64(w) << 16
	limYHigh := int64(h) << 16

	srcOx := (b.Min.X - src.Rect.Min.X) * 4
	srcOy := b.Min.Y - src.Rect.Min.Y
	srcStride := src.Stride
	srcPix := src.Pix
	dstStride := dst.Stride
	dstPix := dst.Pix

	for y := 0; y < h; y++ {
		dyp := float64(y) - cy
		sx0 := int64(math.Round((cx - cx*c - dyp*s) * q))
		sy0 := int64(math.Round((cy - cx*s + dyp*c) * q))
		xLo, xHi := interiorSpan(w, sx0, sy0, cFix, sFix, maxX, maxY)
		dstRow := y * dstStride

		// Left boundary segment.
		sx, sy := sx0, sy0
		for x := 0; x < xLo; x++ {
			di := dstRow + x*4
			if sx <= limXLow || sx >= limXHigh || sy <= limYLow || sy >= limYHigh {
				dstPix[di] = 255
				dstPix[di+1] = 255
				dstPix[di+2] = 255
				dstPix[di+3] = 255
			} else {
				x0 := int(sx >> 16)
				y0 := int(sy >> 16)
				fx := int32((sx >> 8) & 0xFF)
				fy := int32((sy >> 8) & 0xFF)
				r, g, bl := sampleBilinearBorderRGBA(srcPix, srcStride, srcOx, srcOy, w, h, x0, y0, fx, fy)
				dstPix[di] = r
				dstPix[di+1] = g
				dstPix[di+2] = bl
				dstPix[di+3] = 255
			}
			sx += cFix
			sy += sFix
		}

		// Interior fast loop: zero bounds checks, pure integer bilinear.
		for x := xLo; x < xHi; x++ {
			x0 := int(sx >> 16)
			y0 := int(sy >> 16)
			fx := int32((sx >> 8) & 0xFF)
			fy := int32((sy >> 8) & 0xFF)
			ifx := 256 - fx
			ify := 256 - fy
			i0 := (srcOy+y0)*srcStride + srcOx + x0*4
			i1 := i0 + srcStride
			rt := int32(srcPix[i0])*ifx + int32(srcPix[i0+4])*fx
			rb := int32(srcPix[i1])*ifx + int32(srcPix[i1+4])*fx
			gt := int32(srcPix[i0+1])*ifx + int32(srcPix[i0+5])*fx
			gb := int32(srcPix[i1+1])*ifx + int32(srcPix[i1+5])*fx
			bt := int32(srcPix[i0+2])*ifx + int32(srcPix[i0+6])*fx
			bb := int32(srcPix[i1+2])*ifx + int32(srcPix[i1+6])*fx
			di := dstRow + x*4
			dstPix[di] = uint8((rt*ify + rb*fy + 32768) >> 16)
			dstPix[di+1] = uint8((gt*ify + gb*fy + 32768) >> 16)
			dstPix[di+2] = uint8((bt*ify + bb*fy + 32768) >> 16)
			dstPix[di+3] = 255
			sx += cFix
			sy += sFix
		}

		// Right boundary segment.
		for x := xHi; x < w; x++ {
			di := dstRow + x*4
			if sx <= limXLow || sx >= limXHigh || sy <= limYLow || sy >= limYHigh {
				dstPix[di] = 255
				dstPix[di+1] = 255
				dstPix[di+2] = 255
				dstPix[di+3] = 255
			} else {
				x0 := int(sx >> 16)
				y0 := int(sy >> 16)
				fx := int32((sx >> 8) & 0xFF)
				fy := int32((sy >> 8) & 0xFF)
				r, g, bl := sampleBilinearBorderRGBA(srcPix, srcStride, srcOx, srcOy, w, h, x0, y0, fx, fy)
				dstPix[di] = r
				dstPix[di+1] = g
				dstPix[di+2] = bl
				dstPix[di+3] = 255
			}
			sx += cFix
			sy += sFix
		}
	}
	return dst
}

// rotateRGBAToBGR fuses counter-clockwise rotation with packed 24-bit BGR output (zero RGBA dst alloc).
func rotateRGBAToBGR(src *image.RGBA, angleDeg float64) []byte {
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	bgr := make([]byte, w*h*3)
	if w <= 0 || h <= 0 {
		return bgr
	}

	const q = 65536.0
	rad := angleDeg * math.Pi / 180.0
	c := math.Cos(rad)
	s := math.Sin(rad)
	cFix := int64(math.Round(c * q))
	sFix := int64(math.Round(s * q))
	cx := float64(w-1) / 2.0
	cy := float64(h-1) / 2.0
	maxX := int64(w-1) << 16
	maxY := int64(h-1) << 16
	limXLow := int64(-1 << 16)
	limYLow := int64(-1 << 16)
	limXHigh := int64(w) << 16
	limYHigh := int64(h) << 16

	srcOx := (b.Min.X - src.Rect.Min.X) * 4
	srcOy := b.Min.Y - src.Rect.Min.Y
	srcStride := src.Stride
	srcPix := src.Pix

	for y := 0; y < h; y++ {
		dyp := float64(y) - cy
		sx0 := int64(math.Round((cx - cx*c - dyp*s) * q))
		sy0 := int64(math.Round((cy - cx*s + dyp*c) * q))
		xLo, xHi := interiorSpan(w, sx0, sy0, cFix, sFix, maxX, maxY)
		dstRow := y * w * 3

		sx, sy := sx0, sy0
		for x := 0; x < xLo; x++ {
			di := dstRow + x*3
			if sx <= limXLow || sx >= limXHigh || sy <= limYLow || sy >= limYHigh {
				bgr[di] = 255
				bgr[di+1] = 255
				bgr[di+2] = 255
			} else {
				x0 := int(sx >> 16)
				y0 := int(sy >> 16)
				fx := int32((sx >> 8) & 0xFF)
				fy := int32((sy >> 8) & 0xFF)
				r, g, bl := sampleBilinearBorderRGBA(srcPix, srcStride, srcOx, srcOy, w, h, x0, y0, fx, fy)
				bgr[di] = bl
				bgr[di+1] = g
				bgr[di+2] = r
			}
			sx += cFix
			sy += sFix
		}

		for x := xLo; x < xHi; x++ {
			x0 := int(sx >> 16)
			y0 := int(sy >> 16)
			fx := int32((sx >> 8) & 0xFF)
			fy := int32((sy >> 8) & 0xFF)
			ifx := 256 - fx
			ify := 256 - fy
			i0 := (srcOy+y0)*srcStride + srcOx + x0*4
			i1 := i0 + srcStride
			rt := int32(srcPix[i0])*ifx + int32(srcPix[i0+4])*fx
			rb := int32(srcPix[i1])*ifx + int32(srcPix[i1+4])*fx
			gt := int32(srcPix[i0+1])*ifx + int32(srcPix[i0+5])*fx
			gb := int32(srcPix[i1+1])*ifx + int32(srcPix[i1+5])*fx
			bt := int32(srcPix[i0+2])*ifx + int32(srcPix[i0+6])*fx
			bb := int32(srcPix[i1+2])*ifx + int32(srcPix[i1+6])*fx
			di := dstRow + x*3
			bgr[di] = uint8((bt*ify + bb*fy + 32768) >> 16)
			bgr[di+1] = uint8((gt*ify + gb*fy + 32768) >> 16)
			bgr[di+2] = uint8((rt*ify + rb*fy + 32768) >> 16)
			sx += cFix
			sy += sFix
		}

		for x := xHi; x < w; x++ {
			di := dstRow + x*3
			if sx <= limXLow || sx >= limXHigh || sy <= limYLow || sy >= limYHigh {
				bgr[di] = 255
				bgr[di+1] = 255
				bgr[di+2] = 255
			} else {
				x0 := int(sx >> 16)
				y0 := int(sy >> 16)
				fx := int32((sx >> 8) & 0xFF)
				fy := int32((sy >> 8) & 0xFF)
				r, g, bl := sampleBilinearBorderRGBA(srcPix, srcStride, srcOx, srcOy, w, h, x0, y0, fx, fy)
				bgr[di] = bl
				bgr[di+1] = g
				bgr[di+2] = r
			}
			sx += cFix
			sy += sFix
		}
	}
	return bgr
}

// rotateGrayToBGR rotates a 1-channel grayscale buffer and packs directly into 24-bit BGR.
// When outW != w or outH != h, rotation and resize are fused into a single pass.
func rotateGrayToBGR(pix []uint8, stride, w, h, outW, outH int, angleDeg float64) []byte {
	bgr := make([]byte, outW*outH*3)
	if w <= 0 || h <= 0 || outW <= 0 || outH <= 0 {
		return bgr
	}

	const q = 65536.0
	rad := angleDeg * math.Pi / 180.0
	c := math.Cos(rad)
	s := math.Sin(rad)
	scaleX := float64(w) / float64(outW)
	scaleY := float64(h) / float64(outH)
	dxS := int64(math.Round(scaleX * c * q))
	dyS := int64(math.Round(scaleX * s * q))
	cx := float64(w-1) / 2.0
	cy := float64(h-1) / 2.0
	maxX := int64(w-1) << 16
	maxY := int64(h-1) << 16
	limXLow := int64(-1 << 16)
	limYLow := int64(-1 << 16)
	limXHigh := int64(w) << 16
	limYHigh := int64(h) << 16

	for y := 0; y < outH; y++ {
		oy := float64(y)
		if outH != h {
			oy = (float64(y)+0.5)*scaleY - 0.5
		}
		ox0 := 0.0
		if outW != w {
			ox0 = 0.5*scaleX - 0.5
		}
		dyp := oy - cy
		dxp0 := ox0 - cx
		sx0 := int64(math.Round((cx + dxp0*c - dyp*s) * q))
		sy0 := int64(math.Round((cy + dxp0*s + dyp*c) * q))
		xLo, xHi := interiorSpan(outW, sx0, sy0, dxS, dyS, maxX, maxY)
		dstRow := y * outW * 3

		sx, sy := sx0, sy0
		for x := 0; x < xLo; x++ {
			di := dstRow + x*3
			var v uint8 = 255
			if sx > limXLow && sx < limXHigh && sy > limYLow && sy < limYHigh {
				v = sampleBilinearBorderGray(pix, stride, w, h, int(sx>>16), int(sy>>16), int32((sx>>8)&0xFF), int32((sy>>8)&0xFF))
			}
			bgr[di] = v
			bgr[di+1] = v
			bgr[di+2] = v
			sx += dxS
			sy += dyS
		}

		for x := xLo; x < xHi; x++ {
			x0 := int(sx >> 16)
			y0 := int(sy >> 16)
			fx := int32((sx >> 8) & 0xFF)
			fy := int32((sy >> 8) & 0xFF)
			ifx := 256 - fx
			ify := 256 - fy
			i0 := y0*stride + x0
			i1 := i0 + stride
			top := int32(pix[i0])*ifx + int32(pix[i0+1])*fx
			bot := int32(pix[i1])*ifx + int32(pix[i1+1])*fx
			v := uint8((top*ify + bot*fy + 32768) >> 16)
			di := dstRow + x*3
			bgr[di] = v
			bgr[di+1] = v
			bgr[di+2] = v
			sx += dxS
			sy += dyS
		}

		for x := xHi; x < outW; x++ {
			di := dstRow + x*3
			var v uint8 = 255
			if sx > limXLow && sx < limXHigh && sy > limYLow && sy < limYHigh {
				v = sampleBilinearBorderGray(pix, stride, w, h, int(sx>>16), int(sy>>16), int32((sx>>8)&0xFF), int32((sy>>8)&0xFF))
			}
			bgr[di] = v
			bgr[di+1] = v
			bgr[di+2] = v
			sx += dxS
			sy += dyS
		}
	}
	return bgr
}

// DeskewRGBA detects skew and rotates src only if the confidence and angle guards pass.
func DeskewRGBA(src *image.RGBA, opts DeskewOptions) (*image.RGBA, DeskewResult) {
	t0 := time.Now()
	dr := EstimateSkew(src, opts)
	dr.EstimateMS = float64(time.Since(t0).Nanoseconds()) / 1e6
	if !dr.Applied {
		return src, dr
	}
	t1 := time.Now()
	out := RotateRGBA(src, dr.Angle)
	dr.RotateMS = float64(time.Since(t1).Nanoseconds()) / 1e6
	return out, dr
}
