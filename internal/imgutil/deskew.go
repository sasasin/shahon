package imgutil

import (
	"image"
	"math"
	"slices"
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
	Applied    bool    // true if RotateRGBA was applied
	Confidence float64 // normalized projection energy peak ratio
	InkPoints  int     // number of ink points used for estimation
}

type inkPoint struct {
	dx, dy float64
}

func downsampleGray(src *image.RGBA, maxLongEdge int) (gray []uint8, sw, sh int) {
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	if w <= 0 || h <= 0 {
		return nil, 0, 0
	}
	longEdge := max(w, h)
	if longEdge <= maxLongEdge {
		sw, sh = w, h
	} else {
		scale := float64(maxLongEdge) / float64(longEdge)
		sw = max(1, int(math.Round(float64(w)*scale)))
		sh = max(1, int(math.Round(float64(h)*scale)))
	}
	gray = make([]uint8, sw*sh)
	sxScale := float64(w) / float64(sw)
	syScale := float64(h) / float64(sh)
	for y := 0; y < sh; y++ {
		y0 := int(float64(y) * syScale)
		y1 := int(math.Ceil(float64(y+1) * syScale))
		if y1 <= y0 {
			y1 = y0 + 1
		}
		if y1 > h {
			y1 = h
		}
		for x := 0; x < sw; x++ {
			x0 := int(float64(x) * sxScale)
			x1 := int(math.Ceil(float64(x+1) * sxScale))
			if x1 <= x0 {
				x1 = x0 + 1
			}
			if x1 > w {
				x1 = w
			}
			var sum uint64
			var cnt uint64
			for yy := y0; yy < y1; yy++ {
				row := (b.Min.Y+yy-src.Rect.Min.Y)*src.Stride + (b.Min.X-src.Rect.Min.X)*4
				for xx := x0; xx < x1; xx++ {
					i := row + xx*4
					r := uint64(src.Pix[i])
					g := uint64(src.Pix[i+1])
					bl := uint64(src.Pix[i+2])
					sum += (77*r + 150*g + 29*bl) >> 8
					cnt++
				}
			}
			if cnt > 0 {
				gray[y*sw+x] = uint8(sum / cnt)
			}
		}
	}
	return gray, sw, sh
}

func extractInkPoints(gray []uint8, sw, sh int) (pts []inkPoint, rawInk int, innerPixels int) {
	satStride := sw + 1
	sat := make([]int64, (sh+1)*satStride)
	for y := 0; y < sh; y++ {
		var rowSum int64
		srcRow := y * sw
		dstRow := (y + 1) * satStride
		prevRow := y * satStride
		for x := 0; x < sw; x++ {
			rowSum += int64(gray[srcRow+x])
			sat[dstRow+x+1] = sat[prevRow+x+1] + rowSum
		}
	}

	rad := max(6, min(sw, sh)/30)
	xMin := int(math.Floor(float64(sw) * 0.05))
	xMax := int(math.Ceil(float64(sw) * 0.95))
	yMin := int(math.Floor(float64(sh) * 0.05))
	yMax := int(math.Ceil(float64(sh) * 0.95))
	cx := float64(sw-1) / 2.0
	cy := float64(sh-1) / 2.0

	var all []inkPoint
	for y := yMin; y < yMax; y++ {
		ry0 := max(0, y-rad)
		ry1 := min(sh, y+rad+1)
		rowOff := y * sw
		for x := xMin; x < xMax; x++ {
			innerPixels++
			rx0 := max(0, x-rad)
			rx1 := min(sw, x+rad+1)
			area := int64((rx1 - rx0) * (ry1 - ry0))
			sum := sat[ry1*satStride+rx1] - sat[ry0*satStride+rx1] - sat[ry1*satStride+rx0] + sat[ry0*satStride+rx0]
			bg := int(sum / area)
			val := int(gray[rowOff+x])
			if bg-val > 25 && val < 210 {
				rawInk++
				all = append(all, inkPoint{
					dx: float64(x) - cx,
					dy: float64(y) - cy,
				})
			}
		}
	}

	if len(all) <= deskewMaxInkPoints {
		return all, rawInk, innerPixels
	}
	// Uniformly stride-sample to cap compute cost while preserving spatial coverage.
	pts = make([]inkPoint, 0, deskewMaxInkPoints)
	step := float64(len(all)) / float64(deskewMaxInkPoints)
	for i := 0; i < deskewMaxInkPoints; i++ {
		idx := int(float64(i) * step)
		if idx >= len(all) {
			idx = len(all) - 1
		}
		pts = append(pts, all[idx])
	}
	return pts, rawInk, innerPixels
}

func projectionEnergy(proj []int) float64 {
	n := len(proj)
	if n == 0 {
		return 0
	}
	var sum float64
	for i := 0; i < n; i++ {
		p0 := proj[i]
		pm := p0
		if i > 0 {
			pm = proj[i-1]
		}
		pp := p0
		if i+1 < n {
			pp = proj[i+1]
		}
		// Light [1, 2, 1] smoothing suppresses quantization jitter.
		v := float64(pm + 2*p0 + pp)
		sum += v * v
	}
	return sum
}

func evalProjectionScores(pts []inkPoint, angleDeg float64, maxRadius int, hProj, vProj []int) (sh, sv float64) {
	clear(hProj)
	clear(vProj)
	rad := angleDeg * math.Pi / 180.0
	c := math.Cos(rad)
	s := math.Sin(rad)
	offset := maxRadius
	maxBin := len(hProj) - 1
	for _, pt := range pts {
		// Counter-clockwise rotation by angleDeg undoes a clockwise skew.
		xp := pt.dx*c + pt.dy*s
		yp := -pt.dx*s + pt.dy*c
		vi := int(math.Round(xp)) + offset
		hi := int(math.Round(yp)) + offset
		if vi >= 0 && vi <= maxBin {
			vProj[vi]++
		}
		if hi >= 0 && hi <= maxBin {
			hProj[hi]++
		}
	}
	return projectionEnergy(hProj), projectionEnergy(vProj)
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

	pts, rawInk, innerPixels := extractInkPoints(gray, sw, sh)
	if len(pts) < deskewMinInkPoints || innerPixels == 0 || float64(rawInk)/float64(innerPixels) < deskewMinInkRatio {
		return DeskewResult{InkPoints: len(pts)}
	}

	maxRadius := int(math.Ceil(math.Hypot(float64(sw), float64(sh))/2.0)) + 2
	bufLen := maxRadius*2 + 1
	hProj := make([]int, bufLen)
	vProj := make([]int, bufLen)

	// Stage 1: coarse search at 0.5 deg step.
	const coarseStep = 0.5
	var coarseAngles []float64
	var coarseH []float64
	var coarseV []float64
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

	// Stage 2: fine search around coarseBest at 0.05 deg step.
	const fineStep = 0.05
	fMin := max(-opts.MaxAngle, coarseBest-0.6)
	fMax := min(opts.MaxAngle, coarseBest+0.6)
	bestAngle := coarseBest
	bestConf := coarseScore
	for a := fMin; a <= fMax+1e-9; a += fineStep {
		if a > fMax {
			a = fMax
		}
		eh, ev := evalProjectionScores(pts, a, maxRadius, hProj, vProj)
		var norm float64
		if useHoriz {
			norm = eh / medH
		} else {
			norm = ev / medV
		}
		if norm > bestConf {
			bestConf = norm
			bestAngle = a
		}
	}

	// Snap tiny numerical noise near zero.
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
		InkPoints:  len(pts),
	}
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

	rad := angleDeg * math.Pi / 180.0
	c := math.Cos(rad)
	s := math.Sin(rad)
	cx := float64(w-1) / 2.0
	cy := float64(h-1) / 2.0
	fw := float64(w - 1)
	fh := float64(h - 1)
	srcOx := b.Min.X - src.Rect.Min.X
	srcOy := b.Min.Y - src.Rect.Min.Y

	sample := func(x, y int) (r, g, bl float64) {
		if x < 0 || x >= w || y < 0 || y >= h {
			return 255, 255, 255
		}
		i := (srcOy+y)*src.Stride + (srcOx+x)*4
		return float64(src.Pix[i]), float64(src.Pix[i+1]), float64(src.Pix[i+2])
	}

	for y := 0; y < h; y++ {
		dyp := float64(y) - cy
		dstRow := y * dst.Stride
		for x := 0; x < w; x++ {
			dxp := float64(x) - cx
			// Inverse mapping of counter-clockwise rotation by angleDeg.
			sx := cx + dxp*c - dyp*s
			sy := cy + dxp*s + dyp*c
			di := dstRow + x*4
			if sx <= -1 || sx >= fw+1 || sy <= -1 || sy >= fh+1 {
				dst.Pix[di] = 255
				dst.Pix[di+1] = 255
				dst.Pix[di+2] = 255
				dst.Pix[di+3] = 255
				continue
			}
			x0 := int(math.Floor(sx))
			y0 := int(math.Floor(sy))
			fx := sx - float64(x0)
			fy := sy - float64(y0)
			r00, g00, b00 := sample(x0, y0)
			r10, g10, b10 := sample(x0+1, y0)
			r01, g01, b01 := sample(x0, y0+1)
			r11, g11, b11 := sample(x0+1, y0+1)

			rTop := r00*(1-fx) + r10*fx
			rBot := r01*(1-fx) + r11*fx
			gTop := g00*(1-fx) + g10*fx
			gBot := g01*(1-fx) + g11*fx
			bTop := b00*(1-fx) + b10*fx
			bBot := b01*(1-fx) + b11*fx

			dst.Pix[di] = uint8(math.Round(rTop*(1-fy) + rBot*fy))
			dst.Pix[di+1] = uint8(math.Round(gTop*(1-fy) + gBot*fy))
			dst.Pix[di+2] = uint8(math.Round(bTop*(1-fy) + bBot*fy))
			dst.Pix[di+3] = 255
		}
	}
	return dst
}

// DeskewRGBA detects skew and rotates src only if the confidence and angle guards pass.
func DeskewRGBA(src *image.RGBA, opts DeskewOptions) (*image.RGBA, DeskewResult) {
	dr := EstimateSkew(src, opts)
	if !dr.Applied {
		return src, dr
	}
	return RotateRGBA(src, dr.Angle), dr
}
