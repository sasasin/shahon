package imgutil

import (
	"image"
	"image/color"
	"math"
	"testing"
)

func fillWhite(img *image.RGBA) {
	for y := 0; y < img.Bounds().Dy(); y++ {
		for x := 0; x < img.Bounds().Dx(); x++ {
			img.SetRGBA(x, y, color.RGBA{R: 255, G: 255, B: 255, A: 255})
		}
	}
}

func drawRect(img *image.RGBA, x0, y0, x1, y1 int, c color.RGBA) {
	w, h := img.Bounds().Dx(), img.Bounds().Dy()
	for y := max(0, y0); y < min(h, y1); y++ {
		for x := max(0, x0); x < min(w, x1); x++ {
			img.SetRGBA(x, y, c)
		}
	}
}

func makeSyntheticHorizPage(w, h int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	fillWhite(img)
	ink := color.RGBA{R: 20, G: 20, B: 20, A: 255}
	for line := 0; line < 14; line++ {
		y := 120 + line*72
		for x := 100; x < w-110; x += 26 {
			if (x/26+line)%9 == 0 {
				continue
			}
			drawRect(img, x, y, x+18, y+22, ink)
		}
	}
	return img
}

func makeSyntheticVertPage(w, h int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	fillWhite(img)
	ink := color.RGBA{R: 20, G: 20, B: 20, A: 255}
	for col := 0; col < 10; col++ {
		x := 110 + col*68
		for y := 120; y < h-120; y += 26 {
			if (y/26+col)%11 == 0 {
				continue
			}
			drawRect(img, x, y, x+22, y+18, ink)
		}
	}
	return img
}

func makeSyntheticSpreadPage(w, h int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	fillWhite(img)
	ink := color.RGBA{R: 20, G: 20, B: 20, A: 255}
	for side := 0; side < 2; side++ {
		baseX := 110 + side*(w/2)
		for col := 0; col < 8; col++ {
			x := baseX + col*72
			for y := 120; y < h-120; y += 26 {
				if (y/26+col)%10 == 0 {
					continue
				}
				drawRect(img, x, y, x+22, y+18, ink)
			}
		}
	}
	return img
}

func TestEstimateSkewHorizontal(t *testing.T) {
	base := makeSyntheticHorizPage(900, 1200)
	opts := DefaultDeskewOptions()
	for _, skew := range []float64{3.5, -4.2, 7.0, 0.0} {
		// Skew clockwise by skew => RotateRGBA by -skew (since RotateRGBA is CCW).
		tilted := RotateRGBA(base, -skew)
		got := EstimateSkew(tilted, opts)
		if math.Abs(got.Angle-skew) > 0.25 {
			t.Fatalf("horiz skew=%.2f: got angle=%.2f conf=%.3f applied=%v", skew, got.Angle, got.Confidence, got.Applied)
		}
		if skew == 0.0 && got.Applied {
			t.Fatalf("horiz skew=0 should not be applied: %+v", got)
		}
		if skew != 0.0 && !got.Applied {
			t.Fatalf("horiz skew=%.2f should be applied: %+v", skew, got)
		}
	}
}

func TestEstimateSkewVertical(t *testing.T) {
	base := makeSyntheticVertPage(900, 1200)
	opts := DefaultDeskewOptions()
	for _, skew := range []float64{3.0, -5.5} {
		tilted := RotateRGBA(base, -skew)
		got := EstimateSkew(tilted, opts)
		if math.Abs(got.Angle-skew) > 0.25 || !got.Applied {
			t.Fatalf("vert skew=%.2f: got angle=%.2f conf=%.3f applied=%v", skew, got.Angle, got.Confidence, got.Applied)
		}
	}
}

func TestEstimateSkewSpread(t *testing.T) {
	base := makeSyntheticSpreadPage(1600, 1100)
	skew := 4.0
	tilted := RotateRGBA(base, -skew)
	got := EstimateSkew(tilted, DefaultDeskewOptions())
	if math.Abs(got.Angle-skew) > 0.25 || !got.Applied {
		t.Fatalf("spread skew=%.2f: got angle=%.2f conf=%.3f applied=%v", skew, got.Angle, got.Confidence, got.Applied)
	}
}

func TestEstimateSkewBlackBorderAndGradient(t *testing.T) {
	base := makeSyntheticHorizPage(900, 1200)
	// Add gentle background shading gradient before rotating.
	w, h := base.Bounds().Dx(), base.Bounds().Dy()
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			c := base.RGBAAt(x, y)
			shade := int(float64(x)/float64(w)*40 + float64(y)/float64(h)*25)
			c.R = uint8(max(0, int(c.R)-shade))
			c.G = uint8(max(0, int(c.G)-shade))
			c.B = uint8(max(0, int(c.B)-shade))
			base.SetRGBA(x, y, c)
		}
	}
	skew := -3.8
	tilted := RotateRGBA(base, -skew)
	// Add dark scan border along outer 3%.
	bw, bh := int(float64(w)*0.03), int(float64(h)*0.03)
	black := color.RGBA{R: 10, G: 10, B: 10, A: 255}
	drawRect(tilted, 0, 0, w, bh, black)
	drawRect(tilted, 0, h-bh, w, h, black)
	drawRect(tilted, 0, 0, bw, h, black)
	drawRect(tilted, w-bw, 0, w, h, black)

	got := EstimateSkew(tilted, DefaultDeskewOptions())
	if math.Abs(got.Angle-skew) > 0.35 || !got.Applied {
		t.Fatalf("border+gradient skew=%.2f: got angle=%.2f conf=%.3f applied=%v", skew, got.Angle, got.Confidence, got.Applied)
	}
}

func TestDeskewBlankAndRoundTrip(t *testing.T) {
	blank := image.NewRGBA(image.Rect(0, 0, 600, 800))
	fillWhite(blank)
	gotBlank := EstimateSkew(blank, DefaultDeskewOptions())
	if gotBlank.Applied {
		t.Fatalf("blank page should not be applied: %+v", gotBlank)
	}

	base := makeSyntheticHorizPage(900, 1200)
	tilted := RotateRGBA(base, -5.0) // +5 deg clockwise skew
	fixed, dr := DeskewRGBA(tilted, DefaultDeskewOptions())
	if !dr.Applied || math.Abs(dr.Angle-5.0) > 0.25 {
		t.Fatalf("deskew failed: %+v", dr)
	}
	after := EstimateSkew(fixed, DefaultDeskewOptions())
	if math.Abs(after.Angle) > 0.25 {
		t.Fatalf("residual skew too large: %+v", after)
	}
	// Verify corners are filled with white.
	for _, pt := range [][2]int{{0, 0}, {899, 0}, {0, 1199}, {899, 1199}} {
		c := fixed.RGBAAt(pt[0], pt[1])
		if c.R != 255 || c.G != 255 || c.B != 255 {
			t.Fatalf("corner (%d,%d) not white: %+v", pt[0], pt[1], c)
		}
	}
}

func BenchmarkDeskew(b *testing.B) {
	base := makeSyntheticHorizPage(1190, 1767)
	tilted := RotateRGBA(base, -3.5)
	opts := DefaultDeskewOptions()
	b.Run("EstimateSkew", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			_ = EstimateSkew(tilted, opts)
		}
	})
	b.Run("RotateRGBA", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			_ = RotateRGBA(tilted, 3.5)
		}
	})
	b.Run("DeskewRGBA", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			_, _ = DeskewRGBA(tilted, opts)
		}
	})
}
