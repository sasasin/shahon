package imgutil

import (
	"bytes"
	"fmt"
	"image"
	"image/draw"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
)

// LoadBGR decodes a JPEG/PNG/GIF image, applies EXIF orientation (for JPEG),
// optionally rescales by resize, and returns packed 24-bit BGR bytes matching
// Windows GDI+ PixelFormat24bppRGB byte order.
func LoadBGR(path string, resize float64) ([]byte, int, int, error) {
	bgr, w, h, _, _, err := LoadBGRWithOrigSize(path, resize)
	return bgr, w, h, err
}

// LoadBGRWithOrigSize decodes a JPEG/PNG/GIF image, applies EXIF orientation (for JPEG),
// optionally rescales by resize, and returns packed 24-bit BGR bytes along with both
// the resized dimensions and the oriented pre-resize dimensions.
func LoadBGRWithOrigSize(path string, resize float64) ([]byte, int, int, int, int, error) {
	bgr, w, h, origW, origH, _, err := LoadBGRWithOptions(path, resize, false, DeskewOptions{})
	return bgr, w, h, origW, origH, err
}

// LoadBGRWithOptions decodes a JPEG/PNG/GIF image, applies EXIF orientation (for JPEG),
// optionally deskews before resizing, rescales by resize, and returns packed 24-bit BGR bytes
// along with resized/oriented dimensions and deskew metadata.
func LoadBGRWithOptions(path string, resize float64, deskew bool, deskewOpts DeskewOptions) ([]byte, int, int, int, int, DeskewResult, error) {
	var dr DeskewResult
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, 0, 0, 0, 0, dr, err
	}
	img, format, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, 0, 0, 0, 0, dr, fmt.Errorf("decode image %s: %w", path, err)
	}
	orient := 1
	if format == "jpeg" {
		orient = ReadJPEGOrientation(bytes.NewReader(data))
	}

	rgba := ApplyOrientation(img, orient)
	if deskew {
		rgba, dr = DeskewRGBA(rgba, deskewOpts)
	}
	origW, origH := rgba.Bounds().Dx(), rgba.Bounds().Dy()
	w, h := origW, origH
	if resize > 0 && resize != 1.0 {
		newW := max(1, int(float64(w)*resize))
		newH := max(1, int(float64(h)*resize))
		if newW != w || newH != h {
			rgba = ResizeBilinear(rgba, newW, newH)
			w, h = newW, newH
		}
	}

	bgr := make([]byte, w*h*3)
	for y := 0; y < h; y++ {
		srcOff := y * rgba.Stride
		dstOff := y * w * 3
		for x := 0; x < w; x++ {
			r := rgba.Pix[srcOff+x*4+0]
			g := rgba.Pix[srcOff+x*4+1]
			b := rgba.Pix[srcOff+x*4+2]
			// GDI+ PixelFormat24bppRGB stores bytes in BGR order.
			bgr[dstOff+x*3+0] = b
			bgr[dstOff+x*3+1] = g
			bgr[dstOff+x*3+2] = r
		}
	}
	return bgr, w, h, origW, origH, dr, nil
}

// ReadImageSize reads the oriented image dimensions without full pixel decoding.
func ReadImageSize(path string) (int, int, error) {
	f, err := os.Open(path)
	if err != nil {
		return 0, 0, err
	}
	defer f.Close()

	cfg, format, err := image.DecodeConfig(f)
	if err != nil {
		return 0, 0, fmt.Errorf("decode image config %s: %w", path, err)
	}
	w, h := cfg.Width, cfg.Height
	if format == "jpeg" {
		if _, err := f.Seek(0, 0); err == nil {
			if orient := ReadJPEGOrientation(f); orient >= 5 && orient <= 8 {
				w, h = h, w
			}
		}
	}
	return w, h, nil
}

// ApplyOrientation converts img to *image.RGBA and applies EXIF orientation (1..8).
func ApplyOrientation(img image.Image, orient int) *image.RGBA {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	src := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.Draw(src, src.Bounds(), img, b.Min, draw.Src)

	if orient <= 1 || orient > 8 {
		return src
	}

	outW, outH := w, h
	if orient >= 5 {
		outW, outH = h, w
	}
	dst := image.NewRGBA(image.Rect(0, 0, outW, outH))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			var dx, dy int
			switch orient {
			case 2: // flip X
				dx, dy = w-1-x, y
			case 3: // rotate 180
				dx, dy = w-1-x, h-1-y
			case 4: // flip Y
				dx, dy = x, h-1-y
			case 5: // transpose
				dx, dy = y, x
			case 6: // rotate 90 CW
				dx, dy = h-1-y, x
			case 7: // transverse
				dx, dy = h-1-y, w-1-x
			case 8: // rotate 270 CW
				dx, dy = y, w-1-x
			}
			si := y*src.Stride + x*4
			di := dy*dst.Stride + dx*4
			copy(dst.Pix[di:di+4], src.Pix[si:si+4])
		}
	}
	return dst
}

// ResizeBilinear rescales an RGBA image using bilinear interpolation.
func ResizeBilinear(src *image.RGBA, newW, newH int) *image.RGBA {
	sw, sh := src.Bounds().Dx(), src.Bounds().Dy()
	dst := image.NewRGBA(image.Rect(0, 0, newW, newH))
	scaleX := float64(sw) / float64(newW)
	scaleY := float64(sh) / float64(newH)

	for y := 0; y < newH; y++ {
		sy := (float64(y)+0.5)*scaleY - 0.5
		if sy < 0 {
			sy = 0
		} else if sy > float64(sh-1) {
			sy = float64(sh - 1)
		}
		y0 := int(math.Floor(sy))
		y1 := min(y0+1, sh-1)
		dy := sy - float64(y0)
		for x := 0; x < newW; x++ {
			sx := (float64(x)+0.5)*scaleX - 0.5
			if sx < 0 {
				sx = 0
			} else if sx > float64(sw-1) {
				sx = float64(sw - 1)
			}
			x0 := int(math.Floor(sx))
			x1 := min(x0+1, sw-1)
			dx := sx - float64(x0)

			i00 := y0*src.Stride + x0*4
			i01 := y0*src.Stride + x1*4
			i10 := y1*src.Stride + x0*4
			i11 := y1*src.Stride + x1*4
			di := y*dst.Stride + x*4
			for c := 0; c < 4; c++ {
				top := float64(src.Pix[i00+c])*(1-dx) + float64(src.Pix[i01+c])*dx
				bot := float64(src.Pix[i10+c])*(1-dx) + float64(src.Pix[i11+c])*dx
				v := top*(1-dy) + bot*dy
				dst.Pix[di+c] = uint8(math.Round(v))
			}
		}
	}
	return dst
}
