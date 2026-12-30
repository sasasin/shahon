package imgutil

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"time"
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

func grayToBGR(pix []uint8, stride, w, h int) []byte {
	bgr := make([]byte, w*h*3)
	for y := 0; y < h; y++ {
		srcRow := y * stride
		dstRow := y * w * 3
		for x := 0; x < w; x++ {
			v := pix[srcRow+x]
			bgr[dstRow+x*3] = v
			bgr[dstRow+x*3+1] = v
			bgr[dstRow+x*3+2] = v
		}
	}
	return bgr
}

func resizeGrayToBGR(pix []uint8, stride, w, h, newW, newH int) []byte {
	bgr := make([]byte, newW*newH*3)
	scaleX := float64(w) / float64(newW)
	scaleY := float64(h) / float64(newH)
	x0s := make([]int, newW)
	x1s := make([]int, newW)
	dxs := make([]int32, newW)
	for x := 0; x < newW; x++ {
		sx := (float64(x)+0.5)*scaleX - 0.5
		if sx < 0 {
			sx = 0
		} else if sx > float64(w-1) {
			sx = float64(w - 1)
		}
		x0 := int(sx)
		x0s[x] = x0
		x1s[x] = min(x0+1, w-1)
		dxs[x] = int32(math.Round((sx - float64(x0)) * 256.0))
	}
	for y := 0; y < newH; y++ {
		sy := (float64(y)+0.5)*scaleY - 0.5
		if sy < 0 {
			sy = 0
		} else if sy > float64(h-1) {
			sy = float64(h - 1)
		}
		y0 := int(sy)
		y1 := min(y0+1, h-1)
		dy := int32(math.Round((sy - float64(y0)) * 256.0))
		idy := 256 - dy
		r0 := y0 * stride
		r1 := y1 * stride
		dstRow := y * newW * 3
		for x := 0; x < newW; x++ {
			dx := dxs[x]
			idx := 256 - dx
			x0, x1 := x0s[x], x1s[x]
			top := int32(pix[r0+x0])*idx + int32(pix[r0+x1])*dx
			bot := int32(pix[r1+x0])*idx + int32(pix[r1+x1])*dx
			v := uint8((top*idy + bot*dy + 32768) >> 16)
			di := dstRow + x*3
			bgr[di] = v
			bgr[di+1] = v
			bgr[di+2] = v
		}
	}
	return bgr
}

func ycbcrToBGR(yc *image.YCbCr) []byte {
	b := yc.Bounds()
	w, h := b.Dx(), b.Dy()
	bgr := make([]byte, w*h*3)
	for y := 0; y < h; y++ {
		sy := b.Min.Y + y
		yi := yc.YOffset(b.Min.X, sy)
		dstRow := y * w * 3
		for x := 0; x < w; x++ {
			ci := yc.COffset(b.Min.X+x, sy)
			r, g, bl := color.YCbCrToRGB(yc.Y[yi+x], yc.Cb[ci], yc.Cr[ci])
			di := dstRow + x*3
			bgr[di] = bl
			bgr[di+1] = g
			bgr[di+2] = r
		}
	}
	return bgr
}

func rgbaToBGR(src *image.RGBA) []byte {
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	ox := (b.Min.X - src.Rect.Min.X) * 4
	oy := b.Min.Y - src.Rect.Min.Y
	bgr := make([]byte, w*h*3)
	pix := src.Pix
	stride := src.Stride
	for y := 0; y < h; y++ {
		srcOff := (oy+y)*stride + ox
		dstOff := y * w * 3
		for x := 0; x < w; x++ {
			si := srcOff + x*4
			di := dstOff + x*3
			bgr[di] = pix[si+2]
			bgr[di+1] = pix[si+1]
			bgr[di+2] = pix[si]
		}
	}
	return bgr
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

	// Fast paths for upright (orient == 1) images avoiding RGBA allocation & generic draw.Draw.
	if orient <= 1 || orient > 8 {
		switch src := img.(type) {
		case *image.Gray:
			b := src.Bounds()
			origW, origH := b.Dx(), b.Dy()
			off := src.PixOffset(b.Min.X, b.Min.Y)
			pix := src.Pix[off:]
			newW, newH := origW, origH
			if resize > 0 && resize != 1.0 {
				newW = max(1, int(float64(origW)*resize))
				newH = max(1, int(float64(origH)*resize))
			}
			if deskew {
				tEst := time.Now()
				dr = estimateSkewGrayPlane(pix, src.Stride, origW, origH, deskewOpts)
				dr.EstimateMS = float64(time.Since(tEst).Nanoseconds()) / 1e6
				if dr.Applied {
					tRot := time.Now()
					bgr := rotateGrayToBGR(pix, src.Stride, origW, origH, newW, newH, dr.Angle)
					dr.RotateMS = float64(time.Since(tRot).Nanoseconds()) / 1e6
					return bgr, newW, newH, origW, origH, dr, nil
				}
			}
			if newW == origW && newH == origH {
				return grayToBGR(pix, src.Stride, origW, origH), origW, origH, origW, origH, dr, nil
			}
			return resizeGrayToBGR(pix, src.Stride, origW, origH, newW, newH), newW, newH, origW, origH, dr, nil

		case *image.YCbCr:
			b := src.Bounds()
			origW, origH := b.Dx(), b.Dy()
			if deskew {
				yOff := src.YOffset(b.Min.X, b.Min.Y)
				tEst := time.Now()
				dr = estimateSkewGrayPlane(src.Y[yOff:], src.YStride, origW, origH, deskewOpts)
				dr.EstimateMS = float64(time.Since(tEst).Nanoseconds()) / 1e6
			}
			needResize := resize > 0 && resize != 1.0 && (max(1, int(float64(origW)*resize)) != origW || max(1, int(float64(origH)*resize)) != origH)
			if !dr.Applied && !needResize {
				return ycbcrToBGR(src), origW, origH, origW, origH, dr, nil
			}
			rgba := ApplyOrientation(src, 1)
			if dr.Applied && !needResize {
				tRot := time.Now()
				bgr := rotateRGBAToBGR(rgba, dr.Angle)
				dr.RotateMS = float64(time.Since(tRot).Nanoseconds()) / 1e6
				return bgr, origW, origH, origW, origH, dr, nil
			}
			if dr.Applied {
				tRot := time.Now()
				rgba = RotateRGBA(rgba, dr.Angle)
				dr.RotateMS = float64(time.Since(tRot).Nanoseconds()) / 1e6
			}
			w, h := origW, origH
			if needResize {
				newW := max(1, int(float64(w)*resize))
				newH := max(1, int(float64(h)*resize))
				rgba = ResizeBilinear(rgba, newW, newH)
				w, h = newW, newH
			}
			return rgbaToBGR(rgba), w, h, origW, origH, dr, nil

		case *image.RGBA:
			origW, origH := src.Bounds().Dx(), src.Bounds().Dy()
			needResize := resize > 0 && resize != 1.0 && (max(1, int(float64(origW)*resize)) != origW || max(1, int(float64(origH)*resize)) != origH)
			rgba := src
			if deskew {
				tEst := time.Now()
				dr = EstimateSkew(rgba, deskewOpts)
				dr.EstimateMS = float64(time.Since(tEst).Nanoseconds()) / 1e6
				if dr.Applied && !needResize {
					tRot := time.Now()
					bgr := rotateRGBAToBGR(rgba, dr.Angle)
					dr.RotateMS = float64(time.Since(tRot).Nanoseconds()) / 1e6
					return bgr, origW, origH, origW, origH, dr, nil
				}
				if dr.Applied {
					tRot := time.Now()
					rgba = RotateRGBA(rgba, dr.Angle)
					dr.RotateMS = float64(time.Since(tRot).Nanoseconds()) / 1e6
				}
			}
			w, h := origW, origH
			if needResize {
				newW := max(1, int(float64(w)*resize))
				newH := max(1, int(float64(h)*resize))
				rgba = ResizeBilinear(rgba, newW, newH)
				w, h = newW, newH
			}
			return rgbaToBGR(rgba), w, h, origW, origH, dr, nil
		}
	}

	rgba := ApplyOrientation(img, orient)
	origW, origH := rgba.Bounds().Dx(), rgba.Bounds().Dy()
	needResize := resize > 0 && resize != 1.0 && (max(1, int(float64(origW)*resize)) != origW || max(1, int(float64(origH)*resize)) != origH)
	if deskew {
		dr = EstimateSkew(rgba, deskewOpts)
		if dr.Applied && !needResize {
			return rotateRGBAToBGR(rgba, dr.Angle), origW, origH, origW, origH, dr, nil
		}
		if dr.Applied {
			rgba = RotateRGBA(rgba, dr.Angle)
		}
	}
	w, h := origW, origH
	if needResize {
		newW := max(1, int(float64(w)*resize))
		newH := max(1, int(float64(h)*resize))
		rgba = ResizeBilinear(rgba, newW, newH)
		w, h = newW, newH
	}
	return rgbaToBGR(rgba), w, h, origW, origH, dr, nil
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
	var src *image.RGBA
	if r, ok := img.(*image.RGBA); ok {
		src = r
	} else {
		src = image.NewRGBA(image.Rect(0, 0, w, h))
		draw.Draw(src, src.Bounds(), img, b.Min, draw.Src)
		b = src.Bounds()
	}

	if orient <= 1 || orient > 8 {
		return src
	}

	outW, outH := w, h
	if orient >= 5 {
		outW, outH = h, w
	}
	ox := (b.Min.X - src.Rect.Min.X) * 4
	oy := b.Min.Y - src.Rect.Min.Y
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
			si := (oy+y)*src.Stride + ox + x*4
			di := dy*dst.Stride + dx*4
			copy(dst.Pix[di:di+4], src.Pix[si:si+4])
		}
	}
	return dst
}

// ResizeBilinear rescales an RGBA image using bilinear interpolation.
func ResizeBilinear(src *image.RGBA, newW, newH int) *image.RGBA {
	b := src.Bounds()
	sw, sh := b.Dx(), b.Dy()
	dst := image.NewRGBA(image.Rect(0, 0, newW, newH))
	scaleX := float64(sw) / float64(newW)
	scaleY := float64(sh) / float64(newH)
	ox := (b.Min.X - src.Rect.Min.X) * 4
	oy := b.Min.Y - src.Rect.Min.Y

	x0s := make([]int, newW)
	x1s := make([]int, newW)
	dxs := make([]int32, newW)
	for x := 0; x < newW; x++ {
		sx := (float64(x)+0.5)*scaleX - 0.5
		if sx < 0 {
			sx = 0
		} else if sx > float64(sw-1) {
			sx = float64(sw - 1)
		}
		x0 := int(sx)
		x0s[x] = ox + x0*4
		x1s[x] = ox + min(x0+1, sw-1)*4
		dxs[x] = int32(math.Round((sx - float64(x0)) * 256.0))
	}

	srcPix := src.Pix
	dstPix := dst.Pix
	for y := 0; y < newH; y++ {
		sy := (float64(y)+0.5)*scaleY - 0.5
		if sy < 0 {
			sy = 0
		} else if sy > float64(sh-1) {
			sy = float64(sh - 1)
		}
		y0 := int(sy)
		y1 := min(y0+1, sh-1)
		dy := int32(math.Round((sy - float64(y0)) * 256.0))
		idy := 256 - dy
		r0 := (oy + y0) * src.Stride
		r1 := (oy + y1) * src.Stride
		dstRow := y * dst.Stride
		for x := 0; x < newW; x++ {
			dx := dxs[x]
			idx := 256 - dx
			i00 := r0 + x0s[x]
			i01 := r0 + x1s[x]
			i10 := r1 + x0s[x]
			i11 := r1 + x1s[x]
			di := dstRow + x*4
			for c := 0; c < 4; c++ {
				top := int32(srcPix[i00+c])*idx + int32(srcPix[i01+c])*dx
				bot := int32(srcPix[i10+c])*idx + int32(srcPix[i11+c])*dx
				dstPix[di+c] = uint8((top*idy + bot*dy + 32768) >> 16)
			}
		}
	}
	return dst
}
