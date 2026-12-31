package imgutil

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

func TestLoadBGRAndResize(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 4, 2))
	img.SetRGBA(0, 0, color.RGBA{R: 255, G: 10, B: 20, A: 255})
	img.SetRGBA(3, 1, color.RGBA{R: 1, G: 2, B: 3, A: 255})

	p := filepath.Join(t.TempDir(), "test.png")
	f, err := os.Create(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := png.Encode(f, img); err != nil {
		_ = f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	bgr, w, h, err := LoadBGR(p, 1.0)
	if err != nil {
		t.Fatal(err)
	}
	if w != 4 || h != 2 {
		t.Fatalf("got %dx%d, want 4x2", w, h)
	}
	if bgr[0] != 20 || bgr[1] != 10 || bgr[2] != 255 {
		t.Fatalf("pixel (0,0) BGR got %v, want [20 10 255]", bgr[:3])
	}
	last := (1*4 + 3) * 3
	if bgr[last] != 3 || bgr[last+1] != 2 || bgr[last+2] != 1 {
		t.Fatalf("pixel (3,1) BGR got %v, want [3 2 1]", bgr[last:last+3])
	}

	_, rw, rh, err := LoadBGR(p, 2.0)
	if err != nil {
		t.Fatal(err)
	}
	if rw != 8 || rh != 4 {
		t.Fatalf("resized got %dx%d, want 8x4", rw, rh)
	}

	_, rw2, rh2, ow, oh, err := LoadBGRWithOrigSize(p, 2.0)
	if err != nil {
		t.Fatal(err)
	}
	if rw2 != 8 || rh2 != 4 || ow != 4 || oh != 2 {
		t.Fatalf("LoadBGRWithOrigSize got resized=%dx%d orig=%dx%d, want 8x4 / 4x2", rw2, rh2, ow, oh)
	}

	sw, sh, err := ReadImageSize(p)
	if err != nil {
		t.Fatal(err)
	}
	if sw != 4 || sh != 2 {
		t.Fatalf("ReadImageSize got %dx%d, want 4x2", sw, sh)
	}
}

func TestOrientationAndEXIF(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 2, 3))
	img.SetRGBA(0, 0, color.RGBA{R: 99, A: 255})
	rot90 := ApplyOrientation(img, 6)
	if rot90.Bounds().Dx() != 3 || rot90.Bounds().Dy() != 2 {
		t.Fatalf("rot90 size got %dx%d, want 3x2", rot90.Bounds().Dx(), rot90.Bounds().Dy())
	}
	if rot90.RGBAAt(2, 0).R != 99 {
		t.Fatalf("rot90 pixel mismatch: got %+v", rot90.RGBAAt(2, 0))
	}

	// Minimal synthetic JPEG APP1 Exif header with orientation=6 (little-endian).
	var buf bytes.Buffer
	buf.Write([]byte{0xFF, 0xD8, 0xFF, 0xE1, 0x00, 0x22})
	buf.WriteString("Exif\x00\x00")
	buf.Write([]byte{'I', 'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00})
	buf.Write([]byte{0x01, 0x00})                                     // count = 1
	buf.Write([]byte{0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00}) // tag 0x0112 SHORT 1
	buf.Write([]byte{0x06, 0x00, 0x00, 0x00})                         // value = 6
	buf.Write([]byte{0x00, 0x00, 0x00, 0x00})                         // next IFD = 0
	buf.Write([]byte{0xFF, 0xD9})
	if got := ReadJPEGOrientation(bytes.NewReader(buf.Bytes())); got != 6 {
		t.Fatalf("EXIF orientation got %d, want 6", got)
	}
}

func findBenchImage() string {
	if p := strings.TrimSpace(os.Getenv("SHAHON_BENCH_IMAGE")); p != "" {
		if _, err := os.Stat(p); err == nil {
			return p
		}
		return ""
	}
	dir := strings.TrimSpace(os.Getenv("SHAHON_BENCH_DIR"))
	if dir == "" {
		return ""
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return ""
	}
	var names []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		ext := strings.ToLower(filepath.Ext(e.Name()))
		if ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".gif" {
			names = append(names, e.Name())
		}
	}
	if len(names) == 0 {
		return ""
	}
	sort.Strings(names)
	return filepath.Join(dir, names[0])
}

func BenchmarkLoadBGR(b *testing.B) {
	p := findBenchImage()
	if p == "" {
		b.Skip("set SHAHON_BENCH_IMAGE or SHAHON_BENCH_DIR to run BenchmarkLoadBGR")
	}
	b.Run("Plain", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			if _, _, _, err := LoadBGR(p, 1.0); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Deskew", func(b *testing.B) {
		opts := DefaultDeskewOptions()
		for i := 0; i < b.N; i++ {
			if _, _, _, _, _, _, err := LoadBGRWithOptions(p, 1.0, true, opts); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Resize0.75", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			if _, _, _, err := LoadBGR(p, 0.75); err != nil {
				b.Fatal(err)
			}
		}
	})
}
