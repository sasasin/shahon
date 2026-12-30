package engine

import (
	"encoding/binary"
	"math"

	"github.com/sasasin/ftcn-ocr/internal/spirv"
)

// float32ToFloat16 converts IEEE-754 float32 to IEEE-754 binary16 (round-to-nearest-even,
// clamped to ±65504 for finite overflows).
func float32ToFloat16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x007FFFFF

	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		// Subnormal FP16 with round-to-nearest-even.
		mant |= 0x00800000
		shift := uint(14 - exp)
		half := uint32(1) << (shift - 1)
		rem := mant & ((uint32(1) << shift) - 1)
		val := mant >> shift
		if rem > half || (rem == half && (val&1) == 1) {
			val++
		}
		return sign | uint16(val)
	}
	if exp >= 31 {
		if ((bits>>23)&0xFF) == 0xFF && mant != 0 {
			// Preserve NaN.
			return sign | 0x7E00
		}
		if ((bits >> 23) & 0xFF) == 0xFF {
			return sign | 0x7C00
		}
		// Clamp finite overflow to max finite FP16 (65504).
		return sign | 0x7BFF
	}
	// Normal FP16 with round-to-nearest-even.
	half := uint32(0x1000)
	rem := mant & 0x1FFF
	val := mant >> 13
	if rem > half || (rem == half && (val&1) == 1) {
		val++
		if val == 0x400 {
			val = 0
			exp++
			if exp >= 31 {
				return sign | 0x7BFF
			}
		}
	}
	return sign | uint16(exp<<10) | uint16(val)
}

func alignUpInt(n, a int) int {
	return (n + a - 1) &^ (a - 1)
}

// packMatrixF16 packs a row-major [rows, cols] FP32 matrix into [rowsPad, colsPad] IEEE-754 FP16
// little-endian bytes, zero-padding rows and columns beyond (rows, cols).
func packMatrixF16(src []float32, rows, cols, rowsPad, colsPad int) []byte {
	out := make([]byte, rowsPad*colsPad*2)
	for r := 0; r < rows; r++ {
		srcRow := src[r*cols : (r+1)*cols]
		dstOff := r * colsPad * 2
		for c := 0; c < cols; c++ {
			binary.LittleEndian.PutUint16(out[dstOff+c*2:dstOff+c*2+2], float32ToFloat16(srcRow[c]))
		}
	}
	return out
}

// packConv3x3WeightF16 converts ONNX [cout, cin, 3, 3] FP32 weights into
// [cout, 9, cinPad] IEEE-754 FP16 little-endian bytes (kIdx = kh*3 + kw),
// zero-padding ic in [cin, cinPad) where cinPad is a multiple of 32.
func packConv3x3WeightF16(src []float32, cout, cin, cinPad int) []byte {
	out := make([]byte, cout*9*cinPad*2)
	for m := 0; m < cout; m++ {
		for kIdx := 0; kIdx < 9; kIdx++ {
			dstBase := (m*9 + kIdx) * cinPad * 2
			for ic := 0; ic < cin; ic++ {
				srcIdx := (m*cin+ic)*9 + kIdx
				binary.LittleEndian.PutUint16(out[dstBase+ic*2:dstBase+ic*2+2], float32ToFloat16(src[srcIdx]))
			}
		}
	}
	return out
}

// packConv3x3WinogradF16 transforms ONNX [cout, cin, 3, 3] FP32 weights into
// Winograd F(2x2, 3x3) domain U = G * g * G^T stored as [16, cout, cinPad] FP16.
func packConv3x3WinogradF16(src []float32, cout, cin, cinPad int) []byte {
	out := make([]byte, 16*cout*cinPad*2)
	freqStride := cout * cinPad * 2
	for m := 0; m < cout; m++ {
		for ic := 0; ic < cin; ic++ {
			g := src[(m*cin+ic)*9 : (m*cin+ic)*9+9]
			var t [4][3]float32
			for c := 0; c < 3; c++ {
				g0, g1, g2 := g[c], g[3+c], g[6+c]
				t[0][c] = g0
				t[1][c] = 0.5 * (g0 + g1 + g2)
				t[2][c] = 0.5 * (g0 - g1 + g2)
				t[3][c] = g2
			}
			colBase := (m*cinPad + ic) * 2
			for r := 0; r < 4; r++ {
				t0, t1, t2 := t[r][0], t[r][1], t[r][2]
				u0 := t0
				u1 := 0.5 * (t0 + t1 + t2)
				u2 := 0.5 * (t0 - t1 + t2)
				u3 := t2
				binary.LittleEndian.PutUint16(out[(r*4+0)*freqStride+colBase:], float32ToFloat16(u0))
				binary.LittleEndian.PutUint16(out[(r*4+1)*freqStride+colBase:], float32ToFloat16(u1))
				binary.LittleEndian.PutUint16(out[(r*4+2)*freqStride+colBase:], float32ToFloat16(u2))
				binary.LittleEndian.PutUint16(out[(r*4+3)*freqStride+colBase:], float32ToFloat16(u3))
			}
		}
	}
	return out
}

// packConv3x3WinogradF4x4F16 transforms ONNX [cout, cin, 3, 3] FP32 weights into
// diagonally-normalized Winograd F(4x4, 3x3) domain U = G * g * G^T stored as [36, cout, cinPad] FP16.
func packConv3x3WinogradF4x4F16(src []float32, cout, cin, cinPad int) []byte {
	out := make([]byte, 36*cout*cinPad*2)
	freqStride := cout * cinPad * 2
	G := spirv.WinogradF4x4G
	for m := 0; m < cout; m++ {
		for ic := 0; ic < cin; ic++ {
			g := src[(m*cin+ic)*9 : (m*cin+ic)*9+9]
			var t [6][3]float32
			for r := 0; r < 6; r++ {
				for c := 0; c < 3; c++ {
					t[r][c] = G[r][0]*g[c] + G[r][1]*g[3+c] + G[r][2]*g[6+c]
				}
			}
			colBase := (m*cinPad + ic) * 2
			for r := 0; r < 6; r++ {
				for c := 0; c < 6; c++ {
					u := t[r][0]*G[c][0] + t[r][1]*G[c][1] + t[r][2]*G[c][2]
					binary.LittleEndian.PutUint16(out[(r*6+c)*freqStride+colBase:], float32ToFloat16(u))
				}
			}
		}
	}
	return out
}
