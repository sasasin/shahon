package engine

import (
	"encoding/binary"
	"math"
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
