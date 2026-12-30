package engine

import (
	"encoding/binary"
	"math"
)

const fp8E4M3Max = 448.0

// float32ToFP8E4M3 converts IEEE-754 float32 to OCP FP8 E4M3FN (1 sign, 4 exp bias 7, 3 mantissa).
// Max finite value is 448.0; finite overflows clamp to ±448.0; round-to-nearest-even with subnormals.
func float32ToFP8E4M3(f float32) uint8 {
	if math.IsNaN(float64(f)) {
		return 0x7F
	}
	bits := math.Float32bits(f)
	sign := uint8((bits >> 24) & 0x80)
	if f > fp8E4M3Max {
		return 0x7E
	}
	if f < -fp8E4M3Max {
		return 0xFE
	}
	absF := math.Abs(float64(f))
	if absF == 0 {
		return sign
	}
	// Subnormals: 2^-9 * m for m = 1..7 (min normal = 2^-6 = 0.015625)
	if absF < 0.015625 {
		scaled := absF * 512.0 // 2^9
		lo := math.Floor(scaled)
		frac := scaled - lo
		m := uint8(lo)
		if frac > 0.5 || (frac == 0.5 && (m&1) == 1) {
			m++
		}
		if m >= 8 {
			return sign | 0x08 // min normal (exp=1, mant=0)
		}
		return sign | m
	}
	// Normal: exp unbiased in [-6, 8] -> biased in [1, 15], mantissa 3 bits
	mant, exp2 := math.Frexp(absF) // absF = mant * 2^exp2, mant in [0.5, 1)
	unbiased := exp2 - 1
	biased := unbiased + 7
	// mant * 2 is in [1, 2); frac part * 8 gives 3 mantissa bits
	scaled := (mant*2.0 - 1.0) * 8.0
	lo := math.Floor(scaled)
	frac := scaled - lo
	m := uint8(lo)
	if frac > 0.5 || (frac == 0.5 && (m&1) == 1) {
		m++
		if m == 8 {
			m = 0
			biased++
		}
	}
	if biased > 15 || (biased == 15 && m > 6) {
		return sign | 0x7E // max finite 448.0 (exp=15, mant=6)
	}
	return sign | (uint8(biased) << 3) | m
}

// fp8E4M3ToFloat32 decodes OCP FP8 E4M3FN byte to float32.
func fp8E4M3ToFloat32(b uint8) float32 {
	sign := float32(1.0)
	if (b & 0x80) != 0 {
		sign = -1.0
	}
	exp := int((b >> 3) & 0x0F)
	mant := int(b & 0x07)
	if exp == 0 {
		return sign * float32(mant) * float32(1.0/512.0)
	}
	if exp == 15 && mant == 7 {
		return float32(math.NaN())
	}
	return sign * float32(math.Ldexp(1.0+float64(mant)/8.0, exp-7))
}

func encodeFloat32Slice(vals []float32) []byte {
	b := make([]byte, len(vals)*4)
	for i, v := range vals {
		binary.LittleEndian.PutUint32(b[i*4:i*4+4], math.Float32bits(v))
	}
	return b
}

// packMatrixFP8PerCol packs row-major [rows, cols] FP32 matrix B into [rowsPad, colsPad] FP8_E4M3
// with per-column scales colScales[n] = max_k(|B[k, n]|) / 448.0.
// colsPad should be a multiple of 16 and rowsPad a multiple of 64.
func packMatrixFP8PerCol(src []float32, rows, cols, rowsPad, colsPad int) (rawFP8 []byte, colScales []float32) {
	rawFP8 = make([]byte, rowsPad*colsPad)
	colScales = make([]float32, colsPad)
	for c := 0; c < colsPad; c++ {
		colScales[c] = 1.0
	}
	for c := 0; c < cols; c++ {
		maxAbs := float32(0)
		for r := 0; r < rows; r++ {
			v := float32(math.Abs(float64(src[r*cols+c])))
			if v > maxAbs {
				maxAbs = v
			}
		}
		sc := float32(1.0)
		if maxAbs > 1e-12 {
			sc = maxAbs / fp8E4M3Max
		}
		colScales[c] = sc
		inv := float32(1.0) / sc
		for r := 0; r < rows; r++ {
			rawFP8[r*colsPad+c] = float32ToFP8E4M3(src[r*cols+c] * inv)
		}
	}
	return rawFP8, colScales
}

// packMatrixFP8PerRow packs row-major [rows, cols] FP32 matrix A into [rowsPad, colsPad] FP8_E4M3
// with per-row scales rowScales[m] = max_k(|A[m, k]|) / 448.0.
func packMatrixFP8PerRow(src []float32, rows, cols, rowsPad, colsPad int) (rawFP8 []byte, rowScales []float32) {
	rawFP8 = make([]byte, rowsPad*colsPad)
	rowScales = make([]float32, rowsPad)
	for r := 0; r < rowsPad; r++ {
		rowScales[r] = 1.0
	}
	for r := 0; r < rows; r++ {
		row := src[r*cols : (r+1)*cols]
		maxAbs := float32(0)
		for c := 0; c < cols; c++ {
			v := float32(math.Abs(float64(row[c])))
			if v > maxAbs {
				maxAbs = v
			}
		}
		sc := float32(1.0)
		if maxAbs > 1e-12 {
			sc = maxAbs / fp8E4M3Max
		}
		rowScales[r] = sc
		inv := float32(1.0) / sc
		dst := rawFP8[r*colsPad : r*colsPad+cols]
		for c := 0; c < cols; c++ {
			dst[c] = float32ToFP8E4M3(row[c] * inv)
		}
	}
	return rawFP8, rowScales
}
