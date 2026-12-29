package onnx

import (
	"encoding/binary"
	"fmt"
	"math"
)

const (
	wireVarint = 0
	wire64Bit  = 1
	wireBytes  = 2
	wire32Bit  = 5
)

type wireReader struct {
	data []byte
	pos  int
}

func newWireReader(b []byte) wireReader {
	return wireReader{data: b}
}

func (r *wireReader) eof() bool {
	return r.pos >= len(r.data)
}

func (r *wireReader) readVarint() (uint64, error) {
	var v uint64
	var shift uint
	for {
		if r.pos >= len(r.data) {
			return 0, fmt.Errorf("protobuf: truncated varint at offset %d", r.pos)
		}
		b := r.data[r.pos]
		r.pos++
		v |= uint64(b&0x7f) << shift
		if b&0x80 == 0 {
			return v, nil
		}
		shift += 7
		if shift >= 70 {
			return 0, fmt.Errorf("protobuf: varint overflow at offset %d", r.pos)
		}
	}
}

func (r *wireReader) readTag() (field uint32, wireType uint8, err error) {
	t, err := r.readVarint()
	if err != nil {
		return 0, 0, err
	}
	return uint32(t >> 3), uint8(t & 0x7), nil
}

func (r *wireReader) readFixed32() (uint32, error) {
	if r.pos+4 > len(r.data) {
		return 0, fmt.Errorf("protobuf: truncated fixed32 at offset %d", r.pos)
	}
	v := binary.LittleEndian.Uint32(r.data[r.pos : r.pos+4])
	r.pos += 4
	return v, nil
}

func (r *wireReader) readFixed64() (uint64, error) {
	if r.pos+8 > len(r.data) {
		return 0, fmt.Errorf("protobuf: truncated fixed64 at offset %d", r.pos)
	}
	v := binary.LittleEndian.Uint64(r.data[r.pos : r.pos+8])
	r.pos += 8
	return v, nil
}

func (r *wireReader) readBytes() ([]byte, error) {
	n, err := r.readVarint()
	if err != nil {
		return nil, err
	}
	if n > uint64(len(r.data)-r.pos) {
		return nil, fmt.Errorf("protobuf: truncated length-delimited field (%d bytes) at offset %d", n, r.pos)
	}
	out := r.data[r.pos : r.pos+int(n)]
	r.pos += int(n)
	return out, nil
}

func (r *wireReader) readString() (string, error) {
	b, err := r.readBytes()
	if err != nil {
		return "", err
	}
	return string(b), nil
}

func (r *wireReader) readFloat32() (float32, error) {
	u, err := r.readFixed32()
	if err != nil {
		return 0, err
	}
	return math.Float32frombits(u), nil
}

func (r *wireReader) readFloat64() (float64, error) {
	u, err := r.readFixed64()
	if err != nil {
		return 0, err
	}
	return math.Float64frombits(u), nil
}

func (r *wireReader) skip(wireType uint8) error {
	switch wireType {
	case wireVarint:
		_, err := r.readVarint()
		return err
	case wire64Bit:
		_, err := r.readFixed64()
		return err
	case wireBytes:
		_, err := r.readBytes()
		return err
	case wire32Bit:
		_, err := r.readFixed32()
		return err
	default:
		return fmt.Errorf("protobuf: unsupported wire type %d at offset %d", wireType, r.pos)
	}
}

func readPackedVarints(b []byte) ([]int64, error) {
	pr := newWireReader(b)
	var out []int64
	for !pr.eof() {
		v, err := pr.readVarint()
		if err != nil {
			return nil, err
		}
		out = append(out, int64(v))
	}
	return out, nil
}

func readPackedFloats(b []byte) ([]float32, error) {
	if len(b)%4 != 0 {
		return nil, fmt.Errorf("protobuf: packed float length %d not divisible by 4", len(b))
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4 : i*4+4]))
	}
	return out, nil
}

func readPackedInt32s(b []byte) ([]int32, error) {
	pr := newWireReader(b)
	var out []int32
	for !pr.eof() {
		v, err := pr.readVarint()
		if err != nil {
			return nil, err
		}
		out = append(out, int32(v))
	}
	return out, nil
}
