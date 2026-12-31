package onnx

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
)

// DataType matches onnx.TensorProto.DataType values from onnx.proto3.
type DataType int32

const (
	DTypeUndefined DataType = 0
	DTypeFloat     DataType = 1
	DTypeUint8     DataType = 2
	DTypeInt8      DataType = 3
	DTypeUint16    DataType = 4
	DTypeInt16     DataType = 5
	DTypeInt32     DataType = 6
	DTypeInt64     DataType = 7
	DTypeString    DataType = 8
	DTypeBool      DataType = 9
	DTypeFloat16   DataType = 10
	DTypeDouble    DataType = 11
	DTypeUint32    DataType = 12
	DTypeUint64    DataType = 13
	DTypeBFloat16  DataType = 16
)

func (d DataType) String() string {
	switch d {
	case DTypeUndefined:
		return "UNDEFINED"
	case DTypeFloat:
		return "FLOAT"
	case DTypeUint8:
		return "UINT8"
	case DTypeInt8:
		return "INT8"
	case DTypeUint16:
		return "UINT16"
	case DTypeInt16:
		return "INT16"
	case DTypeInt32:
		return "INT32"
	case DTypeInt64:
		return "INT64"
	case DTypeString:
		return "STRING"
	case DTypeBool:
		return "BOOL"
	case DTypeFloat16:
		return "FLOAT16"
	case DTypeDouble:
		return "DOUBLE"
	case DTypeUint32:
		return "UINT32"
	case DTypeUint64:
		return "UINT64"
	case DTypeBFloat16:
		return "BFLOAT16"
	default:
		return fmt.Sprintf("DTYPE(%d)", d)
	}
}

func (d DataType) ByteSize() int {
	switch d {
	case DTypeUint8, DTypeInt8, DTypeBool:
		return 1
	case DTypeUint16, DTypeInt16, DTypeFloat16, DTypeBFloat16:
		return 2
	case DTypeFloat, DTypeInt32, DTypeUint32:
		return 4
	case DTypeDouble, DTypeInt64, DTypeUint64:
		return 8
	default:
		return 0
	}
}

type OpSetID struct {
	Domain  string
	Version int64
}

type Model struct {
	IRVersion       int64
	ProducerName    string
	ProducerVersion string
	OpSets          []OpSetID
	Graph           Graph
}

type Graph struct {
	Name         string
	Nodes        []*Node
	Initializers []*Tensor
	Inputs       []ValueInfo
	Outputs      []ValueInfo
}

type Node struct {
	Inputs  []string
	Outputs []string
	Name    string
	OpType  string
	Domain  string
	Attrs   map[string]*Attribute
}

func (n *Node) AttrInt(name string, def int64) int64 {
	if a, ok := n.Attrs[name]; ok {
		return a.I
	}
	return def
}

func (n *Node) AttrFloat(name string, def float32) float32 {
	if a, ok := n.Attrs[name]; ok {
		return a.F
	}
	return def
}

func (n *Node) AttrString(name string, def string) string {
	if a, ok := n.Attrs[name]; ok {
		return a.S
	}
	return def
}

func (n *Node) AttrInts(name string) []int64 {
	if a, ok := n.Attrs[name]; ok {
		return a.Ints
	}
	return nil
}

type AttributeType int32

const (
	AttrUndefined AttributeType = 0
	AttrFloat     AttributeType = 1
	AttrInt       AttributeType = 2
	AttrString    AttributeType = 3
	AttrTensor    AttributeType = 4
	AttrFloats    AttributeType = 6
	AttrInts      AttributeType = 7
)

type Attribute struct {
	Name   string
	Type   AttributeType
	F      float32
	I      int64
	S      string
	T      *Tensor
	Floats []float32
	Ints   []int64
}

type Tensor struct {
	Name      string
	Dims      []int64
	DataType  DataType
	RawData   []byte
	FloatData []float32
	Int32Data []int32
	Int64Data []int64
}

func (t *Tensor) NumElements() int64 {
	n := int64(1)
	for _, d := range t.Dims {
		n *= d
	}
	return n
}

// AsFloat32 decodes the tensor values into a float32 slice (supporting FLOAT, INT64, INT32).
func (t *Tensor) AsFloat32() ([]float32, error) {
	if t == nil {
		return nil, fmt.Errorf("nil tensor")
	}
	n := int(t.NumElements())
	switch t.DataType {
	case DTypeFloat:
		if len(t.FloatData) > 0 {
			out := make([]float32, len(t.FloatData))
			copy(out, t.FloatData)
			return out, nil
		}
		if len(t.RawData) != n*4 {
			return nil, fmt.Errorf("tensor %q FLOAT raw_data len=%d, want %d", t.Name, len(t.RawData), n*4)
		}
		out := make([]float32, n)
		for i := range n {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(t.RawData[i*4 : i*4+4]))
		}
		return out, nil
	case DTypeInt64:
		ints, err := t.AsInt64()
		if err != nil {
			return nil, err
		}
		out := make([]float32, len(ints))
		for i, v := range ints {
			out[i] = float32(v)
		}
		return out, nil
	case DTypeInt32:
		if len(t.Int32Data) > 0 {
			out := make([]float32, len(t.Int32Data))
			for i, v := range t.Int32Data {
				out[i] = float32(v)
			}
			return out, nil
		}
		if len(t.RawData) != n*4 {
			return nil, fmt.Errorf("tensor %q INT32 raw_data len=%d, want %d", t.Name, len(t.RawData), n*4)
		}
		out := make([]float32, n)
		for i := range n {
			out[i] = float32(int32(binary.LittleEndian.Uint32(t.RawData[i*4 : i*4+4])))
		}
		return out, nil
	default:
		return nil, fmt.Errorf("tensor %q unsupported AsFloat32 dtype %s", t.Name, t.DataType)
	}
}

// AsInt64 decodes the tensor values into an int64 slice (supporting INT64, INT32, BOOL, FLOAT).
func (t *Tensor) AsInt64() ([]int64, error) {
	if t == nil {
		return nil, fmt.Errorf("nil tensor")
	}
	n := int(t.NumElements())
	switch t.DataType {
	case DTypeInt64:
		return t.int64FromI64(n)
	case DTypeInt32:
		return t.int64FromI32(n)
	case DTypeBool:
		return t.int64FromBool(n)
	case DTypeFloat:
		return t.int64FromFloat()
	default:
		return nil, fmt.Errorf("tensor %q unsupported AsInt64 dtype %s", t.Name, t.DataType)
	}
}

func (t *Tensor) int64FromI64(n int) ([]int64, error) {
	if len(t.Int64Data) > 0 {
		out := make([]int64, len(t.Int64Data))
		copy(out, t.Int64Data)
		return out, nil
	}
	if len(t.RawData) != n*8 {
		return nil, fmt.Errorf("tensor %q INT64 raw_data len=%d, want %d", t.Name, len(t.RawData), n*8)
	}
	out := make([]int64, n)
	for i := range n {
		out[i] = int64(binary.LittleEndian.Uint64(t.RawData[i*8 : i*8+8]))
	}
	return out, nil
}

func (t *Tensor) int64FromI32(n int) ([]int64, error) {
	if len(t.Int32Data) > 0 {
		out := make([]int64, len(t.Int32Data))
		for i, v := range t.Int32Data {
			out[i] = int64(v)
		}
		return out, nil
	}
	if len(t.RawData) != n*4 {
		return nil, fmt.Errorf("tensor %q INT32 raw_data len=%d, want %d", t.Name, len(t.RawData), n*4)
	}
	out := make([]int64, n)
	for i := range n {
		out[i] = int64(int32(binary.LittleEndian.Uint32(t.RawData[i*4 : i*4+4])))
	}
	return out, nil
}

func (t *Tensor) int64FromBool(n int) ([]int64, error) {
	if len(t.Int32Data) > 0 {
		out := make([]int64, len(t.Int32Data))
		for i, v := range t.Int32Data {
			if v != 0 {
				out[i] = 1
			}
		}
		return out, nil
	}
	if len(t.RawData) != n {
		return nil, fmt.Errorf("tensor %q BOOL raw_data len=%d, want %d", t.Name, len(t.RawData), n)
	}
	out := make([]int64, n)
	for i := range n {
		if t.RawData[i] != 0 {
			out[i] = 1
		}
	}
	return out, nil
}

func (t *Tensor) int64FromFloat() ([]int64, error) {
	fs, err := t.AsFloat32()
	if err != nil {
		return nil, err
	}
	out := make([]int64, len(fs))
	for i, v := range fs {
		out[i] = int64(v)
	}
	return out, nil
}

type ValueInfo struct {
	Name     string
	DataType DataType
	Shape    []int64
}

// DefaultOpSet returns the version for the default ai.onnx domain ("" or "ai.onnx").
func (m *Model) DefaultOpSet() int64 {
	for _, o := range m.OpSets {
		if o.Domain == "" || o.Domain == "ai.onnx" {
			return o.Version
		}
	}
	return 0
}

// LoadFile reads and parses an ONNX model file from disk.
func LoadFile(path string) (*Model, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return Parse(data)
}

// Parse decodes an ONNX ModelProto from raw bytes.
func Parse(data []byte) (*Model, error) {
	var m Model
	r := newWireReader(data)
	for !r.eof() {
		field, wt, err := r.readTag()
		if err != nil {
			return nil, err
		}
		if err := parseModelField(&m, &r, field, wt); err != nil {
			return nil, err
		}
	}
	return &m, nil
}

func parseModelField(m *Model, r *wireReader, field uint32, wt uint8) error {
	var err error
	switch field {
	case 1:
		v, err := r.readVarint()
		if err != nil {
			return err
		}
		m.IRVersion = int64(v)
	case 2:
		m.ProducerName, err = r.readString()
	case 3:
		m.ProducerVersion, err = r.readString()
	case 7:
		b, err := r.readBytes()
		if err != nil {
			return err
		}
		m.Graph, err = parseGraph(b)
		return err
	case 8:
		b, err := r.readBytes()
		if err != nil {
			return err
		}
		oset, err := parseOpSetID(b)
		if err != nil {
			return err
		}
		m.OpSets = append(m.OpSets, oset)
	default:
		return r.skip(wt)
	}
	return err
}

func parseOpSetID(data []byte) (OpSetID, error) {
	var o OpSetID
	r := newWireReader(data)
	for !r.eof() {
		field, wt, err := r.readTag()
		if err != nil {
			return o, err
		}
		switch field {
		case 1:
			o.Domain, err = r.readString()
			if err != nil {
				return o, err
			}
		case 2:
			v, err := r.readVarint()
			if err != nil {
				return o, err
			}
			o.Version = int64(v)
		default:
			if err := r.skip(wt); err != nil {
				return o, err
			}
		}
	}
	return o, nil
}

func parseGraph(data []byte) (Graph, error) {
	var g Graph
	r := newWireReader(data)
	for !r.eof() {
		field, wt, err := r.readTag()
		if err != nil {
			return g, err
		}
		if err := parseGraphField(&g, &r, field, wt); err != nil {
			return g, err
		}
	}
	return g, nil
}

func parseGraphField(g *Graph, r *wireReader, field uint32, wt uint8) error {
	switch field {
	case 1:
		b, err := r.readBytes()
		if err != nil {
			return err
		}
		n, err := parseNode(b)
		if err != nil {
			return err
		}
		g.Nodes = append(g.Nodes, n)
	case 2:
		var err error
		g.Name, err = r.readString()
		return err
	case 5:
		b, err := r.readBytes()
		if err != nil {
			return err
		}
		t, err := parseTensor(b)
		if err != nil {
			return err
		}
		g.Initializers = append(g.Initializers, t)
	case 11, 12:
		b, err := r.readBytes()
		if err != nil {
			return err
		}
		vi, err := parseValueInfo(b)
		if err != nil {
			return err
		}
		if field == 11 {
			g.Inputs = append(g.Inputs, vi)
		} else {
			g.Outputs = append(g.Outputs, vi)
		}
	default:
		return r.skip(wt)
	}
	return nil
}

func parseNode(data []byte) (*Node, error) {
	n := &Node{Attrs: make(map[string]*Attribute)}
	r := newWireReader(data)
	for !r.eof() {
		field, wt, err := r.readTag()
		if err != nil {
			return nil, err
		}
		if err := parseNodeField(n, &r, field, wt); err != nil {
			return nil, err
		}
	}
	return n, nil
}

func parseNodeField(n *Node, r *wireReader, field uint32, wt uint8) error {
	var err error
	switch field {
	case 1:
		s, err := r.readString()
		if err != nil {
			return err
		}
		n.Inputs = append(n.Inputs, s)
	case 2:
		s, err := r.readString()
		if err != nil {
			return err
		}
		n.Outputs = append(n.Outputs, s)
	case 3:
		n.Name, err = r.readString()
	case 4:
		n.OpType, err = r.readString()
	case 5:
		b, err := r.readBytes()
		if err != nil {
			return err
		}
		a, err := parseAttribute(b)
		if err != nil {
			return err
		}
		n.Attrs[a.Name] = a
	case 7:
		n.Domain, err = r.readString()
	default:
		return r.skip(wt)
	}
	return err
}

func readFloatsField(r *wireReader, wt uint8) ([]float32, error) {
	if wt == wireBytes {
		b, err := r.readBytes()
		if err != nil {
			return nil, err
		}
		return readPackedFloats(b)
	}
	f, err := r.readFloat32()
	if err != nil {
		return nil, err
	}
	return []float32{f}, nil
}

func readVarintsField(r *wireReader, wt uint8) ([]int64, error) {
	if wt == wireBytes {
		b, err := r.readBytes()
		if err != nil {
			return nil, err
		}
		return readPackedVarints(b)
	}
	v, err := r.readVarint()
	if err != nil {
		return nil, err
	}
	return []int64{int64(v)}, nil
}

func readInt32sField(r *wireReader, wt uint8) ([]int32, error) {
	if wt == wireBytes {
		b, err := r.readBytes()
		if err != nil {
			return nil, err
		}
		return readPackedInt32s(b)
	}
	v, err := r.readVarint()
	if err != nil {
		return nil, err
	}
	return []int32{int32(v)}, nil
}

func parseAttribute(data []byte) (*Attribute, error) {
	a := &Attribute{}
	r := newWireReader(data)
	for !r.eof() {
		field, wt, err := r.readTag()
		if err != nil {
			return nil, err
		}
		if err := parseAttributeField(a, &r, field, wt); err != nil {
			return nil, err
		}
	}
	return a, nil
}

func parseAttributeField(a *Attribute, r *wireReader, field uint32, wt uint8) error {
	var err error
	switch field {
	case 1:
		a.Name, err = r.readString()
	case 2:
		a.F, err = r.readFloat32()
	case 3:
		v, err := r.readVarint()
		if err != nil {
			return err
		}
		a.I = int64(v)
	case 4:
		a.S, err = r.readString()
	case 5:
		b, err := r.readBytes()
		if err != nil {
			return err
		}
		a.T, err = parseTensor(b)
		return err
	case 7:
		fs, err := readFloatsField(r, wt)
		if err != nil {
			return err
		}
		a.Floats = append(a.Floats, fs...)
	case 8:
		is, err := readVarintsField(r, wt)
		if err != nil {
			return err
		}
		a.Ints = append(a.Ints, is...)
	case 20:
		v, err := r.readVarint()
		if err != nil {
			return err
		}
		a.Type = AttributeType(v)
	default:
		return r.skip(wt)
	}
	return err
}

func parseTensor(data []byte) (*Tensor, error) {
	t := &Tensor{}
	r := newWireReader(data)
	for !r.eof() {
		field, wt, err := r.readTag()
		if err != nil {
			return nil, err
		}
		if err := parseTensorField(t, &r, field, wt); err != nil {
			return nil, err
		}
	}
	return t, nil
}

func parseTensorField(t *Tensor, r *wireReader, field uint32, wt uint8) error {
	var err error
	switch field {
	case 1:
		is, err := readVarintsField(r, wt)
		if err != nil {
			return err
		}
		t.Dims = append(t.Dims, is...)
	case 2:
		v, err := r.readVarint()
		if err != nil {
			return err
		}
		t.DataType = DataType(v)
	case 4:
		fs, err := readFloatsField(r, wt)
		if err != nil {
			return err
		}
		t.FloatData = append(t.FloatData, fs...)
	case 5:
		is, err := readInt32sField(r, wt)
		if err != nil {
			return err
		}
		t.Int32Data = append(t.Int32Data, is...)
	case 7:
		is, err := readVarintsField(r, wt)
		if err != nil {
			return err
		}
		t.Int64Data = append(t.Int64Data, is...)
	case 8:
		t.Name, err = r.readString()
	case 9:
		t.RawData, err = r.readBytes()
	default:
		return r.skip(wt)
	}
	return err
}

func parseValueInfo(data []byte) (ValueInfo, error) {
	var vi ValueInfo
	r := newWireReader(data)
	for !r.eof() {
		field, wt, err := r.readTag()
		if err != nil {
			return vi, err
		}
		switch field {
		case 1: // name
			vi.Name, err = r.readString()
			if err != nil {
				return vi, err
			}
		case 2: // type (TypeProto)
			b, err := r.readBytes()
			if err != nil {
				return vi, err
			}
			dt, shape, err := parseTypeProto(b)
			if err != nil {
				return vi, err
			}
			vi.DataType = dt
			vi.Shape = shape
		default:
			if err := r.skip(wt); err != nil {
				return vi, err
			}
		}
	}
	return vi, nil
}

func parseTypeProto(data []byte) (DataType, []int64, error) {
	r := newWireReader(data)
	for !r.eof() {
		field, wt, err := r.readTag()
		if err != nil {
			return DTypeUndefined, nil, err
		}
		switch field {
		case 1: // tensor_type
			b, err := r.readBytes()
			if err != nil {
				return DTypeUndefined, nil, err
			}
			return parseTensorType(b)
		default:
			if err := r.skip(wt); err != nil {
				return DTypeUndefined, nil, err
			}
		}
	}
	return DTypeUndefined, nil, nil
}

func parseTensorType(data []byte) (DataType, []int64, error) {
	var dt DataType
	var shape []int64
	r := newWireReader(data)
	for !r.eof() {
		field, wt, err := r.readTag()
		if err != nil {
			return dt, shape, err
		}
		switch field {
		case 1: // elem_type
			v, err := r.readVarint()
			if err != nil {
				return dt, shape, err
			}
			dt = DataType(v)
		case 2: // shape (TensorShapeProto)
			b, err := r.readBytes()
			if err != nil {
				return dt, shape, err
			}
			shape, err = parseShapeProto(b)
			if err != nil {
				return dt, shape, err
			}
		default:
			if err := r.skip(wt); err != nil {
				return dt, shape, err
			}
		}
	}
	return dt, shape, nil
}

func parseShapeProto(data []byte) ([]int64, error) {
	var shape []int64
	r := newWireReader(data)
	for !r.eof() {
		field, wt, err := r.readTag()
		if err != nil {
			return nil, err
		}
		switch field {
		case 1: // dim
			b, err := r.readBytes()
			if err != nil {
				return nil, err
			}
			d, err := parseDim(b)
			if err != nil {
				return nil, err
			}
			shape = append(shape, d)
		default:
			if err := r.skip(wt); err != nil {
				return nil, err
			}
		}
	}
	return shape, nil
}

func parseDim(data []byte) (int64, error) {
	dim := int64(-1)
	r := newWireReader(data)
	for !r.eof() {
		field, wt, err := r.readTag()
		if err != nil {
			return -1, err
		}
		switch field {
		case 1: // dim_value
			v, err := r.readVarint()
			if err != nil {
				return -1, err
			}
			dim = int64(v)
		default:
			if err := r.skip(wt); err != nil {
				return -1, err
			}
		}
	}
	return dim, nil
}

// constantFromNode extracts a Tensor from a Constant op node.
func constantFromNode(n *Node) (*Tensor, error) {
	outName := ""
	if len(n.Outputs) > 0 {
		outName = n.Outputs[0]
	}
	if a, ok := n.Attrs["value"]; ok && a.T != nil {
		cp := *a.T
		cp.Name = outName
		return &cp, nil
	}
	if a, ok := n.Attrs["value_int"]; ok {
		return &Tensor{Name: outName, Dims: nil, DataType: DTypeInt64, Int64Data: []int64{a.I}}, nil
	}
	if a, ok := n.Attrs["value_float"]; ok {
		return &Tensor{Name: outName, Dims: nil, DataType: DTypeFloat, FloatData: []float32{a.F}}, nil
	}
	if a, ok := n.Attrs["value_ints"]; ok {
		return &Tensor{Name: outName, Dims: []int64{int64(len(a.Ints))}, DataType: DTypeInt64, Int64Data: append([]int64(nil), a.Ints...)}, nil
	}
	if a, ok := n.Attrs["value_floats"]; ok {
		return &Tensor{Name: outName, Dims: []int64{int64(len(a.Floats))}, DataType: DTypeFloat, FloatData: append([]float32(nil), a.Floats...)}, nil
	}
	return nil, fmt.Errorf("Constant node %q has no supported value attribute", n.Name)
}
