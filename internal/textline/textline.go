package textline

// Params mirrors the tunable line/ruby/block segmentation parameters used by bunkoOCR.
type Params struct {
	RubyCutoff     float64
	RubyBaseCutoff float64
	SpaceCutoff    float64
	EmphasisCutoff float64
	LineValueTh    float32
	SepValueTh     float32
	SepValueTh2    float32
	AllowWidthNext float64
	Verbose        bool
}

// DefaultParams returns the default parameters from bunkoOCR-py.
func DefaultParams() Params {
	return Params{
		RubyCutoff:     0.25,
		RubyBaseCutoff: 0.75,
		SpaceCutoff:    0.5,
		EmphasisCutoff: 0.5,
		LineValueTh:    0.25,
		SepValueTh:     0.15,
		SepValueTh2:    0.2,
		AllowWidthNext: 1.0,
	}
}

// InputBox is a single detected character box passed into Detect.
type InputBox struct {
	CX    float32
	CY    float32
	W     float32
	H     float32
	Code1 float32 // ruby probability
	Code2 float32 // rubybase probability
	Code4 float32 // emphasis probability
	Code8 float32 // space probability
}

// OutputBox holds the reading-order assignment produced by Detect.
type OutputBox struct {
	ID      int32
	Block   int32
	Idx     int32
	SubIdx  int32
	SubType int32 // bit0: vertical, bit1: rubybase, bit1|bit2: ruby, bit3: space, bit4: emphasis
}

// Detect runs the pure-Go, lock-free textline grouping and ruby association algorithm.
func Detect(params Params, imWidth, imHeight int, lineImage, sepImage []float32, boxes []InputBox) ([]OutputBox, error) {
	return detectGo(params, imWidth, imHeight, lineImage, sepImage, boxes)
}
