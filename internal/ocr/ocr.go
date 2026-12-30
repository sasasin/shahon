package ocr

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/sasasin/ftcn-ocr/internal/config"
	"github.com/sasasin/ftcn-ocr/internal/engine"
	"github.com/sasasin/ftcn-ocr/internal/imgutil"
	"github.com/sasasin/ftcn-ocr/internal/textline"
	"github.com/sasasin/ftcn-ocr/internal/vk"
)

const (
	stepRatio               = 0.66
	tileSize                = 768
	mapSize                 = 192
	stepPixels              = 506 // int(768 * 0.66)
	maxEncoderLen           = 100
	maxDecoderLen           = 100
	encoderDim              = 106
	encoderOutDim           = 512
	defaultTransformerBatch = 8
	defaultDetectorBatch    = 1
	decoderSOT              = 1
	decoderEOT              = 2
	decoderMSK              = 3
	modProd                 = 1091 * 1093 * 1097
)

func transformerBatchSize() int64 {
	if raw := strings.TrimSpace(os.Getenv("FTCN_OCR_TR_BATCH")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n > 0 {
			return int64(n)
		}
	}
	return defaultTransformerBatch
}

func detectorBatchSize() int64 {
	if raw := strings.TrimSpace(os.Getenv("FTCN_OCR_DET_BATCH")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n >= 1 {
			if n > 4 {
				return 4
			}
			return int64(n)
		}
	}
	return defaultDetectorBatch
}

var (
	modInv01    = modInverse(1091, 1093)
	modInv02    = modInverse(1091, 1097)
	modInv12    = modInverse(1093, 1097)
	u8NormLUT   [256]float32
	onesTileRow [tileSize]float32
	ffTileRow   [tileSize * 3]byte
)

func init() {
	for i := 0; i < 256; i++ {
		u8NormLUT[i] = float32(i) / 255.0
	}
	for i := 0; i < tileSize; i++ {
		onesTileRow[i] = 1.0
	}
	for i := range ffTileRow {
		ffTileRow[i] = 0xFF
	}
}

func modInverse(a, m int) int {
	x, y := 1, a
	b := m - 2
	for b > 0 {
		if b&1 == 1 {
			x = (x * y) % m
		}
		y = (y * y) % m
		b >>= 1
	}
	return x % m
}

func decodeID(b0, b1, b2 int) int {
	t0 := b0 % 1091
	t1 := ((b1 - t0) % 1093)
	if t1 < 0 {
		t1 += 1093
	}
	t1 = (t1 * modInv01) % 1093
	u2 := t0 + t1*1091
	t2 := ((b2 - u2) % 1097)
	if t2 < 0 {
		t2 += 1097
	}
	t2 = (((t2 * modInv02) % 1097) * modInv12) % 1097
	return (t0 + t1*1091 + t2*1091*1093) % modProd
}

// BlockInfo matches bunkoOCR JSON output schema for block[].
type BlockInfo struct {
	BlockIdx int     `json:"blockidx"`
	Text     string  `json:"text"`
	Vertical int     `json:"vertical"`
	X1       float32 `json:"x1"`
	X2       float32 `json:"x2"`
	Y1       float32 `json:"y1"`
	Y2       float32 `json:"y2"`
	Folio    string  `json:"folio,omitempty"`
}

// LineInfo matches bunkoOCR JSON output schema for line[].
type LineInfo struct {
	BlockIdx int     `json:"blockidx"`
	LineIdx  int     `json:"lineidx"`
	Text     string  `json:"text"`
	Vertical int     `json:"vertical"`
	X1       float32 `json:"x1"`
	X2       float32 `json:"x2"`
	Y1       float32 `json:"y1"`
	Y2       float32 `json:"y2"`
	Folio    string  `json:"folio,omitempty"`
}

// BoxInfo matches bunkoOCR JSON output schema for box[].
type BoxInfo struct {
	BlockIdx int     `json:"blockidx"`
	LineIdx  int     `json:"lineidx"`
	SubIdx   int     `json:"subidx"`
	Text     string  `json:"text"`
	Vertical int     `json:"vertical"`
	CX       float32 `json:"cx"`
	CY       float32 `json:"cy"`
	W        float32 `json:"w"`
	H        float32 `json:"h"`
	Ruby     int     `json:"ruby"`
	RubyBase int     `json:"rubybase"`
	Emphasis int     `json:"emphasis"`
	Folio    string  `json:"folio,omitempty"`
}

// Result matches the top-level bunkoOCR JSON output schema.
type Result struct {
	Block       []BlockInfo `json:"block"`
	Box         []BoxInfo   `json:"box"`
	Line        []LineInfo  `json:"line"`
	Text        string      `json:"text"`
	ImageWidth  int         `json:"-"`
	ImageHeight int         `json:"-"`
}

// Timing records per-stage latencies for one processed image.
type Timing struct {
	Load          time.Duration
	Detect        time.Duration
	LineDetect    time.Duration
	Transformer   time.Duration
	Total         time.Duration
	Tiles         int
	BoxesRaw      int
	BoxesLine     int
	DeskewAngle   float64
	DeskewApplied bool
	DeskewConf    float64
}

// Pipeline holds the Vulkan context, compiled compute pipelines, and 3 loaded ONNX sessions.
type Pipeline struct {
	ctx        *vk.Context
	pipes      *engine.Pipelines
	det        *engine.Session
	detCloneMu sync.Mutex
	detClones  []*engine.Session
	enc        *engine.Session
	dec        *engine.Session
	ownsCtx    bool
	prof       *engine.GPUProfiler
	stageProf  *OCRProfile
}

// ensureDetSessions returns numDet detector sessions (slot 0 = p.det, slots 1.. = cached clones).
func (p *Pipeline) ensureDetSessions(numDet, nq int) ([]*engine.Session, error) {
	if numDet <= 1 {
		return []*engine.Session{p.det}, nil
	}
	p.detCloneMu.Lock()
	defer p.detCloneMu.Unlock()
	for len(p.detClones) < numDet-1 {
		s := len(p.detClones) + 1
		qIdx := uint32(s % nq)
		cl, err := p.det.Clone(qIdx)
		if err != nil {
			return nil, err
		}
		p.detClones = append(p.detClones, cl)
	}
	out := make([]*engine.Session, numDet)
	out[0] = p.det
	copy(out[1:], p.detClones[:numDet-1])
	return out, nil
}

// NewPipeline initializes Vulkan, compiles all SPIR-V kernels, and loads the 3 required ONNX models
// (TextDetector.onnx, TransformerEncoder.onnx, TransformerDecoder.onnx). CodeDecoder.onnx is omitted.
func NewPipeline(modelDir string) (*Pipeline, error) {
	return NewPipelineWithOptions(modelDir, false)
}

// NewPipelineWithOptions is like NewPipeline and optionally enables RADV pipeline executable statistics.
func NewPipelineWithOptions(modelDir string, capturePipeStats bool) (*Pipeline, error) {
	return NewPipelineWithGPU(modelDir, os.Getenv("FTCN_OCR_GPU"), capturePipeStats)
}

// NewPipelineWithGPU is like NewPipelineWithOptions and selects the Vulkan GPU by gpuSpec (empty=auto).
func NewPipelineWithGPU(modelDir string, gpuSpec string, capturePipeStats bool) (*Pipeline, error) {
	ctx, err := vk.NewContextWithGPU(gpuSpec)
	if err != nil {
		return nil, err
	}
	if capturePipeStats {
		ctx.SetCapturePipelineStats(true)
	}
	pipes, err := engine.NewPipelines(ctx)
	if err != nil {
		ctx.Close()
		return nil, err
	}
	p := &Pipeline{ctx: ctx, pipes: pipes, ownsCtx: true}
	detBatch := detectorBatchSize()
	if p.det, err = engine.LoadSessionWithBatch(ctx, pipes, filepath.Join(modelDir, "TextDetector.onnx"), detBatch); err != nil {
		p.Close()
		return nil, err
	}
	if err := p.det.EnableDetectorCompact(1024); err != nil {
		p.Close()
		return nil, err
	}
	trBatch := transformerBatchSize()
	trQ := uint32(0)
	if ctx.Info.QueueCount >= 4 {
		trQ = ctx.Info.QueueCount - 1
	}
	if p.enc, err = engine.LoadSessionWithBatchOnQueue(ctx, pipes, filepath.Join(modelDir, "TransformerEncoder.onnx"), trBatch, trQ); err != nil {
		p.Close()
		return nil, err
	}
	if p.dec, err = engine.LoadSessionWithBatchOnQueue(ctx, pipes, filepath.Join(modelDir, "TransformerDecoder.onnx"), trBatch, trQ); err != nil {
		p.Close()
		return nil, err
	}
	if err := p.dec.EnableTopK5([]string{"modulo_1091", "modulo_1093", "modulo_1097"}); err != nil {
		p.Close()
		return nil, err
	}
	return p, nil
}

// Clone creates an independent worker pipeline bound to queueIdx sharing read-only model weights,
// compiled pipelines, and the Vulkan context with p.
func (p *Pipeline) Clone(queueIdx uint32) (*Pipeline, error) {
	cl := &Pipeline{
		ctx:     p.ctx,
		pipes:   p.pipes,
		ownsCtx: false,
	}
	var err error
	if cl.det, err = p.det.Clone(queueIdx); err != nil {
		cl.Close()
		return nil, err
	}
	if cl.enc, err = p.enc.Clone(queueIdx); err != nil {
		cl.Close()
		return nil, err
	}
	if cl.dec, err = p.dec.Clone(queueIdx); err != nil {
		cl.Close()
		return nil, err
	}
	return cl, nil
}

// QueueCount reports the number of hardware queues on the underlying Vulkan context.
func (p *Pipeline) QueueCount() int {
	if p == nil || p.ctx == nil || p.ctx.Info.QueueCount == 0 {
		return 1
	}
	return int(p.ctx.Info.QueueCount)
}

// SetProfiler attaches (or detaches when nil) a 10 ns GPUProfiler to this pipeline.
func (p *Pipeline) SetProfiler(prof *engine.GPUProfiler) {
	p.prof = prof
}

// SetStageProfiler attaches (or detaches when nil) a lightweight wall-clock stage profiler.
func (p *Pipeline) SetStageProfiler(sp *OCRProfile) {
	p.stageProf = sp
}

func (p *Pipeline) Context() *vk.Context {
	return p.ctx
}

func (p *Pipeline) Pipelines() *engine.Pipelines {
	return p.pipes
}

func (p *Pipeline) Sessions() (det, enc, dec *engine.Session) {
	return p.det, p.enc, p.dec
}

func (p *Pipeline) GPUName() string {
	if p == nil || p.ctx == nil {
		return ""
	}
	return p.ctx.Info.Name
}

func (p *Pipeline) Close() {
	if p == nil {
		return
	}
	p.detCloneMu.Lock()
	for _, cl := range p.detClones {
		if cl != nil {
			cl.Close()
		}
	}
	p.detClones = nil
	p.detCloneMu.Unlock()
	if p.dec != nil {
		p.dec.Close()
		p.dec = nil
	}
	if p.enc != nil {
		p.enc.Close()
		p.enc = nil
	}
	if p.det != nil {
		p.det.Close()
		p.det = nil
	}
	if p.ownsCtx {
		if p.pipes != nil {
			p.pipes.Close()
			p.pipes = nil
		}
		if p.ctx != nil {
			p.ctx.Close()
			p.ctx = nil
		}
	} else {
		p.pipes = nil
		p.ctx = nil
	}
}

type detBox struct {
	score float32
	cx    float32
	cy    float32
	w     float32
	h     float32
	c1    float32
	c2    float32
	c4    float32
	c8    float32
	feat  [100]float32
}

type featIdxInfo struct {
	id      int
	block   int
	idx     int
	subIdx  int
	subType int
}

func sigmoid32(x float32) float32 {
	if x < -80 {
		return 0
	}
	if x > 80 {
		return 1
	}
	return float32(1.0 / (1.0 + math.Exp(-float64(x))))
}

func distHist(hist *[256]int) float64 {
	sum := 0
	mean := 0.0
	for i := 0; i < 256; i++ {
		sum += hist[i]
		mean += float64(i * hist[i])
	}
	if sum == 0 {
		return 0
	}
	mean /= float64(sum)

	k1Sum, k2Sum := 0, 0
	k1Mean, k2Mean := 0.0, 0.0
	for i := 0; i < 256; i++ {
		if float64(i) < mean {
			k1Sum += hist[i]
			k1Mean += float64(i * hist[i])
		} else {
			k2Sum += hist[i]
			k2Mean += float64(i * hist[i])
		}
	}
	if k1Sum == 0 || k2Sum == 0 {
		return 0
	}
	k1 := k1Mean / float64(k1Sum)
	k2 := k2Mean / float64(k2Sum)
	dist1 := 256.0
	dist2 := math.Abs(k1 - k2)

	for dist1 != dist2 {
		dist1 = dist2
		k1Sum, k2Sum = 0, 0
		k1Mean, k2Mean = 0.0, 0.0
		for i := 0; i < 256; i++ {
			if math.Abs(float64(i)-k1) < math.Abs(float64(i)-k2) {
				k1Sum += hist[i]
				k1Mean += float64(i * hist[i])
			} else {
				k2Sum += hist[i]
				k2Mean += float64(i * hist[i])
			}
		}
		if k1Sum == 0 || k2Sum == 0 {
			return 0
		}
		k1 = k1Mean / float64(k1Sum)
		k2 = k2Mean / float64(k2Sum)
		dist2 = math.Abs(k1 - k2)
	}
	return dist1
}

// ProcessImage runs the full OCR pipeline on one image file.
func (p *Pipeline) ProcessImage(imgPath string, params config.ParamConfig, rubyCfg config.RubyConfig, verbose bool) (*Result, Timing, error) {
	var tm Timing
	tAll := time.Now()

	resize := params.Resize
	if resize <= 0 {
		resize = 1.0
	}

	t0 := time.Now()
	bgr, width, height, origW, origH, dr, err := imgutil.LoadBGRWithOptions(imgPath, resize, params.Deskew, imgutil.DeskewOptions{MaxAngle: params.DeskewMaxAngle})
	tm.Load = time.Since(t0)
	tm.DeskewAngle = dr.Angle
	tm.DeskewApplied = dr.Applied
	tm.DeskewConf = dr.Confidence
	if p.prof != nil {
		p.prof.RecordCPU("CPU", "LoadBGR", float64(tm.Load.Nanoseconds())/1000.0)
		if params.Deskew {
			p.prof.RecordCPU("CPU", "DeskewEstimate", dr.EstimateMS*1000.0)
			if dr.Applied {
				p.prof.RecordCPU("CPU", "DeskewRotate", dr.RotateMS*1000.0)
			}
		}
	}
	if p.stageProf != nil {
		p.stageProf.Detector.Pages++
		p.stageProf.Detector.ImageLoadMS += float64(tm.Load.Nanoseconds()) / 1e6
		if params.Deskew {
			p.stageProf.Detector.DeskewEstimateMS += dr.EstimateMS
			p.stageProf.Detector.DeskewRotateMS += dr.RotateMS
			if dr.Applied {
				p.stageProf.Detector.DeskewAppliedPages++
			}
		}
	}
	if err != nil {
		return nil, tm, err
	}

	t0 = time.Now()
	imW, imH, lineImg, sepImg, detBoxes, tiles, err := p.runDetector(bgr, width, height, params)
	tm.Detect = time.Since(t0)
	tm.Tiles = tiles
	if err != nil {
		return nil, tm, err
	}
	tm.BoxesRaw = len(detBoxes)

	t0 = time.Now()
	inBoxes := make([]textline.InputBox, len(detBoxes))
	for i, b := range detBoxes {
		inBoxes[i] = textline.InputBox{
			CX: b.cx, CY: b.cy, W: b.w, H: b.h,
			Code1: b.c1, Code2: b.c2, Code4: b.c4, Code8: b.c8,
		}
	}
	tlParams := textline.Params{
		RubyCutoff:     params.RubyCutoff,
		RubyBaseCutoff: params.RubyBaseCutoff,
		SpaceCutoff:    params.SpaceCutoff,
		EmphasisCutoff: params.EmphasisCutoff,
		LineValueTh:    params.LineValueTh,
		SepValueTh:     params.SepValueTh,
		SepValueTh2:    params.SepValueTh2,
		AllowWidthNext: params.AllowWidthNext,
		Verbose:        verbose,
	}
	outBoxes, err := textline.Detect(tlParams, imW, imH, lineImg, sepImg, inBoxes)
	tm.LineDetect = time.Since(t0)
	if p.prof != nil {
		p.prof.RecordCPU("CPU", "TextlineDetect", float64(tm.LineDetect.Nanoseconds())/1000.0)
	}
	if p.stageProf != nil {
		p.stageProf.Textline.Calls++
		p.stageProf.Textline.InputBoxes += len(inBoxes)
		p.stageProf.Textline.OutputBoxes += len(outBoxes)
		p.stageProf.Textline.WallMS += float64(tm.LineDetect.Nanoseconds()) / 1e6
	}
	if err != nil {
		return nil, tm, err
	}
	tm.BoxesLine = len(outBoxes)

	t0 = time.Now()
	var tPrep time.Time
	if p.prof != nil || p.stageProf != nil {
		tPrep = time.Now()
	}
	features, featIdx := makeFeatureInput(outBoxes, detBoxes)
	if p.prof != nil || p.stageProf != nil {
		dt := time.Since(tPrep)
		if p.prof != nil {
			p.prof.RecordCPU("CPU", "TransformerPrep", float64(dt.Nanoseconds())/1000.0)
		}
		if p.stageProf != nil {
			p.stageProf.Transformer.FeaturePrepMS += float64(dt.Nanoseconds()) / 1e6
		}
	}
	res, err := p.runTransformer(features, detBoxes, featIdx)
	tm.Transformer = time.Since(t0)
	if err != nil {
		return nil, tm, err
	}

	// Rescale coordinates and apply ruby postprocessing.
	rubyMS := finalizePageResult(res, origW, origH, resize, rubyCfg)
	if p.stageProf != nil && rubyMS > 0 {
		p.stageProf.Transformer.RubyPostMS += rubyMS
	}
	tm.Total = time.Since(tAll)
	if p.stageProf != nil {
		p.stageProf.TotalWallMS += float64(tm.Total.Nanoseconds()) / 1e6
	}
	return res, tm, nil
}

func finalizePageResult(res *Result, origW, origH int, resize float64, rubyCfg config.RubyConfig) float64 {
	inv := float32(1.0 / resize)
	for i := range res.Block {
		res.Block[i].X1 *= inv
		res.Block[i].X2 *= inv
		res.Block[i].Y1 *= inv
		res.Block[i].Y2 *= inv
	}
	for i := range res.Line {
		res.Line[i].X1 *= inv
		res.Line[i].X2 *= inv
		res.Line[i].Y1 *= inv
		res.Line[i].Y2 *= inv
	}
	for i := range res.Box {
		res.Box[i].CX *= inv
		res.Box[i].CY *= inv
		res.Box[i].W *= inv
		res.Box[i].H *= inv
	}

	var rubyMS float64
	if !rubyCfg.RawOutput {
		tRuby := time.Now()
		res.Text = config.ApplyRuby(res.Text, rubyCfg)
		for i := range res.Block {
			res.Block[i].Text = config.ApplyRuby(res.Block[i].Text, rubyCfg)
		}
		for i := range res.Line {
			res.Line[i].Text = config.ApplyRuby(res.Line[i].Text, rubyCfg)
		}
		rubyMS = float64(time.Since(tRuby).Nanoseconds()) / 1e6
	}
	res.ImageWidth = origW
	res.ImageHeight = origH
	return rubyMS
}

// tileStarts returns the minimal covering tile origin coordinates along one axis.
// Adjacent tiles overlap by tileSize - stepPixels (262 px), and stopping once
// origin + tileSize >= dim covers [0, dim) completely without redundant padding-heavy margin tiles.
func tileStarts(dim int) []int {
	starts := []int{0}
	for starts[len(starts)-1]+tileSize < dim {
		starts = append(starts, starts[len(starts)-1]+stepPixels)
	}
	return starts
}

func detectorGridSize(width, height int) (imW, imH int) {
	imW = mapSize
	if width >= tileSize {
		imW = (((width + tileSize) / stepPixels + 1) * stepPixels) / 4
	}
	imH = mapSize
	if height >= tileSize {
		imH = (((height + tileSize) / stepPixels + 1) * stepPixels) / 4
	}
	return imW, imH
}

func prepTileU8(tileU8, bgr []byte, width, height, xi, yi int) {
	validH := min(tileSize, height-yi)
	if validH < 0 {
		validH = 0
	}
	validW := min(tileSize, width-xi)
	if validW < 0 {
		validW = 0
	}
	validRowBytes := validW * 3
	const dstRowBytes = tileSize * 3
	for y := 0; y < validH; y++ {
		dstOff := y * dstRowBytes
		srcOff := (yi+y)*width*3 + xi*3
		copy(tileU8[dstOff:dstOff+validRowBytes], bgr[srcOff:srcOff+validRowBytes])
		if validRowBytes < dstRowBytes {
			copy(tileU8[dstOff+validRowBytes:dstOff+dstRowBytes], ffTileRow[:dstRowBytes-validRowBytes])
		}
	}
	for y := validH; y < tileSize; y++ {
		dstOff := y * dstRowBytes
		copy(tileU8[dstOff:dstOff+dstRowBytes], ffTileRow[:])
	}
}

func makeCutLogit(cutOff float32) (cutLogit float32, useLogitFilter bool) {
	if cutOff > 0 && cutOff < 1 {
		// Subtract small safety margin so float32 boundary logits are never skipped.
		return float32(math.Log(float64(cutOff)/(1.0-float64(cutOff)))) - 1e-5, true
	}
	return 0, false
}

func initLogitPlane(n int) []float32 {
	out := make([]float32, n)
	negInf := float32(math.Inf(-1))
	for i := range out {
		out[i] = negInf
	}
	return out
}

func finalizeLineSepSigmoid(lineLogit, sepLogit []float32) {
	for i, v := range lineLogit {
		if v > -1e20 {
			lineLogit[i] = sigmoid32(v)
		} else {
			lineLogit[i] = 0
		}
	}
	for i, v := range sepLogit {
		if v > -1e20 {
			sepLogit[i] = sigmoid32(v)
		} else {
			sepLogit[i] = 0
		}
	}
}

func extractTilePeaks(
	maps, fullFeat []float32,
	compact engine.DetectorCompactResult,
	xi, yi, width, height, imW int,
	edgeLow, edgeHigh float64,
	cutOff, cutLogit float32,
	useLogitFilter bool,
	lineLogit, sepLogit []float32,
	rawBoxes []detBox,
) ([]detBox, error) {
	const mapPlane = mapSize * mapSize
	type peak struct {
		idx int
		p   float32
	}
	var peaks []peak

	// Fast compact mode: line/sep come from compact.LineSep [2*mapPlane],
	// and peak candidates/regressions come directly from GPU-compacted PeakIdx/PeakHM.
	if fullFeat == nil {
		lineSrc := compact.LineSep[:mapPlane]
		sepSrc := compact.LineSep[mapPlane : 2*mapPlane]
		yStart, yEnd := 0, mapSize
		if yi > 0 {
			yStart = int(math.Ceil(edgeLow))
		}
		if yi+tileSize < height {
			if e := int(math.Floor(edgeHigh)) + 1; e < yEnd {
				yEnd = e
			}
		}
		if maxY := (height - yi + 3) / 4; maxY < yEnd {
			yEnd = maxY
		}
		xStart, xEnd := 0, mapSize
		if xi > 0 {
			xStart = int(math.Ceil(edgeLow))
		}
		if xi+tileSize < width {
			if e := int(math.Floor(edgeHigh)) + 1; e < xEnd {
				xEnd = e
			}
		}
		if maxX := (width - xi + 3) / 4; maxX < xEnd {
			xEnd = maxX
		}
		xi4 := xi / 4
		yi4 := yi / 4
		for y := yStart; y < yEnd; y++ {
			srcRow := y * mapSize
			dstRow := (yi4 + y) * imW
			for x := xStart; x < xEnd; x++ {
				j := srcRow + x
				mi := dstRow + xi4 + x
				if lv := lineSrc[j]; lv > lineLogit[mi] {
					lineLogit[mi] = lv
				}
				if sv := sepSrc[j]; sv > sepLogit[mi] {
					sepLogit[mi] = sv
				}
			}
		}
		type cpeak struct {
			slot int
			idx  int
			p    float32
		}
		var cpeaks []cpeak
		for slot, ju := range compact.PeakIdx {
			j := int(ju)
			y := j / mapSize
			x := j - y*mapSize
			if y < yStart || y >= yEnd || x < xStart || x >= xEnd {
				continue
			}
			pv := compact.PeakHM[slot*10+1]
			if useLogitFilter && pv <= cutLogit {
				continue
			}
			pk := sigmoid32(pv)
			if pk > cutOff {
				cpeaks = append(cpeaks, cpeak{slot: slot, idx: j, p: pk})
			}
		}
		sort.Slice(cpeaks, func(i, j int) bool { return cpeaks[i].p > cpeaks[j].p })
		for _, pk := range cpeaks {
			reg := compact.PeakHM[pk.slot*10 : pk.slot*10+10]
			w := float32(math.Exp(float64(reg[2])-3.0) * 1024.0)
			h := float32(math.Exp(float64(reg[3])-3.0) * 1024.0)
			if w*h <= 0 {
				continue
			}
			x := pk.idx % mapSize
			y := pk.idx / mapSize
			db := detBox{
				score: pk.p,
				cx:    float32(x*4 + xi),
				cy:    float32(y*4 + yi),
				w:     w,
				h:     h,
				c1:    sigmoid32(reg[6]),
				c2:    sigmoid32(reg[7]),
				c4:    sigmoid32(reg[8]),
				c8:    sigmoid32(reg[9]),
			}
			copy(db.feat[:], compact.PeakFeat[pk.slot*100:(pk.slot+1)*100])
			rawBoxes = append(rawBoxes, db)
		}
		return rawBoxes, nil
	}

	for y := 0; y < mapSize; y++ {
		if yi+y*4 >= height {
			continue
		}
		if yi > 0 && float64(y) < edgeLow {
			continue
		}
		if yi+tileSize < height && float64(y) > edgeHigh {
			continue
		}
		yIS := yi/4 + y
		rowBase := yIS * imW
		for x := 0; x < mapSize; x++ {
			if xi+x*4 >= width {
				continue
			}
			if xi > 0 && float64(x) < edgeLow {
				continue
			}
			if xi+tileSize < width && float64(x) > edgeHigh {
				continue
			}
			j := y*mapSize + x
			mi := rowBase + (xi/4 + x)
			lv := maps[4*mapPlane+j]
			if lv > lineLogit[mi] {
				lineLogit[mi] = lv
			}
			sv := maps[5*mapPlane+j]
			if sv > sepLogit[mi] {
				sepLogit[mi] = sv
			}
			pv := maps[1*mapPlane+j]
			if useLogitFilter && pv <= cutLogit {
				continue
			}
			pk := sigmoid32(pv)
			if pk > cutOff {
				peaks = append(peaks, peak{idx: j, p: pk})
			}
		}
	}

	sort.Slice(peaks, func(i, j int) bool { return peaks[i].p > peaks[j].p })
	for _, pk := range peaks {
		j := pk.idx
		w := float32(math.Exp(float64(maps[2*mapPlane+j])-3.0) * 1024.0)
		h := float32(math.Exp(float64(maps[3*mapPlane+j])-3.0) * 1024.0)
		if w*h <= 0 {
			continue
		}
		x := j % mapSize
		y := j / mapSize
		db := detBox{
			score: pk.p,
			cx:    float32(x*4 + xi),
			cy:    float32(y*4 + yi),
			w:     w,
			h:     h,
			c1:    sigmoid32(maps[6*mapPlane+j]),
			c2:    sigmoid32(maps[7*mapPlane+j]),
			c4:    sigmoid32(maps[8*mapPlane+j]),
			c8:    sigmoid32(maps[9*mapPlane+j]),
		}
		if fullFeat != nil {
			for k := 0; k < 100; k++ {
				db.feat[k] = fullFeat[k*mapPlane+j]
			}
		} else {
			ju := uint32(j)
			slot := sort.Search(len(compact.PeakIdx), func(i int) bool { return compact.PeakIdx[i] >= ju })
			if slot >= len(compact.PeakIdx) || compact.PeakIdx[slot] != ju {
				return rawBoxes, fmt.Errorf("compact peak missing idx=%d (score=%g)", j, pk.p)
			}
			copy(db.feat[:], compact.PeakFeat[slot*100:(slot+1)*100])
		}
		rawBoxes = append(rawBoxes, db)
	}
	return rawBoxes, nil
}

func filterBoxesBG(bgr []byte, width, height int, rawBoxes []detBox, blankCutoff float64) []detBox {
	bgFiltered := make([]detBox, 0, len(rawBoxes))
	for _, b := range rawBoxes {
		var rHist, gHist, bHist [256]int
		isColor := false
		minX := int(b.cx - b.w/2)
		maxX := int(b.cx + b.w/2)
		minY := int(b.cy - b.h/2)
		maxY := int(b.cy + b.h/2)
		for y := minY; y <= maxY; y++ {
			if y < 0 || y >= height {
				continue
			}
			row := y * width * 3
			for x := minX; x < maxX; x++ {
				if x < 0 || x >= width {
					continue
				}
				si := row + x*3
				bv, gv, rv := bgr[si], bgr[si+1], bgr[si+2]
				if !isColor {
					if bv == gv && gv == rv {
						bHist[bv]++
						continue
					}
					gHist = bHist
					rHist = bHist
					isColor = true
				}
				bHist[bv]++
				gHist[gv]++
				rHist[rv]++
			}
		}
		var maxDist float64
		if !isColor {
			maxDist = distHist(&bHist)
		} else {
			maxDist = math.Max(distHist(&rHist), math.Max(distHist(&gHist), distHist(&bHist)))
		}
		if maxDist > blankCutoff {
			bgFiltered = append(bgFiltered, b)
		}
	}
	return bgFiltered
}

func filterBoxesNMS(imW, imH int, sepImg []float32, bgFiltered []detBox, cutOff float32) []detBox {
	sort.Slice(bgFiltered, func(i, j int) bool { return bgFiltered[i].score > bgFiltered[j].score })
	selected := make([]detBox, 0, len(bgFiltered))
	for _, b := range bgFiltered {
		if b.score < cutOff {
			break
		}
		area0 := b.w * b.h
		pass := true
		fw := int(b.w + 1)
		fh := int(b.h + 1)
		var fillMap []bool

		for _, s := range selected {
			area1 := s.w * s.h
			ix0 := max(b.cx-b.w/2, s.cx-s.w/2)
			iy0 := max(b.cy-b.h/2, s.cy-s.h/2)
			ix1 := min(b.cx+b.w/2, s.cx+s.w/2)
			iy1 := min(b.cy+b.h/2, s.cy+s.h/2)
			iw := max(ix1-ix0, float32(0))
			ih := max(iy1-iy0, float32(0))
			inter := iw * ih
			union := area0 + area1 - inter
			iou := float32(0)
			if union > 0 {
				iou = inter / union
			}
			if iou > 0.5 || inter > area0*0.75 {
				pass = false
				break
			}
			if iou > 0 && fw > 0 && fh > 0 {
				if fillMap == nil {
					fillMap = make([]bool, fw*fh)
				}
				p1x := max(0, int(ix0-(b.cx-b.w/2)))
				p2x := min(fw, int(ix1-(b.cx-b.w/2)+1))
				p1y := max(0, int(iy0-(b.cy-b.h/2)))
				p2y := min(fh, int(iy1-(b.cy-b.h/2)+1))
				for yy := p1y; yy < p2y; yy++ {
					for xx := p1x; xx < p2x; xx++ {
						fillMap[yy*fw+xx] = true
					}
				}
				filled := 0
				for _, v := range fillMap {
					if v {
						filled++
					}
				}
				if float64(filled)/float64(fw*fh) > 0.5 {
					pass = false
					break
				}
			}
		}
		if pass {
			x := int(b.cx / 4)
			y := int(b.cy / 4)
			if x >= 0 && x < imW && y >= 0 && y < imH && sepImg[y*imW+x] > 0.5 {
				pass = false
			}
		}
		if pass {
			selected = append(selected, b)
		}
	}
	return selected
}

func (p *Pipeline) runDetector(bgr []byte, width, height int, params config.ParamConfig) (int, int, []float32, []float32, []detBox, int, error) {
	imW, imH := detectorGridSize(width, height)
	lineImg := initLogitPlane(imW * imH)
	sepImg := initLogitPlane(imW * imH)

	const plane = tileSize * tileSize
	var rawBoxes []detBox
	tileCount := 0

	edgeLow := float64(mapSize) * (1.0 - stepRatio) / 2.0
	edgeHigh := float64(mapSize) * (1.0 - (1.0-stepRatio)/2.0)
	cutLogit, useLogitFilter := makeCutLogit(params.DetectCutOff)

	xs := tileStarts(width)
	ys := tileStarts(height)
	type tileCoord struct{ xi, yi int }
	coords := make([]tileCoord, 0, len(xs)*len(ys))
	for _, yi := range ys {
		for _, xi := range xs {
			coords = append(coords, tileCoord{xi, yi})
		}
	}
	detB := max(1, int(p.det.BatchSize))
	tileBufs := make([][]byte, detB)
	for b := range tileBufs {
		tileBufs[b] = make([]byte, 3*plane)
	}
	for i0 := 0; i0 < len(coords); i0 += detB {
		n := min(detB, len(coords)-i0)
		tileCount += n
		var tTilePrep time.Time
		if p.prof != nil || p.stageProf != nil {
			tTilePrep = time.Now()
		}
		for b := 0; b < n; b++ {
			c := coords[i0+b]
			prepTileU8(tileBufs[b], bgr, width, height, c.xi, c.yi)
		}
		for b := n; b < detB; b++ {
			copy(tileBufs[b], tileBufs[0])
		}
		if p.prof != nil || p.stageProf != nil {
			dt := time.Since(tTilePrep)
			if p.prof != nil {
				p.prof.RecordCPU("CPU", "DetTilePrep", float64(dt.Nanoseconds())/1000.0)
			}
			if p.stageProf != nil {
				p.stageProf.Detector.TilePrepMS += float64(dt.Nanoseconds()) / 1e6
			}
		}

		var tInfer time.Time
		if p.stageProf != nil {
			tInfer = time.Now()
		}
		var compacts []engine.DetectorCompactResult
		var err error
		if p.prof != nil {
			compacts, err = p.det.RunDetectorCompactBatchViewProfiled(p.prof, "TextDetector", tileBufs, params.DetectCutOff)
		} else {
			compacts, err = p.det.RunDetectorCompactBatchView(tileBufs, params.DetectCutOff)
		}
		if err != nil {
			return 0, 0, nil, nil, nil, tileCount, err
		}
		if p.stageProf != nil {
			p.stageProf.Detector.InferMS += float64(time.Since(tInfer).Nanoseconds()) / 1e6
			p.stageProf.Detector.Tiles += n
		}

		var tPeak time.Time
		if p.prof != nil || p.stageProf != nil {
			tPeak = time.Now()
		}
		for b := 0; b < n; b++ {
			c := coords[i0+b]
			compact := compacts[b]
			var maps []float32
			var fullFeat []float32
			if compact.TotalPeaks > uint32(len(compact.PeakIdx)) {
				// Rare >1024 peaks fallback: run standard FP32 path to guarantee zero dropped peaks.
				tileF32 := make([]float32, detB*3*plane)
				for sb := 0; sb < detB; sb++ {
					tb := tileBufs[sb]
					base := sb * 3 * plane
					for pix := 0; pix < plane; pix++ {
						si := pix * 3
						tileF32[base+pix] = u8NormLUT[tb[si]]
						tileF32[base+plane+pix] = u8NormLUT[tb[si+1]]
						tileF32[base+2*plane+pix] = u8NormLUT[tb[si+2]]
					}
				}
				var outs map[string][]float32
				if p.prof != nil {
					outs, err = p.det.RunViewProfiled(p.prof, "TextDetector", map[string]any{"image": tileF32})
				} else {
					outs, err = p.det.RunView(map[string]any{"image": tileF32})
				}
				if err != nil {
					return 0, 0, nil, nil, nil, tileCount, err
				}
				const hmElems = 10 * mapSize * mapSize
				const featElems = 100 * mapSize * mapSize
				maps = outs["heatmap"][b*hmElems : (b+1)*hmElems]
				fullFeat = outs["feature"][b*featElems : (b+1)*featElems]
			}
			rawBoxes, err = extractTilePeaks(
				maps, fullFeat, compact,
				c.xi, c.yi, width, height, imW,
				edgeLow, edgeHigh,
				params.DetectCutOff, cutLogit, useLogitFilter,
				lineImg, sepImg, rawBoxes,
			)
			if err != nil {
				return 0, 0, nil, nil, nil, tileCount, err
			}
		}
		if p.prof != nil || p.stageProf != nil {
			dt := time.Since(tPeak)
			if p.prof != nil {
				p.prof.RecordCPU("CPU", "DetPeakPostProc", float64(dt.Nanoseconds())/1000.0)
			}
			if p.stageProf != nil {
				p.stageProf.Detector.PeakExtractMS += float64(dt.Nanoseconds()) / 1e6
			}
		}
	}

	var tSig time.Time
	if p.prof != nil || p.stageProf != nil {
		tSig = time.Now()
	}
	finalizeLineSepSigmoid(lineImg, sepImg)
	if p.prof != nil || p.stageProf != nil {
		dt := time.Since(tSig)
		if p.prof != nil {
			p.prof.RecordCPU("CPU", "DetPeakPostProc", float64(dt.Nanoseconds())/1000.0)
		}
		if p.stageProf != nil {
			p.stageProf.Detector.PeakExtractMS += float64(dt.Nanoseconds()) / 1e6
		}
	}

	var tBG time.Time
	if p.prof != nil || p.stageProf != nil {
		tBG = time.Now()
	}
	bgFiltered := filterBoxesBG(bgr, width, height, rawBoxes, params.BlankCutoff)
	var tNMS time.Time
	if p.prof != nil || p.stageProf != nil {
		tNMS = time.Now()
		if p.prof != nil {
			p.prof.RecordCPU("CPU", "DetBGFilter", float64(tNMS.Sub(tBG).Nanoseconds())/1000.0)
		}
		if p.stageProf != nil {
			p.stageProf.Detector.BGFilterMS += float64(tNMS.Sub(tBG).Nanoseconds()) / 1e6
			p.stageProf.Detector.RawBoxes += len(rawBoxes)
			p.stageProf.Detector.AfterBGBoxes += len(bgFiltered)
		}
	}

	selected := filterBoxesNMS(imW, imH, sepImg, bgFiltered, params.DetectCutOff)
	if p.prof != nil || p.stageProf != nil {
		dt := time.Since(tNMS)
		if p.prof != nil {
			p.prof.RecordCPU("CPU", "DetNMSFilter", float64(dt.Nanoseconds())/1000.0)
		}
		if p.stageProf != nil {
			p.stageProf.Detector.NMSFilterMS += float64(dt.Nanoseconds()) / 1e6
			p.stageProf.Detector.SelectedBoxes += len(selected)
		}
	}

	return imW, imH, lineImg, sepImg, selected, tileCount, nil
}

func makeFeatureInput(boxes []textline.OutputBox, detBoxes []detBox) ([]float32, []featIdxInfo) {
	count := len(detBoxes)
	features := make([]float32, 0, len(boxes)*encoderDim)
	featIdx := make([]featIdxInfo, 0, len(boxes))

	prevBlock := 0
	prevIdx := 0
	vertical := 0

	for _, b := range boxes {
		id := int(b.ID)
		if id < 0 || id >= count {
			continue
		}
		block := int(b.Block)
		idx := int(b.Idx)
		subIdx := int(b.SubIdx)
		subType := int(b.SubType)

		if prevBlock != block {
			prevBlock = block
			var g [encoderDim]float32
			g[100] = float32(5 * vertical)
			g[105] = 5
			features = append(features, g[:]...)
			featIdx = append(featIdx, featIdxInfo{id: -1, block: -1, idx: -1, subIdx: -1, subType: -1})
			prevIdx = -1
		}
		if prevIdx != idx {
			prevIdx = idx
			var g [encoderDim]float32
			g[100] = float32(5 * vertical)
			g[105] = 5
			features = append(features, g[:]...)
			featIdx = append(featIdx, featIdxInfo{id: -1, block: -1, idx: -1, subIdx: -1, subType: -1})
		}

		ruby, rubyBase, space, emphasis := 0, 0, 0, 0
		if (subType & 6) == 6 {
			ruby = 1
		} else if (subType & 6) == 2 {
			rubyBase = 1
		}
		if (subType & 8) == 8 {
			space = 1
		}
		if (subType & 16) == 16 {
			emphasis = 1
		}
		if (subType & 1) == 0 {
			vertical = 0
		} else {
			vertical = 1
		}

		features = append(features, detBoxes[id].feat[:]...)
		features = append(features,
			float32(vertical*5),
			float32(rubyBase*5),
			float32(ruby*5),
			float32(space*5),
			float32(emphasis*5),
			0,
		)
		featIdx = append(featIdx, featIdxInfo{id: id, block: block, idx: idx, subIdx: subIdx, subType: subType})
	}
	return features, featIdx
}

func softmaxRows(logits []float32, lastDim int) []float32 {
	rows := len(logits) / lastDim
	out := make([]float32, len(logits))
	for r := 0; r < rows; r++ {
		base := r * lastDim
		mx := float32(math.Inf(-1))
		for j := 0; j < lastDim; j++ {
			if logits[base+j] > mx {
				mx = logits[base+j]
			}
		}
		sum := float64(0)
		for j := 0; j < lastDim; j++ {
			e := math.Exp(float64(logits[base+j] - mx))
			out[base+j] = float32(e)
			sum += e
		}
		inv := float32(1.0 / sum)
		for j := 0; j < lastDim; j++ {
			out[base+j] *= inv
		}
	}
	return out
}

type idxProb struct {
	idx int
	p   float32
}

func topKRows(probs []float32, lastDim, k int) []idxProb {
	rows := len(probs) / lastDim
	out := make([]idxProb, rows*k)
	buf := make([]idxProb, lastDim)
	for r := 0; r < rows; r++ {
		base := r * lastDim
		for j := 0; j < lastDim; j++ {
			buf[j] = idxProb{idx: j, p: probs[base+j]}
		}
		// Partial selection of top k elements.
		for i := 0; i < k; i++ {
			best := i
			for j := i + 1; j < lastDim; j++ {
				if buf[j].p > buf[best].p {
					best = j
				}
			}
			buf[i], buf[best] = buf[best], buf[i]
			out[r*k+i] = buf[i]
		}
	}
	return out
}

func softmaxTopK5(logits []float32, lastDim int, out []idxProb) {
	rows := len(logits) / lastDim
	negInf := float32(math.Inf(-1))
	for r := 0; r < rows; r++ {
		base := r * lastDim
		row := logits[base : base+lastDim]
		var top [5]struct {
			idx int
			val float32
		}
		for i := 0; i < 5; i++ {
			top[i].idx = -1
			top[i].val = negInf
		}
		mx := negInf
		for j, v := range row {
			if v > mx {
				mx = v
			}
			if v > top[4].val {
				pos := 4
				for pos > 0 && v > top[pos-1].val {
					top[pos] = top[pos-1]
					pos--
				}
				top[pos].idx = j
				top[pos].val = v
			}
		}
		// exp(-25) ~= 1.4e-11, well below FP32 relative precision.
		cut := mx - 25.0
		sum := 0.0
		for _, v := range row {
			if v > cut {
				sum += math.Exp(float64(v - mx))
			}
		}
		inv := 1.0 / sum
		outBase := r * 5
		for i := 0; i < 5; i++ {
			if top[i].idx >= 0 {
				out[outBase+i] = idxProb{
					idx: top[i].idx,
					p:   float32(math.Exp(float64(top[i].val-mx)) * inv),
				}
			} else {
				out[outBase+i] = idxProb{idx: 0, p: 0}
			}
		}
	}
}

func isUnicodeSpace(c rune) bool {
	return (c >= 0x9 && c <= 0xD) || c == 0x20 || c == 0x85 || c == 0xA0 ||
		c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 ||
		c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000
}

type chunkState struct {
	prevJ    int
	curJ     int
	keepBack int
	iter     int
	decIn    [maxDecoderLen]int64
	predOut  [maxDecoderLen]int
}

type lineBufEntry struct {
	prevJ   int
	curJ    int
	predStr []rune
}

type trCand struct {
	code int
	prob float64
}

const (
	encInElems  = maxEncoderLen * encoderDim
	encOutElems = maxEncoderLen * encoderOutDim
	decRepCount = 8
)

var (
	trSOT [encoderDim]float32
	trEOT [encoderDim]float32
)

func init() {
	for i := 0; i < 100; i++ {
		if i%2 == 0 {
			trSOT[i], trEOT[i] = 5, -5
		} else {
			trSOT[i], trEOT[i] = -5, 5
		}
	}
}

func buildTransformerChunks(features []float32) ([]chunkState, []float32, []float32) {
	maxFeatures := len(features) / encoderDim
	if maxFeatures == 0 {
		return nil, nil, nil
	}

	var chunks []chunkState
	var allEncIn []float32
	var allKeyMask []float32

	curI, curJ, prevJ, keepBack := 0, 0, 0, 0
	for curI < maxFeatures {
		r, s := 0, 0
		limit := min(curI+maxEncoderLen-3, maxFeatures)
		for k := curI; k < limit; k++ {
			if features[k*encoderDim+103] > 0 {
				r++
			}
			if s == 0 && features[k*encoderDim+101] > 0 {
				r += 3
				s = 1
			} else if s == 1 && features[k*encoderDim+102] > 0 {
				s = 2
			} else if s == 2 && features[k*encoderDim+102] == 0 {
				s = 0
			}
		}
		curJ = min(maxFeatures, curI+(maxEncoderLen-3-r))

		for j := curI + 1; j < curJ; j++ {
			if features[j*encoderDim+100] != features[curI*encoderDim+100] {
				curJ = j
				break
			}
		}
		if curJ < maxFeatures-1 && curI+1 < curJ-1 {
			for j := curI + 1; j < curJ-1; j++ {
				if features[j*encoderDim+105] > 0 && features[(j+1)*encoderDim+105] > 0 {
					curJ = j + 2
					break
				}
			}
		}
		if curJ < maxFeatures && curJ > 1 && features[(curJ-1)*encoderDim+105] == 0 {
			for j := curJ - 1; j >= curI+1; j-- {
				if features[j*encoderDim+101] == 0 && features[j*encoderDim+102] == 0 {
					curJ = j + 1
					break
				}
			}
		}
		if prevJ == curJ {
			keepBack = 0
			curI = curJ
			continue
		}

		cIdx := len(chunks)
		var cs chunkState
		cs.prevJ = prevJ
		cs.curJ = curJ
		cs.keepBack = keepBack
		for i := range cs.decIn {
			cs.decIn[i] = decoderMSK
		}
		cs.decIn[0] = decoderSOT
		chunks = append(chunks, cs)

		allEncIn = append(allEncIn, make([]float32, encInElems)...)
		encIn := allEncIn[cIdx*encInElems : (cIdx+1)*encInElems]
		copy(encIn[0:encoderDim], trSOT[:])
		n := curJ - curI
		copy(encIn[encoderDim:(1+n)*encoderDim], features[curI*encoderDim:curJ*encoderDim])
		copy(encIn[(1+n)*encoderDim:(2+n)*encoderDim], trEOT[:])

		allKeyMask = append(allKeyMask, make([]float32, maxEncoderLen)...)
		keyMask := allKeyMask[cIdx*maxEncoderLen : (cIdx+1)*maxEncoderLen]
		for i := 0; i < maxEncoderLen; i++ {
			if i < 2+n {
				keyMask[i] = 0
			} else {
				keyMask[i] = float32(math.Inf(-1))
			}
		}

		if curJ < maxFeatures {
			prevJ = curJ
			keepBack = 0
			curI = curJ
		} else {
			break
		}
	}
	return chunks, allEncIn, allKeyMask
}

func updateChunkFromTopK(cs *chunkState, tk1, tk2, tk3 engine.TopK5Result, slot int, chosen []trCand, candsBuf *[125]trCand) (retired bool, earlyStop bool) {
	for i := 0; i < maxDecoderLen; i++ {
		rowBase := (slot*maxDecoderLen + i) * 5
		cands := candsBuf[:0]
		for j1 := 0; j1 < 5; j1++ {
			x1 := idxProb{idx: int(tk1.Idx[rowBase+j1]), p: tk1.Prob[rowBase+j1]}
			if len(cands) > 0 && x1.p < 0.1 {
				break
			}
			for j2 := 0; j2 < 5; j2++ {
				x2 := idxProb{idx: int(tk2.Idx[rowBase+j2]), p: tk2.Prob[rowBase+j2]}
				if len(cands) > 0 && x2.p < 0.1 {
					break
				}
				for j3 := 0; j3 < 5; j3++ {
					x3 := idxProb{idx: int(tk3.Idx[rowBase+j3]), p: tk3.Prob[rowBase+j3]}
					if len(cands) > 0 && x3.p < 0.1 {
						break
					}
					if x1.p <= 0 || x2.p <= 0 || x3.p <= 0 {
						continue
					}
					// Fixed from original logf(1097) typo to math.Log(float64(x3.p)).
					prob := math.Exp((math.Log(float64(x1.p)) + math.Log(float64(x2.p)) + math.Log(float64(x3.p))) / 3.0)
					cands = append(cands, trCand{code: decodeID(x1.idx, x2.idx, x3.idx), prob: prob})
				}
			}
		}
		sort.Slice(cands, func(a, b int) bool { return cands[a].prob > cands[b].prob })
		// Fixed from original int p_code truncation to float64.
		best := cands[0]
		for _, cd := range cands {
			if cd.code <= 0x3FFFF {
				best = cd
				break
			}
		}
		chosen[i] = best
		cs.predOut[i] = best.code
	}

	if cs.iter > 0 {
		done := 0
		for _, cd := range chosen {
			if cd.code == 0 || cd.prob > 0.99 {
				done++
			}
		}
		if done == maxDecoderLen {
			return true, true
		}
	}
	if cs.iter == decRepCount-1 {
		return true, false
	}
	pTh := 1.0 - float64(cs.iter+1)/float64(decRepCount)
	for i := 0; i < maxDecoderLen-1; i++ {
		if chosen[i].prob < pTh {
			cs.decIn[i+1] = decoderMSK
		} else {
			cs.decIn[i+1] = int64(chosen[i].code)
		}
	}
	cs.iter++
	return false, false
}

func reconstructResult(chunks []chunkState, detBoxes []detBox, featIdx []featIdxInfo) *Result {
	res := &Result{
		Block: make([]BlockInfo, 0),
		Box:   make([]BoxInfo, 0),
		Line:  make([]LineInfo, 0),
	}
	if len(chunks) == 0 {
		return res
	}

	var lineBuf []lineBufEntry
	var resultTxt []rune
	for c := range chunks {
		cs := &chunks[c]
		var predStr []rune
		for _, code := range cs.predOut {
			if code == 0 || code == decoderEOT {
				break
			}
			if (code >= 0xD800 && code <= 0xDFFF) || code > 0x3FFFF {
				predStr = append(predStr, 0xFFFD)
			} else {
				predStr = append(predStr, rune(code))
			}
		}
		if cs.keepBack < len(predStr) {
			part := append([]rune(nil), predStr[cs.keepBack:]...)
			lineBuf = append(lineBuf, lineBufEntry{prevJ: cs.prevJ, curJ: cs.curJ, predStr: part})
			resultTxt = append(resultTxt, part...)
		}
	}

	// Reconstruct line and box metadata matching Transformer.cpp.
	lineX1, lineX2, lineY1, lineY2 := float32(-2000), float32(-2000), float32(-2000), float32(-2000)
	lineVert, blockIdx, lineIdx := 0, -1, -1
	var lineText []rune
	flushLine := func() {
		if len(lineText) > 0 {
			res.Line = append(res.Line, LineInfo{
				BlockIdx: blockIdx, LineIdx: lineIdx, Text: string(lineText),
				Vertical: lineVert, X1: lineX1, Y1: lineY1, X2: lineX2, Y2: lineY2,
			})
			lineX1, lineX2, lineY1, lineY2 = -2000, -2000, -2000, -2000
			lineVert = 0
			lineText = nil
		}
	}

	for _, ld := range lineBuf {
		k := ld.prevJ
		for _, c := range ld.predStr {
			if c == 0xFFF9 || c == 0xFFFA || c == 0xFFFB {
				lineText = append(lineText, c)
				continue
			}
			if k >= len(featIdx) {
				break
			}
			if featIdx[k].id < 0 || c == '\n' {
				flushLine()
				for k < len(featIdx) && featIdx[k].id < 0 {
					k++
					if k >= ld.curJ {
						goto nextLineBuf
					}
				}
				if c == '\n' {
					continue
				}
			}
			if isUnicodeSpace(c) {
				lineText = append(lineText, c)
				continue
			}
			fi := featIdx[k]
			blockIdx = fi.block
			lineIdx = fi.idx
			db := detBoxes[fi.id]
			ruby, rubyBase, emphasis, vertical := 0, 0, 0, 0
			if (fi.subType & 6) == 6 {
				ruby = 1
			} else if (fi.subType & 6) == 2 {
				rubyBase = 1
			}
			if (fi.subType & 16) == 16 {
				emphasis = 1
			}
			if (fi.subType & 1) == 1 {
				vertical = 1
			}
			lineVert = vertical
			if ruby == 0 {
				if lineX1 < -1000 {
					lineX1 = db.cx - db.w/2
				} else {
					lineX1 = min(lineX1, db.cx-db.w/2)
				}
				if lineX2 < -1000 {
					lineX2 = db.cx + db.w/2
				} else {
					lineX2 = max(lineX2, db.cx+db.w/2)
				}
				if lineY1 < -1000 {
					lineY1 = db.cy - db.h/2
				} else {
					lineY1 = min(lineY1, db.cy-db.h/2)
				}
				if lineY2 < -1000 {
					lineY2 = db.cy + db.h/2
				} else {
					lineY2 = max(lineY2, db.cy+db.h/2)
				}
			}
			lineText = append(lineText, c)
			res.Box = append(res.Box, BoxInfo{
				BlockIdx: blockIdx, LineIdx: lineIdx, SubIdx: fi.subIdx,
				Text: string(c), Vertical: vertical,
				CX: db.cx, CY: db.cy, W: db.w, H: db.h,
				Ruby: ruby, RubyBase: rubyBase, Emphasis: emphasis,
			})
			k++
			if k >= ld.curJ {
				break
			}
		}
	nextLineBuf:
	}
	flushLine()

	// Reconstruct blocks matching Transformer.cpp.
	bX1, bX2, bY1, bY2 := float32(-2000), float32(-2000), float32(-2000), float32(-2000)
	bVert, curBlock := 0, -1
	var bText bytes.Buffer
	flushBlock := func() {
		if bText.Len() > 0 {
			res.Block = append(res.Block, BlockInfo{
				BlockIdx: curBlock, Text: bText.String(),
				Vertical: bVert, X1: bX1, Y1: bY1, X2: bX2, Y2: bY2,
			})
			bX1, bX2, bY1, bY2 = -2000, -2000, -2000, -2000
			bVert = 0
			bText.Reset()
		}
	}
	for _, ln := range res.Line {
		if curBlock != ln.BlockIdx {
			flushBlock()
			curBlock = ln.BlockIdx
		}
		if bX1 < -1000 {
			bX1 = ln.X1
		} else {
			bX1 = min(bX1, ln.X1)
		}
		if bX2 < -1000 {
			bX2 = ln.X2
		} else {
			bX2 = max(bX2, ln.X2)
		}
		if bY1 < -1000 {
			bY1 = ln.Y1
		} else {
			bY1 = min(bY1, ln.Y1)
		}
		if bY2 < -1000 {
			bY2 = ln.Y2
		} else {
			bY2 = max(bY2, ln.Y2)
		}
		bText.WriteString(ln.Text)
		bText.WriteByte('\n')
		bVert = ln.Vertical
	}
	flushBlock()
	res.Text = string(resultTxt)
	return res
}

func (p *Pipeline) runTransformer(features []float32, detBoxes []detBox, featIdx []featIdxInfo) (*Result, error) {
	chunks, allEncIn, allKeyMask := buildTransformerChunks(features)
	numChunks := len(chunks)
	if numChunks == 0 {
		return &Result{
			Block: make([]BlockInfo, 0),
			Box:   make([]BoxInfo, 0),
			Line:  make([]LineInfo, 0),
		}, nil
	}

	// 1. Batched TransformerEncoder pass.
	encB := p.enc.BatchSize
	if encB < 1 {
		encB = 1
	}
	encInBatch := make([]float32, encB*encInElems)
	keyMaskBatch := make([]float32, encB*maxEncoderLen)
	allEncOut := make([]float32, numChunks*encOutElems)

	for base := 0; base < numChunks; base += encB {
		n := min(encB, numChunks-base)
		copy(encInBatch[:n*encInElems], allEncIn[base*encInElems:(base+n)*encInElems])
		copy(keyMaskBatch[:n*maxEncoderLen], allKeyMask[base*maxEncoderLen:(base+n)*maxEncoderLen])
		for s := n; s < encB; s++ {
			copy(encInBatch[s*encInElems:(s+1)*encInElems], encInBatch[:encInElems])
			copy(keyMaskBatch[s*maxEncoderLen:(s+1)*maxEncoderLen], keyMaskBatch[:maxEncoderLen])
		}
		var tEnc time.Time
		if p.stageProf != nil {
			tEnc = time.Now()
		}
		var encOuts map[string][]float32
		var err error
		if p.prof != nil {
			encOuts, err = p.enc.RunViewProfiled(p.prof, "TransformerEncoder", map[string]any{
				"encoder_input": encInBatch,
				"key_mask":      keyMaskBatch,
			})
		} else {
			encOuts, err = p.enc.RunView(map[string]any{
				"encoder_input": encInBatch,
				"key_mask":      keyMaskBatch,
			})
		}
		if p.stageProf != nil {
			p.stageProf.Transformer.Chunks += n
			p.stageProf.Transformer.EncoderCalls++
			p.stageProf.Transformer.EncoderMS += float64(time.Since(tEnc).Nanoseconds()) / 1e6
		}
		if err != nil {
			return nil, err
		}
		copy(allEncOut[base*encOutElems:(base+n)*encOutElems], encOuts["encoder_output"][:n*encOutElems])
	}

	// 2. Continuous dynamic-batched TransformerDecoder pass.
	decB := p.dec.BatchSize
	if decB < 1 {
		decB = 1
	}
	decEncOutBatch := make([]float32, decB*encOutElems)
	decInBatch := make([]int64, decB*maxDecoderLen)
	decMaskBatch := make([]float32, decB*maxEncoderLen)

	active := make([]int, numChunks)
	for i := range active {
		active[i] = i
	}
	retired := make([]bool, decB)
	chosen := make([]trCand, maxDecoderLen)
	var candsBuf [125]trCand

	for len(active) > 0 {
		n := min(decB, len(active))
		for s := 0; s < n; s++ {
			c := active[s]
			copy(decEncOutBatch[s*encOutElems:(s+1)*encOutElems], allEncOut[c*encOutElems:(c+1)*encOutElems])
			copy(decInBatch[s*maxDecoderLen:(s+1)*maxDecoderLen], chunks[c].decIn[:])
			copy(decMaskBatch[s*maxEncoderLen:(s+1)*maxEncoderLen], allKeyMask[c*maxEncoderLen:(c+1)*maxEncoderLen])
		}
		for s := n; s < decB; s++ {
			copy(decEncOutBatch[s*encOutElems:(s+1)*encOutElems], decEncOutBatch[:encOutElems])
			copy(decInBatch[s*maxDecoderLen:(s+1)*maxDecoderLen], decInBatch[:maxDecoderLen])
			copy(decMaskBatch[s*maxEncoderLen:(s+1)*maxEncoderLen], decMaskBatch[:maxEncoderLen])
		}

		var tDec time.Time
		if p.stageProf != nil {
			tDec = time.Now()
		}
		var decTopK map[string]engine.TopK5Result
		var err error
		if p.prof != nil {
			decTopK, err = p.dec.RunTopK5ViewProfiled(p.prof, "TransformerDecoder", map[string]any{
				"encoder_output": decEncOutBatch,
				"decoder_input":  decInBatch,
				"key_mask":       decMaskBatch,
			})
		} else {
			decTopK, err = p.dec.RunTopK5View(map[string]any{
				"encoder_output": decEncOutBatch,
				"decoder_input":  decInBatch,
				"key_mask":       decMaskBatch,
			})
		}
		if p.stageProf != nil {
			p.stageProf.Transformer.DecoderCalls++
			p.stageProf.Transformer.DecoderMS += float64(time.Since(tDec).Nanoseconds()) / 1e6
		}
		if err != nil {
			return nil, err
		}

		var tSM time.Time
		if p.prof != nil || p.stageProf != nil {
			tSM = time.Now()
		}
		tk1 := decTopK["modulo_1091"]
		tk2 := decTopK["modulo_1093"]
		tk3 := decTopK["modulo_1097"]

		for s := 0; s < n; s++ {
			c := active[s]
			ret, early := updateChunkFromTopK(&chunks[c], tk1, tk2, tk3, s, chosen, &candsBuf)
			retired[s] = ret
			if early && p.stageProf != nil {
				p.stageProf.Transformer.EarlyStopChunks++
			}
		}

		if p.prof != nil || p.stageProf != nil {
			dt := time.Since(tSM)
			if p.prof != nil {
				p.prof.RecordCPU("CPU", "TransformerSoftmaxTopK", float64(dt.Nanoseconds())/1000.0)
			}
			if p.stageProf != nil {
				p.stageProf.Transformer.SoftmaxTopKMS += float64(dt.Nanoseconds()) / 1e6
			}
		}

		keep := 0
		for s := 0; s < n; s++ {
			if !retired[s] {
				active[keep] = active[s]
				keep++
			}
		}
		rem := len(active) - n
		copy(active[keep:], active[n:])
		active = active[:keep+rem]
	}

	var tRecon time.Time
	if p.prof != nil || p.stageProf != nil {
		tRecon = time.Now()
	}
	res := reconstructResult(chunks, detBoxes, featIdx)
	if p.prof != nil || p.stageProf != nil {
		dt := time.Since(tRecon)
		if p.prof != nil {
			p.prof.RecordCPU("CPU", "TransformerReconstruct", float64(dt.Nanoseconds())/1000.0)
		}
		if p.stageProf != nil {
			p.stageProf.Transformer.ReconstructMS += float64(dt.Nanoseconds()) / 1e6
		}
	}
	return res, nil
}

// ReadJSON reads an OCR Result from a UTF-8 JSON file.
func ReadJSON(path string) (*Result, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var res Result
	if err := json.Unmarshal(data, &res); err != nil {
		return nil, fmt.Errorf("decode json %s: %w", path, err)
	}
	return &res, nil
}
