package ocr

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/sasasin/shahon/internal/config"
	"github.com/sasasin/shahon/internal/engine"
	"github.com/sasasin/shahon/internal/imgutil"
	"github.com/sasasin/shahon/internal/textline"
	"github.com/sasasin/shahon/internal/vk"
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
	if raw := strings.TrimSpace(os.Getenv("SHAHON_TR_BATCH")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n > 0 {
			return int64(n)
		}
	}
	return defaultTransformerBatch
}

func detectorBatchSize() int64 {
	if raw := strings.TrimSpace(os.Getenv("SHAHON_DET_BATCH")); raw != "" {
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
	for i := range 256 {
		u8NormLUT[i] = float32(i) / 255.0
	}
	for i := range tileSize {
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
	t1 := (b1 - t0) % 1093
	if t1 < 0 {
		t1 += 1093
	}
	t1 = (t1 * modInv01) % 1093
	u2 := t0 + t1*1091
	t2 := (b2 - u2) % 1097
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
	return NewPipelineWithGPU(modelDir, os.Getenv("SHAHON_GPU"), capturePipeStats)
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
	cl := &Pipeline{ctx: p.ctx, pipes: p.pipes, ownsCtx: false}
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
func (p *Pipeline) SetProfiler(prof *engine.GPUProfiler) { p.prof = prof }

// SetStageProfiler attaches (or detaches when nil) a lightweight wall-clock stage profiler.
func (p *Pipeline) SetStageProfiler(sp *OCRProfile) { p.stageProf = sp }

func (p *Pipeline) Context() *vk.Context                      { return p.ctx }
func (p *Pipeline) Pipelines() *engine.Pipelines              { return p.pipes }
func (p *Pipeline) Sessions() (det, enc, dec *engine.Session) { return p.det, p.enc, p.dec }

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

func (p *Pipeline) recordLoadProfile(loadDur time.Duration, deskew bool, dr imgutil.DeskewResult) {
	if p.prof != nil {
		p.prof.RecordCPU("CPU", "LoadBGR", float64(loadDur.Nanoseconds())/1000.0)
		if deskew {
			p.prof.RecordCPU("CPU", "DeskewEstimate", dr.EstimateMS*1000.0)
			if dr.Applied {
				p.prof.RecordCPU("CPU", "DeskewRotate", dr.RotateMS*1000.0)
			}
		}
	}
	if p.stageProf != nil {
		p.stageProf.Detector.Pages++
		p.stageProf.Detector.ImageLoadMS += float64(loadDur.Nanoseconds()) / 1e6
		if deskew {
			p.stageProf.Detector.DeskewEstimateMS += dr.EstimateMS
			p.stageProf.Detector.DeskewRotateMS += dr.RotateMS
			if dr.Applied {
				p.stageProf.Detector.DeskewAppliedPages++
			}
		}
	}
}

func (p *Pipeline) recordTextlineProfile(dur time.Duration, inCount, outCount int) {
	if p.prof != nil {
		p.prof.RecordCPU("CPU", "TextlineDetect", float64(dur.Nanoseconds())/1000.0)
	}
	if p.stageProf != nil {
		p.stageProf.Textline.Calls++
		p.stageProf.Textline.InputBoxes += inCount
		p.stageProf.Textline.OutputBoxes += outCount
		p.stageProf.Textline.WallMS += float64(dur.Nanoseconds()) / 1e6
	}
}

func toTextlineParams(params config.ParamConfig, verbose bool) textline.Params {
	return textline.Params{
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
}

func toTextlineInputBoxes(detBoxes []detBox) []textline.InputBox {
	inBoxes := make([]textline.InputBox, len(detBoxes))
	for i, b := range detBoxes {
		inBoxes[i] = textline.InputBox{
			CX: b.cx, CY: b.cy, W: b.w, H: b.h,
			Code1: b.c1, Code2: b.c2, Code4: b.c4, Code8: b.c8,
		}
	}
	return inBoxes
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
	tm.DeskewAngle, tm.DeskewApplied, tm.DeskewConf = dr.Angle, dr.Applied, dr.Confidence
	p.recordLoadProfile(tm.Load, params.Deskew, dr)
	if err != nil {
		return nil, tm, err
	}

	t0 = time.Now()
	imW, imH, lineImg, sepImg, detBoxes, tiles, err := p.runDetector(bgr, width, height, params)
	tm.Detect, tm.Tiles = time.Since(t0), tiles
	if err != nil {
		return nil, tm, err
	}
	tm.BoxesRaw = len(detBoxes)

	t0 = time.Now()
	inBoxes := toTextlineInputBoxes(detBoxes)
	outBoxes, err := textline.Detect(toTextlineParams(params, verbose), imW, imH, lineImg, sepImg, inBoxes)
	tm.LineDetect = time.Since(t0)
	p.recordTextlineProfile(tm.LineDetect, len(inBoxes), len(outBoxes))
	if err != nil {
		return nil, tm, err
	}
	tm.BoxesLine = len(outBoxes)

	t0 = time.Now()
	features, featIdx := makeFeatureInput(outBoxes, detBoxes)
	if p.prof != nil || p.stageProf != nil {
		dt := time.Since(t0)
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
