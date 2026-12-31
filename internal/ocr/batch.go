package ocr

import (
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sasasin/shahon/internal/config"
	"github.com/sasasin/shahon/internal/engine"
	"github.com/sasasin/shahon/internal/imgutil"
	"github.com/sasasin/shahon/internal/textline"
)

// BatchOptions controls Pipeline.ProcessBatch execution.
type BatchOptions struct {
	Workers    int
	Verbose    bool
	OnPageDone func(idx int, imgPath string, res *Result, tm Timing, err error)
}

func envDetQueues(queueCount, workers int) int {
	n := 2
	if queueCount < 2 {
		n = 1
	}
	if raw := strings.TrimSpace(os.Getenv("SHAHON_DET_QUEUES")); raw != "" {
		if v, err := strconv.Atoi(raw); err == nil && v >= 1 {
			n = min(v, max(1, queueCount))
		}
	}
	if workers > 0 {
		n = min(n, workers)
	}
	return max(n, 1)
}

type batchPageState struct {
	idx       int
	imgPath   string
	tAll      time.Time
	tm        Timing
	bgr       []byte
	width     int
	height    int
	origW     int
	origH     int
	imW       int
	imH       int
	lineLogit []float32
	sepLogit  []float32
	mu        sync.Mutex
	rawBoxes  []detBox
	detBoxes  []detBox
	featIdx   []featIdxInfo
	chunks    []chunkState
	encIn     []float32
	keyMask   []float32
	remTiles  atomic.Int32
	remChunks atomic.Int32
	detErr    atomic.Pointer[error]
	detStart  time.Time
	detEnd    time.Time
	detInferN atomic.Int64
	tilePrepN atomic.Int64
	peakN     atomic.Int64
	trStart   time.Time
	trEnd     time.Time
	prof      OCRProfile
}

type batchTileJob struct {
	page *batchPageState
	xi   int
	yi   int
}

type batchGlobalChunk struct {
	page     *batchPageState
	localIdx int
	encIn    []float32
	keyMask  []float32
	encOut   []float32
}

type batchPipeline struct {
	p                *Pipeline
	imgPaths         []string
	params           config.ParamConfig
	rubyCfg          config.RubyConfig
	opts             BatchOptions
	resize           float64
	cutLogit         float32
	useLogitFilter   bool
	edgeLow          float64
	edgeHigh         float64
	maxInFlightPages int
	results          []*Result
	timings          []Timing
	errs             []error
	profMu           sync.Mutex
	pageSem          chan struct{}
	tileCh           chan batchTileJob
	postDetCh        chan *batchPageState
	trInCh           chan *batchPageState
	reconCh          chan *batchPageState
}

func (bp *batchPipeline) recordProf(sp *OCRProfile) {
	if bp.p.stageProf != nil && sp != nil {
		bp.profMu.Lock()
		bp.p.stageProf.Merge(sp)
		bp.profMu.Unlock()
	}
}

func (bp *batchPipeline) finishPage(ps *batchPageState, res *Result, err error) {
	ps.tm.Total = time.Since(ps.tAll)
	bp.results[ps.idx] = res
	bp.timings[ps.idx] = ps.tm
	bp.errs[ps.idx] = err
	if bp.p.stageProf != nil {
		bp.recordProf(&ps.prof)
	}
	if bp.opts.OnPageDone != nil {
		bp.opts.OnPageDone(ps.idx, ps.imgPath, res, ps.tm, err)
	}
	<-bp.pageSem
}

func (bp *batchPipeline) runDecodeWorker(pageJobs <-chan int) {
	for idx := range pageJobs {
		bp.pageSem <- struct{}{}
		imgPath := bp.imgPaths[idx]
		ps := &batchPageState{idx: idx, imgPath: imgPath, tAll: time.Now()}
		tLoad := time.Now()
		bgr, width, height, origW, origH, dr, err := imgutil.LoadBGRWithOptions(imgPath, bp.resize, bp.params.Deskew, imgutil.DeskewOptions{MaxAngle: bp.params.DeskewMaxAngle})
		ps.tm.Load = time.Since(tLoad)
		ps.tm.DeskewAngle, ps.tm.DeskewApplied, ps.tm.DeskewConf = dr.Angle, dr.Applied, dr.Confidence
		ps.prof.Detector.Pages = 1
		ps.prof.Detector.ImageLoadMS = float64(ps.tm.Load.Nanoseconds()) / 1e6
		if bp.params.Deskew {
			ps.prof.Detector.DeskewEstimateMS, ps.prof.Detector.DeskewRotateMS = dr.EstimateMS, dr.RotateMS
			if dr.Applied {
				ps.prof.Detector.DeskewAppliedPages = 1
			}
		}
		if err != nil {
			bp.finishPage(ps, nil, err)
			continue
		}
		ps.bgr, ps.width, ps.height, ps.origW, ps.origH = bgr, width, height, origW, origH
		ps.imW, ps.imH = detectorGridSize(width, height)
		ps.lineLogit = initLogitPlane(ps.imW * ps.imH)
		ps.sepLogit = initLogitPlane(ps.imW * ps.imH)
		xs, ys := tileStarts(width), tileStarts(height)
		ps.tm.Tiles = len(xs) * len(ys)
		ps.remTiles.Store(int32(ps.tm.Tiles))
		ps.detStart = time.Now()
		for _, yi := range ys {
			for _, xi := range xs {
				bp.tileCh <- batchTileJob{page: ps, xi: xi, yi: yi}
			}
		}
	}
}

func (bp *batchPipeline) collectTileBatch(batch []batchTileJob, bCap int) ([]batchTileJob, bool) {
	job0, ok := <-bp.tileCh
	if !ok {
		return nil, false
	}
	batch = batch[:0]
	if job0.page.detErr.Load() != nil {
		if job0.page.remTiles.Add(-1) == 0 {
			bp.postDetCh <- job0.page
		}
		return batch, true
	}
	batch = append(batch, job0)
	for len(batch) < bCap {
		select {
		case j, ok := <-bp.tileCh:
			if !ok {
				return batch, true
			}
			if j.page.detErr.Load() != nil {
				if j.page.remTiles.Add(-1) == 0 {
					bp.postDetCh <- j.page
				}
				continue
			}
			batch = append(batch, j)
		default:
			return batch, true
		}
	}
	return batch, true
}

func (bp *batchPipeline) markTileErr(ps *batchPageState, err error) {
	e := err
	ps.detErr.CompareAndSwap(nil, &e)
	if ps.remTiles.Add(-1) == 0 {
		bp.postDetCh <- ps
	}
}

func (bp *batchPipeline) handleTileResult(sess *engine.Session, tileBufs [][]byte, tileF32 *[]float32, j batchTileJob, slot int, compact engine.DetectorCompactResult) {
	ps := j.page
	var maps, fullFeat []float32
	if compact.TotalPeaks > uint32(len(compact.PeakIdx)) {
		if *tileF32 == nil {
			*tileF32 = make([]float32, len(tileBufs)*3*tileSize*tileSize)
		}
		fillTilesF32(*tileF32, tileBufs)
		outs, err := sess.RunView(map[string]any{"image": *tileF32})
		if err != nil {
			bp.markTileErr(ps, err)
			return
		}
		const hmElems = 10 * mapSize * mapSize
		const featElems = 100 * mapSize * mapSize
		maps = outs["heatmap"][slot*hmElems : (slot+1)*hmElems]
		fullFeat = outs["feature"][slot*featElems : (slot+1)*featElems]
	}
	ps.prof.Detector.Tiles++

	tPeak := time.Now()
	ps.mu.Lock()
	var err error
	ps.rawBoxes, err = extractTilePeaks(tilePeakCtx{
		maps: maps, fullFeat: fullFeat, compact: compact,
		xi: j.xi, yi: j.yi, width: ps.width, height: ps.height, imW: ps.imW,
		edgeLow: bp.edgeLow, edgeHigh: bp.edgeHigh,
		cutOff: bp.params.DetectCutOff, cutLogit: bp.cutLogit, useLogitFilter: bp.useLogitFilter,
		lineLogit: ps.lineLogit, sepLogit: ps.sepLogit,
	}, ps.rawBoxes)
	ps.mu.Unlock()
	ps.peakN.Add(time.Since(tPeak).Nanoseconds())
	if err != nil {
		e := err
		ps.detErr.CompareAndSwap(nil, &e)
	}
	if ps.remTiles.Add(-1) == 0 {
		ps.detEnd = time.Now()
		bp.postDetCh <- ps
	}
}

func (bp *batchPipeline) runDetectorWorker(sess *engine.Session) {
	bCap := max(1, sess.BatchSize)
	tileBufs := make([][]byte, bCap)
	for b := range tileBufs {
		tileBufs[b] = make([]byte, 3*tileSize*tileSize)
	}
	batch := make([]batchTileJob, 0, bCap)
	var tileF32 []float32
	for {
		var ok bool
		if batch, ok = bp.collectTileBatch(batch, bCap); !ok {
			return
		}
		if len(batch) == 0 {
			continue
		}
		n := len(batch)
		tPrep := time.Now()
		for b, j := range batch {
			prepTileU8(tileBufs[b], j.page.bgr, j.page.width, j.page.height, j.xi, j.yi)
		}
		for b := n; b < bCap; b++ {
			copy(tileBufs[b], tileBufs[0])
		}
		prepPer := time.Since(tPrep).Nanoseconds() / int64(n)
		for _, j := range batch {
			j.page.tilePrepN.Add(prepPer)
		}
		tInfer := time.Now()
		compacts, err := sess.RunDetectorCompactBatchView(tileBufs, bp.params.DetectCutOff)
		inferPer := time.Since(tInfer).Nanoseconds() / int64(n)
		if err != nil {
			for _, j := range batch {
				bp.markTileErr(j.page, err)
			}
			continue
		}
		for b, j := range batch {
			j.page.detInferN.Add(inferPer)
			bp.handleTileResult(sess, tileBufs, &tileF32, j, b, compacts[b])
		}
	}
}

func (bp *batchPipeline) runPostDetWorker() {
	tlParams := toTextlineParams(bp.params, bp.opts.Verbose)
	for ps := range bp.postDetCh {
		if errPtr := ps.detErr.Load(); errPtr != nil {
			bp.finishPage(ps, nil, *errPtr)
			continue
		}
		bp.processPostDetPage(ps, tlParams)
	}
}

func (bp *batchPipeline) processPostDetPage(ps *batchPageState, tlParams textline.Params) {
	tSig := time.Now()
	finalizeLineSepSigmoid(ps.lineLogit, ps.sepLogit)
	ps.peakN.Add(time.Since(tSig).Nanoseconds())

	tBG := time.Now()
	ps.prof.Detector.RawBoxes += len(ps.rawBoxes)
	bgFiltered := filterBoxesBG(ps.bgr, ps.width, ps.height, ps.rawBoxes, bp.params.BlankCutoff)
	ps.bgr, ps.rawBoxes = nil, nil
	ps.prof.Detector.BGFilterMS += float64(time.Since(tBG).Nanoseconds()) / 1e6
	ps.prof.Detector.AfterBGBoxes += len(bgFiltered)

	tNMS := time.Now()
	selected := filterBoxesNMS(ps.imW, ps.imH, ps.sepLogit, bgFiltered, bp.params.DetectCutOff)
	ps.prof.Detector.NMSFilterMS += float64(time.Since(tNMS).Nanoseconds()) / 1e6
	ps.prof.Detector.SelectedBoxes += len(selected)
	ps.prof.Detector.TilePrepMS += float64(ps.tilePrepN.Load()) / 1e6
	ps.prof.Detector.InferMS += float64(ps.detInferN.Load()) / 1e6
	ps.prof.Detector.PeakExtractMS += float64(ps.peakN.Load()) / 1e6
	ps.tm.Detect, ps.tm.BoxesRaw, ps.detBoxes = time.Since(ps.detStart), len(selected), selected

	tLine := time.Now()
	inBoxes := toTextlineInputBoxes(selected)
	outBoxes, err := textline.Detect(tlParams, ps.imW, ps.imH, ps.lineLogit, ps.sepLogit, inBoxes)
	ps.lineLogit, ps.sepLogit = nil, nil
	ps.tm.LineDetect = time.Since(tLine)
	ps.prof.Textline.Calls++
	ps.prof.Textline.InputBoxes += len(inBoxes)
	ps.prof.Textline.OutputBoxes += len(outBoxes)
	ps.prof.Textline.WallMS += float64(ps.tm.LineDetect.Nanoseconds()) / 1e6
	if err != nil {
		bp.finishPage(ps, nil, err)
		return
	}
	ps.tm.BoxesLine = len(outBoxes)

	tPrep := time.Now()
	features, featIdx := makeFeatureInput(outBoxes, selected)
	chunks, encIn, keyMask := buildTransformerChunks(features)
	ps.prof.Transformer.FeaturePrepMS += float64(time.Since(tPrep).Nanoseconds()) / 1e6
	ps.featIdx, ps.chunks, ps.encIn, ps.keyMask = featIdx, chunks, encIn, keyMask
	if len(chunks) == 0 {
		res := &Result{Block: make([]BlockInfo, 0), Box: make([]BoxInfo, 0), Line: make([]LineInfo, 0)}
		ps.prof.Transformer.RubyPostMS += finalizePageResult(res, ps.origW, ps.origH, bp.resize, bp.rubyCfg)
		bp.finishPage(ps, res, nil)
		return
	}
	bp.trInCh <- ps
}

type batchTrState struct {
	bp             *batchPipeline
	encB, decB     int
	encInBatch     []float32
	keyMaskBatch   []float32
	decEncOutBatch []float32
	decInBatch     []int64
	decMaskBatch   []float32
	retired        []bool
	chosen         []trCand
	candsBuf       [125]trCand
	encQueue       []*batchGlobalChunk
	decQueue       []*batchGlobalChunk
	trClosed       bool
	trHeldPages    int
}

func newBatchTrState(bp *batchPipeline) *batchTrState {
	encB, decB := max(bp.p.enc.BatchSize, 1), max(bp.p.dec.BatchSize, 1)
	return &batchTrState{
		bp: bp, encB: encB, decB: decB,
		encInBatch:     make([]float32, encB*encInElems),
		keyMaskBatch:   make([]float32, encB*maxEncoderLen),
		decEncOutBatch: make([]float32, decB*encOutElems),
		decInBatch:     make([]int64, decB*maxDecoderLen),
		decMaskBatch:   make([]float32, decB*maxEncoderLen),
		retired:        make([]bool, decB),
		chosen:         make([]trCand, maxDecoderLen),
	}
}

func (ts *batchTrState) enqueuePage(ps *batchPageState) {
	n := len(ps.chunks)
	ps.trStart = time.Now()
	ps.remChunks.Store(int32(n))
	ts.trHeldPages++
	for c := range n {
		ts.encQueue = append(ts.encQueue, &batchGlobalChunk{
			page: ps, localIdx: c,
			encIn:   ps.encIn[c*encInElems : (c+1)*encInElems],
			keyMask: ps.keyMask[c*maxEncoderLen : (c+1)*maxEncoderLen],
		})
	}
	ps.encIn, ps.keyMask = nil, nil
}

func (ts *batchTrState) drainNonBlock() {
	for !ts.trClosed {
		select {
		case ps, ok := <-ts.bp.trInCh:
			if !ok {
				ts.trClosed = true
				return
			}
			ts.enqueuePage(ps)
		default:
			return
		}
	}
}

func (ts *batchTrState) failPages(queue []*batchGlobalChunk, n int, err error) {
	failed := make(map[*batchPageState]bool)
	for s := range n {
		ps := queue[s].page
		if !failed[ps] {
			failed[ps] = true
			ts.trHeldPages--
			ts.bp.finishPage(ps, nil, err)
		}
	}
}

func (ts *batchTrState) flushEncoderBatches() {
	flushPartial := ts.trClosed || ts.trHeldPages >= ts.bp.maxInFlightPages-1
	for len(ts.encQueue) >= ts.encB || (len(ts.encQueue) > 0 && flushPartial && len(ts.decQueue) < ts.decB) {
		n := min(ts.encB, len(ts.encQueue))
		for s := range n {
			copy(ts.encInBatch[s*encInElems:(s+1)*encInElems], ts.encQueue[s].encIn)
			copy(ts.keyMaskBatch[s*maxEncoderLen:(s+1)*maxEncoderLen], ts.encQueue[s].keyMask)
		}
		for s := n; s < ts.encB; s++ {
			copy(ts.encInBatch[s*encInElems:(s+1)*encInElems], ts.encInBatch[:encInElems])
			copy(ts.keyMaskBatch[s*maxEncoderLen:(s+1)*maxEncoderLen], ts.keyMaskBatch[:maxEncoderLen])
		}
		tEnc := time.Now()
		encOuts, err := ts.bp.p.enc.RunView(map[string]any{"encoder_input": ts.encInBatch, "key_mask": ts.keyMaskBatch})
		if ts.bp.p.stageProf != nil {
			ts.bp.profMu.Lock()
			ts.bp.p.stageProf.Transformer.Chunks += n
			ts.bp.p.stageProf.Transformer.EncoderCalls++
			ts.bp.p.stageProf.Transformer.EncoderMS += float64(time.Since(tEnc).Nanoseconds()) / 1e6
			ts.bp.profMu.Unlock()
		}
		if err != nil {
			ts.failPages(ts.encQueue, n, err)
			ts.encQueue = ts.encQueue[n:]
			continue
		}
		outBuf := encOuts["encoder_output"]
		for s := range n {
			gc := ts.encQueue[s]
			gc.encOut = make([]float32, encOutElems)
			copy(gc.encOut, outBuf[s*encOutElems:(s+1)*encOutElems])
			gc.encIn = nil
			ts.decQueue = append(ts.decQueue, gc)
		}
		ts.encQueue = ts.encQueue[n:]
		ts.drainNonBlock()
		flushPartial = ts.trClosed || ts.trHeldPages >= ts.bp.maxInFlightPages-1
	}
}

func (ts *batchTrState) stepDecoderBatch() {
	n := min(ts.decB, len(ts.decQueue))
	for s := range n {
		gc := ts.decQueue[s]
		copy(ts.decEncOutBatch[s*encOutElems:(s+1)*encOutElems], gc.encOut)
		copy(ts.decInBatch[s*maxDecoderLen:(s+1)*maxDecoderLen], gc.page.chunks[gc.localIdx].decIn[:])
		copy(ts.decMaskBatch[s*maxEncoderLen:(s+1)*maxEncoderLen], gc.keyMask)
	}
	for s := n; s < ts.decB; s++ {
		copy(ts.decEncOutBatch[s*encOutElems:(s+1)*encOutElems], ts.decEncOutBatch[:encOutElems])
		copy(ts.decInBatch[s*maxDecoderLen:(s+1)*maxDecoderLen], ts.decInBatch[:maxDecoderLen])
		copy(ts.decMaskBatch[s*maxEncoderLen:(s+1)*maxEncoderLen], ts.decMaskBatch[:maxEncoderLen])
	}
	tDec := time.Now()
	decTopK, err := ts.bp.p.dec.RunTopK5View(map[string]any{"encoder_output": ts.decEncOutBatch, "decoder_input": ts.decInBatch, "key_mask": ts.decMaskBatch})
	if ts.bp.p.stageProf != nil {
		ts.bp.profMu.Lock()
		ts.bp.p.stageProf.Transformer.DecoderCalls++
		ts.bp.p.stageProf.Transformer.DecoderMS += float64(time.Since(tDec).Nanoseconds()) / 1e6
		ts.bp.profMu.Unlock()
	}
	if err != nil {
		ts.failPages(ts.decQueue, n, err)
		rem := copy(ts.decQueue, ts.decQueue[n:])
		ts.decQueue = ts.decQueue[:rem]
		return
	}
	tSM := time.Now()
	tk1, tk2, tk3 := decTopK["modulo_1091"], decTopK["modulo_1093"], decTopK["modulo_1097"]
	earlyCnt := 0
	for s := range n {
		gc := ts.decQueue[s]
		ret, early := updateChunkFromTopK(&gc.page.chunks[gc.localIdx], topKUpdateCtx{tk1: tk1, tk2: tk2, tk3: tk3, slot: s, chosen: ts.chosen, candsBuf: &ts.candsBuf})
		ts.retired[s] = ret
		if early {
			earlyCnt++
		}
		if ret {
			gc.encOut, gc.keyMask = nil, nil
			if gc.page.remChunks.Add(-1) == 0 {
				ts.trHeldPages--
				gc.page.trEnd = time.Now()
				ts.bp.reconCh <- gc.page
			}
		}
	}
	if ts.bp.p.stageProf != nil {
		ts.bp.profMu.Lock()
		ts.bp.p.stageProf.Transformer.EarlyStopChunks += earlyCnt
		ts.bp.p.stageProf.Transformer.SoftmaxTopKMS += float64(time.Since(tSM).Nanoseconds()) / 1e6
		ts.bp.profMu.Unlock()
	}
	keep := 0
	for s := range n {
		if !ts.retired[s] {
			ts.decQueue[keep] = ts.decQueue[s]
			keep++
		}
	}
	rem := len(ts.decQueue) - n
	copy(ts.decQueue[keep:], ts.decQueue[n:])
	ts.decQueue = ts.decQueue[:keep+rem]
}

func (bp *batchPipeline) runTransformerWorker() {
	defer close(bp.reconCh)
	ts := newBatchTrState(bp)
	for {
		ts.drainNonBlock()
		if len(ts.encQueue) == 0 && len(ts.decQueue) == 0 {
			if ts.trClosed {
				return
			}
			ps, ok := <-bp.trInCh
			if !ok {
				return
			}
			ts.enqueuePage(ps)
			ts.drainNonBlock()
		}
		canWait := !ts.trClosed && ts.trHeldPages < bp.maxInFlightPages-1
		if canWait && len(ts.encQueue) < ts.encB && len(ts.decQueue) < ts.decB {
			ps, ok := <-bp.trInCh
			if !ok {
				ts.trClosed = true
			} else {
				ts.enqueuePage(ps)
				ts.drainNonBlock()
				continue
			}
		}
		ts.flushEncoderBatches()
		if len(ts.decQueue) == 0 {
			continue
		}
		if !ts.trClosed && ts.trHeldPages < bp.maxInFlightPages-1 && len(ts.decQueue) < ts.decB {
			continue
		}
		ts.stepDecoderBatch()
	}
}

func (bp *batchPipeline) runReconstructWorker() {
	for ps := range bp.reconCh {
		tRec := time.Now()
		res := reconstructResult(ps.chunks, ps.detBoxes, ps.featIdx)
		ps.prof.Transformer.ReconstructMS += float64(time.Since(tRec).Nanoseconds()) / 1e6
		if !ps.trStart.IsZero() {
			ps.tm.Transformer = time.Since(ps.trStart)
		}
		ps.prof.Transformer.RubyPostMS += finalizePageResult(res, ps.origW, ps.origH, bp.resize, bp.rubyCfg)
		bp.finishPage(ps, res, nil)
	}
}

func (p *Pipeline) processSequential(imgPaths []string, params config.ParamConfig, rubyCfg config.RubyConfig, opts BatchOptions) ([]*Result, []Timing, []error) {
	total := len(imgPaths)
	results := make([]*Result, total)
	timings := make([]Timing, total)
	errs := make([]error, total)
	for i, imgPath := range imgPaths {
		res, tm, err := p.ProcessImage(imgPath, params, rubyCfg, opts.Verbose)
		results[i], timings[i], errs[i] = res, tm, err
		if opts.OnPageDone != nil {
			opts.OnPageDone(i, imgPath, res, tm, err)
		}
	}
	return results, timings, errs
}

// ProcessBatch processes multiple images through a unified 5-stage streaming pipeline.
func (p *Pipeline) ProcessBatch(imgPaths []string, params config.ParamConfig, rubyCfg config.RubyConfig, opts BatchOptions) ([]*Result, []Timing, []error) {
	total := len(imgPaths)
	if total == 0 {
		return make([]*Result, 0), make([]Timing, 0), make([]error, 0)
	}
	if total == 1 || opts.Workers == 1 || p.prof != nil {
		return p.processSequential(imgPaths, params, rubyCfg, opts)
	}
	nq := p.QueueCount()
	numDet := min(envDetQueues(nq, opts.Workers), total)
	detSessions, err := p.ensureDetSessions(numDet, nq)
	if err != nil {
		return p.processSequential(imgPaths, params, rubyCfg, opts)
	}
	resize := params.Resize
	if resize <= 0 {
		resize = 1.0
	}
	cutLogit, useLogitFilter := makeCutLogit(params.DetectCutOff)
	cpuWorkers := opts.Workers
	if cpuWorkers <= 0 {
		cpuWorkers = min(runtime.NumCPU(), 8)
	}
	maxInFlight := min(total, max(numDet*3, 8))
	detB := max(1, p.det.BatchSize)
	bp := &batchPipeline{
		p: p, imgPaths: imgPaths, params: params, rubyCfg: rubyCfg, opts: opts,
		resize: resize, cutLogit: cutLogit, useLogitFilter: useLogitFilter,
		edgeLow:          float64(mapSize) * (1.0 - stepRatio) / 2.0,
		edgeHigh:         float64(mapSize) * (1.0 - (1.0-stepRatio)/2.0),
		maxInFlightPages: maxInFlight,
		results:          make([]*Result, total), timings: make([]Timing, total), errs: make([]error, total),
		pageSem:   make(chan struct{}, maxInFlight),
		tileCh:    make(chan batchTileJob, max(numDet*detB*4, 16)),
		postDetCh: make(chan *batchPageState, maxInFlight+2),
		trInCh:    make(chan *batchPageState, maxInFlight+2),
		reconCh:   make(chan *batchPageState, maxInFlight+2),
	}

	var reconWG, trWG, postWG, detWG, decWG sync.WaitGroup
	for range min(cpuWorkers, 4, total) {
		reconWG.Add(1)
		go func() { defer reconWG.Done(); bp.runReconstructWorker() }()
	}
	trWG.Add(1)
	go func() { defer trWG.Done(); bp.runTransformerWorker() }()
	for range min(cpuWorkers, 4, total) {
		postWG.Add(1)
		go func() { defer postWG.Done(); bp.runPostDetWorker() }()
	}
	for s := range numDet {
		detWG.Add(1)
		go func(sess *engine.Session) { defer detWG.Done(); bp.runDetectorWorker(sess) }(detSessions[s])
	}
	pageJobs := make(chan int, total)
	for i := range total {
		pageJobs <- i
	}
	close(pageJobs)
	for range min(cpuWorkers, 8, total) {
		decWG.Add(1)
		go func() { defer decWG.Done(); bp.runDecodeWorker(pageJobs) }()
	}
	decWG.Wait()
	close(bp.tileCh)
	detWG.Wait()
	close(bp.postDetCh)
	postWG.Wait()
	close(bp.trInCh)
	trWG.Wait()
	reconWG.Wait()
	return bp.results, bp.timings, bp.errs
}
