package ocr

import (
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/sasasin/ftcn-ocr/internal/config"
	"github.com/sasasin/ftcn-ocr/internal/engine"
	"github.com/sasasin/ftcn-ocr/internal/imgutil"
	"github.com/sasasin/ftcn-ocr/internal/textline"
)

// BatchOptions controls Pipeline.ProcessBatch execution.
type BatchOptions struct {
	// Workers: 0 = auto (streaming multi-queue), 1 = sequential low-memory, N>1 = explicit CPU worker cap.
	Workers    int
	Verbose    bool
	OnPageDone func(idx int, imgPath string, res *Result, tm Timing, err error)
}

func envDetQueues(queueCount, workers int) int {
	n := 2
	if queueCount < 2 {
		n = 1
	}
	if raw := strings.TrimSpace(os.Getenv("FTCN_OCR_DET_QUEUES")); raw != "" {
		if v, err := strconv.Atoi(raw); err == nil && v >= 1 {
			n = min(v, max(1, queueCount))
		}
	}
	if workers > 0 {
		n = min(n, workers)
	}
	if n < 1 {
		n = 1
	}
	return n
}

// ProcessBatch processes multiple images through a unified 5-stage streaming pipeline:
//  1. CPU Decode + Deskew pool
//  2. Shared-weight multi-queue GPU TextDetector tile pool (Q0..Q_{k-1})
//  3. CPU Peak-finalize + BGFilter + NMS + Textline + FeaturePrep pool
//  4. Single cross-page batched GPU Transformer worker (dedicated Q3 when QueueCount >= 4)
//  5. CPU Reconstruct + coordinate rescale + Ruby postprocess
//
// Results, timings, and errors are always returned in the original imgPaths order.
func (p *Pipeline) ProcessBatch(imgPaths []string, params config.ParamConfig, rubyCfg config.RubyConfig, opts BatchOptions) ([]*Result, []Timing, []error) {
	total := len(imgPaths)
	results := make([]*Result, total)
	timings := make([]Timing, total)
	errs := make([]error, total)
	if total == 0 {
		return results, timings, errs
	}

	// Sequential fallback for single image, explicit -j 1, or active GPUProfiler.
	if total == 1 || opts.Workers == 1 || p.prof != nil {
		for i, imgPath := range imgPaths {
			res, tm, err := p.ProcessImage(imgPath, params, rubyCfg, opts.Verbose)
			results[i] = res
			timings[i] = tm
			errs[i] = err
			if opts.OnPageDone != nil {
				opts.OnPageDone(i, imgPath, res, tm, err)
			}
		}
		return results, timings, errs
	}

	resize := params.Resize
	if resize <= 0 {
		resize = 1.0
	}
	cutLogit, useLogitFilter := makeCutLogit(params.DetectCutOff)
	edgeLow := float64(mapSize) * (1.0 - stepRatio) / 2.0
	edgeHigh := float64(mapSize) * (1.0 - (1.0-stepRatio)/2.0)

	nq := p.QueueCount()
	numDet := envDetQueues(nq, opts.Workers)
	if numDet > total {
		numDet = total
	}
	detSessions, err := p.ensureDetSessions(numDet, nq)
	if err != nil {
		// Graceful fallback to sequential if clone fails (e.g. VRAM pressure).
		for i, imgPath := range imgPaths {
			res, tm, e := p.ProcessImage(imgPath, params, rubyCfg, opts.Verbose)
			results[i] = res
			timings[i] = tm
			errs[i] = e
			if opts.OnPageDone != nil {
				opts.OnPageDone(i, imgPath, res, tm, e)
			}
		}
		return results, timings, errs
	}

	cpuWorkers := opts.Workers
	if cpuWorkers <= 0 {
		cpuWorkers = min(runtime.NumCPU(), 8)
	}
	decWorkers := min(cpuWorkers, 8, total)
	postWorkers := min(cpuWorkers, 4, total)
	reconWorkers := min(cpuWorkers, 4, total)
	maxInFlightPages := min(total, max(numDet*3, 8))

	type pageState struct {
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
		detInferN atomic.Int64 // ns summed across tiles
		tilePrepN atomic.Int64
		peakN     atomic.Int64
		trStart   time.Time
		trEnd     time.Time
		prof      OCRProfile
	}

	type tileJob struct {
		page *pageState
		xi   int
		yi   int
	}

	var profMu sync.Mutex
	recordProf := func(sp *OCRProfile) {
		if p.stageProf != nil && sp != nil {
			profMu.Lock()
			p.stageProf.Merge(sp)
			profMu.Unlock()
		}
	}

	detB := max(1, int(p.det.BatchSize))
	pageSem := make(chan struct{}, maxInFlightPages)
	tileCh := make(chan tileJob, max(numDet*detB*4, 16))
	postDetCh := make(chan *pageState, maxInFlightPages+2)
	trInCh := make(chan *pageState, maxInFlightPages+2)
	reconCh := make(chan *pageState, maxInFlightPages+2)

	finishPage := func(ps *pageState, res *Result, err error) {
		ps.tm.Total = time.Since(ps.tAll)
		results[ps.idx] = res
		timings[ps.idx] = ps.tm
		errs[ps.idx] = err
		if p.stageProf != nil {
			recordProf(&ps.prof)
		}
		if opts.OnPageDone != nil {
			opts.OnPageDone(ps.idx, ps.imgPath, res, ps.tm, err)
		}
		<-pageSem
	}

	// Stage 5: CPU Reconstruct + rescale + ruby postprocess.
	var reconWG sync.WaitGroup
	for w := 0; w < reconWorkers; w++ {
		reconWG.Add(1)
		go func() {
			defer reconWG.Done()
			for ps := range reconCh {
				tRec := time.Now()
				res := reconstructResult(ps.chunks, ps.detBoxes, ps.featIdx)
				ps.prof.Transformer.ReconstructMS += float64(time.Since(tRec).Nanoseconds()) / 1e6
				if !ps.trStart.IsZero() {
					ps.tm.Transformer = time.Since(ps.trStart)
				}
				rubyMS := finalizePageResult(res, ps.origW, ps.origH, resize, rubyCfg)
				ps.prof.Transformer.RubyPostMS += rubyMS
				finishPage(ps, res, nil)
			}
		}()
	}

	// Stage 4: Cross-page continuous-batching GPU Transformer worker.
	var trWG sync.WaitGroup
	trWG.Add(1)
	go func() {
		defer trWG.Done()
		defer close(reconCh)

		encB := p.enc.BatchSize
		if encB < 1 {
			encB = 1
		}
		decB := p.dec.BatchSize
		if decB < 1 {
			decB = 1
		}

		encInBatch := make([]float32, encB*encInElems)
		keyMaskBatch := make([]float32, encB*maxEncoderLen)
		decEncOutBatch := make([]float32, decB*encOutElems)
		decInBatch := make([]int64, decB*maxDecoderLen)
		decMaskBatch := make([]float32, decB*maxEncoderLen)
		retired := make([]bool, decB)
		chosen := make([]trCand, maxDecoderLen)
		var candsBuf [125]trCand

		type globalChunk struct {
			page     *pageState
			localIdx int
			encIn    []float32
			keyMask  []float32
			encOut   []float32
		}
		var encQueue []*globalChunk
		var decQueue []*globalChunk
		trClosed := false
		trHeldPages := 0

		enqueuePage := func(ps *pageState) {
			n := len(ps.chunks)
			ps.trStart = time.Now()
			ps.remChunks.Store(int32(n))
			trHeldPages++
			for c := 0; c < n; c++ {
				encQueue = append(encQueue, &globalChunk{
					page:     ps,
					localIdx: c,
					encIn:    ps.encIn[c*encInElems : (c+1)*encInElems],
					keyMask:  ps.keyMask[c*maxEncoderLen : (c+1)*maxEncoderLen],
				})
			}
			ps.encIn = nil
			ps.keyMask = nil
		}

		drainNonBlock := func() {
			for !trClosed {
				select {
				case ps, ok := <-trInCh:
					if !ok {
						trClosed = true
						return
					}
					enqueuePage(ps)
				default:
					return
				}
			}
		}

		for {
			drainNonBlock()
			if len(encQueue) == 0 && len(decQueue) == 0 {
				if trClosed {
					return
				}
				ps, ok := <-trInCh
				if !ok {
					return
				}
				enqueuePage(ps)
				drainNonBlock()
			}

			// Full-batch packing: wait for more pages when both queues are under-filled and
			// pageSem still has headroom (deadlock-free even when all remaining pages are empty).
			canWait := !trClosed && trHeldPages < maxInFlightPages-1
			if canWait && len(encQueue) < encB && len(decQueue) < decB {
				ps, ok := <-trInCh
				if !ok {
					trClosed = true
				} else {
					enqueuePage(ps)
					drainNonBlock()
					continue
				}
			}

			// Encode full batches whenever ready, or flush partial batch when draining / full.
			flushPartial := trClosed || trHeldPages >= maxInFlightPages-1
			for len(encQueue) >= encB || (len(encQueue) > 0 && flushPartial && len(decQueue) < decB) {
				n := min(encB, len(encQueue))
				for s := 0; s < n; s++ {
					copy(encInBatch[s*encInElems:(s+1)*encInElems], encQueue[s].encIn)
					copy(keyMaskBatch[s*maxEncoderLen:(s+1)*maxEncoderLen], encQueue[s].keyMask)
				}
				for s := n; s < encB; s++ {
					copy(encInBatch[s*encInElems:(s+1)*encInElems], encInBatch[:encInElems])
					copy(keyMaskBatch[s*maxEncoderLen:(s+1)*maxEncoderLen], keyMaskBatch[:maxEncoderLen])
				}

				tEnc := time.Now()
				encOuts, err := p.enc.RunView(map[string]any{
					"encoder_input": encInBatch,
					"key_mask":      keyMaskBatch,
				})
				encMS := float64(time.Since(tEnc).Nanoseconds()) / 1e6
				if p.stageProf != nil {
					profMu.Lock()
					p.stageProf.Transformer.Chunks += n
					p.stageProf.Transformer.EncoderCalls++
					p.stageProf.Transformer.EncoderMS += encMS
					profMu.Unlock()
				}
				if err != nil {
					failed := make(map[*pageState]bool)
					for s := 0; s < n; s++ {
						ps := encQueue[s].page
						if !failed[ps] {
							failed[ps] = true
							trHeldPages--
							finishPage(ps, nil, err)
						}
					}
					encQueue = encQueue[n:]
					continue
				}

				outBuf := encOuts["encoder_output"]
				for s := 0; s < n; s++ {
					gc := encQueue[s]
					gc.encOut = make([]float32, encOutElems)
					copy(gc.encOut, outBuf[s*encOutElems:(s+1)*encOutElems])
					gc.encIn = nil
					decQueue = append(decQueue, gc)
				}
				encQueue = encQueue[n:]
				drainNonBlock()
				flushPartial = trClosed || trHeldPages >= maxInFlightPages-1
			}

			if len(decQueue) == 0 {
				continue
			}
			if !trClosed && trHeldPages < maxInFlightPages-1 && len(decQueue) < decB {
				continue
			}

			// One continuous-batching decoder iteration across active pages.
			n := min(decB, len(decQueue))
			for s := 0; s < n; s++ {
				gc := decQueue[s]
				copy(decEncOutBatch[s*encOutElems:(s+1)*encOutElems], gc.encOut)
				copy(decInBatch[s*maxDecoderLen:(s+1)*maxDecoderLen], gc.page.chunks[gc.localIdx].decIn[:])
				copy(decMaskBatch[s*maxEncoderLen:(s+1)*maxEncoderLen], gc.keyMask)
			}
			for s := n; s < decB; s++ {
				copy(decEncOutBatch[s*encOutElems:(s+1)*encOutElems], decEncOutBatch[:encOutElems])
				copy(decInBatch[s*maxDecoderLen:(s+1)*maxDecoderLen], decInBatch[:maxDecoderLen])
				copy(decMaskBatch[s*maxEncoderLen:(s+1)*maxEncoderLen], decMaskBatch[:maxEncoderLen])
			}

			tDec := time.Now()
			decTopK, err := p.dec.RunTopK5View(map[string]any{
				"encoder_output": decEncOutBatch,
				"decoder_input":  decInBatch,
				"key_mask":       decMaskBatch,
			})
			decMS := float64(time.Since(tDec).Nanoseconds()) / 1e6
			if p.stageProf != nil {
				profMu.Lock()
				p.stageProf.Transformer.DecoderCalls++
				p.stageProf.Transformer.DecoderMS += decMS
				profMu.Unlock()
			}
				if err != nil {
					failed := make(map[*pageState]bool)
					for s := 0; s < n; s++ {
						ps := decQueue[s].page
						if !failed[ps] {
							failed[ps] = true
							trHeldPages--
							finishPage(ps, nil, err)
						}
					}
					rem := copy(decQueue, decQueue[n:])
					decQueue = decQueue[:rem]
					continue
				}

				tSM := time.Now()
				tk1 := decTopK["modulo_1091"]
				tk2 := decTopK["modulo_1093"]
				tk3 := decTopK["modulo_1097"]
				earlyCnt := 0
				for s := 0; s < n; s++ {
					gc := decQueue[s]
					ret, early := updateChunkFromTopK(&gc.page.chunks[gc.localIdx], tk1, tk2, tk3, s, chosen, &candsBuf)
					retired[s] = ret
					if early {
						earlyCnt++
					}
					if ret {
						gc.encOut = nil
						gc.keyMask = nil
						if gc.page.remChunks.Add(-1) == 0 {
							trHeldPages--
							gc.page.trEnd = time.Now()
							reconCh <- gc.page
						}
					}
				}
			smMS := float64(time.Since(tSM).Nanoseconds()) / 1e6
			if p.stageProf != nil {
				profMu.Lock()
				p.stageProf.Transformer.EarlyStopChunks += earlyCnt
				p.stageProf.Transformer.SoftmaxTopKMS += smMS
				profMu.Unlock()
			}

			keep := 0
			for s := 0; s < n; s++ {
				if !retired[s] {
					decQueue[keep] = decQueue[s]
					keep++
				}
			}
			rem := len(decQueue) - n
			copy(decQueue[keep:], decQueue[n:])
			decQueue = decQueue[:keep+rem]
		}
	}()

	// Stage 3: CPU finalize sigmoid + BGFilter + NMS + Textline + FeaturePrep + Chunking.
	var postWG sync.WaitGroup
	for w := 0; w < postWorkers; w++ {
		postWG.Add(1)
		go func() {
			defer postWG.Done()
			tlParams := textline.Params{
				RubyCutoff:     params.RubyCutoff,
				RubyBaseCutoff: params.RubyBaseCutoff,
				SpaceCutoff:    params.SpaceCutoff,
				EmphasisCutoff: params.EmphasisCutoff,
				LineValueTh:    params.LineValueTh,
				SepValueTh:     params.SepValueTh,
				SepValueTh2:    params.SepValueTh2,
				AllowWidthNext: params.AllowWidthNext,
				Verbose:        opts.Verbose,
			}
			for ps := range postDetCh {
				if errPtr := ps.detErr.Load(); errPtr != nil {
					finishPage(ps, nil, *errPtr)
					continue
				}
				tSig := time.Now()
				finalizeLineSepSigmoid(ps.lineLogit, ps.sepLogit)
				ps.peakN.Add(time.Since(tSig).Nanoseconds())

				tBG := time.Now()
				ps.prof.Detector.RawBoxes += len(ps.rawBoxes)
				bgFiltered := filterBoxesBG(ps.bgr, ps.width, ps.height, ps.rawBoxes, params.BlankCutoff)
				ps.bgr = nil
				ps.rawBoxes = nil
				ps.prof.Detector.BGFilterMS += float64(time.Since(tBG).Nanoseconds()) / 1e6
				ps.prof.Detector.AfterBGBoxes += len(bgFiltered)

				tNMS := time.Now()
				selected := filterBoxesNMS(ps.imW, ps.imH, ps.sepLogit, bgFiltered, params.DetectCutOff)
				ps.prof.Detector.NMSFilterMS += float64(time.Since(tNMS).Nanoseconds()) / 1e6
				ps.prof.Detector.SelectedBoxes += len(selected)
				ps.prof.Detector.TilePrepMS += float64(ps.tilePrepN.Load()) / 1e6
				ps.prof.Detector.InferMS += float64(ps.detInferN.Load()) / 1e6
				ps.prof.Detector.PeakExtractMS += float64(ps.peakN.Load()) / 1e6
				ps.tm.Detect = time.Since(ps.detStart)
				ps.tm.BoxesRaw = len(selected)
				ps.detBoxes = selected

				tLine := time.Now()
				inBoxes := make([]textline.InputBox, len(selected))
				for i, b := range selected {
					inBoxes[i] = textline.InputBox{
						CX: b.cx, CY: b.cy, W: b.w, H: b.h,
						Code1: b.c1, Code2: b.c2, Code4: b.c4, Code8: b.c8,
					}
				}
				outBoxes, err := textline.Detect(tlParams, ps.imW, ps.imH, ps.lineLogit, ps.sepLogit, inBoxes)
				ps.lineLogit = nil
				ps.sepLogit = nil
				ps.tm.LineDetect = time.Since(tLine)
				ps.prof.Textline.Calls++
				ps.prof.Textline.InputBoxes += len(inBoxes)
				ps.prof.Textline.OutputBoxes += len(outBoxes)
				ps.prof.Textline.WallMS += float64(ps.tm.LineDetect.Nanoseconds()) / 1e6
				if err != nil {
					finishPage(ps, nil, err)
					continue
				}
				ps.tm.BoxesLine = len(outBoxes)

				tPrep := time.Now()
				features, featIdx := makeFeatureInput(outBoxes, selected)
				chunks, encIn, keyMask := buildTransformerChunks(features)
				ps.prof.Transformer.FeaturePrepMS += float64(time.Since(tPrep).Nanoseconds()) / 1e6
				ps.featIdx = featIdx
				ps.chunks = chunks
				ps.encIn = encIn
				ps.keyMask = keyMask

				if len(chunks) == 0 {
					res := &Result{
						Block: make([]BlockInfo, 0),
						Box:   make([]BoxInfo, 0),
						Line:  make([]LineInfo, 0),
					}
					rubyMS := finalizePageResult(res, ps.origW, ps.origH, resize, rubyCfg)
					ps.prof.Transformer.RubyPostMS += rubyMS
					finishPage(ps, res, nil)
					continue
				}
				trInCh <- ps
			}
		}()
	}

	// Stage 2: Shared-weight multi-queue GPU TextDetector batched tile pool.
	var detWG sync.WaitGroup
	const plane = tileSize * tileSize
	for s := 0; s < numDet; s++ {
		detWG.Add(1)
		go func(sess *engine.Session) {
			defer detWG.Done()
			bCap := max(1, int(sess.BatchSize))
			tileBufs := make([][]byte, bCap)
			for b := range tileBufs {
				tileBufs[b] = make([]byte, 3*plane)
			}
			batch := make([]tileJob, 0, bCap)
			var tileF32 []float32
			for {
				job0, ok := <-tileCh
				if !ok {
					return
				}
				batch = batch[:0]
				if job0.page.detErr.Load() != nil {
					if job0.page.remTiles.Add(-1) == 0 {
						postDetCh <- job0.page
					}
					continue
				}
				batch = append(batch, job0)
				for len(batch) < bCap {
					select {
					case j, ok := <-tileCh:
						if !ok {
							goto runBatch
						}
						if j.page.detErr.Load() != nil {
							if j.page.remTiles.Add(-1) == 0 {
								postDetCh <- j.page
							}
							continue
						}
						batch = append(batch, j)
					default:
						goto runBatch
					}
				}
			runBatch:
				n := len(batch)
				tPrep := time.Now()
				for b := 0; b < n; b++ {
					j := batch[b]
					prepTileU8(tileBufs[b], j.page.bgr, j.page.width, j.page.height, j.xi, j.yi)
				}
				for b := n; b < bCap; b++ {
					copy(tileBufs[b], tileBufs[0])
				}
				prepPer := time.Since(tPrep).Nanoseconds() / int64(n)
				for b := 0; b < n; b++ {
					batch[b].page.tilePrepN.Add(prepPer)
				}

				tInfer := time.Now()
				compacts, err := sess.RunDetectorCompactBatchView(tileBufs, params.DetectCutOff)
				inferPer := time.Since(tInfer).Nanoseconds() / int64(n)
				if err != nil {
					for b := 0; b < n; b++ {
						e := err
						ps := batch[b].page
						ps.detErr.CompareAndSwap(nil, &e)
						if ps.remTiles.Add(-1) == 0 {
							postDetCh <- ps
						}
					}
					continue
				}
				for b := 0; b < n; b++ {
					j := batch[b]
					ps := j.page
					compact := compacts[b]
					var maps []float32
					var fullFeat []float32
					if compact.TotalPeaks > uint32(len(compact.PeakIdx)) {
						if tileF32 == nil {
							tileF32 = make([]float32, bCap*3*plane)
						}
						for sb := 0; sb < bCap; sb++ {
							tb := tileBufs[sb]
							base := sb * 3 * plane
							for pix := 0; pix < plane; pix++ {
								si := pix * 3
								tileF32[base+pix] = u8NormLUT[tb[si]]
								tileF32[base+plane+pix] = u8NormLUT[tb[si+1]]
								tileF32[base+2*plane+pix] = u8NormLUT[tb[si+2]]
							}
						}
						outs, err := sess.RunView(map[string]any{"image": tileF32})
						if err != nil {
							e := err
							ps.detErr.CompareAndSwap(nil, &e)
							if ps.remTiles.Add(-1) == 0 {
								postDetCh <- ps
							}
							continue
						}
						const hmElems = 10 * mapSize * mapSize
						const featElems = 100 * mapSize * mapSize
						maps = outs["heatmap"][b*hmElems : (b+1)*hmElems]
						fullFeat = outs["feature"][b*featElems : (b+1)*featElems]
					}
					ps.detInferN.Add(inferPer)
					ps.prof.Detector.Tiles++

					tPeak := time.Now()
					ps.mu.Lock()
					ps.rawBoxes, err = extractTilePeaks(
						maps, fullFeat, compact,
						j.xi, j.yi, ps.width, ps.height, ps.imW,
						edgeLow, edgeHigh,
						params.DetectCutOff, cutLogit, useLogitFilter,
						ps.lineLogit, ps.sepLogit, ps.rawBoxes,
					)
					ps.mu.Unlock()
					ps.peakN.Add(time.Since(tPeak).Nanoseconds())
					if err != nil {
						e := err
						ps.detErr.CompareAndSwap(nil, &e)
					}
					if ps.remTiles.Add(-1) == 0 {
						ps.detEnd = time.Now()
						postDetCh <- ps
					}
				}
			}
		}(detSessions[s])
	}

	// Stage 1: CPU Decode + Deskew pool feeding tileCh.
	pageJobs := make(chan int, total)
	for i := 0; i < total; i++ {
		pageJobs <- i
	}
	close(pageJobs)

	var decWG sync.WaitGroup
	for w := 0; w < decWorkers; w++ {
		decWG.Add(1)
		go func() {
			defer decWG.Done()
			for idx := range pageJobs {
				pageSem <- struct{}{}
				imgPath := imgPaths[idx]
				ps := &pageState{
					idx:     idx,
					imgPath: imgPath,
					tAll:    time.Now(),
				}
				tLoad := time.Now()
				bgr, width, height, origW, origH, dr, err := imgutil.LoadBGRWithOptions(imgPath, resize, params.Deskew, imgutil.DeskewOptions{MaxAngle: params.DeskewMaxAngle})
				ps.tm.Load = time.Since(tLoad)
				ps.tm.DeskewAngle = dr.Angle
				ps.tm.DeskewApplied = dr.Applied
				ps.tm.DeskewConf = dr.Confidence
				ps.prof.Detector.Pages = 1
				ps.prof.Detector.ImageLoadMS = float64(ps.tm.Load.Nanoseconds()) / 1e6
				if params.Deskew {
					ps.prof.Detector.DeskewEstimateMS = dr.EstimateMS
					ps.prof.Detector.DeskewRotateMS = dr.RotateMS
					if dr.Applied {
						ps.prof.Detector.DeskewAppliedPages = 1
					}
				}
				if err != nil {
					finishPage(ps, nil, err)
					continue
				}
				ps.bgr = bgr
				ps.width = width
				ps.height = height
				ps.origW = origW
				ps.origH = origH
				imW, imH := detectorGridSize(width, height)
				ps.imW = imW
				ps.imH = imH
				ps.lineLogit = initLogitPlane(imW * imH)
				ps.sepLogit = initLogitPlane(imW * imH)

				xs := tileStarts(width)
				ys := tileStarts(height)
				numTiles := len(xs) * len(ys)
				ps.tm.Tiles = numTiles
				ps.remTiles.Store(int32(numTiles))
				ps.detStart = time.Now()
				for _, yi := range ys {
					for _, xi := range xs {
						tileCh <- tileJob{page: ps, xi: xi, yi: yi}
					}
				}
			}
		}()
	}

	decWG.Wait()
	close(tileCh)
	detWG.Wait()
	close(postDetCh)
	postWG.Wait()
	close(trInCh)
	trWG.Wait()
	reconWG.Wait()

	return results, timings, errs
}
