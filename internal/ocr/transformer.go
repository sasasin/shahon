package ocr

import (
	"bytes"
	"math"
	"sort"
	"time"

	"github.com/sasasin/shahon/internal/engine"
	"github.com/sasasin/shahon/internal/textline"
)

func makeFeatureInput(boxes []textline.OutputBox, detBoxes []detBox) ([]float32, []featIdxInfo) {
	count := len(detBoxes)
	features := make([]float32, 0, len(boxes)*encoderDim)
	featIdx := make([]featIdxInfo, 0, len(boxes))
	prevBlock, prevIdx, vertical := 0, 0, 0

	appendGap := func() {
		var g [encoderDim]float32
		g[100] = float32(5 * vertical)
		g[105] = 5
		features = append(features, g[:]...)
		featIdx = append(featIdx, featIdxInfo{id: -1, block: -1, idx: -1, subIdx: -1, subType: -1})
	}
	for _, b := range boxes {
		id := int(b.ID)
		if id < 0 || id >= count {
			continue
		}
		block, idx, subIdx, subType := int(b.Block), int(b.Idx), int(b.SubIdx), int(b.SubType)
		if prevBlock != block {
			prevBlock, prevIdx = block, -1
			appendGap()
		}
		if prevIdx != idx {
			prevIdx = idx
			appendGap()
		}
		ruby, rubyBase, space, emphasis := 0, 0, 0, 0
		switch subType & 6 {
		case 6:
			ruby = 1
		case 2:
			rubyBase = 1
		}
		if (subType & 8) == 8 {
			space = 1
		}
		if (subType & 16) == 16 {
			emphasis = 1
		}
		vertical = subType & 1
		features = append(features, detBoxes[id].feat[:]...)
		features = append(features, float32(vertical*5), float32(rubyBase*5), float32(ruby*5), float32(space*5), float32(emphasis*5), 0)
		featIdx = append(featIdx, featIdxInfo{id: id, block: block, idx: idx, subIdx: subIdx, subType: subType})
	}
	return features, featIdx
}

func softmaxRows(logits []float32, lastDim int) []float32 {
	rows := len(logits) / lastDim
	out := make([]float32, len(logits))
	for r := range rows {
		base := r * lastDim
		mx := float32(math.Inf(-1))
		for j := range lastDim {
			mx = max(mx, logits[base+j])
		}
		sum := 0.0
		for j := range lastDim {
			e := math.Exp(float64(logits[base+j] - mx))
			out[base+j] = float32(e)
			sum += e
		}
		inv := float32(1.0 / sum)
		for j := range lastDim {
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
	for r := range rows {
		base := r * lastDim
		for j := range lastDim {
			buf[j] = idxProb{idx: j, p: probs[base+j]}
		}
		for i := range k {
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

type top5Slot struct {
	idx int
	val float32
}

func insertTop5(top *[5]top5Slot, idx int, v float32) {
	if v <= top[4].val {
		return
	}
	pos := 4
	for pos > 0 && v > top[pos-1].val {
		top[pos] = top[pos-1]
		pos--
	}
	top[pos] = top5Slot{idx: idx, val: v}
}

func softmaxTopK5(logits []float32, lastDim int, out []idxProb) {
	rows := len(logits) / lastDim
	negInf := float32(math.Inf(-1))
	for r := range rows {
		row := logits[r*lastDim : (r+1)*lastDim]
		var top [5]top5Slot
		for i := range 5 {
			top[i] = top5Slot{idx: -1, val: negInf}
		}
		mx := negInf
		for j, v := range row {
			mx = max(mx, v)
			insertTop5(&top, j, v)
		}
		cut := mx - 25.0
		sum := 0.0
		for _, v := range row {
			if v > cut {
				sum += math.Exp(float64(v - mx))
			}
		}
		inv := 1.0 / sum
		outBase := r * 5
		for i := range 5 {
			if top[i].idx >= 0 {
				out[outBase+i] = idxProb{idx: top[i].idx, p: float32(math.Exp(float64(top[i].val-mx)) * inv)}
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
	for i := range 100 {
		if i%2 == 0 {
			trSOT[i], trEOT[i] = 5, -5
		} else {
			trSOT[i], trEOT[i] = -5, 5
		}
	}
}

func countChunkRubyExtras(features []float32, curI, limit int) int {
	r, s := 0, 0
	for k := curI; k < limit; k++ {
		if features[k*encoderDim+103] > 0 {
			r++
		}
		switch {
		case s == 0 && features[k*encoderDim+101] > 0:
			r += 3
			s = 1
		case s == 1 && features[k*encoderDim+102] > 0:
			s = 2
		case s == 2 && features[k*encoderDim+102] == 0:
			s = 0
		}
	}
	return r
}

func findChunkEnd(features []float32, curI, maxFeatures int) int {
	r := countChunkRubyExtras(features, curI, min(curI+maxEncoderLen-3, maxFeatures))
	curJ := min(maxFeatures, curI+(maxEncoderLen-3-r))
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
	return curJ
}

func buildTransformerChunks(features []float32) ([]chunkState, []float32, []float32) {
	maxFeatures := len(features) / encoderDim
	if maxFeatures == 0 {
		return nil, nil, nil
	}
	var chunks []chunkState
	var allEncIn, allKeyMask []float32
	curI, prevJ, keepBack := 0, 0, 0
	for curI < maxFeatures {
		curJ := findChunkEnd(features, curI, maxFeatures)
		if prevJ == curJ {
			keepBack, curI = 0, curJ
			continue
		}
		var cs chunkState
		cs.prevJ, cs.curJ, cs.keepBack = prevJ, curJ, keepBack
		for i := range cs.decIn {
			cs.decIn[i] = decoderMSK
		}
		cs.decIn[0] = decoderSOT
		cIdx := len(chunks)
		chunks = append(chunks, cs)

		allEncIn = append(allEncIn, make([]float32, encInElems)...)
		encIn := allEncIn[cIdx*encInElems : (cIdx+1)*encInElems]
		copy(encIn[0:encoderDim], trSOT[:])
		n := curJ - curI
		copy(encIn[encoderDim:(1+n)*encoderDim], features[curI*encoderDim:curJ*encoderDim])
		copy(encIn[(1+n)*encoderDim:(2+n)*encoderDim], trEOT[:])

		allKeyMask = append(allKeyMask, make([]float32, maxEncoderLen)...)
		keyMask := allKeyMask[cIdx*maxEncoderLen : (cIdx+1)*maxEncoderLen]
		for i := range maxEncoderLen {
			if i >= 2+n {
				keyMask[i] = float32(math.Inf(-1))
			}
		}
		if curJ >= maxFeatures {
			break
		}
		prevJ, keepBack, curI = curJ, 0, curJ
	}
	return chunks, allEncIn, allKeyMask
}

type topKUpdateCtx struct {
	tk1, tk2, tk3 engine.TopK5Result
	slot          int
	chosen        []trCand
	candsBuf      *[125]trCand
}

func bestDecodedCandidate(c topKUpdateCtx, rowBase int) trCand {
	cands := c.candsBuf[:0]
	for j1 := range 5 {
		x1 := idxProb{idx: int(c.tk1.Idx[rowBase+j1]), p: c.tk1.Prob[rowBase+j1]}
		if len(cands) > 0 && x1.p < 0.1 {
			break
		}
		cands = appendTopKInner(c, rowBase, x1, cands)
	}
	sort.Slice(cands, func(a, b int) bool { return cands[a].prob > cands[b].prob })
	for _, cd := range cands {
		if cd.code <= 0x3FFFF {
			return cd
		}
	}
	return cands[0]
}

func appendTopKInner(c topKUpdateCtx, rowBase int, x1 idxProb, cands []trCand) []trCand {
	for j2 := range 5 {
		x2 := idxProb{idx: int(c.tk2.Idx[rowBase+j2]), p: c.tk2.Prob[rowBase+j2]}
		if len(cands) > 0 && x2.p < 0.1 {
			break
		}
		for j3 := range 5 {
			x3 := idxProb{idx: int(c.tk3.Idx[rowBase+j3]), p: c.tk3.Prob[rowBase+j3]}
			if len(cands) > 0 && x3.p < 0.1 {
				break
			}
			if x1.p <= 0 || x2.p <= 0 || x3.p <= 0 {
				continue
			}
			prob := math.Exp((math.Log(float64(x1.p)) + math.Log(float64(x2.p)) + math.Log(float64(x3.p))) / 3.0)
			cands = append(cands, trCand{code: decodeID(x1.idx, x2.idx, x3.idx), prob: prob})
		}
	}
	return cands
}

func updateChunkFromTopK(cs *chunkState, c topKUpdateCtx) (retired bool, earlyStop bool) {
	for i := range maxDecoderLen {
		best := bestDecodedCandidate(c, (c.slot*maxDecoderLen+i)*5)
		c.chosen[i] = best
		cs.predOut[i] = best.code
	}
	if cs.iter > 0 {
		done := 0
		for _, cd := range c.chosen {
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
	for i := range maxDecoderLen - 1 {
		if c.chosen[i].prob < pTh {
			cs.decIn[i+1] = decoderMSK
		} else {
			cs.decIn[i+1] = int64(c.chosen[i].code)
		}
	}
	cs.iter++
	return false, false
}

func collectLineBuf(chunks []chunkState) ([]lineBufEntry, []rune) {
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
	return lineBuf, resultTxt
}

func expandBoxBounds(bounds *[4]float32, x1, y1, x2, y2 float32) {
	if bounds[0] < -1000 {
		bounds[0] = x1
	} else {
		bounds[0] = min(bounds[0], x1)
	}
	if bounds[2] < -1000 {
		bounds[2] = x2
	} else {
		bounds[2] = max(bounds[2], x2)
	}
	if bounds[1] < -1000 {
		bounds[1] = y1
	} else {
		bounds[1] = min(bounds[1], y1)
	}
	if bounds[3] < -1000 {
		bounds[3] = y2
	} else {
		bounds[3] = max(bounds[3], y2)
	}
}

type lineReconState struct {
	lines    []LineInfo
	boxes    []BoxInfo
	bounds   [4]float32
	lineVert int
	blockIdx int
	lineIdx  int
	lineText []rune
}

func (ls *lineReconState) flush() {
	if len(ls.lineText) == 0 {
		return
	}
	ls.lines = append(ls.lines, LineInfo{
		BlockIdx: ls.blockIdx, LineIdx: ls.lineIdx, Text: string(ls.lineText),
		Vertical: ls.lineVert, X1: ls.bounds[0], Y1: ls.bounds[1], X2: ls.bounds[2], Y2: ls.bounds[3],
	})
	ls.bounds = [4]float32{-2000, -2000, -2000, -2000}
	ls.lineVert, ls.lineText = 0, nil
}

func (ls *lineReconState) appendChar(c rune, fi featIdxInfo, db detBox) {
	ls.blockIdx, ls.lineIdx = fi.block, fi.idx
	ruby, rubyBase, emphasis := 0, 0, 0
	switch fi.subType & 6 {
	case 6:
		ruby = 1
	case 2:
		rubyBase = 1
	}
	if (fi.subType & 16) == 16 {
		emphasis = 1
	}
	ls.lineVert = fi.subType & 1
	if ruby == 0 {
		expandBoxBounds(&ls.bounds, db.cx-db.w/2, db.cy-db.h/2, db.cx+db.w/2, db.cy+db.h/2)
	}
	ls.lineText = append(ls.lineText, c)
	ls.boxes = append(ls.boxes, BoxInfo{
		BlockIdx: ls.blockIdx, LineIdx: ls.lineIdx, SubIdx: fi.subIdx,
		Text: string(c), Vertical: ls.lineVert,
		CX: db.cx, CY: db.cy, W: db.w, H: db.h,
		Ruby: ruby, RubyBase: rubyBase, Emphasis: emphasis,
	})
}

func (ls *lineReconState) processEntry(ld lineBufEntry, detBoxes []detBox, featIdx []featIdxInfo) {
	k := ld.prevJ
	for _, c := range ld.predStr {
		if c == 0xFFF9 || c == 0xFFFA || c == 0xFFFB {
			ls.lineText = append(ls.lineText, c)
			continue
		}
		if k >= len(featIdx) {
			return
		}
		if featIdx[k].id < 0 || c == '\n' {
			ls.flush()
			for k < len(featIdx) && k < ld.curJ && featIdx[k].id < 0 {
				k++
			}
			if k >= ld.curJ {
				return
			}
			if c == '\n' {
				continue
			}
		}
		if isUnicodeSpace(c) {
			ls.lineText = append(ls.lineText, c)
			continue
		}
		fi := featIdx[k]
		ls.appendChar(c, fi, detBoxes[fi.id])
		k++
		if k >= ld.curJ {
			return
		}
	}
}

func reconstructLinesAndBoxes(lineBuf []lineBufEntry, detBoxes []detBox, featIdx []featIdxInfo) ([]LineInfo, []BoxInfo) {
	ls := lineReconState{
		bounds:   [4]float32{-2000, -2000, -2000, -2000},
		blockIdx: -1,
		lineIdx:  -1,
	}
	for _, ld := range lineBuf {
		ls.processEntry(ld, detBoxes, featIdx)
	}
	ls.flush()
	return ls.lines, ls.boxes
}

func reconstructBlocks(lines []LineInfo) []BlockInfo {
	var blocks []BlockInfo
	bounds := [4]float32{-2000, -2000, -2000, -2000}
	bVert, curBlock := 0, -1
	var bText bytes.Buffer
	flushBlock := func() {
		if bText.Len() > 0 {
			blocks = append(blocks, BlockInfo{
				BlockIdx: curBlock, Text: bText.String(),
				Vertical: bVert, X1: bounds[0], Y1: bounds[1], X2: bounds[2], Y2: bounds[3],
			})
			bounds = [4]float32{-2000, -2000, -2000, -2000}
			bVert = 0
			bText.Reset()
		}
	}
	for _, ln := range lines {
		if curBlock != ln.BlockIdx {
			flushBlock()
			curBlock = ln.BlockIdx
		}
		expandBoxBounds(&bounds, ln.X1, ln.Y1, ln.X2, ln.Y2)
		bText.WriteString(ln.Text)
		bText.WriteByte('\n')
		bVert = ln.Vertical
	}
	flushBlock()
	return blocks
}

func reconstructResult(chunks []chunkState, detBoxes []detBox, featIdx []featIdxInfo) *Result {
	res := &Result{Block: make([]BlockInfo, 0), Box: make([]BoxInfo, 0), Line: make([]LineInfo, 0)}
	if len(chunks) == 0 {
		return res
	}
	lineBuf, resultTxt := collectLineBuf(chunks)
	res.Line, res.Box = reconstructLinesAndBoxes(lineBuf, detBoxes, featIdx)
	res.Block = reconstructBlocks(res.Line)
	res.Text = string(resultTxt)
	return res
}

func (p *Pipeline) runEncoderBatches(allEncIn, allKeyMask []float32, numChunks int) ([]float32, error) {
	encB := max(p.enc.BatchSize, 1)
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
		tEnc := time.Now()
		var encOuts map[string][]float32
		var err error
		if p.prof != nil {
			encOuts, err = p.enc.RunViewProfiled(p.prof, "TransformerEncoder", map[string]any{"encoder_input": encInBatch, "key_mask": keyMaskBatch})
		} else {
			encOuts, err = p.enc.RunView(map[string]any{"encoder_input": encInBatch, "key_mask": keyMaskBatch})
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
	return allEncOut, nil
}

type decoderBatchRunner struct {
	p              *Pipeline
	chunks         []chunkState
	allEncOut      []float32
	allKeyMask     []float32
	decB           int
	decEncOutBatch []float32
	decInBatch     []int64
	decMaskBatch   []float32
	active         []int
	retired        []bool
	chosen         []trCand
	candsBuf       [125]trCand
}

func (r *decoderBatchRunner) step() error {
	n := min(r.decB, len(r.active))
	for s := range n {
		c := r.active[s]
		copy(r.decEncOutBatch[s*encOutElems:(s+1)*encOutElems], r.allEncOut[c*encOutElems:(c+1)*encOutElems])
		copy(r.decInBatch[s*maxDecoderLen:(s+1)*maxDecoderLen], r.chunks[c].decIn[:])
		copy(r.decMaskBatch[s*maxEncoderLen:(s+1)*maxEncoderLen], r.allKeyMask[c*maxEncoderLen:(c+1)*maxEncoderLen])
	}
	for s := n; s < r.decB; s++ {
		copy(r.decEncOutBatch[s*encOutElems:(s+1)*encOutElems], r.decEncOutBatch[:encOutElems])
		copy(r.decInBatch[s*maxDecoderLen:(s+1)*maxDecoderLen], r.decInBatch[:maxDecoderLen])
		copy(r.decMaskBatch[s*maxEncoderLen:(s+1)*maxEncoderLen], r.decMaskBatch[:maxEncoderLen])
	}
	tDec := time.Now()
	inputs := map[string]any{"encoder_output": r.decEncOutBatch, "decoder_input": r.decInBatch, "key_mask": r.decMaskBatch}
	var decTopK map[string]engine.TopK5Result
	var err error
	if r.p.prof != nil {
		decTopK, err = r.p.dec.RunTopK5ViewProfiled(r.p.prof, "TransformerDecoder", inputs)
	} else {
		decTopK, err = r.p.dec.RunTopK5View(inputs)
	}
	if r.p.stageProf != nil {
		r.p.stageProf.Transformer.DecoderCalls++
		r.p.stageProf.Transformer.DecoderMS += float64(time.Since(tDec).Nanoseconds()) / 1e6
	}
	if err != nil {
		return err
	}
	r.updateFromTopK(decTopK, n)
	return nil
}

func (r *decoderBatchRunner) updateFromTopK(decTopK map[string]engine.TopK5Result, n int) {
	tSM := time.Now()
	tk1, tk2, tk3 := decTopK["modulo_1091"], decTopK["modulo_1093"], decTopK["modulo_1097"]
	for s := range n {
		ret, early := updateChunkFromTopK(&r.chunks[r.active[s]], topKUpdateCtx{tk1: tk1, tk2: tk2, tk3: tk3, slot: s, chosen: r.chosen, candsBuf: &r.candsBuf})
		r.retired[s] = ret
		if early && r.p.stageProf != nil {
			r.p.stageProf.Transformer.EarlyStopChunks++
		}
	}
	if r.p.prof != nil || r.p.stageProf != nil {
		dt := time.Since(tSM)
		if r.p.prof != nil {
			r.p.prof.RecordCPU("CPU", "TransformerSoftmaxTopK", float64(dt.Nanoseconds())/1000.0)
		}
		if r.p.stageProf != nil {
			r.p.stageProf.Transformer.SoftmaxTopKMS += float64(dt.Nanoseconds()) / 1e6
		}
	}
	keep := 0
	for s := range n {
		if !r.retired[s] {
			r.active[keep] = r.active[s]
			keep++
		}
	}
	rem := len(r.active) - n
	copy(r.active[keep:], r.active[n:])
	r.active = r.active[:keep+rem]
}

func (p *Pipeline) runDecoderBatches(chunks []chunkState, allEncOut, allKeyMask []float32) error {
	decB := max(p.dec.BatchSize, 1)
	active := make([]int, len(chunks))
	for i := range active {
		active[i] = i
	}
	r := &decoderBatchRunner{
		p: p, chunks: chunks, allEncOut: allEncOut, allKeyMask: allKeyMask, decB: decB,
		decEncOutBatch: make([]float32, decB*encOutElems),
		decInBatch:     make([]int64, decB*maxDecoderLen),
		decMaskBatch:   make([]float32, decB*maxEncoderLen),
		active:         active,
		retired:        make([]bool, decB),
		chosen:         make([]trCand, maxDecoderLen),
	}
	for len(r.active) > 0 {
		if err := r.step(); err != nil {
			return err
		}
	}
	return nil
}

func (p *Pipeline) runTransformer(features []float32, detBoxes []detBox, featIdx []featIdxInfo) (*Result, error) {
	chunks, allEncIn, allKeyMask := buildTransformerChunks(features)
	if len(chunks) == 0 {
		return &Result{Block: make([]BlockInfo, 0), Box: make([]BoxInfo, 0), Line: make([]LineInfo, 0)}, nil
	}
	allEncOut, err := p.runEncoderBatches(allEncIn, allKeyMask, len(chunks))
	if err != nil {
		return nil, err
	}
	if err := p.runDecoderBatches(chunks, allEncOut, allKeyMask); err != nil {
		return nil, err
	}
	tRecon := time.Now()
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
