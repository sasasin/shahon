package textline

import (
	"fmt"
	"os"
	"slices"
)

const (
	sepClusterTh = float32(10.0)
	lineAreaTh   = 20
	boxScale     = 4
	runMode      = 0
)

type charbox struct {
	id         int32
	block      int32
	idx        int32
	subtype    int32 // bit0: vert, bit1/2: (2=rubybase, 6=ruby), bit3: sp, bit4: emphasis, bit5: orphan ruby
	subidx     int32
	doubleLine int32
	direction  float64
	cx, cy     float32
	w, h       float32
	code1      float32
	code2      float32
	code4      float32
	code8      float32
}

type detector struct {
	params     Params
	width      int
	height     int
	chainIDMap []int32
	trackX     []int
	trackY     []int
	trackXi    []float32
	trackYi    []float32
	selectBuf  []int
	selectMark []uint32
	selectGen  uint32
	dfsStack   []int
	visitBuf   []uint8
	memberMark []uint32
	memberGen  uint32
	unbinedFlg []bool
	boundFlg   []bool
	// Scratch buffers for hot loops.
	candBuf    []int32
	nonrubyBuf []int
	sizesBuf   []float32
	doneMark   []uint32
	doneGen    uint32
	oth1Mark   []uint32
	oth1Gen    uint32
	oth2Mark   []uint32
	oth2Gen    uint32
}

func (d *detector) nextSelectGen() uint32 {
	d.selectGen++
	if d.selectGen == 0 {
		clear(d.selectMark)
		d.selectGen = 1
	}
	return d.selectGen
}

func (d *detector) nextMemberGen() uint32 {
	d.memberGen++
	if d.memberGen == 0 {
		clear(d.memberMark)
		d.memberGen = 1
	}
	return d.memberGen
}

func (d *detector) ensureMemberMark(n int) {
	if len(d.memberMark) < n {
		d.memberMark = make([]uint32, n)
		d.memberGen = 0
	}
}

func (d *detector) ensureSelectMark(n int) {
	if len(d.selectMark) < n {
		d.selectMark = make([]uint32, n)
		d.selectGen = 0
	}
}

func (d *detector) ensureChainMarks(n int) {
	if len(d.doneMark) < n {
		d.doneMark = make([]uint32, n)
		d.doneGen = 0
	}
	if len(d.oth1Mark) < n {
		d.oth1Mark = make([]uint32, n)
		d.oth1Gen = 0
	}
	if len(d.oth2Mark) < n {
		d.oth2Mark = make([]uint32, n)
		d.oth2Gen = 0
	}
}

func (d *detector) nextChainMark(mark *[]uint32, gen *uint32) uint32 {
	*gen++
	if *gen == 0 {
		clear(*mark)
		*gen = 1
	}
	return *gen
}

func (d *detector) logf(format string, args ...any) {
	if d.params.Verbose {
		fmt.Fprintf(os.Stderr, format, args...)
	}
}

func detectGo(params Params, imWidth, imHeight int, lineImage, sepImage []float32, inBoxes []InputBox) ([]OutputBox, error) {
	if len(inBoxes) == 0 {
		return nil, nil
	}
	if imWidth <= 0 || imHeight <= 0 {
		return nil, fmt.Errorf("invalid image map size: %dx%d", imWidth, imHeight)
	}
	want := imWidth * imHeight
	if len(lineImage) != want || len(sepImage) != want {
		return nil, fmt.Errorf("line/sep map size mismatch: got %d/%d, want %d", len(lineImage), len(sepImage), want)
	}

	boxes := make([]charbox, len(inBoxes))
	for i, b := range inBoxes {
		var subtype int32
		if float64(b.Code2) > params.RubyBaseCutoff {
			subtype |= 2
		}
		if float64(b.Code1) > params.RubyCutoff {
			subtype |= 2 + 4
		}
		if float64(b.Code8) > params.SpaceCutoff {
			subtype |= 8
		}
		if float64(b.Code4) > params.EmphasisCutoff {
			subtype |= 16
		}
		boxes[i] = charbox{
			id:      int32(i),
			block:   -1,
			idx:     -1,
			subidx:  -1,
			subtype: subtype,
			cx:      b.CX,
			cy:      b.CY,
			w:       b.W,
			h:       b.H,
			code1:   b.Code1,
			code2:   b.Code2,
			code4:   b.Code4,
			code8:   b.Code8,
		}
	}

	d := detector{
		params:     params,
		width:      imWidth,
		height:     imHeight,
		chainIDMap: make([]int32, want),
		selectMark: make([]uint32, len(boxes)),
		memberMark: make([]uint32, len(boxes)),
	}
	d.process(lineImage, sepImage, &boxes)

	slices.SortFunc(boxes, func(a, b charbox) int {
		if a.block != b.block {
			return int(a.block - b.block)
		}
		if a.idx != b.idx {
			return int(a.idx - b.idx)
		}
		if a.subidx != b.subidx {
			return int(a.subidx - b.subidx)
		}
		return int(a.id - b.id)
	})

	out := make([]OutputBox, len(boxes))
	for i, b := range boxes {
		out[i] = OutputBox{
			ID:      b.id,
			Block:   b.block,
			Idx:     b.idx,
			SubIdx:  b.subidx,
			SubType: b.subtype,
		}
	}
	return out, nil
}

func (d *detector) process(lineImage, sepImage []float32, boxes *[]charbox) {
	idImage, idImageMain := d.prepareIDImage(*boxes)
	lineBlocker := d.makeLineBlocker(sepImage)
	lineBoxChain := d.linefind(*boxes, lineImage, lineBlocker)
	d.searchLoop(*boxes, &lineBoxChain, lineBlocker, idImageMain, sepImage)
	d.afterSearch(boxes, &lineBoxChain, lineBlocker, idImage)
	spaceCheck(*boxes)
}
