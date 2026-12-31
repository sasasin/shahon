package folio

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"unicode"

	"github.com/sasasin/shahon/internal/ocr"
)

// PageInput supplies one page's OCR output and optional original image size.
type PageInput struct {
	Index  int
	Name   string
	Width  float32
	Height float32
	Result *ocr.Result
}

// ElemKind classifies a marginal text line.
type ElemKind int

const (
	KindNone ElemKind = iota
	KindFolio
	KindHead
	KindFolioAndHead
)

// Removal describes one removed (or partially removed) line on a page.
type Removal struct {
	PageIndex            int
	PageName             string
	BlockIdx             int
	LineIdx              int
	Label                string // "folio", "head", "folio+head", "margin"
	Reason               string
	OriginalText         string
	RemovedText          string
	KeptText             string
	PartialSide          string // "" = whole line, "prefix" = start tokens, "suffix" = end tokens
	RemovedNonSpaceRunes int
	X1, Y1, X2, Y2       float32
}

// PageReport summarizes removals and cleaned text for one page.
type PageReport struct {
	PageIndex int
	PageName  string
	Removals  []Removal
	CleanText string
}

type edgeKind int

const (
	edgeTop edgeKind = iota
	edgeBottom
	edgeLeft
	edgeRight
)

func (e edgeKind) String() string {
	switch e {
	case edgeTop:
		return "top"
	case edgeBottom:
		return "bottom"
	case edgeLeft:
		return "left"
	case edgeRight:
		return "right"
	default:
		return "unknown"
	}
}

type lineMeta struct {
	pageIdx        int
	lineArrIdx     int
	blockIdx       int
	lineIdx        int
	line           ocr.LineInfo
	charSize       float32
	nonSpaceRunes  int
	cleanText      string
	x1, y1, x2, y2 float64 // page-normalized [0, 1]
	cx, cy         float64
	excludedMargin bool
}

type subPage struct {
	pageIdx      int
	isSpread     bool
	subIdx       int
	x0, x1       float64
	sparse       bool
	bodyX1       float64
	bodyY1       float64
	bodyX2       float64
	bodyY2       float64
	bodyCharSize float32
	lines        []*lineMeta
}

type parsedText struct {
	kind         ElemKind
	folioNum     int
	folioExact   bool
	folioPattern string
	folioSide    string
	headText     string
	headRunes    []rune
	origFolio    string
	origHead     string
	cleanLen     int
}

type candidate struct {
	meta      *lineMeta
	sub       *subPage
	edge      edgeKind
	parsed    parsedText
	clusterID int
}

type cluster struct {
	id              int
	edge            edgeKind
	cands           []*candidate
	minX1, maxX2    float64
	minY1, maxY2    float64
	meanCX, meanCY  float64
	pageSet         map[int]bool
	evenCount       int
	oddCount        int
	folioRatio      float64
	headRepeatRatio float64
	seqMatches      int
	avgLen          float64
	accepted        bool
	reason          string
	pairID          int
}

func estimateGlobalPageSize(pages []PageInput) (estW, estH float64) {
	var globalMaxX, globalMaxY float64
	minX1, minY1 := math.MaxFloat64, math.MaxFloat64
	hasCoords := false
	for _, p := range pages {
		if p.Result == nil {
			continue
		}
		for _, ln := range p.Result.Line {
			hasCoords = true
			globalMaxX = max(globalMaxX, float64(ln.X2))
			globalMaxY = max(globalMaxY, float64(ln.Y2))
			if ln.X1 >= 0 {
				minX1 = min(minX1, float64(ln.X1))
			}
			if ln.Y1 >= 0 {
				minY1 = min(minY1, float64(ln.Y1))
			}
		}
	}
	if !hasCoords {
		minX1, minY1 = 0, 0
	}
	estW = max(globalMaxX+minX1, 1)
	estH = max(globalMaxY+minY1, 1)
	return estW, estH
}

func resolvePageSizes(pages []PageInput) (widths, heights []float64) {
	n := len(pages)
	widths = make([]float64, n)
	heights = make([]float64, n)
	estW, estH := estimateGlobalPageSize(pages)
	for i, p := range pages {
		if p.Width > 0 && p.Height > 0 {
			widths[i], heights[i] = float64(p.Width), float64(p.Height)
			continue
		}
		w, h := estW, estH
		if p.Result != nil {
			for _, ln := range p.Result.Line {
				w = max(w, float64(ln.X2)+1)
				h = max(h, float64(ln.Y2)+1)
			}
		}
		widths[i], heights[i] = w, h
	}
	return widths, heights
}

func buildLineMetas(pages []PageInput, widths, heights []float64) [][]*lineMeta {
	all := make([][]*lineMeta, len(pages))
	for pi, p := range pages {
		if p.Result == nil {
			continue
		}
		w, h := widths[pi], heights[pi]
		boxSizes := make(map[blKey][]float32)
		for _, bx := range p.Result.Box {
			if bx.Ruby == 0 {
				k := blKey{bx.BlockIdx, bx.LineIdx}
				boxSizes[k] = append(boxSizes[k], max(bx.W, bx.H))
			}
		}
		metas := make([]*lineMeta, len(p.Result.Line))
		for li, ln := range p.Result.Line {
			cs := medianFloat32(boxSizes[blKey{ln.BlockIdx, ln.LineIdx}])
			if cs == 0 {
				cs = min(ln.X2-ln.X1, ln.Y2-ln.Y1)
			}
			clean := strings.TrimSpace(stripRubyMarkup(ln.Text))
			nsRunes := 0
			for _, r := range clean {
				if !unicode.IsSpace(r) {
					nsRunes++
				}
			}
			m := &lineMeta{
				pageIdx: pi, lineArrIdx: li, blockIdx: ln.BlockIdx, lineIdx: ln.LineIdx,
				line: ln, charSize: cs, nonSpaceRunes: nsRunes, cleanText: clean,
				x1: float64(ln.X1) / w, y1: float64(ln.Y1) / h,
				x2: float64(ln.X2) / w, y2: float64(ln.Y2) / h,
			}
			m.cx, m.cy = (m.x1+m.x2)/2, (m.y1+m.y2)/2
			metas[li] = m
		}
		all[pi] = metas
	}
	return all
}

func checkMargin(m *lineMeta, margin MarginSpec) (string, bool) {
	switch {
	case margin.Top > 0 && m.cy < margin.Top && m.y2 < margin.Top+0.08:
		return "margin:top", true
	case margin.Bottom > 0 && m.cy > 1.0-margin.Bottom && m.y1 > 1.0-margin.Bottom-0.08:
		return "margin:bottom", true
	case margin.Left > 0 && m.cx < margin.Left && m.x2 < margin.Left+0.08:
		return "margin:left", true
	case margin.Right > 0 && m.cx > 1.0-margin.Right && m.x1 > 1.0-margin.Right-0.08:
		return "margin:right", true
	default:
		return "", false
	}
}

func isSpreadPage(w, h float64, active []*lineMeta) bool {
	if w <= h*1.15 {
		return false
	}
	leftChars, rightChars := 0, 0
	for _, m := range active {
		if m.cx < 0.48 {
			leftChars += m.nonSpaceRunes
		} else if m.cx > 0.52 {
			rightChars += m.nonSpaceRunes
		}
	}
	return leftChars >= 30 && rightChars >= 30
}

func populateSubPageBody(sp *subPage) {
	subW := sp.x1 - sp.x0
	lineSpan := func(m *lineMeta) float64 {
		if m.line.Vertical != 0 {
			return m.y2 - m.y1
		}
		return (m.x2 - m.x1) / subW
	}
	totalChars := 0
	var maxSpan float64
	for _, m := range sp.lines {
		totalChars += m.nonSpaceRunes
		maxSpan = max(maxSpan, lineSpan(m))
	}
	if totalChars < 30 {
		sp.sparse = true
		return
	}
	var bodyLines []*lineMeta
	for _, m := range sp.lines {
		if (maxSpan > 0 && lineSpan(m) >= maxSpan*0.3) || m.nonSpaceRunes >= 8 {
			bodyLines = append(bodyLines, m)
		}
	}
	if len(bodyLines) == 0 {
		bodyLines = sp.lines
	}
	sp.bodyX1, sp.bodyY1 = 1.0, 1.0
	sp.bodyX2, sp.bodyY2 = 0.0, 0.0
	sizes := make([]float32, 0, len(bodyLines))
	for _, m := range bodyLines {
		sp.bodyX1 = min(sp.bodyX1, (m.x1-sp.x0)/subW)
		sp.bodyX2 = max(sp.bodyX2, (m.x2-sp.x0)/subW)
		sp.bodyY1 = min(sp.bodyY1, m.y1)
		sp.bodyY2 = max(sp.bodyY2, m.y2)
		if m.charSize > 0 {
			sizes = append(sizes, m.charSize)
		}
	}
	sp.bodyCharSize = medianFloat32(sizes)
}

func buildSubPages(pageIdx int, w, h float64, metas []*lineMeta) []*subPage {
	var active []*lineMeta
	for _, m := range metas {
		if !m.excludedMargin {
			active = append(active, m)
		}
	}
	var subs []*subPage
	if isSpreadPage(w, h, active) {
		spL := &subPage{pageIdx: pageIdx, isSpread: true, subIdx: 0, x0: 0, x1: 0.5}
		spR := &subPage{pageIdx: pageIdx, isSpread: true, subIdx: 1, x0: 0.5, x1: 1.0}
		for _, m := range active {
			if m.cx < 0.5 {
				spL.lines = append(spL.lines, m)
			} else {
				spR.lines = append(spR.lines, m)
			}
		}
		subs = append(subs, spL, spR)
	} else {
		subs = append(subs, &subPage{pageIdx: pageIdx, subIdx: 0, x0: 0, x1: 1.0, lines: active})
	}
	for _, sp := range subs {
		populateSubPageBody(sp)
	}
	return subs
}

func lineAxisCoord(m *lineMeta) float64 {
	if m.line.Vertical != 0 {
		return m.cx
	}
	return m.cy
}

func isIsolatedOrEdge(m *lineMeta, blockLines map[int][]*lineMeta) bool {
	bl := blockLines[m.blockIdx]
	if len(bl) <= 2 {
		return true
	}
	pos := slices.Index(bl, m)
	if pos != 0 && pos != len(bl)-1 {
		return false
	}
	gaps := make([]float64, 0, len(bl)-1)
	for i := 0; i+1 < len(bl); i++ {
		gaps = append(gaps, math.Abs(lineAxisCoord(bl[i+1])-lineAxisCoord(bl[i])))
	}
	medGap := medianFloat64(gaps)
	if medGap <= 0 {
		return false
	}
	var adjGap float64
	if pos == 0 {
		adjGap = math.Abs(lineAxisCoord(bl[1]) - lineAxisCoord(bl[0]))
	} else {
		adjGap = math.Abs(lineAxisCoord(bl[pos]) - lineAxisCoord(bl[pos-1]))
	}
	return adjGap >= medGap*2.2
}

func matchCandidateEdge(m *lineMeta, sp *subPage) (edgeKind, bool) {
	subW := sp.x1 - sp.x0
	rx1, rx2, rcx := (m.x1-sp.x0)/subW, (m.x2-sp.x0)/subW, (m.cx-sp.x0)/subW
	ry1, ry2, rcy := m.y1, m.y2, m.cy
	switch {
	case rcy < 0.18 && ry2 < 0.24 && (sp.sparse || rcy < sp.bodyY1+0.01 || ry2 <= sp.bodyY1+0.02):
		return edgeTop, true
	case rcy > 0.82 && ry1 > 0.76 && (sp.sparse || rcy > sp.bodyY2-0.01 || ry1 >= sp.bodyY2-0.02):
		return edgeBottom, true
	case rcx < 0.16 && rx2 < 0.22 && (sp.sparse || rcx < sp.bodyX1+0.01):
		return edgeLeft, true
	case rcx > 0.84 && rx1 > 0.78 && (sp.sparse || rcx > sp.bodyX2-0.01):
		return edgeRight, true
	default:
		return 0, false
	}
}

func filterCrowdedEdge(edge edgeKind, list []*candidate, sp *subPage) []*candidate {
	if len(list) < 3 {
		return list
	}
	if len(list) >= 4 {
		return nil
	}
	subW := sp.x1 - sp.x0
	dist := func(c *candidate) float64 {
		switch edge {
		case edgeTop:
			return c.meta.cy
		case edgeBottom:
			return 1.0 - c.meta.cy
		case edgeLeft:
			return (c.meta.cx - sp.x0) / subW
		default:
			return 1.0 - (c.meta.cx-sp.x0)/subW
		}
	}
	slices.SortFunc(list, func(a, b *candidate) int {
		da, db := dist(a), dist(b)
		if da < db {
			return -1
		}
		if da > db {
			return 1
		}
		return 0
	})
	return list[:2]
}

func extractSubPageCandidates(sp *subPage) []*candidate {
	if len(sp.lines) == 0 {
		return nil
	}
	blockLines := make(map[int][]*lineMeta)
	for _, m := range sp.lines {
		blockLines[m.blockIdx] = append(blockLines[m.blockIdx], m)
	}
	perEdge := make(map[edgeKind][]*candidate)
	for _, m := range sp.lines {
		if m.nonSpaceRunes < 1 || m.nonSpaceRunes > 40 {
			continue
		}
		if sp.bodyCharSize > 0 && m.charSize > sp.bodyCharSize*1.4 {
			continue
		}
		if !isIsolatedOrEdge(m, blockLines) {
			continue
		}
		edge, matched := matchCandidateEdge(m, sp)
		if !matched {
			continue
		}
		parsed := classifyText(m.line.Text)
		if parsed.kind == KindNone {
			continue
		}
		perEdge[edge] = append(perEdge[edge], &candidate{meta: m, sub: sp, edge: edge, parsed: parsed, clusterID: -1})
	}
	var out []*candidate
	for edge, list := range perEdge {
		out = append(out, filterCrowdedEdge(edge, list, sp)...)
	}
	return out
}

func extractCandidates(subs []*subPage) []*candidate {
	var cands []*candidate
	for _, sp := range subs {
		cands = append(cands, extractSubPageCandidates(sp)...)
	}
	return cands
}

func zonePosName(edge edgeKind, cx, cy float64) string {
	_ = cy
	switch edge {
	case edgeTop:
		return posWithLR("top", cx)
	case edgeBottom:
		return posWithLR("bottom", cx)
	case edgeLeft:
		return "left"
	case edgeRight:
		return "right"
	default:
		return edge.String()
	}
}

func posWithLR(prefix string, cx float64) string {
	switch {
	case cx < 0.33:
		return prefix + "-left"
	case cx > 0.67:
		return prefix + "-right"
	default:
		return prefix + "-center"
	}
}

func buildRemovalForCandidate(c *candidate, mode Mode, reason string) (Removal, bool) {
	m, pt := c.meta, c.parsed
	rem := Removal{
		PageIndex: m.pageIdx, BlockIdx: m.blockIdx, LineIdx: m.lineIdx,
		Reason: reason, OriginalText: m.line.Text,
		X1: m.line.X1, Y1: m.line.Y1, X2: m.line.X2, Y2: m.line.Y2,
	}
	switch mode {
	case ModeBoth:
		return fillRemovalBoth(rem, pt, m.line.Text)
	case ModeFolio:
		return fillRemovalFolio(rem, pt, m.line.Text)
	case ModeHead:
		return fillRemovalHead(rem, pt, m.line.Text)
	default:
		return Removal{}, false
	}
}

func fillRemovalBoth(rem Removal, pt parsedText, orig string) (Removal, bool) {
	switch pt.kind {
	case KindFolio:
		rem.Label = "folio"
	case KindHead:
		rem.Label = "head"
	case KindFolioAndHead:
		rem.Label = "folio+head"
	default:
		return Removal{}, false
	}
	rem.RemovedText = orig
	return rem, true
}

func fillRemovalFolio(rem Removal, pt parsedText, orig string) (Removal, bool) {
	switch pt.kind {
	case KindFolio:
		rem.Label, rem.RemovedText = "folio", orig
		return rem, true
	case KindFolioAndHead:
		rem.Label, rem.PartialSide = "folio", pt.folioSide
		rem.RemovedText, rem.KeptText = pt.origFolio, pt.origHead
		rem.RemovedNonSpaceRunes = countRawNonSpaceRunes(pt.origFolio)
		return rem, rem.RemovedNonSpaceRunes > 0
	default:
		return Removal{}, false
	}
}

func fillRemovalHead(rem Removal, pt parsedText, orig string) (Removal, bool) {
	switch pt.kind {
	case KindHead:
		rem.Label, rem.RemovedText = "head", orig
		return rem, true
	case KindFolioAndHead:
		rem.Label = "head"
		if pt.folioSide == "prefix" {
			rem.PartialSide = "suffix"
		} else {
			rem.PartialSide = "prefix"
		}
		rem.RemovedText, rem.KeptText = pt.origHead, pt.origFolio
		rem.RemovedNonSpaceRunes = countRawNonSpaceRunes(pt.origHead)
		return rem, rem.RemovedNonSpaceRunes > 0
	default:
		return Removal{}, false
	}
}

func recordSinglePageRemovals(cands []*candidate, mode Mode, addRemoval func(Removal)) {
	for _, c := range cands {
		m := c.meta
		if (c.parsed.kind != KindFolio && c.parsed.kind != KindFolioAndHead) || !c.parsed.folioExact {
			continue
		}
		if c.sub.bodyCharSize > 0 && m.charSize > c.sub.bodyCharSize*1.15 {
			continue
		}
		strict := (c.edge == edgeTop && m.cy < 0.12) ||
			(c.edge == edgeBottom && m.cy > 0.88) ||
			(c.edge == edgeLeft && m.cx < 0.10) ||
			(c.edge == edgeRight && m.cx > 0.90)
		if !strict {
			continue
		}
		lineCnt := 0
		for _, sm := range c.sub.lines {
			if sm.blockIdx == m.blockIdx {
				lineCnt++
			}
		}
		if lineCnt > 1 {
			continue
		}
		reason := fmt.Sprintf("single-page:%s(exact-folio)", zonePosName(c.edge, m.cx, m.cy))
		if rem, ok := buildRemovalForCandidate(c, mode, reason); ok {
			addRemoval(rem)
		}
	}
}

func recordMarginRemovals(allMetas [][]*lineMeta, margin MarginSpec, addRemoval func(Removal)) {
	for pi, metas := range allMetas {
		for _, m := range metas {
			reason, ok := checkMargin(m, margin)
			if !ok {
				continue
			}
			m.excludedMargin = true
			addRemoval(Removal{
				PageIndex: pi, BlockIdx: m.blockIdx, LineIdx: m.lineIdx,
				Label: "margin", Reason: reason,
				OriginalText: m.line.Text, RemovedText: m.line.Text,
				X1: m.line.X1, Y1: m.line.Y1, X2: m.line.X2, Y2: m.line.Y2,
			})
		}
	}
}

func recordZoneRemovals(cands []*candidate, clusters []*cluster, mode Mode, addRemoval func(Removal)) {
	const pad = 0.025
	for _, c := range cands {
		for _, cl := range clusters {
			if !cl.accepted || c.edge != cl.edge {
				continue
			}
			m := c.meta
			if m.cx >= cl.minX1-pad && m.cx <= cl.maxX2+pad && m.cy >= cl.minY1-pad && m.cy <= cl.maxY2+pad {
				if rem, ok := buildRemovalForCandidate(c, mode, cl.reason); ok {
					addRemoval(rem)
				}
				break
			}
		}
	}
}

func collectSubPages(n int, widths, heights []float64, allMetas [][]*lineMeta) ([]*subPage, []bool, int) {
	var allSubs []*subPage
	bodyPages := make([]bool, n)
	bodyPageCount := 0
	for pi := range n {
		subs := buildSubPages(pi, widths[pi], heights[pi], allMetas[pi])
		allSubs = append(allSubs, subs...)
		for _, sp := range subs {
			if !sp.sparse {
				bodyPages[pi] = true
			}
		}
		if bodyPages[pi] {
			bodyPageCount++
		}
	}
	return allSubs, bodyPages, bodyPageCount
}

func detect(pages []PageInput, opts Options) [][]Removal {
	opts = opts.normalized()
	n := len(pages)
	removals := make([][]Removal, n)
	if n == 0 {
		return removals
	}
	widths, heights := resolvePageSizes(pages)
	allMetas := buildLineMetas(pages, widths, heights)

	type lineKey struct{ pageIdx, blockIdx, lineIdx int }
	recorded := make(map[lineKey]bool)
	addRemoval := func(r Removal) {
		k := lineKey{r.PageIndex, r.BlockIdx, r.LineIdx}
		if recorded[k] {
			return
		}
		recorded[k] = true
		r.PageName = pages[r.PageIndex].Name
		removals[r.PageIndex] = append(removals[r.PageIndex], r)
	}
	if !opts.Margin.IsZero() {
		recordMarginRemovals(allMetas, opts.Margin, addRemoval)
	}
	if opts.Mode == ModeMargin {
		return removals
	}
	allSubs, bodyPages, bodyPageCount := collectSubPages(n, widths, heights, allMetas)
	cands := extractCandidates(allSubs)
	if len(cands) == 0 {
		return removals
	}
	if bodyPageCount < 3 {
		recordSinglePageRemovals(cands, opts.Mode, addRemoval)
		return removals
	}
	clusters := clusterCandidates(cands, n, bodyPages, opts.MinPages)
	recordZoneRemovals(cands, clusters, opts.Mode, addRemoval)
	return removals
}
