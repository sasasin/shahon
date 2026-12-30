package folio

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode"

	"github.com/sasasin/ftcn-ocr/internal/ocr"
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
	subIdx       int // 0 for single or left half, 1 for right half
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
	folioPattern string // regex-like dot pattern for OCR-corrupted numerals, e.g. "0.7"
	folioSide    string // "prefix", "suffix", or "" (whole)
	headText     string // normalized head text without spaces
	headRunes    []rune // precomputed ASCII-normalized, space-stripped runes for Levenshtein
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

func resolvePageSizes(pages []PageInput) (widths, heights []float64) {
	n := len(pages)
	widths = make([]float64, n)
	heights = make([]float64, n)

	var globalMaxX, globalMaxY float64
	minX1 := math.MaxFloat64
	minY1 := math.MaxFloat64
	hasCoords := false

	for _, p := range pages {
		if p.Result == nil {
			continue
		}
		for _, ln := range p.Result.Line {
			hasCoords = true
			if float64(ln.X2) > globalMaxX {
				globalMaxX = float64(ln.X2)
			}
			if float64(ln.Y2) > globalMaxY {
				globalMaxY = float64(ln.Y2)
			}
			if float64(ln.X1) >= 0 && float64(ln.X1) < minX1 {
				minX1 = float64(ln.X1)
			}
			if float64(ln.Y1) >= 0 && float64(ln.Y1) < minY1 {
				minY1 = float64(ln.Y1)
			}
		}
	}
	if !hasCoords {
		minX1, minY1 = 0, 0
	}
	estW := globalMaxX + minX1
	estH := globalMaxY + minY1
	if estW <= 0 {
		estW = 1
	}
	if estH <= 0 {
		estH = 1
	}

	for i, p := range pages {
		if p.Width > 0 && p.Height > 0 {
			widths[i] = float64(p.Width)
			heights[i] = float64(p.Height)
			continue
		}
		w, h := estW, estH
		if p.Result != nil {
			for _, ln := range p.Result.Line {
				if float64(ln.X2)+1 > w {
					w = float64(ln.X2) + 1
				}
				if float64(ln.Y2)+1 > h {
					h = float64(ln.Y2) + 1
				}
			}
		}
		widths[i] = w
		heights[i] = h
	}
	return widths, heights
}

// stripRubyMarkup removes bunkoOCR ruby control sequences and aozora ruby notation
// (｜base《ruby》), returning the base text for classification.
func stripRubyMarkup(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	runes := []rune(s)
	for i := 0; i < len(runes); i++ {
		c := runes[i]
		if c == 0xFFF9 || c == 0xFFFB || c == '｜' {
			continue
		}
		if c == 0xFFFA {
			for i+1 < len(runes) && runes[i+1] != 0xFFFB {
				i++
			}
			continue
		}
		if c == '《' {
			j := i + 1
			for j < len(runes) && runes[j] != '》' {
				j++
			}
			if j < len(runes) {
				i = j
				continue
			}
		}
		b.WriteRune(c)
	}
	return b.String()
}

func countNonSpaceRunes(s string) int {
	n := 0
	for _, r := range stripRubyMarkup(s) {
		if !unicode.IsSpace(r) {
			n++
		}
	}
	return n
}

func countRawNonSpaceRunes(s string) int {
	n := 0
	for _, r := range s {
		if !unicode.IsSpace(r) {
			n++
		}
	}
	return n
}

func normalizeASCII(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		switch {
		case r >= '０' && r <= '９':
			b.WriteRune('0' + (r - '０'))
		case r >= 'Ａ' && r <= 'Ｚ':
			b.WriteRune('A' + (r - 'Ａ'))
		case r >= 'ａ' && r <= 'ｚ':
			b.WriteRune('a' + (r - 'ａ'))
		case r == '－' || r == '―' || r == '—' || r == '–' || r == 'ー':
			b.WriteByte('-')
		case r == '　':
			b.WriteByte(' ')
		default:
			b.WriteRune(r)
		}
	}
	return b.String()
}

func removeSpaces(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	for _, r := range s {
		if !unicode.IsSpace(r) {
			b.WriteRune(r)
		}
	}
	return b.String()
}

func trimFolioDecor(tok string) string {
	t := normalizeASCII(strings.TrimSpace(tok))
	t = strings.Trim(t, "-・･·.,_()[]（）［］【】「」『』<>〈〉《》:：/／")
	lower := strings.ToLower(t)
	if strings.HasPrefix(lower, "p.") && len(t) > 2 {
		t = strings.TrimSpace(t[2:])
	} else if strings.HasPrefix(lower, "pp.") && len(t) > 3 {
		t = strings.TrimSpace(t[3:])
	} else if len(t) >= 2 && (t[0] == 'p' || t[0] == 'P') && t[1] >= '0' && t[1] <= '9' {
		t = t[1:]
	}
	return strings.Trim(t, "-・･·.,_()[]（）［］")
}

func isASCIIDigit(r rune) bool {
	return r >= '0' && r <= '9'
}

func isConfusableDigitChar(r rune) bool {
	switch r {
	case 'O', 'o', 'D', 'Q', 'I', 'l', '|', 'r', 'i', '!', 'S', 's', 'Z', 'z', 'B', 'g', 'q', 'b', 't':
		return true
	default:
		return false
	}
}

func parseKanjiNumber(s string) (int, bool) {
	runes := []rune(s)
	if len(runes) == 0 || len(runes) > 6 {
		return 0, false
	}
	digitVal := func(r rune) (int, bool) {
		switch r {
		case '〇', '零':
			return 0, true
		case '一':
			return 1, true
		case '二':
			return 2, true
		case '三':
			return 3, true
		case '四':
			return 4, true
		case '五':
			return 5, true
		case '六':
			return 6, true
		case '七':
			return 7, true
		case '八':
			return 8, true
		case '九':
			return 9, true
		default:
			return 0, false
		}
	}
	unitVal := func(r rune) (int, bool) {
		switch r {
		case '十':
			return 10, true
		case '百':
			return 100, true
		case '千':
			return 1000, true
		default:
			return 0, false
		}
	}
	hasUnit := false
	for _, r := range runes {
		if _, ok := unitVal(r); ok {
			hasUnit = true
			continue
		}
		if _, ok := digitVal(r); !ok {
			return 0, false
		}
	}
	if !hasUnit {
		val := 0
		for _, r := range runes {
			d, _ := digitVal(r)
			val = val*10 + d
		}
		return val, val > 0
	}
	total := 0
	cur := 0
	for _, r := range runes {
		if d, ok := digitVal(r); ok {
			cur = d
			continue
		}
		u, _ := unitVal(r)
		if cur == 0 {
			cur = 1
		}
		total += cur * u
		cur = 0
	}
	total += cur
	return total, total > 0
}

func parseRomanNumber(s string) (int, bool) {
	if len(s) == 0 || len(s) > 8 {
		return 0, false
	}
	u := strings.ToUpper(s)
	val := func(b byte) (int, bool) {
		switch b {
		case 'I':
			return 1, true
		case 'V':
			return 5, true
		case 'X':
			return 10, true
		case 'L':
			return 50, true
		case 'C':
			return 100, true
		case 'D':
			return 500, true
		case 'M':
			return 1000, true
		default:
			return 0, false
		}
	}
	total := 0
	prev := 0
	for i := len(u) - 1; i >= 0; i-- {
		v, ok := val(u[i])
		if !ok {
			return 0, false
		}
		if v < prev {
			total -= v
		} else {
			total += v
			prev = v
		}
	}
	if total <= 0 || total > 3999 {
		return 0, false
	}
	// Reject coincidental English fragments like "MI" or "ID" unless standard.
	return total, true
}

func parseFolioToken(raw string) (num int, exact bool, pattern string, ok bool) {
	t := trimFolioDecor(raw)
	if t == "" {
		return 0, false, "", false
	}
	// Handle simple "1/5" style page counters as folio.
	if a, b, hasSlash := strings.Cut(t, "/"); hasSlash {
		if an, err1 := strconv.Atoi(a); err1 == nil && an >= 0 && len(a) <= 4 {
			if bn, err2 := strconv.Atoi(b); err2 == nil && bn > 0 && len(b) <= 4 {
				return an, true, a, true
			}
		}
	}

	runes := []rune(t)
	allDigits := true
	for _, r := range runes {
		if !isASCIIDigit(r) {
			allDigits = false
			break
		}
	}
	if allDigits && len(runes) >= 1 && len(runes) <= 5 {
		v, err := strconv.Atoi(t)
		if err == nil {
			return v, true, t, true
		}
	}

	if v, ok := parseKanjiNumber(t); ok {
		return v, true, "", true
	}

	// Only accept Roman numerals with short length and clean ASCII letters.
	if len(runes) >= 1 && len(runes) <= 8 {
		if v, ok := parseRomanNumber(t); ok {
			return v, true, "", true
		}
	}

	// OCR-corrupted numerals, e.g. "0r7", "O18", "l05".
	if len(runes) >= 2 && len(runes) <= 5 {
		digitCnt := 0
		confCnt := 0
		var pat strings.Builder
		valid := true
		for _, r := range runes {
			if isASCIIDigit(r) {
				digitCnt++
				pat.WriteRune(r)
			} else if isConfusableDigitChar(r) {
				confCnt++
				pat.WriteByte('.')
			} else {
				valid = false
				break
			}
		}
		if valid && digitCnt >= 1 && confCnt >= 1 && confCnt*2 <= len(runes) {
			return -1, false, pat.String(), true
		}
	}
	return 0, false, "", false
}

func isMainlyDigits(s string) bool {
	ns := removeSpaces(normalizeASCII(s))
	if ns == "" {
		return false
	}
	digits := 0
	total := 0
	for _, r := range ns {
		total++
		if isASCIIDigit(r) {
			digits++
		}
	}
	return digits*2 >= total
}

type textSpan struct {
	text  string
	start int // byte index in original string
	end   int
}

func splitWhitespaceSpans(s string) []textSpan {
	var spans []textSpan
	inWord := false
	start := 0
	for i, r := range s {
		if unicode.IsSpace(r) {
			if inWord {
				spans = append(spans, textSpan{text: s[start:i], start: start, end: i})
				inWord = false
			}
		} else {
			if !inWord {
				start = i
				inWord = true
			}
		}
	}
	if inWord {
		spans = append(spans, textSpan{text: s[start:], start: start, end: len(s)})
	}
	return spans
}

func classifyText(rawLine string) parsedText {
	clean := strings.TrimSpace(stripRubyMarkup(rawLine))
	cleanNoSpace := removeSpaces(clean)
	pt := parsedText{cleanLen: len([]rune(cleanNoSpace))}
	if pt.cleanLen == 0 {
		return pt
	}

	// Single-token folio check (ignoring internal spaces only for pure digits/short tokens).
	if num, exact, pat, ok := parseFolioToken(cleanNoSpace); ok {
		pt.kind = KindFolio
		pt.folioNum = num
		pt.folioExact = exact
		pt.folioPattern = pat
		pt.origFolio = strings.TrimSpace(rawLine)
		return pt
	}

	// Compound folio + head check using whitespace spans on rawLine.
	spans := splitWhitespaceSpans(rawLine)
	if len(spans) >= 2 {
		first := spans[0]
		if num, exact, pat, ok := parseFolioToken(stripRubyMarkup(first.text)); ok {
			restRaw := strings.TrimSpace(rawLine[first.end:])
			restClean := removeSpaces(stripRubyMarkup(restRaw))
			if len([]rune(restClean)) >= 1 && !isMainlyDigits(restClean) {
				pt.kind = KindFolioAndHead
				pt.folioNum = num
				pt.folioExact = exact
				pt.folioPattern = pat
				pt.folioSide = "prefix"
				pt.headText = restClean
				pt.origFolio = strings.TrimSpace(rawLine[:first.end])
				pt.origHead = restRaw
				return pt
			}
		}
		last := spans[len(spans)-1]
		if num, exact, pat, ok := parseFolioToken(stripRubyMarkup(last.text)); ok {
			headRaw := strings.TrimSpace(rawLine[:last.start])
			headClean := removeSpaces(stripRubyMarkup(headRaw))
			if len([]rune(headClean)) >= 1 && !isMainlyDigits(headClean) {
				pt.kind = KindFolioAndHead
				pt.folioNum = num
				pt.folioExact = exact
				pt.folioPattern = pat
				pt.folioSide = "suffix"
				pt.headText = headClean
				pt.origFolio = strings.TrimSpace(rawLine[last.start:])
				pt.origHead = headRaw
				return pt
			}
		}
	}

	pt.kind = KindHead
	pt.headText = cleanNoSpace
	pt.origHead = strings.TrimSpace(rawLine)
	return pt
}

func ensureHeadRunes(pt *parsedText) []rune {
	if pt.headRunes == nil && pt.headText != "" {
		pt.headRunes = []rune(normalizeASCII(removeSpaces(pt.headText)))
	}
	return pt.headRunes
}

func patternMatchesNum(pattern string, expected int) bool {
	if pattern == "" || expected < 0 {
		return false
	}
	patRunes := []rune(pattern)
	expStr := strconv.Itoa(expected)
	// Allow zero-padded forms like "017" matching 17.
	if len(expStr) < len(patRunes) {
		expStr = strings.Repeat("0", len(patRunes)-len(expStr)) + expStr
	}
	if len(expStr) != len(patRunes) {
		return false
	}
	for i, pr := range patRunes {
		if pr != '.' && pr != rune(expStr[i]) {
			return false
		}
	}
	return true
}

func levenshteinScratch(a, b []rune, prev, curr []int) (int, []int, []int) {
	la, lb := len(a), len(b)
	if la == 0 {
		return lb, prev, curr
	}
	if lb == 0 {
		return la, prev, curr
	}
	if cap(prev) < lb+1 {
		prev = make([]int, lb+1)
	} else {
		prev = prev[:lb+1]
	}
	if cap(curr) < lb+1 {
		curr = make([]int, lb+1)
	} else {
		curr = curr[:lb+1]
	}
	for j := 0; j <= lb; j++ {
		prev[j] = j
	}
	for i := 1; i <= la; i++ {
		curr[0] = i
		ai := a[i-1]
		for j := 1; j <= lb; j++ {
			cost := 0
			if ai != b[j-1] {
				cost = 1
			}
			m := prev[j] + 1
			if curr[j-1]+1 < m {
				m = curr[j-1] + 1
			}
			if prev[j-1]+cost < m {
				m = prev[j-1] + cost
			}
			curr[j] = m
		}
		prev, curr = curr, prev
	}
	return prev[lb], prev, curr
}

func normEditDistRunes(ra, rb []rune, prev, curr []int) (float64, []int, []int) {
	ml := max(len(ra), len(rb))
	if ml == 0 {
		return 0, prev, curr
	}
	if slices.Equal(ra, rb) {
		return 0, prev, curr
	}
	d, prev, curr := levenshteinScratch(ra, rb, prev, curr)
	return float64(d) / float64(ml), prev, curr
}

func medianFloat32(vals []float32) float32 {
	if len(vals) == 0 {
		return 0
	}
	cp := slices.Clone(vals)
	slices.Sort(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid]
	}
	return (cp[mid-1] + cp[mid]) / 2
}

func medianFloat64(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := slices.Clone(vals)
	slices.Sort(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid]
	}
	return (cp[mid-1] + cp[mid]) / 2
}

func buildLineMetas(pages []PageInput, widths, heights []float64) [][]*lineMeta {
	all := make([][]*lineMeta, len(pages))
	for pi, p := range pages {
		if p.Result == nil {
			continue
		}
		w, h := widths[pi], heights[pi]
		type blKey struct{ b, l int }
		boxSizes := make(map[blKey][]float32)
		for _, bx := range p.Result.Box {
			if bx.Ruby != 0 {
				continue
			}
			k := blKey{bx.BlockIdx, bx.LineIdx}
			boxSizes[k] = append(boxSizes[k], max(bx.W, bx.H))
		}
		metas := make([]*lineMeta, len(p.Result.Line))
		for li, ln := range p.Result.Line {
			k := blKey{ln.BlockIdx, ln.LineIdx}
			cs := medianFloat32(boxSizes[k])
			if cs == 0 {
				cs = min(ln.X2-ln.X1, ln.Y2-ln.Y1)
			}
			stripped := stripRubyMarkup(ln.Text)
			clean := strings.TrimSpace(stripped)
			nsRunes := 0
			for _, r := range clean {
				if !unicode.IsSpace(r) {
					nsRunes++
				}
			}
			m := &lineMeta{
				pageIdx:       pi,
				lineArrIdx:    li,
				blockIdx:      ln.BlockIdx,
				lineIdx:       ln.LineIdx,
				line:          ln,
				charSize:      cs,
				nonSpaceRunes: nsRunes,
				cleanText:     clean,
				x1:            float64(ln.X1) / w,
				y1:            float64(ln.Y1) / h,
				x2:            float64(ln.X2) / w,
				y2:            float64(ln.Y2) / h,
			}
			m.cx = (m.x1 + m.x2) / 2
			m.cy = (m.y1 + m.y2) / 2
			metas[li] = m
		}
		all[pi] = metas
	}
	return all
}

func checkMargin(m *lineMeta, margin MarginSpec) (string, bool) {
	if margin.Top > 0 && m.cy < margin.Top && m.y2 < margin.Top+0.08 {
		return "margin:top", true
	}
	if margin.Bottom > 0 && m.cy > 1.0-margin.Bottom && m.y1 > 1.0-margin.Bottom-0.08 {
		return "margin:bottom", true
	}
	if margin.Left > 0 && m.cx < margin.Left && m.x2 < margin.Left+0.08 {
		return "margin:left", true
	}
	if margin.Right > 0 && m.cx > 1.0-margin.Right && m.x1 > 1.0-margin.Right-0.08 {
		return "margin:right", true
	}
	return "", false
}

func buildSubPages(pageIdx int, w, h float64, metas []*lineMeta) []*subPage {
	var active []*lineMeta
	for _, m := range metas {
		if !m.excludedMargin {
			active = append(active, m)
		}
	}
	var subs []*subPage
	isSpread := false
	if w > h*1.15 {
		leftChars, rightChars := 0, 0
		for _, m := range active {
			if m.cx < 0.48 {
				leftChars += m.nonSpaceRunes
			} else if m.cx > 0.52 {
				rightChars += m.nonSpaceRunes
			}
		}
		if leftChars >= 30 && rightChars >= 30 {
			isSpread = true
		}
	}
	if isSpread {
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
		subs = append(subs, &subPage{
			pageIdx: pageIdx,
			subIdx:  0,
			x0:      0,
			x1:      1.0,
			lines:   active,
		})
	}

	for _, sp := range subs {
		totalChars := 0
		var maxSpan float64
		for _, m := range sp.lines {
			totalChars += m.nonSpaceRunes
			var span float64
			if m.line.Vertical != 0 {
				span = m.y2 - m.y1
			} else {
				span = (m.x2 - m.x1) / (sp.x1 - sp.x0)
			}
			if span > maxSpan {
				maxSpan = span
			}
		}
		if totalChars < 30 {
			sp.sparse = true
			continue
		}
		var bodyLines []*lineMeta
		for _, m := range sp.lines {
			var span float64
			if m.line.Vertical != 0 {
				span = m.y2 - m.y1
			} else {
				span = (m.x2 - m.x1) / (sp.x1 - sp.x0)
			}
			if (maxSpan > 0 && span >= maxSpan*0.3) || m.nonSpaceRunes >= 8 {
				bodyLines = append(bodyLines, m)
			}
		}
		if len(bodyLines) == 0 {
			bodyLines = sp.lines
		}
		subW := sp.x1 - sp.x0
		sp.bodyX1, sp.bodyY1 = 1.0, 1.0
		sp.bodyX2, sp.bodyY2 = 0.0, 0.0
		sizes := make([]float32, 0, len(bodyLines))
		for _, m := range bodyLines {
			rx1 := (m.x1 - sp.x0) / subW
			rx2 := (m.x2 - sp.x0) / subW
			if rx1 < sp.bodyX1 {
				sp.bodyX1 = rx1
			}
			if rx2 > sp.bodyX2 {
				sp.bodyX2 = rx2
			}
			if m.y1 < sp.bodyY1 {
				sp.bodyY1 = m.y1
			}
			if m.y2 > sp.bodyY2 {
				sp.bodyY2 = m.y2
			}
			if m.charSize > 0 {
				sizes = append(sizes, m.charSize)
			}
		}
		sp.bodyCharSize = medianFloat32(sizes)
	}
	return subs
}

func extractCandidates(allMetas [][]*lineMeta, subs []*subPage) []*candidate {
	var cands []*candidate
	for _, sp := range subs {
		if len(sp.lines) == 0 {
			continue
		}
		blockLines := make(map[int][]*lineMeta)
		for _, m := range sp.lines {
			blockLines[m.blockIdx] = append(blockLines[m.blockIdx], m)
		}
		isIsolatedOrEdge := func(m *lineMeta) bool {
			bl := blockLines[m.blockIdx]
			if len(bl) <= 2 {
				return true
			}
			pos := -1
			for i, bm := range bl {
				if bm == m {
					pos = i
					break
				}
			}
			if pos != 0 && pos != len(bl)-1 {
				return false
			}
			var gaps []float64
			for i := 0; i+1 < len(bl); i++ {
				if m.line.Vertical != 0 {
					gaps = append(gaps, math.Abs(bl[i+1].cx-bl[i].cx))
				} else {
					gaps = append(gaps, math.Abs(bl[i+1].cy-bl[i].cy))
				}
			}
			medGap := medianFloat64(gaps)
			if medGap <= 0 {
				return false
			}
			var adjGap float64
			if pos == 0 {
				if m.line.Vertical != 0 {
					adjGap = math.Abs(bl[1].cx - bl[0].cx)
				} else {
					adjGap = math.Abs(bl[1].cy - bl[0].cy)
				}
			} else {
				if m.line.Vertical != 0 {
					adjGap = math.Abs(bl[pos].cx - bl[pos-1].cx)
				} else {
					adjGap = math.Abs(bl[pos].cy - bl[pos-1].cy)
				}
			}
			return adjGap >= medGap*2.2
		}

		subW := sp.x1 - sp.x0
		perEdge := make(map[edgeKind][]*candidate)
		for _, m := range sp.lines {
			if m.nonSpaceRunes < 1 || m.nonSpaceRunes > 40 {
				continue
			}
			if sp.bodyCharSize > 0 && m.charSize > sp.bodyCharSize*1.4 {
				continue
			}
			if !isIsolatedOrEdge(m) {
				continue
			}
			rx1 := (m.x1 - sp.x0) / subW
			rx2 := (m.x2 - sp.x0) / subW
			rcx := (m.cx - sp.x0) / subW
			ry1, ry2, rcy := m.y1, m.y2, m.cy

			var edge edgeKind
			matched := false
			switch {
			case rcy < 0.18 && ry2 < 0.24 && (sp.sparse || rcy < sp.bodyY1+0.01 || ry2 <= sp.bodyY1+0.02):
				edge = edgeTop
				matched = true
			case rcy > 0.82 && ry1 > 0.76 && (sp.sparse || rcy > sp.bodyY2-0.01 || ry1 >= sp.bodyY2-0.02):
				edge = edgeBottom
				matched = true
			case rcx < 0.16 && rx2 < 0.22 && (sp.sparse || rcx < sp.bodyX1+0.01):
				edge = edgeLeft
				matched = true
			case rcx > 0.84 && rx1 > 0.78 && (sp.sparse || rcx > sp.bodyX2-0.01):
				edge = edgeRight
				matched = true
			}
			if !matched {
				continue
			}
			parsed := classifyText(m.line.Text)
			if parsed.kind == KindNone {
				continue
			}
			c := &candidate{
				meta:      m,
				sub:       sp,
				edge:      edge,
				parsed:    parsed,
				clusterID: -1,
			}
			perEdge[edge] = append(perEdge[edge], c)
		}

		// Filter crowded edges (table/TOC rows near margins).
		for edge, list := range perEdge {
			if len(list) >= 3 {
				// Sort outermost first.
				slices.SortFunc(list, func(a, b *candidate) int {
					var da, db float64
					switch edge {
					case edgeTop:
						da, db = a.meta.cy, b.meta.cy
					case edgeBottom:
						da, db = 1.0-a.meta.cy, 1.0-b.meta.cy
					case edgeLeft:
						da, db = (a.meta.cx-sp.x0)/subW, (b.meta.cx-sp.x0)/subW
					case edgeRight:
						da, db = 1.0-(a.meta.cx-sp.x0)/subW, 1.0-(b.meta.cx-sp.x0)/subW
					}
					switch {
					case da < db:
						return -1
					case da > db:
						return 1
					default:
						return 0
					}
				})
				if len(list) >= 4 {
					// If many items lie near this edge (e.g. a table/TOC column), drop the whole edge.
					continue
				}
				list = list[:2]
			}
			cands = append(cands, list...)
		}
	}
	_ = allMetas
	return cands
}

func computeSeqMatches(items []*candidate, isSpread bool) int {
	// Sort by page index, then subpage index.
	sorted := slices.Clone(items)
	slices.SortFunc(sorted, func(a, b *candidate) int {
		if a.meta.pageIdx != b.meta.pageIdx {
			return a.meta.pageIdx - b.meta.pageIdx
		}
		return a.sub.subIdx - b.sub.subIdx
	})
	matches := 0
	for i := 0; i < len(sorted); i++ {
		ai := sorted[i]
		if ai.parsed.kind != KindFolio && ai.parsed.kind != KindFolioAndHead {
			continue
		}
		for j := i + 1; j < len(sorted); j++ {
			aj := sorted[j]
			if aj.parsed.kind != KindFolio && aj.parsed.kind != KindFolioAndHead {
				continue
			}
			var expectedDiff int
			if ai.meta.pageIdx == aj.meta.pageIdx {
				if !isSpread || ai.sub.subIdx == aj.sub.subIdx {
					continue
				}
				expectedDiff = aj.sub.subIdx - ai.sub.subIdx
			} else {
				dp := aj.meta.pageIdx - ai.meta.pageIdx
				if dp > 10 {
					break
				}
				if isSpread {
					expectedDiff = dp*2 + (aj.sub.subIdx - ai.sub.subIdx)
				} else {
					expectedDiff = dp
				}
			}
			if expectedDiff <= 0 {
				continue
			}
			matched := false
			switch {
			case ai.parsed.folioExact && aj.parsed.folioExact:
				matched = (ai.parsed.folioNum + expectedDiff) == aj.parsed.folioNum
			case ai.parsed.folioExact && !aj.parsed.folioExact:
				matched = patternMatchesNum(aj.parsed.folioPattern, ai.parsed.folioNum+expectedDiff)
			case !ai.parsed.folioExact && aj.parsed.folioExact:
				matched = patternMatchesNum(ai.parsed.folioPattern, aj.parsed.folioNum-expectedDiff)
			}
			if matched {
				matches++
				break
			}
		}
	}
	return matches
}

func clusterCandidates(cands []*candidate, totalPages int, bodyPages []bool, minPages int) []*cluster {
	n := len(cands)
	if n == 0 {
		return nil
	}
	parent := make([]int, n)
	for i := range parent {
		parent[i] = i
	}
	var find func(int) int
	find = func(x int) int {
		for parent[x] != x {
			parent[x] = parent[parent[x]]
			x = parent[x]
		}
		return x
	}
	union := func(a, b int) {
		ra, rb := find(a), find(b)
		if ra != rb {
			parent[ra] = rb
		}
	}

	xOverlap := func(a, b *lineMeta) bool {
		return min(a.x2, b.x2)-max(a.x1, b.x1) > 0
	}
	yOverlap := func(a, b *lineMeta) bool {
		return min(a.y2, b.y2)-max(a.y1, b.y1) > 0
	}

	for i := 0; i < n; i++ {
		ci := cands[i]
		mi := ci.meta
		for j := i + 1; j < n; j++ {
			cj := cands[j]
			if ci.edge != cj.edge {
				continue
			}
			mj := cj.meta
			if ci.edge == edgeTop || ci.edge == edgeBottom {
				if math.Abs(mi.cy-mj.cy) <= 0.04 &&
					(xOverlap(mi, mj) ||
						math.Abs(mi.x1-mj.x1) <= 0.08 ||
						math.Abs(mi.x2-mj.x2) <= 0.08 ||
						math.Abs(mi.cx-mj.cx) <= 0.08) {
					union(i, j)
				}
			} else {
				if math.Abs(mi.cx-mj.cx) <= 0.04 &&
					(yOverlap(mi, mj) ||
						math.Abs(mi.y1-mj.y1) <= 0.08 ||
						math.Abs(mi.y2-mj.y2) <= 0.08 ||
						math.Abs(mi.cy-mj.cy) <= 0.08) {
					union(i, j)
				}
			}
		}
	}

	groups := make(map[int][]*candidate)
	for i, c := range cands {
		r := find(i)
		groups[r] = append(groups[r], c)
	}

	// Count body pages overall and by parity.
	bodyCount, bodyEven, bodyOdd := 0, 0, 0
	for pi := 0; pi < totalPages; pi++ {
		if bodyPages[pi] {
			bodyCount++
			if pi%2 == 0 {
				bodyEven++
			} else {
				bodyOdd++
			}
		}
	}

	var clusters []*cluster
	for _, grp := range groups {
		cl := &cluster{
			id:      len(clusters),
			edge:    grp[0].edge,
			cands:   grp,
			minX1:   1.0,
			minY1:   1.0,
			pageSet: make(map[int]bool),
			pairID:  -1,
		}
		var sumCX, sumCY float64
		var sumLen int
		folioCnt := 0
		spreadCnt := 0
		for _, c := range grp {
			c.clusterID = cl.id
			m := c.meta
			if m.x1 < cl.minX1 {
				cl.minX1 = m.x1
			}
			if m.x2 > cl.maxX2 {
				cl.maxX2 = m.x2
			}
			if m.y1 < cl.minY1 {
				cl.minY1 = m.y1
			}
			if m.y2 > cl.maxY2 {
				cl.maxY2 = m.y2
			}
			sumCX += m.cx
			sumCY += m.cy
			sumLen += c.parsed.cleanLen
			if !cl.pageSet[m.pageIdx] {
				cl.pageSet[m.pageIdx] = true
				if m.pageIdx%2 == 0 {
					cl.evenCount++
				} else {
					cl.oddCount++
				}
			}
			if c.parsed.kind == KindFolio || c.parsed.kind == KindFolioAndHead {
				folioCnt++
			}
			if c.sub.isSpread {
				spreadCnt++
			}
		}
		cl.meanCX = sumCX / float64(len(grp))
		cl.meanCY = sumCY / float64(len(grp))
		cl.avgLen = float64(sumLen) / float64(len(grp))
		cl.folioRatio = float64(folioCnt) / float64(len(grp))
		cl.seqMatches = computeSeqMatches(grp, spreadCnt*2 >= len(grp))

		// Compute headRepeatRatio within ±15 pages using page-sorted early exit & reusable scratch.
		slices.SortFunc(grp, func(a, b *candidate) int {
			return a.meta.pageIdx - b.meta.pageIdx
		})
		headCands := make([]*candidate, 0, len(grp))
		for _, c := range grp {
			if (c.parsed.kind == KindHead || c.parsed.kind == KindFolioAndHead) && c.parsed.headText != "" {
				ensureHeadRunes(&c.parsed)
				headCands = append(headCands, c)
			}
		}
		headTotal, headMatched := len(headCands), 0
		var levPrev, levCurr []int
		for i, ci := range headCands {
			pi := ci.meta.pageIdx
			ri := ci.parsed.headRunes
			matched := false
			// Scan forward within +15 pages.
			for j := i + 1; j < len(headCands); j++ {
				cj := headCands[j]
				if cj.meta.pageIdx-pi > 15 {
					break
				}
				var dist float64
				dist, levPrev, levCurr = normEditDistRunes(ri, cj.parsed.headRunes, levPrev, levCurr)
				if dist <= 0.35 {
					matched = true
					break
				}
			}
			// Scan backward within -15 pages if not matched yet.
			if !matched {
				for j := i - 1; j >= 0; j-- {
					cj := headCands[j]
					if pi-cj.meta.pageIdx > 15 {
						break
					}
					var dist float64
					dist, levPrev, levCurr = normEditDistRunes(ri, cj.parsed.headRunes, levPrev, levCurr)
					if dist <= 0.35 {
						matched = true
						break
					}
				}
			}
			if matched {
				headMatched++
			}
		}
		if headTotal > 0 {
			cl.headRepeatRatio = float64(headMatched) / float64(headTotal)
		}
		clusters = append(clusters, cl)
	}

	// Deterministic ordering.
	slices.SortFunc(clusters, func(a, b *cluster) int {
		if a.edge != b.edge {
			return int(a.edge - b.edge)
		}
		if a.minY1 < b.minY1 {
			return -1
		}
		if a.minY1 > b.minY1 {
			return 1
		}
		if a.minX1 < b.minX1 {
			return -1
		}
		if a.minX1 > b.minX1 {
			return 1
		}
		return a.id - b.id
	})
	for i, cl := range clusters {
		cl.id = i
		for _, c := range cl.cands {
			c.clusterID = i
		}
	}

	// Mirror-pair detection for recto/verso alternating margins.
	pairSeq := make([]int, len(clusters))
	pairPages := make([]int, len(clusters))
	for i, cl := range clusters {
		pairSeq[i] = cl.seqMatches
		pairPages[i] = len(cl.pageSet)
	}
	for i := 0; i < len(clusters); i++ {
		a := clusters[i]
		if a.pairID >= 0 {
			continue
		}
		bestJ := -1
		bestScore := math.MaxFloat64
		for j := i + 1; j < len(clusters); j++ {
			b := clusters[j]
			if b.pairID >= 0 {
				continue
			}
			symmetric := false
			switch {
			case (a.edge == edgeTop && b.edge == edgeTop) || (a.edge == edgeBottom && b.edge == edgeBottom):
				if math.Abs(a.meanCY-b.meanCY) <= 0.035 && math.Abs((a.meanCX+b.meanCX)-1.0) <= 0.12 {
					symmetric = true
				}
			case (a.edge == edgeLeft && b.edge == edgeRight) || (a.edge == edgeRight && b.edge == edgeLeft):
				if math.Abs(a.meanCY-b.meanCY) <= 0.06 && math.Abs((a.meanCX+b.meanCX)-1.0) <= 0.12 {
					symmetric = true
				}
			}
			if !symmetric {
				continue
			}
			overlap := 0
			for p := range a.pageSet {
				if b.pageSet[p] {
					overlap++
				}
			}
			minSz := min(len(a.pageSet), len(b.pageSet))
			if minSz > 0 && float64(overlap)/float64(minSz) > 0.25 {
				continue
			}
			score := math.Abs((a.meanCX + b.meanCX) - 1.0)
			if score < bestScore {
				bestScore = score
				bestJ = j
			}
		}
		if bestJ >= 0 {
			b := clusters[bestJ]
			a.pairID = b.id
			b.pairID = a.id
			combined := make([]*candidate, 0, len(a.cands)+len(b.cands))
			combined = append(combined, a.cands...)
			combined = append(combined, b.cands...)
			spreadCnt := 0
			for _, c := range combined {
				if c.sub.isSpread {
					spreadCnt++
				}
			}
			sq := computeSeqMatches(combined, spreadCnt*2 >= len(combined))
			pairSeq[i] = max(pairSeq[i], sq)
			pairSeq[bestJ] = max(pairSeq[bestJ], sq)
			unionSet := make(map[int]bool)
			for p := range a.pageSet {
				unionSet[p] = true
			}
			for p := range b.pageSet {
				unionSet[p] = true
			}
			pairPages[i] = len(unionSet)
			pairPages[bestJ] = len(unionSet)
		}
	}

	// Accept zones.
	minP := minPages
	if minP <= 0 {
		minP = 3
	}
	for i, cl := range clusters {
		count := len(cl.pageSet)
		refPages := bodyCount
		if count > 0 {
			if float64(cl.evenCount)/float64(count) >= 0.8 && bodyEven > 0 {
				refPages = bodyEven
			} else if float64(cl.oddCount)/float64(count) >= 0.8 && bodyOdd > 0 {
				refPages = bodyOdd
			}
		}
		if refPages <= 0 {
			refPages = 1
		}
		ratio := float64(count) / float64(refPages)
		posName := zonePosName(cl.edge, cl.meanCX, cl.meanCY)

		switch {
		case pairSeq[i] >= 2 && cl.folioRatio >= 0.5:
			cl.accepted = true
			cl.reason = fmt.Sprintf("zone:%s(seq)", posName)
		case count >= minP && ratio >= 0.25 && cl.folioRatio >= 0.6:
			cl.accepted = true
			cl.reason = fmt.Sprintf("zone:%s(folio)", posName)
		case count >= minP && ratio >= 0.25 && cl.headRepeatRatio >= 0.5:
			cl.accepted = true
			cl.reason = fmt.Sprintf("zone:%s(repeat)", posName)
		case count >= max(minP, 5) && ratio >= 0.65 && cl.avgLen <= 20 && (cl.folioRatio+cl.headRepeatRatio) >= 0.3:
			cl.accepted = true
			cl.reason = fmt.Sprintf("zone:%s(freq)", posName)
		}
	}

	// Propagate acceptance across mirror pairs only if the partner has folio/head content too.
	for i, cl := range clusters {
		if cl.accepted || cl.pairID < 0 {
			continue
		}
		partner := clusters[cl.pairID]
		if partner.accepted && (cl.folioRatio >= 0.5 || cl.headRepeatRatio >= 0.5) && pairSeq[i] >= 2 {
			cl.accepted = true
			cl.reason = fmt.Sprintf("zone:%s(pair-seq)", zonePosName(cl.edge, cl.meanCX, cl.meanCY))
		}
	}

	return clusters
}

func zonePosName(edge edgeKind, cx, cy float64) string {
	switch edge {
	case edgeTop:
		switch {
		case cx < 0.33:
			return "top-left"
		case cx > 0.67:
			return "top-right"
		default:
			return "top-center"
		}
	case edgeBottom:
		switch {
		case cx < 0.33:
			return "bottom-left"
		case cx > 0.67:
			return "bottom-right"
		default:
			return "bottom-center"
		}
	case edgeLeft:
		return "left"
	case edgeRight:
		return "right"
	default:
		return edge.String()
	}
}

func buildRemovalForCandidate(c *candidate, mode Mode, reason string) (Removal, bool) {
	m := c.meta
	pt := c.parsed
	rem := Removal{
		PageIndex:    m.pageIdx,
		BlockIdx:     m.blockIdx,
		LineIdx:      m.lineIdx,
		Reason:       reason,
		OriginalText: m.line.Text,
		X1:           m.line.X1,
		Y1:           m.line.Y1,
		X2:           m.line.X2,
		Y2:           m.line.Y2,
	}

	switch mode {
	case ModeBoth:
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
		rem.RemovedText = m.line.Text
		return rem, true

	case ModeFolio:
		switch pt.kind {
		case KindFolio:
			rem.Label = "folio"
			rem.RemovedText = m.line.Text
			return rem, true
		case KindFolioAndHead:
			rem.Label = "folio"
			rem.PartialSide = pt.folioSide
			rem.RemovedText = pt.origFolio
			rem.KeptText = pt.origHead
			rem.RemovedNonSpaceRunes = countRawNonSpaceRunes(pt.origFolio)
			if rem.RemovedNonSpaceRunes <= 0 {
				return Removal{}, false
			}
			return rem, true
		default:
			return Removal{}, false
		}

	case ModeHead:
		switch pt.kind {
		case KindHead:
			rem.Label = "head"
			rem.RemovedText = m.line.Text
			return rem, true
		case KindFolioAndHead:
			rem.Label = "head"
			if pt.folioSide == "prefix" {
				rem.PartialSide = "suffix"
			} else {
				rem.PartialSide = "prefix"
			}
			rem.RemovedText = pt.origHead
			rem.KeptText = pt.origFolio
			rem.RemovedNonSpaceRunes = countRawNonSpaceRunes(pt.origHead)
			if rem.RemovedNonSpaceRunes <= 0 {
				return Removal{}, false
			}
			return rem, true
		default:
			return Removal{}, false
		}

	default:
		return Removal{}, false
	}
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

	type lineKey struct {
		pageIdx  int
		blockIdx int
		lineIdx  int
	}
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

	// 1. Forced margin exclusion.
	if !opts.Margin.IsZero() {
		for pi, metas := range allMetas {
			for _, m := range metas {
				if reason, ok := checkMargin(m, opts.Margin); ok {
					m.excludedMargin = true
					addRemoval(Removal{
						PageIndex:    pi,
						BlockIdx:     m.blockIdx,
						LineIdx:      m.lineIdx,
						Label:        "margin",
						Reason:       reason,
						OriginalText: m.line.Text,
						RemovedText:  m.line.Text,
						X1:           m.line.X1,
						Y1:           m.line.Y1,
						X2:           m.line.X2,
						Y2:           m.line.Y2,
					})
				}
			}
		}
	}
	if opts.Mode == ModeMargin {
		return removals
	}

	// 2. Build subpages (single or spread) and determine body pages.
	var allSubs []*subPage
	bodyPages := make([]bool, n)
	bodyPageCount := 0
	for pi := range pages {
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

	cands := extractCandidates(allMetas, allSubs)
	if len(cands) == 0 {
		return removals
	}

	// 3. Fallback for 1..2 body pages: only remove exact high-confidence folios.
	if bodyPageCount < 3 {
		for _, c := range cands {
			m := c.meta
			if c.parsed.kind != KindFolio && c.parsed.kind != KindFolioAndHead {
				continue
			}
			if !c.parsed.folioExact {
				continue
			}
			if c.sub.bodyCharSize > 0 && m.charSize > c.sub.bodyCharSize*1.15 {
				continue
			}
			// Must be strictly in outer band.
			strict := (c.edge == edgeTop && m.cy < 0.12) ||
				(c.edge == edgeBottom && m.cy > 0.88) ||
				(c.edge == edgeLeft && m.cx < 0.10) ||
				(c.edge == edgeRight && m.cx > 0.90)
			if !strict {
				continue
			}
			// Ensure single-line block.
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
			if rem, ok := buildRemovalForCandidate(c, opts.Mode, reason); ok {
				addRemoval(rem)
			}
		}
		return removals
	}

	// 4. Multi-page clustering, mirror pairing, and zone acceptance.
	clusters := clusterCandidates(cands, n, bodyPages, opts.MinPages)
	type acceptedZone struct {
		edge                   edgeKind
		x1, y1, x2, y2         float64
		reason                 string
	}
	var zones []acceptedZone
	for _, cl := range clusters {
		if !cl.accepted {
			continue
		}
		const pad = 0.025
		zones = append(zones, acceptedZone{
			edge:   cl.edge,
			x1:     cl.minX1 - pad,
			y1:     cl.minY1 - pad,
			x2:     cl.maxX2 + pad,
			y2:     cl.maxY2 + pad,
			reason: cl.reason,
		})
	}

	for _, c := range cands {
		m := c.meta
		for _, z := range zones {
			if c.edge != z.edge {
				continue
			}
			if m.cx >= z.x1 && m.cx <= z.x2 && m.cy >= z.y1 && m.cy <= z.y2 {
				if rem, ok := buildRemovalForCandidate(c, opts.Mode, z.reason); ok {
					addRemoval(rem)
				}
				break
			}
		}
	}

	return removals
}
