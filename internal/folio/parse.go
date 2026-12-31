package folio

import (
	"slices"
	"strconv"
	"strings"
	"unicode"
)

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
	switch {
	case strings.HasPrefix(lower, "p.") && len(t) > 2:
		t = strings.TrimSpace(t[2:])
	case strings.HasPrefix(lower, "pp.") && len(t) > 3:
		t = strings.TrimSpace(t[3:])
	case len(t) >= 2 && (t[0] == 'p' || t[0] == 'P') && t[1] >= '0' && t[1] <= '9':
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
	total, cur := 0, 0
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
	total, prev := 0, 0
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
	return total, true
}

func parseSlashFolio(t string) (int, string, bool) {
	a, b, hasSlash := strings.Cut(t, "/")
	if !hasSlash || len(a) > 4 || len(b) > 4 {
		return 0, "", false
	}
	an, err1 := strconv.Atoi(a)
	bn, err2 := strconv.Atoi(b)
	if err1 != nil || err2 != nil || an < 0 || bn <= 0 {
		return 0, "", false
	}
	return an, a, true
}

func parseCorruptedDigits(runes []rune) (string, bool) {
	if len(runes) < 2 || len(runes) > 5 {
		return "", false
	}
	digitCnt, confCnt := 0, 0
	var pat strings.Builder
	for _, r := range runes {
		switch {
		case isASCIIDigit(r):
			digitCnt++
			pat.WriteRune(r)
		case isConfusableDigitChar(r):
			confCnt++
			pat.WriteByte('.')
		default:
			return "", false
		}
	}
	if digitCnt < 1 || confCnt < 1 || confCnt*2 > len(runes) {
		return "", false
	}
	return pat.String(), true
}

func parseFolioToken(raw string) (num int, exact bool, pattern string, ok bool) {
	t := trimFolioDecor(raw)
	if t == "" {
		return 0, false, "", false
	}
	if an, pat, matched := parseSlashFolio(t); matched {
		return an, true, pat, true
	}
	runes := []rune(t)
	allDigits := len(runes) >= 1 && len(runes) <= 5
	for _, r := range runes {
		if !isASCIIDigit(r) {
			allDigits = false
			break
		}
	}
	if allDigits {
		if v, err := strconv.Atoi(t); err == nil {
			return v, true, t, true
		}
	}
	if v, ok := parseKanjiNumber(t); ok {
		return v, true, "", true
	}
	if len(runes) >= 1 && len(runes) <= 8 {
		if v, ok := parseRomanNumber(t); ok {
			return v, true, "", true
		}
	}
	if pat, ok := parseCorruptedDigits(runes); ok {
		return -1, false, pat, true
	}
	return 0, false, "", false
}

func isMainlyDigits(s string) bool {
	ns := removeSpaces(normalizeASCII(s))
	if ns == "" {
		return false
	}
	digits, total := 0, 0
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
	start int
	end   int
}

func splitWhitespaceSpans(s string) []textSpan {
	var spans []textSpan
	inWord, start := false, 0
	for i, r := range s {
		if unicode.IsSpace(r) {
			if inWord {
				spans = append(spans, textSpan{text: s[start:i], start: start, end: i})
				inWord = false
			}
		} else if !inWord {
			start, inWord = i, true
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
	if num, exact, pat, ok := parseFolioToken(cleanNoSpace); ok {
		pt.kind, pt.folioNum, pt.folioExact, pt.folioPattern = KindFolio, num, exact, pat
		pt.origFolio = strings.TrimSpace(rawLine)
		return pt
	}
	spans := splitWhitespaceSpans(rawLine)
	if len(spans) >= 2 {
		if cp, ok := tryCompoundFolio(rawLine, spans[0], rawLine[spans[0].end:], "prefix"); ok {
			cp.cleanLen = pt.cleanLen
			return cp
		}
		last := spans[len(spans)-1]
		if cp, ok := tryCompoundFolio(rawLine, last, rawLine[:last.start], "suffix"); ok {
			cp.cleanLen = pt.cleanLen
			return cp
		}
	}
	pt.kind = KindHead
	pt.headText = cleanNoSpace
	pt.origHead = strings.TrimSpace(rawLine)
	return pt
}

func tryCompoundFolio(rawLine string, folioSpan textSpan, restRaw, side string) (parsedText, bool) {
	num, exact, pat, ok := parseFolioToken(stripRubyMarkup(folioSpan.text))
	if !ok {
		return parsedText{}, false
	}
	headRaw := strings.TrimSpace(restRaw)
	headClean := removeSpaces(stripRubyMarkup(headRaw))
	if len([]rune(headClean)) < 1 || isMainlyDigits(headClean) {
		return parsedText{}, false
	}
	var origFolio string
	if side == "prefix" {
		origFolio = strings.TrimSpace(rawLine[:folioSpan.end])
	} else {
		origFolio = strings.TrimSpace(rawLine[folioSpan.start:])
	}
	return parsedText{
		kind:         KindFolioAndHead,
		folioNum:     num,
		folioExact:   exact,
		folioPattern: pat,
		folioSide:    side,
		headText:     headClean,
		origFolio:    origFolio,
		origHead:     headRaw,
	}, true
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
			m := min(curr[j-1]+1, prev[j]+1)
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
	if ml == 0 || slices.Equal(ra, rb) {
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
