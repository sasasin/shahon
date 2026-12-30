package folio

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
	"unicode"

	"github.com/sasasin/ftcn-ocr/internal/ocr"
)

func makeBoxesForLine(blockIdx, lineIdx int, text string, x1, y1, x2, y2 float32, vert int) []ocr.BoxInfo {
	var runes []rune
	for _, r := range text {
		if !unicode.IsSpace(r) {
			runes = append(runes, r)
		}
	}
	if len(runes) == 0 {
		return nil
	}
	boxes := make([]ocr.BoxInfo, len(runes))
	for i, r := range runes {
		var cx, cy, w, h float32
		if vert != 0 {
			h = (y2 - y1) / float32(len(runes))
			w = x2 - x1
			cx = (x1 + x2) / 2
			cy = y1 + h*(float32(i)+0.5)
		} else {
			w = (x2 - x1) / float32(len(runes))
			h = y2 - y1
			cx = x1 + w*(float32(i)+0.5)
			cy = (y1 + y2) / 2
		}
		boxes[i] = ocr.BoxInfo{
			BlockIdx: blockIdx,
			LineIdx:  lineIdx,
			SubIdx:   i,
			Text:     string(r),
			Vertical: vert,
			CX:       cx,
			CY:       cy,
			W:        w,
			H:        h,
		}
	}
	return boxes
}

func addLine(res *ocr.Result, blockIdx, lineIdx int, text string, x1, y1, x2, y2 float32, vert int) {
	ln := ocr.LineInfo{
		BlockIdx: blockIdx,
		LineIdx:  lineIdx,
		Text:     text,
		Vertical: vert,
		X1:       x1,
		Y1:       y1,
		X2:       x2,
		Y2:       y2,
	}
	res.Line = append(res.Line, ln)
	res.Box = append(res.Box, makeBoxesForLine(blockIdx, lineIdx, text, x1, y1, x2, y2, vert)...)
}

func finalizeBlocks(res *ocr.Result) {
	byBlock := make(map[int][]ocr.LineInfo)
	var order []int
	for _, ln := range res.Line {
		if _, ok := byBlock[ln.BlockIdx]; !ok {
			order = append(order, ln.BlockIdx)
		}
		byBlock[ln.BlockIdx] = append(byBlock[ln.BlockIdx], ln)
	}
	res.Block = nil
	var parts []string
	for _, bid := range order {
		ls := byBlock[bid]
		x1, y1, x2, y2 := ls[0].X1, ls[0].Y1, ls[0].X2, ls[0].Y2
		var sb strings.Builder
		for _, ln := range ls {
			sb.WriteString(ln.Text)
			sb.WriteByte('\n')
			x1 = min(x1, ln.X1)
			y1 = min(y1, ln.Y1)
			x2 = max(x2, ln.X2)
			y2 = max(y2, ln.Y2)
		}
		res.Block = append(res.Block, ocr.BlockInfo{
			BlockIdx: bid,
			Text:     sb.String(),
			Vertical: ls[0].Vertical,
			X1:       x1,
			Y1:       y1,
			X2:       x2,
			Y2:       y2,
		})
		parts = append(parts, strings.TrimRight(sb.String(), "\n"))
	}
	res.Text = strings.Join(parts, "\n\n")
}

func makeVerticalBodyPage(idx int, name string, folioLine string, folioLeft bool) PageInput {
	const w, h = 1160.0, 1760.0
	res := &ocr.Result{ImageWidth: w, ImageHeight: h}
	for l := 0; l < 6; l++ {
		x2 := float32(1050 - l*140)
		x1 := x2 - 36
		addLine(res, 0, l, fmt.Sprintf("本文の文章が続きます。ページ%dの%d行目です。", idx+1, l+1), x1, 180, x2, 1480, 1)
	}
	if folioLine != "" {
		if folioLeft {
			addLine(res, 1, 0, folioLine, 90, 1610, 260, 1645, 0)
		} else {
			addLine(res, 1, 0, folioLine, 940, 1610, 1060, 1645, 0)
		}
	}
	finalizeBlocks(res)
	return PageInput{Index: idx, Name: name, Width: w, Height: h, Result: res}
}

func makeTOCPage(idx int, name string) PageInput {
	const w, h = 1160.0, 1760.0
	res := &ocr.Result{ImageWidth: w, ImageHeight: h}
	for l := 0; l < 12; l++ {
		y1 := float32(180 + l*110)
		addLine(res, 0, l, fmt.Sprintf("%d 項目についての見出し", l+1), 150, y1, 880, y1+32, 0)
		addLine(res, 1, l, fmt.Sprintf("%d", 10+l*7), 930, y1, 1010, y1+32, 0)
	}
	finalizeBlocks(res)
	return PageInput{Index: idx, Name: name, Width: w, Height: h, Result: res}
}

func TestParseMarginSpec(t *testing.T) {
	m, err := ParseMarginSpec("top=6,bottom=8")
	if err != nil || m.Top != 0.06 || m.Bottom != 0.08 || m.Left != 0 || m.Right != 0 {
		t.Fatalf("keyword form: got %+v err=%v", m, err)
	}
	m, err = ParseMarginSpec("TOP=5%,right=2%,BOTTOM=10%,left=3%")
	if err != nil || m.Top != 0.05 || m.Right != 0.02 || m.Bottom != 0.10 || m.Left != 0.03 {
		t.Fatalf("percent keyword form: got %+v err=%v", m, err)
	}
	m, err = ParseMarginSpec("6")
	if err != nil || m.Top != 0.06 || m.Right != 0.06 || m.Bottom != 0.06 || m.Left != 0.06 {
		t.Fatalf("1-value form: got %+v err=%v", m, err)
	}
	m, err = ParseMarginSpec("6,4")
	if err != nil || m.Top != 0.06 || m.Right != 0.04 || m.Bottom != 0.06 || m.Left != 0.04 {
		t.Fatalf("2-value form: got %+v err=%v", m, err)
	}
	m, err = ParseMarginSpec("6,1,8,2")
	if err != nil || m.Top != 0.06 || m.Right != 0.01 || m.Bottom != 0.08 || m.Left != 0.02 {
		t.Fatalf("4-value form: got %+v err=%v", m, err)
	}
	for _, bad := range []string{"60", "-1", "foo=5", "1,2,3", "top=abc"} {
		if _, err := ParseMarginSpec(bad); err == nil {
			t.Fatalf("expected error for %q", bad)
		}
	}
}

func TestVerticalBookWithTOCAndModes(t *testing.T) {
	var pages []PageInput
	for i := 0; i < 3; i++ {
		pages = append(pages, makeTOCPage(i, fmt.Sprintf("toc-%03d.jpg", i)))
	}
	for i := 0; i < 12; i++ {
		num := 17 + i
		folioText := fmt.Sprintf("%03d", num)
		left := i%2 == 0
		if left {
			if num == 17 {
				folioText = "0r7 献 辞"
			} else {
				folioText = fmt.Sprintf("%03d 献 辞", num)
			}
		}
		pages = append(pages, makeVerticalBodyPage(3+i, fmt.Sprintf("body-%03d.jpg", num), folioText, left))
	}

	// ModeBoth
	outBoth, repBoth := ProcessPages(pages, Options{Mode: ModeBoth, JSONMode: JSONRemove})
	for i := 0; i < 3; i++ {
		if len(repBoth[i].Removals) != 0 {
			t.Fatalf("TOC page %d had unexpected removals: %+v", i, repBoth[i].Removals)
		}
	}
	for i := 3; i < len(pages); i++ {
		if len(repBoth[i].Removals) != 1 {
			t.Fatalf("body page %d (%s) removals got %d, want 1: %+v", i, pages[i].Name, len(repBoth[i].Removals), repBoth[i].Removals)
		}
		if strings.Contains(outBoth[i].Text, "献 辞") || strings.Contains(outBoth[i].Text, "0r7") {
			t.Fatalf("body page %d still contains folio/head: %q", i, outBoth[i].Text)
		}
		if len(outBoth[i].Block) != 1 {
			t.Fatalf("body page %d block count got %d, want 1", i, len(outBoth[i].Block))
		}
	}

	// ModeFolio: 017/0r7 removed, 献 辞 kept; 018 removed.
	outFolio, repFolio := ProcessPages(pages, Options{Mode: ModeFolio, JSONMode: JSONRemove})
	p17 := outFolio[3]
	if !strings.Contains(p17.Text, "献 辞") || strings.Contains(p17.Text, "0r7") {
		t.Fatalf("ModeFolio p17 text=%q, want 献 辞 without 0r7", p17.Text)
	}
	if len(repFolio[3].Removals) != 1 || repFolio[3].Removals[0].KeptText != "献 辞" {
		t.Fatalf("ModeFolio p17 removal=%+v", repFolio[3].Removals)
	}
	// Verify 3 boxes ("0", "r", "7") were removed from block 1 line 0.
	b1Boxes := 0
	for _, bx := range p17.Box {
		if bx.BlockIdx == 1 && bx.LineIdx == 0 {
			b1Boxes++
		}
	}
	if b1Boxes != 2 { // "献", "辞"
		t.Fatalf("ModeFolio p17 block1 remaining boxes=%d, want 2", b1Boxes)
	}
	if len(outFolio[4].Block) != 1 { // 018 removed completely
		t.Fatalf("ModeFolio p18 block count got %d, want 1", len(outFolio[4].Block))
	}

	// ModeHead: 献 辞 removed, 0r7/017/018 kept.
	outHead, _ := ProcessPages(pages, Options{Mode: ModeHead, JSONMode: JSONRemove})
	if strings.Contains(outHead[3].Text, "献 辞") || !strings.Contains(outHead[3].Text, "0r7") {
		t.Fatalf("ModeHead p17 text=%q, want 0r7 without 献 辞", outHead[3].Text)
	}
	if !strings.Contains(outHead[4].Text, "018") {
		t.Fatalf("ModeHead p18 text=%q, want 018 kept", outHead[4].Text)
	}

	// JSONMark + omitempty round-trip.
	outMark, _ := ProcessPages(pages, Options{Mode: ModeFolio, JSONMode: JSONMark})
	rawMark, err := json.Marshal(outMark[3])
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(rawMark), `"folio":"folio"`) {
		t.Fatalf("JSONMark missing folio tag: %s", rawMark)
	}
	// Untouched TOC page should omit folio field completely.
	rawTOC, err := json.Marshal(outMark[0])
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(rawTOC), `"folio"`) {
		t.Fatalf("untouched page should omit folio field: %s", rawTOC)
	}

	// JSONKeep keeps original JSON elements, reports clean text.
	outKeep, repKeep := ProcessPages(pages, Options{Mode: ModeBoth, JSONMode: JSONKeep})
	if len(outKeep[3].Block) != 2 {
		t.Fatalf("JSONKeep should keep original blocks, got %d", len(outKeep[3].Block))
	}
	if strings.Contains(repKeep[3].CleanText, "0r7") {
		t.Fatalf("JSONKeep CleanText should strip folio: %q", repKeep[3].CleanText)
	}
}

func TestTwentyPageLeadingFrontMatterMirrorPair(t *testing.T) {
	var pages []PageInput
	for i := 0; i < 17; i++ {
		if i < 3 {
			pages = append(pages, makeVerticalBodyPage(i, fmt.Sprintf("front-%03d.jpg", i), "", false))
			// Make them sparse front matter.
			pages[i].Result.Line = pages[i].Result.Line[:1]
			pages[i].Result.Line[0].Text = "扉"
			pages[i].Result.Box = makeBoxesForLine(0, 0, "扉", 500, 700, 560, 760, 1)
			finalizeBlocks(pages[i].Result)
		} else {
			pages = append(pages, makeTOCPage(i, fmt.Sprintf("toc-%03d.jpg", i)))
		}
	}
	pages = append(pages, makeVerticalBodyPage(17, "body-017.jpg", "0r7 献 辞", true))
	pages = append(pages, makeVerticalBodyPage(18, "body-018.jpg", "018", false))
	pages = append(pages, makeVerticalBodyPage(19, "body-019.jpg", "019 献 辞", true))

	out, rep := ProcessPages(pages, Options{Mode: ModeBoth, JSONMode: JSONRemove})
	for i := 17; i <= 19; i++ {
		if len(rep[i].Removals) != 1 {
			t.Fatalf("page %d (%s) expected 1 removal, got %+v", i, pages[i].Name, rep[i].Removals)
		}
		if len(out[i].Block) != 1 {
			t.Fatalf("page %d expected 1 remaining block, got %d", i, len(out[i].Block))
		}
	}
}

func TestHorizontalHeadersAndFootersChangingChapter(t *testing.T) {
	const w, h = 1200.0, 1700.0
	var pages []PageInput
	for i := 0; i < 10; i++ {
		res := &ocr.Result{ImageWidth: w, ImageHeight: h}
		head := "第一章 はじめに"
		if i >= 5 {
			head = "第二章 本論の展開"
		}
		addLine(res, 0, 0, head, 120, 70, 420, 102, 0)
		for l := 0; l < 8; l++ {
			y1 := float32(220 + l*140)
			addLine(res, 1, l, fmt.Sprintf("これは横書き本文の%dページ目の%d行目のテキストです。", i+1, l+1), 120, y1, 1080, y1+34, 0)
		}
		addLine(res, 2, 0, fmt.Sprintf("- %d -", i+1), 540, 1580, 660, 1612, 0)
		finalizeBlocks(res)
		pages = append(pages, PageInput{Index: i, Name: fmt.Sprintf("h-%03d.jpg", i), Width: w, Height: h, Result: res})
	}
	out, rep := ProcessPages(pages, Options{Mode: ModeBoth, JSONMode: JSONRemove})
	for i := range pages {
		if len(rep[i].Removals) != 2 {
			t.Fatalf("page %d removals got %d, want 2: %+v", i, len(rep[i].Removals), rep[i].Removals)
		}
		if len(out[i].Block) != 1 || out[i].Block[0].BlockIdx != 1 {
			t.Fatalf("page %d remaining blocks=%+v", i, out[i].Block)
		}
	}
}

func TestSpreadScanRemoval(t *testing.T) {
	const w, h = 2400.0, 1700.0
	var pages []PageInput
	for i := 0; i < 6; i++ {
		res := &ocr.Result{ImageWidth: w, ImageHeight: h}
		leftNum := 10 + i*2
		rightNum := leftNum + 1
		// Left half body (vertical)
		for l := 0; l < 4; l++ {
			x2 := float32(1050 - l*220)
			addLine(res, 0, l, "左ページの本文がここに縦書きで並びます。", x2-36, 180, x2, 1450, 1)
		}
		addLine(res, 1, 0, fmt.Sprintf("%d 序章", leftNum), 100, 1560, 260, 1595, 0)
		// Right half body (vertical)
		for l := 0; l < 4; l++ {
			x2 := float32(2250 - l*220)
			addLine(res, 2, l, "右ページの本文がここに縦書きで並びます。", x2-36, 180, x2, 1450, 1)
		}
		addLine(res, 3, 0, fmt.Sprintf("%d", rightNum), 2200, 1560, 2280, 1595, 0)
		finalizeBlocks(res)
		pages = append(pages, PageInput{Index: i, Name: fmt.Sprintf("spread-%02d.jpg", i), Width: w, Height: h, Result: res})
	}
	out, rep := ProcessPages(pages, Options{Mode: ModeBoth, JSONMode: JSONRemove})
	for i := range pages {
		if len(rep[i].Removals) != 2 {
			t.Fatalf("spread %d removals got %d, want 2: %+v", i, len(rep[i].Removals), rep[i].Removals)
		}
		if len(out[i].Block) != 2 {
			t.Fatalf("spread %d remaining blocks got %d, want 2", i, len(out[i].Block))
		}
	}
}

func TestForcedMarginMode(t *testing.T) {
	const w, h = 1000.0, 1000.0
	res := &ocr.Result{ImageWidth: w, ImageHeight: h}
	// Short header inside top 6% -> removed
	addLine(res, 0, 0, "柱テキスト", 100, 20, 300, 50, 0)
	// Long vertical body line starting near top (y1=30..900) -> kept
	addLine(res, 1, 0, "長い縦書き本文の行は上端近くまで伸びているため保護されます。", 800, 30, 840, 900, 1)
	// Short footer inside bottom 8% -> removed
	addLine(res, 2, 0, "42", 480, 940, 520, 975, 0)
	finalizeBlocks(res)

	margin, err := ParseMarginSpec("top=6,bottom=8")
	if err != nil {
		t.Fatal(err)
	}
	out, rep := ProcessPages([]PageInput{{Index: 0, Name: "p1.jpg", Width: w, Height: h, Result: res}}, Options{
		Mode:     ModeMargin,
		Margin:   margin,
		JSONMode: JSONRemove,
	})
	if len(rep[0].Removals) != 2 {
		t.Fatalf("margin removals got %d, want 2: %+v", len(rep[0].Removals), rep[0].Removals)
	}
	if len(out[0].Block) != 1 || out[0].Block[0].BlockIdx != 1 {
		t.Fatalf("margin remaining blocks=%+v", out[0].Block)
	}
}

func BenchmarkProcessPages(b *testing.B) {
	var pages []PageInput
	for i := 0; i < 100; i++ {
		num := 1 + i
		folioText := fmt.Sprintf("%03d", num)
		left := i%2 == 0
		if left {
			folioText = fmt.Sprintf("%03d 第一章 はじめに", num)
		}
		pages = append(pages, makeVerticalBodyPage(i, fmt.Sprintf("p-%03d.jpg", num), folioText, left))
	}
	opts := Options{Mode: ModeBoth, JSONMode: JSONRemove}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = ProcessPages(pages, opts)
	}
}

func BenchmarkWriteJSON(b *testing.B) {
	pg := makeVerticalBodyPage(0, "p-001.jpg", "001", false)
	out := b.TempDir() + "/out.json"
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := ocr.WriteJSON(out, pg.Result); err != nil {
			b.Fatal(err)
		}
	}
}
