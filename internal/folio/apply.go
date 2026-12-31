package folio

import (
	"fmt"
	"runtime"
	"slices"
	"strings"
	"sync"

	"github.com/sasasin/shahon/internal/ocr"
)

func cloneResult(src *ocr.Result) *ocr.Result {
	if src == nil {
		return nil
	}
	return &ocr.Result{
		Block:       slices.Clone(src.Block),
		Box:         slices.Clone(src.Box),
		Line:        slices.Clone(src.Line),
		Text:        src.Text,
		ImageWidth:  src.ImageWidth,
		ImageHeight: src.ImageHeight,
	}
}

type blKey struct {
	blockIdx int
	lineIdx  int
}

func recomputeLineBounds(ln *ocr.LineInfo, boxes []ocr.BoxInfo) {
	first := true
	var x1, y1, x2, y2 float32
	for _, bx := range boxes {
		if bx.BlockIdx != ln.BlockIdx || bx.LineIdx != ln.LineIdx || bx.Ruby != 0 {
			continue
		}
		bx1, bx2 := bx.CX-bx.W/2, bx.CX+bx.W/2
		by1, by2 := bx.CY-bx.H/2, bx.CY+bx.H/2
		if first {
			x1, y1, x2, y2 = bx1, by1, bx2, by2
			first = false
		} else {
			x1, y1 = min(x1, bx1), min(y1, by1)
			x2, y2 = max(x2, bx2), max(y2, by2)
		}
	}
	if !first {
		ln.X1, ln.Y1, ln.X2, ln.Y2 = x1, y1, x2, y2
	}
}

func buildCleanText(res *ocr.Result, remMap map[blKey]Removal) string {
	if res == nil || len(res.Line) == 0 {
		return ""
	}
	var blocks, curLines []string
	curBlock, hasBlock := -1, false
	flush := func() {
		if len(curLines) > 0 {
			blocks = append(blocks, strings.Join(curLines, "\n"))
			curLines = nil
		}
	}
	for _, ln := range res.Line {
		if !hasBlock || ln.BlockIdx != curBlock {
			flush()
			curBlock, hasBlock = ln.BlockIdx, true
		}
		r, ok := remMap[blKey{ln.BlockIdx, ln.LineIdx}]
		if !ok {
			curLines = append(curLines, ln.Text)
		} else if r.PartialSide != "" && r.KeptText != "" {
			curLines = append(curLines, r.KeptText)
		}
	}
	flush()
	return strings.Join(blocks, "\n\n")
}

func indexBoxesByLine(res *ocr.Result, remMap map[blKey]Removal) map[blKey][]int {
	boxesByLine := make(map[blKey][]int, len(remMap))
	for bi := range res.Box {
		k := blKey{res.Box[bi].BlockIdx, res.Box[bi].LineIdx}
		if _, ok := remMap[k]; ok {
			boxesByLine[k] = append(boxesByLine[k], bi)
		}
	}
	return boxesByLine
}

func markRubyRun(dst map[int]bool, boxes []ocr.BoxInfo, lineIdxList []int, pos int) {
	for q := pos + 1; q < len(lineIdxList) && boxes[lineIdxList[q]].Ruby != 0; q++ {
		dst[lineIdxList[q]] = true
	}
}

func markPartialBoxes(dst map[int]bool, boxes []ocr.BoxInfo, lineIdxList []int, side string, nonSpaceRunes int) {
	if nonSpaceRunes <= 0 || len(lineIdxList) == 0 {
		return
	}
	mark := func(p, bi int, counted *int) bool {
		if boxes[bi].Ruby != 0 {
			return true
		}
		if *counted >= nonSpaceRunes {
			return false
		}
		dst[bi] = true
		*counted++
		if boxes[bi].RubyBase != 0 {
			markRubyRun(dst, boxes, lineIdxList, p)
		}
		return true
	}
	counted := 0
	if side == "prefix" {
		for p, bi := range lineIdxList {
			if !mark(p, bi, &counted) {
				return
			}
		}
		return
	}
	if side == "suffix" {
		for p, bi := range slices.Backward(lineIdxList) {
			if !mark(p, bi, &counted) {
				return
			}
		}
	}
}

func markPartialBoxLabels(boxes []ocr.BoxInfo, rems []Removal, boxesByLine map[blKey][]int) map[int]string {
	partialBoxes := make(map[int]string)
	if len(boxesByLine) == 0 {
		return partialBoxes
	}
	tmp := make(map[int]bool)
	for _, r := range rems {
		if r.PartialSide == "" {
			continue
		}
		clear(tmp)
		markPartialBoxes(tmp, boxes, boxesByLine[blKey{r.BlockIdx, r.LineIdx}], r.PartialSide, r.RemovedNonSpaceRunes)
		for bi := range tmp {
			partialBoxes[bi] = r.Label
		}
	}
	return partialBoxes
}

func applyJSONMark(res *ocr.Result, rems []Removal, remMap map[blKey]Removal, boxesByLine map[blKey][]int, cleanText string) {
	partialBoxes := markPartialBoxLabels(res.Box, rems, boxesByLine)
	for bi := range res.Box {
		r, ok := remMap[blKey{res.Box[bi].BlockIdx, res.Box[bi].LineIdx}]
		if !ok {
			continue
		}
		if r.PartialSide == "" {
			res.Box[bi].Folio = r.Label
		} else if lbl, ok := partialBoxes[bi]; ok {
			res.Box[bi].Folio = lbl
		}
	}
	blockTotal := make(map[int]int)
	blockRemoved := make(map[int]int)
	blockLabels := make(map[int]string)
	for li := range res.Line {
		ln := &res.Line[li]
		blockTotal[ln.BlockIdx]++
		r, ok := remMap[blKey{ln.BlockIdx, ln.LineIdx}]
		if !ok {
			continue
		}
		ln.Folio = r.Label
		if r.PartialSide != "" {
			continue
		}
		blockRemoved[ln.BlockIdx]++
		if prev, exists := blockLabels[ln.BlockIdx]; !exists || prev == r.Label {
			blockLabels[ln.BlockIdx] = r.Label
		} else {
			blockLabels[ln.BlockIdx] = "folio+head"
		}
	}
	for bi := range res.Block {
		bidx := res.Block[bi].BlockIdx
		if blockTotal[bidx] > 0 && blockRemoved[bidx] == blockTotal[bidx] {
			res.Block[bi].Folio = blockLabels[bidx]
		}
	}
	res.Text = cleanText
}

func rebuildBlocks(blocks []ocr.BlockInfo, lines []ocr.LineInfo) []ocr.BlockInfo {
	out := make([]ocr.BlockInfo, 0, len(blocks))
	linesByBlock := make(map[int][]ocr.LineInfo, len(blocks))
	for _, ln := range lines {
		linesByBlock[ln.BlockIdx] = append(linesByBlock[ln.BlockIdx], ln)
	}
	for _, blk := range blocks {
		ls := linesByBlock[blk.BlockIdx]
		if len(ls) == 0 {
			continue
		}
		var sb strings.Builder
		x1, y1, x2, y2 := ls[0].X1, ls[0].Y1, ls[0].X2, ls[0].Y2
		for _, ln := range ls {
			sb.WriteString(ln.Text)
			sb.WriteByte('\n')
			x1, y1 = min(x1, ln.X1), min(y1, ln.Y1)
			x2, y2 = max(x2, ln.X2), max(y2, ln.Y2)
		}
		blk.Text = sb.String()
		blk.X1, blk.Y1, blk.X2, blk.Y2 = x1, y1, x2, y2
		out = append(out, blk)
	}
	return out
}

func applyJSONRemove(res *ocr.Result, rems []Removal, remMap map[blKey]Removal, boxesByLine map[blKey][]int, cleanText string) {
	dropBoxes := make(map[int]bool)
	if len(boxesByLine) > 0 {
		for _, r := range rems {
			if r.PartialSide != "" {
				markPartialBoxes(dropBoxes, res.Box, boxesByLine[blKey{r.BlockIdx, r.LineIdx}], r.PartialSide, r.RemovedNonSpaceRunes)
			}
		}
	}
	newBoxes := make([]ocr.BoxInfo, 0, len(res.Box))
	for bi, bx := range res.Box {
		r, ok := remMap[blKey{bx.BlockIdx, bx.LineIdx}]
		if (ok && r.PartialSide == "") || dropBoxes[bi] {
			continue
		}
		newBoxes = append(newBoxes, bx)
	}
	var keptByLine map[blKey][]ocr.BoxInfo
	if len(boxesByLine) > 0 {
		keptByLine = make(map[blKey][]ocr.BoxInfo, len(rems))
		for _, bx := range newBoxes {
			k := blKey{bx.BlockIdx, bx.LineIdx}
			if r, ok := remMap[k]; ok && r.PartialSide != "" {
				keptByLine[k] = append(keptByLine[k], bx)
			}
		}
	}
	newLines := make([]ocr.LineInfo, 0, len(res.Line))
	for _, ln := range res.Line {
		k := blKey{ln.BlockIdx, ln.LineIdx}
		r, ok := remMap[k]
		if !ok {
			newLines = append(newLines, ln)
			continue
		}
		if r.PartialSide == "" {
			continue
		}
		ln.Text = r.KeptText
		recomputeLineBounds(&ln, keptByLine[k])
		newLines = append(newLines, ln)
	}
	res.Box = newBoxes
	res.Line = newLines
	res.Block = rebuildBlocks(res.Block, newLines)
	res.Text = cleanText
}

func applyPageRemoval(p PageInput, rems []Removal, jsonMode JSONMode) (*ocr.Result, PageReport) {
	remMap := make(map[blKey]Removal, len(rems))
	hasPartial := false
	for _, r := range rems {
		remMap[blKey{r.BlockIdx, r.LineIdx}] = r
		if r.PartialSide != "" {
			hasPartial = true
		}
	}
	cleanText := buildCleanText(p.Result, remMap)
	report := PageReport{PageIndex: p.Index, PageName: p.Name, Removals: rems, CleanText: cleanText}
	res := cloneResult(p.Result)
	if res == nil || len(rems) == 0 || jsonMode == JSONKeep {
		return res, report
	}
	var boxesByLine map[blKey][]int
	if hasPartial {
		boxesByLine = indexBoxesByLine(res, remMap)
	}
	if jsonMode == JSONMark {
		applyJSONMark(res, rems, remMap, boxesByLine, cleanText)
	} else {
		applyJSONRemove(res, rems, remMap, boxesByLine, cleanText)
	}
	return res, report
}

// ProcessPages detects and applies folio/running-header removals across all pages.
func ProcessPages(pages []PageInput, opts Options) ([]*ocr.Result, []PageReport) {
	opts = opts.normalized()
	allRemovals := detect(pages, opts)
	outResults := make([]*ocr.Result, len(pages))
	reports := make([]PageReport, len(pages))

	if len(pages) >= 8 {
		nw := min(runtime.GOMAXPROCS(0), len(pages))
		jobs := make(chan int, len(pages))
		for i := range pages {
			jobs <- i
		}
		close(jobs)
		var wg sync.WaitGroup
		for range nw {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for i := range jobs {
					outResults[i], reports[i] = applyPageRemoval(pages[i], allRemovals[i], opts.JSONMode)
				}
			}()
		}
		wg.Wait()
		return outResults, reports
	}
	for i := range pages {
		outResults[i], reports[i] = applyPageRemoval(pages[i], allRemovals[i], opts.JSONMode)
	}
	return outResults, reports
}

// FormatReport renders a human-readable summary of all detected removals.
func FormatReport(reports []PageReport) string {
	totalPages := len(reports)
	affectedPages, totalRemovals := 0, 0
	for _, rep := range reports {
		if len(rep.Removals) > 0 {
			affectedPages++
			totalRemovals += len(rep.Removals)
		}
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "[folio] ページ数: %d / 除去対象ページ: %d / 除去件数: %d\n", totalPages, affectedPages, totalRemovals)
	for _, rep := range reports {
		for _, r := range rep.Removals {
			if r.PartialSide != "" {
				fmt.Fprintf(&sb, "  [p.%d %s] %s (%s) (%.0f,%.0f)-(%.0f,%.0f): %q -> keep %q\n",
					rep.PageIndex+1, rep.PageName, r.Label, r.Reason,
					r.X1, r.Y1, r.X2, r.Y2, r.RemovedText, r.KeptText)
			} else {
				fmt.Fprintf(&sb, "  [p.%d %s] %s (%s) (%.0f,%.0f)-(%.0f,%.0f): %q\n",
					rep.PageIndex+1, rep.PageName, r.Label, r.Reason,
					r.X1, r.Y1, r.X2, r.Y2, r.RemovedText)
			}
		}
	}
	return sb.String()
}

// MergeTexts joins non-empty page texts in order using sep.
func MergeTexts(texts []string, sep string) string {
	var parts []string
	for _, t := range texts {
		if strings.TrimSpace(t) == "" {
			continue
		}
		parts = append(parts, t)
	}
	return strings.Join(parts, sep)
}
