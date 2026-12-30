package folio

import (
	"fmt"
	"runtime"
	"slices"
	"strings"
	"sync"

	"github.com/sasasin/ftcn-ocr/internal/ocr"
)

func cloneResult(src *ocr.Result) *ocr.Result {
	if src == nil {
		return nil
	}
	dst := &ocr.Result{
		Block:       slices.Clone(src.Block),
		Box:         slices.Clone(src.Box),
		Line:        slices.Clone(src.Line),
		Text:        src.Text,
		ImageWidth:  src.ImageWidth,
		ImageHeight: src.ImageHeight,
	}
	return dst
}

type blKey struct {
	blockIdx int
	lineIdx  int
}

func selectPartialBoxIndices(boxes []ocr.BoxInfo, key blKey, side string, nonSpaceRunes int) map[int]bool {
	target := make(map[int]bool)
	if nonSpaceRunes <= 0 {
		return target
	}
	// Collect indices belonging to this line in order.
	var lineIdxList []int
	for i := range boxes {
		if boxes[i].BlockIdx == key.blockIdx && boxes[i].LineIdx == key.lineIdx {
			lineIdxList = append(lineIdxList, i)
		}
	}
	if len(lineIdxList) == 0 {
		return target
	}
	if side == "prefix" {
		counted := 0
		for p, bi := range lineIdxList {
			if boxes[bi].Ruby == 0 {
				if counted >= nonSpaceRunes {
					break
				}
				target[bi] = true
				counted++
				// Include ruby boxes attached immediately after a rubybase box.
				if boxes[bi].RubyBase != 0 {
					for q := p + 1; q < len(lineIdxList) && boxes[lineIdxList[q]].Ruby != 0; q++ {
						target[lineIdxList[q]] = true
					}
				}
			}
		}
		return target
	}
	if side == "suffix" {
		counted := 0
		for p := len(lineIdxList) - 1; p >= 0; p-- {
			bi := lineIdxList[p]
			if boxes[bi].Ruby == 0 {
				if counted >= nonSpaceRunes {
					break
				}
				target[bi] = true
				counted++
				if boxes[bi].RubyBase != 0 {
					for q := p + 1; q < len(lineIdxList) && boxes[lineIdxList[q]].Ruby != 0; q++ {
						target[lineIdxList[q]] = true
					}
				}
			}
		}
		return target
	}
	return target
}

func recomputeLineBounds(ln *ocr.LineInfo, boxes []ocr.BoxInfo) {
	first := true
	var x1, y1, x2, y2 float32
	for _, bx := range boxes {
		if bx.BlockIdx != ln.BlockIdx || bx.LineIdx != ln.LineIdx || bx.Ruby != 0 {
			continue
		}
		bx1 := bx.CX - bx.W/2
		bx2 := bx.CX + bx.W/2
		by1 := bx.CY - bx.H/2
		by2 := bx.CY + bx.H/2
		if first {
			x1, y1, x2, y2 = bx1, by1, bx2, by2
			first = false
		} else {
			x1 = min(x1, bx1)
			y1 = min(y1, by1)
			x2 = max(x2, bx2)
			y2 = max(y2, by2)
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
	var blocks []string
	var curLines []string
	curBlock := -1
	hasBlock := false
	flush := func() {
		if len(curLines) > 0 {
			blocks = append(blocks, strings.Join(curLines, "\n"))
			curLines = nil
		}
	}
	for _, ln := range res.Line {
		if !hasBlock || ln.BlockIdx != curBlock {
			flush()
			curBlock = ln.BlockIdx
			hasBlock = true
		}
		k := blKey{ln.BlockIdx, ln.LineIdx}
		r, ok := remMap[k]
		if !ok {
			curLines = append(curLines, ln.Text)
			continue
		}
		if r.PartialSide != "" && r.KeptText != "" {
			curLines = append(curLines, r.KeptText)
		}
	}
	flush()
	return strings.Join(blocks, "\n\n")
}

// ProcessPages detects and applies folio/running-header removals across all pages.
func ProcessPages(pages []PageInput, opts Options) ([]*ocr.Result, []PageReport) {
	opts = opts.normalized()
	allRemovals := detect(pages, opts)
	outResults := make([]*ocr.Result, len(pages))
	reports := make([]PageReport, len(pages))

	applyOne := func(i int) {
		p := pages[i]
		rems := allRemovals[i]
		remMap := make(map[blKey]Removal, len(rems))
		hasPartial := false
		for _, r := range rems {
			remMap[blKey{r.BlockIdx, r.LineIdx}] = r
			if r.PartialSide != "" {
				hasPartial = true
			}
		}
		cleanText := buildCleanText(p.Result, remMap)
		reports[i] = PageReport{
			PageIndex: p.Index,
			PageName:  p.Name,
			Removals:  rems,
			CleanText: cleanText,
		}

		res := cloneResult(p.Result)
		if res == nil || len(rems) == 0 || opts.JSONMode == JSONKeep {
			outResults[i] = res
			return
		}

		// Index boxes by line once when partial removals are present.
		var boxesByLine map[blKey][]int
		if hasPartial {
			boxesByLine = make(map[blKey][]int, len(rems))
			for bi := range res.Box {
				k := blKey{res.Box[bi].BlockIdx, res.Box[bi].LineIdx}
				if _, ok := remMap[k]; ok {
					boxesByLine[k] = append(boxesByLine[k], bi)
				}
			}
		}

		markPartial := func(dst map[int]bool, key blKey, side string, nonSpaceRunes int) {
			if nonSpaceRunes <= 0 {
				return
			}
			lineIdxList := boxesByLine[key]
			if len(lineIdxList) == 0 {
				return
			}
			if side == "prefix" {
				counted := 0
				for p, bi := range lineIdxList {
					if res.Box[bi].Ruby == 0 {
						if counted >= nonSpaceRunes {
							break
						}
						dst[bi] = true
						counted++
						if res.Box[bi].RubyBase != 0 {
							for q := p + 1; q < len(lineIdxList) && res.Box[lineIdxList[q]].Ruby != 0; q++ {
								dst[lineIdxList[q]] = true
							}
						}
					}
				}
				return
			}
			if side == "suffix" {
				counted := 0
				for p := len(lineIdxList) - 1; p >= 0; p-- {
					bi := lineIdxList[p]
					if res.Box[bi].Ruby == 0 {
						if counted >= nonSpaceRunes {
							break
						}
						dst[bi] = true
						counted++
						if res.Box[bi].RubyBase != 0 {
							for q := p + 1; q < len(lineIdxList) && res.Box[lineIdxList[q]].Ruby != 0; q++ {
								dst[lineIdxList[q]] = true
							}
						}
					}
				}
			}
		}

		if opts.JSONMode == JSONMark {
			partialBoxes := make(map[int]string)
			if hasPartial {
				tmp := make(map[int]bool)
				for _, r := range rems {
					if r.PartialSide != "" {
						clear(tmp)
						markPartial(tmp, blKey{r.BlockIdx, r.LineIdx}, r.PartialSide, r.RemovedNonSpaceRunes)
						for bi := range tmp {
							partialBoxes[bi] = r.Label
						}
					}
				}
			}
			for bi := range res.Box {
				k := blKey{res.Box[bi].BlockIdx, res.Box[bi].LineIdx}
				if r, ok := remMap[k]; ok {
					if r.PartialSide == "" {
						res.Box[bi].Folio = r.Label
					} else if lbl, ok := partialBoxes[bi]; ok {
						res.Box[bi].Folio = lbl
					}
				}
			}
			blockTotalLines := make(map[int]int)
			blockRemovedLines := make(map[int]int)
			blockLabels := make(map[int]string)
			for li := range res.Line {
				ln := &res.Line[li]
				blockTotalLines[ln.BlockIdx]++
				if r, ok := remMap[blKey{ln.BlockIdx, ln.LineIdx}]; ok {
					ln.Folio = r.Label
					if r.PartialSide == "" {
						blockRemovedLines[ln.BlockIdx]++
						if prev, exists := blockLabels[ln.BlockIdx]; !exists || prev == r.Label {
							blockLabels[ln.BlockIdx] = r.Label
						} else {
							blockLabels[ln.BlockIdx] = "folio+head"
						}
					}
				}
			}
			for bi := range res.Block {
				bidx := res.Block[bi].BlockIdx
				if blockTotalLines[bidx] > 0 && blockRemovedLines[bidx] == blockTotalLines[bidx] {
					res.Block[bi].Folio = blockLabels[bidx]
				}
			}
			res.Text = cleanText
			outResults[i] = res
			return
		}

		// JSONRemove: strip targeted boxes/lines and rebuild blocks and top-level text.
		dropBoxes := make(map[int]bool)
		if hasPartial {
			for _, r := range rems {
				if r.PartialSide != "" {
					markPartial(dropBoxes, blKey{r.BlockIdx, r.LineIdx}, r.PartialSide, r.RemovedNonSpaceRunes)
				}
			}
		}
		newBoxes := make([]ocr.BoxInfo, 0, len(res.Box))
		for bi, bx := range res.Box {
			k := blKey{bx.BlockIdx, bx.LineIdx}
			if r, ok := remMap[k]; ok && r.PartialSide == "" {
				continue
			}
			if dropBoxes[bi] {
				continue
			}
			newBoxes = append(newBoxes, bx)
		}

		var keptByLine map[blKey][]ocr.BoxInfo
		if hasPartial {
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

		// Rebuild blocks from remaining lines.
		blockOrder := make([]ocr.BlockInfo, 0, len(res.Block))
		linesByBlock := make(map[int][]ocr.LineInfo, len(res.Block))
		for _, ln := range newLines {
			linesByBlock[ln.BlockIdx] = append(linesByBlock[ln.BlockIdx], ln)
		}
		for _, blk := range res.Block {
			ls := linesByBlock[blk.BlockIdx]
			if len(ls) == 0 {
				continue
			}
			var sb strings.Builder
			x1, y1, x2, y2 := ls[0].X1, ls[0].Y1, ls[0].X2, ls[0].Y2
			for _, ln := range ls {
				sb.WriteString(ln.Text)
				sb.WriteByte('\n')
				x1 = min(x1, ln.X1)
				y1 = min(y1, ln.Y1)
				x2 = max(x2, ln.X2)
				y2 = max(y2, ln.Y2)
			}
			blk.Text = sb.String()
			blk.X1, blk.Y1, blk.X2, blk.Y2 = x1, y1, x2, y2
			blockOrder = append(blockOrder, blk)
		}

		res.Box = newBoxes
		res.Line = newLines
		res.Block = blockOrder
		res.Text = cleanText
		outResults[i] = res
	}

	if len(pages) >= 8 {
		nw := min(runtime.GOMAXPROCS(0), len(pages))
		jobs := make(chan int, len(pages))
		for i := range pages {
			jobs <- i
		}
		close(jobs)
		var wg sync.WaitGroup
		for w := 0; w < nw; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for i := range jobs {
					applyOne(i)
				}
			}()
		}
		wg.Wait()
	} else {
		for i := range pages {
			applyOne(i)
		}
	}

	return outResults, reports
}

// FormatReport renders a human-readable summary of all detected removals.
func FormatReport(reports []PageReport) string {
	totalPages := len(reports)
	affectedPages := 0
	totalRemovals := 0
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
