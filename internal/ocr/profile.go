package ocr

import (
	"fmt"
	"strings"
)

// DetectorProfile accumulates lightweight per-stage wall-time and box counters for TextDetector.
type DetectorProfile struct {
	Pages              int
	Tiles              int
	RawBoxes           int
	AfterBGBoxes       int
	SelectedBoxes      int
	DeskewAppliedPages int
	ImageLoadMS        float64
	DeskewEstimateMS   float64
	DeskewRotateMS     float64
	TilePrepMS         float64
	InferMS            float64
	PeakExtractMS      float64
	BGFilterMS         float64
	NMSFilterMS        float64
}

// FolioProfile accumulates lightweight wall-time and removal counters for book-wide folio/header removal and output writes.
type FolioProfile struct {
	Pages      int
	Removals   int
	DetectMS   float64
	ApplyMS    float64
	WriteOutMS float64
}

// TextlineProfile accumulates lightweight wall-time and box counters for textline_detect.
type TextlineProfile struct {
	Calls       int
	InputBoxes  int
	OutputBoxes int
	WallMS      float64
}

// TransformerProfile accumulates lightweight per-stage wall-time and iteration counters for Transformer.
type TransformerProfile struct {
	Chunks          int
	EncoderCalls    int
	DecoderCalls    int
	EarlyStopChunks int
	FeaturePrepMS   float64
	EncoderMS       float64
	DecoderMS       float64
	SoftmaxTopKMS   float64
	ReconstructMS   float64
	RubyPostMS      float64
}

// OCRProfile aggregates per-stage wall-clock breakdowns across one or more processed pages.
type OCRProfile struct {
	Detector    DetectorProfile
	Textline    TextlineProfile
	Transformer TransformerProfile
	Folio       FolioProfile
	TotalWallMS float64
}

func (op *OCRProfile) Reset() {
	if op == nil {
		return
	}
	*op = OCRProfile{}
}

// Merge adds counters and timings from other into op.
func (op *OCRProfile) Merge(other *OCRProfile) {
	if op == nil || other == nil {
		return
	}
	op.Detector.Pages += other.Detector.Pages
	op.Detector.Tiles += other.Detector.Tiles
	op.Detector.RawBoxes += other.Detector.RawBoxes
	op.Detector.AfterBGBoxes += other.Detector.AfterBGBoxes
	op.Detector.SelectedBoxes += other.Detector.SelectedBoxes
	op.Detector.DeskewAppliedPages += other.Detector.DeskewAppliedPages
	op.Detector.ImageLoadMS += other.Detector.ImageLoadMS
	op.Detector.DeskewEstimateMS += other.Detector.DeskewEstimateMS
	op.Detector.DeskewRotateMS += other.Detector.DeskewRotateMS
	op.Detector.TilePrepMS += other.Detector.TilePrepMS
	op.Detector.InferMS += other.Detector.InferMS
	op.Detector.PeakExtractMS += other.Detector.PeakExtractMS
	op.Detector.BGFilterMS += other.Detector.BGFilterMS
	op.Detector.NMSFilterMS += other.Detector.NMSFilterMS

	op.Textline.Calls += other.Textline.Calls
	op.Textline.InputBoxes += other.Textline.InputBoxes
	op.Textline.OutputBoxes += other.Textline.OutputBoxes
	op.Textline.WallMS += other.Textline.WallMS

	op.Transformer.Chunks += other.Transformer.Chunks
	op.Transformer.EncoderCalls += other.Transformer.EncoderCalls
	op.Transformer.DecoderCalls += other.Transformer.DecoderCalls
	op.Transformer.EarlyStopChunks += other.Transformer.EarlyStopChunks
	op.Transformer.FeaturePrepMS += other.Transformer.FeaturePrepMS
	op.Transformer.EncoderMS += other.Transformer.EncoderMS
	op.Transformer.DecoderMS += other.Transformer.DecoderMS
	op.Transformer.SoftmaxTopKMS += other.Transformer.SoftmaxTopKMS
	op.Transformer.ReconstructMS += other.Transformer.ReconstructMS
	op.Transformer.RubyPostMS += other.Transformer.RubyPostMS

	op.Folio.Pages += other.Folio.Pages
	op.Folio.Removals += other.Folio.Removals
	op.Folio.DetectMS += other.Folio.DetectMS
	op.Folio.ApplyMS += other.Folio.ApplyMS
	op.Folio.WriteOutMS += other.Folio.WriteOutMS
}

// FormatSummary renders a concise stage-level breakdown with per-page and per-tile averages.
func (op *OCRProfile) FormatSummary() string {
	if op == nil {
		return ""
	}
	pages := op.Detector.Pages
	if pages <= 0 {
		pages = 1
	}
	tiles := op.Detector.Tiles
	chunks := op.Transformer.Chunks

	detTotal := op.Detector.ImageLoadMS + op.Detector.TilePrepMS + op.Detector.InferMS +
		op.Detector.PeakExtractMS + op.Detector.BGFilterMS + op.Detector.NMSFilterMS
	trTotal := op.Transformer.FeaturePrepMS + op.Transformer.EncoderMS + op.Transformer.DecoderMS +
		op.Transformer.SoftmaxTopKMS + op.Transformer.ReconstructMS + op.Transformer.RubyPostMS
	sumStages := detTotal + op.Textline.WallMS + trTotal
	denom := op.TotalWallMS
	if denom <= 0 {
		denom = sumStages
	}
	pct := func(ms float64) float64 {
		if denom <= 0 {
			return 0
		}
		return 100.0 * ms / denom
	}

	var b strings.Builder
	fmt.Fprintf(&b, "=== OCR Stage Profile (%d pages, %d tiles, %.2f ms/page, %.2f pages/min) ===\n",
		op.Detector.Pages, tiles, op.TotalWallMS/float64(pages),
		func() float64 {
			if op.TotalWallMS <= 0 {
				return 0
			}
			return float64(op.Detector.Pages) * 60000.0 / op.TotalWallMS
		}())

	fmt.Fprintf(&b, "[Detector] total=%.2f ms (%.1f%%) | boxes: raw=%d -> bg=%d -> sel=%d\n",
		detTotal, pct(detTotal), op.Detector.RawBoxes, op.Detector.AfterBGBoxes, op.Detector.SelectedBoxes)
	row := func(name string, ms float64) {
		fmt.Fprintf(&b, "  %-16s %9.2f ms (%5.1f%%) | %7.2f ms/page\n", name, ms, pct(ms), ms/float64(pages))
	}
	row("ImageLoad", op.Detector.ImageLoadMS)
	if op.Detector.DeskewEstimateMS > 0 || op.Detector.DeskewRotateMS > 0 {
		row("  DeskewEst", op.Detector.DeskewEstimateMS)
		fmt.Fprintf(&b, "  %-16s %9.2f ms (%5.1f%%) | %7.2f ms/page (applied=%d/%d)\n",
			"  DeskewRot", op.Detector.DeskewRotateMS, pct(op.Detector.DeskewRotateMS),
			op.Detector.DeskewRotateMS/float64(pages), op.Detector.DeskewAppliedPages, op.Detector.Pages)
	}
	row("TilePrep", op.Detector.TilePrepMS)
	if tiles > 0 {
		fmt.Fprintf(&b, "  %-16s %9.2f ms (%5.1f%%) | %7.2f ms/page | %6.2f ms/tile\n",
			"Infer", op.Detector.InferMS, pct(op.Detector.InferMS), op.Detector.InferMS/float64(pages), op.Detector.InferMS/float64(tiles))
	} else {
		row("Infer", op.Detector.InferMS)
	}
	row("PeakExtract", op.Detector.PeakExtractMS)
	row("BGFilter", op.Detector.BGFilterMS)
	row("NMSFilter", op.Detector.NMSFilterMS)

	fmt.Fprintf(&b, "[Textline] calls=%d in=%d out=%d | total=%.2f ms (%.1f%%) | %.2f ms/page\n",
		op.Textline.Calls, op.Textline.InputBoxes, op.Textline.OutputBoxes,
		op.Textline.WallMS, pct(op.Textline.WallMS), op.Textline.WallMS/float64(pages))

	avgDec := 0.0
	earlyPct := 0.0
	if chunks > 0 {
		avgDec = float64(op.Transformer.DecoderCalls) / float64(chunks)
		earlyPct = 100.0 * float64(op.Transformer.EarlyStopChunks) / float64(chunks)
	}
	fmt.Fprintf(&b, "[Transformer] total=%.2f ms (%.1f%%) | chunks=%d enc=%d dec=%d (avg %.2f iters/chunk, early_stop %.1f%%)\n",
		trTotal, pct(trTotal), chunks, op.Transformer.EncoderCalls, op.Transformer.DecoderCalls, avgDec, earlyPct)
	row("FeaturePrep", op.Transformer.FeaturePrepMS)
	row("Encoder", op.Transformer.EncoderMS)
	row("Decoder", op.Transformer.DecoderMS)
	row("SoftmaxTopK", op.Transformer.SoftmaxTopKMS)
	row("Reconstruct", op.Transformer.ReconstructMS)
	row("RubyPost", op.Transformer.RubyPostMS)

	if op.Folio.Pages > 0 || op.Folio.WriteOutMS > 0 {
		folioTot := op.Folio.DetectMS + op.Folio.ApplyMS + op.Folio.WriteOutMS
		fmt.Fprintf(&b, "[Folio/Output] pages=%d removals=%d | total=%.2f ms (%.1f%%) | %.2f ms/page\n",
			op.Folio.Pages, op.Folio.Removals, folioTot, pct(folioTot), folioTot/float64(pages))
		row("FolioDetect", op.Folio.DetectMS)
		row("FolioApply", op.Folio.ApplyMS)
		row("WriteOut", op.Folio.WriteOutMS)
	}
	return b.String()
}
