package engine

import (
	"fmt"
	"slices"
	"time"
	"unsafe"

	"github.com/sasasin/shahon/internal/onnx"
	"github.com/sasasin/shahon/internal/spirv"
	"github.com/sasasin/shahon/internal/vk"
)

// Run executes the pre-recorded command buffer with the supplied inputs ([]float32 or []int64)
// and returns copies of all model outputs as []float32.
func (s *Session) Run(inputs map[string]any) (map[string][]float32, error) {
	if err := s.copyInputs(inputs); err != nil {
		return nil, err
	}
	if err := s.ctx.SubmitAndWait(s.queueIdx, s.cb); err != nil {
		return nil, err
	}
	out := make(map[string][]float32, len(s.outOrder))
	for _, name := range s.outOrder {
		b := s.outputs[name]
		n := int(b.byteSize / 4)
		cp := make([]float32, n)
		copy(cp, unsafe.Slice((*float32)(unsafe.Add(s.stageOutPtr, b.stageOff)), n))
		out[name] = cp
	}
	return out, nil
}

// RunView executes the pre-recorded command buffer and returns zero-copy slices backed by stageOutBuf.
func (s *Session) RunView(inputs map[string]any) (map[string][]float32, error) {
	if err := s.copyInputs(inputs); err != nil {
		return nil, err
	}
	if err := s.ctx.SubmitAndWait(s.queueIdx, s.cb); err != nil {
		return nil, err
	}
	out := make(map[string][]float32, len(s.outOrder))
	for _, name := range s.outOrder {
		b := s.outputs[name]
		out[name] = unsafe.Slice((*float32)(unsafe.Add(s.stageOutPtr, b.stageOff)), int(b.byteSize/4))
	}
	return out, nil
}

func (s *Session) copyInputs(inputs map[string]any) error {
	for name, b := range s.inputs {
		val, ok := inputs[name]
		if !ok {
			return fmt.Errorf("missing input %q", name)
		}
		dst := unsafe.Slice((*byte)(unsafe.Add(s.stageInPtr, b.stageOff)), b.byteSize)
		switch v := val.(type) {
		case []float32:
			if uint64(len(v)*4) != b.byteSize {
				return fmt.Errorf("input %q size mismatch: got %d bytes, want %d", name, len(v)*4, b.byteSize)
			}
			copy(dst, unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4))
		case []int64:
			if uint64(len(v)*8) != b.byteSize {
				return fmt.Errorf("input %q size mismatch: got %d bytes, want %d", name, len(v)*8, b.byteSize)
			}
			copy(dst, unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*8))
		default:
			return fmt.Errorf("input %q unsupported Go type %T", name, val)
		}
	}
	return nil
}

// RunProfiled executes the graph while recording 10 ns GPU dispatch timestamps and CPU copy/wait times.
func (s *Session) RunProfiled(prof *GPUProfiler, scope string, inputs map[string]any) (map[string][]float32, error) {
	return s.runProfiled(prof, scope, inputs, true)
}

// RunViewProfiled is the zero-copy variant of RunProfiled.
func (s *Session) RunViewProfiled(prof *GPUProfiler, scope string, inputs map[string]any) (map[string][]float32, error) {
	if prof == nil {
		return s.RunView(inputs)
	}
	return s.runProfiled(prof, scope, inputs, false)
}

func (s *Session) runProfiled(prof *GPUProfiler, scope string, inputs map[string]any, copyOut bool) (map[string][]float32, error) {
	if prof == nil {
		return s.Run(inputs)
	}
	if s.profCB == nil {
		var err error
		if s.profCB, err = s.ctx.AllocCommandBuffer(s.pool); err != nil {
			return nil, err
		}
	}
	tCopyIn := time.Now()
	if err := s.copyInputs(inputs); err != nil {
		return nil, err
	}
	prof.RecordCPU(scope, "CopyIn", float64(time.Since(tCopyIn).Nanoseconds())/1000.0)
	prevHook := s.ctx.Hook
	s.ctx.Hook = prof
	defer func() { s.ctx.Hook = prevHook }()

	tRec := time.Now()
	if err := s.ctx.BeginCmd(s.profCB, vk.CmdUsageOneTime); err != nil {
		return nil, err
	}
	prof.BeginCB(s.profCB, scope)
	for _, b := range s.inputs {
		prof.SetDetail(fmt.Sprintf("copyIn[%s]", b.name), 0, b.byteSize*2)
		s.ctx.CmdCopyBuffer(s.profCB, s.stageInBuf, b.stageOff, b.actBuf, b.actOffset, b.byteSize)
	}
	s.ctx.CmdBarrierAll(s.profCB)
	if err := s.recordBody(s.profCB, prof); err != nil {
		prof.EndCB(s.profCB)
		_ = s.ctx.EndCmd(s.profCB)
		return nil, err
	}
	s.ctx.CmdBarrierAll(s.profCB)
	for _, outName := range s.outOrder {
		b := s.outputs[outName]
		prof.SetDetail(fmt.Sprintf("copyOut[%s]", b.name), 0, b.byteSize*2)
		s.ctx.CmdCopyBuffer(s.profCB, b.actBuf, b.actOffset, s.stageOutBuf, b.stageOff, b.byteSize)
	}
	s.ctx.CmdBarrierAll(s.profCB)
	prof.EndCB(s.profCB)
	if err := s.ctx.EndCmd(s.profCB); err != nil {
		return nil, err
	}
	prof.RecordCPU(scope, "RecordCB", float64(time.Since(tRec).Nanoseconds())/1000.0)

	tSub := time.Now()
	if err := s.ctx.SubmitAndWait(s.queueIdx, s.profCB); err != nil {
		return nil, err
	}
	prof.RecordCPU(scope, "SubmitWait", float64(time.Since(tSub).Nanoseconds())/1000.0)
	if err := prof.Flush(); err != nil {
		return nil, err
	}
	tCopyOut := time.Now()
	out := make(map[string][]float32, len(s.outOrder))
	for _, name := range s.outOrder {
		b := s.outputs[name]
		n := int(b.byteSize / 4)
		src := unsafe.Slice((*float32)(unsafe.Add(s.stageOutPtr, b.stageOff)), n)
		if copyOut {
			cp := make([]float32, n)
			copy(cp, src)
			out[name] = cp
		} else {
			out[name] = src
		}
	}
	prof.RecordCPU(scope, "CopyOut", float64(time.Since(tCopyOut).Nanoseconds())/1000.0)
	return out, nil
}

// EnableTopK5 pre-records a fused command buffer that runs the graph followed by GPU SoftmaxTopK5.
func (s *Session) EnableTopK5(outNames []string) error {
	if len(outNames) == 0 {
		return fmt.Errorf("EnableTopK5: empty outNames")
	}
	s.topKBindings = make(map[string]topKBinding, len(outNames))
	total := uint64(0)
	for _, name := range outNames {
		b, ok := s.outputs[name]
		if !ok {
			return fmt.Errorf("EnableTopK5: unknown output %q", name)
		}
		if len(b.shape) < 1 || b.dtype != onnx.DTypeFloat {
			return fmt.Errorf("EnableTopK5: unsupported output %q (dtype=%s shape=%v)", name, b.dtype, b.shape)
		}
		d := uint32(b.shape[len(b.shape)-1])
		rows := uint32(b.byteSize/4) / d
		idxOff := alignUp(total, alignBytes)
		total = idxOff + uint64(rows*5*4)
		probOff := alignUp(total, alignBytes)
		total = probOff + uint64(rows*5*4)
		s.topKBindings[name] = topKBinding{name: name, rows: rows, d: d, srcBuf: b.actBuf, srcOff: b.actOffset, idxOff: idxOff, probOff: probOff}
	}
	allocSz := alignUp(total, alignBytes)
	var err error
	if s.topKDevBuf, err = s.ctx.CreateBuffer(allocSz, vk.BufUsageTransferSrc|vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0); err != nil {
		return fmt.Errorf("EnableTopK5 create dev buf: %w", err)
	}
	if s.topKStageBuf, err = allocHostCachedStage(s.ctx, allocSz); err != nil {
		return fmt.Errorf("EnableTopK5 create stage buf: %w", err)
	}
	if s.topKStagePtr, err = s.ctx.MapBuffer(s.topKStageBuf); err != nil {
		return err
	}
	s.topKTotalSz, s.topKOutNames = total, slices.Clone(outNames)
	if s.topKCB, err = s.ctx.AllocCommandBuffer(s.pool); err != nil {
		return err
	}
	if err := s.ctx.BeginCmd(s.topKCB, vk.CmdUsageSimultaneous); err != nil {
		return err
	}
	for _, inp := range s.plan.g.Inputs {
		b := s.inputs[inp.Name]
		s.ctx.CmdCopyBuffer(s.topKCB, s.stageInBuf, b.stageOff, b.actBuf, b.actOffset, b.byteSize)
	}
	s.ctx.CmdBarrierAll(s.topKCB)
	if err := s.recordBody(s.topKCB, nil); err != nil {
		return err
	}
	s.ctx.CmdBarrierCompute(s.topKCB)
	s.recordTopKDispatches(s.topKCB, nil)
	s.ctx.CmdBarrierAll(s.topKCB)
	s.ctx.CmdCopyBuffer(s.topKCB, s.topKDevBuf, 0, s.topKStageBuf, 0, total)
	s.ctx.CmdBarrierAll(s.topKCB)
	return s.ctx.EndCmd(s.topKCB)
}

func (s *Session) recordTopKDispatches(cb *vk.CommandBuffer, prof *GPUProfiler) {
	for _, name := range s.topKOutNames {
		kb := s.topKBindings[name]
		if prof != nil {
			prof.SetDetail(fmt.Sprintf("topk5[R=%d,D=%d]", kb.rows, kb.d), 0, uint64(kb.rows*kb.d*4+kb.rows*5*8))
		}
		pc := spirv.SoftmaxTopK5PC{AddrIn: kb.srcBuf.BDA + kb.srcOff, AddrOutIdx: s.topKDevBuf.BDA + kb.idxOff, AddrOutProb: s.topKDevBuf.BDA + kb.probOff, Rows: kb.rows, D: kb.d}
		s.ctx.CmdBindDispatch(cb, s.pipes.softmaxTopK5, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{kb.rows, 1, 1})
	}
}

func (s *Session) topKViews() map[string]TopK5Result {
	out := make(map[string]TopK5Result, len(s.topKOutNames))
	for _, name := range s.topKOutNames {
		kb := s.topKBindings[name]
		n := int(kb.rows * 5)
		out[name] = TopK5Result{
			Idx:  unsafe.Slice((*uint32)(unsafe.Add(s.topKStagePtr, kb.idxOff)), n),
			Prob: unsafe.Slice((*float32)(unsafe.Add(s.topKStagePtr, kb.probOff)), n),
		}
	}
	return out
}

// RunTopK5View executes the pre-recorded graph + GPU SoftmaxTopK5 command buffer.
func (s *Session) RunTopK5View(inputs map[string]any) (map[string]TopK5Result, error) {
	if s.topKCB == nil {
		return nil, fmt.Errorf("EnableTopK5 has not been called on this session")
	}
	if err := s.copyInputs(inputs); err != nil {
		return nil, err
	}
	if err := s.ctx.SubmitAndWait(s.queueIdx, s.topKCB); err != nil {
		return nil, err
	}
	return s.topKViews(), nil
}

// RunTopK5ViewProfiled is the GPU-profiled variant of RunTopK5View.
func (s *Session) RunTopK5ViewProfiled(prof *GPUProfiler, scope string, inputs map[string]any) (map[string]TopK5Result, error) {
	if prof == nil {
		return s.RunTopK5View(inputs)
	}
	if s.topKCB == nil {
		return nil, fmt.Errorf("EnableTopK5 has not been called on this session")
	}
	if s.topKProfCB == nil {
		var err error
		if s.topKProfCB, err = s.ctx.AllocCommandBuffer(s.pool); err != nil {
			return nil, err
		}
	}
	tCopyIn := time.Now()
	if err := s.copyInputs(inputs); err != nil {
		return nil, err
	}
	prof.RecordCPU(scope, "CopyIn", float64(time.Since(tCopyIn).Nanoseconds())/1000.0)
	prevHook := s.ctx.Hook
	s.ctx.Hook = prof
	defer func() { s.ctx.Hook = prevHook }()

	tRec := time.Now()
	if err := s.ctx.BeginCmd(s.topKProfCB, vk.CmdUsageOneTime); err != nil {
		return nil, err
	}
	prof.BeginCB(s.topKProfCB, scope)
	for _, b := range s.inputs {
		prof.SetDetail(fmt.Sprintf("copyIn[%s]", b.name), 0, b.byteSize*2)
		s.ctx.CmdCopyBuffer(s.topKProfCB, s.stageInBuf, b.stageOff, b.actBuf, b.actOffset, b.byteSize)
	}
	s.ctx.CmdBarrierAll(s.topKProfCB)
	if err := s.recordBody(s.topKProfCB, prof); err != nil {
		prof.EndCB(s.topKProfCB)
		_ = s.ctx.EndCmd(s.topKProfCB)
		return nil, err
	}
	s.ctx.CmdBarrierCompute(s.topKProfCB)
	s.recordTopKDispatches(s.topKProfCB, prof)
	s.ctx.CmdBarrierAll(s.topKProfCB)
	prof.SetDetail("copyOut[topk5]", 0, s.topKTotalSz*2)
	s.ctx.CmdCopyBuffer(s.topKProfCB, s.topKDevBuf, 0, s.topKStageBuf, 0, s.topKTotalSz)
	s.ctx.CmdBarrierAll(s.topKProfCB)
	prof.EndCB(s.topKProfCB)
	if err := s.ctx.EndCmd(s.topKProfCB); err != nil {
		return nil, err
	}
	prof.RecordCPU(scope, "RecordCB", float64(time.Since(tRec).Nanoseconds())/1000.0)

	tSub := time.Now()
	if err := s.ctx.SubmitAndWait(s.queueIdx, s.topKProfCB); err != nil {
		return nil, err
	}
	prof.RecordCPU(scope, "SubmitWait", float64(time.Since(tSub).Nanoseconds())/1000.0)
	if err := prof.Flush(); err != nil {
		return nil, err
	}
	return s.topKViews(), nil
}

func (s *Session) validateDetCompactIO(maxPeaks uint32) (imgB, hmB, featB ioBinding, err error) {
	if maxPeaks == 0 || maxPeaks > 1024 {
		return imgB, hmB, featB, fmt.Errorf("EnableDetectorCompact: maxPeaks=%d out of range [1, 1024]", maxPeaks)
	}
	var ok bool
	if imgB, ok = s.inputs["image"]; !ok {
		return imgB, hmB, featB, fmt.Errorf("EnableDetectorCompact: missing input %q", "image")
	}
	if hmB, ok = s.outputs["heatmap"]; !ok {
		return imgB, hmB, featB, fmt.Errorf("EnableDetectorCompact: missing output %q", "heatmap")
	}
	if featB, ok = s.outputs["feature"]; !ok {
		return imgB, hmB, featB, fmt.Errorf("EnableDetectorCompact: missing output %q", "feature")
	}
	if len(imgB.shape) != 4 || imgB.shape[0] < 1 || imgB.shape[1] != 3 {
		return imgB, hmB, featB, fmt.Errorf("EnableDetectorCompact: unsupported image shape %v", imgB.shape)
	}
	if len(hmB.shape) != 4 || hmB.shape[0] != imgB.shape[0] || hmB.shape[1] != 10 {
		return imgB, hmB, featB, fmt.Errorf("EnableDetectorCompact: unsupported heatmap shape %v", hmB.shape)
	}
	if len(featB.shape) != 4 || featB.shape[0] != imgB.shape[0] || hmB.shape[2]*hmB.shape[3] != featB.shape[2]*featB.shape[3] {
		return imgB, hmB, featB, fmt.Errorf("EnableDetectorCompact: unsupported feature shape %v", featB.shape)
	}
	return imgB, hmB, featB, nil
}

func (s *Session) allocDetCompactBuffers(inAllocSz, outAllocSz, peakTotalSz uint64) error {
	var err error
	if s.detInDevBuf, err = s.ctx.CreateBuffer(inAllocSz, vk.BufUsageTransferDst|vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0); err != nil {
		return fmt.Errorf("EnableDetectorCompact create in dev buf: %w", err)
	}
	if s.detInStageBuf, err = s.ctx.CreateBuffer(inAllocSz, vk.BufUsageTransferSrc, vk.MemPropHostVisible|vk.MemPropHostCoherent, 0); err != nil {
		return fmt.Errorf("EnableDetectorCompact create in stage buf: %w", err)
	}
	if s.detInStagePtr, err = s.ctx.MapBuffer(s.detInStageBuf); err != nil {
		return err
	}
	lutSlice := unsafe.Slice((*float32)(unsafe.Add(s.detInStagePtr, s.detLUTOff)), 256)
	for i := range 256 {
		lutSlice[i] = float32(i) / 255.0
	}
	upCB, err := s.ctx.AllocCommandBuffer(s.pool)
	if err != nil {
		return err
	}
	if err := s.ctx.BeginCmd(upCB, vk.CmdUsageOneTime); err != nil {
		return err
	}
	s.ctx.CmdCopyBuffer(upCB, s.detInStageBuf, s.detLUTOff, s.detInDevBuf, s.detLUTOff, 256*4)
	s.ctx.CmdBarrierAll(upCB)
	if err := s.ctx.EndCmd(upCB); err != nil {
		return err
	}
	if err := s.ctx.SubmitAndWait(s.queueIdx, upCB); err != nil {
		return fmt.Errorf("EnableDetectorCompact upload LUT: %w", err)
	}
	if s.detPeakDevBuf, err = s.ctx.CreateBuffer(alignUp(peakTotalSz, alignBytes), vk.BufUsageTransferSrc|vk.BufUsageStorage|vk.BufUsageBDA, vk.MemPropDeviceLocal, 0); err != nil {
		return fmt.Errorf("EnableDetectorCompact create peak dev buf: %w", err)
	}
	if s.detOutStageBuf, err = allocHostCachedStage(s.ctx, outAllocSz); err != nil {
		return fmt.Errorf("EnableDetectorCompact create out stage buf: %w", err)
	}
	s.detOutStagePtr, err = s.ctx.MapBuffer(s.detOutStageBuf)
	return err
}

type detCompactIO struct {
	imgB, hmB, featB  ioBinding
	batch, peakSlotSz uint64
}

func (s *Session) recordDetCompactCB(cb *vk.CommandBuffer, prof *GPUProfiler, io detCompactIO) error {
	if prof != nil {
		prof.SetDetail("copyIn[bgr_u8]", 0, s.detInCopySz*2)
	}
	s.ctx.CmdCopyBuffer(cb, s.detInStageBuf, 0, s.detInDevBuf, 0, s.detInCopySz)
	s.ctx.CmdBarrierAll(cb)
	imgTileBytes, hmTileBytes, featTileBytes := io.imgB.byteSize/io.batch, io.hmB.byteSize/io.batch, io.featB.byteSize/io.batch
	for bi := range io.batch {
		if prof != nil {
			prof.SetDetail("unpack_bgr_u8", 0, s.detRawBGRBytes+imgTileBytes)
		}
		upc := spirv.UnpackBGRU8PC{AddrSrcU8: s.detInDevBuf.BDA + bi*s.detRawBGRBytes, AddrDstF32: io.imgB.actBuf.BDA + io.imgB.actOffset + bi*imgTileBytes, AddrLUT: s.detInDevBuf.BDA + s.detLUTOff, NumPix: s.detNumPix}
		s.ctx.CmdBindDispatch(cb, s.pipes.unpackBGRU8, unsafe.Pointer(&upc), uint32(unsafe.Sizeof(upc)), [3]uint32{(s.detNumPix + 255) / 256, 1, 1})
	}
	s.ctx.CmdBarrierCompute(cb)
	if err := s.recordBody(cb, prof); err != nil {
		return err
	}
	s.ctx.CmdBarrierCompute(cb)
	for bi := range io.batch {
		if prof != nil {
			prof.SetDetail("pack_det_peaks", 0, uint64(s.detMapPlane)*4+io.peakSlotSz)
		}
		ppc := spirv.PackDetPeaksPC{
			AddrHeatmap: io.hmB.actBuf.BDA + io.hmB.actOffset + bi*hmTileBytes, AddrFeature: io.featB.actBuf.BDA + io.featB.actOffset + bi*featTileBytes,
			AddrCutOff: s.detInDevBuf.BDA + s.detCutOffOff, AddrOutMeta: s.detPeakDevBuf.BDA + bi*io.peakSlotSz + s.detMetaOff,
			AddrOutIdx: s.detPeakDevBuf.BDA + bi*io.peakSlotSz + s.detIdxOff, AddrOutFeat: s.detPeakDevBuf.BDA + bi*io.peakSlotSz + s.detFeatOff,
			AddrOutReg: s.detPeakDevBuf.BDA + bi*io.peakSlotSz + s.detRegOff, MapPlane: s.detMapPlane, FeatDim: s.detFeatDim, MaxPeaks: s.detCompactMaxPeaks,
		}
		s.ctx.CmdBindDispatch(cb, s.pipes.packDetPeaks, unsafe.Pointer(&ppc), uint32(unsafe.Sizeof(ppc)), [3]uint32{1, 1, 1})
	}
	s.ctx.CmdBarrierAll(cb)
	if prof != nil {
		prof.SetDetail("copyOut[linesep]", 0, io.batch*s.detHMBytes*2)
	}
	lineSepSrcOff := uint64(4) * uint64(s.detMapPlane) * 4
	for bi := range io.batch {
		s.ctx.CmdCopyBuffer(cb, io.hmB.actBuf, io.hmB.actOffset+bi*hmTileBytes+lineSepSrcOff, s.detOutStageBuf, s.detHMStageOff+bi*s.detHMBytes, s.detHMBytes)
	}
	if prof != nil {
		prof.SetDetail("copyOut[peaks]", 0, s.detPeakTotalSz*2)
	}
	s.ctx.CmdCopyBuffer(cb, s.detPeakDevBuf, 0, s.detOutStageBuf, s.detPeakStageOff, s.detPeakTotalSz)
	s.ctx.CmdBarrierAll(cb)
	return nil
}

// EnableDetectorCompact pre-records a compact TextDetector command buffer.
func (s *Session) EnableDetectorCompact(maxPeaks uint32) error {
	imgB, hmB, featB, err := s.validateDetCompactIO(maxPeaks)
	if err != nil {
		return err
	}
	B := uint64(imgB.shape[0])
	numPix, mapPlane, featDim := uint32(imgB.shape[2]*imgB.shape[3]), uint32(hmB.shape[2]*hmB.shape[3]), uint32(featB.shape[1])
	rawBGRBytes := uint64(numPix) * 3
	cutOffOff := alignUp(B*rawBGRBytes, 4)
	inCopySz := cutOffOff + 4
	lutOff := alignUp(inCopySz, alignBytes)
	inAllocSz := alignUp(lutOff+256*4, alignBytes)
	idxOff := alignUp(8, alignBytes)
	featOff := alignUp(idxOff+uint64(maxPeaks)*4, alignBytes)
	regOff := alignUp(featOff+uint64(maxPeaks)*uint64(featDim)*4, alignBytes)
	peakSlotSz := alignUp(regOff+uint64(maxPeaks)*10*4, alignBytes)
	peakTotalSz := B * peakSlotSz
	lineSepBytes := uint64(2) * uint64(mapPlane) * 4
	peakStageOff := alignUp(B*lineSepBytes, alignBytes)

	s.detCompactMaxPeaks, s.detNumPix, s.detMapPlane, s.detFeatDim = maxPeaks, numPix, mapPlane, featDim
	s.detRawBGRBytes, s.detCutOffOff, s.detLUTOff, s.detInCopySz = rawBGRBytes, cutOffOff, lutOff, inCopySz
	s.detHMBytes, s.detHMStageOff, s.detPeakStageOff = lineSepBytes, 0, peakStageOff
	s.detMetaOff, s.detIdxOff, s.detFeatOff, s.detRegOff, s.detPeakTotalSz = 0, idxOff, featOff, regOff, peakTotalSz
	if err := s.allocDetCompactBuffers(inAllocSz, alignUp(peakStageOff+peakTotalSz, alignBytes), peakTotalSz); err != nil {
		return err
	}
	if s.detCompactCB, err = s.ctx.AllocCommandBuffer(s.pool); err != nil {
		return err
	}
	if err := s.ctx.BeginCmd(s.detCompactCB, vk.CmdUsageSimultaneous); err != nil {
		return err
	}
	if err := s.recordDetCompactCB(s.detCompactCB, nil, detCompactIO{imgB: imgB, hmB: hmB, featB: featB, batch: B, peakSlotSz: peakSlotSz}); err != nil {
		return err
	}
	return s.ctx.EndCmd(s.detCompactCB)
}

func (s *Session) detCompactSlotView(bi int) DetectorCompactResult {
	B := uint64(max(1, s.BatchSize))
	peakSlotSz := s.detPeakTotalSz / B
	lineSep := unsafe.Slice((*float32)(unsafe.Add(s.detOutStagePtr, s.detHMStageOff+uint64(bi)*s.detHMBytes)), int(s.detHMBytes/4))
	peakBase := unsafe.Add(s.detOutStagePtr, s.detPeakStageOff+uint64(bi)*peakSlotSz)
	meta := unsafe.Slice((*uint32)(unsafe.Add(peakBase, s.detMetaOff)), 2)
	stored := min(meta[1], s.detCompactMaxPeaks)
	return DetectorCompactResult{
		LineSep:    lineSep,
		TotalPeaks: meta[0],
		PeakIdx:    unsafe.Slice((*uint32)(unsafe.Add(peakBase, s.detIdxOff)), int(stored)),
		PeakFeat:   unsafe.Slice((*float32)(unsafe.Add(peakBase, s.detFeatOff)), int(stored*s.detFeatDim)),
		PeakHM:     unsafe.Slice((*float32)(unsafe.Add(peakBase, s.detRegOff)), int(stored*10)),
	}
}

func (s *Session) detCompactViews() DetectorCompactResult {
	return s.detCompactSlotView(0)
}

func (s *Session) copyDetCompactIn(bgrU8 []byte, cutOff float32) error {
	if uint64(len(bgrU8)) != s.detRawBGRBytes {
		return fmt.Errorf("RunDetectorCompactView: bgrU8 size=%d want=%d", len(bgrU8), s.detRawBGRBytes)
	}
	copy(unsafe.Slice((*byte)(s.detInStagePtr), len(bgrU8)), bgrU8)
	*(*float32)(unsafe.Add(s.detInStagePtr, s.detCutOffOff)) = cutOff
	return nil
}

func (s *Session) copyDetCompactBatchIn(bgrTiles [][]byte, cutOff float32) error {
	B := max(1, s.BatchSize)
	if len(bgrTiles) == 0 || len(bgrTiles) > B {
		return fmt.Errorf("RunDetectorCompactBatchView: got %d tiles, want 1..%d", len(bgrTiles), B)
	}
	for bi := range B {
		src := bgrTiles[0]
		if bi < len(bgrTiles) {
			src = bgrTiles[bi]
		}
		if uint64(len(src)) != s.detRawBGRBytes {
			return fmt.Errorf("RunDetectorCompactBatchView: tile[%d] size=%d want=%d", bi, len(src), s.detRawBGRBytes)
		}
		copy(unsafe.Slice((*byte)(unsafe.Add(s.detInStagePtr, uint64(bi)*s.detRawBGRBytes)), len(src)), src)
	}
	*(*float32)(unsafe.Add(s.detInStagePtr, s.detCutOffOff)) = cutOff
	return nil
}

// RunDetectorCompactBatchView executes the pre-recorded compact batched TextDetector command buffer.
func (s *Session) RunDetectorCompactBatchView(bgrTiles [][]byte, cutOff float32) ([]DetectorCompactResult, error) {
	if s.detCompactCB == nil {
		return nil, fmt.Errorf("EnableDetectorCompact has not been called on this session")
	}
	if err := s.copyDetCompactBatchIn(bgrTiles, cutOff); err != nil {
		return nil, err
	}
	if err := s.ctx.SubmitAndWait(s.queueIdx, s.detCompactCB); err != nil {
		return nil, err
	}
	out := make([]DetectorCompactResult, len(bgrTiles))
	for i := range bgrTiles {
		out[i] = s.detCompactSlotView(i)
	}
	return out, nil
}

// RunDetectorCompactBatchViewProfiled is the GPU-profiled variant of RunDetectorCompactBatchView.
func (s *Session) RunDetectorCompactBatchViewProfiled(prof *GPUProfiler, scope string, bgrTiles [][]byte, cutOff float32) ([]DetectorCompactResult, error) {
	if prof == nil {
		return s.RunDetectorCompactBatchView(bgrTiles, cutOff)
	}
	if s.detCompactCB == nil {
		return nil, fmt.Errorf("EnableDetectorCompact has not been called on this session")
	}
	if s.detCompactProfCB == nil {
		var err error
		if s.detCompactProfCB, err = s.ctx.AllocCommandBuffer(s.pool); err != nil {
			return nil, err
		}
	}
	tCopyIn := time.Now()
	if err := s.copyDetCompactBatchIn(bgrTiles, cutOff); err != nil {
		return nil, err
	}
	prof.RecordCPU(scope, "CopyIn", float64(time.Since(tCopyIn).Nanoseconds())/1000.0)
	prevHook := s.ctx.Hook
	s.ctx.Hook = prof
	defer func() { s.ctx.Hook = prevHook }()

	tRec := time.Now()
	if err := s.ctx.BeginCmd(s.detCompactProfCB, vk.CmdUsageOneTime); err != nil {
		return nil, err
	}
	prof.BeginCB(s.detCompactProfCB, scope)
	B := uint64(max(1, s.BatchSize))
	if err := s.recordDetCompactCB(s.detCompactProfCB, prof, detCompactIO{imgB: s.inputs["image"], hmB: s.outputs["heatmap"], featB: s.outputs["feature"], batch: B, peakSlotSz: s.detPeakTotalSz / B}); err != nil {
		prof.EndCB(s.detCompactProfCB)
		_ = s.ctx.EndCmd(s.detCompactProfCB)
		return nil, err
	}
	prof.EndCB(s.detCompactProfCB)
	if err := s.ctx.EndCmd(s.detCompactProfCB); err != nil {
		return nil, err
	}
	prof.RecordCPU(scope, "RecordCB", float64(time.Since(tRec).Nanoseconds())/1000.0)

	tSub := time.Now()
	if err := s.ctx.SubmitAndWait(s.queueIdx, s.detCompactProfCB); err != nil {
		return nil, err
	}
	prof.RecordCPU(scope, "SubmitWait", float64(time.Since(tSub).Nanoseconds())/1000.0)
	if err := prof.Flush(); err != nil {
		return nil, err
	}
	out := make([]DetectorCompactResult, len(bgrTiles))
	for i := range bgrTiles {
		out[i] = s.detCompactSlotView(i)
	}
	return out, nil
}

// RunDetectorCompactView executes the pre-recorded compact TextDetector command buffer.
func (s *Session) RunDetectorCompactView(bgrU8 []byte, cutOff float32) (DetectorCompactResult, error) {
	if s.detCompactCB == nil {
		return DetectorCompactResult{}, fmt.Errorf("EnableDetectorCompact has not been called on this session")
	}
	if err := s.copyDetCompactIn(bgrU8, cutOff); err != nil {
		return DetectorCompactResult{}, err
	}
	if err := s.ctx.SubmitAndWait(s.queueIdx, s.detCompactCB); err != nil {
		return DetectorCompactResult{}, err
	}
	return s.detCompactViews(), nil
}

// RunDetectorCompactViewProfiled is the GPU-profiled variant of RunDetectorCompactView.
func (s *Session) RunDetectorCompactViewProfiled(prof *GPUProfiler, scope string, bgrU8 []byte, cutOff float32) (DetectorCompactResult, error) {
	res, err := s.RunDetectorCompactBatchViewProfiled(prof, scope, [][]byte{bgrU8}, cutOff)
	if err != nil {
		return DetectorCompactResult{}, err
	}
	return res[0], nil
}
