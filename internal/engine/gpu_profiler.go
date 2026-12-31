package engine

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
	"sync"

	"github.com/sasasin/shahon/internal/vk"
)

// PipelineStaticStat holds RADV compiler statistics queried via VK_KHR_pipeline_executable_properties.
type PipelineStaticStat struct {
	Name             string
	SubgroupSize     uint32
	SGPRs            int64
	VGPRs            int64
	SpilledSGPRs     int64
	SpilledVGPRs     int64
	CodeSize         int64
	LDSSize          int64
	ScratchSize      int64
	SubgroupsPerSIMD int64
	Instructions     int64
	VALU             int64
	SALU             int64
	VMEM             int64
	SMEM             int64
	VOPD             int64
	Latency          int64
	InvThroughput    int64
}

// CollectStaticStats queries RADV compiler statistics for all pipelines created by NewPipelines.
// Requires ctx.SetCapturePipelineStats(true) before calling NewPipelines(ctx).
func (p *Pipelines) CollectStaticStats() ([]PipelineStaticStat, error) {
	if p == nil || p.ctx == nil || !p.ctx.Info.HasPipelineExecProps {
		return nil, fmt.Errorf("VK_KHR_pipeline_executable_properties unavailable")
	}
	out := make([]PipelineStaticStat, 0, len(p.named))
	for _, pipe := range p.named {
		if pipe == nil || pipe.Handle == 0 {
			continue
		}
		raw, sgSize, err := p.ctx.GetPipelineStats(pipe)
		if err != nil {
			return nil, fmt.Errorf("get pipeline stats for %s: %w", pipe.Name, err)
		}
		st := PipelineStaticStat{
			Name:         pipe.Name,
			SubgroupSize: sgSize,
		}
		for _, s := range raw {
			v := int64(s.ValueFloat())
			switch s.Name {
			case "SGPRs":
				st.SGPRs = v
			case "VGPRs":
				st.VGPRs = v
			case "Spilled SGPRs":
				st.SpilledSGPRs = v
			case "Spilled VGPRs":
				st.SpilledVGPRs = v
			case "Code size":
				st.CodeSize = v
			case "LDS size":
				st.LDSSize = v
			case "Scratch size":
				st.ScratchSize = v
			case "Subgroups per SIMD", "Max Waves":
				st.SubgroupsPerSIMD = v
			case "Instructions":
				st.Instructions = v
			case "VALU":
				st.VALU = v
			case "SALU":
				st.SALU = v
			case "VMEM":
				st.VMEM = v
			case "SMEM":
				st.SMEM = v
			case "VOPD":
				st.VOPD = v
			case "Latency":
				st.Latency = v
			case "Inverse Throughput":
				st.InvThroughput = v
			}
		}
		out = append(out, st)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out, nil
}

// FormatPipelineStatsTable formats RADV static pipeline statistics with L0-I$ (>32KB) and spill warnings.
func FormatPipelineStatsTable(stats []PipelineStaticStat) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%-16s %4s %4s %5s %7s %6s %4s %5s %5s %5s %5s %5s %s\n",
		"Pipeline", "SGPR", "VGPR", "Spill", "CodeB", "LDSB", "W/SM", "Instr", "VALU", "VMEM", "SMEM", "VOPD", "Flags")
	fmt.Fprintf(&b, "%s\n", strings.Repeat("-", 102))
	for _, s := range stats {
		var flags []string
		if s.SpilledSGPRs > 0 || s.SpilledVGPRs > 0 || s.ScratchSize > 0 {
			flags = append(flags, fmt.Sprintf("SPILL(S=%d,V=%d,Scr=%d)", s.SpilledSGPRs, s.SpilledVGPRs, s.ScratchSize))
		}
		if s.CodeSize > 32768 {
			flags = append(flags, "L0I$>32KB")
		}
		if s.VGPRs > 128 && s.SubgroupsPerSIMD <= 4 {
			flags = append(flags, "LOW_OCC")
		}
		fmt.Fprintf(&b, "%-16s %4d %4d %5d %7d %6d %4d %5d %5d %5d %5d %5d %s\n",
			s.Name, s.SGPRs, s.VGPRs, s.SpilledSGPRs+s.SpilledVGPRs, s.CodeSize, s.LDSSize,
			s.SubgroupsPerSIMD, s.Instructions, s.VALU, s.VMEM, s.SMEM, s.VOPD, strings.Join(flags, ","))
	}
	return b.String()
}

// KernelAgg holds aggregated GPU timing metrics for a single kernel.
type KernelAgg struct {
	Name       string
	Calls      int64
	TotalUS    float64
	MinUS      float64
	MaxUS      float64
	TotalWGs   int64
	TotalFLOPs uint64
	TotalBytes uint64
}

// DetailAgg holds aggregated GPU timing metrics for a (scope, kernel, shape) tuple.
type DetailAgg struct {
	Scope      string
	Kernel     string
	Detail     string
	Calls      int64
	TotalUS    float64
	MinUS      float64
	MaxUS      float64
	TotalWGs   int64
	TotalFLOPs uint64
	TotalBytes uint64
}

// ScopeAgg holds aggregated GPU timing metrics per execution scope (e.g. TextDetector).
type ScopeAgg struct {
	Scope      string
	Dispatches int64
	TotalUS    float64
	TotalFLOPs uint64
	TotalBytes uint64
}

// CPUAgg holds aggregated CPU / synchronization wall-time metrics.
type CPUAgg struct {
	Scope   string
	Name    string
	Calls   int64
	TotalUS float64
	MinUS   float64
	MaxUS   float64
}

type pendingDispatch struct {
	name       string
	scope      string
	detail     string
	gx, gy, gz uint32
	startQ     uint32
	endQ       uint32
	flops      uint64
	bytes      uint64
	isCopy     bool
}

type pendingCBSpan struct {
	scope  string
	firstQ uint32
	lastQ  uint32
}

type chromeTraceEvent struct {
	Name string         `json:"name"`
	Cat  string         `json:"cat"`
	Ph   string         `json:"ph"`
	Ts   float64        `json:"ts"`
	Dur  float64        `json:"dur"`
	Pid  int            `json:"pid"`
	Tid  int            `json:"tid"`
	Args map[string]any `json:"args,omitempty"`
}

// GPUProfiler is a 10 ns-precision Vulkan dispatch timestamp profiler and RGP debug-label emitter.
// It implements vk.DispatchHook with zero overhead when not attached (ctx.Hook == nil).
type GPUProfiler struct {
	mu           sync.Mutex
	ctx          *vk.Context
	qp           *vk.QueryPool
	maxQueries   uint32
	periodNS     float64
	emitLabels   bool
	traceEnabled bool

	needsReset bool
	nextQ      uint32
	activeCB   *vk.CommandBuffer
	curScope   string
	curDetail  string
	curFLOPs   uint64
	curBytes   uint64
	hasPrevTS  bool
	prevTSQ    uint32
	cbStartQ   uint32
	hasCBStart bool
	overflowed bool
	flushCount int64

	pending []pendingDispatch
	cbSpans []pendingCBSpan

	byKernel      map[string]*KernelAgg
	byDetail      map[string]*DetailAgg
	byScope       map[string]*ScopeAgg
	byCPU         map[string]*CPUAgg
	totalGPUUS    float64
	totalCBWallUS float64
	totalWallMS   float64
	totalFLOPs    uint64
	totalBytes    uint64
	totalBarriers int64
	totalCBs      int64

	baseGPUTick uint64
	hasBaseTick bool
	lastGPUTick uint64
	hasLastTick bool
	traceEvents []chromeTraceEvent
}

// NewGPUProfiler allocates a Vulkan timestamp QueryPool for dispatch-level profiling.
func NewGPUProfiler(ctx *vk.Context, maxQueries uint32) (*GPUProfiler, error) {
	if maxQueries == 0 {
		maxQueries = 32768
	}
	qp, err := ctx.CreateTimestampPool(maxQueries)
	if err != nil {
		return nil, err
	}
	return &GPUProfiler{
		ctx:        ctx,
		qp:         qp,
		maxQueries: maxQueries,
		periodNS:   float64(ctx.Info.TimestampPeriodNS),
		emitLabels: ctx.Info.HasDebugUtils,
		needsReset: true,
		byKernel:   make(map[string]*KernelAgg),
		byDetail:   make(map[string]*DetailAgg),
		byScope:    make(map[string]*ScopeAgg),
		byCPU:      make(map[string]*CPUAgg),
	}, nil
}

func (p *GPUProfiler) Close() {
	if p == nil {
		return
	}
	if p.ctx != nil && p.ctx.Hook == p {
		p.ctx.Hook = nil
	}
	if p.ctx != nil && p.qp != nil {
		p.ctx.DestroyQueryPool(p.qp)
		p.qp = nil
	}
}

func (p *GPUProfiler) EnableTrace(enable bool) {
	if p == nil {
		return
	}
	p.mu.Lock()
	p.traceEnabled = enable
	p.mu.Unlock()
}

func (p *GPUProfiler) Overflowed() bool {
	if p == nil {
		return false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.overflowed
}

func (p *GPUProfiler) Reset() {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.pending = p.pending[:0]
	p.cbSpans = p.cbSpans[:0]
	p.byKernel = make(map[string]*KernelAgg)
	p.byDetail = make(map[string]*DetailAgg)
	p.byScope = make(map[string]*ScopeAgg)
	p.byCPU = make(map[string]*CPUAgg)
	p.totalGPUUS = 0
	p.totalCBWallUS = 0
	p.totalWallMS = 0
	p.hasBaseTick = false
	p.baseGPUTick = 0
	p.hasLastTick = false
	p.lastGPUTick = 0
	p.totalFLOPs = 0
	p.totalBytes = 0
	p.totalBarriers = 0
	p.totalCBs = 0
	p.overflowed = false
	p.flushCount = 0
	p.hasBaseTick = false
	p.traceEvents = p.traceEvents[:0]
	p.needsReset = true
	p.nextQ = 0
	p.activeCB = nil
	p.curDetail = ""
	p.curFLOPs = 0
	p.curBytes = 0
	p.hasPrevTS = false
	p.hasCBStart = false
}

// SetDetail attaches shape description and roofline FLOPs/bytes to the next dispatch or copy.
func (p *GPUProfiler) SetDetail(detail string, flops uint64, byteCount uint64) {
	if p == nil {
		return
	}
	p.mu.Lock()
	p.curDetail = detail
	p.curFLOPs = flops
	p.curBytes = byteCount
	p.mu.Unlock()
}

// BeginCB starts timestamp recording on cb after vkBeginCommandBuffer.
func (p *GPUProfiler) BeginCB(cb *vk.CommandBuffer, scope string) {
	if p == nil || cb == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	p.activeCB = cb
	p.curScope = scope
	p.curDetail = ""
	p.curFLOPs = 0
	p.curBytes = 0
	p.hasPrevTS = false
	p.hasCBStart = false
	if p.needsReset {
		p.ctx.CmdResetQueries(cb, p.qp, 0, p.maxQueries)
		p.needsReset = false
		p.nextQ = 0
	}
	if p.nextQ+2 <= p.maxQueries {
		q := p.nextQ
		p.nextQ++
		p.ctx.CmdWriteTimestamp(cb, vk.StageTopOfPipe, p.qp, q)
		p.prevTSQ = q
		p.hasPrevTS = true
		p.cbStartQ = q
		p.hasCBStart = true
	} else {
		p.overflowed = true
	}
	if p.emitLabels {
		p.ctx.CmdBeginLabel(cb, scope, 0.2, 0.6, 0.9)
	}
}

// EndCB closes timestamp recording on cb right before vkEndCommandBuffer.
func (p *GPUProfiler) EndCB(cb *vk.CommandBuffer) {
	if p == nil || cb == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.activeCB != cb {
		return
	}
	if p.emitLabels {
		p.ctx.CmdEndLabel(cb)
	}
	if p.hasCBStart && p.hasPrevTS {
		p.cbSpans = append(p.cbSpans, pendingCBSpan{
			scope:  p.curScope,
			firstQ: p.cbStartQ,
			lastQ:  p.prevTSQ,
		})
	}
	p.totalCBs++
	p.activeCB = nil
	p.hasPrevTS = false
	p.hasCBStart = false
	p.curDetail = ""
	p.curFLOPs = 0
	p.curBytes = 0
}

// BeforeDispatch implements vk.DispatchHook.
func (p *GPUProfiler) BeforeDispatch(cb *vk.CommandBuffer, pipe *vk.ComputePipeline, gx, gy, gz uint32) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.activeCB != cb {
		return
	}
	name := "unnamed"
	if pipe != nil && pipe.Name != "" {
		name = pipe.Name
	}
	if p.emitLabels {
		p.ctx.CmdBeginLabel(cb, name, 0.9, 0.5, 0.1)
	}
	if !p.hasPrevTS {
		if p.nextQ+2 <= p.maxQueries {
			q := p.nextQ
			p.nextQ++
			p.ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, p.qp, q)
			p.prevTSQ = q
			p.hasPrevTS = true
		} else {
			p.overflowed = true
		}
	}
}

// AfterDispatch implements vk.DispatchHook.
func (p *GPUProfiler) AfterDispatch(cb *vk.CommandBuffer, pipe *vk.ComputePipeline, gx, gy, gz uint32) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.activeCB != cb {
		return
	}
	if p.emitLabels {
		p.ctx.CmdEndLabel(cb)
	}
	if !p.hasPrevTS || p.nextQ >= p.maxQueries {
		p.overflowed = true
		p.curDetail = ""
		p.curFLOPs = 0
		p.curBytes = 0
		return
	}
	startQ := p.prevTSQ
	endQ := p.nextQ
	p.nextQ++
	p.ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, p.qp, endQ)
	p.prevTSQ = endQ
	p.hasPrevTS = true

	name := "unnamed"
	if pipe != nil && pipe.Name != "" {
		name = pipe.Name
	}
	p.pending = append(p.pending, pendingDispatch{
		name:   name,
		scope:  p.curScope,
		detail: p.curDetail,
		gx:     gx,
		gy:     gy,
		gz:     gz,
		startQ: startQ,
		endQ:   endQ,
		flops:  p.curFLOPs,
		bytes:  p.curBytes,
	})
	p.curDetail = ""
	p.curFLOPs = 0
	p.curBytes = 0
}

// OnBarrier implements vk.DispatchHook.
func (p *GPUProfiler) OnBarrier(cb *vk.CommandBuffer) {
	p.mu.Lock()
	if p.activeCB == cb {
		p.totalBarriers++
	}
	p.mu.Unlock()
}

// OnCopyBuffer implements vk.DispatchHook.
func (p *GPUProfiler) OnCopyBuffer(cb *vk.CommandBuffer, size uint64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.activeCB != cb {
		return
	}
	if !p.hasPrevTS || p.nextQ >= p.maxQueries {
		p.overflowed = true
		p.curDetail = ""
		p.curFLOPs = 0
		p.curBytes = 0
		return
	}
	startQ := p.prevTSQ
	endQ := p.nextQ
	p.nextQ++
	p.ctx.CmdWriteTimestamp(cb, vk.StageBottomOfPipe, p.qp, endQ)
	p.prevTSQ = endQ
	p.hasPrevTS = true

	detail := p.curDetail
	if detail == "" {
		detail = fmt.Sprintf("copy[%dB]", size)
	}
	bytes := p.curBytes
	if bytes == 0 {
		bytes = size * 2 // read + write
	}
	p.pending = append(p.pending, pendingDispatch{
		name:   "vkCmdCopyBuffer",
		scope:  p.curScope,
		detail: detail,
		startQ: startQ,
		endQ:   endQ,
		bytes:  bytes,
		isCopy: true,
	})
	p.curDetail = ""
	p.curFLOPs = 0
	p.curBytes = 0
}

func (p *GPUProfiler) recordPendingDispatch(d pendingDispatch, ts []uint64, usPerTick float64) {
	if int(d.endQ) >= len(ts) || int(d.startQ) >= len(ts) {
		return
	}
	var dt float64
	if ts[d.endQ] >= ts[d.startQ] {
		dt = float64(ts[d.endQ]-ts[d.startQ]) * usPerTick
	}
	p.totalGPUUS += dt
	p.totalFLOPs += d.flops
	p.totalBytes += d.bytes
	wgs := int64(d.gx) * int64(d.gy) * int64(d.gz)

	ko := p.byKernel[d.name]
	if ko == nil {
		ko = &KernelAgg{Name: d.name, MinUS: math.MaxFloat64}
		p.byKernel[d.name] = ko
	}
	ko.Calls++
	ko.TotalUS += dt
	ko.MinUS, ko.MaxUS = min(ko.MinUS, dt), max(ko.MaxUS, dt)
	ko.TotalWGs, ko.TotalFLOPs, ko.TotalBytes = ko.TotalWGs+wgs, ko.TotalFLOPs+d.flops, ko.TotalBytes+d.bytes

	det := d.detail
	if det == "" {
		det = "-"
	}
	dk := d.scope + "|" + d.name + "|" + det
	da := p.byDetail[dk]
	if da == nil {
		da = &DetailAgg{Scope: d.scope, Kernel: d.name, Detail: det, MinUS: math.MaxFloat64}
		p.byDetail[dk] = da
	}
	da.Calls++
	da.TotalUS += dt
	da.MinUS, da.MaxUS = min(da.MinUS, dt), max(da.MaxUS, dt)
	da.TotalWGs, da.TotalFLOPs, da.TotalBytes = da.TotalWGs+wgs, da.TotalFLOPs+d.flops, da.TotalBytes+d.bytes

	sa := p.byScope[d.scope]
	if sa == nil {
		sa = &ScopeAgg{Scope: d.scope}
		p.byScope[d.scope] = sa
	}
	sa.Dispatches++
	sa.TotalUS += dt
	sa.TotalFLOPs += d.flops
	sa.TotalBytes += d.bytes

	if p.traceEnabled && len(p.traceEvents) < 200000 {
		p.traceEvents = append(p.traceEvents, chromeTraceEvent{
			Name: d.name, Cat: d.scope, Ph: "X",
			Ts:  float64(ts[d.startQ]-p.baseGPUTick) * usPerTick,
			Dur: dt, Pid: 1, Tid: 1,
			Args: map[string]any{"shape": det, "grid": fmt.Sprintf("%dx%dx%d", d.gx, d.gy, d.gz), "flops": d.flops, "bytes": d.bytes},
		})
	}
}

// Flush reads back completed timestamps and resets the query pool slot cursor.
// Caller MUST ensure all command buffers recorded since last Flush have finished on GPU.
func (p *GPUProfiler) Flush() error {
	if p == nil {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.nextQ == 0 {
		p.pending, p.cbSpans = p.pending[:0], p.cbSpans[:0]
		return nil
	}
	ts, err := p.ctx.GetTimestamps(p.qp, 0, p.nextQ)
	if err != nil {
		p.pending, p.cbSpans, p.nextQ, p.needsReset = p.pending[:0], p.cbSpans[:0], 0, true
		return err
	}
	if !p.hasBaseTick && len(ts) > 0 {
		p.baseGPUTick, p.hasBaseTick = ts[0], true
	}
	usPerTick := p.periodNS / 1000.0
	for _, d := range p.pending {
		p.recordPendingDispatch(d, ts, usPerTick)
	}
	for _, sp := range p.cbSpans {
		if int(sp.lastQ) < len(ts) && int(sp.firstQ) < len(ts) && ts[sp.lastQ] >= ts[sp.firstQ] {
			p.totalCBWallUS += float64(ts[sp.lastQ]-ts[sp.firstQ]) * usPerTick
			if !p.hasLastTick || ts[sp.lastQ] > p.lastGPUTick {
				p.lastGPUTick, p.hasLastTick = ts[sp.lastQ], true
			}
		}
	}
	p.pending, p.cbSpans, p.nextQ, p.needsReset = p.pending[:0], p.cbSpans[:0], 0, true
	p.flushCount++
	return nil
}

// RecordCPU records a CPU-side or wait-side timing interval in microseconds.
func (p *GPUProfiler) RecordCPU(scope, name string, durUS float64) {
	if p == nil {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	key := scope + "|" + name
	ca := p.byCPU[key]
	if ca == nil {
		ca = &CPUAgg{Scope: scope, Name: name, MinUS: math.MaxFloat64}
		p.byCPU[key] = ca
	}
	ca.Calls++
	ca.TotalUS += durUS
	if durUS < ca.MinUS {
		ca.MinUS = durUS
	}
	if durUS > ca.MaxUS {
		ca.MaxUS = durUS
	}
}

func (p *GPUProfiler) SetWallMS(wallMS float64) {
	if p == nil {
		return
	}
	p.mu.Lock()
	p.totalWallMS = wallMS
	p.mu.Unlock()
}

func (p *GPUProfiler) KernelStats() []KernelAgg {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]KernelAgg, 0, len(p.byKernel))
	for _, v := range p.byKernel {
		out = append(out, *v)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].TotalUS > out[j].TotalUS })
	return out
}

func (p *GPUProfiler) DetailStats() []DetailAgg {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]DetailAgg, 0, len(p.byDetail))
	for _, v := range p.byDetail {
		out = append(out, *v)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].TotalUS > out[j].TotalUS })
	return out
}

func (p *GPUProfiler) ScopeStats() []ScopeAgg {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]ScopeAgg, 0, len(p.byScope))
	for _, v := range p.byScope {
		out = append(out, *v)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].TotalUS > out[j].TotalUS })
	return out
}

func (p *GPUProfiler) CPUStats() []CPUAgg {
	p.mu.Lock()
	defer p.mu.Unlock()
	out := make([]CPUAgg, 0, len(p.byCPU))
	for _, v := range p.byCPU {
		out = append(out, *v)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].TotalUS > out[j].TotalUS })
	return out
}

func writeKernelSummary(b *strings.Builder, kernels []KernelAgg, totGPU float64, topN int) {
	fmt.Fprintf(b, "\n[Top %d Kernels (Aggregated)]\n", topN)
	fmt.Fprintf(b, "%-16s %6s %9s %6s %8s %8s %8s %7s %8s %8s\n",
		"Kernel", "Calls", "GPU_ms", "Share", "Avg_us", "Min_us", "Max_us", "AvgWGs", "TFLOPS", "GB/s")
	for i, k := range kernels {
		if i >= topN {
			break
		}
		pct, tf, gb := 0.0, 0.0, 0.0
		if totGPU > 0 {
			pct = 100.0 * (k.TotalUS / 1000.0) / totGPU
		}
		if k.TotalUS > 0 {
			tf = (float64(k.TotalFLOPs) / 1e12) / (k.TotalUS / 1e6)
			gb = (float64(k.TotalBytes) / 1e9) / (k.TotalUS / 1e6)
		}
		fmt.Fprintf(b, "%-16s %6d %9.2f %5.1f%% %8.1f %8.1f %8.1f %7.0f %8.2f %8.1f\n",
			k.Name, k.Calls, k.TotalUS/1000.0, pct, k.TotalUS/float64(k.Calls), k.MinUS, k.MaxUS, float64(k.TotalWGs)/float64(k.Calls), tf, gb)
	}
}

func writeDetailSummary(b *strings.Builder, details []DetailAgg, totGPU float64) {
	fmt.Fprintf(b, "\n[Top 25 Hotspots (Scope x Kernel x Shape)]\n")
	fmt.Fprintf(b, "%-18s %-15s %-30s %5s %8s %6s %7s %8s %7s %7s\n",
		"Scope", "Kernel", "Shape", "Calls", "GPU_ms", "Share", "Avg_us", "GFLOPs", "TFLOPS", "GB/s")
	for i, d := range details {
		if i >= 25 {
			break
		}
		pct, tf, gb := 0.0, 0.0, 0.0
		if totGPU > 0 {
			pct = 100.0 * (d.TotalUS / 1000.0) / totGPU
		}
		if d.TotalUS > 0 {
			tf = (float64(d.TotalFLOPs) / 1e12) / (d.TotalUS / 1e6)
			gb = (float64(d.TotalBytes) / 1e9) / (d.TotalUS / 1e6)
		}
		fmt.Fprintf(b, "%-18s %-15s %-30s %5d %8.2f %5.1f%% %7.1f %8.2f %7.2f %7.1f\n",
			d.Scope, d.Kernel, d.Detail, d.Calls, d.TotalUS/1000.0, pct, d.TotalUS/float64(d.Calls), float64(d.TotalFLOPs)/1e9, tf, gb)
	}
}

// FormatSummary renders dispatch timings, per-shape roofline metrics, and CPU/sync breakdowns.
func (p *GPUProfiler) FormatSummary(title string, topN int) string {
	if topN <= 0 {
		topN = 25
	}
	scopes, kernels, details, cpus := p.ScopeStats(), p.KernelStats(), p.DetailStats(), p.CPUStats()
	p.mu.Lock()
	totGPU, totCBWall, wallMS := p.totalGPUUS/1000.0, p.totalCBWallUS/1000.0, p.totalWallMS
	totFLOPs, totBytes, barriers, cbs, ovf := p.totalFLOPs, p.totalBytes, p.totalBarriers, p.totalCBs, p.overflowed
	timelineMS := 0.0
	if p.hasBaseTick && p.hasLastTick && p.lastGPUTick >= p.baseGPUTick {
		timelineMS = float64(p.lastGPUTick-p.baseGPUTick) * (p.periodNS / 1e6)
	}
	p.mu.Unlock()

	var b strings.Builder
	fmt.Fprintf(&b, "=== GPU Profile: %s ===\n", title)
	gpuUtil, effTFLOPS := 0.0, 0.0
	if wallMS > 0 {
		gpuUtil = 100.0 * totGPU / wallMS
	}
	if totGPU > 0 {
		effTFLOPS = (float64(totFLOPs) / 1e12) / (totGPU / 1000.0)
	}
	fmt.Fprintf(&b, "Wall=%.2f ms | GPU_DispatchSum=%.2f ms | GPU_CBWall=%.2f ms | GPU/Wall=%.1f%% | CBs=%d | Barriers=%d | GFLOPs=%.2f | Eff_TFLOPS=%.2f | Bytes=%.1f MB | Overflow=%v\n",
		wallMS, totGPU, totCBWall, gpuUtil, cbs, barriers, float64(totFLOPs)/1e9, effTFLOPS, float64(totBytes)/1e6, ovf)
	if timelineMS > 0 && cbs > 1 {
		gapMS := max(0, timelineMS-totCBWall)
		fmt.Fprintf(&b, "GPU_Timeline=%.2f ms | InterCB_Gap=%.2f ms (%.1f%% active) | AvgGap=%.2f ms/CB\n",
			timelineMS, gapMS, 100.0*totCBWall/timelineMS, gapMS/float64(cbs-1))
	}
	fmt.Fprintf(&b, "\n[By Scope]\n%-20s %7s %9s %6s %9s %8s\n", "Scope", "Disps", "GPU_ms", "Share", "GFLOPs", "TFLOPS")
	for _, s := range scopes {
		pct, tf := 0.0, 0.0
		if totGPU > 0 {
			pct = 100.0 * (s.TotalUS / 1000.0) / totGPU
		}
		if s.TotalUS > 0 {
			tf = (float64(s.TotalFLOPs) / 1e12) / (s.TotalUS / 1e6)
		}
		fmt.Fprintf(&b, "%-20s %7d %9.2f %5.1f%% %9.2f %8.2f\n", s.Scope, s.Dispatches, s.TotalUS/1000.0, pct, float64(s.TotalFLOPs)/1e9, tf)
	}
	writeKernelSummary(&b, kernels, totGPU, topN)
	writeDetailSummary(&b, details, totGPU)
	if len(cpus) > 0 {
		fmt.Fprintf(&b, "\n[CPU / Sync Events]\n%-20s %-24s %6s %9s %8s %8s\n", "Scope", "Event", "Calls", "Total_ms", "Avg_us", "Max_us")
		for _, c := range cpus {
			fmt.Fprintf(&b, "%-20s %-24s %6d %9.2f %8.1f %8.1f\n", c.Scope, c.Name, c.Calls, c.TotalUS/1000.0, c.TotalUS/float64(c.Calls), c.MaxUS)
		}
	}
	return b.String()
}

// WriteChromeTrace writes recorded GPU dispatch events in Chrome Trace / Perfetto JSON format.
func (p *GPUProfiler) WriteChromeTrace(path string) error {
	p.mu.Lock()
	ev := make([]chromeTraceEvent, len(p.traceEvents))
	copy(ev, p.traceEvents)
	p.mu.Unlock()
	payload := map[string]any{
		"traceEvents":     ev,
		"displayTimeUnit": "ms",
	}
	data, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}
