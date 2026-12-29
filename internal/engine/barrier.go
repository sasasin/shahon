package engine

import "github.com/sasasin/ftcn-ocr/internal/vk"

// memRange represents a half-open byte interval [start, end) inside a Vulkan buffer.
type memRange struct {
	buf   *vk.Buffer
	start uint64
	end   uint64
}

func rangeFor(buf *vk.Buffer, off, size uint64, isWt bool) memRange {
	if isWt || buf == nil || size == 0 {
		return memRange{}
	}
	return memRange{buf: buf, start: off, end: off + size}
}

func (r memRange) empty() bool {
	return r.buf == nil || r.end <= r.start
}

func (r memRange) overlaps(o memRange) bool {
	if r.empty() || o.empty() || r.buf != o.buf {
		return false
	}
	return r.start < o.end && o.start < r.end
}

// barrierTracker tracks pending compute reads and writes by buffer byte range
// and emits a compute barrier only on RAW, WAW, or WAR hazards.
type barrierTracker struct {
	reads  []memRange
	writes []memRange
}

func newBarrierTracker() *barrierTracker {
	return &barrierTracker{
		reads:  make([]memRange, 0, 64),
		writes: make([]memRange, 0, 64),
	}
}

func (bt *barrierTracker) needsBarrier(reads, writes []memRange) bool {
	for _, r := range reads {
		if r.empty() {
			continue
		}
		for _, pw := range bt.writes {
			if r.overlaps(pw) {
				return true // RAW
			}
		}
	}
	for _, w := range writes {
		if w.empty() {
			continue
		}
		for _, pw := range bt.writes {
			if w.overlaps(pw) {
				return true // WAW
			}
		}
		for _, pr := range bt.reads {
			if w.overlaps(pr) {
				return true // WAR
			}
		}
	}
	return false
}

// record updates pending read/write sets and returns true if a barrier should be emitted first.
func (bt *barrierTracker) record(reads, writes []memRange) bool {
	need := bt.needsBarrier(reads, writes)
	if need {
		bt.reads = bt.reads[:0]
		bt.writes = bt.writes[:0]
	}
	for _, r := range reads {
		if !r.empty() {
			bt.reads = append(bt.reads, r)
		}
	}
	for _, w := range writes {
		if !w.empty() {
			bt.writes = append(bt.writes, w)
		}
	}
	return need
}

// BeforeDispatch inserts a compute barrier iff the next dispatch hazards with pending accesses.
func (bt *barrierTracker) BeforeDispatch(ctx *vk.Context, cb *vk.CommandBuffer, reads, writes []memRange) {
	if bt.record(reads, writes) {
		ctx.CmdBarrierCompute(cb)
	}
}

// Reset clears all tracked pending accesses (call after an external full barrier such as CmdBarrierAll).
func (bt *barrierTracker) Reset() {
	bt.reads = bt.reads[:0]
	bt.writes = bt.writes[:0]
}
