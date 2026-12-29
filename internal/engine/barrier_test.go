package engine

import (
	"testing"

	"github.com/sasasin/ftcn-ocr/internal/vk"
)

func TestBarrierTracker(t *testing.T) {
	act := &vk.Buffer{Handle: 1}
	scr := &vk.Buffer{Handle: 2}
	wt := &vk.Buffer{Handle: 3}

	bt := newBarrierTracker()

	// Initial write needs no barrier.
	if bt.record([]memRange{rangeFor(wt, 0, 1024, true)}, []memRange{rangeFor(act, 0, 256, false)}) {
		t.Fatal("first dispatch should not need barrier")
	}
	// Disjoint write in same buffer or different buffer needs no barrier.
	if bt.record(nil, []memRange{rangeFor(act, 256, 256, false), rangeFor(scr, 0, 512, false)}) {
		t.Fatal("disjoint writes should not need barrier")
	}
	// Reading read-only weights never triggers a barrier even after another op read weights.
	if bt.record([]memRange{rangeFor(wt, 0, 1024, true)}, []memRange{rangeFor(act, 512, 256, false)}) {
		t.Fatal("read-only weights should be ignored")
	}
	// RAW hazard on act[0..256).
	if !bt.record([]memRange{rangeFor(act, 128, 64, false)}, []memRange{rangeFor(act, 1024, 256, false)}) {
		t.Fatal("expected RAW barrier on act[128..192)")
	}
	// After barrier, reading act[1024..1280) triggers RAW; writing act[128..192) triggers WAR.
	if !bt.record(nil, []memRange{rangeFor(act, 128, 64, false)}) {
		t.Fatal("expected WAR barrier on act[128..192)")
	}
	// WAW hazard on act[128..192).
	if !bt.record(nil, []memRange{rangeFor(act, 160, 64, false)}) {
		t.Fatal("expected WAW barrier on act[160..224)")
	}
	// Reset clears all pending state.
	bt.Reset()
	if bt.record([]memRange{rangeFor(act, 160, 64, false)}, nil) {
		t.Fatal("expected no barrier after Reset")
	}
}
