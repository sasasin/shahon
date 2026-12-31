package spirv

import (
	"math"
	"testing"
	"unsafe"

	"github.com/sasasin/shahon/internal/vk"
)

func buildVecAddSPIRV() []uint32 {
	// push constants: addrA(u64 @0), addrB(u64 @8), addrC(u64 @16), n(u32 @24)
	kb := NewKernelBuilder(64, []uint32{PCTypeU64, PCTypeU64, PCTypeU64, PCTypeU32}, []uint32{0, 8, 16, 24}, false)
	kb.BeginMain(64)

	aPtr := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(0, kb.TU64))
	bPtr := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(1, kb.TU64))
	cPtr := kb.U64ToBuf(kb.PtrBufF32, kb.LoadPC(2, kb.TU64))
	n := kb.LoadPC(3, kb.TU32)
	gid := kb.GIdX()

	cond := kb.BinOp(OpULessThan, kb.TBool, gid, n)
	lblThen := kb.M.NewID()
	lblMerge := kb.M.NewID()
	kb.M.Op(OpSelectionMerge, lblMerge, 0)
	kb.M.Op(OpBranchConditional, cond, lblThen, lblMerge)

	kb.Label(lblThen)
	va := kb.LoadF32(aPtr, gid)
	vb := kb.LoadF32(bPtr, gid)
	kb.StoreF32(cPtr, gid, kb.FAdd(va, vb))
	kb.M.Op(OpBranch, lblMerge)

	kb.Label(lblMerge)
	return kb.EndMain()
}

func TestVecAddSmokeGPU(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping GPU test in -short mode")
	}

	ctx, err := vk.NewContext()
	if err != nil {
		t.Fatalf("vk.NewContext: %v", err)
	}
	defer ctx.Close()

	const n = 1024
	byteSize := uint64(n * 4)
	usage := vk.BufUsageStorage | vk.BufUsageBDA
	mem := vk.MemPropHostVisible | vk.MemPropHostCoherent

	bufA, err := ctx.CreateBuffer(byteSize, usage, mem, 0)
	if err != nil {
		t.Fatalf("CreateBuffer A: %v", err)
	}
	defer ctx.DestroyBuffer(bufA)
	bufB, err := ctx.CreateBuffer(byteSize, usage, mem, 0)
	if err != nil {
		t.Fatalf("CreateBuffer B: %v", err)
	}
	defer ctx.DestroyBuffer(bufB)
	bufC, err := ctx.CreateBuffer(byteSize, usage, mem, 0)
	if err != nil {
		t.Fatalf("CreateBuffer C: %v", err)
	}
	defer ctx.DestroyBuffer(bufC)

	ptrA, err := ctx.MapBuffer(bufA)
	if err != nil {
		t.Fatalf("MapBuffer A: %v", err)
	}
	ptrB, err := ctx.MapBuffer(bufB)
	if err != nil {
		t.Fatalf("MapBuffer B: %v", err)
	}
	ptrC, err := ctx.MapBuffer(bufC)
	if err != nil {
		t.Fatalf("MapBuffer C: %v", err)
	}

	a := unsafe.Slice((*float32)(ptrA), n)
	b := unsafe.Slice((*float32)(ptrB), n)
	c := unsafe.Slice((*float32)(ptrC), n)
	for i := range n {
		a[i] = float32(i)*0.5 - 10.0
		b[i] = float32(n-i) * 0.25
		c[i] = -999
	}

	spv := buildVecAddSPIRV()
	type pushConsts struct {
		A uint64
		B uint64
		C uint64
		N uint32
	}
	pipe, err := ctx.CreateComputePipeline(spv, uint32(unsafe.Sizeof(pushConsts{})), 0)
	if err != nil {
		t.Fatalf("CreateComputePipeline: %v", err)
	}
	defer ctx.DestroyComputePipeline(pipe)

	pool, err := ctx.CreateCommandPool()
	if err != nil {
		t.Fatalf("CreateCommandPool: %v", err)
	}
	defer ctx.DestroyCommandPool(pool)
	cb, err := ctx.AllocCommandBuffer(pool)
	if err != nil {
		t.Fatalf("AllocCommandBuffer: %v", err)
	}

	pc := pushConsts{A: bufA.BDA, B: bufB.BDA, C: bufC.BDA, N: n}
	if err := ctx.BeginCmd(cb, vk.CmdUsageOneTime); err != nil {
		t.Fatalf("BeginCmd: %v", err)
	}
	ctx.CmdBindDispatch(cb, pipe, unsafe.Pointer(&pc), uint32(unsafe.Sizeof(pc)), [3]uint32{(n + 63) / 64, 1, 1})
	if err := ctx.EndCmd(cb); err != nil {
		t.Fatalf("EndCmd: %v", err)
	}
	if err := ctx.SubmitAndWait(0, cb); err != nil {
		t.Fatalf("SubmitAndWait: %v", err)
	}

	for i := range n {
		want := a[i] + b[i]
		if math.Abs(float64(c[i]-want)) > 1e-6 {
			t.Fatalf("mismatch at %d: got %g, want %g", i, c[i], want)
		}
	}
}
