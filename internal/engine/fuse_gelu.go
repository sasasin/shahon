package engine

import (
	"math"

	"github.com/sasasin/shahon/internal/onnx"
)

type geluMatchCtx struct {
	g         *onnx.Graph
	si        *onnx.ShapeInfo
	uses      map[string]int
	consumers map[string][]int
	removed   []bool
}

func (c *geluMatchCtx) singleConsumer(name string) (int, bool) {
	if c.uses[name] != 1 || len(c.consumers[name]) != 1 {
		return -1, false
	}
	return c.consumers[name][0], true
}

func (c *geluMatchCtx) matchPrefix(x string, dIdx int) (eIdx, aIdx int, aOut string, ok bool) {
	d := c.g.Nodes[dIdx]
	if c.removed[dIdx] || d.OpType != "Div" || len(d.Inputs) != 2 || len(d.Outputs) != 1 {
		return 0, 0, "", false
	}
	if d.Inputs[0] != x || !isConstScalarNear(c.si, d.Inputs[1], math.Sqrt2, 1e-4) {
		return 0, 0, "", false
	}
	eIdx, ok = c.singleConsumer(d.Outputs[0])
	if !ok {
		return 0, 0, "", false
	}
	e := c.g.Nodes[eIdx]
	if c.removed[eIdx] || e.OpType != "Erf" || len(e.Inputs) != 1 || len(e.Outputs) != 1 || e.Inputs[0] != d.Outputs[0] {
		return 0, 0, "", false
	}
	eOut := e.Outputs[0]
	aIdx, ok = c.singleConsumer(eOut)
	if !ok {
		return 0, 0, "", false
	}
	a := c.g.Nodes[aIdx]
	if c.removed[aIdx] || a.OpType != "Add" || len(a.Inputs) != 2 || len(a.Outputs) != 1 {
		return 0, 0, "", false
	}
	cOne, okOne := otherInput(a, eOut)
	if !okOne || !isConstScalarNear(c.si, cOne, 1.0, 1e-5) {
		return 0, 0, "", false
	}
	return eIdx, aIdx, a.Outputs[0], true
}

func (c *geluMatchCtx) matchMulPair(x, aOut string, m1Idx int) (m2Idx int, ok bool) {
	m1 := c.g.Nodes[m1Idx]
	if c.removed[m1Idx] || m1.OpType != "Mul" || len(m1.Inputs) != 2 || len(m1.Outputs) != 1 {
		return 0, false
	}
	m1Out := m1.Outputs[0]
	// Case 1: m1 = Mul(x, aOut) -> m2 = Mul(m1Out, 0.5)
	if isCommutativePair(m1, x, aOut) {
		m2Idx, ok = c.singleConsumer(m1Out)
		if !ok {
			return 0, false
		}
		m2 := c.g.Nodes[m2Idx]
		if c.removed[m2Idx] || m2.OpType != "Mul" || len(m2.Inputs) != 2 || len(m2.Outputs) != 1 {
			return 0, false
		}
		cHalf, okH := otherInput(m2, m1Out)
		return m2Idx, okH && isConstScalarNear(c.si, cHalf, 0.5, 1e-5)
	}
	// Case 2: m1 = Mul(aOut, 0.5) -> m2 = Mul(x, m1Out)
	if cHalf, okH := otherInput(m1, aOut); okH && isConstScalarNear(c.si, cHalf, 0.5, 1e-5) {
		m2Idx, ok = c.singleConsumer(m1Out)
		if !ok {
			return 0, false
		}
		m2 := c.g.Nodes[m2Idx]
		if c.removed[m2Idx] || m2.OpType != "Mul" || len(m2.Inputs) != 2 || len(m2.Outputs) != 1 {
			return 0, false
		}
		return m2Idx, isCommutativePair(m2, x, m1Out)
	}
	return 0, false
}

// matchGELUChain checks whether x feeds a 5-node erf GELU pattern:
//
//	d = Div(x, sqrt2) -> e = Erf(d) -> a = Add(e, 1) -> two Muls combining (x, a, 0.5).
func (c *geluMatchCtx) matchGELUChain(x string, dIdx int) (idx [5]int, ok bool) {
	eIdx, aIdx, aOut, ok := c.matchPrefix(x, dIdx)
	if !ok {
		return idx, false
	}
	m1Idx, ok := c.singleConsumer(aOut)
	if !ok {
		return idx, false
	}
	m2Idx, ok := c.matchMulPair(x, aOut, m1Idx)
	if !ok {
		return idx, false
	}
	return [5]int{dIdx, eIdx, aIdx, m1Idx, m2Idx}, true
}

// matchGELUChainAlt checks Case 3: m1 = Mul(x, 0.5) -> m2 = Mul(m1Out, aOut).
func (c *geluMatchCtx) matchGELUChainAlt(x string, dIdx int) (idx [5]int, ok bool) {
	eIdx, aIdx, aOut, ok := c.matchPrefix(x, dIdx)
	if !ok {
		return idx, false
	}
	m2Idx, ok := c.singleConsumer(aOut)
	if !ok {
		return idx, false
	}
	m2 := c.g.Nodes[m2Idx]
	if c.removed[m2Idx] || m2.OpType != "Mul" || len(m2.Inputs) != 2 || len(m2.Outputs) != 1 {
		return idx, false
	}
	m1Out, okM1 := otherInput(m2, aOut)
	if !okM1 || c.uses[m1Out] != 1 {
		return idx, false
	}
	m1Idx := -1
	for _, ci := range c.consumers[x] {
		if !c.removed[ci] && len(c.g.Nodes[ci].Outputs) == 1 && c.g.Nodes[ci].Outputs[0] == m1Out {
			m1Idx = ci
			break
		}
	}
	if m1Idx < 0 {
		return idx, false
	}
	m1 := c.g.Nodes[m1Idx]
	if m1.OpType != "Mul" || len(m1.Inputs) != 2 {
		return idx, false
	}
	cHalf, okH := otherInput(m1, x)
	if !okH || !isConstScalarNear(c.si, cHalf, 0.5, 1e-5) {
		return idx, false
	}
	return [5]int{dIdx, eIdx, aIdx, m1Idx, m2Idx}, true
}

func (c *geluMatchCtx) matchAny(x string, dIdx int) ([5]int, bool) {
	if m, ok := c.matchGELUChain(x, dIdx); ok {
		return m, true
	}
	return c.matchGELUChainAlt(x, dIdx)
}
