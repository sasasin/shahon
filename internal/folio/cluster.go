package folio

import (
	"fmt"
	"math"
	"slices"
)

func seqExpectedDiff(ai, aj *candidate, isSpread bool) (diff int, ok bool, stop bool) {
	if ai.meta.pageIdx == aj.meta.pageIdx {
		if !isSpread || ai.sub.subIdx == aj.sub.subIdx {
			return 0, false, false
		}
		return aj.sub.subIdx - ai.sub.subIdx, true, false
	}
	dp := aj.meta.pageIdx - ai.meta.pageIdx
	if dp > 10 {
		return 0, false, true
	}
	if isSpread {
		return dp*2 + (aj.sub.subIdx - ai.sub.subIdx), true, false
	}
	return dp, true, false
}

func seqPairMatches(ai, aj *candidate, isSpread bool) (matched bool, stop bool) {
	if aj.parsed.kind != KindFolio && aj.parsed.kind != KindFolioAndHead {
		return false, false
	}
	expectedDiff, ok, stop := seqExpectedDiff(ai, aj, isSpread)
	if !ok || expectedDiff <= 0 {
		return false, stop
	}
	switch {
	case ai.parsed.folioExact && aj.parsed.folioExact:
		return (ai.parsed.folioNum + expectedDiff) == aj.parsed.folioNum, false
	case ai.parsed.folioExact && !aj.parsed.folioExact:
		return patternMatchesNum(aj.parsed.folioPattern, ai.parsed.folioNum+expectedDiff), false
	case !ai.parsed.folioExact && aj.parsed.folioExact:
		return patternMatchesNum(ai.parsed.folioPattern, aj.parsed.folioNum-expectedDiff), false
	default:
		return false, false
	}
}

func computeSeqMatches(items []*candidate, isSpread bool) int {
	sorted := slices.Clone(items)
	slices.SortFunc(sorted, func(a, b *candidate) int {
		if a.meta.pageIdx != b.meta.pageIdx {
			return a.meta.pageIdx - b.meta.pageIdx
		}
		return a.sub.subIdx - b.sub.subIdx
	})
	matches := 0
	for i := range sorted {
		ai := sorted[i]
		if ai.parsed.kind != KindFolio && ai.parsed.kind != KindFolioAndHead {
			continue
		}
		for j := i + 1; j < len(sorted); j++ {
			m, stop := seqPairMatches(ai, sorted[j], isSpread)
			if stop {
				break
			}
			if m {
				matches++
				break
			}
		}
	}
	return matches
}

func sameClusterEdge(ci, cj *candidate) bool {
	if ci.edge != cj.edge {
		return false
	}
	mi, mj := ci.meta, cj.meta
	if ci.edge == edgeTop || ci.edge == edgeBottom {
		overlap := min(mi.x2, mj.x2)-max(mi.x1, mj.x1) > 0
		return math.Abs(mi.cy-mj.cy) <= 0.04 &&
			(overlap || math.Abs(mi.x1-mj.x1) <= 0.08 || math.Abs(mi.x2-mj.x2) <= 0.08 || math.Abs(mi.cx-mj.cx) <= 0.08)
	}
	overlap := min(mi.y2, mj.y2)-max(mi.y1, mj.y1) > 0
	return math.Abs(mi.cx-mj.cx) <= 0.04 &&
		(overlap || math.Abs(mi.y1-mj.y1) <= 0.08 || math.Abs(mi.y2-mj.y2) <= 0.08 || math.Abs(mi.cy-mj.cy) <= 0.08)
}

func groupCandidates(cands []*candidate) [][]*candidate {
	n := len(cands)
	parent := make([]int, n)
	for i := range parent {
		parent[i] = i
	}
	find := func(x int) int {
		for parent[x] != x {
			parent[x] = parent[parent[x]]
			x = parent[x]
		}
		return x
	}
	for i := range n {
		for j := i + 1; j < n; j++ {
			if sameClusterEdge(cands[i], cands[j]) {
				ra, rb := find(i), find(j)
				if ra != rb {
					parent[ra] = rb
				}
			}
		}
	}
	groups := make(map[int][]*candidate)
	for i, c := range cands {
		r := find(i)
		groups[r] = append(groups[r], c)
	}
	out := make([][]*candidate, 0, len(groups))
	for _, grp := range groups {
		out = append(out, grp)
	}
	return out
}

func computeHeadRepeatRatio(grp []*candidate) float64 {
	slices.SortFunc(grp, func(a, b *candidate) int {
		return a.meta.pageIdx - b.meta.pageIdx
	})
	headCands := make([]*candidate, 0, len(grp))
	for _, c := range grp {
		if (c.parsed.kind == KindHead || c.parsed.kind == KindFolioAndHead) && c.parsed.headText != "" {
			ensureHeadRunes(&c.parsed)
			headCands = append(headCands, c)
		}
	}
	if len(headCands) == 0 {
		return 0
	}
	headMatched := 0
	var levPrev, levCurr []int
	hasNear := func(i int) bool {
		pi, ri := headCands[i].meta.pageIdx, headCands[i].parsed.headRunes
		for j := i + 1; j < len(headCands) && headCands[j].meta.pageIdx-pi <= 15; j++ {
			var dist float64
			dist, levPrev, levCurr = normEditDistRunes(ri, headCands[j].parsed.headRunes, levPrev, levCurr)
			if dist <= 0.35 {
				return true
			}
		}
		for j := i - 1; j >= 0 && pi-headCands[j].meta.pageIdx <= 15; j-- {
			var dist float64
			dist, levPrev, levCurr = normEditDistRunes(ri, headCands[j].parsed.headRunes, levPrev, levCurr)
			if dist <= 0.35 {
				return true
			}
		}
		return false
	}
	for i := range headCands {
		if hasNear(i) {
			headMatched++
		}
	}
	return float64(headMatched) / float64(len(headCands))
}

func buildClusterStats(id int, grp []*candidate) *cluster {
	cl := &cluster{
		id: id, edge: grp[0].edge, cands: grp,
		minX1: 1.0, minY1: 1.0, pageSet: make(map[int]bool), pairID: -1,
	}
	var sumCX, sumCY float64
	sumLen, folioCnt, spreadCnt := 0, 0, 0
	for _, c := range grp {
		c.clusterID = cl.id
		m := c.meta
		cl.minX1, cl.maxX2 = min(cl.minX1, m.x1), max(cl.maxX2, m.x2)
		cl.minY1, cl.maxY2 = min(cl.minY1, m.y1), max(cl.maxY2, m.y2)
		sumCX += m.cx
		sumCY += m.cy
		sumLen += c.parsed.cleanLen
		if !cl.pageSet[m.pageIdx] {
			cl.pageSet[m.pageIdx] = true
			if m.pageIdx%2 == 0 {
				cl.evenCount++
			} else {
				cl.oddCount++
			}
		}
		if c.parsed.kind == KindFolio || c.parsed.kind == KindFolioAndHead {
			folioCnt++
		}
		if c.sub.isSpread {
			spreadCnt++
		}
	}
	cl.meanCX = sumCX / float64(len(grp))
	cl.meanCY = sumCY / float64(len(grp))
	cl.avgLen = float64(sumLen) / float64(len(grp))
	cl.folioRatio = float64(folioCnt) / float64(len(grp))
	cl.seqMatches = computeSeqMatches(grp, spreadCnt*2 >= len(grp))
	cl.headRepeatRatio = computeHeadRepeatRatio(grp)
	return cl
}

func sortClusters(clusters []*cluster) {
	slices.SortFunc(clusters, func(a, b *cluster) int {
		if a.edge != b.edge {
			return int(a.edge - b.edge)
		}
		if a.minY1 != b.minY1 {
			if a.minY1 < b.minY1 {
				return -1
			}
			return 1
		}
		if a.minX1 != b.minX1 {
			if a.minX1 < b.minX1 {
				return -1
			}
			return 1
		}
		return a.id - b.id
	})
	for i, cl := range clusters {
		cl.id = i
		for _, c := range cl.cands {
			c.clusterID = i
		}
	}
}

func isMirrorSymmetric(a, b *cluster) bool {
	if (a.edge == edgeTop && b.edge == edgeTop) || (a.edge == edgeBottom && b.edge == edgeBottom) {
		return math.Abs(a.meanCY-b.meanCY) <= 0.035 && math.Abs((a.meanCX+b.meanCX)-1.0) <= 0.12
	}
	if (a.edge == edgeLeft && b.edge == edgeRight) || (a.edge == edgeRight && b.edge == edgeLeft) {
		return math.Abs(a.meanCY-b.meanCY) <= 0.06 && math.Abs((a.meanCX+b.meanCX)-1.0) <= 0.12
	}
	return false
}

func findBestMirrorPartner(clusters []*cluster, i int) int {
	a := clusters[i]
	bestJ, bestScore := -1, math.MaxFloat64
	for j := i + 1; j < len(clusters); j++ {
		b := clusters[j]
		if b.pairID >= 0 || !isMirrorSymmetric(a, b) {
			continue
		}
		overlap := 0
		for p := range a.pageSet {
			if b.pageSet[p] {
				overlap++
			}
		}
		minSz := min(len(a.pageSet), len(b.pageSet))
		if minSz > 0 && float64(overlap)/float64(minSz) > 0.25 {
			continue
		}
		if score := math.Abs((a.meanCX + b.meanCX) - 1.0); score < bestScore {
			bestScore, bestJ = score, j
		}
	}
	return bestJ
}

func linkMirrorPairs(clusters []*cluster) []int {
	pairSeq := make([]int, len(clusters))
	for i, cl := range clusters {
		pairSeq[i] = cl.seqMatches
	}
	for i, a := range clusters {
		if a.pairID >= 0 {
			continue
		}
		bestJ := findBestMirrorPartner(clusters, i)
		if bestJ < 0 {
			continue
		}
		b := clusters[bestJ]
		a.pairID, b.pairID = b.id, a.id
		combined := append(slices.Clone(a.cands), b.cands...)
		spreadCnt := 0
		for _, c := range combined {
			if c.sub.isSpread {
				spreadCnt++
			}
		}
		sq := computeSeqMatches(combined, spreadCnt*2 >= len(combined))
		pairSeq[i] = max(pairSeq[i], sq)
		pairSeq[bestJ] = max(pairSeq[bestJ], sq)
	}
	return pairSeq
}

func countBodyPages(bodyPages []bool) (total, even, odd int) {
	for pi, isBody := range bodyPages {
		if !isBody {
			continue
		}
		total++
		if pi%2 == 0 {
			even++
		} else {
			odd++
		}
	}
	return total, even, odd
}

func clusterRefPages(cl *cluster, bodyCount, bodyEven, bodyOdd int) int {
	count := len(cl.pageSet)
	if count > 0 {
		if float64(cl.evenCount)/float64(count) >= 0.8 && bodyEven > 0 {
			return bodyEven
		}
		if float64(cl.oddCount)/float64(count) >= 0.8 && bodyOdd > 0 {
			return bodyOdd
		}
	}
	return max(bodyCount, 1)
}

func propagatePairAcceptance(clusters []*cluster, pairSeq []int) {
	for i, cl := range clusters {
		if cl.accepted || cl.pairID < 0 {
			continue
		}
		partner := clusters[cl.pairID]
		if partner.accepted && (cl.folioRatio >= 0.5 || cl.headRepeatRatio >= 0.5) && pairSeq[i] >= 2 {
			cl.accepted = true
			cl.reason = fmt.Sprintf("zone:%s(pair-seq)", zonePosName(cl.edge, cl.meanCX, cl.meanCY))
		}
	}
}

func acceptClusters(clusters []*cluster, pairSeq []int, bodyPages []bool, minPages int) {
	bodyCount, bodyEven, bodyOdd := countBodyPages(bodyPages)
	minP := max(minPages, 3)
	for i, cl := range clusters {
		count := len(cl.pageSet)
		ratio := float64(count) / float64(clusterRefPages(cl, bodyCount, bodyEven, bodyOdd))
		posName := zonePosName(cl.edge, cl.meanCX, cl.meanCY)
		switch {
		case pairSeq[i] >= 2 && cl.folioRatio >= 0.5:
			cl.accepted, cl.reason = true, fmt.Sprintf("zone:%s(seq)", posName)
		case count >= minP && ratio >= 0.25 && cl.folioRatio >= 0.6:
			cl.accepted, cl.reason = true, fmt.Sprintf("zone:%s(folio)", posName)
		case count >= minP && ratio >= 0.25 && cl.headRepeatRatio >= 0.5:
			cl.accepted, cl.reason = true, fmt.Sprintf("zone:%s(repeat)", posName)
		case count >= max(minP, 5) && ratio >= 0.65 && cl.avgLen <= 20 && (cl.folioRatio+cl.headRepeatRatio) >= 0.3:
			cl.accepted, cl.reason = true, fmt.Sprintf("zone:%s(freq)", posName)
		}
	}
	propagatePairAcceptance(clusters, pairSeq)
}

func clusterCandidates(cands []*candidate, totalPages int, bodyPages []bool, minPages int) []*cluster {
	_ = totalPages
	if len(cands) == 0 {
		return nil
	}
	groups := groupCandidates(cands)
	clusters := make([]*cluster, 0, len(groups))
	for _, grp := range groups {
		clusters = append(clusters, buildClusterStats(len(clusters), grp))
	}
	sortClusters(clusters)
	pairSeq := linkMirrorPairs(clusters)
	acceptClusters(clusters, pairSeq, bodyPages, minPages)
	return clusters
}
