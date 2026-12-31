package main

// Temporary ratchet baseline for structural refactoring (removed at hard-lock).
var qualityBaselineFiles = map[string]int{
	"internal/engine/engine.go": 1800,
}

var qualityBaselineFuncs = map[string]funcMetrics{
	"internal/engine/engine.go::(*Session).recordNodes": {Lines: 1746, Cyclo: 499, Cognit: 1189, Depth: 9, Params: 8},
}
