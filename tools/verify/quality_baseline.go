package main

// Temporary ratchet baseline for structural refactoring (removed at hard-lock).
var qualityBaselineFiles = map[string]int{
	"internal/engine/engine.go": 4457,
	"internal/engine/fuse.go":   1413,
}

var qualityBaselineFuncs = map[string]funcMetrics{
	"internal/engine/engine.go::(*Session).EnableDetectorCompact":   {Lines: 170, Cyclo: 32, Cognit: 29, Depth: 1, Params: 1},
	"internal/engine/engine.go::(*Session).initExecutionResources":  {Lines: 140, Cyclo: 23, Cognit: 28, Depth: 2, Params: 1},
	"internal/engine/engine.go::(*Session).recordNodes":             {Lines: 1746, Cyclo: 499, Cognit: 1189, Depth: 9, Params: 8},
	"internal/engine/engine.go::LoadSessionWithBatchOnQueue":        {Lines: 798, Cyclo: 239, Cognit: 485, Depth: 8, Params: 5},
	"internal/engine/engine.go::NewPipelines":                       {Lines: 303, Cyclo: 25, Cognit: 31, Depth: 3, Params: 1},
	"internal/engine/engine.go::chooseConv3x3Plan":                  {Lines: 37, Cyclo: 26, Cognit: 20, Depth: 2, Params: 3},
	"internal/engine/engine.go::planConcatZeroCopy":                 {Lines: 97, Cyclo: 37, Cognit: 78, Depth: 7, Params: 6},
	"internal/engine/f16_plan.go::planTensorF16":                    {Lines: 364, Cyclo: 182, Cognit: 417, Depth: 8, Params: 4},
	"internal/engine/fuse.go::FuseGraph":                            {Lines: 1087, Cyclo: 459, Cognit: 597, Depth: 6, Params: 2},
	"internal/engine/fuse.go::matchGELUChain":                       {Lines: 88, Cyclo: 46, Cognit: 38, Depth: 2, Params: 7},
	"internal/engine/fuse.go::matchGELUChainAlt":                    {Lines: 74, Cyclo: 39, Cognit: 29, Depth: 2, Params: 7},
	"internal/engine/fuse_tr_mm.go::fuseTransformerSiblingMatMuls":  {Lines: 196, Cyclo: 53, Cognit: 95, Depth: 4, Params: 2},
	"internal/engine/fuse_tr_mm.go::fuseTransformerSwiGLUFFN":       {Lines: 155, Cyclo: 62, Cognit: 84, Depth: 4, Params: 2},
	"internal/engine/gpu_profiler.go::(*GPUProfiler).Flush":         {Lines: 123, Cyclo: 26, Cognit: 38, Depth: 3, Params: 0},
	"internal/engine/gpu_profiler.go::(*GPUProfiler).FormatSummary": {Lines: 116, Cyclo: 23, Cognit: 31, Depth: 2, Params: 2},
}
