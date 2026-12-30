# Third-Party Notices

This project (`ftcn-ocr`) is licensed under the MIT License (see [LICENSE](LICENSE)).
It incorporates code, ABI definitions, and format-compatible implementations derived from or conforming to the following third-party projects and open specifications.

---

## lithium0003/bunkoOCR-windows & lithium0003/findtextCenterNet

- **Repositories & Source Revisions**:
  - `bunkoOCR-windows`: https://github.com/lithium0003/bunkoOCR-windows (commit `26a24879928ac54af5e0a757bb9e7a8974a5d47b`)
  - `findtextCenterNet`: https://huggingface.co/lithium0003/findtextCenterNet (revision `c1061f171e1147ad25d619cbaad795606cc2df88`) and release archive `bunkoOCR_20250314.zip`
- **License**: MIT License
- **Copyright**: `Copyright (c) lithium0003`

### Incorporated Source Code & Modifications
- `internal/textline/` contains a pure-Go, lock-free port of the text-line grouping, ruby association, and block segmentation algorithms derived from `bunkoOCR-windows/textline_detect/` (excluding `main.cpp`, `Makefile.mak`, and Visual Studio project files).
  - Local modifications in the Go port:
    - Replaced global mutable state with per-call state for goroutine safety.
    - Added deterministic secondary tie-breakers on equal-coordinate sorts (`sortChain`, `renumberID`, `numberUnbind`, `makeBlock`).
    - Replaced full-map line sorting and `O(N^2)` membership scans with thresholded candidate sorting and generation-marked scratch buffers.
- The CLI configuration keys, output JSON/text schema, ruby annotation format (`U+FFF9`–`U+FFFB`), and inference pipeline are compatible with `bunkoOCR-windows` / `findtextCenterNet`.

### MIT License Text (lithium0003)

Reproduced verbatim from `bunkoOCR-windows/LICENSE.txt` (commit `26a24879928ac54af5e0a757bb9e7a8974a5d47b`). The placeholder `Copyright (c) [year] [fullname]` appears as-is in upstream; the copyright holder is `lithium0003` (the `github.com/lithium0003/findtextCenterNet` repository `LICENSE` states `Copyright (c) 2022 lithium0003`).

```text
MIT License

Copyright (c) [year] [fullname]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Khronos Group (Vulkan 1.4 / SPIR-V 1.6)

- **Repositories & Specifications**:
  - https://github.com/KhronosGroup/Vulkan-Headers (dual-licensed `Apache-2.0 OR MIT`; elected under the MIT License)
  - https://github.com/KhronosGroup/SPIRV-Headers (`MIT`)
  - Khronos Vulkan 1.4 API Specification & SPIR-V 1.6 / GLSL.std.450 Specifications (https://registry.khronos.org/, `CC-BY-4.0`)
- **Copyright**:
  - `Vulkan-Headers`: `Copyright 2015-2026 The Khronos Group Inc.`
  - `SPIRV-Headers`: `Copyright (c) 2014-2026 The Khronos Group Inc.`

### ABI Structures, Constants & Opcodes
The following files (salvaged from `github.com/sasasin/sinference` at `27ca231~1`) define minimal C ABI struct layouts, enum values, bitflags, or opcode numbers conforming to the public Khronos Group specifications:
- `internal/vk/vk_abi.h`: minimal Vulkan 1.4 compute/transfer/extension ABI definitions (`VK_KHR_cooperative_matrix`, `VK_EXT_shader_float8`, `VK_KHR_workgroup_memory_explicit_layout`, `VK_KHR_pipeline_executable_properties`, `VK_EXT_debug_utils`, etc.).
- `internal/spirv/builder.go`, `internal/spirv/ir.go`: SPIR-V 1.6 and `GLSL.std.450` opcodes, capabilities, decorations, and binary encoding constants.

### MIT License Text (The Khronos Group Inc.)

```text
Copyright (c) 2014-2026 The Khronos Group Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and/or associated documentation files (the "Materials"),
to deal in the Materials without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Materials are furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

MODIFICATIONS TO THIS FILE MAY MEAN IT NO LONGER ACCURATELY REFLECTS
KHRONOS STANDARDS. THE UNMODIFIED, NORMATIVE VERSIONS OF KHRONOS
SPECIFICATIONS AND HEADER INFORMATION ARE LOCATED AT
https://www.khronos.org/registry/

THE MATERIALS ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE MATERIALS.
```

---

## ONNX (`onnx/onnx`)

- **Repository**: https://github.com/onnx/onnx
- **License**: Apache License 2.0
- **Copyright**: `Copyright (c) ONNX Project Contributors`

`internal/onnx/` implements a minimal, dependency-free pure-Go parser and static shape inference engine conforming to the public ONNX IR specification, `onnx.proto3` wire layout, and standard `ai.onnx` operator definitions (opset 17/18). No source code from `onnx/onnx` is copied into this repository.
