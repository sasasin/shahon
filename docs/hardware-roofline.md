# ハードウェア上限性能・Roofline 定義

`ftcn-ocr` の一次ターゲット環境（AMD Radeon AI PRO R9700 / Ryzen 9 3900XT）のハードウェア上限性能と、`lithium0003/findtextCenterNet` 3 モデルの計算量・帯域下限をまとめます。

## 1. ターゲット環境（実測確認値）

| 項目 | 仕様・実測値 |
| --- | --- |
| CPU | AMD Ryzen 9 3900XT（12 コア / 24 スレッド, 最大 4.78 GHz, L3 64 MiB） |
| GPU | AMD Radeon AI PRO R9700（`gfx1201`, RDNA 4, 64 CU / 32 WGP, 31.86 GiB GDDR6, 64 MB L2 Infinity Cache） |
| PCIe リンク | PCIe 5.0 x16（32.0 GT/s × 16） |
| 電力枠（基準計測） | `power1_cap = 275 W`（`default = 300 W`, `max = 330 W`） |
| クロック上限（sysfs） | `sclk` 2350 MHz 表記（実ブースト可変）, `mclk` 1258 MHz |
| Vulkan 機能 | Vulkan 1.4（Mesa RADV）, `VK_KHR_cooperative_matrix`, `VK_KHR_pipeline_executable_properties`, `VK_EXT_debug_utils`, LDS 65536 B, PushConstant 256 B |
| Cooperative Matrix 対応 | `16×16×16` `F16/BF16/FP8/S8/U8 → F32/S32`（Subgroup scope） |

### 理論上限性能

| 資源 | 理論上限 | 275 W 持続実効目安 |
| --- | --- | --- |
| VRAM 帯域 | `640 GB/s` | `~520–560 GB/s` |
| FP32 VALU | 非 dual-issue `~19–24 TFLOPS` / dual-issue `~38–48 TFLOPS` | 演算種別・LDS 効率に依存 |
| FP16 / BF16 CoopMat（`16×16×16 → F32`） | `~150–191 TFLOPS` | `~80–130 TFLOPS` |

※ 性能比較は必ず同一 `power1_cap`（275 W）かつクリーン条件（`FTCN_OCR_GPUPROF=0`）で行います。

## 2. モデル別計算量・重みサイズと理論下限

| モデル | 1 回あたり計算量 | 重みサイズ（FP32 / FP16） | 帯域下限（B=1, 640 GB/s） |
| --- | --- | --- | --- |
| `TextDetector.onnx`（1 タイル `768×768`） | **865.00 GFLOPs**（`conv3x3`: 580.49 [67.1%], `conv1x1`: 281.19 [32.5%], `dw3x3`: 3.32 [0.4%]） | 923.5 MB / 461.8 MB | FP32 `1.44 ms` / FP16 `0.72 ms` |
| `TransformerEncoder.onnx`（100 トークン） | **8.73 GFLOPs** | 164.1 MB / 82.1 MB | FP32 `0.26 ms` / FP16 `0.13 ms` |
| `TransformerDecoder.onnx`（100 トークン × 1 反復） | **12.74 GFLOPs** | 247.0 MB / 123.5 MB | FP32 `0.39 ms` / FP16 `0.19 ms` |

### `TextDetector.onnx` 1 タイルあたりの計算下限

| 精度・経路 | 想定ピーク | 計算下限 | 実効目安 |
| --- | --- | --- | --- |
| FP32 VALU | `24–38 TFLOPS` | `22.8–36.0 ms` | `~45–65 ms` |
| FP16 CoopMat（`16×16×16 → F32`） | `~150 TFLOPS` | `5.77 ms` | `~10–18 ms` |

`TextDetector` の演算強度（Arithmetic Intensity）は約 `937 FLOPs/byte`（FP32）であり、明確な **コンピュート律速（Compute-Bound）** です。一方 `TransformerEncoder` / `TransformerDecoder` はバッチ 1 で約 `52–53 FLOPs/byte` であり、FP32 では帯域・レイテンシ寄り（重み読込 + カーネル起動・バリア数）になります。

## 3. 実ページ処理目標（文庫本スキャン `~1170×1760`）

対象サイズ `~1170×1760` の画像はタイル分割（`tileSize=768`, `step=506`）で **3×4 = 12 タイル/ページ** になります。

- 1 ページあたり `TextDetector` 計算量: `865.00 GFLOPs × 12 = 10.38 TFLOPs`
- 最低目標 **100 ページ/分（`<= 600 ms/ページ`）**:
  - 純 FP32（`~45–65 ms/tile × 12 = 540–780 ms/ページ`）だけでは `TextDetector` 単体で予算を使い切ります。
  - `TextDetector` への **FP16 CoopMat（`16×16×16 → F32`）** 適用、隣接融合・バリア削減、タイルバッチ化、CPU/GPU パイプライン並列を組み合わせる必要があります。
- ハードウェア実効見込み（275 W）:
  - `TextDetector`: `~130–200 ms/ページ`
  - `Transformer`＋CPU 後処理（隠蔽込み）: `~30–60 ms/ページ`
  - 現実的ターゲット: **約 200–300 ページ/分（`200–300 ms/ページ`）**
