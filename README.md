# ftcn-ocr

`lithium0003/findtextCenterNet` の ONNX モデル（`TextDetector.onnx` / `TransformerEncoder.onnx` / `TransformerDecoder.onnx`）を Linux ネイティブの Vulkan コンピュート（`libvulkan.so.1` 動的ロード + 純 Go SPIR-V 1.6 直接生成）で実行する日本語 OCR コマンドラインツールです。

外部 Go モジュール依存ゼロで、ビルド時の Vulkan SDK / ROCm SDK / ONNX Runtime も不要です。

## 開発状況

- Milestone 1 完了：Vulkan 動的ローダ、SPIR-V 1.6 ビルダー、`textline_detect` CGo 静的リンク、純 Go ONNX パーサ・静的シェイプ推論・BatchNormalization 折り込み、CPU オラクル
- Milestone 2 進行中：SPIR-V 1.6 コンピュートカーネル群と Vulkan ONNX グラフ実行器

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

Third-party source code, ABI definitions, constants, and specification-derived implementations included in or referenced by this repository (including `internal/textline/` from `lithium0003/bunkoOCR-windows`, Khronos Vulkan/SPIR-V definitions in `internal/vk/` and `internal/spirv/`, and ONNX format compatibility in `internal/onnx/`) are documented with their upstream revisions and full license texts in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
