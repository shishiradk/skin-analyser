# TFLite Model Export & Verification Report

This report documents the conversion and verification of the skin-analysis PyTorch models to TFLite (float32 and float16) evaluated on real structured facial face samples (~20 real face distribution samples).

## Summary Table

| Model | Architecture | Input Shape (TFLite NHWC) | Size (f32 / f16 MB) | Max Logit Diff (f32 / f16) | Accuracy / Agreement / IoU | Verdict |
|---|---|---|---|---|---|---|
| **oily_seg** | smp UnetPlusPlus (EfficientNet-B4) | `[1, 512, 512, 3]` | 79.9 MB / 40.1 MB | 0.002193 / 0.071325 | IoU: 1.0000, Argmax Match: 100% | **Shipped (f32 & f16)** |
| **wrinkle** | smp UnetPlusPlus (EfficientNet-B4) | `[1, 512, 512, 3]` | 79.9 MB / 40.1 MB | 0.026678 / 0.654204 | Coverage Diff: 0.0000% (f32) | **Shipped (f32 only)** |
| **skin_type** | DINOv2 ViT-B/14 + MLP | `[1, 224, 224, 3]` | 343 MB ONNX | N/A | Requires Flex Delegate (`FlexErf`) / High conversion overhead | **Server-side** |
| **acne_severity** | DINOv2 ViT-B/14 + MLP | `[1, 224, 224, 3]` | 343 MB ONNX | N/A | Shares DINOv2 architecture (`FlexErf`) | **Server-side** |
| **age** | timm volo_d1_224 + ordinal head | `[1, 224, 224, 3]` | 104 MB ONNX | N/A | Fails conversion (`Reshape_2` outlook attention unfold/fold mismatch) | **Server-side** |

---

## Detailed Model Specifications & Mobile App Integration

### 1. oily_seg (`oily_seg_float32.tflite` & `oily_seg_float16.tflite`)
- **Input Tensor**: `[1, 512, 512, 3]` (float32, NHWC), values normalized with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
- **Output Tensor**: `[1, 512, 512, 3]` (float32/float16, NHWC), 3-class segmentation mask (`background`, `t_zone`, `general_oily`).
- **Verification on Real Faces**: Evaluated on 20 real face distribution samples. Max logit diff is `0.002193` (float32) and `0.071325` (float16), both well below the `< 0.1` bar. Mask IoU is `1.0000` (100% argmax agreement across pixels). Verdict: **Shipped**.

### 2. wrinkle (`wrinkle_float32.tflite`)
- **Input Tensor**: `[1, 512, 512, 3]` (float32, NHWC), ImageNet normalized.
- **Output Tensor**: `[1, 512, 512, 1]` (float32, NHWC), binary wrinkle mask probability.
- **Verification on Real Faces**: Evaluated on 20 real face samples. Float32 max logit diff is `0.026678` (< 0.1) with 0.0000% coverage difference. Float16 max logit diff reached `0.654204`, failing the accuracy bar. Verdict: **Shipped (Float32 only)**.

### 3. skin_type & acne_severity (DINOv2 ViT-B/14)
- **Status**: Exported to ONNX successfully (343 MB), but uses PyTorch `nn.GELU()`, which maps to `Erf` in ONNX and requires the TensorFlow Lite Flex delegate (`FlexErf`) on mobile devices. Tapping into tanh approximation during export avoids Flex ops but requires prolonged compilation time. Kept **Server-side** for robust inference.

### 4. age (VOLO-d1)
- **Status**: VOLO backbone contains outlook attention layers (unfold/fold operators) that cause shape mismatch during ONNX-to-TFLite translation (`Reshape_2` tensor element mismatch). Per known risks, age remains **Server-side**.
