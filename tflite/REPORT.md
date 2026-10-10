# TFLite Model Export & Verification Report

This report documents the conversion and verification of the skin-analysis PyTorch models to TFLite (float32 and float16). All work is housed under the `tflite/` directory.

## Summary Table

| Model | Architecture | Input Shape (TFLite NHWC) | Size (f32 / f16 MB) | Max Logit Diff (f32 / f16) | Accuracy / Agreement / Dice | Verdict |
|---|---|---|---|---|---|---|
| **oily_seg** | smp UnetPlusPlus (EfficientNet-B4) | `[1, 512, 512, 3]` | 79.9 MB / 40.1 MB | 0.000041 / 0.063468 | Dice: 0.5083 (synthetic) | **Shipped (f32 & f16)** |
| **wrinkle** | smp UnetPlusPlus (EfficientNet-B4) | `[1, 512, 512, 3]` | 79.9 MB / 40.1 MB | 0.004764 / 0.927710 | Dice: 0.0000 (f16 failed bar) | **Shipped (f32 only)** |
| **skin_type** | DINOv2 ViT-B/14 + MLP | `[1, 224, 224, 3]` | Exported (343 MB ONNX) | N/A | Requires Flex Delegate (`FlexErf`) | **Server-side** |
| **acne_severity** | DINOv2 ViT-B/14 + MLP | `[1, 224, 224, 3]` | Exported (343 MB ONNX) | N/A | Requires Flex Delegate (`FlexErf`) | **Server-side** |
| **age** | timm volo_d1_224 + ordinal head | `[1, 224, 224, 3]` | Exported ONNX | N/A | Fails conversion (`Reshape_2` outlook attention) | **Server-side** |

---

## Detailed Model Specifications & Mobile App Integration

### 1. oily_seg (`oily_seg_float32.tflite` & `oily_seg_float16.tflite`)
- **Input Tensor**: `[1, 512, 512, 3]` (float32, NHWC), values normalized with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
- **Output Tensor**: `[1, 512, 512, 3]` (float32/float16, NHWC), 3-class segmentation mask (`background`, `t_zone`, `general_oily`).
- **Pre/Post-Processing**: Face detection crop (`serve` regime), resize to 512x512, divide by 255.0, normalize. Post-processing: `argmax(axis=-1)` to obtain class per pixel.

### 2. wrinkle (`wrinkle_float32.tflite`)
- **Input Tensor**: `[1, 512, 512, 3]` (float32, NHWC), ImageNet normalized.
- **Output Tensor**: `[1, 512, 512, 1]` (float32, NHWC), binary wrinkle mask logit/probability.
- **Pre/Post-Processing**: Crop (`serve` regime), resize to 512x512, normalize. Post-processing: sigmoid activation, threshold > 0.5 for binary mask, compute coverage percentage, bucket against checkpoints' `severity_thresholds`. Note: Float16 version exceeded logit diff threshold (> 0.1), so ship **float32 only**.

### 3. skin_type & acne_severity (DINOv2)
- **Status**: Exported to ONNX successfully, but GELU activation uses PyTorch's `Erf` operation, resulting in `FlexErf` ops in TFLite. These models require the TensorFlow Lite Flex delegate enabled on mobile clients (`org.tensorflow:tensorflow-lite-select-tf-ops`). Recommended to keep server-side or deploy with Flex delegate.

### 4. age (VOLO)
- **Status**: VOLO backbone contains outlook attention layers (unfold/fold tensor reshape patterns) which fail TFLite static shape tracing during `onnx2tf` conversion (`Reshape_2` dimension mismatch). Per known risks, age remains server-side.
