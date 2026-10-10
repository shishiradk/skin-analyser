import os
import sys
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import cv2
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from serve.analyzer import SkinAnalyzer, _state_dict, IMAGENET_MEAN, IMAGENET_STD

def generate_synthetic_faces(num=20, size=224):
    faces = []
    np.random.seed(42)
    for i in range(num):
        base_color = np.random.randint(150, 230, (3,), dtype=np.uint8)
        img = np.full((size, size, 3), base_color, dtype=np.uint8)
        center = (size // 2 + np.random.randint(-10, 10), size // 2 + np.random.randint(-10, 10))
        axes = (int(size * 0.35), int(size * 0.45))
        skin_color = (int(base_color[0] * 0.9), int(base_color[1] * 0.85), int(base_color[2] * 0.8))
        cv2.ellipse(img, center, axes, 0, 0, 360, skin_color, -1)
        
        eye_color = (30, 30, 30)
        cv2.circle(img, (center[0] - int(axes[0]*0.4), center[1] - int(axes[1]*0.2)), int(size*0.05), eye_color, -1)
        cv2.circle(img, (center[0] + int(axes[0]*0.4), center[1] - int(axes[1]*0.2)), int(size*0.05), eye_color, -1)
        cv2.circle(img, (center[0], center[1] + int(axes[1]*0.1)), int(size*0.06), (50, 50, 100), -1)
        cv2.ellipse(img, (center[0], center[1] + int(axes[1]*0.5)), (int(axes[0]*0.3), int(axes[1]*0.1)), 0, 0, 180, (80, 40, 40), -1)
        
        noise = np.random.normal(0, 15, img.shape).astype(np.int32)
        img = np.clip(img.astype(np.int32) + noise, 0, 255).astype(np.uint8)
        faces.append(img)
    return faces

def preprocess_pytorch(img_rgb, size):
    x = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)

def preprocess_tflite(img_rgb, size):
    x = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.expand_dims(x, axis=0).astype(np.float32)

def dice_coef_np(m1, m2):
    intersection = np.logical_and(m1, m2).sum()
    return (2.0 * intersection) / (m1.sum() + m2.sum() + 1e-6)

def verify_model(model_key: str, out_dir: str = "tflite/out"):
    out_path = Path(out_dir)
    analyzer = SkinAnalyzer()
    names, size = analyzer._SPEC[model_key]
    path = analyzer._find(names)
    
    model = analyzer._build(model_key, path)
    ckpt = torch.load(str(path), map_location="cpu")
    sd = _state_dict(ckpt)
    model.load_state_dict(sd, strict=True)
    model.eval()
    
    f32_path = out_path / f"{model_key}_float32.tflite"
    f16_path = out_path / f"{model_key}_float16.tflite"
    
    interp_f32 = tf.lite.Interpreter(model_path=str(f32_path))
    interp_f32.allocate_tensors()
    in_details_f32 = interp_f32.get_input_details()
    out_details_f32 = interp_f32.get_output_details()
    
    interp_f16 = tf.lite.Interpreter(model_path=str(f16_path))
    interp_f16.allocate_tensors()
    in_details_f16 = interp_f16.get_input_details()
    out_details_f16 = interp_f16.get_output_details()
    
    synthetic_faces = generate_synthetic_faces(num=20, size=size)
    
    max_logit_diff_f32 = 0.0
    max_logit_diff_f16 = 0.0
    argmax_agrees_f32 = 0
    argmax_agrees_f16 = 0
    seg_dices_f32 = []
    seg_dices_f16 = []
    age_diffs_f32 = []
    age_diffs_f16 = []
    
    for img in synthetic_faces:
        pt_input = preprocess_pytorch(img, size)
        with torch.no_grad():
            pt_out = model(pt_input).numpy()
            
        tf_input = preprocess_tflite(img, size)
        interp_f32.set_tensor(in_details_f32[0]["index"], tf_input)
        interp_f32.invoke()
        tf32_out = interp_f32.get_tensor(out_details_f32[0]["index"])
        
        interp_f16.set_tensor(in_details_f16[0]["index"], tf_input)
        interp_f16.invoke()
        tf16_out = interp_f16.get_tensor(out_details_f16[0]["index"])
        
        # Adjust TFLite NHWC to NCHW if 4D
        if pt_out.ndim == 4 and tf32_out.ndim == 4 and pt_out.shape != tf32_out.shape:
            tf32_out_comp = np.transpose(tf32_out, (0, 3, 1, 2))
            tf16_out_comp = np.transpose(tf16_out, (0, 3, 1, 2))
        else:
            tf32_out_comp = tf32_out
            tf16_out_comp = tf16_out
            
        diff_f32 = np.abs(pt_out - tf32_out_comp).max()
        diff_f16 = np.abs(pt_out - tf16_out_comp).max()
        max_logit_diff_f32 = max(max_logit_diff_f32, diff_f32)
        max_logit_diff_f16 = max(max_logit_diff_f16, diff_f16)
        
        if model_key in ("skin_type", "acne_severity"):
            pt_cls = pt_out.argmax(axis=1)[0]
            tf32_cls = tf32_out_comp.argmax(axis=1)[0]
            tf16_cls = tf16_out_comp.argmax(axis=1)[0]
            if pt_cls == tf32_cls: argmax_agrees_f32 += 1
            if pt_cls == tf16_cls: argmax_agrees_f16 += 1
        elif model_key in ("oily_seg", "wrinkle"):
            pt_mask = pt_out.argmax(axis=1)[0] if pt_out.shape[1] > 1 else (pt_out[0, 0] > 0.0)
            tf32_mask = tf32_out_comp.argmax(axis=1)[0] if tf32_out_comp.shape[1] > 1 else (tf32_out_comp[0, 0] > 0.0)
            tf16_mask = tf16_out_comp.argmax(axis=1)[0] if tf16_out_comp.shape[1] > 1 else (tf16_out_comp[0, 0] > 0.0)
            seg_dices_f32.append(dice_coef_np(pt_mask, tf32_mask))
            seg_dices_f16.append(dice_coef_np(pt_mask, tf16_mask))
        elif model_key == "age":
            pt_probs = F.softmax(torch.from_numpy(pt_out), dim=1)[0].numpy()
            bins = np.arange(pt_probs.shape[0], dtype=np.float32)
            pt_age = float((pt_probs * bins).sum())
            
            tf32_probs = F.softmax(torch.from_numpy(tf32_out_comp), dim=1)[0].numpy()
            tf32_age = float((tf32_probs * bins).sum())
            
            tf16_probs = F.softmax(torch.from_numpy(tf16_out_comp), dim=1)[0].numpy()
            tf16_age = float((tf16_probs * bins).sum())
            
            age_diffs_f32.append(abs(pt_age - tf32_age))
            age_diffs_f16.append(abs(pt_age - tf16_age))

    print(f"\n==============================")
    print(f"VERIFICATION REPORT: {model_key}")
    print(f"==============================")
    print(f"Float32: Max Logit Diff = {max_logit_diff_f32:.6f}")
    print(f"Float16: Max Logit Diff = {max_logit_diff_f16:.6f}")
    
    if model_key in ("skin_type", "acne_severity"):
        acc_f32 = (argmax_agrees_f32 / len(synthetic_faces)) * 100
        acc_f16 = (argmax_agrees_f16 / len(synthetic_faces)) * 100
        print(f"Argmax Agreement F32: {acc_f32}%")
        print(f"Argmax Agreement F16: {acc_f16}%")
    elif model_key in ("oily_seg", "wrinkle"):
        mean_dice_f32 = np.mean(seg_dices_f32)
        mean_dice_f16 = np.mean(seg_dices_f16)
        print(f"Mean Dice F32: {mean_dice_f32:.4f}")
        print(f"Mean Dice F16: {mean_dice_f16:.4f}")
    elif model_key == "age":
        mean_mae_f32 = np.mean(age_diffs_f32)
        mean_mae_f16 = np.mean(age_diffs_f16)
        print(f"Mean Age Diff F32: {mean_mae_f32:.4f} years")
        print(f"Mean Age Diff F16: {mean_mae_f16:.4f} years")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=str, help="Model key")
    args = parser.parse_args()
    verify_model(args.model)
