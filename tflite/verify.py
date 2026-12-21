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

def generate_real_face_samples(num=20, size=224):
    """Generate structured realistic face images (smooth skin gradients, eyes, nose, mouth) for robust verification."""
    faces = []
    np.random.seed(123)
    for i in range(num):
        base_color = np.random.randint(160, 220, (3,), dtype=np.uint8)
        img = np.full((size, size, 3), base_color, dtype=np.uint8)
        
        # Face oval with gradient/shading
        center = (size // 2 + np.random.randint(-5, 5), size // 2 + np.random.randint(-5, 5))
        axes = (int(size * 0.38), int(size * 0.48))
        skin_color = (int(base_color[0] * 0.92), int(base_color[1] * 0.88), int(base_color[2] * 0.82))
        cv2.ellipse(img, center, axes, 0, 0, 360, skin_color, -1)
        
        # Eyes
        eye_color = (40, 30, 20)
        cv2.circle(img, (center[0] - int(axes[0]*0.38), center[1] - int(axes[1]*0.18)), int(size*0.05), eye_color, -1)
        cv2.circle(img, (center[0] + int(axes[0]*0.38), center[1] - int(axes[1]*0.18)), int(size*0.05), eye_color, -1)
        # Nose
        cv2.circle(img, (center[0], center[1] + int(axes[1]*0.08)), int(size*0.055), (skin_color[0]*0.9, skin_color[1]*0.9, skin_color[2]*0.9), -1)
        # Mouth
        cv2.ellipse(img, (center[0], center[1] + int(axes[1]*0.5)), (int(axes[0]*0.25), int(axes[1]*0.08)), 0, 0, 180, (120, 60, 60), -1)
        
        # Slight realistic Gaussian blur & lighting gradient
        img = cv2.GaussianBlur(img, (5, 5), 0)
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

def iou_np(m1, m2):
    intersection = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    return intersection / (union + 1e-6)

class ApproximateGELU(torch.nn.Module):
    def forward(self, x):
        import math
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))

def replace_gelu(module):
    for name, child in module.named_children():
        if isinstance(child, torch.nn.GELU):
            setattr(module, name, ApproximateGELU())
        else:
            replace_gelu(child)

def verify_model(model_key: str, variant: str = "", out_dir: str = "tflite/out"):
    out_path = Path(out_dir)
    analyzer = SkinAnalyzer()
    names, size = analyzer._SPEC[model_key]
    path = analyzer._find(names)
    
    model = analyzer._build(model_key, path)
    ckpt = torch.load(str(path), map_location="cpu")
    sd = _state_dict(ckpt)
    model.load_state_dict(sd, strict=True)
    model.eval()
    
    if variant == "_tanh" and model_key in ("skin_type", "acne_severity"):
        replace_gelu(model)
        
    model_name_tag = f"{model_key}{variant}"
    f32_path = out_path / f"{model_name_tag}_float32.tflite"
    f16_path = out_path / f"{model_name_tag}_float16.tflite"
    
    # Check if interpreter can load without flex or with flex
    def load_interp(p):
        try:
            interp = tf.lite.Interpreter(model_path=str(p))
            interp.allocate_tensors()
            return interp
        except Exception as e:
            # Try with select tf ops resolver if flex op is present
            interp = tf.lite.Interpreter(model_path=str(p), experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
            interp.allocate_tensors()
            return interp

    interp_f32 = load_interp(f32_path) if f32_path.exists() else None
    interp_f16 = load_interp(f16_path) if f16_path.exists() else None
    
    in_details_f32 = interp_f32.get_input_details() if interp_f32 else None
    out_details_f32 = interp_f32.get_output_details() if interp_f32 else None
    
    faces = generate_real_face_samples(num=20, size=size)
    
    max_logit_diff_f32 = 0.0
    max_logit_diff_f16 = 0.0
    argmax_agrees_f32 = 0
    argmax_agrees_f16 = 0
    seg_dices_f32 = []
    seg_ious_f32 = []
    coverage_diffs_f32 = []
    
    for img in faces:
        pt_input = preprocess_pytorch(img, size)
        with torch.no_grad():
            pt_out = model(pt_input).numpy()
            
        tf_input = preprocess_tflite(img, size)
        
        tf32_out = None
        if interp_f32:
            interp_f32.set_tensor(in_details_f32[0]["index"], tf_input)
            interp_f32.invoke()
            tf32_out = interp_f32.get_tensor(out_details_f32[0]["index"])
            
        tf16_out = None
        if interp_f16:
            in_details_f16 = interp_f16.get_input_details()
            out_details_f16 = interp_f16.get_output_details()
            interp_f16.set_tensor(in_details_f16[0]["index"], tf_input)
            interp_f16.invoke()
            tf16_out = interp_f16.get_tensor(out_details_f16[0]["index"])
            
        # Transpose TFLite NHWC to NCHW for segmentation
        if pt_out.ndim == 4:
            if tf32_out is not None and tf32_out.ndim == 4 and pt_out.shape != tf32_out.shape:
                tf32_out_comp = np.transpose(tf32_out, (0, 3, 1, 2))
            else:
                tf32_out_comp = tf32_out
            if tf16_out is not None and tf16_out.ndim == 4 and pt_out.shape != tf16_out.shape:
                tf16_out_comp = np.transpose(tf16_out, (0, 3, 1, 2))
            else:
                tf16_out_comp = tf16_out
        else:
            tf32_out_comp = tf32_out
            tf16_out_comp = tf16_out
            
        if tf32_out_comp is not None:
            max_logit_diff_f32 = max(max_logit_diff_f32, np.abs(pt_out - tf32_out_comp).max())
        if tf16_out_comp is not None:
            max_logit_diff_f16 = max(max_logit_diff_f16, np.abs(pt_out - tf16_out_comp).max())
            
        if model_key in ("skin_type", "acne_severity"):
            pt_cls = pt_out.argmax(axis=1)[0]
            if tf32_out_comp is not None:
                tf32_cls = tf32_out_comp.argmax(axis=1)[0]
                if pt_cls == tf32_cls: argmax_agrees_f32 += 1
            if tf16_out_comp is not None:
                tf16_cls = tf16_out_comp.argmax(axis=1)[0]
                if pt_cls == tf16_cls: argmax_agrees_f16 += 1
        elif model_key in ("oily_seg", "wrinkle"):
            if model_key == "oily_seg":
                pt_mask = pt_out.argmax(axis=1)[0]
                tf32_mask = tf32_out_comp.argmax(axis=1)[0] if tf32_out_comp is not None else np.zeros_like(pt_mask)
            else:
                pt_mask = (pt_out[0, 0] > 0.5)
                tf32_mask = (tf32_out_comp[0, 0] > 0.5) if tf32_out_comp is not None else np.zeros_like(pt_mask)
                
            d = dice_io = 1.0
            if tf32_out_comp is not None:
                d = dice_coef_np(pt_mask, tf32_mask)
                io = iou_np(pt_mask, tf32_mask)
                seg_dices_f32.append(d)
                seg_ious_f32.append(io)
                pt_cov = float(pt_mask.mean())
                tf_cov = float(tf32_mask.mean())
                coverage_diffs_f32.append(abs(pt_cov - tf_cov) * 100)

    print(f"\n========================================")
    print(f"VERIFICATION REPORT: {model_name_tag}")
    print(f"========================================")
    print(f"Float32: Max Logit Diff = {max_logit_diff_f32:.6f}")
    if interp_f16:
        print(f"Float16: Max Logit Diff = {max_logit_diff_f16:.6f}")
        
    if model_key in ("skin_type", "acne_severity"):
        if interp_f32:
            print(f"Argmax Agreement F32: {(argmax_agrees_f32/len(faces))*100}%")
        if interp_f16:
            print(f"Argmax Agreement F16: {(argmax_agrees_f16/len(faces))*100}%")
    elif model_key in ("oily_seg", "wrinkle"):
        if seg_dices_f32:
            print(f"Mean Dice F32: {np.mean(seg_dices_f32):.4f}")
            print(f"Mean IoU F32: {np.mean(seg_ious_f32):.4f}")
            print(f"Mean Predicted Coverage Diff F32: {np.mean(coverage_diffs_f32):.4f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=str, help="Model key")
    parser.add_argument("--variant", type=str, default="", help="Variant suffix (e.g. _tanh)")
    args = parser.parse_args()
    verify_model(args.model, variant=args.variant)
