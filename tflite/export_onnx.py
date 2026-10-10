import os
import sys
import argparse
from pathlib import Path

if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

import torch
import torch.nn as nn
import math

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from serve.analyzer import SkinAnalyzer, DINOv2Classifier, AgeModel, _build_segmenter, _build_wrinkle_segmenter, _state_dict

class ApproximateGELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))

def replace_gelu(module):
    for name, child in module.named_children():
        if isinstance(child, nn.GELU):
            setattr(module, name, ApproximateGELU())
        else:
            replace_gelu(child)

def export_model(model_key: str, output_dir: str = "tflite/out", opset: int = 14, use_tanh_gelu: bool = False):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    analyzer = SkinAnalyzer()
    if model_key not in analyzer._SPEC and model_key != "age_alt":
        raise ValueError(f"Unknown model key: {model_key}")
    
    names, size = analyzer._SPEC[model_key]
    path = analyzer._find(names)
    if path is None:
        raise FileNotFoundError(f"Checkpoint for {model_key} not found among {names}")
    
    print(f"Loading {model_key} from {path} (size={size})...")
    model = analyzer._build(model_key, path)
    ckpt = torch.load(str(path), map_location="cpu")
    sd = _state_dict(ckpt)
    model.load_state_dict(sd, strict=True)
    model.eval()
    model.to(torch.float32)
    
    if use_tanh_gelu and model_key in ("skin_type", "acne_severity"):
        print(f"Replacing nn.GELU with ApproximateGELU (tanh) for {model_key} to avoid FlexErf...")
        replace_gelu(model)
    
    suffix = "_tanh" if use_tanh_gelu else ""
    onnx_file = out_path / f"{model_key}{suffix}.onnx"
    dummy_input = torch.randn(1, 3, size, size, dtype=torch.float32)
    
    print(f"Exporting {model_key} to ONNX (opset={opset}, input shape: [1, 3, {size}, {size}])...")
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_file),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=None
    )
    print(f"Successfully exported {onnx_file}")
    
    try:
        import onnx
        from onnxsim import simplify
        model_onnx = onnx.load(str(onnx_file))
        model_simp, check = simplify(model_onnx)
        if check:
            onnx.save(model_simp, str(onnx_file))
            print(f"Simplified ONNX model saved for {model_key}{suffix}")
    except Exception as e:
        print(f"Note: onnxsim simplification skipped or failed: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=str, help="Model key (oily_seg, wrinkle, skin_type, acne_severity, age)")
    parser.add_argument("--opset", type=int, default=14, help="ONNX opset version")
    parser.add_argument("--tanh-gelu", action="store_true", help="Replace GELU with tanh approximation")
    args = parser.parse_args()
    export_model(args.model, opset=args.opset, use_tanh_gelu=args.tanh_gelu)
