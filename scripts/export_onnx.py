"""
Export trained models to ONNX for deployment.

Usage:
    python scripts/export_onnx.py --model checkpoints/segmentation.pth --task segmentation
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch


def export_segmentation(model_path: str, output_path: str, input_size: int = 512) -> None:
    from models import OilyRegionSegmenter
    model = OilyRegionSegmenter.load(model_path)
    model.eval()

    dummy = torch.randn(1, 3, input_size, input_size)
    torch.onnx.export(
        model.backbone,
        dummy,
        output_path,
        opset_version=17,
        export_params=True,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["segmentation_logits"],
        dynamic_axes={"image": {0: "batch"}, "segmentation_logits": {0: "batch"}},
    )
    print(f"Segmentation ONNX: {output_path}")


def export_classifier(model_path: str, output_path: str) -> None:
    from models import SkinTypeClassifier

    class ClassifierWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            out = self.model(x)
            return out["skin_type_logits"]

    model = SkinTypeClassifier.load(model_path)
    model.eval()
    wrapper = ClassifierWrapper(model)

    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        wrapper, dummy, output_path, opset_version=17,
        input_names=["image"], output_names=["skin_type_logits"],
        dynamic_axes={"image": {0: "batch"}, "skin_type_logits": {0: "batch"}},
    )
    print(f"Classifier ONNX: {output_path}")


def export_age(model_path: str, output_path: str) -> None:
    from models import DEXAgeEstimator
    model = DEXAgeEstimator.load(model_path)
    model.eval()

    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model, dummy, output_path, opset_version=17,
        input_names=["image"], output_names=["age_probs"],
        dynamic_axes={"image": {0: "batch"}, "age_probs": {0: "batch"}},
    )
    print(f"Age estimator ONNX: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--task", choices=["acne", "segmentation", "classification", "age"],
                        required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--input-size", type=int, default=512)
    args = parser.parse_args()

    out = args.output or args.model.replace(".pth", ".onnx")

    if args.task == "acne":
        # YOLOv8 has built-in ONNX export
        from models import AcneDetector
        det = AcneDetector.load(args.model)
        det.export_onnx(out, input_size=args.input_size)
    elif args.task == "segmentation":
        export_segmentation(args.model, out, args.input_size)
    elif args.task == "classification":
        export_classifier(args.model, out)
    elif args.task == "age":
        export_age(args.model, out)

    # Validate ONNX
    try:
        import onnx
        model_proto = onnx.load(out)
        onnx.checker.check_model(model_proto)
        print("ONNX validation: PASSED")
    except ImportError:
        print("onnx not installed — skipping validation")


if __name__ == "__main__":
    main()
