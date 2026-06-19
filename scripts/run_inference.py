"""
Single-image and batch inference script.

Usage:
    # Single image
    python scripts/run_inference.py --image face.jpg --output result.json

    # With visualization
    python scripts/run_inference.py --image face.jpg --visualize --save-viz vis.png

    # Batch
    python scripts/run_inference.py --image-dir data/test_images/ --output-dir results/

    # With Fitzpatrick metadata for bias-aware reporting
    python scripts/run_inference.py --image face.jpg --fitzpatrick 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from inference.pipeline import SkinAnalysisPipeline
from utils.visualization import ResultVisualizer
import cv2


def run_single(args) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = SkinAnalysisPipeline.from_checkpoint_dir(
        checkpoint_dir=args.checkpoint_dir,
        device=device,
        conf_threshold=args.conf_threshold,
    )

    metadata = {}
    if args.fitzpatrick:
        metadata["fitzpatrick"] = args.fitzpatrick

    print(f"Analysing: {args.image}")
    result = pipeline.analyze(
        image_input=args.image,
        metadata=metadata,
        tta=args.tta,
    )

    # Save JSON
    if args.output:
        pipeline.save_result(result, args.output)
        print(f"Result saved: {args.output}")
    else:
        print(json.dumps(result, indent=2, default=str))

    # Visualize
    if args.visualize:
        image = cv2.imread(args.image)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        viz = ResultVisualizer()
        save_name = args.save_viz or "visualization.png"
        path = viz.create_full_report_figure(image_rgb, result, save_name)
        print(f"Visualization saved: {path}")


def run_batch(args) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = SkinAnalysisPipeline.from_checkpoint_dir(
        checkpoint_dir=args.checkpoint_dir,
        device=device,
    )

    img_dir = Path(args.image_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
    print(f"Found {len(image_paths)} images.")

    results = pipeline.batch_analyze([str(p) for p in image_paths], tta=args.tta)

    for path, result in zip(image_paths, results):
        out_path = out_dir / f"{path.stem}_result.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, default=str)

    print(f"Batch results saved to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Skin analysis inference")
    parser.add_argument("--image", type=str, help="Path to single image")
    parser.add_argument("--image-dir", type=str, help="Directory of images (batch mode)")
    parser.add_argument("--output", type=str, help="Output JSON path (single mode)")
    parser.add_argument("--output-dir", type=str, default="results/", help="Output dir (batch)")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/")
    parser.add_argument("--conf-threshold", type=float, default=0.3)
    parser.add_argument("--fitzpatrick", type=int, choices=[1, 2, 3, 4, 5, 6], default=None)
    parser.add_argument("--tta", action="store_true", help="Enable test-time augmentation")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--save-viz", type=str, default=None)
    args = parser.parse_args()

    if args.image:
        run_single(args)
    elif args.image_dir:
        run_batch(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
