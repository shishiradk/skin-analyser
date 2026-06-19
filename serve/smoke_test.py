"""
Smoke test for the real inference layer.

Run from the project root:
    python -m serve.smoke_test                 # exercises whatever checkpoints are present
    python -m serve.smoke_test path/to/face.jpg

Reports which models loaded vs are missing, then runs a full analyze() and prints the JSON.
With no image argument it uses a random image just to exercise each loaded model's forward
pass (so you can validate loading even before you have a test photo).
"""
import json
import sys

import numpy as np

from serve.analyzer import SkinAnalyzer


def main() -> None:
    analyzer = SkinAnalyzer("checkpoints")
    print(f"device : {analyzer.device}")
    print(f"loaded : {analyzer.loaded or '(none)'}")
    print(f"missing: {analyzer.missing or '(none)'}")

    if not analyzer.loaded:
        print("\nNo models loaded — drop the checkpoints into checkpoints/ (see README/next steps).")
        return

    if len(sys.argv) > 1:
        import cv2

        bgr = cv2.imread(sys.argv[1])
        if bgr is None:
            print(f"Could not read image: {sys.argv[1]}")
            return
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        print(f"\nImage: {sys.argv[1]}  shape={img.shape}")
    else:
        img = (np.random.rand(512, 512, 3) * 255).astype(np.uint8)
        print("\n(no image arg — using a RANDOM image just to exercise forward passes)")

    result = analyzer.analyze(img)
    print("\n=== analyze() ===")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
