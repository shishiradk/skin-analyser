"""
Face detection using MTCNN (facenet-pytorch) with dlib fallback.

MTCNN is preferred: multi-stage cascade with landmark output.
dlib HOG detector is the fallback when MTCNN is unavailable.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


class FaceDetector:
    """
    Detects the largest face in an image and returns bounding box + landmarks.

    Returns:
        bbox:      [x1, y1, x2, y2] in pixel coordinates
        landmarks: np.ndarray (5, 2) — left_eye, right_eye, nose, mouth_left, mouth_right
    """

    def __init__(self, backend: str = "mtcnn", min_face_size: int = 60) -> None:
        self.backend = backend
        self.min_face_size = min_face_size
        self._detector = self._build_detector()

    def _build_detector(self):
        if self.backend == "mtcnn":
            try:
                from facenet_pytorch import MTCNN
                return MTCNN(
                    keep_all=False,
                    min_face_size=self.min_face_size,
                    select_largest=True,
                    post_process=False,
                )
            except ImportError:
                pass

        # dlib fallback
        try:
            import dlib
            return dlib.get_frontal_face_detector()
        except ImportError:
            pass

        # OpenCV Haar cascade last resort
        return cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def detect(
        self, image_rgb: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Args:
            image_rgb: (H, W, 3) uint8 RGB

        Returns:
            (bbox, landmarks) or (None, None) if no face found
        """
        try:
            from facenet_pytorch import MTCNN
            if isinstance(self._detector, MTCNN):
                return self._detect_mtcnn(image_rgb)
        except ImportError:
            pass

        try:
            import dlib
            if isinstance(self._detector, dlib.fhog_object_detector):
                return self._detect_dlib(image_rgb)
        except ImportError:
            pass

        return self._detect_haar(image_rgb)

    def _detect_mtcnn(
        self, image_rgb: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        from PIL import Image as PILImage
        pil_img = PILImage.fromarray(image_rgb)
        boxes, probs, landmarks = self._detector.detect(pil_img, landmarks=True)

        if boxes is None or len(boxes) == 0:
            return None, None

        # Select highest confidence face
        best = int(np.argmax(probs))
        bbox = boxes[best].astype(int)          # [x1, y1, x2, y2]
        lm = landmarks[best]                     # (5, 2)
        return bbox, lm

    def _detect_dlib(
        self, image_rgb: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        dets = self._detector(gray, 1)
        if len(dets) == 0:
            return None, None

        d = max(dets, key=lambda r: r.area())
        bbox = np.array([d.left(), d.top(), d.right(), d.bottom()])
        # dlib HOG has no landmark output; return centre approximations
        cx = (d.left() + d.right()) / 2
        cy = (d.top() + d.bottom()) / 2
        h = d.bottom() - d.top()
        landmarks = np.array([
            [cx - h * 0.15, cy - h * 0.1],   # left eye approx
            [cx + h * 0.15, cy - h * 0.1],   # right eye approx
            [cx,            cy + h * 0.05],   # nose approx
            [cx - h * 0.1,  cy + h * 0.2],   # mouth left approx
            [cx + h * 0.1,  cy + h * 0.2],   # mouth right approx
        ])
        return bbox, landmarks

    def _detect_haar(
        self, image_rgb: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        faces = self._detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(self.min_face_size, self.min_face_size)
        )
        if len(faces) == 0:
            return None, None

        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
        bbox = np.array([x, y, x + w, y + h])
        cx, cy = x + w / 2, y + h / 2
        landmarks = np.array([
            [cx - w * 0.15, cy - h * 0.1],
            [cx + w * 0.15, cy - h * 0.1],
            [cx,            cy + h * 0.05],
            [cx - w * 0.1,  cy + h * 0.2],
            [cx + w * 0.1,  cy + h * 0.2],
        ])
        return bbox, landmarks

    def crop_face(
        self,
        image_rgb: np.ndarray,
        bbox: np.ndarray,
        margin: float = 0.2,
    ) -> np.ndarray:
        """Crop face with optional margin."""
        H, W = image_rgb.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        mx, my = int(bw * margin), int(bh * margin)
        x1c = max(0, x1 - mx)
        y1c = max(0, y1 - my)
        x2c = min(W, x2 + mx)
        y2c = min(H, y2 + my)
        return image_rgb[y1c:y2c, x1c:x2c]
