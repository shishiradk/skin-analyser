"""
Face alignment using 5-point facial landmarks.

Aligns the face so that eyes are horizontal and the face is centred.
This is critical for consistent feature extraction across all models.

Reference: ArcFace preprocessing (112×112 standard facial alignment)
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


# Standard 5-point landmark positions for a 224×224 aligned face
REFERENCE_LANDMARKS_224 = np.array([
    [73.53,  99.95],   # left eye
    [150.47, 99.95],   # right eye
    [112.0,  149.0],   # nose tip
    [82.66,  185.69],  # mouth left
    [141.34, 185.69],  # mouth right
], dtype=np.float32)

REFERENCE_LANDMARKS_512 = REFERENCE_LANDMARKS_224 * (512 / 224)


class FaceAligner:
    """
    Aligns a detected face using a similarity transformation.

    Similarity transform (scale + rotation, no shear) preserves facial
    proportions while correcting head tilt and normalising scale.
    """

    def __init__(self, output_size: int = 512) -> None:
        self.output_size = output_size
        self.reference = (
            REFERENCE_LANDMARKS_512 if output_size == 512
            else REFERENCE_LANDMARKS_224 * (output_size / 224)
        )

    def align(
        self,
        image_rgb: np.ndarray,
        landmarks: np.ndarray,          # (5, 2) float32
    ) -> np.ndarray:
        """
        Apply similarity warp to align face.

        Args:
            image_rgb: full image (H, W, 3) uint8
            landmarks: 5-point landmarks from face detector

        Returns:
            (output_size, output_size, 3) aligned face
        """
        src = landmarks.astype(np.float32)
        dst = self.reference.astype(np.float32)

        # Estimate similarity transform (cv2 with 5 points)
        transform_mat, _ = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.LMEDS
        )

        if transform_mat is None:
            # Fallback: just resize the bounding box crop
            return cv2.resize(image_rgb, (self.output_size, self.output_size))

        aligned = cv2.warpAffine(
            image_rgb,
            transform_mat,
            (self.output_size, self.output_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        return aligned

    def align_from_bbox(
        self,
        image_rgb: np.ndarray,
        bbox: np.ndarray,             # [x1, y1, x2, y2]
        margin: float = 0.3,
    ) -> np.ndarray:
        """
        Fallback alignment when only a bounding box is available.
        Adds a margin and resizes to output_size.
        """
        H, W = image_rgb.shape[:2]
        x1, y1, x2, y2 = bbox.tolist()
        bw = x2 - x1
        bh = y2 - y1

        x1 = max(0, int(x1 - bw * margin))
        y1 = max(0, int(y1 - bh * margin))
        x2 = min(W, int(x2 + bw * margin))
        y2 = min(H, int(y2 + bh * margin))

        crop = image_rgb[y1:y2, x1:x2]
        return cv2.resize(crop, (self.output_size, self.output_size))

    @staticmethod
    def estimate_head_pose(landmarks: np.ndarray) -> Tuple[float, float]:
        """
        Estimate rough yaw and pitch from 5-point landmarks.
        Returns (yaw_deg, pitch_deg) as proxy for pose quality check.
        """
        left_eye = landmarks[0]
        right_eye = landmarks[1]
        nose = landmarks[2]

        eye_center = (left_eye + right_eye) / 2
        dx = right_eye[0] - left_eye[0]
        dy = right_eye[1] - left_eye[1]
        roll = float(np.degrees(np.arctan2(dy, dx)))

        nose_offset_x = nose[0] - eye_center[0]
        yaw_proxy = float(nose_offset_x / max(dx, 1) * 45)  # rough degrees

        return yaw_proxy, roll
