"""Face detection using OpenCV YuNet (FaceDetectorYN) with target-face selection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


@dataclass
class DetectedFace:
    """Container for a single detected face bounding box, confidence, and 5 landmarks."""

    bbox: tuple[float, float, float, float]  # (x, y, width, height)
    confidence: float
    landmarks: list[tuple[float, float]] | None = None


class FaceDetector:
    """Pretrained face detector backed by OpenCV's YuNet (``cv2.FaceDetectorYN``).

    YuNet is a lightweight (~230 KB ONNX) CPU-friendly detector that outputs
    bounding boxes, confidence scores, and 5 facial landmarks (right eye,
    left eye, nose tip, right mouth corner, left mouth corner).
    """

    def __init__(
        self,
        model_path: str | Path = "models/pretrained/face_detection_yunet_2023mar.onnx",
        confidence_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
        min_face_size: int = 20,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"YuNet model weights not found at '{self.model_path}'. "
                "Please place 'face_detection_yunet_2023mar.onnx' in models/pretrained/."
            )
        self.confidence_threshold = float(confidence_threshold)
        self.nms_threshold = float(nms_threshold)
        self.top_k = int(top_k)
        self.min_face_size = int(min_face_size)

        self._detector = cv2.FaceDetectorYN.create(
            model=str(self.model_path),
            config="",
            input_size=(320, 320),
            score_threshold=self.confidence_threshold,
            nms_threshold=self.nms_threshold,
            top_k=self.top_k,
        )

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        """Detect all faces in a BGR ``numpy.ndarray`` image.

        Args:
            image_bgr: Input image in BGR uint8 format with shape ``(H, W, 3)``.

        Returns:
            List of ``DetectedFace`` instances sorted by confidence descending.
        """
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("Expected a 3-channel BGR image array with shape (H, W, 3).")

        height, width = image_bgr.shape[:2]
        if height < self.min_face_size or width < self.min_face_size:
            return []

        self._detector.setInputSize((width, height))
        _, raw_faces = self._detector.detect(image_bgr)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        results: list[DetectedFace] = []
        for row in raw_faces:
            x, y, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            x_clamped = max(0.0, min(x, float(width)))
            y_clamped = max(0.0, min(y, float(height)))
            w_clamped = max(0.0, min(x + w, float(width)) - x_clamped)
            h_clamped = max(0.0, min(y + h, float(height)) - y_clamped)

            if w_clamped < self.min_face_size or h_clamped < self.min_face_size:
                continue

            landmarks = [
                (float(row[4]), float(row[5])),   # right eye
                (float(row[6]), float(row[7])),   # left eye
                (float(row[8]), float(row[9])),   # nose tip
                (float(row[10]), float(row[11])), # right mouth corner
                (float(row[12]), float(row[13])), # left mouth corner
            ]
            confidence = float(row[14])
            results.append(
                DetectedFace(
                    bbox=(x_clamped, y_clamped, w_clamped, h_clamped),
                    confidence=confidence,
                    landmarks=landmarks,
                )
            )

        results.sort(key=lambda f: f.confidence, reverse=True)
        return results


def select_target_face(
    faces: Sequence[DetectedFace],
    image_width: int,
    image_height: int,
) -> DetectedFace | None:
    """Select the primary target face when zero, one, or multiple faces are detected.

    Selection strategy for multi-face images:
        Rather than blindly assuming the largest face is the target identity,
        each candidate is scored using a weighted combination of:
        - Detection confidence (0.40)
        - Normalized bounding-box area relative to the largest face (0.35)
        - Proximity of the face center to the image center (0.25)

    Returns:
        The highest-scoring ``DetectedFace``, or ``None`` if ``faces`` is empty.
    """
    if not faces:
        return None
    if len(faces) == 1:
        return faces[0]

    max_area = max(max(f.bbox[2] * f.bbox[3], 1.0) for f in faces)
    img_cx = image_width / 2.0
    img_cy = image_height / 2.0
    max_dist = math.hypot(img_cx, img_cy) or 1.0

    def _score(face: DetectedFace) -> float:
        x, y, w, h = face.bbox
        area_norm = (w * h) / max_area
        face_cx = x + w / 2.0
        face_cy = y + h / 2.0
        dist_norm = math.hypot(face_cx - img_cx, face_cy - img_cy) / max_dist
        center_score = max(0.0, 1.0 - dist_norm)
        return 0.40 * face.confidence + 0.35 * area_norm + 0.25 * center_score

    return max(faces, key=_score)
