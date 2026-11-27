"""Landmark-based face alignment with geometric quality validation and safe fallback."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

# Standard 5-point canonical template for 112x112 (right eye, left eye, nose, right mouth, left mouth).
_BASE_5PT_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass
class AlignmentResult:
    """Output of face alignment with quality validation status and diagnostics."""

    aligned_image: np.ndarray | None
    status: str  # "aligned_5pt" | "fallback_bbox_crop" | "alignment_failed"
    reason: str = ""
    scale: float | None = None
    rotation_deg: float | None = None
    reprojection_error_px: float | None = None
    oob_fraction: float | None = None


class FaceAligner:
    """Aligns detected faces using a 5-point similarity transform with quality validation.

    Uses ``cv2.estimateAffinePartial2D`` (uniform scale, rotation, translation —
    zero shear or stretching) with ``BORDER_CONSTANT`` padding (no border reflection
    artifacts) and validates landmark geometry, transform scale/rotation, reprojection
    error, and out-of-bounds area before accepting an aligned output.
    """

    def __init__(
        self,
        output_size: tuple[int, int] = (224, 224),
        margin_scale: float = 1.0,
        max_rotation_deg: float = 45.0,
        min_scale: float = 0.05,
        max_scale: float = 10.0,
        max_reproj_error_ratio: float = 0.15,
        max_oob_fraction: float = 0.35,
    ) -> None:
        self.output_size = (int(output_size[0]), int(output_size[1]))
        self.margin_scale = float(margin_scale)
        self.max_rotation_deg = float(max_rotation_deg)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.max_reproj_error_px = float(max_reproj_error_ratio) * min(self.output_size)
        self.max_oob_fraction = float(max_oob_fraction)
        self._dst_landmarks = self._build_reference_landmarks()

    def _build_reference_landmarks(self) -> np.ndarray:
        """Scale canonical 5-point coordinates proportionally to ``output_size``."""
        out_w, out_h = self.output_size
        centered = (_BASE_5PT_112 - np.array([56.0, 56.0], dtype=np.float32)) / 112.0
        scaled = centered * np.array(
            [out_w * self.margin_scale, out_h * self.margin_scale], dtype=np.float32
        )
        offset = np.array([out_w * 0.5, out_h * 0.5], dtype=np.float32)
        return (scaled + offset).astype(np.float32)

    def _validate_landmarks(
        self,
        landmarks: Sequence[tuple[float, float]],
        img_w: int,
        img_h: int,
        bbox: tuple[float, float, float, float] | None,
    ) -> str | None:
        """Return an error reason if landmarks are non-finite or inconsistent with bbox."""
        if len(landmarks) != 5:
            return f"Expected 5 landmarks, got {len(landmarks)}."
        pts = np.asarray(landmarks, dtype=np.float32)
        if not np.all(np.isfinite(pts)):
            return "Landmarks contain non-finite coordinates."

        # Landmarks should lie reasonably within image bounds
        if np.any(pts[:, 0] < -0.1 * img_w) or np.any(pts[:, 0] > 1.1 * img_w):
            return "Landmarks lie outside horizontal image bounds."
        if np.any(pts[:, 1] < -0.1 * img_h) or np.any(pts[:, 1] > 1.1 * img_h):
            return "Landmarks lie outside vertical image bounds."

        # Eye distance should be non-trivial (avoid collapsed landmarks)
        eye_dist = float(np.linalg.norm(pts[0] - pts[1]))
        if eye_dist < 2.0:
            return f"Degenerate inter-ocular distance ({eye_dist:.2f} px)."

        if bbox is not None:
            bx, by, bw, bh = bbox
            margin_x, margin_y = 0.2 * bw, 0.2 * bh
            inside = sum(
                1
                for lx, ly in pts
                if (bx - margin_x <= lx <= bx + bw + margin_x)
                and (by - margin_y <= ly <= by + bh + margin_y)
            )
            if inside < 4:
                return f"Only {inside}/5 landmarks fall inside the detected bounding box."

        return None

    def _compute_oob_fraction(
        self,
        transform: np.ndarray,
        src_w: int,
        src_h: int,
    ) -> float:
        """Compute fraction of output pixels that map outside the source image."""
        out_w, out_h = self.output_size
        mask = np.ones((src_h, src_w), dtype=np.uint8) * 255
        warped_mask = cv2.warpAffine(
            mask,
            transform,
            (out_w, out_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        valid_pixels = int(np.count_nonzero(warped_mask))
        return 1.0 - (valid_pixels / float(out_w * out_h))

    def align(
        self,
        image_bgr: np.ndarray,
        landmarks: Sequence[tuple[float, float]] | None = None,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> AlignmentResult:
        """Align a face using 5 landmarks with quality checks and safe bbox fallback."""
        if image_bgr is None or image_bgr.ndim != 3:
            raise ValueError("Expected a 3-channel BGR image array.")

        img_h, img_w = image_bgr.shape[:2]
        out_w, out_h = self.output_size
        failure_reason = "No landmarks provided."

        if landmarks is not None:
            lm_err = self._validate_landmarks(landmarks, img_w, img_h, bbox)
            if lm_err is None:
                src = np.asarray(landmarks, dtype=np.float32)
                transform, _ = cv2.estimateAffinePartial2D(
                    src,
                    self._dst_landmarks,
                    method=cv2.LMEDS,
                )
                if transform is None or not np.all(np.isfinite(transform)):
                    failure_reason = "Affine partial-2D estimation failed."
                else:
                    scale = float(math.hypot(transform[0, 0], transform[0, 1]))
                    angle_deg = float(math.degrees(math.atan2(transform[1, 0], transform[0, 0])))

                    # Transform landmarks into output coordinates
                    ones = np.ones((5, 1), dtype=np.float32)
                    warped_pts = (np.hstack([src, ones]) @ transform.T).astype(np.float32)
                    reproj_err = float(
                        np.mean(np.linalg.norm(warped_pts - self._dst_landmarks, axis=1))
                    )
                    oob_frac = self._compute_oob_fraction(transform, img_w, img_h)

                    pts_in_frame = bool(
                        np.all(warped_pts[:, 0] >= 0.05 * out_w)
                        and np.all(warped_pts[:, 0] <= 0.95 * out_w)
                        and np.all(warped_pts[:, 1] >= 0.05 * out_h)
                        and np.all(warped_pts[:, 1] <= 0.95 * out_h)
                    )

                    if not (self.min_scale <= scale <= self.max_scale):
                        failure_reason = f"Scale {scale:.3f} outside valid range [{self.min_scale}, {self.max_scale}]."
                    elif abs(angle_deg) > self.max_rotation_deg:
                        failure_reason = f"Rotation {angle_deg:.1f} deg exceeds +/-{self.max_rotation_deg} deg."
                    elif reproj_err > self.max_reproj_error_px:
                        failure_reason = (
                            f"Reprojection error {reproj_err:.1f} px exceeds {self.max_reproj_error_px:.1f} px."
                        )
                    elif not pts_in_frame:
                        failure_reason = "Transformed landmarks fall outside target output region."
                    elif oob_frac > self.max_oob_fraction:
                        failure_reason = f"Excessive out-of-bounds area ({oob_frac:.1%})."
                    else:
                        aligned = cv2.warpAffine(
                            image_bgr,
                            transform,
                            self.output_size,
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=(0, 0, 0),
                        )
                        return AlignmentResult(
                            aligned_image=aligned,
                            status="aligned_5pt",
                            scale=round(scale, 4),
                            rotation_deg=round(angle_deg, 2),
                            reprojection_error_px=round(reproj_err, 2),
                            oob_fraction=round(oob_frac, 4),
                        )
            else:
                failure_reason = lm_err

        # Safe fallback: padded bounding-box crop without stretching
        if bbox is not None:
            bx, by, bw, bh = bbox
            if bw >= 10.0 and bh >= 10.0 and math.isfinite(bw) and math.isfinite(bh):
                cropped = self._fallback_padded_crop(image_bgr, bbox)
                return AlignmentResult(
                    aligned_image=cropped,
                    status="fallback_bbox_crop",
                    reason=failure_reason,
                )

        return AlignmentResult(
            aligned_image=None,
            status="alignment_failed",
            reason=failure_reason,
        )

    def _fallback_padded_crop(
        self,
        image_bgr: np.ndarray,
        bbox: tuple[float, float, float, float],
    ) -> np.ndarray:
        """Crop with forehead/chin padding and letterbox without stretching."""
        img_h, img_w = image_bgr.shape[:2]
        x, y, w, h = bbox

        x1 = max(0, int(round(x - 0.25 * w)))
        y1 = max(0, int(round(y - 0.30 * h)))
        x2 = min(img_w, int(round(x + w + 0.25 * w)))
        y2 = min(img_h, int(round(y + h + 0.20 * h)))

        crop = image_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            crop = image_bgr

        out_w, out_h = self.output_size
        crop_h, crop_w = crop.shape[:2]
        scale = min(out_w / crop_w, out_h / crop_h)
        new_w = max(1, int(round(crop_w * scale)))
        new_h = max(1, int(round(crop_h * scale)))

        resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        pad_x = (out_w - new_w) // 2
        pad_y = (out_h - new_h) // 2
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
        return canvas
