"""Tests for Phase 3 face detection, alignment quality audit, and metadata integrity."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.data.data_validator import compute_file_sha256
from src.data.dataset_loader import load_metadata
from src.detection.face_alignment import FaceAligner
from src.detection.face_detector import DetectedFace, select_target_face
from src.detection.pipeline import (
    DETECTION_METADATA_COLUMNS,
    _detect_with_orientation_fallback,
    run_detection_and_alignment,
)


class _StubDetector:
    """Lightweight deterministic detector stub for model-free unit tests."""

    def __init__(self, mode: str = "single") -> None:
        self.mode = mode

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        if self.mode == "none":
            return []
        h, w = image_bgr.shape[:2]
        if self.mode == "only_landscape" and w <= h:
            return []
        return [
            DetectedFace(
                bbox=(w * 0.25, h * 0.2, w * 0.5, h * 0.5),
                confidence=0.95,
                landmarks=[
                    (w * 0.40, h * 0.35),
                    (w * 0.60, h * 0.35),
                    (w * 0.50, h * 0.48),
                    (w * 0.42, h * 0.58),
                    (w * 0.58, h * 0.58),
                ],
            )
        ]


def test_target_face_selection_prefers_centered_high_confidence() -> None:
    """Verify multi-face selection uses confidence + size + center proximity."""
    corner_large = DetectedFace(bbox=(0.0, 0.0, 120.0, 120.0), confidence=0.62)
    center_clear = DetectedFace(bbox=(140.0, 90.0, 100.0, 100.0), confidence=0.96)
    chosen = select_target_face([corner_large, center_clear], image_width=400, image_height=300)
    assert chosen is center_clear


def test_alignment_5pt_and_fallback_crop_outputs() -> None:
    """Verify valid 5-point similarity alignment and fallback bbox crop produce valid shapes."""
    img = np.full((300, 300, 3), 128, dtype=np.uint8)
    aligner = FaceAligner(output_size=(224, 224))

    landmarks = [(110.0, 110.0), (190.0, 110.0), (150.0, 155.0), (118.0, 198.0), (182.0, 198.0)]
    res_5pt = aligner.align(img, landmarks=landmarks, bbox=(80.0, 70.0, 140.0, 160.0))
    assert res_5pt.status == "aligned_5pt"
    assert res_5pt.aligned_image is not None
    assert res_5pt.aligned_image.shape == (224, 224, 3)
    assert res_5pt.aligned_image.dtype == np.uint8

    res_fb = aligner.align(img, landmarks=None, bbox=(80.0, 70.0, 140.0, 160.0))
    assert res_fb.status == "fallback_bbox_crop"
    assert res_fb.aligned_image is not None
    assert res_fb.aligned_image.shape == (224, 224, 3)


def test_alignment_rejects_invalid_landmarks_and_extreme_transforms() -> None:
    """Verify non-finite, collapsed, or extreme-rotation landmarks are rejected."""
    img = np.full((240, 240, 3), 100, dtype=np.uint8)
    aligner = FaceAligner(output_size=(224, 224), max_rotation_deg=45.0)
    valid_bbox = (60.0, 50.0, 120.0, 140.0)

    # 1) Non-finite landmark -> falls back safely to bbox crop (or alignment_failed without bbox)
    bad_nan = [(math.nan, 90.0), (150.0, 90.0), (120.0, 125.0), (95.0, 160.0), (145.0, 160.0)]
    res_nan = aligner.align(img, landmarks=bad_nan, bbox=None)
    assert res_nan.status == "alignment_failed"
    assert res_nan.aligned_image is None
    assert "non-finite" in res_nan.reason.lower()

    # 2) Collapsed inter-ocular distance
    collapsed = [(120.0, 90.0), (120.5, 90.0), (120.0, 125.0), (100.0, 160.0), (140.0, 160.0)]
    res_col = aligner.align(img, landmarks=collapsed, bbox=valid_bbox)
    assert res_col.status == "fallback_bbox_crop"
    assert "inter-ocular" in res_col.reason.lower()

    # 3) Extreme ~90-degree rotation exceeds max_rotation_deg=45
    rot90 = [(150.0, 80.0), (150.0, 160.0), (115.0, 120.0), (80.0, 90.0), (80.0, 150.0)]
    res_rot = aligner.align(img, landmarks=rot90, bbox=valid_bbox)
    assert res_rot.status == "fallback_bbox_crop"
    assert "rotation" in res_rot.reason.lower()


def test_orientation_fallback_detects_rotated_image() -> None:
    """Verify orientation fallback rotates working copy when 0-deg yields no faces."""
    portrait_bgr = np.zeros((300, 180, 3), dtype=np.uint8)
    det = _StubDetector(mode="only_landscape")
    rotated_bgr, faces, orient = _detect_with_orientation_fallback(portrait_bgr, det)  # type: ignore[arg-type]
    assert len(faces) == 1
    assert orient in ("rotate_90_cw", "rotate_90_ccw")
    assert rotated_bgr.shape[1] > rotated_bgr.shape[0]


def test_pipeline_handles_detection_no_face_and_invalid_image(tmp_path: Path) -> None:
    """Verify pipeline detects valid images, handles no-face, and skips corrupted files."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir()

    valid_img = raw_dir / "good.jpg"
    Image.new("RGB", (300, 300), color=(90, 120, 150)).save(valid_img, format="JPEG")
    before_hash = compute_file_sha256(valid_img)

    corrupted = raw_dir / "broken.jpg"
    corrupted.write_bytes(b"corrupted-bytes")

    summary_ok = run_detection_and_alignment(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        detector=_StubDetector(mode="single"),  # type: ignore[arg-type]
        project_root=tmp_path,
        test_lower_threshold=None,
    )
    assert summary_ok.total_processed == 2
    assert summary_ok.successful_detections == 1
    assert summary_ok.failed_detections == 1
    assert summary_ok.alignment_quality_validated == 1
    assert (proc_dir / "good_aligned.jpg").is_file()
    assert compute_file_sha256(valid_img) == before_hash

    summary_none = run_detection_and_alignment(
        raw_dir=raw_dir,
        processed_dir=tmp_path / "processed_none",
        detector=_StubDetector(mode="none"),  # type: ignore[arg-type]
        project_root=tmp_path,
        test_lower_threshold=None,
    )
    assert summary_none.successful_detections == 0
    assert summary_none.failed_detections == 2
    assert any(r.alignment_status == "no_face" for r in summary_none.records)


def test_dataset_metadata_and_bboxes_consistent() -> None:
    """Verify dataset.csv has Phase 3 columns, valid bboxes, and preserved raw images."""
    rows = load_metadata("data/metadata/dataset.csv")
    assert len(rows) == 44
    for col in DETECTION_METADATA_COLUMNS:
        assert col in rows[0]

    for row in rows:
        assert Path(row["image_path"]).is_file()
        assert row["age_group"] == "unknown"
        assert row["split"] == ""
        if row["face_detected"] == "True":
            conf = float(row["detection_confidence"])
            w = float(row["bbox_width"])
            h = float(row["bbox_height"])
            assert 0.0 < conf <= 1.0
            assert w > 0.0 and h > 0.0
            assert row["alignment_status"] in ("aligned_5pt", "fallback_bbox_crop")
            assert Path(row["processed_image_path"]).is_file()
        else:
            assert row["face_detected"] == "False"
            assert row["processed_image_path"] == ""
