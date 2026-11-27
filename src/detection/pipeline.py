"""End-to-end Phase 3 Face Detection & Alignment batch pipeline."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.data.data_validator import (
    REQUIRED_METADATA_COLUMNS,
    TECHNICAL_METADATA_COLUMNS,
    backup_metadata_csv,
)
from src.data.dataset_loader import list_image_files
from src.detection.face_alignment import FaceAligner
from src.detection.face_detector import DetectedFace, FaceDetector, select_target_face
from src.utils.image_utils import DEFAULT_IMAGE_EXTENSIONS

DETECTION_METADATA_COLUMNS: tuple[str, ...] = (
    "face_detected",
    "detection_confidence",
    "bbox_x",
    "bbox_y",
    "bbox_width",
    "bbox_height",
    "alignment_status",
    "processed_image_path",
    "detection_error",
)

_ORIENTATION_CANDIDATES: tuple[tuple[str, int], ...] = (
    ("rotate_90_cw", cv2.ROTATE_90_CLOCKWISE),
    ("rotate_180", cv2.ROTATE_180),
    ("rotate_90_ccw", cv2.ROTATE_90_COUNTERCLOCKWISE),
)


@dataclass
class DetectionRecord:
    """Detection and alignment outcome for a single image."""

    image_path: str
    face_detected: bool
    num_faces_found: int
    detection_confidence: float | None
    bbox: tuple[float, float, float, float] | None
    landmarks: list[tuple[float, float]] | None
    alignment_status: str  # "aligned_5pt" | "fallback_bbox_crop" | "alignment_failed" | "no_face" | "failed"
    processed_image_path: str
    orientation_applied: str = "none"
    detection_error: str = ""


@dataclass
class DetectionSummary:
    """Aggregated summary for a detection and alignment run."""

    total_processed: int = 0
    successful_detections: int = 0
    failed_detections: int = 0
    alignment_execution_successes: int = 0
    alignment_quality_validated: int = 0
    alignment_fallbacks: int = 0
    alignment_failures: int = 0
    detection_success_rate: float = 0.0
    threshold_experiments: list[dict[str, Any]] = field(default_factory=list)
    records: list[DetectionRecord] = field(default_factory=list)


def _read_bgr_with_exif(image_path: Path) -> np.ndarray:
    """Read an image via Pillow (applying EXIF orientation) and convert to BGR."""
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        rgb = np.asarray(img, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _apply_rotation(bgr: np.ndarray, orientation_name: str) -> np.ndarray:
    """Apply a named OpenCV 90-degree rotation to a working copy."""
    for name, code in _ORIENTATION_CANDIDATES:
        if name == orientation_name:
            return cv2.rotate(bgr, code)
    return bgr


def _detect_with_orientation_fallback(
    bgr: np.ndarray,
    detector: FaceDetector,
) -> tuple[np.ndarray, list[DetectedFace], str]:
    """Detect faces at 0 deg; if none found, test 90/180/270 rotations on working copy."""
    faces = detector.detect(bgr)
    if faces:
        return bgr, faces, "none"

    best_rot_name = "none"
    best_faces: list[DetectedFace] = []
    best_bgr = bgr
    best_conf = -1.0

    for rot_name, rot_code in _ORIENTATION_CANDIDATES:
        rotated = cv2.rotate(bgr, rot_code)
        rot_faces = detector.detect(rotated)
        if rot_faces and rot_faces[0].confidence > best_conf:
            best_conf = rot_faces[0].confidence
            best_rot_name = rot_name
            best_faces = rot_faces
            best_bgr = rotated

    return best_bgr, best_faces, best_rot_name


def _draw_detection_overlay(
    image_bgr: np.ndarray,
    face: DetectedFace | None,
) -> Image.Image:
    """Render bounding box and 5 landmarks on a copy of the image for visual review."""
    canvas = image_bgr.copy()
    if face is not None:
        x, y, w, h = face.bbox
        p1 = (int(round(x)), int(round(y)))
        p2 = (int(round(x + w)), int(round(y + h)))
        cv2.rectangle(canvas, p1, p2, (0, 220, 0), max(2, min(canvas.shape[:2]) // 180))
        if face.landmarks:
            radius = max(2, min(canvas.shape[:2]) // 150)
            for lx, ly in face.landmarks:
                cv2.circle(canvas, (int(round(lx)), int(round(ly))), radius, (0, 140, 255), -1)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def create_detection_contact_sheet(
    records: list[DetectionRecord],
    output_path: str | Path = "results/figures/detection_alignment_contact_sheet.jpg",
    columns: int = 3,
    tile_thumb_size: tuple[int, int] = (180, 180),
) -> Path:
    """Create a side-by-side contact sheet showing original+bbox+landmarks vs aligned face."""
    if not records:
        raise ValueError("Cannot create contact sheet from empty detection records.")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    pad = 14
    gap = 8
    label_h = 44
    pair_w = tile_thumb_size[0] * 2 + gap
    pair_h = tile_thumb_size[1] + label_h
    rows = math.ceil(len(records) / columns)

    sheet = Image.new(
        "RGB",
        (columns * (pair_w + pad) + pad, rows * (pair_h + pad) + pad),
        color=(242, 244, 247),
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for idx, rec in enumerate(records, start=1):
        row = (idx - 1) // columns
        col = (idx - 1) % columns
        x0 = pad + col * (pair_w + pad)
        y0 = pad + row * (pair_h + pad)

        draw.rectangle([x0, y0, x0 + pair_w, y0 + pair_h], fill=(255, 255, 255), outline=(205, 208, 214))

        try:
            bgr = _apply_rotation(_read_bgr_with_exif(Path(rec.image_path)), rec.orientation_applied)
            face = (
                DetectedFace(bbox=rec.bbox, confidence=rec.detection_confidence or 0.0, landmarks=rec.landmarks)
                if rec.face_detected and rec.bbox is not None
                else None
            )
            left_img = _draw_detection_overlay(bgr, face)
            left_img.thumbnail(tile_thumb_size, Image.Resampling.LANCZOS)
            lx = x0 + (tile_thumb_size[0] - left_img.width) // 2
            ly = y0 + (tile_thumb_size[1] - left_img.height) // 2
            sheet.paste(left_img, (lx, ly))
        except Exception:
            draw.text((x0 + 16, y0 + 80), "READ ERROR", fill=(190, 30, 30), font=font)

        rx0 = x0 + tile_thumb_size[0] + gap
        if rec.processed_image_path and Path(rec.processed_image_path).is_file():
            with Image.open(rec.processed_image_path) as aligned_pil:
                right_img = aligned_pil.convert("RGB")
                right_img.thumbnail(tile_thumb_size, Image.Resampling.LANCZOS)
                rx = rx0 + (tile_thumb_size[0] - right_img.width) // 2
                ry = y0 + (tile_thumb_size[1] - right_img.height) // 2
                sheet.paste(right_img, (rx, ry))
        else:
            draw.rectangle([rx0, y0, rx0 + tile_thumb_size[0], y0 + tile_thumb_size[1]], fill=(250, 238, 238))
            status_label = "NO FACE" if rec.alignment_status == "no_face" else "ALIGN FAILED"
            draw.text((rx0 + 28, y0 + 80), status_label, fill=(180, 40, 40), font=font)

        name = Path(rec.image_path).name
        short_name = name if len(name) <= 44 else f"{name[:22]}...{name[-19:]}"
        conf_txt = f"{rec.detection_confidence:.3f}" if rec.detection_confidence is not None else "N/A"
        rot_tag = f" | {rec.orientation_applied}" if rec.orientation_applied != "none" else ""
        draw.text((x0 + 6, y0 + tile_thumb_size[1] + 5), f"[{idx:02d}] {short_name}", fill=(25, 25, 25), font=font)
        draw.text(
            (x0 + 6, y0 + tile_thumb_size[1] + 22),
            f"conf={conf_txt} | {rec.alignment_status}{rot_tag}",
            fill=(75, 85, 99),
            font=font,
        )

    sheet.save(out, format="JPEG", quality=90)
    return out


def run_detection_and_alignment(
    raw_dir: str | Path = "data/raw/target_identity",
    processed_dir: str | Path = "data/processed/aligned_faces",
    detector: FaceDetector | None = None,
    aligner: FaceAligner | None = None,
    extensions: tuple[str, ...] = DEFAULT_IMAGE_EXTENSIONS,
    project_root: str | Path | None = None,
    test_lower_threshold: float | None = 0.45,
) -> DetectionSummary:
    """Run face detection and quality-validated alignment across ``raw_dir``."""
    root = Path(project_root) if project_root is not None else Path.cwd()
    det = detector or FaceDetector()
    aln = aligner or FaceAligner()

    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale aligned files in processed_dir before regenerating
    for stale in out_dir.glob("*_aligned.jpg"):
        stale.unlink()

    image_files = list_image_files(raw_dir, extensions=extensions, recursive=True)
    summary = DetectionSummary(total_processed=len(image_files))

    low_thresh_detector: FaceDetector | None = None
    if test_lower_threshold is not None and isinstance(det, FaceDetector):
        low_thresh_detector = FaceDetector(
            model_path=det.model_path,
            confidence_threshold=test_lower_threshold,
            nms_threshold=det.nms_threshold,
            top_k=det.top_k,
            min_face_size=det.min_face_size,
        )

    for img_path in image_files:
        try:
            rel_path = img_path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            rel_path = img_path.as_posix()

        try:
            bgr_raw = _read_bgr_with_exif(img_path)
            bgr, faces, orientation = _detect_with_orientation_fallback(bgr_raw, det)
            img_h, img_w = bgr.shape[:2]
            target = select_target_face(faces, img_w, img_h)

            if target is None:
                summary.failed_detections += 1
                summary.alignment_failures += 1
                if low_thresh_detector is not None:
                    _, exp_faces, exp_orient = _detect_with_orientation_fallback(bgr_raw, low_thresh_detector)
                    exp_target = select_target_face(exp_faces, img_w, img_h)
                    summary.threshold_experiments.append(
                        {
                            "image_path": rel_path,
                            "tested_threshold": test_lower_threshold,
                            "detected": exp_target is not None,
                            "confidence": round(exp_target.confidence, 4) if exp_target else None,
                            "bbox": [round(v, 2) for v in exp_target.bbox] if exp_target else None,
                            "orientation": exp_orient,
                        }
                    )
                summary.records.append(
                    DetectionRecord(
                        image_path=rel_path,
                        face_detected=False,
                        num_faces_found=0,
                        detection_confidence=None,
                        bbox=None,
                        landmarks=None,
                        alignment_status="no_face",
                        processed_image_path="",
                        orientation_applied="none",
                        detection_error="No face detected above threshold.",
                    )
                )
                continue

            summary.successful_detections += 1
            aligned = aln.align(bgr, landmarks=target.landmarks, bbox=target.bbox)

            if aligned.aligned_image is not None and aligned.status in ("aligned_5pt", "fallback_bbox_crop"):
                summary.alignment_execution_successes += 1
                if aligned.status == "aligned_5pt":
                    summary.alignment_quality_validated += 1
                else:
                    summary.alignment_fallbacks += 1

                out_file = out_dir / f"{img_path.stem}_aligned.jpg"
                cv2.imwrite(str(out_file), aligned.aligned_image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                try:
                    rel_out = out_file.resolve().relative_to(root.resolve()).as_posix()
                except ValueError:
                    rel_out = out_file.as_posix()
                err_msg = aligned.reason if aligned.status == "fallback_bbox_crop" else ""
            else:
                summary.alignment_failures += 1
                rel_out = ""
                err_msg = aligned.reason or "Alignment quality validation failed."

            summary.records.append(
                DetectionRecord(
                    image_path=rel_path,
                    face_detected=True,
                    num_faces_found=len(faces),
                    detection_confidence=round(target.confidence, 4),
                    bbox=tuple(round(v, 2) for v in target.bbox),
                    landmarks=target.landmarks,
                    alignment_status=aligned.status,
                    processed_image_path=rel_out,
                    orientation_applied=orientation,
                    detection_error=err_msg,
                )
            )
        except Exception as exc:
            summary.failed_detections += 1
            summary.alignment_failures += 1
            summary.records.append(
                DetectionRecord(
                    image_path=rel_path,
                    face_detected=False,
                    num_faces_found=0,
                    detection_confidence=None,
                    bbox=None,
                    landmarks=None,
                    alignment_status="failed",
                    processed_image_path="",
                    orientation_applied="none",
                    detection_error=f"{type(exc).__name__}: {exc}",
                )
            )

    if summary.total_processed > 0:
        summary.detection_success_rate = round(
            (summary.successful_detections / summary.total_processed) * 100.0, 2
        )
    return summary


def update_metadata_with_detection(
    csv_path: str | Path,
    summary: DetectionSummary,
    backup_dir: str | Path = "results/logs",
) -> tuple[Path, Path | None]:
    """Update ``dataset.csv`` with Phase 3 columns while preserving all existing data."""
    csv_file = Path(csv_path)
    backup_path = backup_metadata_csv(csv_file, backup_dir=backup_dir)

    existing_rows: dict[str, dict[str, str]] = {}
    if csv_file.is_file():
        with csv_file.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                existing_rows[row["image_path"]] = row

    rec_by_path = {r.image_path: r for r in summary.records}
    all_paths = list(existing_rows.keys()) + [p for p in rec_by_path if p not in existing_rows]

    fieldnames = (
        list(REQUIRED_METADATA_COLUMNS)
        + list(TECHNICAL_METADATA_COLUMNS)
        + list(DETECTION_METADATA_COLUMNS)
    )

    with csv_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rel_path in all_paths:
            prev = existing_rows.get(rel_path, {})
            rec = rec_by_path.get(rel_path)

            out_row = {col: prev.get(col, "") for col in fieldnames}
            out_row["image_path"] = rel_path
            if rec is not None:
                out_row["face_detected"] = str(rec.face_detected)
                out_row["detection_confidence"] = (
                    f"{rec.detection_confidence:.4f}" if rec.detection_confidence is not None else ""
                )
                if rec.bbox is not None:
                    out_row["bbox_x"] = str(rec.bbox[0])
                    out_row["bbox_y"] = str(rec.bbox[1])
                    out_row["bbox_width"] = str(rec.bbox[2])
                    out_row["bbox_height"] = str(rec.bbox[3])
                else:
                    out_row["bbox_x"] = ""
                    out_row["bbox_y"] = ""
                    out_row["bbox_width"] = ""
                    out_row["bbox_height"] = ""
                out_row["alignment_status"] = rec.alignment_status
                out_row["processed_image_path"] = rec.processed_image_path
                out_row["detection_error"] = rec.detection_error

            writer.writerow(out_row)

    return csv_file, backup_path


def save_detection_reports(
    summary: DetectionSummary,
    json_path: str | Path = "results/metrics/face_detection_report.json",
    summary_path: str | Path = "results/logs/face_detection_summary.txt",
) -> tuple[Path, Path]:
    """Write machine-readable JSON and human-readable TXT detection reports."""
    json_file = Path(json_path)
    json_file.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "detector": "OpenCV FaceDetectorYN (YuNet 2023mar ONNX, threshold=0.6, orientation-aware)",
        "alignment_method": "5-point similarity transform (224x224, BORDER_CONSTANT, quality-validated) with bbox fallback",
        "total_images_processed": summary.total_processed,
        "successful_detections": summary.successful_detections,
        "failed_detections": summary.failed_detections,
        "detection_success_percentage": summary.detection_success_rate,
        "alignment_execution_successes": summary.alignment_execution_successes,
        "alignment_quality_validated_5pt": summary.alignment_quality_validated,
        "alignment_fallbacks": summary.alignment_fallbacks,
        "alignment_failures": summary.alignment_failures,
        "threshold_experiments": summary.threshold_experiments,
        "records": [asdict(r) for r in summary.records],
    }
    json_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary_file = Path(summary_path)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "=== Phase 3: Face Detection & Alignment Quality Audit Summary ===",
        f"Generated At: {payload['generated_at']}",
        f"Detector: {payload['detector']}",
        f"Alignment: {payload['alignment_method']}",
        f"Total Images Processed: {summary.total_processed}",
        f"Detection Successes: {summary.successful_detections} ({summary.detection_success_rate:.2f}%)",
        f"Detection Failures: {summary.failed_detections}",
        f"Alignment Execution Successes: {summary.alignment_execution_successes}",
        f"Alignment Quality-Validated (5-pt): {summary.alignment_quality_validated}",
        f"Fallback Alignments (padded bbox): {summary.alignment_fallbacks}",
        f"Alignment Failures: {summary.alignment_failures}",
    ]
    rotated = [r for r in summary.records if r.orientation_applied != "none"]
    if rotated:
        lines.append("Orientation Corrections Applied (working copy only):")
        lines.extend(
            f"  - {r.image_path}: {r.orientation_applied} (conf={r.detection_confidence})"
            for r in rotated
        )
    fallbacks = [r for r in summary.records if r.alignment_status == "fallback_bbox_crop"]
    if fallbacks:
        lines.append("Fallback Alignments (5-pt validation rejected, used padded bbox):")
        lines.extend(f"  - {r.image_path}: {r.detection_error}" for r in fallbacks)
    failed = [r for r in summary.records if not r.face_detected]
    if failed:
        lines.append("Failed / No-Face Images:")
        lines.extend(f"  - {r.image_path}: {r.detection_error}" for r in failed)
    if summary.threshold_experiments:
        lines.append("Lower-Threshold Experiments on Failed Images (threshold=0.45):")
        for exp in summary.threshold_experiments:
            lines.append(
                f"  - {exp['image_path']}: detected={exp['detected']}, "
                f"conf={exp['confidence']}, orientation={exp['orientation']}"
            )

    summary_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_file, summary_file
