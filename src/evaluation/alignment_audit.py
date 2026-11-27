"""Phase 7D Alignment Quality Review and Recovery Planning (audit-only)."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.detection.face_alignment import FaceAligner
from src.detection.face_detector import DetectedFace
from src.detection.pipeline import _draw_detection_overlay, _read_bgr_with_exif


@dataclass
class FallbackAuditRecord:
    """Detailed audit and recovery recommendation for one fallback_bbox_crop image."""

    filename: str
    anonymous_identity_id: str
    image_path: str
    processed_image_path: str
    original_width: int | None
    original_height: int | None
    crop_width: int | None
    crop_height: int | None
    bbox: list[float] | None
    detection_confidence: float | None
    landmarks_available: bool
    landmark_count: int
    failure_reason: str
    estimated_scale: float | None
    estimated_rotation_deg: float | None
    reprojection_error_px: float | None
    oob_ratio: float | None
    potential_recovery_option: str
    recommended_action: str  # "retry_alignment" | "keep_fallback" | "exclude_from_evaluation_pending_review"


def _evaluate_recovery_recommendation(
    conf: float | None,
    landmarks_available: bool,
    angle_deg: float | None,
    reproj_err: float | None,
    oob_ratio: float | None,
) -> tuple[str, str]:
    """Return an evidence-based (recovery_option, recommended_action) pair."""
    if not landmarks_available or angle_deg is None or reproj_err is None or oob_ratio is None:
        return (
            "Manual crop inspection required; 5-point landmarks unavailable or transform failed.",
            "exclude_from_evaluation_pending_review",
        )

    if reproj_err > 20.0 or abs(angle_deg) > 35.0:
        return (
            "Landmark geometry is unstable (high reprojection error or extreme rotation); "
            "do not weaken validation thresholds.",
            "exclude_from_evaluation_pending_review",
        )

    if oob_ratio > 0.50:
        return (
            "Over 50% of canonical face frame lies outside raw image bounds (tight close-up crop); "
            "exclude from primary 5pt benchmark or re-acquire uncropped photo.",
            "exclude_from_evaluation_pending_review",
        )

    if 0.35 < oob_ratio <= 0.50 and (conf is not None and conf >= 0.70):
        return (
            "Valid 5-point landmarks and low reprojection error, borderline OOB ratio (35%-50%); "
            "candidate for controlled Phase 7E retry with documented border padding review.",
            "retry_alignment",
        )

    return (
        "Keep existing padded bbox crop for diagnostic comparison only.",
        "keep_fallback",
    )


def run_phase7d_alignment_audit(
    multi_index_json: str | Path = "data/processed/embeddings/multi_identity_embeddings_index.json",
    dataset_csv: str | Path = "data/metadata/dataset.csv",
    detection_report_json: str | Path = "results/metrics/face_detection_report.json",
    report_json: str | Path = "results/metrics/phase7d_alignment_quality_report.json",
    summary_txt: str | Path = "results/logs/phase7d_alignment_quality_summary.txt",
    review_table_csv: str | Path = "results/metrics/phase7d_fallback_review_table.csv",
    contact_sheet_path: str | Path = "results/figures/phase7d_fallback_contact_sheet.jpg",
) -> dict[str, Any]:
    """Audit all ``fallback_bbox_crop`` images without modifying raw images, crops, or embeddings."""
    multi_data = json.loads(Path(multi_index_json).read_text(encoding="utf-8"))
    fb_records = [r for r in multi_data["records"] if r.get("alignment_type") == "fallback_bbox_crop"]

    csv_by_path: dict[str, dict[str, str]] = {}
    with Path(dataset_csv).open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            csv_by_path[row["image_path"]] = row

    det_data = json.loads(Path(detection_report_json).read_text(encoding="utf-8"))
    det_by_path = {r["image_path"]: r for r in det_data.get("records", [])}

    aligner = FaceAligner(output_size=(224, 224))
    audit_records: list[FallbackAuditRecord] = []
    sheet_items: list[tuple[FallbackAuditRecord, list[tuple[float, float]] | None]] = []

    for rec in fb_records:
        img_path = rec["image_path"]
        crop_path = rec.get("processed_image_path", "")
        csv_row = csv_by_path.get(img_path, {})
        det_row = det_by_path.get(img_path, {})

        orig_w = int(csv_row["image_width"]) if csv_row.get("image_width") else None
        orig_h = int(csv_row["image_height"]) if csv_row.get("image_height") else None

        crop_w: int | None = None
        crop_h: int | None = None
        if crop_path and Path(crop_path).is_file():
            with Image.open(crop_path) as cim:
                crop_w, crop_h = cim.size

        bbox = det_row.get("bbox")
        conf = det_row.get("detection_confidence")
        landmarks = det_row.get("landmarks")
        lm_avail = bool(landmarks and len(landmarks) == 5)
        lm_count = len(landmarks) if landmarks else 0
        fail_reason = det_row.get("detection_error") or csv_row.get("detection_error") or "unknown"

        est_scale: float | None = None
        est_angle: float | None = None
        reproj_err: float | None = None
        oob_ratio: float | None = None

        if lm_avail and orig_w is not None and orig_h is not None:
            src = np.asarray(landmarks, dtype=np.float32)
            transform, _ = cv2.estimateAffinePartial2D(src, aligner._dst_landmarks, method=cv2.LMEDS)
            if transform is not None and np.all(np.isfinite(transform)):
                est_scale = round(float(math.hypot(transform[0, 0], transform[0, 1])), 4)
                est_angle = round(float(math.degrees(math.atan2(transform[1, 0], transform[0, 0]))), 2)
                ones = np.ones((5, 1), dtype=np.float32)
                warped = (np.hstack([src, ones]) @ transform.T).astype(np.float32)
                reproj_err = round(
                    float(np.mean(np.linalg.norm(warped - aligner._dst_landmarks, axis=1))), 2
                )
                oob_ratio = round(aligner._compute_oob_fraction(transform, orig_w, orig_h), 4)

        rec_opt, rec_action = _evaluate_recovery_recommendation(
            conf=conf,
            landmarks_available=lm_avail,
            angle_deg=est_angle,
            reproj_err=reproj_err,
            oob_ratio=oob_ratio,
        )

        audit_rec = FallbackAuditRecord(
            filename=rec["original_filename"],
            anonymous_identity_id=rec["anonymous_identity_id"],
            image_path=img_path,
            processed_image_path=crop_path,
            original_width=orig_w,
            original_height=orig_h,
            crop_width=crop_w,
            crop_height=crop_h,
            bbox=bbox,
            detection_confidence=conf,
            landmarks_available=lm_avail,
            landmark_count=lm_count,
            failure_reason=fail_reason,
            estimated_scale=est_scale,
            estimated_rotation_deg=est_angle,
            reprojection_error_px=reproj_err,
            oob_ratio=oob_ratio,
            potential_recovery_option=rec_opt,
            recommended_action=rec_action,
        )
        audit_records.append(audit_rec)
        sheet_items.append((audit_rec, [tuple(p) for p in landmarks] if landmarks else None))

    # Save review table CSV
    tbl_file = Path(review_table_csv)
    tbl_file.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "filename",
        "anonymous_identity_id",
        "original_dimensions",
        "crop_dimensions",
        "detection_confidence",
        "landmarks_available",
        "oob_ratio",
        "reprojection_error_px",
        "estimated_rotation_deg",
        "failure_reason",
        "potential_recovery_option",
        "recommended_action",
    ]
    with tbl_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for ar in audit_records:
            writer.writerow(
                {
                    "filename": ar.filename,
                    "anonymous_identity_id": ar.anonymous_identity_id,
                    "original_dimensions": (
                        f"{ar.original_width}x{ar.original_height}"
                        if ar.original_width and ar.original_height
                        else "unknown"
                    ),
                    "crop_dimensions": (
                        f"{ar.crop_width}x{ar.crop_height}"
                        if ar.crop_width and ar.crop_height
                        else "unknown"
                    ),
                    "detection_confidence": ar.detection_confidence if ar.detection_confidence is not None else "unknown",
                    "landmarks_available": ar.landmarks_available,
                    "oob_ratio": ar.oob_ratio if ar.oob_ratio is not None else "unknown",
                    "reprojection_error_px": ar.reprojection_error_px if ar.reprojection_error_px is not None else "unknown",
                    "estimated_rotation_deg": ar.estimated_rotation_deg if ar.estimated_rotation_deg is not None else "unknown",
                    "failure_reason": ar.failure_reason,
                    "potential_recovery_option": ar.potential_recovery_option,
                    "recommended_action": ar.recommended_action,
                }
            )

    sheet_out = _create_fallback_contact_sheet(sheet_items, contact_sheet_path)

    action_counts: dict[str, int] = {}
    for ar in audit_records:
        action_counts[ar.recommended_action] = action_counts.get(ar.recommended_action, 0) + 1

    payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "fallback_count": len(audit_records),
        "action_counts": action_counts,
        "review_table_csv": tbl_file.as_posix(),
        "diagnostic_contact_sheet": sheet_out.as_posix(),
        "records": [asdict(ar) for ar in audit_records],
    }

    j_file = Path(report_json)
    j_file.parent.mkdir(parents=True, exist_ok=True)
    j_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    s_file = Path(summary_txt)
    s_file.parent.mkdir(parents=True, exist_ok=True)
    s_file.write_text(_format_summary(payload), encoding="utf-8")
    return payload


def _create_fallback_contact_sheet(
    items: list[tuple[FallbackAuditRecord, list[tuple[float, float]] | None]],
    output_path: str | Path,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not items:
        Image.new("RGB", (400, 120), color=(245, 245, 245)).save(out, format="JPEG")
        return out

    thumb = (200, 200)
    pad, gap, label_h = 14, 10, 46
    cols = 2
    pair_w = thumb[0] * 2 + gap
    pair_h = thumb[1] + label_h
    rows = math.ceil(len(items) / cols)

    sheet = Image.new("RGB", (cols * (pair_w + pad) + pad, rows * (pair_h + pad) + pad), color=(242, 244, 247))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for idx, (ar, lms) in enumerate(items, start=1):
        r = (idx - 1) // cols
        c = (idx - 1) % cols
        x0 = pad + c * (pair_w + pad)
        y0 = pad + r * (pair_h + pad)
        draw.rectangle([x0, y0, x0 + pair_w, y0 + pair_h], fill=(255, 255, 255), outline=(205, 208, 214))

        if Path(ar.image_path).is_file():
            bgr = _read_bgr_with_exif(Path(ar.image_path))
            face = (
                DetectedFace(bbox=tuple(ar.bbox), confidence=ar.detection_confidence or 0.0, landmarks=lms)
                if ar.bbox
                else None
            )
            left = _draw_detection_overlay(bgr, face)
            left.thumbnail(thumb, Image.Resampling.LANCZOS)
            sheet.paste(left, (x0 + (thumb[0] - left.width) // 2, y0 + (thumb[1] - left.height) // 2))

        rx0 = x0 + thumb[0] + gap
        if ar.processed_image_path and Path(ar.processed_image_path).is_file():
            with Image.open(ar.processed_image_path) as cim:
                right = cim.convert("RGB")
                right.thumbnail(thumb, Image.Resampling.LANCZOS)
                sheet.paste(right, (rx0 + (thumb[0] - right.width) // 2, y0 + (thumb[1] - right.height) // 2))

        draw.text((x0 + 6, y0 + thumb[1] + 4), f"[{idx:02d}] {ar.filename}", fill=(25, 25, 25), font=font)
        draw.text(
            (x0 + 6, y0 + thumb[1] + 22),
            f"OOB={ar.oob_ratio} | reproj={ar.reprojection_error_px}px | {ar.recommended_action}",
            fill=(75, 85, 99),
            font=font,
        )

    sheet.save(out, format="JPEG", quality=90)
    return out


def _format_summary(payload: dict[str, Any]) -> str:
    lines = [
        "=== Phase 7D: Alignment Quality Review & Recovery Planning ===",
        f"Generated At: {payload['generated_at']}",
        f"Total Fallback Images Audited: {payload['fallback_count']}",
        f"Recommended Action Counts: {payload['action_counts']}",
        "",
        "Per-Image Audit:",
    ]
    for r in payload["records"]:
        lines.append(
            f"  - {r['filename']} ({r['anonymous_identity_id']}) | "
            f"orig={r['original_width']}x{r['original_height']} | crop={r['crop_width']}x{r['crop_height']} | "
            f"conf={r['detection_confidence']} | oob={r['oob_ratio']} | reproj={r['reprojection_error_px']}px | "
            f"action={r['recommended_action']}"
        )
    return "\n".join(lines) + "\n"
