"""Phase 8B incremental face detection, alignment, and ArcFace extraction for new images."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.detection.face_alignment import FaceAligner
from src.detection.face_detector import FaceDetector, select_target_face
from src.detection.pipeline import _detect_with_orientation_fallback, _read_bgr_with_exif
from src.recognition.feature_extractor import FeatureExtractor


@dataclass
class Phase8BRecord:
    """Processing record for one newly added Phase 8A image."""

    anonymous_identity_id: str
    original_filename: str
    image_path: str
    processed_image_path: str
    embedding_file: str
    embedding_index: int | None
    detection_status: str  # "detected" | "no_face" | "failed"
    detection_confidence: float | None
    alignment_type: str  # "aligned_5pt" | "fallback_bbox_crop" | "alignment_failed" | "no_face" | "failed"
    embedding_dim: int | None
    l2_norm: float | None
    processing_status: str  # "extracted" | "skipped" | "failed"
    error: str = ""


@dataclass
class Phase8BSummary:
    """Summary of Phase 8B incremental processing."""

    generated_at: str
    new_images_processed: int = 0
    detection_success_count: int = 0
    strict_alignment_success_count: int = 0
    fallback_count: int = 0
    no_face_or_rejected_count: int = 0
    valid_new_embeddings: int = 0
    per_identity_new_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    final_embedding_counts_per_identity: dict[str, int] = field(default_factory=dict)
    records: list[Phase8BRecord] = field(default_factory=list)


def run_phase8b_incremental(
    new_images_csv: str | Path = "results/metrics/phase8a_new_images.csv",
    prior_multi_index_json: str | Path = "data/processed/embeddings/multi_identity_embeddings_index.json",
    crops_dir: str | Path = "data/processed/phase8b_crops",
    new_embeddings_npz: str | Path = "data/processed/embeddings/phase8b_new_embeddings.npz",
    new_multi_index_json: str | Path = "data/processed/embeddings/multi_identity_embeddings_index_v2.json",
    manifest_csv: str | Path = "results/metrics/phase8b_processing_manifest.csv",
    report_json: str | Path = "results/metrics/phase8b_processing_report.json",
    summary_txt: str | Path = "results/logs/phase8b_processing_summary.txt",
    detector: FaceDetector | None = None,
    aligner: FaceAligner | None = None,
    extractor: FeatureExtractor | None = None,
    project_root: str | Path | None = None,
) -> tuple[Phase8BSummary, np.ndarray]:
    """Process only the newly added images from Phase 8A without touching prior outputs."""
    root = Path(project_root) if project_root is not None else Path.cwd()
    csv_path = Path(new_images_csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Phase 8A new-images CSV not found: {csv_path}")

    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        new_rows = list(csv.DictReader(handle))

    prior_data = json.loads(Path(prior_multi_index_json).read_text(encoding="utf-8"))
    prior_records = list(prior_data.get("records", []))
    prior_paths = {r["image_path"] for r in prior_records}

    # Deduplicate and verify no overlap with prior records
    seen_new: set[str] = set()
    unique_new_rows: list[dict[str, str]] = []
    for row in new_rows:
        p = row["image_path"]
        if p in prior_paths or p in seen_new:
            continue
        seen_new.add(p)
        unique_new_rows.append(row)

    det = detector or FaceDetector()
    aln = aligner or FaceAligner(output_size=(224, 224))
    ext = extractor or FeatureExtractor()

    crop_root = Path(crops_dir)
    crop_root.mkdir(parents=True, exist_ok=True)
    npz_path = Path(new_embeddings_npz)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        rel_npz = npz_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel_npz = npz_path.as_posix()

    summary = Phase8BSummary(
        generated_at=datetime.now().isoformat(timespec="seconds"),
        new_images_processed=len(unique_new_rows),
    )

    vectors: list[np.ndarray] = []
    vec_ids: list[str] = []
    vec_paths: list[str] = []
    vec_aligns: list[str] = []

    for row in unique_new_rows:
        anon_id = row["anonymous_identity_id"]
        rel_img = row["image_path"]
        img_path = root / rel_img if not Path(rel_img).is_absolute() else Path(rel_img)
        id_counts = summary.per_identity_new_counts.setdefault(
            anon_id,
            {"processed": 0, "detected": 0, "aligned_5pt": 0, "fallback_bbox_crop": 0, "no_face_or_rejected": 0, "extracted": 0},
        )
        id_counts["processed"] += 1

        try:
            bgr_raw = _read_bgr_with_exif(img_path)
            bgr, faces, _ = _detect_with_orientation_fallback(bgr_raw, det)
            h, w = bgr.shape[:2]
            target = select_target_face(faces, w, h)

            if target is None:
                summary.no_face_or_rejected_count += 1
                id_counts["no_face_or_rejected"] += 1
                summary.records.append(
                    Phase8BRecord(
                        anonymous_identity_id=anon_id,
                        original_filename=img_path.name,
                        image_path=rel_img,
                        processed_image_path="",
                        embedding_file="",
                        embedding_index=None,
                        detection_status="no_face",
                        detection_confidence=None,
                        alignment_type="no_face",
                        embedding_dim=None,
                        l2_norm=None,
                        processing_status="skipped",
                        error="No face detected above threshold.",
                    )
                )
                continue

            summary.detection_success_count += 1
            id_counts["detected"] += 1

            aligned = aln.align(bgr, landmarks=target.landmarks, bbox=target.bbox)
            if aligned.aligned_image is None or aligned.status == "alignment_failed":
                summary.no_face_or_rejected_count += 1
                id_counts["no_face_or_rejected"] += 1
                summary.records.append(
                    Phase8BRecord(
                        anonymous_identity_id=anon_id,
                        original_filename=img_path.name,
                        image_path=rel_img,
                        processed_image_path="",
                        embedding_file="",
                        embedding_index=None,
                        detection_status="detected",
                        detection_confidence=round(target.confidence, 4),
                        alignment_type="alignment_failed",
                        embedding_dim=None,
                        l2_norm=None,
                        processing_status="failed",
                        error=aligned.reason or "Alignment failed quality checks.",
                    )
                )
                continue

            if aligned.status == "aligned_5pt":
                summary.strict_alignment_success_count += 1
                id_counts["aligned_5pt"] += 1
            else:
                summary.fallback_count += 1
                id_counts["fallback_bbox_crop"] += 1

            id_crop_dir = crop_root / anon_id
            id_crop_dir.mkdir(parents=True, exist_ok=True)
            crop_file = id_crop_dir / f"{img_path.stem}_aligned.jpg"
            cv2.imwrite(str(crop_file), aligned.aligned_image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            try:
                rel_crop = crop_file.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                rel_crop = crop_file.as_posix()

            emb = ext.extract_embedding(aligned.aligned_image)
            norm = float(np.linalg.norm(emb))
            if emb.shape != (ext.embedding_dim,) or not np.all(np.isfinite(emb)):
                raise ValueError("Invalid embedding shape or non-finite values.")

            emb_idx = len(vectors)
            vectors.append(emb)
            vec_ids.append(anon_id)
            vec_paths.append(rel_img)
            vec_aligns.append(aligned.status)

            summary.valid_new_embeddings += 1
            id_counts["extracted"] += 1
            summary.records.append(
                Phase8BRecord(
                    anonymous_identity_id=anon_id,
                    original_filename=img_path.name,
                    image_path=rel_img,
                    processed_image_path=rel_crop,
                    embedding_file=rel_npz,
                    embedding_index=emb_idx,
                    detection_status="detected",
                    detection_confidence=round(target.confidence, 4),
                    alignment_type=aligned.status,
                    embedding_dim=int(emb.shape[0]),
                    l2_norm=round(norm, 6),
                    processing_status="extracted",
                    error=aligned.reason if aligned.status == "fallback_bbox_crop" else "",
                )
            )
        except Exception as exc:
            summary.no_face_or_rejected_count += 1
            id_counts["no_face_or_rejected"] += 1
            summary.records.append(
                Phase8BRecord(
                    anonymous_identity_id=anon_id,
                    original_filename=img_path.name,
                    image_path=rel_img,
                    processed_image_path="",
                    embedding_file="",
                    embedding_index=None,
                    detection_status="failed",
                    detection_confidence=None,
                    alignment_type="failed",
                    embedding_dim=None,
                    l2_norm=None,
                    processing_status="failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    emb_matrix = (
        np.vstack(vectors).astype(np.float32)
        if vectors
        else np.empty((0, ext.embedding_dim), dtype=np.float32)
    )
    np.savez_compressed(
        npz_path,
        embeddings=emb_matrix,
        anonymous_identity_ids=np.asarray(vec_ids),
        image_paths=np.asarray(vec_paths),
        alignment_types=np.asarray(vec_aligns),
    )

    # Build v2 unified index (preserving all prior records + adding Phase 8B records)
    combined_records = list(prior_records) + [asdict(r) for r in summary.records]
    final_counts: dict[str, int] = {}
    for rec in combined_records:
        if rec.get("processing_status") == "extracted":
            aid = rec["anonymous_identity_id"]
            final_counts[aid] = final_counts.get(aid, 0) + 1
    summary.final_embedding_counts_per_identity = dict(sorted(final_counts.items()))

    v2_payload = {
        "generated_at": summary.generated_at,
        "identities": sorted({r["anonymous_identity_id"] for r in combined_records}),
        "total_records": len(combined_records),
        "total_valid_embeddings": sum(final_counts.values()),
        "valid_embeddings_per_identity": summary.final_embedding_counts_per_identity,
        "records": combined_records,
    }
    v2_path = Path(new_multi_index_json)
    v2_path.parent.mkdir(parents=True, exist_ok=True)
    v2_path.write_text(json.dumps(v2_payload, indent=2), encoding="utf-8")

    # Save manifest CSV
    man_file = Path(manifest_csv)
    man_file.parent.mkdir(parents=True, exist_ok=True)
    with man_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "anonymous_identity_id",
                "original_filename",
                "image_path",
                "detection_status",
                "detection_confidence",
                "alignment_type",
                "processed_image_path",
                "processing_status",
                "embedding_file",
                "embedding_index",
                "error",
            ],
        )
        writer.writeheader()
        for r in summary.records:
            writer.writerow(
                {
                    "anonymous_identity_id": r.anonymous_identity_id,
                    "original_filename": r.original_filename,
                    "image_path": r.image_path,
                    "detection_status": r.detection_status,
                    "detection_confidence": r.detection_confidence if r.detection_confidence is not None else "",
                    "alignment_type": r.alignment_type,
                    "processed_image_path": r.processed_image_path,
                    "processing_status": r.processing_status,
                    "embedding_file": r.embedding_file,
                    "embedding_index": r.embedding_index if r.embedding_index is not None else "",
                    "error": r.error,
                }
            )

    # Save JSON and TXT reports
    j_file = Path(report_json)
    j_file.parent.mkdir(parents=True, exist_ok=True)
    j_file.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")

    s_file = Path(summary_txt)
    s_file.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "=== Phase 8B: Incremental Face Processing Summary ===",
        f"Generated At: {summary.generated_at}",
        f"New Images Processed: {summary.new_images_processed}",
        f"Detection Successes: {summary.detection_success_count}",
        f"Strict 5-Point Alignment Successes: {summary.strict_alignment_success_count}",
        f"Fallback Alignments: {summary.fallback_count}",
        f"No-Face or Rejected: {summary.no_face_or_rejected_count}",
        f"Valid New Embeddings Extracted: {summary.valid_new_embeddings}",
        f"Final Valid Embeddings Per Identity (v2 Index): {summary.final_embedding_counts_per_identity}",
        f"Total Valid Embeddings (v2 Index): {sum(final_counts.values())} / {len(combined_records)} records",
    ]
    s_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return summary, emb_matrix
