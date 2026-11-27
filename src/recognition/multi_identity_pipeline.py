"""Phase 7B multi-identity face detection, alignment, and ArcFace embedding extraction."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.data.evaluation_validator import discover_identity_folders
from src.detection.face_alignment import FaceAligner
from src.detection.face_detector import FaceDetector, select_target_face
from src.detection.pipeline import _detect_with_orientation_fallback, _read_bgr_with_exif
from src.recognition.feature_extractor import FeatureExtractor
from src.utils.image_utils import DEFAULT_IMAGE_EXTENSIONS


@dataclass
class MultiIdentityRecord:
    """Traceable record for a single image in the multi-identity index."""

    anonymous_identity_id: str
    original_filename: str
    image_path: str
    processed_image_path: str
    embedding_file: str
    embedding_index: int | None
    detection_status: str  # "detected" | "no_face" | "failed"
    detection_confidence: float | None
    alignment_type: str
    embedding_dim: int | None
    l2_norm: float | None
    processing_status: str  # "extracted" | "skipped" | "failed"
    error: str = ""


@dataclass
class MultiIdentitySummary:
    """Summary of Phase 7B processing for non-target identities."""

    generated_at: str
    identities_processed: list[str]
    per_identity_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    total_images_processed: int = 0
    total_valid_embeddings: int = 0
    total_failed_or_skipped: int = 0
    embedding_dim: int = 512
    records: list[MultiIdentityRecord] = field(default_factory=list)


def process_other_identities(
    other_dir: str | Path = "data/raw/other_identities",
    processed_other_dir: str | Path = "data/processed/other_identities",
    other_embeddings_npz: str | Path = "data/processed/embeddings/other_identities_embeddings.npz",
    target_index_json: str | Path = "data/processed/embeddings/embeddings_index.json",
    multi_index_json: str | Path = "data/processed/embeddings/multi_identity_embeddings_index.json",
    report_json: str | Path = "results/metrics/phase7b_other_identities_report.json",
    summary_txt: str | Path = "results/logs/phase7b_other_identities_summary.txt",
    detector: FaceDetector | None = None,
    aligner: FaceAligner | None = None,
    extractor: FeatureExtractor | None = None,
    extensions: tuple[str, ...] = DEFAULT_IMAGE_EXTENSIONS,
    project_root: str | Path | None = None,
) -> tuple[MultiIdentitySummary, np.ndarray]:
    """Process ``other_identities/`` images without modifying ``target_identity`` outputs."""
    root = Path(project_root) if project_root is not None else Path.cwd()
    det = detector or FaceDetector()
    aln = aligner or FaceAligner()
    ext = extractor or FeatureExtractor()

    identity_map, _ = discover_identity_folders(
        target_dir=root / "__nonexistent_target__",
        other_dir=other_dir,
        extensions=extensions,
    )

    npz_path = Path(other_embeddings_npz)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        rel_npz = npz_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel_npz = npz_path.as_posix()

    proc_root = Path(processed_other_dir)
    proc_root.mkdir(parents=True, exist_ok=True)

    summary = MultiIdentitySummary(
        generated_at=datetime.now().isoformat(timespec="seconds"),
        identities_processed=list(identity_map.keys()),
        embedding_dim=ext.embedding_dim,
    )

    vectors: list[np.ndarray] = []
    vec_identities: list[str] = []
    vec_paths: list[str] = []
    vec_alignments: list[str] = []

    for anon_id, img_paths in identity_map.items():
        id_out_dir = proc_root / anon_id
        id_out_dir.mkdir(parents=True, exist_ok=True)
        counts = {
            "total": len(img_paths),
            "detected": 0,
            "aligned_5pt": 0,
            "fallback_bbox_crop": 0,
            "extracted": 0,
            "failed_or_skipped": 0,
        }

        for img_path in img_paths:
            summary.total_images_processed += 1
            try:
                rel_img = img_path.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                rel_img = img_path.as_posix()

            try:
                bgr_raw = _read_bgr_with_exif(img_path)
                bgr, faces, _ = _detect_with_orientation_fallback(bgr_raw, det)
                h, w = bgr.shape[:2]
                target = select_target_face(faces, w, h)

                if target is None:
                    counts["failed_or_skipped"] += 1
                    summary.total_failed_or_skipped += 1
                    summary.records.append(
                        MultiIdentityRecord(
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

                counts["detected"] += 1
                aligned = aln.align(bgr, landmarks=target.landmarks, bbox=target.bbox)
                if aligned.aligned_image is None or aligned.status == "alignment_failed":
                    counts["failed_or_skipped"] += 1
                    summary.total_failed_or_skipped += 1
                    summary.records.append(
                        MultiIdentityRecord(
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
                    counts["aligned_5pt"] += 1
                else:
                    counts["fallback_bbox_crop"] += 1

                crop_file = id_out_dir / f"{img_path.stem}_aligned.jpg"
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
                vec_identities.append(anon_id)
                vec_paths.append(rel_img)
                vec_alignments.append(aligned.status)

                counts["extracted"] += 1
                summary.total_valid_embeddings += 1
                summary.records.append(
                    MultiIdentityRecord(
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
                    )
                )
            except Exception as exc:
                counts["failed_or_skipped"] += 1
                summary.total_failed_or_skipped += 1
                summary.records.append(
                    MultiIdentityRecord(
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

        summary.per_identity_counts[anon_id] = counts

    emb_matrix = (
        np.vstack(vectors).astype(np.float32)
        if vectors
        else np.empty((0, ext.embedding_dim), dtype=np.float32)
    )
    np.savez_compressed(
        npz_path,
        embeddings=emb_matrix,
        anonymous_identity_ids=np.asarray(vec_identities),
        image_paths=np.asarray(vec_paths),
        alignment_types=np.asarray(vec_alignments),
    )

    _write_multi_identity_index(
        target_index_json=target_index_json,
        other_records=summary.records,
        multi_index_json=multi_index_json,
    )
    _save_phase7b_reports(summary, report_json, summary_txt)
    return summary, emb_matrix


def _write_multi_identity_index(
    target_index_json: str | Path,
    other_records: list[MultiIdentityRecord],
    multi_index_json: str | Path,
) -> Path:
    """Combine Phase 4 target_001 index and new other_identities records into a separate index."""
    combined_records: list[dict[str, Any]] = []
    t_path = Path(target_index_json)
    if t_path.is_file():
        t_data = json.loads(t_path.read_text(encoding="utf-8"))
        for rec in t_data.get("records", []):
            status = rec.get("extraction_status", "")
            combined_records.append(
                {
                    "anonymous_identity_id": "target_001",
                    "original_filename": rec.get("original_filename", ""),
                    "image_path": rec.get("image_path", ""),
                    "processed_image_path": rec.get("processed_image_path", ""),
                    "embedding_file": rec.get("embedding_file", ""),
                    "embedding_index": rec.get("embedding_index"),
                    "detection_status": "detected" if status == "extracted" else "no_face",
                    "alignment_type": rec.get("alignment_type", ""),
                    "embedding_dim": rec.get("embedding_dim"),
                    "processing_status": status,
                    "error": rec.get("error", ""),
                }
            )

    for rec in other_records:
        combined_records.append(asdict(rec))

    identities = sorted({r["anonymous_identity_id"] for r in combined_records})
    valid_count = sum(1 for r in combined_records if r["processing_status"] == "extracted")
    out_file = Path(multi_index_json)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "identities": identities,
        "total_records": len(combined_records),
        "total_valid_embeddings": valid_count,
        "records": combined_records,
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_file


def _save_phase7b_reports(
    summary: MultiIdentitySummary,
    report_json: str | Path,
    summary_txt: str | Path,
) -> None:
    j_file = Path(report_json)
    j_file.parent.mkdir(parents=True, exist_ok=True)
    j_file.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")

    s_file = Path(summary_txt)
    s_file.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "=== Phase 7B: Multi-Identity Processing & Embedding Extraction Summary ===",
        f"Generated At: {summary.generated_at}",
        f"Identities Processed: {summary.identities_processed}",
        f"Total Images Processed: {summary.total_images_processed}",
        f"Total Valid Embeddings: {summary.total_valid_embeddings} (dim={summary.embedding_dim})",
        f"Total Failed/Skipped: {summary.total_failed_or_skipped}",
        "",
        "Per-Identity Breakdown:",
    ]
    for anon_id, cnt in summary.per_identity_counts.items():
        lines.append(f"  - {anon_id}: {cnt}")
    s_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
