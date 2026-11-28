"""End-to-end Phase 4 ArcFace feature extraction batch pipeline."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version as pkg_version
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

try:
    _INSIGHTFACE_VERSION = f"insightface-{pkg_version('insightface')}"
except PackageNotFoundError:
    _INSIGHTFACE_VERSION = "insightface-unknown"

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.data_validator import (
    REQUIRED_METADATA_COLUMNS,
    TECHNICAL_METADATA_COLUMNS,
    backup_metadata_csv,
)
from src.detection.pipeline import DETECTION_METADATA_COLUMNS
from src.recognition.feature_extractor import FeatureExtractor

EMBEDDING_METADATA_COLUMNS: tuple[str, ...] = (
    "embedding_extracted",
    "embedding_file",
    "embedding_index",
    "embedding_dim",
    "embedding_model",
    "extraction_status",
    "extraction_error",
)

VALID_ALIGNMENT_STATUSES: tuple[str, ...] = ("aligned_5pt", "fallback_bbox_crop")


@dataclass
class ExtractionRecord:
    """Traceable embedding extraction record for a single dataset image."""

    original_filename: str
    image_path: str
    processed_image_path: str
    embedding_file: str
    embedding_index: int | None
    alignment_type: str
    model_name: str
    model_version: str
    embedding_dim: int | None
    extraction_status: str  # "extracted" | "skipped" | "failed"
    raw_l2_norm: float | None = None
    final_l2_norm: float | None = None
    error: str = ""


@dataclass
class ExtractionSummary:
    """Aggregated summary of a feature extraction batch run."""

    total_records: int = 0
    extracted_count: int = 0
    failed_count: int = 0
    skipped_count: int = 0
    embedding_dim: int = 512
    model_name: str = "arcface_w600k_r50"
    model_version: str = _INSIGHTFACE_VERSION
    runtime_provider: str = "CPUExecutionProvider"
    duration_seconds: float = 0.0
    alignment_breakdown: dict[str, int] = field(default_factory=dict)
    records: list[ExtractionRecord] = field(default_factory=list)


def run_feature_extraction(
    metadata_csv: str | Path = "data/metadata/dataset.csv",
    embeddings_dir: str | Path = "data/processed/embeddings",
    extractor: FeatureExtractor | None = None,
    model_name: str = "arcface_w600k_r50",
    project_root: str | Path | None = None,
) -> tuple[ExtractionSummary, np.ndarray]:
    """Extract ArcFace embeddings for all valid aligned faces in ``dataset.csv``."""
    root = Path(project_root) if project_root is not None else Path.cwd()
    csv_file = Path(metadata_csv)
    if not csv_file.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {csv_file}")

    ext = extractor or FeatureExtractor()
    out_dir = Path(embeddings_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "target_identity_embeddings.npz"
    index_path = out_dir / "embeddings_index.json"

    try:
        rel_npz = npz_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel_npz = npz_path.as_posix()

    with csv_file.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    start_time = time.perf_counter()
    summary = ExtractionSummary(
        total_records=len(rows),
        embedding_dim=ext.embedding_dim,
        model_name=model_name,
        model_version=_INSIGHTFACE_VERSION,
        runtime_provider=ext.provider,
        alignment_breakdown={"aligned_5pt": 0, "fallback_bbox_crop": 0, "skipped_invalid": 0},
    )

    vectors: list[np.ndarray] = []
    valid_paths: list[str] = []
    valid_alignments: list[str] = []

    for row in rows:
        img_path = row.get("image_path", "")
        orig_name = Path(img_path).name
        proc_path = row.get("processed_image_path", "")
        align_status = row.get("alignment_status", "")
        face_detected = row.get("face_detected", "") == "True"

        if not face_detected or align_status not in VALID_ALIGNMENT_STATUSES or not proc_path:
            summary.skipped_count += 1
            summary.alignment_breakdown["skipped_invalid"] += 1
            summary.records.append(
                ExtractionRecord(
                    original_filename=orig_name,
                    image_path=img_path,
                    processed_image_path=proc_path,
                    embedding_file="",
                    embedding_index=None,
                    alignment_type=align_status or "unknown",
                    model_name=summary.model_name,
                    model_version=summary.model_version,
                    embedding_dim=None,
                    extraction_status="skipped",
                    error=f"Skipped due to detection/alignment status '{align_status}'.",
                )
            )
            continue

        try:
            vec = ext.extract_from_file(root / proc_path if not Path(proc_path).is_absolute() else proc_path)
            emb_idx = len(vectors)
            vectors.append(vec)
            valid_paths.append(img_path)
            valid_alignments.append(align_status)

            summary.extracted_count += 1
            summary.alignment_breakdown[align_status] = summary.alignment_breakdown.get(align_status, 0) + 1
            summary.records.append(
                ExtractionRecord(
                    original_filename=orig_name,
                    image_path=img_path,
                    processed_image_path=proc_path,
                    embedding_file=rel_npz,
                    embedding_index=emb_idx,
                    alignment_type=align_status,
                    model_name=summary.model_name,
                    model_version=summary.model_version,
                    embedding_dim=int(vec.shape[0]),
                    extraction_status="extracted",
                    final_l2_norm=round(float(np.linalg.norm(vec)), 6),
                )
            )
        except Exception as exc:
            summary.failed_count += 1
            summary.records.append(
                ExtractionRecord(
                    original_filename=orig_name,
                    image_path=img_path,
                    processed_image_path=proc_path,
                    embedding_file="",
                    embedding_index=None,
                    alignment_type=align_status,
                    model_name=summary.model_name,
                    model_version=summary.model_version,
                    embedding_dim=None,
                    extraction_status="failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    summary.duration_seconds = round(time.perf_counter() - start_time, 3)

    if vectors:
        emb_matrix = np.vstack(vectors).astype(np.float32)
    else:
        emb_matrix = np.empty((0, ext.embedding_dim), dtype=np.float32)

    np.savez_compressed(
        npz_path,
        embeddings=emb_matrix,
        image_paths=np.asarray(valid_paths),
        alignment_types=np.asarray(valid_alignments),
    )

    index_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model_name": summary.model_name,
        "model_version": summary.model_version,
        "embedding_dim": summary.embedding_dim,
        "embedding_file": rel_npz,
        "total_extracted": summary.extracted_count,
        "records": [asdict(r) for r in summary.records],
    }
    index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")

    return summary, emb_matrix


def update_metadata_with_embeddings(
    csv_path: str | Path,
    summary: ExtractionSummary,
    backup_dir: str | Path = "results/logs",
) -> tuple[Path, Path | None]:
    """Update ``dataset.csv`` with Phase 4 embedding references while preserving all prior columns."""
    csv_file = Path(csv_path)
    backup_path = backup_metadata_csv(csv_file, backup_dir=backup_dir)

    with csv_file.open("r", newline="", encoding="utf-8") as handle:
        existing_rows = list(csv.DictReader(handle))

    rec_by_path = {r.image_path: r for r in summary.records}
    fieldnames = (
        list(REQUIRED_METADATA_COLUMNS)
        + list(TECHNICAL_METADATA_COLUMNS)
        + list(DETECTION_METADATA_COLUMNS)
        + list(EMBEDDING_METADATA_COLUMNS)
    )

    with csv_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for prev in existing_rows:
            out_row = {col: prev.get(col, "") for col in fieldnames}
            rec = rec_by_path.get(prev["image_path"])
            if rec is not None:
                extracted = rec.extraction_status == "extracted"
                out_row["embedding_extracted"] = str(extracted)
                out_row["embedding_file"] = rec.embedding_file
                out_row["embedding_index"] = str(rec.embedding_index) if rec.embedding_index is not None else ""
                out_row["embedding_dim"] = str(rec.embedding_dim) if rec.embedding_dim is not None else ""
                out_row["embedding_model"] = rec.model_name if extracted else ""
                out_row["extraction_status"] = rec.extraction_status
                out_row["extraction_error"] = rec.error
            writer.writerow(out_row)

    return csv_file, backup_path


def save_extraction_reports(
    summary: ExtractionSummary,
    emb_matrix: np.ndarray,
    json_path: str | Path = "results/metrics/feature_extraction_report.json",
    summary_path: str | Path = "results/logs/feature_extraction_summary.txt",
    figure_path: str | Path = "results/figures/embedding_statistics.png",
) -> tuple[Path, Path, Path]:
    """Save JSON report, TXT summary, and embedding norm/dimension distribution plot."""
    json_file = Path(json_path)
    json_file.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model_name": summary.model_name,
        "model_version": summary.model_version,
        "runtime_provider": summary.runtime_provider,
        "embedding_dim": summary.embedding_dim,
        "total_processed_records": summary.total_records,
        "embeddings_extracted": summary.extracted_count,
        "failed_extractions": summary.failed_count,
        "skipped_images": summary.skipped_count,
        "extraction_duration_seconds": summary.duration_seconds,
        "alignment_type_breakdown": summary.alignment_breakdown,
        "records": [asdict(r) for r in summary.records],
    }
    json_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary_file = Path(summary_path)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "=== Phase 4: Pretrained ArcFace Feature Extraction Summary ===",
        f"Generated At: {payload['generated_at']}",
        f"Model: {summary.model_name} ({summary.model_version})",
        f"Runtime Provider: {summary.runtime_provider}",
        f"Embedding Dimension: {summary.embedding_dim}",
        f"Total Dataset Records: {summary.total_records}",
        f"Embeddings Successfully Extracted: {summary.extracted_count}",
        f"Failed Extractions: {summary.failed_count}",
        f"Skipped Images (no_face / invalid): {summary.skipped_count}",
        f"Extraction Duration: {summary.duration_seconds:.3f} s",
        "Alignment-Type Breakdown:",
        f"  - aligned_5pt: {summary.alignment_breakdown.get('aligned_5pt', 0)}",
        f"  - fallback_bbox_crop: {summary.alignment_breakdown.get('fallback_bbox_crop', 0)}",
        f"  - skipped_invalid: {summary.alignment_breakdown.get('skipped_invalid', 0)}",
    ]
    summary_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig_file = Path(figure_path)
    fig_file.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    if len(emb_matrix) > 0:
        norms = np.linalg.norm(emb_matrix, axis=1)
        dim_means = emb_matrix.mean(axis=0)
        dim_stds = emb_matrix.std(axis=0)

        norm_range = (float(norms.min()) - 1e-4, float(norms.max()) + 1e-4) if np.ptp(norms) < 1e-4 else None
        axes[0].hist(norms, bins=5 if norm_range else 10, range=norm_range, color="#4C78A8", edgecolor="white")
        axes[0].set_title("Embedding L2 Norm Distribution")
        axes[0].set_xlabel("L2 Norm")
        axes[0].set_ylabel("Count")

        axes[1].plot(dim_means, label="Mean per dim", color="#4C78A8", linewidth=1.0)
        axes[1].fill_between(
            range(len(dim_means)),
            dim_means - dim_stds,
            dim_means + dim_stds,
            alpha=0.25,
            color="#72B7B2",
            label="±1 Std",
        )
        axes[1].set_title("Per-Dimension Embedding Statistics (512-D)")
        axes[1].set_xlabel("Dimension Index")
        axes[1].set_ylabel("Value")
        axes[1].legend()
    plt.tight_layout()
    fig.savefig(fig_file, dpi=150)
    plt.close(fig)

    return json_file, summary_file, fig_file
