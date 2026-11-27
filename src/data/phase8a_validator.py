"""Phase 8A dataset validation after adding new images (read-only)."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

from src.data.evaluation_validator import validate_evaluation_dataset


def run_phase8a_validation(
    target_dir: str | Path = "data/raw/target_identity",
    other_dir: str | Path = "data/raw/other_identities",
    prior_index_json: str | Path = "data/processed/embeddings/multi_identity_embeddings_index.json",
    report_json: str | Path = "results/metrics/phase8a_dataset_validation_report.json",
    summary_txt: str | Path = "results/logs/phase8a_dataset_validation_summary.txt",
    new_images_csv: str | Path = "results/metrics/phase8a_new_images.csv",
    min_dimension: int = 80,
) -> dict[str, Any]:
    """Validate current raw dataset and identify newly added files without modifying anything."""
    prior_paths: set[str] = set()
    p_idx = Path(prior_index_json)
    if p_idx.is_file():
        data = json.loads(p_idx.read_text(encoding="utf-8"))
        prior_paths = {r["image_path"] for r in data.get("records", []) if r.get("image_path")}

    val_rep = validate_evaluation_dataset(
        target_dir=target_dir,
        other_dir=other_dir,
        min_dimension=min_dimension,
    )

    exact_dup_paths = {p for grp in val_rep.exact_duplicate_groups for p in grp}
    near_dup_paths: set[str] = set()
    for pair in val_rep.near_duplicate_pairs:
        near_dup_paths.add(pair["image_a"])
        near_dup_paths.add(pair["image_b"])

    new_entries = [e for e in val_rep.entries if e.image_path not in prior_paths]

    # Write CSV of newly added images
    csv_file = Path(new_images_csv)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "anonymous_identity_id",
        "filename",
        "image_path",
        "file_format",
        "readable",
        "width",
        "height",
        "below_min_dimension",
        "sha256",
        "exact_duplicate",
        "near_duplicate",
        "validation_status",
        "error",
    ]
    with csv_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for entry in new_entries:
            fmt = ""
            if entry.readable:
                try:
                    with Image.open(entry.image_path) as im:
                        fmt = im.format or Path(entry.image_path).suffix.lstrip(".").upper()
                except Exception:
                    fmt = ""
            is_exact = entry.image_path in exact_dup_paths
            is_near = entry.image_path in near_dup_paths
            status = "valid" if (entry.readable and not entry.below_min_dimension) else "invalid"
            writer.writerow(
                {
                    "anonymous_identity_id": entry.anonymous_identity_id,
                    "filename": entry.filename,
                    "image_path": entry.image_path,
                    "file_format": fmt,
                    "readable": entry.readable,
                    "width": entry.width if entry.width is not None else "",
                    "height": entry.height if entry.height is not None else "",
                    "below_min_dimension": entry.below_min_dimension,
                    "sha256": entry.sha256,
                    "exact_duplicate": is_exact,
                    "near_duplicate": is_near,
                    "validation_status": status,
                    "error": entry.error,
                }
            )

    new_counts_by_id: dict[str, int] = {}
    for e in new_entries:
        new_counts_by_id[e.anonymous_identity_id] = new_counts_by_id.get(e.anonymous_identity_id, 0) + 1

    ready_for_processing = (
        val_rep.unreadable_images == 0
        and len(val_rep.empty_identity_folders) == 0
        and val_rep.identity_image_counts.get("person_002", 0) == 10
        and val_rep.identity_image_counts.get("person_003", 0) == 10
    )

    payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "identity_image_counts": val_rep.identity_image_counts,
        "prior_record_count": len(prior_paths),
        "newly_added_count": len(new_entries),
        "newly_added_counts_by_identity": new_counts_by_id,
        "total_images": val_rep.total_images,
        "valid_readable_images": val_rep.readable_images,
        "invalid_unreadable_images": val_rep.unreadable_images,
        "below_min_dimension_images": val_rep.below_min_dimension_images,
        "empty_identity_folders": val_rep.empty_identity_folders,
        "exact_duplicate_groups": val_rep.exact_duplicate_groups,
        "near_duplicate_pairs": val_rep.near_duplicate_pairs,
        "new_images_csv": csv_file.as_posix(),
        "ready_for_processing": ready_for_processing,
        "entries": [asdict(e) for e in val_rep.entries],
    }

    j_file = Path(report_json)
    j_file.parent.mkdir(parents=True, exist_ok=True)
    j_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    s_file = Path(summary_txt)
    s_file.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "=== Phase 8A: Dataset Validation After Adding New Images ===",
        f"Generated At: {payload['generated_at']}",
        f"Identity Image Counts: {payload['identity_image_counts']}",
        f"Prior Indexed Records: {payload['prior_record_count']}",
        f"Newly Added Images: {payload['newly_added_count']} ({payload['newly_added_counts_by_identity']})",
        f"Total Images: {payload['total_images']} (Readable: {payload['valid_readable_images']}, Unreadable: {payload['invalid_unreadable_images']})",
        f"Below Min Dimension ({min_dimension}px): {len(payload['below_min_dimension_images'])}",
        f"Exact Duplicate Groups (SHA-256): {len(payload['exact_duplicate_groups'])}",
        f"Near-Duplicate Pairs (dHash <= 4): {len(payload['near_duplicate_pairs'])}",
        f"Ready for Processing: {payload['ready_for_processing']}",
        f"New Images CSV: {payload['new_images_csv']}",
    ]
    if payload["exact_duplicate_groups"]:
        lines.append("Exact Duplicate Groups:")
        for grp in payload["exact_duplicate_groups"]:
            lines.append(f"  - {grp}")
    if payload["near_duplicate_pairs"]:
        lines.append("Near-Duplicate Pairs:")
        for p in payload["near_duplicate_pairs"]:
            lines.append(
                f"  - {p['image_a']} <-> {p['image_b']} (dHash={p['dhash_hamming_distance']})"
            )
    s_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return payload
