"""Dataset integrity, technical inspection, and metadata synchronization utilities."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, UnidentifiedImageError

from src.data.dataset_loader import list_image_files
from src.utils.image_utils import DEFAULT_IMAGE_EXTENSIONS, get_mode_channels

REQUIRED_METADATA_COLUMNS: tuple[str, ...] = (
    "image_path",
    "identity_id",
    "age_group",
    "age",
    "source",
    "quality",
    "split",
)

TECHNICAL_METADATA_COLUMNS: tuple[str, ...] = (
    "image_width",
    "image_height",
    "image_mode",
    "file_size_bytes",
    "image_valid",
    "image_hash",
)

VALID_AGE_GROUPS: tuple[str, ...] = ("childhood", "teenage", "adult", "unknown")


@dataclass
class ImageRecord:
    """Technical inspection record for a single dataset image file."""

    image_path: str
    file_name: str
    file_extension: str
    file_size_bytes: int
    image_width: int | None
    image_height: int | None
    image_mode: str | None
    num_channels: int | None
    image_valid: bool
    image_hash: str
    is_duplicate: bool = False
    error: str | None = None


@dataclass
class ValidationReport:
    """Summary of dataset validation checks."""

    dataset_dir: str
    supported_extensions: list[str]
    total_records: int = 0
    valid_count: int = 0
    invalid_count: int = 0
    exact_duplicate_group_count: int = 0
    exact_duplicate_extra_files: int = 0
    total_size_bytes: int = 0
    dimension_summary: dict[str, Any] = field(default_factory=dict)
    invalid_files: list[dict[str, str]] = field(default_factory=list)
    duplicate_groups: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    records: list[ImageRecord] = field(default_factory=list)
    is_valid: bool = True


def validate_metadata_schema(columns: Iterable[str]) -> bool:
    """Verify that all required metadata columns are present."""
    column_set = set(columns)
    return all(col in column_set for col in REQUIRED_METADATA_COLUMNS)


def compute_file_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file's raw bytes without modifying it."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def inspect_image(file_path: Path, project_root: Path | None = None) -> ImageRecord:
    """Inspect a single image file for readability, dimensions, mode, and content hash."""
    root = project_root or Path.cwd()
    try:
        rel_path = file_path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel_path = file_path.as_posix()

    file_size = file_path.stat().st_size
    file_hash = compute_file_sha256(file_path)

    try:
        with Image.open(file_path) as img:
            img.verify()
        with Image.open(file_path) as img:
            img.load()
            width, height = img.size
            mode = img.mode
            channels = get_mode_channels(mode)
        return ImageRecord(
            image_path=rel_path,
            file_name=file_path.name,
            file_extension=file_path.suffix.lower(),
            file_size_bytes=file_size,
            image_width=width,
            image_height=height,
            image_mode=mode,
            num_channels=channels,
            image_valid=True,
            image_hash=file_hash,
        )
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return ImageRecord(
            image_path=rel_path,
            file_name=file_path.name,
            file_extension=file_path.suffix.lower(),
            file_size_bytes=file_size,
            image_width=None,
            image_height=None,
            image_mode=None,
            num_channels=None,
            image_valid=False,
            image_hash=file_hash,
            error=f"{type(exc).__name__}: {exc}",
        )


def validate_dataset(
    raw_dir: str | Path = "data/raw/target_identity",
    extensions: tuple[str, ...] = DEFAULT_IMAGE_EXTENSIONS,
    project_root: str | Path | None = None,
) -> ValidationReport:
    """Validate all supported image files in ``raw_dir`` (including nested folders)."""
    root = Path(project_root) if project_root is not None else Path.cwd()
    target_dir = Path(raw_dir)
    image_files = list_image_files(target_dir, extensions=extensions, recursive=True)

    records = [inspect_image(path, project_root=root) for path in image_files]

    hash_groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in records:
        hash_groups[rec.image_hash].append(rec)

    duplicate_groups: list[dict[str, Any]] = []
    extra_duplicates = 0
    for file_hash, group in hash_groups.items():
        if len(group) > 1:
            for rec in group:
                rec.is_duplicate = True
            extra_duplicates += len(group) - 1
            duplicate_groups.append(
                {
                    "sha256": file_hash,
                    "count": len(group),
                    "files": [r.image_path for r in group],
                }
            )

    valid_records = [r for r in records if r.image_valid]
    invalid_records = [r for r in records if not r.image_valid]

    dim_summary: dict[str, Any] = {}
    if valid_records:
        widths = [r.image_width for r in valid_records if r.image_width is not None]
        heights = [r.image_height for r in valid_records if r.image_height is not None]
        dim_summary = {
            "min_width": min(widths),
            "max_width": max(widths),
            "avg_width": round(sum(widths) / len(widths), 2),
            "min_height": min(heights),
            "max_height": max(heights),
            "avg_height": round(sum(heights) / len(heights), 2),
        }

    warnings: list[str] = []
    if invalid_records:
        warnings.append(f"Found {len(invalid_records)} unreadable or corrupted image(s).")
    if duplicate_groups:
        warnings.append(
            f"Found {len(duplicate_groups)} exact duplicate group(s) "
            f"({extra_duplicates} extra file(s)). Review manually before removing any files."
        )

    return ValidationReport(
        dataset_dir=Path(raw_dir).as_posix(),
        supported_extensions=list(extensions),
        total_records=len(records),
        valid_count=len(valid_records),
        invalid_count=len(invalid_records),
        exact_duplicate_group_count=len(duplicate_groups),
        exact_duplicate_extra_files=extra_duplicates,
        total_size_bytes=sum(r.file_size_bytes for r in records),
        dimension_summary=dim_summary,
        invalid_files=[
            {"image_path": r.image_path, "error": r.error or "Unknown error"}
            for r in invalid_records
        ],
        duplicate_groups=duplicate_groups,
        warnings=warnings,
        records=records,
        is_valid=len(invalid_records) == 0,
    )


def backup_metadata_csv(
    csv_path: str | Path = "data/metadata/dataset.csv",
    backup_dir: str | Path = "results/logs",
) -> Path | None:
    """Create a timestamped backup of an existing metadata CSV file."""
    src = Path(csv_path)
    if not src.is_file():
        return None
    dest_dir = Path(backup_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = dest_dir / f"dataset_backup_{timestamp}.csv"
    shutil.copy2(src, backup_path)
    return backup_path


def update_metadata_csv(
    csv_path: str | Path,
    report: ValidationReport,
    backup_dir: str | Path = "results/logs",
    default_identity: str = "target_identity",
) -> tuple[Path, Path | None]:
    """Update ``dataset.csv`` with technical columns while preserving all user metadata."""
    csv_file = Path(csv_path)
    backup_path = backup_metadata_csv(csv_file, backup_dir=backup_dir)

    existing_rows: dict[str, dict[str, str]] = {}
    if csv_file.is_file():
        with csv_file.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                existing_rows[row["image_path"]] = row

    records_by_path = {rec.image_path: rec for rec in report.records}
    all_paths = list(existing_rows.keys()) + [
        p for p in records_by_path if p not in existing_rows
    ]

    fieldnames = list(REQUIRED_METADATA_COLUMNS) + list(TECHNICAL_METADATA_COLUMNS)
    csv_file.parent.mkdir(parents=True, exist_ok=True)

    with csv_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rel_path in all_paths:
            prev = existing_rows.get(rel_path, {})
            rec = records_by_path.get(rel_path)
            row_out = {
                "image_path": rel_path,
                "identity_id": prev.get("identity_id") or default_identity,
                "age_group": prev.get("age_group") or "unknown",
                "age": prev.get("age", ""),
                "source": prev.get("source", ""),
                "quality": prev.get("quality", ""),
                "split": prev.get("split", ""),
                "image_width": str(rec.image_width) if rec and rec.image_width is not None else prev.get("image_width", ""),
                "image_height": str(rec.image_height) if rec and rec.image_height is not None else prev.get("image_height", ""),
                "image_mode": rec.image_mode if rec and rec.image_mode is not None else prev.get("image_mode", ""),
                "file_size_bytes": str(rec.file_size_bytes) if rec else prev.get("file_size_bytes", ""),
                "image_valid": str(rec.image_valid) if rec else prev.get("image_valid", ""),
                "image_hash": rec.image_hash if rec else prev.get("image_hash", ""),
            }
            writer.writerow(row_out)

    return csv_file, backup_path


def save_validation_reports(
    report: ValidationReport,
    json_path: str | Path = "results/metrics/dataset_validation_report.json",
    summary_path: str | Path = "results/logs/dataset_validation_summary.txt",
) -> tuple[Path, Path]:
    """Write machine-readable JSON and human-readable TXT validation reports."""
    json_file = Path(json_path)
    json_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_dir": report.dataset_dir,
        "supported_extensions": report.supported_extensions,
        "total_images_discovered": report.total_records,
        "valid_image_count": report.valid_count,
        "invalid_image_count": report.invalid_count,
        "exact_duplicate_group_count": report.exact_duplicate_group_count,
        "exact_duplicate_extra_files": report.exact_duplicate_extra_files,
        "total_dataset_size_bytes": report.total_size_bytes,
        "total_dataset_size_mb": round(report.total_size_bytes / (1024 * 1024), 3),
        "image_dimension_summary": report.dimension_summary,
        "warnings": report.warnings,
        "invalid_files": report.invalid_files,
        "duplicate_groups": report.duplicate_groups,
        "records": [asdict(r) for r in report.records],
    }
    json_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary_file = Path(summary_path)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "=== Dataset Validation Summary ===",
        f"Generated At: {payload['generated_at']}",
        f"Dataset Directory: {report.dataset_dir}",
        f"Supported Extensions: {', '.join(report.supported_extensions)}",
        f"Total Images Discovered: {report.total_records}",
        f"Valid Images: {report.valid_count}",
        f"Invalid Images: {report.invalid_count}",
        f"Exact Duplicate Groups: {report.exact_duplicate_group_count} "
        f"(Extra Files: {report.exact_duplicate_extra_files})",
        f"Total Dataset Size: {report.total_size_bytes:,} bytes ({payload['total_dataset_size_mb']} MB)",
    ]
    if report.dimension_summary:
        ds = report.dimension_summary
        lines.extend(
            [
                "Image Dimensions (Width x Height):",
                f"  Min: {ds['min_width']} x {ds['min_height']}",
                f"  Max: {ds['max_width']} x {ds['max_height']}",
                f"  Avg: {ds['avg_width']} x {ds['avg_height']}",
            ]
        )
    if report.warnings:
        lines.append("Warnings:")
        lines.extend(f"  - {w}" for w in report.warnings)
    if report.invalid_files:
        lines.append("Invalid Files:")
        lines.extend(f"  - {item['image_path']}: {item['error']}" for item in report.invalid_files)
    if report.duplicate_groups:
        lines.append("Exact Duplicate Groups (SHA-256):")
        for grp in report.duplicate_groups:
            lines.append(f"  - Hash {grp['sha256'][:12]}... ({grp['count']} files):")
            lines.extend(f"      * {f}" for f in grp["files"])

    summary_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_file, summary_file
