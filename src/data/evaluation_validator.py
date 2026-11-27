"""Multi-identity evaluation dataset validation and leakage-prevention checks (Phase 7A)."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.data.data_validator import compute_file_sha256
from src.utils.image_utils import DEFAULT_IMAGE_EXTENSIONS, is_supported_image


@dataclass
class IdentityImageEntry:
    """Validated record for an image mapped to an anonymous identity ID."""

    anonymous_identity_id: str
    image_path: str
    filename: str
    readable: bool
    width: int | None
    height: int | None
    below_min_dimension: bool
    sha256: str
    dhash: str | None
    face_detected: bool | None = None
    alignment_status: str = ""
    has_embedding: bool = False
    error: str = ""


@dataclass
class EvaluationValidationReport:
    """Comprehensive Phase 7A evaluation readiness report."""

    generated_at: str
    identities_available: list[str]
    identity_image_counts: dict[str, int]
    empty_identity_folders: list[str]
    total_images: int
    readable_images: int
    unreadable_images: int
    below_min_dimension_images: list[str]
    missing_identity_labels: list[str]
    exact_duplicate_groups: list[list[str]]
    near_duplicate_pairs: list[dict[str, Any]]
    images_without_face_detection: list[str]
    images_without_embeddings: list[str]
    valid_embeddings_count: int
    ready_for_phase_7b: bool
    blocking_gaps: list[str] = field(default_factory=list)
    entries: list[IdentityImageEntry] = field(default_factory=list)


def compute_dhash(file_path: Path, hash_size: int = 8) -> str | None:
    """Compute a 64-bit difference hash (dHash) for near-duplicate screening."""
    try:
        with Image.open(file_path) as img:
            img = ImageOps.exif_transpose(img).convert("L")
            resized = img.resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
            arr = np.asarray(resized, dtype=np.int16)
            diff = arr[:, 1:] > arr[:, :-1]
            bits = "".join("1" if b else "0" for b in diff.ravel())
            return f"{int(bits, 2):016x}"
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def hamming_distance_hex(hex_a: str, hex_b: str) -> int:
    """Compute Hamming distance between two equal-length hex hash strings."""
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def discover_identity_folders(
    target_dir: str | Path = "data/raw/target_identity",
    other_dir: str | Path = "data/raw/other_identities",
    extensions: tuple[str, ...] = DEFAULT_IMAGE_EXTENSIONS,
) -> tuple[dict[str, list[Path]], list[str]]:
    """Map anonymous identity IDs to image paths and detect empty identity folders."""
    mapping: dict[str, list[Path]] = {}
    empty_folders: list[str] = []

    t_dir = Path(target_dir)
    if t_dir.is_dir():
        t_files = sorted(
            p for p in t_dir.rglob("*") if p.is_file() and is_supported_image(p, extensions)
        )
        if t_files:
            mapping["target_001"] = t_files
        else:
            empty_folders.append(t_dir.as_posix())
    else:
        empty_folders.append(t_dir.as_posix())

    o_dir = Path(other_dir)
    if o_dir.is_dir():
        subdirs = sorted(p for p in o_dir.iterdir() if p.is_dir())
        if not subdirs:
            loose = sorted(
                p for p in o_dir.iterdir() if p.is_file() and is_supported_image(p, extensions)
            )
            if not loose:
                empty_folders.append(o_dir.as_posix())
            else:
                mapping["person_002"] = loose
        else:
            for idx, sub in enumerate(subdirs, start=2):
                anon_id = f"person_{idx:03d}"
                files = sorted(
                    p for p in sub.rglob("*") if p.is_file() and is_supported_image(p, extensions)
                )
                if files:
                    mapping[anon_id] = files
                else:
                    empty_folders.append(sub.as_posix())
    else:
        empty_folders.append(o_dir.as_posix())

    return mapping, empty_folders


def check_split_leakage(
    split_assignments: dict[str, str],
    hash_by_path: dict[str, str],
) -> list[str]:
    """Verify no identical content hash appears in more than one evaluation split."""
    splits_by_hash: dict[str, set[str]] = defaultdict(set)
    for img_path, split_name in split_assignments.items():
        if not split_name:
            continue
        file_hash = hash_by_path.get(img_path)
        if file_hash:
            splits_by_hash[file_hash].add(split_name)

    leaks: list[str] = []
    for file_hash, splits in splits_by_hash.items():
        if len(splits) > 1:
            leaks.append(
                f"Content hash {file_hash[:12]}... appears across multiple splits: {sorted(splits)}"
            )
    return leaks


def validate_evaluation_dataset(
    target_dir: str | Path = "data/raw/target_identity",
    other_dir: str | Path = "data/raw/other_identities",
    dataset_csv: str | Path = "data/metadata/dataset.csv",
    embeddings_index_json: str | Path = "data/processed/embeddings/embeddings_index.json",
    min_dimension: int = 80,
    near_dup_max_hamming: int = 4,
    project_root: str | Path | None = None,
) -> EvaluationValidationReport:
    """Validate multi-identity dataset readiness, mappings, duplicates, and embeddings."""
    root = Path(project_root) if project_root is not None else Path.cwd()
    identity_map, empty_folders = discover_identity_folders(target_dir, other_dir)

    csv_by_path: dict[str, dict[str, str]] = {}
    csv_file = Path(dataset_csv)
    if csv_file.is_file():
        with csv_file.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                csv_by_path[row["image_path"]] = row

    extracted_paths: set[str] = set()
    idx_file = Path(embeddings_index_json)
    if idx_file.is_file():
        idx_data = json.loads(idx_file.read_text(encoding="utf-8"))
        for rec in idx_data.get("records", []):
            if rec.get("extraction_status") == "extracted":
                extracted_paths.add(rec["image_path"])

    entries: list[IdentityImageEntry] = []
    hash_groups: dict[str, list[str]] = defaultdict(list)

    for anon_id, paths in identity_map.items():
        for path in paths:
            try:
                rel_path = path.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                rel_path = path.as_posix()

            sha = compute_file_sha256(path)
            hash_groups[sha].append(rel_path)
            dhash = compute_dhash(path)

            width: int | None = None
            height: int | None = None
            readable = False
            below_min = False
            err = ""
            try:
                with Image.open(path) as img:
                    img.verify()
                with Image.open(path) as img:
                    img.load()
                    width, height = img.size
                readable = True
                if min(width, height) < min_dimension:
                    below_min = True
            except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
                err = f"{type(exc).__name__}: {exc}"

            meta_row = csv_by_path.get(rel_path, {})
            face_det_str = meta_row.get("face_detected", "")
            face_det = True if face_det_str == "True" else (False if face_det_str == "False" else None)

            entries.append(
                IdentityImageEntry(
                    anonymous_identity_id=anon_id,
                    image_path=rel_path,
                    filename=path.name,
                    readable=readable,
                    width=width,
                    height=height,
                    below_min_dimension=below_min,
                    sha256=sha,
                    dhash=dhash,
                    face_detected=face_det,
                    alignment_status=meta_row.get("alignment_status", ""),
                    has_embedding=rel_path in extracted_paths,
                    error=err,
                )
            )

    exact_dups = [grp for grp in hash_groups.values() if len(grp) > 1]

    near_dups: list[dict[str, Any]] = []
    for i in range(len(entries)):
        if entries[i].dhash is None:
            continue
        for j in range(i + 1, len(entries)):
            if entries[j].dhash is None or entries[i].sha256 == entries[j].sha256:
                continue
            dist = hamming_distance_hex(entries[i].dhash, entries[j].dhash)
            if dist <= near_dup_max_hamming:
                near_dups.append(
                    {
                        "image_a": entries[i].image_path,
                        "image_b": entries[j].image_path,
                        "dhash_hamming_distance": dist,
                    }
                )

    missing_labels = [e.image_path for e in entries if not e.anonymous_identity_id]
    no_face = [e.image_path for e in entries if e.face_detected is False]
    no_emb = [e.image_path for e in entries if not e.has_embedding]

    blocking_gaps: list[str] = []
    if len(identity_map) < 2:
        blocking_gaps.append(
            "Only 1 identity available (target_001). Impostor/negative identities in data/raw/other_identities/ are required for FAR, FRR, EER, and threshold calibration."
        )
    if empty_folders:
        blocking_gaps.append(f"Empty identity folder(s) detected: {empty_folders}")

    return EvaluationValidationReport(
        generated_at=datetime.now().isoformat(timespec="seconds"),
        identities_available=list(identity_map.keys()),
        identity_image_counts={k: len(v) for k, v in identity_map.items()},
        empty_identity_folders=empty_folders,
        total_images=len(entries),
        readable_images=sum(1 for e in entries if e.readable),
        unreadable_images=sum(1 for e in entries if not e.readable),
        below_min_dimension_images=[e.image_path for e in entries if e.below_min_dimension],
        missing_identity_labels=missing_labels,
        exact_duplicate_groups=exact_dups,
        near_duplicate_pairs=near_dups,
        images_without_face_detection=no_face,
        images_without_embeddings=no_emb,
        valid_embeddings_count=sum(1 for e in entries if e.has_embedding),
        ready_for_phase_7b=len(blocking_gaps) == 0,
        blocking_gaps=blocking_gaps,
        entries=entries,
    )


def save_evaluation_validation_reports(
    report: EvaluationValidationReport,
    json_path: str | Path = "results/metrics/evaluation_dataset_validation.json",
    summary_path: str | Path = "results/logs/evaluation_dataset_summary.txt",
) -> tuple[Path, Path]:
    """Write Phase 7A validation reports to JSON and TXT."""
    j_file = Path(json_path)
    j_file.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(report)
    j_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    s_file = Path(summary_path)
    s_file.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "=== Phase 7A: Evaluation Dataset Validation Summary ===",
        f"Generated At: {report.generated_at}",
        f"Identities Available: {len(report.identities_available)} {report.identities_available}",
        f"Identity Image Counts: {report.identity_image_counts}",
        f"Empty Identity Folders: {report.empty_identity_folders}",
        f"Total Images: {report.total_images} (Readable: {report.readable_images}, Unreadable: {report.unreadable_images})",
        f"Valid Embeddings Mapped: {report.valid_embeddings_count}",
        f"Images Without Face Detection: {len(report.images_without_face_detection)}",
        f"Images Without Embeddings: {len(report.images_without_embeddings)}",
        f"Exact Duplicate Groups: {len(report.exact_duplicate_groups)}",
        f"Potential Near-Duplicate Pairs (dHash <= 4): {len(report.near_duplicate_pairs)}",
        f"Ready for Phase 7B (Threshold Calibration): {report.ready_for_phase_7b}",
    ]
    if report.blocking_gaps:
        lines.append("Blocking Gaps:")
        lines.extend(f"  - {g}" for g in report.blocking_gaps)
    s_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return j_file, s_file
