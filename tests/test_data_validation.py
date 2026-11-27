"""Tests for Phase 2 dataset validation, duplicate detection, and metadata integrity."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.data.data_validator import (
    REQUIRED_METADATA_COLUMNS,
    TECHNICAL_METADATA_COLUMNS,
    compute_file_sha256,
    validate_dataset,
    validate_metadata_schema,
)
from src.data.dataset_loader import list_image_files, load_metadata


def test_dataset_directory_exists_and_discovers_images() -> None:
    """Verify target_identity directory exists and all 44 images are discovered."""
    raw_dir = Path("data/raw/target_identity")
    assert raw_dir.is_dir()
    discovered = list_image_files(raw_dir, recursive=True)
    assert len(discovered) >= 44


def test_metadata_has_required_and_technical_columns() -> None:
    """Verify updated dataset.csv contains required + technical columns and valid paths."""
    rows = load_metadata("data/metadata/dataset.csv")
    assert len(rows) == 44
    cols = list(rows[0].keys())
    assert validate_metadata_schema(cols)
    for col in list(REQUIRED_METADATA_COLUMNS) + list(TECHNICAL_METADATA_COLUMNS):
        assert col in cols
    for row in rows:
        assert Path(row["image_path"]).is_file()
        assert row["image_valid"] == "True"
        assert row["split"] == ""


def test_valid_and_corrupted_images_handled_safely(tmp_path: Path) -> None:
    """Verify valid images open cleanly and corrupted files are flagged without crashing."""
    valid_img = tmp_path / "valid.jpg"
    Image.new("RGB", (64, 48), color=(120, 180, 200)).save(valid_img, format="JPEG")

    corrupted_img = tmp_path / "corrupted.jpg"
    corrupted_img.write_bytes(b"not-a-valid-jpeg-payload")

    report = validate_dataset(raw_dir=tmp_path, project_root=tmp_path)
    assert report.total_records == 2
    assert report.valid_count == 1
    assert report.invalid_count == 1
    assert report.is_valid is False
    assert len(report.invalid_files) == 1
    assert report.invalid_files[0]["image_path"] == "corrupted.jpg"


def test_exact_duplicate_detection_uses_content_hash(tmp_path: Path) -> None:
    """Verify exact byte-identical duplicates are grouped regardless of filename."""
    nested = tmp_path / "nested"
    nested.mkdir()

    img_a = tmp_path / "photo_one.png"
    img_b = nested / "completely_different_name.png"
    img_c = tmp_path / "unique.png"

    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(img_a, format="PNG")
    img_b.write_bytes(img_a.read_bytes())
    Image.new("RGB", (32, 32), color=(200, 10, 30)).save(img_c, format="PNG")

    report = validate_dataset(raw_dir=tmp_path, project_root=tmp_path)
    assert report.total_records == 3
    assert report.valid_count == 3
    assert report.exact_duplicate_group_count == 1
    assert report.exact_duplicate_extra_files == 1
    dup_files = set(report.duplicate_groups[0]["files"])
    assert dup_files == {"photo_one.png", "nested/completely_different_name.png"}


def test_validator_does_not_modify_original_images(tmp_path: Path) -> None:
    """Verify validating a directory does not alter file hashes or timestamps."""
    sample = tmp_path / "immutable.jpg"
    Image.new("RGB", (40, 40), color=(50, 60, 70)).save(sample, format="JPEG")

    before_hash = compute_file_sha256(sample)
    before_mtime = sample.stat().st_mtime_ns

    validate_dataset(raw_dir=tmp_path, project_root=tmp_path)

    assert compute_file_sha256(sample) == before_hash
    assert sample.stat().st_mtime_ns == before_mtime
