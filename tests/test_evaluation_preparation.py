"""Tests for Phase 7A evaluation dataset validation, identity mapping, and leakage checks."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from src.data.evaluation_validator import (
    check_split_leakage,
    discover_identity_folders,
    validate_evaluation_dataset,
)


def test_current_project_evaluation_readiness_reports_missing_impostors() -> None:
    """Verify Phase 7A report reflects 1 identity, 44 images, 42 embeddings, and not ready."""
    rep = json.loads(
        Path("results/metrics/evaluation_dataset_validation.json").read_text(encoding="utf-8")
    )
    assert rep["identities_available"] == ["target_001"]
    assert rep["total_images"] == 44
    assert rep["readable_images"] == 44
    assert rep["unreadable_images"] == 0
    assert rep["valid_embeddings_count"] == 42
    assert len(rep["images_without_face_detection"]) == 2
    assert len(rep["images_without_embeddings"]) == 2
    assert rep["ready_for_phase_7b"] is False
    assert "data/raw/other_identities" in rep["empty_identity_folders"]


def test_identity_mapping_and_empty_folders(tmp_path: Path) -> None:
    """Verify anonymous identity mapping and empty folder detection."""
    t_dir = tmp_path / "target_identity"
    o_dir = tmp_path / "other_identities"
    (o_dir / "alice_folder").mkdir(parents=True)
    (o_dir / "empty_folder").mkdir(parents=True)
    t_dir.mkdir()

    Image.new("RGB", (120, 120), color=(10, 20, 30)).save(t_dir / "t1.jpg")
    Image.new("RGB", (120, 120), color=(40, 50, 60)).save(o_dir / "alice_folder" / "a1.jpg")

    mapping, empty = discover_identity_folders(t_dir, o_dir)
    assert list(mapping.keys()) == ["target_001", "person_002"]
    assert len(empty) == 1
    assert "empty_folder" in empty[0]


def test_validator_catches_invalid_images_duplicates_and_missing_embeddings(tmp_path: Path) -> None:
    """Verify corrupted files, exact duplicates, and missing embeddings are flagged safely."""
    t_dir = tmp_path / "target_identity"
    o_dir = tmp_path / "other_identities" / "p2"
    t_dir.mkdir(parents=True)
    o_dir.mkdir(parents=True)

    img1 = t_dir / "valid1.jpg"
    img2 = t_dir / "dup1.jpg"
    img3 = o_dir / "p2_1.jpg"
    bad = t_dir / "corrupt.jpg"

    Image.new("RGB", (120, 120), color=(100, 120, 140)).save(img1)
    img2.write_bytes(img1.read_bytes())
    Image.new("RGB", (60, 60), color=(200, 100, 50)).save(img3)
    bad.write_bytes(b"corrupted-jpeg")

    report = validate_evaluation_dataset(
        target_dir=t_dir,
        other_dir=tmp_path / "other_identities",
        dataset_csv=tmp_path / "missing_dataset.csv",
        embeddings_index_json=tmp_path / "missing_index.json",
        min_dimension=80,
        project_root=tmp_path,
    )
    assert report.total_images == 4
    assert report.readable_images == 3
    assert report.unreadable_images == 1
    assert len(report.exact_duplicate_groups) == 1
    assert len(report.below_min_dimension_images) == 1
    assert report.valid_embeddings_count == 0
    assert len(report.images_without_embeddings) == 4
    assert report.ready_for_phase_7b is True  # 2 non-empty identities present


def test_split_leakage_prevention_detects_cross_split_duplicates() -> None:
    """Verify check_split_leakage flags identical hashes across calibration and test splits."""
    splits = {
        "a.jpg": "calibration",
        "b.jpg": "test",
        "c.jpg": "test",
    }
    hashes_ok = {"a.jpg": "h1", "b.jpg": "h2", "c.jpg": "h3"}
    assert check_split_leakage(splits, hashes_ok) == []

    hashes_leak = {"a.jpg": "same_hash", "b.jpg": "same_hash", "c.jpg": "h3"}
    leaks = check_split_leakage(splits, hashes_leak)
    assert len(leaks) == 1
    assert "calibration" in leaks[0] and "test" in leaks[0]
