"""Tests for Phase 8A dataset validation after adding new images."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def test_phase8a_counts_readability_and_deliverables() -> None:
    """Verify Phase 8A report, summary, and new-images CSV reflect 66/10/10 counts."""
    rep_path = Path("results/metrics/phase8a_dataset_validation_report.json")
    sum_path = Path("results/logs/phase8a_dataset_validation_summary.txt")
    csv_path = Path("results/metrics/phase8a_new_images.csv")

    for p in (rep_path, sum_path, csv_path):
        assert p.is_file()

    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["identity_image_counts"] == {"target_001": 66, "person_002": 10, "person_003": 10}
    assert rep["total_images"] == 86
    assert rep["valid_readable_images"] == 86
    assert rep["invalid_unreadable_images"] == 0
    assert rep["newly_added_count"] == 32
    assert rep["newly_added_counts_by_identity"] == {
        "target_001": 22,
        "person_002": 5,
        "person_003": 5,
    }
    assert rep["exact_duplicate_groups"] == []
    assert len(rep["near_duplicate_pairs"]) == 1
    assert rep["ready_for_processing"] is True

    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 32
    assert all(r["validation_status"] == "valid" for r in rows)
    assert all(r["readable"] == "True" for r in rows)


def test_prior_phase_artifacts_untouched() -> None:
    """Verify Phase 7C/7E reports and dataset.csv were not overwritten in Phase 8A."""
    with Path("data/metadata/dataset.csv").open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 44
    p7c = json.loads(Path("results/metrics/phase7c_verification_report.json").read_text(encoding="utf-8"))
    assert p7c["total_valid_embeddings"] == 52
