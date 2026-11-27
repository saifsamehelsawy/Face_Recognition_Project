"""Tests for Phase 8F dataset readiness audit, protocol, and preservation."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def test_phase8f_deliverables_structure_and_source_counts() -> None:
    """Verify Phase 8F JSON, TXT, CSVs, and protocol MD exist with accurate v2 counts."""
    paths = [
        Path("results/metrics/phase8f_dataset_readiness_report.json"),
        Path("results/logs/phase8f_dataset_readiness_summary.txt"),
        Path("results/metrics/phase8f_readiness_matrix.csv"),
        Path("results/metrics/phase8f_data_collection_plan.csv"),
        Path("config/phase8f_evaluation_protocol.md"),
    ]
    for p in paths:
        assert p.is_file()

    rep = json.loads(paths[0].read_text(encoding="utf-8"))
    ds = rep["current_dataset_summary"]
    assert ds["total_identities"] == 3
    assert ds["total_indexed_records"] == 86
    assert ds["total_valid_embeddings"] == 83
    assert ds["valid_embeddings_per_identity"] == {
        "person_002": 10,
        "person_003": 10,
        "target_001": 63,
    }
    assert rep["session_and_diversity_audit"]["session_metadata_available"] is False

    with paths[2].open("r", newline="", encoding="utf-8") as handle:
        mat_rows = list(csv.DictReader(handle))
    assert len(mat_rows) == 6
    assert any(
        r["objective"] == "Production-oriented evaluation" and r["status"] == "Insufficient"
        for r in mat_rows
    )

    with paths[3].open("r", newline="", encoding="utf-8") as handle:
        plan_rows = list(csv.DictReader(handle))
    assert len(plan_rows) == 6


def test_prior_phase8e_and_v2_preserved() -> None:
    """Verify Phase 8E report and v2 index were not modified by Phase 8F."""
    v2 = json.loads(
        Path("data/processed/embeddings/multi_identity_embeddings_index_v2.json").read_text(
            encoding="utf-8"
        )
    )
    assert v2["total_valid_embeddings"] == 83
    p8e = json.loads(
        Path("results/metrics/phase8e_enrollment_probe_report.json").read_text(encoding="utf-8")
    )
    assert p8e["primary_split_results"]["All Valid (n=83)"]["genuine_attempts"] == 42
