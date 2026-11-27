"""Tests for Phase 8C updated multi-identity verification analysis on v2 index."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def test_phase8c_deliverables_and_exact_pair_counts() -> None:
    """Verify Phase 8C report, CSV, figures, and mathematical pair counts."""
    rep_path = Path("results/metrics/phase8c_verification_report.json")
    sum_path = Path("results/logs/phase8c_verification_summary.txt")
    csv_path = Path("results/metrics/phase8c_cohort_comparison.csv")

    for p in (rep_path, sum_path, csv_path):
        assert p.is_file()

    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    ca = rep["all_valid_cohort"]
    assert ca["embedding_count"] == 83
    assert ca["identity_counts"] == {"person_002": 10, "person_003": 10, "target_001": 63}
    assert ca["total_unique_pairs"] == 3403
    assert ca["genuine_pair_count"] == 2043
    assert ca["genuine_by_identity"] == {"person_002": 45, "person_003": 45, "target_001": 1953}
    assert ca["impostor_pair_count"] == 1360
    assert ca["impostor_by_pair"] == {
        "person_002 vs person_003": 100,
        "person_002 vs target_001": 630,
        "person_003 vs target_001": 630,
    }

    cs = rep["strict_aligned_cohort"]
    assert cs["embedding_count"] == 76
    assert cs["total_unique_pairs"] == 2850
    assert cs["genuine_pair_count"] == 1630
    assert cs["impostor_pair_count"] == 1220
    assert cs["eer"] < ca["eer"]
    assert cs["roc_auc"] > ca["roc_auc"]

    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4

    for fig_path in rep["figures"].values():
        assert Path(fig_path).is_file()


def test_prior_phase7c_and_7e_preserved() -> None:
    """Verify Phase 7C and Phase 7E reports were not overwritten."""
    p7c = json.loads(Path("results/metrics/phase7c_verification_report.json").read_text(encoding="utf-8"))
    assert p7c["total_valid_embeddings"] == 52
    p7e = json.loads(Path("results/metrics/phase7e_verification_report.json").read_text(encoding="utf-8"))
    assert p7e["cohort_a_baseline"]["embedding_count"] == 52
