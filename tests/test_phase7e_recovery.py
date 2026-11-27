"""Tests for Phase 7E controlled alignment recovery and cohort verification."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def test_phase7e_deliverables_and_isolation() -> None:
    """Verify Phase 7E reports, CSV, figures, and isolated output directory exist."""
    rec_json = Path("results/metrics/phase7e_alignment_recovery_report.json")
    rec_txt = Path("results/logs/phase7e_alignment_recovery_summary.txt")
    coh_csv = Path("results/metrics/phase7e_cohort_comparison.csv")
    ver_json = Path("results/metrics/phase7e_verification_report.json")
    rec_npz = Path("data/processed/phase7e_recovery/embeddings/recovered_embeddings.npz")

    for p in (rec_json, rec_txt, coh_csv, ver_json, rec_npz):
        assert p.is_file()

    rec_data = json.loads(rec_json.read_text(encoding="utf-8"))
    assert rec_data["candidates_tested"] == 2
    assert rec_data["candidates_accepted"] == 0
    assert rec_data["candidates_rejected"] == 2

    npz = np.load(rec_npz)
    assert npz["embeddings"].shape == (0, 512)


def test_phase7e_cohort_counts_and_metrics() -> None:
    """Verify Cohort A and Cohort B memberships, pair counts, and EER/AUC metrics."""
    ver = json.loads(Path("results/metrics/phase7e_verification_report.json").read_text(encoding="utf-8"))
    ca = ver["cohort_a_baseline"]
    cb = ver["cohort_b_strict_aligned"]

    assert ca["embedding_count"] == 52
    assert ca["genuine_pair_count"] == 881
    assert ca["impostor_pair_count"] == 445
    assert ca["total_unique_pairs"] == 1326

    assert cb["embedding_count"] == 45
    assert cb["genuine_pair_count"] == 615
    assert cb["impostor_pair_count"] == 375
    assert cb["total_unique_pairs"] == 990
    assert cb["eer"] < ca["eer"]
    assert cb["roc_auc"] > ca["roc_auc"]

    with Path("results/metrics/phase7e_cohort_comparison.csv").open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2

    for fig_path in ver["figures"].values():
        assert Path(fig_path).is_file()


def test_previous_phase_artifacts_preserved() -> None:
    """Verify Phase 4 and Phase 7C artifacts were not overwritten by Phase 7E."""
    t_npz = np.load("data/processed/embeddings/target_identity_embeddings.npz")
    assert t_npz["embeddings"].shape == (42, 512)
    p7c = json.loads(Path("results/metrics/phase7c_verification_report.json").read_text(encoding="utf-8"))
    assert p7c["total_valid_embeddings"] == 52
    assert p7c["genuine_pair_counts"]["total"] == 881
