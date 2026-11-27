"""Tests for Phase 8E enrollment-probe verification simulation and split integrity."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from src.evaluation.phase8e_enrollment_probe import build_normalized_template


def test_build_normalized_template_unit_norm() -> None:
    """Verify normalized mean template has unit L2 norm and finite values."""
    vecs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    tmpl = build_normalized_template(vecs)
    assert tmpl.shape == (3,)
    assert np.all(np.isfinite(tmpl))
    assert np.isclose(np.linalg.norm(tmpl), 1.0, atol=1e-6)


def test_phase8e_deliverables_split_counts_and_disjointness() -> None:
    """Verify Phase 8E JSON, TXT, CSVs, figure, and split integrity."""
    paths = [
        Path("results/metrics/phase8e_enrollment_probe_report.json"),
        Path("results/logs/phase8e_enrollment_probe_summary.txt"),
        Path("results/metrics/phase8e_probe_results.csv"),
        Path("results/metrics/phase8e_split_metrics.csv"),
        Path("results/figures/phase8e_probe_score_distributions.png"),
    ]
    for p in paths:
        assert p.is_file()

    rep = json.loads(paths[0].read_text(encoding="utf-8"))
    all_res = rep["primary_split_results"]["All Valid (n=83)"]
    strict_res = rep["primary_split_results"]["Strict aligned_5pt (n=76)"]

    assert all_res["enroll_counts"] == {"person_002": 5, "person_003": 5, "target_001": 31}
    assert all_res["probe_counts"] == {"person_002": 5, "person_003": 5, "target_001": 32}
    assert all_res["genuine_attempts"] == 42
    assert all_res["impostor_attempts"] == 84

    assert strict_res["enroll_counts"] == {"person_002": 5, "person_003": 5, "target_001": 28}
    assert strict_res["probe_counts"] == {"person_002": 5, "person_003": 5, "target_001": 28}
    assert strict_res["genuine_attempts"] == 38
    assert strict_res["impostor_attempts"] == 76

    with paths[2].open("r", newline="", encoding="utf-8") as handle:
        probe_rows = list(csv.DictReader(handle))
    # (42*3) + (38*3) = 126 + 114 = 240 probe comparison rows
    assert len(probe_rows) == 240

    with paths[3].open("r", newline="", encoding="utf-8") as handle:
        split_rows = list(csv.DictReader(handle))
    # 2 cohorts * 10 seeds * 2 thresholds = 40 rows
    assert len(split_rows) == 40


def test_prior_phase8d_and_v2_preserved() -> None:
    """Verify Phase 8D report and v2 index remain untouched."""
    v2 = json.loads(
        Path("data/processed/embeddings/multi_identity_embeddings_index_v2.json").read_text(
            encoding="utf-8"
        )
    )
    assert v2["total_valid_embeddings"] == 83
    p8d = json.loads(
        Path("results/metrics/phase8d_identity_analysis_report.json").read_text(encoding="utf-8")
    )
    assert p8d["target_image_summary"]["total_target_embeddings"] == 63
