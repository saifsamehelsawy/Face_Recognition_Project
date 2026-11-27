"""Tests for Phase 7C genuine/impostor verification metrics, EER, and reproducibility."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.metrics import (
    compute_eer,
    compute_roc_curve,
    compute_verification_metrics,
    sweep_thresholds,
)
from src.evaluation.verification_analysis import run_phase7c_verification


def test_verification_metrics_threshold_semantics_and_far_frr() -> None:
    """Verify similarity >= threshold accepts and FAR/FRR/TA/FR/FA/TR are exact."""
    y_true = [1, 1, 0, 0]
    scores = [0.80, 0.50, 0.50, 0.20]
    # At threshold=0.50: 0.50 >= 0.50 => accepted!
    m = compute_verification_metrics(y_true, scores, threshold=0.50)
    assert m["true_accepts"] == 2
    assert m["false_rejects"] == 0
    assert m["false_accepts"] == 1
    assert m["true_rejects"] == 1
    assert m["far"] == 0.5
    assert m["frr"] == 0.0
    assert m["balanced_accuracy"] == 0.75


def test_eer_and_roc_auc_separable_and_overlapping() -> None:
    """Verify EER=0.0, AUC=1.0 for separable scores and EER>0 for overlapping scores."""
    y_sep = [1, 1, 1, 0, 0, 0]
    s_sep = [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]
    eer_sep = compute_eer(y_sep, s_sep)
    _, _, _, auc_sep = compute_roc_curve(y_sep, s_sep)
    assert eer_sep["eer"] == 0.0
    assert auc_sep == 1.0

    y_ov = [1, 1, 0, 0]
    s_ov = [0.9, 0.4, 0.6, 0.1]
    eer_ov = compute_eer(y_ov, s_ov)
    assert 0.0 < eer_ov["eer"] < 1.0

    sweep = sweep_thresholds(y_sep, s_sep, [0.25, 0.5, 0.85])
    assert len(sweep) == 3


def test_invalid_inputs_raise_value_error() -> None:
    """Verify missing genuine/impostor class or NaN scores raise ValueError."""
    with pytest.raises(ValueError, match="genuine"):
        compute_verification_metrics([1, 1], [0.8, 0.9], threshold=0.5)
    with pytest.raises(ValueError, match="non-finite"):
        compute_verification_metrics([1, 0], [np.nan, 0.2], threshold=0.5)


def test_phase7c_report_pair_counts_and_figures() -> None:
    """Verify Phase 7C report pair counts, exclusion of self-comparisons, and figures."""
    rep = json.loads(
        Path("results/metrics/phase7c_verification_report.json").read_text(encoding="utf-8")
    )
    assert rep["total_valid_embeddings"] == 52
    assert rep["total_unique_pairs"] == 1326

    gen = rep["genuine_pair_counts"]
    assert gen["total"] == 881
    assert gen["by_identity"] == {"person_002": 10, "person_003": 10, "target_001": 861}

    imp = rep["impostor_pair_counts"]
    assert imp["total"] == 445
    assert imp["by_identity_pair"] == {
        "person_002 vs person_003": 25,
        "person_002 vs target_001": 210,
        "person_003 vs target_001": 210,
    }

    for fig_path in rep["figures"].values():
        assert Path(fig_path).is_file()


def test_phase7c_reproducible(tmp_path: Path) -> None:
    """Verify repeated Phase 7C runs produce identical EER and distribution statistics."""
    r1 = run_phase7c_verification(
        report_json=tmp_path / "r1.json",
        summary_txt=tmp_path / "s1.txt",
        figures_dir=tmp_path / "f1",
    )
    r2 = run_phase7c_verification(
        report_json=tmp_path / "r2.json",
        summary_txt=tmp_path / "s2.txt",
        figures_dir=tmp_path / "f2",
    )
    assert r1["exploratory_eer"] == r2["exploratory_eer"]
    assert r1["score_distributions"] == r2["score_distributions"]
