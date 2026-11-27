"""Tests for Phase 6 robustness experiments, childhood case study, and artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.evaluation.age_evaluation import (
    DEFAULT_CHILDHOOD_EXCLUDED,
    DEFAULT_CHILDHOOD_VALID,
    run_phase6_experiments,
)


def test_phase6_report_and_childhood_case_study() -> None:
    """Verify Phase 6 report structure, childhood Index 07 & Index 09 handling, and figures."""
    rep = json.loads(
        Path("results/metrics/phase6_robustness_report.json").read_text(encoding="utf-8")
    )
    assert rep["valid_embedding_count"] == 42
    assert rep["skipped_image_count"] == 2

    vc = rep["experiment_b_childhood_case_study"]["valid_case"]
    assert vc["filename"] == DEFAULT_CHILDHOOD_VALID
    assert vc["comparison_count"] == 41
    comparisons = vc["all_comparisons"]
    assert len(comparisons) == 41
    # Self-comparison must be excluded
    assert all(c["filename"] != DEFAULT_CHILDHOOD_VALID for c in comparisons)
    # Ranking must be strictly non-increasing
    scores = [c["cosine_similarity"] for c in comparisons]
    assert scores == sorted(scores, reverse=True)

    ec = rep["experiment_b_childhood_case_study"]["excluded_case"]
    assert ec["filename"] == DEFAULT_CHILDHOOD_EXCLUDED
    assert ec["quantitative_status"] == "excluded"
    assert "no_face" in ec["exclusion_reason"]

    exp_c = rep["experiment_c_alignment_impact"]
    assert exp_c["aligned_5pt_vs_aligned_5pt"]["pair_count"] == 595
    assert exp_c["aligned_5pt_vs_fallback"]["pair_count"] == 245
    assert exp_c["fallback_vs_fallback"]["pair_count"] == 21

    for fig_path in rep["figures"].values():
        assert Path(fig_path).is_file()


def test_manual_review_template_preserves_44_rows_and_leaves_labels_blank() -> None:
    """Verify manual review template covers all 44 images without inventing labels."""
    tpl = Path("data/processed/metadata/manual_review_template.csv")
    assert tpl.is_file()
    with tpl.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 44
    for row in rows:
        assert row["manual_age_group"] == ""
        assert row["pose_category"] == ""
        assert row["image_quality"] == ""
        assert row["manual_review_status"] == ""


def test_phase6_missing_childhood_file_raises_value_error(tmp_path: Path) -> None:
    """Verify run_phase6_experiments fails clearly if requested childhood image is missing."""
    with pytest.raises(ValueError, match="not found"):
        run_phase6_experiments(
            childhood_valid_filename="nonexistent_childhood.jpg",
            manual_template_csv=tmp_path / "tpl.csv",
            report_json=tmp_path / "rep.json",
            summary_txt=tmp_path / "sum.txt",
            figures_dir=tmp_path / "figs",
        )


def test_phase6_reproducible_outputs(tmp_path: Path) -> None:
    """Verify repeated Phase 6 runs produce identical numerical statistics."""
    r1 = run_phase6_experiments(
        manual_template_csv=tmp_path / "tpl1.csv",
        report_json=tmp_path / "rep1.json",
        summary_txt=tmp_path / "sum1.txt",
        figures_dir=tmp_path / "figs1",
    )
    r2 = run_phase6_experiments(
        manual_template_csv=tmp_path / "tpl2.csv",
        report_json=tmp_path / "rep2.json",
        summary_txt=tmp_path / "sum2.txt",
        figures_dir=tmp_path / "figs2",
    )
    assert (
        r1["experiment_b_childhood_case_study"]["valid_case"]["overall_statistics"]
        == r2["experiment_b_childhood_case_study"]["valid_case"]["overall_statistics"]
    )
    assert r1["experiment_c_alignment_impact"] == r2["experiment_c_alignment_impact"]
