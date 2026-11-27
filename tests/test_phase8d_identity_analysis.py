"""Tests for Phase 8D identity-level evaluation, near-duplicate audit, and preservation."""

from __future__ import annotations

import csv
import json
from pathlib import Path


def test_phase8d_deliverables_and_counts() -> None:
    """Verify all Phase 8D JSON, TXT, CSV, and figure deliverables exist and match v2."""
    paths = [
        Path("results/metrics/phase8d_identity_analysis_report.json"),
        Path("results/logs/phase8d_identity_analysis_summary.txt"),
        Path("results/metrics/phase8d_identity_metrics.csv"),
        Path("results/metrics/phase8d_image_level_analysis.csv"),
        Path("results/metrics/phase8d_alignment_sensitivity.csv"),
        Path("results/metrics/phase8d_near_duplicate_audit.csv"),
        Path("results/figures/phase8d_identity_score_distributions.png"),
        Path("results/figures/phase8d_target_image_overlap.png"),
    ]
    for p in paths:
        assert p.is_file()

    rep = json.loads(paths[0].read_text(encoding="utf-8"))
    assert rep["target_image_summary"]["total_target_embeddings"] == 63
    assert rep["target_image_summary"]["fallback_count"] == 7
    assert rep["near_duplicate_audit"]["both_present_with_valid_embeddings"] is False
    assert rep["near_duplicate_audit"]["included_as_pair_in_genuine_eval"] is False

    with paths[2].open("r", newline="", encoding="utf-8") as handle:
        id_rows = list(csv.DictReader(handle))
    assert len(id_rows) == 6  # 3 genuine + 3 impostor pairs
    gen_sum = sum(int(r["pair_count"]) for r in id_rows if r["comparison_type"] == "genuine")
    imp_sum = sum(int(r["pair_count"]) for r in id_rows if r["comparison_type"] == "impostor")
    assert gen_sum == 2043
    assert imp_sum == 1360

    with paths[3].open("r", newline="", encoding="utf-8") as handle:
        img_rows = list(csv.DictReader(handle))
    assert len(img_rows) == 63


def test_phase8c_and_v2_index_untouched() -> None:
    """Verify Phase 8C report and v2 index remain unmodified."""
    v2 = json.loads(
        Path("data/processed/embeddings/multi_identity_embeddings_index_v2.json").read_text(
            encoding="utf-8"
        )
    )
    assert v2["total_valid_embeddings"] == 83
    p8c = json.loads(Path("results/metrics/phase8c_verification_report.json").read_text(encoding="utf-8"))
    assert p8c["all_valid_cohort"]["total_unique_pairs"] == 3403
