"""Tests for Phase 7D alignment quality review and recovery planning."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.evaluation.alignment_audit import _evaluate_recovery_recommendation


def test_recovery_recommendation_logic() -> None:
    """Verify evidence-based recommendation branches without weakening thresholds."""
    _, act_retry = _evaluate_recovery_recommendation(
        conf=0.85, landmarks_available=True, angle_deg=-10.0, reproj_err=4.0, oob_ratio=0.44
    )
    assert act_retry == "retry_alignment"

    _, act_excl_oob = _evaluate_recovery_recommendation(
        conf=0.85, landmarks_available=True, angle_deg=-5.0, reproj_err=4.0, oob_ratio=0.55
    )
    assert act_excl_oob == "exclude_from_evaluation_pending_review"

    _, act_excl_nolm = _evaluate_recovery_recommendation(
        conf=0.85, landmarks_available=False, angle_deg=None, reproj_err=None, oob_ratio=None
    )
    assert act_excl_nolm == "exclude_from_evaluation_pending_review"


def test_phase7d_deliverables_and_exact_fallback_count() -> None:
    """Verify Phase 7D JSON, TXT, CSV review table, and diagnostic contact sheet."""
    rep_path = Path("results/metrics/phase7d_alignment_quality_report.json")
    sum_path = Path("results/logs/phase7d_alignment_quality_summary.txt")
    tbl_path = Path("results/metrics/phase7d_fallback_review_table.csv")
    sheet_path = Path("results/figures/phase7d_fallback_contact_sheet.jpg")

    for p in (rep_path, sum_path, tbl_path, sheet_path):
        assert p.is_file()

    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["fallback_count"] == 7
    assert len(rep["records"]) == 7
    assert sum(rep["action_counts"].values()) == 7

    with tbl_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 7
    for row in rows:
        assert row["anonymous_identity_id"] == "target_001"
        assert row["recommended_action"] in (
            "retry_alignment",
            "keep_fallback",
            "exclude_from_evaluation_pending_review",
        )
