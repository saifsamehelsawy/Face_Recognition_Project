"""Tests for Phase 5 cosine similarity, similarity matrix, and alignment-group analysis."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.recognition.face_matcher import (
    FaceMatcher,
    compute_similarity_matrix,
    cosine_similarity,
)


def test_cosine_similarity_special_cases() -> None:
    """Verify identical, orthogonal, opposite, and scaled vector cosine similarities."""
    v = np.array([3.0, 4.0], dtype=np.float32)
    assert np.isclose(cosine_similarity(v, v), 1.0, atol=1e-6)
    assert np.isclose(cosine_similarity(v, 2.5 * v), 1.0, atol=1e-6)

    orth = np.array([-4.0, 3.0], dtype=np.float32)
    assert np.isclose(cosine_similarity(v, orth), 0.0, atol=1e-6)

    opp = -v
    assert np.isclose(cosine_similarity(v, opp), -1.0, atol=1e-6)


def test_cosine_similarity_invalid_inputs() -> None:
    """Verify mismatched dimensions, zero vectors, empty, and NaN inputs raise ValueError."""
    with pytest.raises(ValueError, match="mismatch"):
        cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="zero"):
        cosine_similarity([0.0, 0.0], [1.0, 0.0])

    with pytest.raises(ValueError, match="1-D"):
        cosine_similarity([], [1.0])

    with pytest.raises(ValueError, match="NaN"):
        cosine_similarity([np.nan, 1.0], [1.0, 1.0])


def test_face_matcher_gallery_matching() -> None:
    """Verify FaceMatcher returns highest-scoring identity and respects threshold."""
    matcher = FaceMatcher(decision_threshold=0.8, reject_unknown=True)
    gallery = {
        "alice": [np.array([1.0, 0.0], dtype=np.float32)],
        "bob": [np.array([0.0, 1.0], dtype=np.float32)],
    }
    res_match = matcher.match(np.array([0.99, 0.1], dtype=np.float32), gallery)
    assert res_match.is_match is True
    assert res_match.identity_id == "alice"

    res_reject = matcher.match(np.array([0.5, 0.5], dtype=np.float32), gallery)
    assert res_reject.is_match is False
    assert res_reject.identity_id is None


def test_similarity_matrix_properties() -> None:
    """Verify computed similarity matrix is symmetric, finite, and has 1.0 diagonal."""
    rng = np.random.default_rng(42)
    vecs = rng.normal(size=(6, 16)).astype(np.float32)
    mat = compute_similarity_matrix(vecs)
    assert mat.shape == (6, 6)
    assert np.all(np.isfinite(mat))
    assert np.allclose(mat, mat.T, atol=1e-6)
    assert np.allclose(np.diag(mat), 1.0, atol=1e-6)


def test_saved_similarity_artifacts_and_group_counts() -> None:
    """Verify saved (42, 42) matrix, CSV labels, and alignment-type pair counts."""
    mat = np.load("data/processed/embeddings/cosine_similarity_matrix.npy")
    assert mat.shape == (42, 42)
    assert np.all(np.isfinite(mat))
    assert np.allclose(mat, mat.T, atol=1e-6)
    assert np.allclose(np.diag(mat), 1.0, atol=1e-6)

    df_mat = pd.read_csv("data/processed/embeddings/cosine_similarity_matrix.csv", index_col=0)
    assert df_mat.shape == (42, 42)

    idx_data = json.loads(
        Path("data/processed/embeddings/embeddings_index.json").read_text(encoding="utf-8")
    )
    extracted_names = [
        r["original_filename"] for r in idx_data["records"] if r["extraction_status"] == "extracted"
    ]
    assert list(df_mat.index) == extracted_names
    assert list(df_mat.columns) == extracted_names

    rep = json.loads(
        Path("results/metrics/similarity_analysis_report.json").read_text(encoding="utf-8")
    )
    assert rep["unique_non_self_pairs"] == 861
    grp = rep["alignment_group_statistics"]
    assert grp["aligned_5pt_vs_aligned_5pt"]["pair_count"] == 595
    assert grp["fallback_vs_fallback"]["pair_count"] == 21
    assert grp["aligned_5pt_vs_fallback"]["pair_count"] == 245
