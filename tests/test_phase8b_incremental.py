"""Tests for Phase 8B incremental processing, v2 index, and preservation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


def test_phase8b_deliverables_and_embedding_validity() -> None:
    """Verify Phase 8B reports, manifest, NPZ embeddings, and v2 index counts."""
    rep_path = Path("results/metrics/phase8b_processing_report.json")
    sum_path = Path("results/logs/phase8b_processing_summary.txt")
    man_path = Path("results/metrics/phase8b_processing_manifest.csv")
    npz_path = Path("data/processed/embeddings/phase8b_new_embeddings.npz")
    v2_path = Path("data/processed/embeddings/multi_identity_embeddings_index_v2.json")

    for p in (rep_path, sum_path, man_path, npz_path, v2_path):
        assert p.is_file()

    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["new_images_processed"] == 32
    assert rep["valid_new_embeddings"] == 31
    assert rep["final_embedding_counts_per_identity"] == {
        "person_002": 10,
        "person_003": 10,
        "target_001": 63,
    }

    npz = np.load(npz_path)
    emb = npz["embeddings"]
    assert emb.shape == (31, 512)
    assert np.all(np.isfinite(emb))
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-4)

    with man_path.open("r", newline="", encoding="utf-8") as handle:
        man_rows = list(csv.DictReader(handle))
    assert len(man_rows) == 32

    v2 = json.loads(v2_path.read_text(encoding="utf-8"))
    assert v2["total_records"] == 86
    assert v2["total_valid_embeddings"] == 83
    # Verify no duplicate source image paths
    paths = [r["image_path"] for r in v2["records"]]
    assert len(paths) == len(set(paths))


def test_prior_indexes_and_embeddings_preserved() -> None:
    """Verify Phase 4 and Phase 7B embedding indexes were not overwritten."""
    t_npz = np.load("data/processed/embeddings/target_identity_embeddings.npz")
    assert t_npz["embeddings"].shape == (42, 512)

    o_npz = np.load("data/processed/embeddings/other_identities_embeddings.npz")
    assert o_npz["embeddings"].shape == (10, 512)

    v1 = json.loads(
        Path("data/processed/embeddings/multi_identity_embeddings_index.json").read_text(
            encoding="utf-8"
        )
    )
    assert v1["total_records"] == 54
    assert v1["total_valid_embeddings"] == 52
