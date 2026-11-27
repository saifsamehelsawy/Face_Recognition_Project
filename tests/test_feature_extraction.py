"""Tests for Phase 4 ArcFace feature extraction, preprocessing, and metadata consistency."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from src.data.dataset_loader import load_metadata
from src.recognition.feature_extractor import FeatureExtractor
from src.recognition.pipeline import EMBEDDING_METADATA_COLUMNS, run_feature_extraction


class _MockORTSession:
    """Lightweight ONNX Runtime session stub for model-free unit tests."""

    def __init__(self, output_vec: np.ndarray | None = None) -> None:
        self._output_vec = output_vec

    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="input.1")]

    def get_outputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="683")]

    def run(self, output_names: list[str], input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        tensor = input_feed["input.1"]
        assert tensor.shape == (1, 3, 112, 112)
        assert tensor.dtype == np.float32
        if self._output_vec is not None:
            return [self._output_vec.reshape(1, -1)]
        vec = np.arange(1, 513, dtype=np.float32)
        return [vec.reshape(1, 512)]


def test_preprocess_shape_color_and_normalization() -> None:
    """Verify 224x224 BGR input is resized to 112x112 RGB NCHW normalized to [-1, 1]."""
    extractor = FeatureExtractor(session=_MockORTSession())
    # Pure white BGR (255, 255, 255) -> +1.0; pure black (0, 0, 0) -> -1.0
    white_bgr = np.full((224, 224, 3), 255, dtype=np.uint8)
    tensor = extractor.preprocess(white_bgr)
    assert tensor.shape == (1, 3, 112, 112)
    assert tensor.dtype == np.float32
    assert np.allclose(tensor, 1.0, atol=1e-5)


def test_extract_embedding_dimension_finiteness_and_l2_norm() -> None:
    """Verify extracted embedding has 512 dims, finite values, and unit L2 norm."""
    extractor = FeatureExtractor(session=_MockORTSession(), l2_normalize=True)
    img = np.full((224, 224, 3), 128, dtype=np.uint8)
    emb = extractor.extract_embedding(img)
    assert emb.shape == (512,)
    assert emb.dtype == np.float32
    assert np.all(np.isfinite(emb))
    assert np.isclose(np.linalg.norm(emb), 1.0, atol=1e-5)


def test_invalid_outputs_and_corrupted_file_handled_safely(tmp_path: Path) -> None:
    """Verify NaN/zero model outputs raise ValueError and missing/corrupted files fail safely."""
    nan_vec = np.full((512,), np.nan, dtype=np.float32)
    ext_nan = FeatureExtractor(session=_MockORTSession(output_vec=nan_vec))
    with pytest.raises(ValueError, match="NaN"):
        ext_nan.extract_embedding(np.zeros((112, 112, 3), dtype=np.uint8))

    zero_vec = np.zeros((512,), dtype=np.float32)
    ext_zero = FeatureExtractor(session=_MockORTSession(output_vec=zero_vec))
    with pytest.raises(ValueError, match="near-zero"):
        ext_zero.extract_embedding(np.zeros((112, 112, 3), dtype=np.uint8))

    bad_file = tmp_path / "corrupt.jpg"
    bad_file.write_bytes(b"not-an-image")
    ext_ok = FeatureExtractor(session=_MockORTSession())
    with pytest.raises(ValueError, match="decode"):
        ext_ok.extract_from_file(bad_file)


def test_pipeline_tracks_alignment_types_and_skips_invalid(tmp_path: Path) -> None:
    """Verify pipeline extracts aligned_5pt + fallback_bbox_crop and skips no_face."""
    proc_dir = tmp_path / "aligned"
    proc_dir.mkdir()
    img1 = proc_dir / "a_aligned.jpg"
    img2 = proc_dir / "b_aligned.jpg"
    Image.new("RGB", (224, 224), color=(100, 120, 140)).save(img1)
    Image.new("RGB", (224, 224), color=(120, 140, 160)).save(img2)

    meta_csv = tmp_path / "dataset.csv"
    with meta_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_path",
                "face_detected",
                "alignment_status",
                "processed_image_path",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "image_path": "raw/a.jpg",
                "face_detected": "True",
                "alignment_status": "aligned_5pt",
                "processed_image_path": str(img1),
            }
        )
        writer.writerow(
            {
                "image_path": "raw/b.jpg",
                "face_detected": "True",
                "alignment_status": "fallback_bbox_crop",
                "processed_image_path": str(img2),
            }
        )
        writer.writerow(
            {
                "image_path": "raw/c.jpg",
                "face_detected": "False",
                "alignment_status": "no_face",
                "processed_image_path": "",
            }
        )

    summary, matrix = run_feature_extraction(
        metadata_csv=meta_csv,
        embeddings_dir=tmp_path / "emb",
        extractor=FeatureExtractor(session=_MockORTSession()),
        project_root=tmp_path,
    )
    assert summary.extracted_count == 2
    assert summary.skipped_count == 1
    assert summary.alignment_breakdown["aligned_5pt"] == 1
    assert summary.alignment_breakdown["fallback_bbox_crop"] == 1
    assert matrix.shape == (2, 512)


def test_saved_embeddings_and_metadata_consistent() -> None:
    """Verify saved .npz embeddings, index JSON, dataset.csv, and raw images match."""
    rows = load_metadata("data/metadata/dataset.csv")
    assert len(rows) == 44
    for col in EMBEDDING_METADATA_COLUMNS:
        assert col in rows[0]

    npz = np.load("data/processed/embeddings/target_identity_embeddings.npz")
    embeddings = npz["embeddings"]
    assert embeddings.shape == (42, 512)
    assert np.all(np.isfinite(embeddings))
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    index_data = json.loads(
        Path("data/processed/embeddings/embeddings_index.json").read_text(encoding="utf-8")
    )
    assert index_data["total_extracted"] == 42

    extracted_rows = [r for r in rows if r["embedding_extracted"] == "True"]
    skipped_rows = [r for r in rows if r["extraction_status"] == "skipped"]
    assert len(extracted_rows) == 42
    assert len(skipped_rows) == 2
    for row in rows:
        assert Path(row["image_path"]).is_file()
        assert row["age_group"] == "unknown"
        assert row["split"] == ""
