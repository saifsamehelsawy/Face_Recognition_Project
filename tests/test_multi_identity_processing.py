"""Tests for Phase 7B multi-identity processing, index traceability, and preservation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from src.detection.face_detector import DetectedFace
from src.recognition.feature_extractor import FeatureExtractor
from src.recognition.multi_identity_pipeline import process_other_identities


class _StubDetector:
    def __init__(self, fail_name: str = "") -> None:
        self.fail_name = fail_name

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        h, w = image_bgr.shape[:2]
        if w < 100:  # trigger no_face for small test fixture
            return []
        return [
            DetectedFace(
                bbox=(w * 0.2, h * 0.2, w * 0.6, h * 0.6),
                confidence=0.95,
                landmarks=[
                    (w * 0.38, h * 0.35),
                    (w * 0.62, h * 0.35),
                    (w * 0.50, h * 0.50),
                    (w * 0.40, h * 0.62),
                    (w * 0.60, h * 0.62),
                ],
            )
        ]


class _MockORTSession:
    def get_inputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="input.1")]

    def get_outputs(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="683")]

    def run(self, output_names: list[str], input_feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        vec = np.ones((1, 512), dtype=np.float32)
        return [vec]


def test_phase7b_other_identities_embeddings_and_multi_index() -> None:
    """Verify other_identities_embeddings.npz and multi_identity_embeddings_index.json."""
    npz = np.load("data/processed/embeddings/other_identities_embeddings.npz")
    emb = npz["embeddings"]
    assert emb.shape == (10, 512)
    assert np.all(np.isfinite(emb))
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-4)

    multi = json.loads(
        Path("data/processed/embeddings/multi_identity_embeddings_index.json").read_text(
            encoding="utf-8"
        )
    )
    assert multi["identities"] == ["person_002", "person_003", "target_001"]
    assert multi["total_records"] == 54
    assert multi["total_valid_embeddings"] == 52

    # Ensure target_001 Phase 4 artifacts remain untouched
    t_npz = np.load("data/processed/embeddings/target_identity_embeddings.npz")
    assert t_npz["embeddings"].shape == (42, 512)
    t_idx = json.loads(
        Path("data/processed/embeddings/embeddings_index.json").read_text(encoding="utf-8")
    )
    assert t_idx["total_extracted"] == 42


def test_multi_identity_pipeline_handles_no_face_and_corrupted_files(tmp_path: Path) -> None:
    """Verify failed detections and unreadable files are skipped without crashing."""
    other_dir = tmp_path / "other_identities"
    (other_dir / "person_002").mkdir(parents=True)
    (other_dir / "person_003").mkdir(parents=True)

    Image.new("RGB", (240, 240), color=(80, 120, 160)).save(other_dir / "person_002" / "ok.png")
    Image.new("RGB", (60, 60), color=(80, 120, 160)).save(other_dir / "person_002" / "small_no_face.png")
    (other_dir / "person_003" / "corrupt.png").write_bytes(b"invalid-png-bytes")

    summary, mat = process_other_identities(
        other_dir=other_dir,
        processed_other_dir=tmp_path / "proc_other",
        other_embeddings_npz=tmp_path / "other_emb.npz",
        target_index_json=tmp_path / "missing_target_idx.json",
        multi_index_json=tmp_path / "multi_idx.json",
        report_json=tmp_path / "rep.json",
        summary_txt=tmp_path / "sum.txt",
        detector=_StubDetector(),  # type: ignore[arg-type]
        extractor=FeatureExtractor(session=_MockORTSession()),
        project_root=tmp_path,
    )
    assert summary.total_images_processed == 3
    assert summary.total_valid_embeddings == 1
    assert summary.total_failed_or_skipped == 2
    assert mat.shape == (1, 512)
    assert np.isclose(np.linalg.norm(mat[0]), 1.0, atol=1e-5)
