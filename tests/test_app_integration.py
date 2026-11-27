"""Integration tests for app/app.py end-to-end verification workflow."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from app.app import build_enrolled_templates, main, verify_image
from src.detection.face_detector import DetectedFace
from src.recognition.feature_extractor import FeatureExtractor


class _StubDetector:
    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        h, w = image_bgr.shape[:2]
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
        vec = np.zeros((1, 512), dtype=np.float32)
        vec[0, 0] = 1.0
        return [vec]


def test_build_enrolled_templates_from_v2() -> None:
    """Verify enrolled templates are built for all 3 identities with unit L2 norm."""
    templates = build_enrolled_templates()
    assert sorted(templates.keys()) == ["person_002", "person_003", "target_001"]
    for tmpl in templates.values():
        assert tmpl.shape == (512,)
        assert np.isclose(np.linalg.norm(tmpl), 1.0, atol=1e-5)


def test_verify_image_end_to_end_and_cli(tmp_path: Path) -> None:
    """Verify end-to-end verify_image flow and CLI usage exit code."""
    probe_file = tmp_path / "probe.jpg"
    Image.new("RGB", (300, 300), color=(110, 130, 150)).save(probe_file)

    match_tmpl = np.zeros((512,), dtype=np.float32)
    match_tmpl[0] = 1.0
    other_tmpl = np.zeros((512,), dtype=np.float32)
    other_tmpl[1] = 1.0

    templates = {"target_001": match_tmpl, "person_002": other_tmpl}
    ext = FeatureExtractor(session=_MockORTSession())

    res_accept = verify_image(
        probe_file,
        claimed_identity="target_001",
        templates=templates,
        threshold=0.5,
        detector=_StubDetector(),  # type: ignore[arg-type]
        extractor=ext,
    )
    assert res_accept.accepted is True
    assert res_accept.similarity_score == 1.0

    res_reject = verify_image(
        probe_file,
        claimed_identity="person_002",
        templates=templates,
        threshold=0.5,
        detector=_StubDetector(),  # type: ignore[arg-type]
        extractor=ext,
    )
    assert res_reject.accepted is False
    assert res_reject.similarity_score == 0.0

    assert main([]) == 0
