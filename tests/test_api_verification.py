"""Integration tests for FastAPI backend (app/api.py)."""

from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException, UploadFile
from PIL import Image
from starlette.datastructures import Headers

from app.api import MAX_UPLOAD_BYTES, health_check, pipeline_state, verify_uploaded_face
from app.model_loader import resolve_enrolled_templates, resolve_model_path
from src.detection.face_detector import DetectedFace
from src.recognition.feature_extractor import FeatureExtractor


class _StubDetector:
    def __init__(self, detect_face: bool = True) -> None:
        self.detect_face = detect_face

    def detect(self, image_bgr: np.ndarray) -> list[DetectedFace]:
        if not self.detect_face:
            return []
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


def _make_upload(raw_bytes: bytes, filename: str = "probe.jpg", content_type: str = "image/jpeg") -> UploadFile:
    return UploadFile(
        file=io.BytesIO(raw_bytes),
        filename=filename,
        headers=Headers({"content-type": content_type}),
    )


def _make_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (300, 300), color=(100, 120, 140)).save(buf, format="JPEG")
    return buf.getvalue()


def test_api_health_and_verify_states() -> None:
    """Verify /api/health and all /api/verify response states (verified, rejected, no_face, errors)."""
    match_tmpl = np.zeros((512,), dtype=np.float32)
    match_tmpl[0] = 1.0
    other_tmpl = np.zeros((512,), dtype=np.float32)
    other_tmpl[1] = 1.0

    pipeline_state.templates = {"target_001": match_tmpl, "person_002": other_tmpl}
    pipeline_state.detector = _StubDetector(detect_face=True)
    pipeline_state.aligner = None
    pipeline_state.extractor = FeatureExtractor(session=_MockORTSession())
    pipeline_state.loaded = True

    health = health_check()
    assert health["status"] == "ok"
    assert "target_001" in health["enrolled_identities"]

    img_bytes = _make_jpeg_bytes()

    # 1) Verified -> Saif Sameh
    d_ok = verify_uploaded_face(file=_make_upload(img_bytes), claimed_identity="target_001")
    assert d_ok["status"] == "verified"
    assert d_ok["decision"] == "ACCEPT"
    assert d_ok["display_name"] == "Saif Sameh"
    assert d_ok["similarity_score"] == 1.0

    # 2) Rejected -> Unknown Person
    d_rej = verify_uploaded_face(file=_make_upload(img_bytes), claimed_identity="person_002")
    assert d_rej["status"] == "rejected"
    assert d_rej["decision"] == "REJECT"
    assert d_rej["display_name"] == "Unknown Person"
    assert d_rej["similarity_score"] == 0.0

    # 3) No Face Detected
    pipeline_state.detector = _StubDetector(detect_face=False)
    d_nf = verify_uploaded_face(file=_make_upload(img_bytes), claimed_identity="target_001")
    assert d_nf["status"] == "no_face"
    assert d_nf["display_name"] == "No Face Detected"
    assert d_nf["similarity_score"] is None

    # 4) Invalid MIME type & empty file
    with pytest.raises(HTTPException) as exc_mime:
        verify_uploaded_face(file=_make_upload(b"hello", "bad.txt", "text/plain"))
    assert exc_mime.value.status_code == 400

    with pytest.raises(HTTPException) as exc_empty:
        verify_uploaded_face(file=_make_upload(b"", "empty.jpg", "image/jpeg"))
    assert exc_empty.value.status_code == 400

    assert MAX_UPLOAD_BYTES <= 4 * 1024 * 1024
    pipeline_state.loaded = False


def test_vercel_model_and_template_env_resolution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify ENROLLED_TEMPLATES_JSON and missing model URL handling."""
    import json

    vec = [0.0] * 512
    vec[0] = 3.0
    monkeypatch.setenv("ENROLLED_TEMPLATES_JSON", json.dumps({"target_001": vec}))
    templates = resolve_enrolled_templates()
    assert "target_001" in templates
    assert np.isclose(np.linalg.norm(templates["target_001"]), 1.0, atol=1e-5)

    monkeypatch.delenv("YUNET_MODEL_URL", raising=False)
    monkeypatch.setenv("MODEL_CACHE_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="YUNET_MODEL_URL"):
        resolve_model_path(
            local_path=tmp_path / "missing.onnx",
            env_url_var="YUNET_MODEL_URL",
            expected_filename="missing.onnx",
            expected_sha256="0" * 64,
        )
