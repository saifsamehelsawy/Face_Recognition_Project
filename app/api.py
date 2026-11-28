"""FastAPI backend wrapping the existing Face Recognition AI verification pipeline."""

from __future__ import annotations

import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.app import (
    DEFAULT_EXPLORATORY_THRESHOLD,
    VerificationOutput,
    verify_image,
)
from app.model_loader import (
    ARCFACE_FILENAME,
    ARCFACE_SHA256,
    YUNET_FILENAME,
    YUNET_SHA256,
    resolve_enrolled_templates,
    resolve_model_path,
)
from src.detection.face_alignment import FaceAligner
from src.detection.face_detector import FaceDetector
from src.recognition.feature_extractor import FeatureExtractor
from src.utils.logger import load_config

# 4 MB limit stays safely below Vercel's standard 4.5 MB serverless request body limit.
MAX_UPLOAD_BYTES = 4 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
_EXT_BY_MIME = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}

_IDENTITY_DISPLAY_NAMES = {
    "target_001": "Saif Sameh",
}


class _PipelineState:
    """Holds preloaded models and enrolled templates in memory."""

    def __init__(self) -> None:
        self.templates: dict[str, Any] = {}
        self.detector: Any = None
        self.aligner: Any = None
        self.extractor: Any = None
        self.loaded: bool = False

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        cfg = load_config("config/config.yaml")
        det_cfg = cfg["detection"]
        rec_cfg = cfg["recognition"]

        yunet_path = resolve_model_path(
            det_cfg["model_path"],
            env_url_var="YUNET_MODEL_URL",
            expected_filename=YUNET_FILENAME,
            expected_sha256=YUNET_SHA256,
        )
        arcface_path = resolve_model_path(
            rec_cfg["model_path"],
            env_url_var="ARCFACE_MODEL_URL",
            expected_filename=ARCFACE_FILENAME,
            expected_sha256=ARCFACE_SHA256,
        )

        self.templates = resolve_enrolled_templates()
        self.detector = FaceDetector(
            model_path=yunet_path,
            confidence_threshold=det_cfg["confidence_threshold"],
            nms_threshold=det_cfg["nms_threshold"],
            top_k=det_cfg["top_k"],
            min_face_size=det_cfg["min_face_size"],
        )
        self.aligner = FaceAligner(output_size=tuple(det_cfg["align_output_size"]))
        self.extractor = FeatureExtractor(
            model_path=arcface_path,
            provider=rec_cfg["provider"],
            input_size=tuple(rec_cfg["input_size"]),
            input_mean=rec_cfg["input_mean"],
            input_std=rec_cfg["input_std"],
            embedding_dim=rec_cfg["embedding_dim"],
            l2_normalize=rec_cfg["l2_normalize"],
        )
        self.loaded = True


pipeline_state = _PipelineState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("SKIP_MODEL_PRELOAD") != "1":
        pipeline_state.ensure_loaded()
    yield


app = FastAPI(
    title="Face Recognition AI API",
    version="1.0.0",
    lifespan=lifespan,
)

_default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]
_extra_origins = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_default_origins + _extra_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Return service health and available enrolled identities."""
    pipeline_state.ensure_loaded()
    return {
        "status": "ok",
        "enrolled_identities": sorted(pipeline_state.templates.keys()),
        "threshold": DEFAULT_EXPLORATORY_THRESHOLD,
        "max_upload_bytes": MAX_UPLOAD_BYTES,
        "local_only": not bool(os.getenv("VERCEL")),
    }


def _format_verification_response(out: VerificationOutput) -> dict[str, Any]:
    """Map VerificationOutput to structured frontend JSON without inventing scores."""
    if not out.face_detected:
        status = "no_face"
        decision = "REJECT"
        display_name = "No Face Detected"
    elif out.alignment_status == "alignment_failed":
        status = "error"
        decision = "REJECT"
        display_name = "Processing Error"
    elif out.accepted:
        status = "verified"
        decision = "ACCEPT"
        display_name = _IDENTITY_DISPLAY_NAMES.get(out.claimed_identity, out.claimed_identity)
    else:
        status = "rejected"
        decision = "REJECT"
        display_name = "Unknown Person"

    return {
        "status": status,
        "decision": decision,
        "claimed_identity": out.claimed_identity,
        "display_name": display_name,
        "similarity_score": out.similarity_score,
        "threshold": out.threshold,
        "face_detected": out.face_detected,
        "detection_confidence": out.detection_confidence,
        "alignment_status": out.alignment_status,
        "orientation_applied": out.orientation_applied,
        "message": out.message,
    }


@app.post("/api/verify")
def verify_uploaded_face(
    file: UploadFile = File(...),
    claimed_identity: str = Form("target_001"),
) -> dict[str, Any]:
    """Verify an uploaded face image against the claimed enrolled identity (ephemeral temp file)."""
    content_type = (file.content_type or "").lower()
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{content_type}'. Allowed: JPEG, PNG, WebP.",
        )

    raw_bytes = file.file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded image exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )

    pipeline_state.ensure_loaded()
    if claimed_identity not in pipeline_state.templates:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown claimed_identity '{claimed_identity}'.",
        )

    suffix = _EXT_BY_MIME.get(content_type, ".jpg")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / f"probe{suffix}"
        tmp_path.write_bytes(raw_bytes)
        try:
            out = verify_image(
                image_path=tmp_path,
                claimed_identity=claimed_identity,
                templates=pipeline_state.templates,
                threshold=DEFAULT_EXPLORATORY_THRESHOLD,
                detector=pipeline_state.detector,
                aligner=pipeline_state.aligner,
                extractor=pipeline_state.extractor,
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Failed to process image: {exc}") from exc

    return _format_verification_response(out)


_DIST_DIR = Path("frontend/dist")
if _DIST_DIR.is_dir() and not os.getenv("VERCEL"):
    app.mount("/", StaticFiles(directory=str(_DIST_DIR), html=True), name="frontend")
