"""Runtime model and enrolled-template resolution for local and Vercel environments."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from app.app import build_enrolled_templates

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"

ARCFACE_FILENAME = "w600k_r50.onnx"
ARCFACE_SHA256 = "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _download_with_optional_auth(url: str, dest: Path, auth_header: str | None = None) -> None:
    req = urllib.request.Request(url)
    if auth_header:
        req.add_header("Authorization", auth_header)
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
        while chunk := resp.read(65536):
            out.write(chunk)


def resolve_model_path(
    local_path: str | Path,
    env_url_var: str,
    expected_filename: str,
    expected_sha256: str,
) -> Path:
    """Return local model path if present, or download into ``/tmp/models`` with SHA-256 check."""
    local = Path(local_path)
    if local.is_file():
        return local

    cache_dir = Path(os.getenv("MODEL_CACHE_DIR", "/tmp/models"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / expected_filename
    if cached.is_file() and _sha256_file(cached) == expected_sha256:
        return cached

    url = os.getenv(env_url_var, "").strip()
    if not url:
        raise FileNotFoundError(
            f"Model '{expected_filename}' not found at '{local}' and '{env_url_var}' is not set."
        )

    auth = os.getenv("MODEL_DOWNLOAD_AUTH_HEADER", "").strip() or None
    if url.lower().endswith(".zip"):
        with tempfile.TemporaryDirectory() as tmp:
            zip_file = Path(tmp) / "archive.zip"
            _download_with_optional_auth(url, zip_file, auth_header=auth)
            with zipfile.ZipFile(zip_file, "r") as zf:
                matches = [n for n in zf.namelist() if Path(n).name == expected_filename]
                if not matches:
                    raise FileNotFoundError(
                        f"'{expected_filename}' not found inside archive from {env_url_var}."
                    )
                with zf.open(matches[0]) as src, cached.open("wb") as out:
                    out.write(src.read())
    else:
        _download_with_optional_auth(url, cached, auth_header=auth)

    actual_sha = _sha256_file(cached)
    if actual_sha != expected_sha256:
        cached.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch for '{expected_filename}': expected {expected_sha256}, got {actual_sha}."
        )
    return cached


def resolve_enrolled_templates() -> dict[str, np.ndarray]:
    """Load enrolled templates from ``ENROLLED_TEMPLATES_JSON`` env var or local v2 index."""
    raw_json = os.getenv("ENROLLED_TEMPLATES_JSON", "").strip()
    if raw_json:
        data: dict[str, Any] = json.loads(raw_json)
        templates: dict[str, np.ndarray] = {}
        for id_name, vec in data.items():
            arr = np.asarray(vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if arr.ndim != 1 or norm < 1e-12:
                raise ValueError(f"Invalid template vector for '{id_name}' in ENROLLED_TEMPLATES_JSON.")
            templates[id_name] = (arr / norm).astype(np.float32)
        return templates

    return build_enrolled_templates()
