"""Pretrained ArcFace ONNX feature extractor for facial embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort


class FeatureExtractor:
    """Extracts L2-normalized 512-D facial embeddings using pretrained ArcFace ONNX.

    Expects aligned face images (e.g., Phase 3 224x224 aligned outputs, which are
    downsampled proportionally to 112x112 with ``cv2.INTER_AREA``). Preprocessing
    follows InsightFace ``ArcFaceONNX``: BGR -> RGB, ``(x - 127.5) / 127.5``, NCHW float32.
    """

    def __init__(
        self,
        model_path: str | Path = "models/pretrained/w600k_r50.onnx",
        provider: str = "CPUExecutionProvider",
        input_size: tuple[int, int] = (112, 112),
        input_mean: float = 127.5,
        input_std: float = 127.5,
        embedding_dim: int = 512,
        l2_normalize: bool = True,
        session: Any | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.provider = provider
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.input_mean = float(input_mean)
        self.input_std = float(input_std)
        self.embedding_dim = int(embedding_dim)
        self.l2_normalize = bool(l2_normalize)

        if session is not None:
            self._session = session
        else:
            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f"ArcFace ONNX model not found at '{self.model_path}'. "
                    "Place 'w600k_r50.onnx' in models/pretrained/."
                )
            self._session = ort.InferenceSession(
                str(self.model_path),
                providers=[self.provider],
            )

        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

    def preprocess(self, image_bgr: np.ndarray) -> np.ndarray:
        """Resize and normalize a BGR face image into ``(1, 3, 112, 112)`` float32 NCHW."""
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("Expected a 3-channel BGR image with shape (H, W, 3).")

        src_h, src_w = image_bgr.shape[:2]
        tgt_w, tgt_h = self.input_size
        if src_h == 0 or src_w == 0:
            raise ValueError("Cannot preprocess an empty image.")

        if (src_w, src_h) != (tgt_w, tgt_h):
            interp = cv2.INTER_AREA if (src_w > tgt_w or src_h > tgt_h) else cv2.INTER_LINEAR
            resized = cv2.resize(image_bgr, (tgt_w, tgt_h), interpolation=interp)
        else:
            resized = image_bgr

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        normalized = (rgb - self.input_mean) / self.input_std
        chw = np.transpose(normalized, (2, 0, 1))
        return np.expand_dims(chw, axis=0).astype(np.float32)

    def extract_embedding(self, image_bgr: np.ndarray) -> np.ndarray:
        """Extract a finite, L2-normalized 1-D embedding vector from a BGR face image."""
        tensor = self.preprocess(image_bgr)
        outputs = self._session.run([self._output_name], {self._input_name: tensor})
        raw = np.asarray(outputs[0], dtype=np.float32).reshape(-1)

        if raw.shape[0] != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dimension {self.embedding_dim}, got {raw.shape[0]}."
            )
        if not np.all(np.isfinite(raw)):
            raise ValueError("Extracted embedding contains NaN or infinite values.")

        norm = float(np.linalg.norm(raw))
        if norm < 1e-12:
            raise ValueError("Extracted embedding has near-zero norm.")

        if self.l2_normalize:
            return (raw / norm).astype(np.float32)
        return raw.astype(np.float32)

    def extract_from_file(self, image_path: str | Path) -> np.ndarray:
        """Load a processed face image from disk and extract its embedding."""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Processed face image not found: {path}")

        image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"Failed to decode image file: {path}")
        return self.extract_embedding(image_bgr)
