"""Cosine similarity computation and identity matching utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass
class MatchResult:
    """Result of comparing a probe embedding against a registered identity gallery."""

    identity_id: str | None
    similarity_score: float
    is_match: bool


def _validate_embedding_vector(vec: np.ndarray | Sequence[float], name: str) -> np.ndarray:
    """Convert an embedding input to a 1-D finite float32 vector with non-zero norm."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D vector; got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError(f"{name} is a zero (or near-zero) vector.")
    return arr


def cosine_similarity(
    embedding_a: np.ndarray | Sequence[float],
    embedding_b: np.ndarray | Sequence[float],
) -> float:
    """Compute cosine similarity in ``[-1.0, 1.0]`` between two 1-D embedding vectors.

    Args:
        embedding_a: First 1-D numeric embedding vector (e.g., 512-D float32).
        embedding_b: Second 1-D numeric embedding vector of identical length.

    Returns:
        Finite cosine similarity score clipped to ``[-1.0, 1.0]``.

    Raises:
        ValueError: If vectors are empty, non-1D, mismatched in length, contain
            NaN/Inf, or have zero norm.
    """
    a = _validate_embedding_vector(embedding_a, "embedding_a")
    b = _validate_embedding_vector(embedding_b, "embedding_b")
    if a.shape != b.shape:
        raise ValueError(
            f"Embedding dimension mismatch: {a.shape[0]} vs {b.shape[0]}."
        )

    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    # For unit-norm vectors, dot(a, b) == cos(a, b); dividing by norms guarantees correctness for any scale.
    score = float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (norm_a * norm_b))
    return float(np.clip(score, -1.0, 1.0))


def compute_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute a symmetric ``(N, N)`` pairwise cosine similarity matrix.

    Args:
        embeddings: 2-D array of shape ``(N, D)`` containing ``N`` finite non-zero embeddings.

    Returns:
        Symmetric ``float32`` matrix of shape ``(N, N)`` with diagonal ``1.0``.
    """
    mat = np.asarray(embeddings, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2-D embedding matrix; got shape {mat.shape}.")
    if not np.all(np.isfinite(mat)):
        raise ValueError("Embedding matrix contains NaN or infinite values.")

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("Embedding matrix contains one or more zero-norm vectors.")

    unit = mat / norms
    sim = unit @ unit.T
    sim = 0.5 * (sim + sim.T)
    sim = np.clip(sim, -1.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    return sim.astype(np.float32)


class FaceMatcher:
    """Compares facial embeddings using cosine similarity and an optional decision threshold."""

    def __init__(
        self,
        similarity_metric: str = "cosine",
        decision_threshold: float | None = None,
        reject_unknown: bool = True,
    ) -> None:
        if similarity_metric != "cosine":
            raise ValueError(f"Unsupported similarity metric: {similarity_metric}")
        self.similarity_metric = similarity_metric
        self.decision_threshold = decision_threshold
        self.reject_unknown = reject_unknown

    def compute_similarity(
        self,
        embedding_a: np.ndarray | Sequence[float],
        embedding_b: np.ndarray | Sequence[float],
    ) -> float:
        """Compute cosine similarity between two embedding vectors."""
        return cosine_similarity(embedding_a, embedding_b)

    def match(
        self,
        probe_embedding: np.ndarray | Sequence[float],
        gallery: Mapping[str, Sequence[np.ndarray | Sequence[float]]],
    ) -> MatchResult:
        """Compare a probe embedding against a gallery of identity embeddings."""
        if not gallery:
            raise ValueError("Gallery must contain at least one identity.")

        best_identity: str | None = None
        best_score = -1.0

        for identity_id, ref_embeddings in gallery.items():
            for ref in ref_embeddings:
                score = cosine_similarity(probe_embedding, ref)
                if score > best_score:
                    best_score = score
                    best_identity = identity_id

        if self.decision_threshold is None:
            return MatchResult(
                identity_id=best_identity,
                similarity_score=best_score,
                is_match=False,
            )

        is_match = best_score >= self.decision_threshold
        matched_id = best_identity if (is_match or not self.reject_unknown) else None
        return MatchResult(
            identity_id=matched_id,
            similarity_score=best_score,
            is_match=is_match,
        )
