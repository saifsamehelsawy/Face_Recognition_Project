"""Face verification evaluation metrics (FAR, FRR, EER, ROC-AUC).

Threshold convention:
    ``similarity >= threshold`` is treated as an ACCEPT (match) decision;
    ``similarity < threshold`` is treated as a REJECT (non-match) decision.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def compute_verification_metrics(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute confusion counts, FAR, FRR, accuracy, and balanced accuracy."""
    labels = np.asarray(y_true, dtype=np.int32)
    vals = np.asarray(scores, dtype=np.float64)
    if labels.shape != vals.shape or labels.ndim != 1 or labels.size == 0:
        raise ValueError("y_true and scores must be non-empty 1-D arrays of equal length.")
    if not np.all(np.isfinite(vals)):
        raise ValueError("scores contains non-finite values.")

    n_genuine = int(np.sum(labels == 1))
    n_impostor = int(np.sum(labels == 0))
    if n_genuine == 0 or n_impostor == 0:
        raise ValueError("Both genuine (1) and impostor (0) pairs are required.")

    preds = vals >= float(threshold)
    ta = int(np.sum(preds & (labels == 1)))
    fr = int(np.sum((~preds) & (labels == 1)))
    fa = int(np.sum(preds & (labels == 0)))
    tr = int(np.sum((~preds) & (labels == 0)))

    far = fa / n_impostor
    frr = fr / n_genuine
    tar = 1.0 - frr
    acc = (ta + tr) / labels.size
    bal_acc = 0.5 * (tar + (1.0 - far))

    return {
        "threshold": round(float(threshold), 6),
        "true_accepts": ta,
        "false_rejects": fr,
        "false_accepts": fa,
        "true_rejects": tr,
        "far": round(float(far), 6),
        "frr": round(float(frr), 6),
        "tar": round(float(tar), 6),
        "accuracy": round(float(acc), 6),
        "balanced_accuracy": round(float(bal_acc), 6),
    }


def sweep_thresholds(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    thresholds: Sequence[float] | np.ndarray,
) -> list[dict[str, Any]]:
    """Evaluate verification metrics across a sequence of candidate thresholds."""
    return [compute_verification_metrics(y_true, scores, float(t)) for t in thresholds]


def compute_roc_curve(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute ROC curve (FPR, TPR, thresholds) and trapezoidal ROC-AUC."""
    labels = np.asarray(y_true, dtype=np.int32)
    vals = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both genuine (1) and impostor (0) pairs are required for ROC.")

    unique_desc = np.unique(vals)[::-1]
    thresholds = np.concatenate([[unique_desc[0] + 1e-6], unique_desc, [unique_desc[-1] - 1e-6]])
    fprs = np.empty(thresholds.shape[0], dtype=np.float64)
    tprs = np.empty(thresholds.shape[0], dtype=np.float64)

    for idx, th in enumerate(thresholds):
        preds = vals >= th
        fprs[idx] = np.sum(preds & (labels == 0)) / n_neg
        tprs[idx] = np.sum(preds & (labels == 1)) / n_pos

    auc = float(np.trapezoid(tprs, fprs))
    return fprs, tprs, thresholds, round(auc, 6)


def compute_eer(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Estimate Equal Error Rate (EER) by linear interpolation where FAR == FRR.

    Method:
        Evaluates (FAR, FRR) over sorted unique score thresholds from high to low
        (plus endpoints) and linearly interpolates the crossing where ``FAR - FRR``
        changes sign.
    """
    fprs, tprs, thresholds, _ = compute_roc_curve(y_true, scores)
    fars = fprs
    frrs = 1.0 - tprs
    diffs = fars - frrs

    # Find first index where FAR >= FRR (since FAR starts at 0 and FRR starts at 1)
    idx = int(np.argmax(diffs >= 0))
    if idx == 0 or diffs[idx] == 0.0:
        eer = float(0.5 * (fars[idx] + frrs[idx]))
        return {"eer": round(eer, 6), "eer_threshold": round(float(thresholds[idx]), 6)}

    d0, d1 = diffs[idx - 1], diffs[idx]
    alpha = (-d0) / (d1 - d0) if (d1 - d0) != 0 else 0.5
    eer = float(fars[idx - 1] + alpha * (fars[idx] - fars[idx - 1]))
    th = float(thresholds[idx - 1] + alpha * (thresholds[idx] - thresholds[idx - 1]))
    return {"eer": round(eer, 6), "eer_threshold": round(th, 6)}
