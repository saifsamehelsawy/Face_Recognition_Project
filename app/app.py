"""Local end-to-end 1:1 face verification CLI reusing the project's research pipeline.

Execution flow:
    Image Input -> Face Detection (YuNet) -> 5-Point Alignment (FaceAligner)
    -> Embedding Extraction (ArcFace ONNX) -> Gallery Template Comparison (Cosine)
    -> Identity Verification Decision (similarity >= threshold)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.detection.face_alignment import FaceAligner
from src.detection.face_detector import FaceDetector, select_target_face
from src.detection.pipeline import _detect_with_orientation_fallback, _read_bgr_with_exif
from src.evaluation.phase8c_verification import _load_v2_embeddings
from src.evaluation.phase8e_enrollment_probe import build_normalized_template
from src.recognition.face_matcher import FaceMatcher
from src.recognition.feature_extractor import FeatureExtractor
from src.utils.logger import get_logger, load_config

DEFAULT_EXPLORATORY_THRESHOLD = 0.323974  # Phase 8C strict aligned_5pt EER reference


@dataclass
class VerificationOutput:
    """Structured result of an end-to-end 1:1 verification run."""

    input_image: str
    claimed_identity: str
    threshold: float
    face_detected: bool
    detection_confidence: float | None
    orientation_applied: str
    alignment_status: str
    similarity_score: float | None
    accepted: bool
    message: str


def build_enrolled_templates(
    v2_index_json: str | Path = "data/processed/embeddings/multi_identity_embeddings_index_v2.json",
    target_npz: str | Path = "data/processed/embeddings/target_identity_embeddings.npz",
    other_npz: str | Path = "data/processed/embeddings/other_identities_embeddings.npz",
    phase8b_npz: str | Path = "data/processed/embeddings/phase8b_new_embeddings.npz",
    strict_5pt_only: bool = True,
) -> dict[str, np.ndarray]:
    """Build L2-normalized mean templates per anonymous identity from existing embeddings."""
    records, matrix = _load_v2_embeddings(v2_index_json, target_npz, other_npz, phase8b_npz)
    by_id: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        if strict_5pt_only and rec.get("alignment_type") != "aligned_5pt":
            continue
        by_id[rec["anonymous_identity_id"]].append(idx)
    return {id_name: build_normalized_template(matrix[idxs]) for id_name, idxs in sorted(by_id.items())}


def verify_image(
    image_path: str | Path,
    claimed_identity: str,
    templates: dict[str, np.ndarray],
    threshold: float = DEFAULT_EXPLORATORY_THRESHOLD,
    detector: FaceDetector | None = None,
    aligner: FaceAligner | None = None,
    extractor: FeatureExtractor | None = None,
) -> VerificationOutput:
    """Run end-to-end detection, alignment, embedding extraction, and 1:1 verification."""
    img_file = Path(image_path)
    if not img_file.is_file():
        raise FileNotFoundError(f"Input image not found: {img_file}")
    if claimed_identity not in templates:
        raise ValueError(
            f"Claimed identity '{claimed_identity}' not in enrolled templates: {sorted(templates.keys())}"
        )

    cfg = load_config("config/config.yaml")
    det_cfg = cfg["detection"]
    rec_cfg = cfg["recognition"]

    det = detector or FaceDetector(
        model_path=det_cfg["model_path"],
        confidence_threshold=det_cfg["confidence_threshold"],
        nms_threshold=det_cfg["nms_threshold"],
        top_k=det_cfg["top_k"],
        min_face_size=det_cfg["min_face_size"],
    )
    aln = aligner or FaceAligner(output_size=tuple(det_cfg["align_output_size"]))
    ext = extractor or FeatureExtractor(
        model_path=rec_cfg["model_path"],
        provider=rec_cfg["provider"],
        input_size=tuple(rec_cfg["input_size"]),
        input_mean=rec_cfg["input_mean"],
        input_std=rec_cfg["input_std"],
        embedding_dim=rec_cfg["embedding_dim"],
        l2_normalize=rec_cfg["l2_normalize"],
    )

    bgr_raw = _read_bgr_with_exif(img_file)
    bgr, faces, orient = _detect_with_orientation_fallback(bgr_raw, det)
    h, w = bgr.shape[:2]
    target = select_target_face(faces, w, h)

    if target is None:
        return VerificationOutput(
            input_image=img_file.as_posix(),
            claimed_identity=claimed_identity,
            threshold=threshold,
            face_detected=False,
            detection_confidence=None,
            orientation_applied="none",
            alignment_status="no_face",
            similarity_score=None,
            accepted=False,
            message="Rejected: no face detected above confidence threshold.",
        )

    aligned = aln.align(bgr, landmarks=target.landmarks, bbox=target.bbox)
    if aligned.aligned_image is None or aligned.status == "alignment_failed":
        return VerificationOutput(
            input_image=img_file.as_posix(),
            claimed_identity=claimed_identity,
            threshold=threshold,
            face_detected=True,
            detection_confidence=round(target.confidence, 4),
            orientation_applied=orient,
            alignment_status="alignment_failed",
            similarity_score=None,
            accepted=False,
            message=f"Rejected: alignment failed ({aligned.reason}).",
        )

    probe_emb = ext.extract_embedding(aligned.aligned_image)
    matcher = FaceMatcher(similarity_metric="cosine", decision_threshold=threshold, reject_unknown=True)
    result = matcher.match(probe_emb, {claimed_identity: [templates[claimed_identity]]})

    return VerificationOutput(
        input_image=img_file.as_posix(),
        claimed_identity=claimed_identity,
        threshold=round(float(threshold), 6),
        face_detected=True,
        detection_confidence=round(target.confidence, 4),
        orientation_applied=orient,
        alignment_status=aligned.status,
        similarity_score=round(result.similarity_score, 4),
        accepted=result.is_match,
        message=(
            f"ACCEPTED as {claimed_identity} (sim={result.similarity_score:.4f} >= {threshold:.4f})"
            if result.is_match
            else f"REJECTED for {claimed_identity} (sim={result.similarity_score:.4f} < {threshold:.4f})"
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for local 1:1 face verification."""
    parser = argparse.ArgumentParser(description="Local 1:1 Face Verification CLI")
    parser.add_argument("--image", type=str, help="Path to a local probe image.")
    parser.add_argument("--claimed-id", type=str, default="target_001", help="Claimed anonymous identity ID.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_EXPLORATORY_THRESHOLD,
        help="Exploratory cosine similarity threshold (similarity >= threshold => accept).",
    )
    args = parser.parse_args(argv)

    cfg = load_config("config/config.yaml")
    logger = get_logger("app", log_file=cfg["logging"]["log_file"], level=cfg["logging"]["level"])

    if not args.image:
        logger.info("%s CLI ready. Pass --image <path> --claimed-id <id> to run verification.", cfg["project"]["name"])
        print("Usage: python -m app.app --image <path> --claimed-id target_001")
        return 0

    templates = build_enrolled_templates()
    out = verify_image(args.image, claimed_identity=args.claimed_id, templates=templates, threshold=args.threshold)
    print(json.dumps(asdict(out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
