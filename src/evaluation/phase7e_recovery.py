"""Phase 7E Controlled Alignment Recovery and Cohort Verification Re-evaluation."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.detection.face_alignment import FaceAligner
from src.detection.pipeline import _read_bgr_with_exif
from src.evaluation.metrics import (
    compute_eer,
    compute_roc_curve,
    compute_verification_metrics,
    sweep_thresholds,
)
from src.recognition.face_matcher import compute_similarity_matrix
from src.recognition.feature_extractor import FeatureExtractor
from src.recognition.similarity_analysis import summarize_scores

RECOVERY_CANDIDATES: tuple[str, ...] = (
    "WhatsApp Image 2026-11-27 at 8.53.59 AM.jpeg",
    "WhatsApp Image 2026-11-27 at 8.54.03 AM.jpeg",
)


@dataclass
class RecoveryAttempt:
    """Outcome of controlled alignment recovery for one candidate image."""

    filename: str
    image_path: str
    original_alignment_method: str
    original_failure_reason: str
    recovery_method: str
    resulting_oob_ratio: float | None
    resulting_reprojection_error_px: float | None
    resulting_rotation_deg: float | None
    resulting_scale: float | None
    validation_passed: bool
    accepted: bool
    recovered_crop_path: str
    outcome_note: str


def _evaluate_cohort(
    records: list[dict[str, Any]],
    embeddings: np.ndarray,
    cohort_name: str,
) -> dict[str, Any]:
    """Compute genuine/impostor distributions, threshold sweep, EER, and ROC-AUC."""
    n = len(records)
    sim_matrix = compute_similarity_matrix(embeddings)
    ids = [r["anonymous_identity_id"] for r in records]

    y_true: list[int] = []
    scores: list[float] = []
    genuine_by_id: dict[str, list[float]] = defaultdict(list)
    impostor_by_pair: dict[str, list[float]] = defaultdict(list)

    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_matrix[i, j])
            is_gen = ids[i] == ids[j]
            y_true.append(1 if is_gen else 0)
            scores.append(score)
            if is_gen:
                genuine_by_id[ids[i]].append(score)
            else:
                impostor_by_pair[" vs ".join(sorted([ids[i], ids[j]]))].append(score)

    y_arr = np.asarray(y_true, dtype=np.int32)
    s_arr = np.asarray(scores, dtype=np.float64)
    gen_scores = s_arr[y_arr == 1]
    imp_scores = s_arr[y_arr == 0]

    thresholds = [round(t, 2) for t in np.arange(0.0, 0.96, 0.05)]
    sweep = sweep_thresholds(y_arr, s_arr, thresholds)
    eer_info = compute_eer(y_arr, s_arr)
    fprs, tprs, _, roc_auc = compute_roc_curve(y_arr, s_arr)
    eer_metrics = compute_verification_metrics(y_arr, s_arr, eer_info["eer_threshold"])

    gen_st = summarize_scores(gen_scores)
    imp_st = summarize_scores(imp_scores)

    return {
        "cohort_name": cohort_name,
        "embedding_count": n,
        "identity_counts": {k: sum(1 for x in ids if x == k) for k in sorted(set(ids))},
        "total_unique_pairs": len(scores),
        "genuine_pair_count": int(len(gen_scores)),
        "impostor_pair_count": int(len(imp_scores)),
        "genuine_by_identity": {k: len(v) for k, v in sorted(genuine_by_id.items())},
        "impostor_by_pair": {k: len(v) for k, v in sorted(impostor_by_pair.items())},
        "genuine_stats": asdict(gen_st),
        "impostor_stats": asdict(imp_st),
        "overlap_interval": (
            [round(float(np.min(gen_scores)), 4), round(float(np.max(imp_scores)), 4)]
            if float(np.min(gen_scores)) <= float(np.max(imp_scores))
            else None
        ),
        "eer": eer_info["eer"],
        "eer_threshold": eer_info["eer_threshold"],
        "metrics_at_eer": eer_metrics,
        "roc_auc": roc_auc,
        "threshold_sweep": sweep,
        "_roc": (fprs, tprs),
    }


def run_phase7e_recovery_and_evaluation(
    multi_index_json: str | Path = "data/processed/embeddings/multi_identity_embeddings_index.json",
    target_npz: str | Path = "data/processed/embeddings/target_identity_embeddings.npz",
    other_npz: str | Path = "data/processed/embeddings/other_identities_embeddings.npz",
    detection_report_json: str | Path = "results/metrics/face_detection_report.json",
    phase7e_dir: str | Path = "data/processed/phase7e_recovery",
    recovery_report_json: str | Path = "results/metrics/phase7e_alignment_recovery_report.json",
    recovery_summary_txt: str | Path = "results/logs/phase7e_alignment_recovery_summary.txt",
    cohort_csv: str | Path = "results/metrics/phase7e_cohort_comparison.csv",
    verification_report_json: str | Path = "results/metrics/phase7e_verification_report.json",
    figures_dir: str | Path = "results/figures",
) -> dict[str, Any]:
    """Run controlled alignment recovery on 2 candidates and evaluate Cohorts A, B, and C."""
    idx_data = json.loads(Path(multi_index_json).read_text(encoding="utf-8"))
    extracted = [r for r in idx_data["records"] if r.get("processing_status") == "extracted"]

    t_emb = np.asarray(np.load(target_npz)["embeddings"], dtype=np.float32)
    o_emb = np.asarray(np.load(other_npz)["embeddings"], dtype=np.float32)
    det_data = json.loads(Path(detection_report_json).read_text(encoding="utf-8"))
    det_by_path = {r["image_path"]: r for r in det_data.get("records", [])}

    all_vectors: list[np.ndarray] = []
    for rec in extracted:
        if "target_identity_embeddings" in rec["embedding_file"]:
            all_vectors.append(t_emb[int(rec["embedding_index"])])
        else:
            all_vectors.append(o_emb[int(rec["embedding_index"])])
    baseline_matrix = np.vstack(all_vectors).astype(np.float32)

    # --- Task 1 & 2: Controlled recovery on the 2 candidates without weakening thresholds ---
    out_dir = Path(phase7e_dir)
    crops_dir = out_dir / "crops"
    emb_dir = out_dir / "embeddings"
    crops_dir.mkdir(parents=True, exist_ok=True)
    emb_dir.mkdir(parents=True, exist_ok=True)

    strict_aligner = FaceAligner(output_size=(224, 224))  # Unchanged strict thresholds (max_oob_fraction=0.35)
    recovery_attempts: list[RecoveryAttempt] = []
    recovered_vectors: list[np.ndarray] = []
    recovered_names: list[str] = []
    extractor: FeatureExtractor | None = None

    rec_by_name = {r["original_filename"]: (i, r) for i, r in enumerate(extracted)}

    for cand_name in RECOVERY_CANDIDATES:
        if cand_name not in rec_by_name:
            raise ValueError(f"Recovery candidate not found in index: {cand_name}")
        _, rec = rec_by_name[cand_name]
        img_path = rec["image_path"]
        det_row = det_by_path.get(img_path, {})
        landmarks = det_row.get("landmarks")
        bbox = tuple(det_row["bbox"]) if det_row.get("bbox") else None

        bgr = _read_bgr_with_exif(Path(img_path))
        img_h, img_w = bgr.shape[:2]

        # Compute exact 5-pt diagnostics and attempt strict alignment
        oob_val: float | None = None
        reproj_val: float | None = None
        rot_val: float | None = None
        scale_val: float | None = None

        if landmarks and len(landmarks) == 5:
            src = np.asarray(landmarks, dtype=np.float32)
            M, _ = cv2.estimateAffinePartial2D(src, strict_aligner._dst_landmarks, method=cv2.LMEDS)
            if M is not None and np.all(np.isfinite(M)):
                scale_val = round(float(math.hypot(M[0, 0], M[0, 1])), 4)
                rot_val = round(float(math.degrees(math.atan2(M[1, 0], M[0, 0]))), 2)
                ones = np.ones((5, 1), dtype=np.float32)
                warped = (np.hstack([src, ones]) @ M.T).astype(np.float32)
                reproj_val = round(
                    float(np.mean(np.linalg.norm(warped - strict_aligner._dst_landmarks, axis=1))), 2
                )
                oob_val = round(strict_aligner._compute_oob_fraction(M, img_w, img_h), 4)

        strict_res = strict_aligner.align(
            bgr,
            landmarks=[tuple(p) for p in landmarks] if landmarks else None,
            bbox=bbox,
        )
        passed_strict = strict_res.status == "aligned_5pt" and strict_res.aligned_image is not None

        crop_saved = ""
        if passed_strict and strict_res.aligned_image is not None:
            crop_file = crops_dir / f"{Path(cand_name).stem}_recovered.jpg"
            cv2.imwrite(str(crop_file), strict_res.aligned_image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            crop_saved = crop_file.as_posix()
            if extractor is None:
                extractor = FeatureExtractor()
            emb = extractor.extract_embedding(strict_res.aligned_image)
            recovered_vectors.append(emb)
            recovered_names.append(cand_name)
            note = "Recovered 5-point alignment passed strict geometric validation."
        else:
            note = (
                f"Rejected by strict validation ({strict_res.reason or strict_res.status}); "
                "kept original Phase 3 fallback_bbox_crop unchanged without weakening thresholds."
            )

        recovery_attempts.append(
            RecoveryAttempt(
                filename=cand_name,
                image_path=img_path,
                original_alignment_method=rec["alignment_type"],
                original_failure_reason=det_row.get("detection_error", ""),
                recovery_method="YuNet 5-point similarity transform (224x224, BORDER_CONSTANT, strict max_oob=0.35)",
                resulting_oob_ratio=oob_val,
                resulting_reprojection_error_px=reproj_val,
                resulting_rotation_deg=rot_val,
                resulting_scale=scale_val,
                validation_passed=passed_strict,
                accepted=passed_strict,
                recovered_crop_path=crop_saved,
                outcome_note=note,
            )
        )

    rec_npz_path = emb_dir / "recovered_embeddings.npz"
    rec_mat = (
        np.vstack(recovered_vectors).astype(np.float32)
        if recovered_vectors
        else np.empty((0, 512), dtype=np.float32)
    )
    np.savez_compressed(rec_npz_path, embeddings=rec_mat, filenames=np.asarray(recovered_names))

    # --- Task 3 & 4: Build Evaluation Cohorts A, B, and C ---
    cohort_a = _evaluate_cohort(extracted, baseline_matrix, "Cohort A: Existing Baseline (52 embeddings)")

    strict_indices = [i for i, r in enumerate(extracted) if r["alignment_type"] == "aligned_5pt"]
    strict_records = [extracted[i] for i in strict_indices]
    strict_matrix = baseline_matrix[strict_indices]
    cohort_b = _evaluate_cohort(
        strict_records, strict_matrix, "Cohort B: Strict aligned_5pt Cohort (45 embeddings)"
    )

    # Cohort C: Candidate comparison (before vs after recovery)
    sim_all = compute_similarity_matrix(baseline_matrix)
    cohort_c_candidates: list[dict[str, Any]] = []
    for cand_name in RECOVERY_CANDIDATES:
        idx, rec = rec_by_name[cand_name]
        same_id_scores = [
            float(sim_all[idx, j])
            for j, rj in enumerate(extracted)
            if j != idx and rj["anonymous_identity_id"] == rec["anonymous_identity_id"]
        ]
        diff_id_scores = [
            float(sim_all[idx, j])
            for j, rj in enumerate(extracted)
            if rj["anonymous_identity_id"] != rec["anonymous_identity_id"]
        ]
        attempt = next(a for a in recovery_attempts if a.filename == cand_name)
        cohort_c_candidates.append(
            {
                "filename": cand_name,
                "baseline_alignment": rec["alignment_type"],
                "baseline_genuine_stats": asdict(summarize_scores(np.array(same_id_scores))),
                "baseline_impostor_stats": asdict(summarize_scores(np.array(diff_id_scores))),
                "recovery_accepted": attempt.accepted,
                "after_recovery_status": (
                    "evaluated" if attempt.accepted else "not_available_rejected_by_strict_validation"
                ),
            }
        )

    # Save Cohort Comparison CSV
    csv_file = Path(cohort_csv)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    with csv_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "cohort_name",
                "embedding_count",
                "genuine_pairs",
                "impostor_pairs",
                "genuine_mean",
                "impostor_mean",
                "eer",
                "eer_threshold",
                "roc_auc",
            ],
        )
        writer.writeheader()
        for c in (cohort_a, cohort_b):
            writer.writerow(
                {
                    "cohort_name": c["cohort_name"],
                    "embedding_count": c["embedding_count"],
                    "genuine_pairs": c["genuine_pair_count"],
                    "impostor_pairs": c["impostor_pair_count"],
                    "genuine_mean": c["genuine_stats"]["mean"],
                    "impostor_mean": c["impostor_stats"]["mean"],
                    "eer": c["eer"],
                    "eer_threshold": c["eer_threshold"],
                    "roc_auc": c["roc_auc"],
                }
            )

    # Figures
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    f_roc = fig_dir / "phase7e_cohort_roc_comparison.png"
    f_err = fig_dir / "phase7e_cohort_far_frr_comparison.png"
    _plot_cohort_roc(cohort_a, cohort_b, f_roc)
    _plot_cohort_far_frr(cohort_a, cohort_b, f_err)

    # Strip internal _roc arrays before JSON serialization
    cohort_a_pub = {k: v for k, v in cohort_a.items() if k != "_roc"}
    cohort_b_pub = {k: v for k, v in cohort_b.items() if k != "_roc"}

    rec_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "candidates_tested": len(recovery_attempts),
        "candidates_accepted": sum(1 for a in recovery_attempts if a.accepted),
        "candidates_rejected": sum(1 for a in recovery_attempts if not a.accepted),
        "recovered_embeddings_npz": rec_npz_path.as_posix(),
        "attempts": [asdict(a) for a in recovery_attempts],
    }
    Path(recovery_report_json).write_text(json.dumps(rec_payload, indent=2), encoding="utf-8")

    ver_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "threshold_convention": "similarity >= threshold => ACCEPT; similarity < threshold => REJECT",
        "cohort_a_baseline": cohort_a_pub,
        "cohort_b_strict_aligned": cohort_b_pub,
        "cohort_c_recovery_comparison": cohort_c_candidates,
        "population_shift_note": (
            "Cohort B excludes the 7 fallback_bbox_crop images (which represent tight close-ups "
            "of target_001), reducing target_001 from 42 to 35 embeddings. Metrics must not be "
            "interpreted as identical-population comparisons."
        ),
        "figures": {
            "cohort_roc_comparison": f_roc.as_posix(),
            "cohort_far_frr_comparison": f_err.as_posix(),
        },
    }
    Path(verification_report_json).write_text(json.dumps(ver_payload, indent=2), encoding="utf-8")
    Path(recovery_summary_txt).write_text(
        _format_phase7e_summary(rec_payload, cohort_a_pub, cohort_b_pub, cohort_c_candidates),
        encoding="utf-8",
    )

    return {"recovery": rec_payload, "verification": ver_payload}


def _plot_cohort_roc(ca: dict[str, Any], cb: dict[str, Any], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(ca["_roc"][0], ca["_roc"][1], label=f"Cohort A Baseline (AUC={ca['roc_auc']:.4f})", color="#E45756", linewidth=2)
    ax.plot(cb["_roc"][0], cb["_roc"][1], label=f"Cohort B Strict 5pt (AUC={cb['roc_auc']:.4f})", color="#4C78A8", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_title("Phase 7E Cohort ROC Comparison (Different Image Populations)")
    ax.set_xlabel("False Accept Rate (FAR)")
    ax.set_ylabel("True Accept Rate (1 - FRR)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def _plot_cohort_far_frr(ca: dict[str, Any], cb: dict[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, c, title in [
        (axes[0], ca, f"Cohort A Baseline (EER={ca['eer']:.3f})"),
        (axes[1], cb, f"Cohort B Strict 5pt (EER={cb['eer']:.3f})"),
    ]:
        ths = [r["threshold"] for r in c["threshold_sweep"]]
        fars = [r["far"] for r in c["threshold_sweep"]]
        frrs = [r["frr"] for r in c["threshold_sweep"]]
        ax.plot(ths, fars, marker="o", markersize=3, color="#E45756", label="FAR")
        ax.plot(ths, frrs, marker="s", markersize=3, color="#4C78A8", label="FRR")
        ax.scatter([c["eer_threshold"]], [c["eer"]], color="black", zorder=5, label=f"EER@{c['eer_threshold']:.3f}")
        ax.set_title(title)
        ax.set_xlabel("Threshold (sim >= th)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
    axes[0].set_ylabel("Error Rate")
    plt.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def _format_phase7e_summary(
    rec: dict[str, Any],
    ca: dict[str, Any],
    cb: dict[str, Any],
    cc: list[dict[str, Any]],
) -> str:
    lines = [
        "=== Phase 7E: Controlled Alignment Recovery & Cohort Re-evaluation ===",
        f"Generated At: {rec['generated_at']}",
        f"Candidates Tested: {rec['candidates_tested']} | Accepted: {rec['candidates_accepted']} | Rejected: {rec['candidates_rejected']}",
        "",
        "Recovery Attempts:",
    ]
    for a in rec["attempts"]:
        lines.append(
            f"  - {a['filename']}: accepted={a['accepted']} | oob={a['resulting_oob_ratio']} | "
            f"reproj={a['resulting_reprojection_error_px']}px | {a['outcome_note']}"
        )
    lines.extend(
        [
            "",
            "Cohort Comparison (Note: Different populations, not directly interchangeable):",
            f"  - Cohort A (Baseline, n={ca['embedding_count']}, gen={ca['genuine_pair_count']}, imp={ca['impostor_pair_count']}): EER={ca['eer']} @ {ca['eer_threshold']}, AUC={ca['roc_auc']}",
            f"  - Cohort B (Strict 5pt, n={cb['embedding_count']}, gen={cb['genuine_pair_count']}, imp={cb['impostor_pair_count']}): EER={cb['eer']} @ {cb['eer_threshold']}, AUC={cb['roc_auc']}",
            "",
            "Cohort C (Candidate Baseline Scores):",
        ]
    )
    for item in cc:
        lines.append(
            f"  - {item['filename']}: genuine_mean={item['baseline_genuine_stats']['mean']}, "
            f"impostor_mean={item['baseline_impostor_stats']['mean']}, status={item['after_recovery_status']}"
        )
    return "\n".join(lines) + "\n"
