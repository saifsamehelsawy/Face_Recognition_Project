"""Phase 8D identity-level evaluation, near-duplicate audit, and alignment sensitivity."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation.metrics import (
    compute_eer,
    compute_roc_curve,
    compute_verification_metrics,
)
from src.evaluation.phase8c_verification import _load_v2_embeddings
from src.recognition.face_matcher import compute_similarity_matrix
from src.recognition.similarity_analysis import summarize_scores


def _stats_row(scores: np.ndarray) -> dict[str, Any]:
    st = summarize_scores(scores)
    return {
        "pair_count": st.pair_count,
        "mean": st.mean,
        "median": st.median,
        "std": st.std,
        "min": st.min,
        "max": st.max,
        "p5": st.percentiles.get("p5"),
        "p25": st.percentiles.get("p25"),
        "p75": st.percentiles.get("p75"),
        "p95": st.percentiles.get("p95"),
    }


def run_phase8d_identity_analysis(
    v2_index_json: str | Path = "data/processed/embeddings/multi_identity_embeddings_index_v2.json",
    target_npz: str | Path = "data/processed/embeddings/target_identity_embeddings.npz",
    other_npz: str | Path = "data/processed/embeddings/other_identities_embeddings.npz",
    phase8b_npz: str | Path = "data/processed/embeddings/phase8b_new_embeddings.npz",
    phase8c_report_json: str | Path = "results/metrics/phase8c_verification_report.json",
    report_json: str | Path = "results/metrics/phase8d_identity_analysis_report.json",
    summary_txt: str | Path = "results/logs/phase8d_identity_analysis_summary.txt",
    identity_csv: str | Path = "results/metrics/phase8d_identity_metrics.csv",
    image_level_csv: str | Path = "results/metrics/phase8d_image_level_analysis.csv",
    alignment_csv: str | Path = "results/metrics/phase8d_alignment_sensitivity.csv",
    near_dup_csv: str | Path = "results/metrics/phase8d_near_duplicate_audit.csv",
    figures_dir: str | Path = "results/figures",
) -> dict[str, Any]:
    """Perform read-only identity-level, image-level, near-duplicate, and threshold audit."""
    v2_data = json.loads(Path(v2_index_json).read_text(encoding="utf-8"))
    all_v2_records = v2_data["records"]

    records, matrix = _load_v2_embeddings(v2_index_json, target_npz, other_npz, phase8b_npz)
    n = len(records)
    sim_matrix = compute_similarity_matrix(matrix)

    ids = [r["anonymous_identity_id"] for r in records]
    aligns = [r["alignment_type"] for r in records]
    paths = [r["image_path"] for r in records]
    names = [r["original_filename"] for r in records]

    # --- 1. Identity-level genuine & impostor scores ---
    gen_by_id: dict[str, list[float]] = defaultdict(list)
    imp_by_pair: dict[str, list[float]] = defaultdict(list)

    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_matrix[i, j])
            if ids[i] == ids[j]:
                gen_by_id[ids[i]].append(score)
            else:
                imp_by_pair[" vs ".join(sorted([ids[i], ids[j]]))].append(score)

    identity_rows: list[dict[str, Any]] = []
    for id_name, sc_list in sorted(gen_by_id.items()):
        row = {"comparison_type": "genuine", "group_label": id_name}
        row.update(_stats_row(np.asarray(sc_list, dtype=np.float64)))
        identity_rows.append(row)
    for pair_name, sc_list in sorted(imp_by_pair.items()):
        row = {"comparison_type": "impostor", "group_label": pair_name}
        row.update(_stats_row(np.asarray(sc_list, dtype=np.float64)))
        identity_rows.append(row)

    _write_csv(
        identity_csv,
        ["comparison_type", "group_label", "pair_count", "mean", "median", "std", "min", "max", "p5", "p25", "p75", "p95"],
        identity_rows,
    )

    # --- 2. Target image-level analysis (target_001) ---
    p8c = json.loads(Path(phase8c_report_json).read_text(encoding="utf-8"))
    ref_eer_all = float(p8c["all_valid_cohort"]["eer_threshold"])
    ref_eer_strict = float(p8c["strict_aligned_cohort"]["eer_threshold"])

    target_image_rows: list[dict[str, Any]] = []
    for i in range(n):
        if ids[i] != "target_001":
            continue
        gen_scores = np.array([sim_matrix[i, j] for j in range(n) if j != i and ids[j] == "target_001"], dtype=np.float64)
        imp_scores = np.array([sim_matrix[i, j] for j in range(n) if ids[j] != "target_001"], dtype=np.float64)
        fr_at_all = int(np.sum(gen_scores < ref_eer_all))
        fa_at_all = int(np.sum(imp_scores >= ref_eer_all))
        target_image_rows.append(
            {
                "embedding_idx": i,
                "filename": names[i],
                "image_path": paths[i],
                "alignment_type": aligns[i],
                "genuine_mean": round(float(np.mean(gen_scores)), 4),
                "genuine_min": round(float(np.min(gen_scores)), 4),
                "genuine_max": round(float(np.max(gen_scores)), 4),
                "impostor_mean": round(float(np.mean(imp_scores)), 4),
                "impostor_max": round(float(np.max(imp_scores)), 4),
                "genuine_below_ref_eer": fr_at_all,
                "impostor_above_ref_eer": fa_at_all,
                "total_overlap_errors_at_ref_eer": fr_at_all + fa_at_all,
            }
        )
    target_image_rows.sort(key=lambda r: r["genuine_mean"])

    _write_csv(
        image_level_csv,
        list(target_image_rows[0].keys()),
        target_image_rows,
    )

    # --- 3. Near-duplicate audit (8.52.11 vs 8.52.27) ---
    rec_11 = next((r for r in all_v2_records if "8.52.11" in r.get("original_filename", "")), None)
    rec_27 = next((r for r in all_v2_records if "8.52.27" in r.get("original_filename", "")), None)

    both_valid = bool(
        rec_11
        and rec_27
        and rec_11.get("processing_status") == "extracted"
        and rec_27.get("processing_status") == "extracted"
    )
    mutual_sim: float | None = None
    if both_valid:
        i11 = paths.index(rec_11["image_path"])
        i27 = paths.index(rec_27["image_path"])
        mutual_sim = round(float(sim_matrix[i11, i27]), 4)

    near_dup_rows = [
        {
            "filename": r.get("original_filename", "") if r else "missing",
            "image_path": r.get("image_path", "") if r else "",
            "present_in_v2_index": r is not None,
            "detection_status": r.get("detection_status", "") if r else "",
            "alignment_type": r.get("alignment_type", "") if r else "",
            "processing_status": r.get("processing_status", "") if r else "",
            "included_in_genuine_pairs": r is not None and r.get("processing_status") == "extracted",
            "mutual_cosine_similarity": mutual_sim if mutual_sim is not None else "N/A (one image skipped)",
        }
        for r in (rec_11, rec_27)
    ]
    _write_csv(near_dup_csv, list(near_dup_rows[0].keys()), near_dup_rows)

    # --- 4. Alignment & cohort sensitivity + 5. Threshold sensitivity ---
    strict_idx = [i for i in range(n) if aligns[i] == "aligned_5pt"]
    all_pairs_y, all_pairs_s = _collect_pairs(sim_matrix, ids, list(range(n)))
    strict_pairs_y, strict_pairs_s = _collect_pairs(sim_matrix, ids, strict_idx)

    # Fallback-involved target genuine vs impostor
    fb_idx = [i for i in range(n) if aligns[i] == "fallback_bbox_crop"]
    align_rows: list[dict[str, Any]] = []
    for cohort_label, y_arr, s_arr in [
        ("All Valid (n=83)", all_pairs_y, all_pairs_s),
        ("Strict aligned_5pt (n=76)", strict_pairs_y, strict_pairs_s),
    ]:
        eer_info = compute_eer(y_arr, s_arr)
        _, _, _, auc_val = compute_roc_curve(y_arr, s_arr)
        for th_label, th_val in [("ref_all_valid_eer", ref_eer_all), ("ref_strict_5pt_eer", ref_eer_strict)]:
            m = compute_verification_metrics(y_arr, s_arr, th_val)
            align_rows.append(
                {
                    "cohort": cohort_label,
                    "reference_threshold_name": th_label,
                    "threshold": th_val,
                    "far": m["far"],
                    "frr": m["frr"],
                    "genuine_accept_rate": m["tar"],
                    "impostor_reject_rate": round(1.0 - m["far"], 6),
                    "cohort_eer": eer_info["eer"],
                    "cohort_roc_auc": auc_val,
                }
            )
    _write_csv(alignment_csv, list(align_rows[0].keys()), align_rows)

    # Figures
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    f_id = fig_dir / "phase8d_identity_score_distributions.png"
    f_img = fig_dir / "phase8d_target_image_overlap.png"
    _plot_identity_distributions(gen_by_id, imp_by_pair, f_id)
    _plot_target_image_overlap(target_image_rows, ref_eer_all, f_img)

    payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "identity_level_metrics": identity_rows,
        "target_image_summary": {
            "total_target_embeddings": len(target_image_rows),
            "fallback_count": len(fb_idx),
            "lowest_genuine_mean_5": target_image_rows[:5],
            "highest_impostor_max_5": sorted(target_image_rows, key=lambda r: r["impostor_max"], reverse=True)[:5],
            "highest_overlap_errors_5": sorted(
                target_image_rows, key=lambda r: r["total_overlap_errors_at_ref_eer"], reverse=True
            )[:5],
        },
        "near_duplicate_audit": {
            "both_present_with_valid_embeddings": both_valid,
            "mutual_cosine_similarity": mutual_sim,
            "included_as_pair_in_genuine_eval": both_valid,
            "explanation": (
                "8.52.11 AM.jpeg has processing_status='skipped' (no_face in Phase 3), so only "
                "8.52.27 AM.jpeg has a valid embedding in v2. Therefore the near-duplicate pair "
                "is NOT present in pairwise genuine calculations and has zero inflationary effect."
                if not both_valid
                else "Both images are present in v2; sensitivity check required."
            ),
            "records": near_dup_rows,
        },
        "threshold_and_alignment_sensitivity": align_rows,
        "scientific_limitations": [
            "Only 3 identities (target_001, person_002, person_003); pairwise comparisons are non-independent.",
            "Observed alignment sensitivity reflects correlation with tight close-up framing and pose, not proven causality.",
            "Reference EER thresholds are exploratory only and must not be used as final production thresholds.",
        ],
        "figures": {
            "identity_distributions": f_id.as_posix(),
            "target_image_overlap": f_img.as_posix(),
        },
    }

    Path(report_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    Path(summary_txt).write_text(_format_summary(payload), encoding="utf-8")
    return payload


def _collect_pairs(
    sim_matrix: np.ndarray,
    ids: list[str],
    indices: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    y_list: list[int] = []
    s_list: list[float] = []
    for pos_a in range(len(indices)):
        i = indices[pos_a]
        for pos_b in range(pos_a + 1, len(indices)):
            j = indices[pos_b]
            y_list.append(1 if ids[i] == ids[j] else 0)
            s_list.append(float(sim_matrix[i, j]))
    return np.asarray(y_list, dtype=np.int32), np.asarray(s_list, dtype=np.float64)


def _write_csv(path: str | Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_identity_distributions(
    gen_by_id: dict[str, list[float]],
    imp_by_pair: dict[str, list[float]],
    out: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [f"Gen: {k}\n(n={len(v)})" for k, v in sorted(gen_by_id.items())] + [
        f"Imp: {k}\n(n={len(v)})" for k, v in sorted(imp_by_pair.items())
    ]
    data = [v for _, v in sorted(gen_by_id.items())] + [v for _, v in sorted(imp_by_pair.items())]
    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)
    for idx, box in enumerate(bp["boxes"]):
        box.set_facecolor("#4C78A8" if idx < len(gen_by_id) else "#E45756")
        box.set_alpha(0.7)
    ax.set_title("Phase 8D Identity-Level Genuine & Impostor Cosine Similarity Distributions")
    ax.set_ylabel("Cosine Similarity Score")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.xticks(fontsize=8)
    plt.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def _plot_target_image_overlap(rows: list[dict[str, Any]], ref_th: float, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for align_type, color in [("aligned_5pt", "#4C78A8"), ("fallback_bbox_crop", "#F58518")]:
        sub = [r for r in rows if r["alignment_type"] == align_type]
        ax.scatter(
            [r["genuine_mean"] for r in sub],
            [r["impostor_max"] for r in sub],
            label=f"{align_type} (n={len(sub)})",
            color=color,
            alpha=0.8,
        )
    ax.axvline(ref_th, color="gray", linestyle="--", linewidth=1, label=f"Ref EER Thresh ({ref_th:.3f})")
    ax.axhline(ref_th, color="gray", linestyle=":", linewidth=1)
    ax.set_title("target_001 Image-Level: Genuine Mean vs. Impostor Max Similarity")
    ax.set_xlabel("Mean Genuine Cosine Similarity")
    ax.set_ylabel("Max Impostor Cosine Similarity")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def _format_summary(p: dict[str, Any]) -> str:
    lines = [
        "=== Phase 8D: Identity-Level Evaluation & Dataset Audit ===",
        f"Generated At: {p['generated_at']}",
        "",
        "Identity-Level Metrics:",
    ]
    for r in p["identity_level_metrics"]:
        lines.append(
            f"  - [{r['comparison_type']}] {r['group_label']} (n={r['pair_count']}): "
            f"mean={r['mean']}, median={r['median']}, std={r['std']}, range=[{r['min']}, {r['max']}]"
        )
    nd = p["near_duplicate_audit"]
    lines.extend(
        [
            "",
            "Near-Duplicate Audit (8.52.11 vs 8.52.27):",
            f"  Both valid in v2: {nd['both_present_with_valid_embeddings']} | {nd['explanation']}",
            "",
            "Threshold & Alignment Sensitivity:",
        ]
    )
    for ar in p["threshold_and_alignment_sensitivity"]:
        lines.append(
            f"  - {ar['cohort']} @ {ar['reference_threshold_name']} ({ar['threshold']:.4f}): "
            f"FAR={ar['far']:.4f}, FRR={ar['frr']:.4f}, GAR={ar['genuine_accept_rate']:.4f}, IRR={ar['impostor_reject_rate']:.4f}"
        )
    return "\n".join(lines) + "\n"
