"""Phase 6 exploratory robustness and appearance-variation analysis."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.recognition.similarity_analysis import summarize_scores

DEFAULT_CHILDHOOD_VALID = "WhatsApp Image 2026-11-27 at 8.43.23 AM.jpeg"
DEFAULT_CHILDHOOD_EXCLUDED = "WhatsApp Image 2026-11-27 at 8.44.00 AM.jpeg"


def _stats_dict(scores: np.ndarray) -> dict[str, Any]:
    st = summarize_scores(scores)
    return {
        "pair_count": st.pair_count,
        "min": st.min,
        "max": st.max,
        "mean": st.mean,
        "median": st.median,
        "std": st.std,
        "percentiles": st.percentiles,
    }


def _load_validated_inputs(
    dataset_csv: str | Path,
    embeddings_npz: str | Path,
    index_json: str | Path,
    sim_matrix_npy: str | Path,
) -> tuple[list[dict[str, str]], list[dict[str, Any]], np.ndarray]:
    """Load and cross-check metadata, embedding index, and similarity matrix."""
    csv_path = Path(dataset_csv)
    idx_path = Path(index_json)
    npz_path = Path(embeddings_npz)
    mat_path = Path(sim_matrix_npy)

    for p in (csv_path, idx_path, npz_path, mat_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required Phase 6 input not found: {p}")

    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))

    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    extracted = [r for r in idx_data["records"] if r.get("extraction_status") == "extracted"]

    npz = np.load(npz_path)
    npz_paths = [str(p) for p in npz["image_paths"].tolist()]
    if [r["image_path"] for r in extracted] != npz_paths:
        raise ValueError("Mismatch between embeddings_index.json and target_identity_embeddings.npz.")

    sim_matrix = np.load(mat_path)
    n = len(extracted)
    if sim_matrix.shape != (n, n):
        raise ValueError(f"Similarity matrix shape {sim_matrix.shape} does not match {n} embeddings.")
    if not np.all(np.isfinite(sim_matrix)):
        raise ValueError("Similarity matrix contains non-finite values.")

    return csv_rows, extracted, sim_matrix


def run_phase6_experiments(
    dataset_csv: str | Path = "data/metadata/dataset.csv",
    embeddings_npz: str | Path = "data/processed/embeddings/target_identity_embeddings.npz",
    index_json: str | Path = "data/processed/embeddings/embeddings_index.json",
    sim_matrix_npy: str | Path = "data/processed/embeddings/cosine_similarity_matrix.npy",
    childhood_valid_filename: str = DEFAULT_CHILDHOOD_VALID,
    childhood_excluded_filename: str = DEFAULT_CHILDHOOD_EXCLUDED,
    manual_template_csv: str | Path = "data/processed/metadata/manual_review_template.csv",
    report_json: str | Path = "results/metrics/phase6_robustness_report.json",
    summary_txt: str | Path = "results/logs/phase6_robustness_summary.txt",
    figures_dir: str | Path = "results/figures",
) -> dict[str, Any]:
    """Execute Experiments A–D and save Phase 6 figures, template, and reports."""
    csv_rows, extracted, sim_matrix = _load_validated_inputs(
        dataset_csv, embeddings_npz, index_json, sim_matrix_npy
    )
    n = len(extracted)
    filenames = [r["original_filename"] for r in extracted]
    alignments = [r["alignment_type"] for r in extracted]
    name_to_idx = {name: i for i, name in enumerate(filenames)}

    # --- Experiment A: Appearance Variation ---
    all_pairs: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            all_pairs.append(
                {
                    "file_a": filenames[i],
                    "file_b": filenames[j],
                    "alignment_a": alignments[i],
                    "alignment_b": alignments[j],
                    "similarity": round(float(sim_matrix[i, j]), 4),
                }
            )
    sorted_pairs = sorted(all_pairs, key=lambda p: p["similarity"], reverse=True)

    per_image_summary: list[dict[str, Any]] = []
    for i in range(n):
        others = np.delete(sim_matrix[i], i)
        per_image_summary.append(
            {
                "embedding_index": i,
                "filename": filenames[i],
                "alignment_type": alignments[i],
                "mean_similarity": round(float(np.mean(others)), 4),
                "median_similarity": round(float(np.median(others)), 4),
                "min_similarity": round(float(np.min(others)), 4),
                "max_similarity": round(float(np.max(others)), 4),
            }
        )
    per_image_sorted = sorted(per_image_summary, key=lambda x: x["mean_similarity"])

    # --- Experiment B: Childhood Image Case Study ---
    if childhood_valid_filename not in name_to_idx:
        raise ValueError(
            f"Valid childhood image '{childhood_valid_filename}' not found in extracted embeddings."
        )
    c_idx = name_to_idx[childhood_valid_filename]
    childhood_comparisons: list[dict[str, Any]] = []
    for j in range(n):
        if j == c_idx:
            continue
        childhood_comparisons.append(
            {
                "comparison_index": j,
                "filename": filenames[j],
                "alignment_type": alignments[j],
                "cosine_similarity": round(float(sim_matrix[c_idx, j]), 4),
            }
        )
    childhood_comparisons.sort(key=lambda r: r["cosine_similarity"], reverse=True)

    c_scores_all = np.array([r["cosine_similarity"] for r in childhood_comparisons], dtype=np.float64)
    c_scores_5pt = np.array(
        [r["cosine_similarity"] for r in childhood_comparisons if r["alignment_type"] == "aligned_5pt"],
        dtype=np.float64,
    )
    c_scores_fb = np.array(
        [r["cosine_similarity"] for r in childhood_comparisons if r["alignment_type"] == "fallback_bbox_crop"],
        dtype=np.float64,
    )

    excluded_row = next(
        (r for r in csv_rows if Path(r["image_path"]).name == childhood_excluded_filename),
        None,
    )
    excluded_case = {
        "filename": childhood_excluded_filename,
        "present_in_metadata": excluded_row is not None,
        "face_detected": excluded_row.get("face_detected") if excluded_row else None,
        "alignment_status": excluded_row.get("alignment_status") if excluded_row else None,
        "extraction_status": excluded_row.get("extraction_status") if excluded_row else None,
        "quantitative_status": "excluded",
        "exclusion_reason": "no_face (Phase 3 detection threshold=0.6; no valid embedding exists)",
        "qualitative_note": (
            "Childhood 3/4-profile photograph wearing sunglasses. Excluded from numerical similarity "
            "analysis without fabricating an embedding or assigning a zero score. In Phase 3's "
            "diagnostic threshold=0.45 test, YuNet localized a face at conf=0.5110."
        ),
    }

    # --- Experiment C: Alignment-Type Impact ---
    grp_5pt: list[float] = []
    grp_fb: list[float] = []
    grp_cross: list[float] = []
    for p in all_pairs:
        a1, a2 = p["alignment_a"], p["alignment_b"]
        if a1 == "aligned_5pt" and a2 == "aligned_5pt":
            grp_5pt.append(p["similarity"])
        elif a1 == "fallback_bbox_crop" and a2 == "fallback_bbox_crop":
            grp_fb.append(p["similarity"])
        else:
            grp_cross.append(p["similarity"])

    # --- Experiment D: Manual Review Template ---
    mean_by_name = {item["filename"]: item["mean_similarity"] for item in per_image_summary}
    template_path = _write_manual_review_template(csv_rows, mean_by_name, manual_template_csv)

    # --- Step 4: Visualizations ---
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_c_dist = fig_dir / "childhood_similarity_distribution.png"
    fig_c_rank = fig_dir / "childhood_ranked_similarities.png"
    fig_align = fig_dir / "phase6_alignment_type_comparison.png"
    fig_low = fig_dir / "phase6_low_similarity_summary.png"

    _plot_childhood_distribution(c_scores_5pt, c_scores_fb, childhood_valid_filename, fig_c_dist)
    _plot_childhood_ranked(childhood_comparisons, childhood_valid_filename, fig_c_rank)
    _plot_alignment_groups(grp_5pt, grp_cross, grp_fb, fig_align)
    _plot_low_similarity_summary(per_image_sorted, fig_low)

    payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "valid_embedding_count": n,
        "skipped_image_count": len(csv_rows) - n,
        "experiment_a_appearance_variation": {
            "overall_pair_statistics": _stats_dict(np.array([p["similarity"] for p in all_pairs])),
            "top_10_most_similar_pairs": sorted_pairs[:10],
            "bottom_10_least_similar_pairs": list(reversed(sorted_pairs[-10:])),
            "lowest_mean_similarity_images": per_image_sorted[:10],
            "per_image_summary": per_image_sorted,
        },
        "experiment_b_childhood_case_study": {
            "valid_case": {
                "filename": childhood_valid_filename,
                "alignment_type": alignments[c_idx],
                "comparison_count": len(childhood_comparisons),
                "overall_statistics": _stats_dict(c_scores_all),
                "vs_aligned_5pt_statistics": _stats_dict(c_scores_5pt),
                "vs_fallback_bbox_crop_statistics": _stats_dict(c_scores_fb),
                "most_similar_5": childhood_comparisons[:5],
                "least_similar_5": list(reversed(childhood_comparisons[-5:])),
                "all_comparisons": childhood_comparisons,
            },
            "excluded_case": excluded_case,
            "case_study_limitations": [
                "Only 2 known childhood images exist (1 with a valid aligned_5pt embedding, 1 excluded as no_face).",
                "Cannot support statistical claims about age-invariant recognition performance.",
            ],
        },
        "experiment_c_alignment_impact": {
            "aligned_5pt_vs_aligned_5pt": _stats_dict(np.array(grp_5pt)),
            "aligned_5pt_vs_fallback": _stats_dict(np.array(grp_cross)),
            "fallback_vs_fallback": _stats_dict(np.array(grp_fb)),
            "confounding_note": (
                "Alignment type is confounded with close-up framing, pose, lighting, and age; "
                "causality cannot be concluded from this single-identity observational dataset."
            ),
        },
        "experiment_d_manual_review_template": template_path.as_posix(),
        "scientific_limitations": [
            "Exploratory single-identity study; cannot measure FAR/FRR or establish a decision threshold.",
            "Does not demonstrate general age-invariant face recognition accuracy.",
            "Visual quality/pose labels are not inferred automatically; a manual-review template was generated.",
        ],
        "figures": {
            "childhood_distribution": fig_c_dist.as_posix(),
            "childhood_ranked": fig_c_rank.as_posix(),
            "alignment_comparison": fig_align.as_posix(),
            "low_similarity_summary": fig_low.as_posix(),
        },
    }

    rep_out = Path(report_json)
    rep_out.parent.mkdir(parents=True, exist_ok=True)
    rep_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    txt_out = Path(summary_txt)
    txt_out.parent.mkdir(parents=True, exist_ok=True)
    txt_out.write_text(_format_phase6_summary(payload), encoding="utf-8")

    return payload


def _write_manual_review_template(
    csv_rows: list[dict[str, str]],
    mean_by_name: dict[str, float],
    output_path: str | Path,
) -> Path:
    """Create a manual-review CSV template without inventing personal/quality labels."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_path",
        "original_filename",
        "image_width",
        "image_height",
        "face_detected",
        "alignment_status",
        "mean_similarity_to_others",
        "manual_age_group",
        "manual_pose",
        "manual_lighting",
        "manual_glasses",
        "manual_facial_hair",
        "manual_quality",
        "manual_notes",
    ]
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_rows:
            fname = Path(row["image_path"]).name
            writer.writerow(
                {
                    "image_path": row["image_path"],
                    "original_filename": fname,
                    "image_width": row.get("image_width", ""),
                    "image_height": row.get("image_height", ""),
                    "face_detected": row.get("face_detected", ""),
                    "alignment_status": row.get("alignment_status", ""),
                    "mean_similarity_to_others": (
                        f"{mean_by_name[fname]:.4f}" if fname in mean_by_name else ""
                    ),
                    "manual_age_group": "",
                    "manual_pose": "",
                    "manual_lighting": "",
                    "manual_glasses": "",
                    "manual_facial_hair": "",
                    "manual_quality": "",
                    "manual_notes": "",
                }
            )
    return out


def _plot_childhood_distribution(
    scores_5pt: np.ndarray,
    scores_fb: np.ndarray,
    childhood_name: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.hist(
        [scores_5pt, scores_fb],
        bins=12,
        stacked=True,
        label=[f"vs aligned_5pt (n={len(scores_5pt)})", f"vs fallback_bbox_crop (n={len(scores_fb)})"],
        color=["#4C78A8", "#F58518"],
        edgecolor="white",
    )
    ax.set_title(f"Cosine Similarity of Childhood Image ({childhood_name}) vs. Other Valid Embeddings")
    ax.set_xlabel("Cosine Similarity Score (not a probability)")
    ax.set_ylabel("Image Count")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_childhood_ranked(
    comparisons: list[dict[str, Any]],
    childhood_name: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 10))
    ordered = list(reversed(comparisons))
    labels = [
        f"{r['filename'].replace('WhatsApp Image 2026-11-27 at ', '')} ({'5pt' if r['alignment_type'] == 'aligned_5pt' else 'fb'})"
        for r in ordered
    ]
    vals = [r["cosine_similarity"] for r in ordered]
    colors = ["#4C78A8" if r["alignment_type"] == "aligned_5pt" else "#F58518" for r in ordered]

    ax.barh(range(len(ordered)), vals, color=colors)
    ax.set_yticks(range(len(ordered)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Cosine Similarity Score")
    ax.set_title(f"Ranked Cosine Similarities for {childhood_name} (n={len(ordered)} comparisons)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_alignment_groups(
    grp_5pt: list[float],
    grp_cross: list[float],
    grp_fb: list[float],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    labels = [
        f"aligned_5pt vs aligned_5pt\n(n={len(grp_5pt)})",
        f"aligned_5pt vs fallback\n(n={len(grp_cross)})",
        f"fallback vs fallback\n(n={len(grp_fb)})",
    ]
    ax.boxplot(
        [grp_5pt, grp_cross, grp_fb],
        tick_labels=labels,
        patch_artist=True,
        boxprops=dict(facecolor="#72B7B2", alpha=0.75),
    )
    ax.set_title("Pairwise Cosine Similarity by Alignment Type (Confounded Observational Groups)")
    ax.set_ylabel("Cosine Similarity Score")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_low_similarity_summary(
    per_image_sorted: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 10))
    labels = [
        f"{r['filename'].replace('WhatsApp Image 2026-11-27 at ', '')} ({'5pt' if r['alignment_type'] == 'aligned_5pt' else 'fb'})"
        for r in per_image_sorted
    ]
    means = [r["mean_similarity"] for r in per_image_sorted]
    colors = ["#4C78A8" if r["alignment_type"] == "aligned_5pt" else "#F58518" for r in per_image_sorted]

    ax.barh(range(len(per_image_sorted)), means, color=colors)
    ax.set_yticks(range(len(per_image_sorted)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Mean Cosine Similarity to Other 41 Embeddings")
    ax.set_title("Per-Image Mean Cosine Similarity (Lowest to Highest)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _format_phase6_summary(payload: dict[str, Any]) -> str:
    exp_a = payload["experiment_a_appearance_variation"]
    exp_b = payload["experiment_b_childhood_case_study"]
    vc = exp_b["valid_case"]
    ec = exp_b["excluded_case"]
    exp_c = payload["experiment_c_alignment_impact"]

    lines = [
        "=== Phase 6: Robustness & Appearance Variation Summary ===",
        f"Generated At: {payload['generated_at']}",
        f"Valid Embeddings: {payload['valid_embedding_count']} (Skipped: {payload['skipped_image_count']})",
        "",
        "--- Experiment A: Appearance Variation ---",
        f"Lowest Mean-Similarity Images (top 5):",
    ]
    for item in exp_a["lowest_mean_similarity_images"][:5]:
        lines.append(
            f"  - {item['mean_similarity']:.4f} | {item['filename']} ({item['alignment_type']})"
        )

    lines.extend(
        [
            "",
            "--- Experiment B: Childhood Image Case Study ---",
            f"1) Quantitative Case: {vc['filename']} ({vc['alignment_type']}, n={vc['comparison_count']} comparisons)",
            f"   All comparisons: {vc['overall_statistics']}",
            f"   vs aligned_5pt: {vc['vs_aligned_5pt_statistics']}",
            f"   vs fallback_bbox_crop: {vc['vs_fallback_bbox_crop_statistics']}",
            "   Most Similar (top 3):",
        ]
    )
    for item in vc["most_similar_5"][:3]:
        lines.append(f"     * {item['cosine_similarity']:.4f} | {item['filename']} ({item['alignment_type']})")
    lines.append("   Least Similar (bottom 3):")
    for item in vc["least_similar_5"][:3]:
        lines.append(f"     * {item['cosine_similarity']:.4f} | {item['filename']} ({item['alignment_type']})")

    lines.extend(
        [
            f"2) Excluded Quantitative Case: {ec['filename']}",
            f"   Status: {ec['quantitative_status']} | Reason: {ec['exclusion_reason']}",
            f"   Qualitative Note: {ec['qualitative_note']}",
            "",
            "--- Experiment C: Alignment-Type Impact ---",
            f"  aligned_5pt vs aligned_5pt: {exp_c['aligned_5pt_vs_aligned_5pt']}",
            f"  aligned_5pt vs fallback: {exp_c['aligned_5pt_vs_fallback']}",
            f"  fallback vs fallback: {exp_c['fallback_vs_fallback']}",
            f"  Note: {exp_c['confounding_note']}",
            "",
            f"--- Experiment D: Manual Review Template ---",
            f"  Saved to: {payload['experiment_d_manual_review_template']}",
        ]
    )
    return "\n".join(lines) + "\n"
