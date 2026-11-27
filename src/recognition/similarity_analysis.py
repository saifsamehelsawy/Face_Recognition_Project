"""Phase 5 intra-identity cosine similarity matrix and alignment-type analysis."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.recognition.face_matcher import compute_similarity_matrix


@dataclass
class SimilarityStats:
    """Descriptive statistics for a set of pairwise cosine similarity scores."""

    pair_count: int
    min: float | None
    max: float | None
    mean: float | None
    median: float | None
    std: float | None
    percentiles: dict[str, float] = field(default_factory=dict)


def summarize_scores(scores: np.ndarray) -> SimilarityStats:
    """Compute min, max, mean, median, std, and percentiles for 1-D similarity scores."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        return SimilarityStats(
            pair_count=0, min=None, max=None, mean=None, median=None, std=None
        )
    pct_keys = [5, 10, 25, 50, 75, 90, 95]
    pct_vals = np.percentile(arr, pct_keys)
    return SimilarityStats(
        pair_count=int(arr.size),
        min=round(float(np.min(arr)), 4),
        max=round(float(np.max(arr)), 4),
        mean=round(float(np.mean(arr)), 4),
        median=round(float(np.median(arr)), 4),
        std=round(float(np.std(arr, ddof=0)), 4),
        percentiles={f"p{k}": round(float(v), 4) for k, v in zip(pct_keys, pct_vals)},
    )


def run_similarity_analysis(
    embeddings_npz: str | Path = "data/processed/embeddings/target_identity_embeddings.npz",
    index_json: str | Path = "data/processed/embeddings/embeddings_index.json",
    matrix_npy: str | Path = "data/processed/embeddings/cosine_similarity_matrix.npy",
    matrix_csv: str | Path = "data/processed/embeddings/cosine_similarity_matrix.csv",
    report_json: str | Path = "results/metrics/similarity_analysis_report.json",
    summary_txt: str | Path = "results/logs/similarity_analysis_summary.txt",
    figures_dir: str | Path = "results/figures",
    top_k_pairs: int = 10,
) -> dict[str, Any]:
    """Compute pairwise cosine similarities, group statistics, and visual reports."""
    npz_path = Path(embeddings_npz)
    idx_path = Path(index_json)
    if not npz_path.is_file():
        raise FileNotFoundError(f"Embeddings file not found: {npz_path}")
    if not idx_path.is_file():
        raise FileNotFoundError(f"Embeddings index not found: {idx_path}")

    npz = np.load(npz_path)
    embeddings = np.asarray(npz["embeddings"], dtype=np.float32)
    npz_paths = [str(p) for p in npz["image_paths"].tolist()]
    npz_alignments = [str(a) for a in npz["alignment_types"].tolist()]

    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    extracted_records = [
        r for r in idx_data["records"] if r.get("extraction_status") == "extracted"
    ]
    if len(extracted_records) != len(npz_paths) or [r["image_path"] for r in extracted_records] != npz_paths:
        raise ValueError("Mismatch between embeddings_index.json and target_identity_embeddings.npz ordering.")

    filenames = [r["original_filename"] for r in extracted_records]
    n = len(filenames)

    sim_matrix = compute_similarity_matrix(embeddings)

    npy_out = Path(matrix_npy)
    npy_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(npy_out, sim_matrix)

    csv_out = Path(matrix_csv)
    df_mat = pd.DataFrame(sim_matrix, index=filenames, columns=filenames)
    df_mat.to_csv(csv_out, float_format="%.6f")

    # Collect all unique non-self pairs (i < j)
    pairs: list[dict[str, Any]] = []
    group_scores: dict[str, list[float]] = {
        "aligned_5pt_vs_aligned_5pt": [],
        "fallback_vs_fallback": [],
        "aligned_5pt_vs_fallback": [],
    }

    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_matrix[i, j])
            a_i = npz_alignments[i]
            a_j = npz_alignments[j]
            if a_i == "aligned_5pt" and a_j == "aligned_5pt":
                grp = "aligned_5pt_vs_aligned_5pt"
            elif a_i == "fallback_bbox_crop" and a_j == "fallback_bbox_crop":
                grp = "fallback_vs_fallback"
            else:
                grp = "aligned_5pt_vs_fallback"
            group_scores[grp].append(score)
            pairs.append(
                {
                    "index_a": i,
                    "index_b": j,
                    "file_a": filenames[i],
                    "file_b": filenames[j],
                    "alignment_a": a_i,
                    "alignment_b": a_j,
                    "group": grp,
                    "similarity": round(score, 4),
                }
            )

    all_scores = np.array([p["similarity"] for p in pairs], dtype=np.float64)
    overall_stats = summarize_scores(all_scores)
    group_stats = {
        k: summarize_scores(np.array(v, dtype=np.float64)) for k, v in group_scores.items()
    }

    sorted_pairs = sorted(pairs, key=lambda p: p["similarity"], reverse=True)
    most_similar = sorted_pairs[:top_k_pairs]
    least_similar = list(reversed(sorted_pairs[-top_k_pairs:]))

    # Generate visualizations
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    heatmap_path = fig_dir / "cosine_similarity_heatmap.png"
    hist_path = fig_dir / "pairwise_similarity_histogram.png"
    align_plot_path = fig_dir / "similarity_by_alignment_type.png"

    _plot_heatmap(sim_matrix, filenames, heatmap_path)
    _plot_histogram(all_scores, overall_stats, hist_path)
    _plot_alignment_comparison(group_scores, align_plot_path)

    payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": f"{idx_data.get('model_name')} ({idx_data.get('model_version')})",
        "embedding_count": n,
        "embedding_dim": int(embeddings.shape[1]),
        "matrix_shape": [int(sim_matrix.shape[0]), int(sim_matrix.shape[1])],
        "unique_non_self_pairs": len(pairs),
        "alignment_counts": {
            "aligned_5pt": sum(1 for a in npz_alignments if a == "aligned_5pt"),
            "fallback_bbox_crop": sum(1 for a in npz_alignments if a == "fallback_bbox_crop"),
        },
        "overall_statistics": _stats_to_dict(overall_stats),
        "alignment_group_statistics": {
            k: _stats_to_dict(v) for k, v in group_stats.items()
        },
        "most_similar_pairs": most_similar,
        "least_similar_pairs": least_similar,
        "dataset_limitations": [
            "Single-identity dataset (target_identity only): this is an intra-identity similarity analysis.",
            "Cannot establish a general decision threshold or measure FAR/FRR without negative/impostor identities.",
            "Lower similarity in fallback_bbox_crop pairs may reflect close-up framing, pose, or lighting rather than alignment method alone.",
        ],
        "artifacts": {
            "matrix_npy": npy_out.as_posix(),
            "matrix_csv": csv_out.as_posix(),
            "heatmap": heatmap_path.as_posix(),
            "histogram": hist_path.as_posix(),
            "alignment_comparison": align_plot_path.as_posix(),
        },
    }

    rep_out = Path(report_json)
    rep_out.parent.mkdir(parents=True, exist_ok=True)
    rep_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    txt_out = Path(summary_txt)
    txt_out.parent.mkdir(parents=True, exist_ok=True)
    txt_out.write_text(_format_summary_txt(payload), encoding="utf-8")

    return payload


def _stats_to_dict(stats: SimilarityStats) -> dict[str, Any]:
    return {
        "pair_count": stats.pair_count,
        "min": stats.min,
        "max": stats.max,
        "mean": stats.mean,
        "median": stats.median,
        "std": stats.std,
        "percentiles": stats.percentiles,
    }


def _plot_heatmap(sim_matrix: np.ndarray, labels: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 8.5))
    vmin = max(-1.0, float(np.min(sim_matrix)) - 0.05)
    im = ax.imshow(sim_matrix, cmap="viridis", vmin=vmin, vmax=1.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine Similarity ([-1, 1], not a probability)")

    short_labels = [f"[{i+1:02d}] {name.replace('WhatsApp Image 2026-11-27 at ', '')}" for i, name in enumerate(labels)]
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(short_labels, rotation=90, fontsize=6)
    ax.set_yticklabels(short_labels, fontsize=6)
    ax.set_title("Intra-Identity Pairwise Cosine Similarity Matrix (42 x 42)")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_histogram(scores: np.ndarray, stats: SimilarityStats, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(scores, bins=20, color="#4C78A8", edgecolor="white", alpha=0.9)
    if stats.mean is not None:
        ax.axvline(stats.mean, color="#E45756", linestyle="--", linewidth=1.5, label=f"Mean ({stats.mean:.3f})")
    if stats.median is not None:
        ax.axvline(stats.median, color="#F58518", linestyle=":", linewidth=1.5, label=f"Median ({stats.median:.3f})")
    ax.set_title(f"Non-Self Pairwise Cosine Similarities (n = {stats.pair_count} pairs)")
    ax.set_xlabel("Cosine Similarity Score")
    ax.set_ylabel("Pair Count")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_alignment_comparison(group_scores: dict[str, list[float]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ordered_keys = [
        "aligned_5pt_vs_aligned_5pt",
        "aligned_5pt_vs_fallback",
        "fallback_vs_fallback",
    ]
    labels = [
        f"5pt vs 5pt\n(n={len(group_scores['aligned_5pt_vs_aligned_5pt'])})",
        f"5pt vs Fallback\n(n={len(group_scores['aligned_5pt_vs_fallback'])})",
        f"Fallback vs Fallback\n(n={len(group_scores['fallback_vs_fallback'])})",
    ]
    data = [group_scores[k] for k in ordered_keys]
    ax.boxplot(data, tick_labels=labels, patch_artist=True, boxprops=dict(facecolor="#72B7B2", alpha=0.7))
    ax.set_title("Pairwise Cosine Similarity by Alignment Type")
    ax.set_ylabel("Cosine Similarity Score")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _format_summary_txt(payload: dict[str, Any]) -> str:
    o = payload["overall_statistics"]
    g = payload["alignment_group_statistics"]
    lines = [
        "=== Phase 5: Intra-Identity Cosine Similarity Analysis ===",
        f"Generated At: {payload['generated_at']}",
        f"Model: {payload['model']}",
        f"Matrix Shape: {payload['matrix_shape'][0]} x {payload['matrix_shape'][1]}",
        f"Unique Non-Self Pairs: {payload['unique_non_self_pairs']}",
        "",
        "Overall Non-Self Pairwise Statistics:",
        f"  min={o['min']}, max={o['max']}, mean={o['mean']}, median={o['median']}, std={o['std']}",
        f"  percentiles={o['percentiles']}",
        "",
        "Alignment-Type Breakdown (Non-Self Pairs):",
    ]
    for grp_name, st in g.items():
        lines.append(
            f"  - {grp_name} (n={st['pair_count']}): "
            f"min={st['min']}, max={st['max']}, mean={st['mean']}, median={st['median']}, std={st['std']}"
        )
    lines.extend(["", "Top 5 Most Similar Pairs:"])
    for p in payload["most_similar_pairs"][:5]:
        lines.append(
            f"  - {p['similarity']:.4f} | {p['file_a']} ({p['alignment_a']}) <-> {p['file_b']} ({p['alignment_b']})"
        )
    lines.extend(["", "Top 5 Least Similar Pairs:"])
    for p in payload["least_similar_pairs"][:5]:
        lines.append(
            f"  - {p['similarity']:.4f} | {p['file_a']} ({p['alignment_a']}) <-> {p['file_b']} ({p['alignment_b']})"
        )
    lines.extend(["", "Dataset Limitations:"])
    lines.extend(f"  - {lim}" for lim in payload["dataset_limitations"])
    return "\n".join(lines) + "\n"
