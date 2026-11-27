"""Phase 7C exploratory genuine vs. impostor verification analysis."""

from __future__ import annotations

import json
from collections import defaultdict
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
    sweep_thresholds,
)
from src.recognition.face_matcher import compute_similarity_matrix
from src.recognition.similarity_analysis import summarize_scores


def _stats_dict(scores: np.ndarray) -> dict[str, Any]:
    st = summarize_scores(scores)
    return {
        "count": st.pair_count,
        "min": st.min,
        "max": st.max,
        "mean": st.mean,
        "median": st.median,
        "std": st.std,
        "percentiles": st.percentiles,
    }


def _load_multi_identity_embeddings(
    multi_index_json: str | Path,
    target_npz: str | Path,
    other_npz: str | Path,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Load and verify 1-to-1 embedding alignment across target and other NPZ files."""
    idx_data = json.loads(Path(multi_index_json).read_text(encoding="utf-8"))
    extracted = [r for r in idx_data["records"] if r.get("processing_status") == "extracted"]

    t_data = np.load(target_npz)
    o_data = np.load(other_npz)
    t_emb = np.asarray(t_data["embeddings"], dtype=np.float32)
    o_emb = np.asarray(o_data["embeddings"], dtype=np.float32)

    vectors: list[np.ndarray] = []
    for rec in extracted:
        emb_file = rec["embedding_file"]
        emb_idx = int(rec["embedding_index"])
        if "target_identity_embeddings" in emb_file:
            vec = t_emb[emb_idx]
        elif "other_identities_embeddings" in emb_file:
            vec = o_emb[emb_idx]
        else:
            raise ValueError(f"Unknown embedding file reference: {emb_file}")
        vectors.append(vec)

    matrix = np.vstack(vectors).astype(np.float32)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Loaded multi-identity embeddings contain non-finite values.")
    return extracted, matrix


def run_phase7c_verification(
    multi_index_json: str | Path = "data/processed/embeddings/multi_identity_embeddings_index.json",
    target_npz: str | Path = "data/processed/embeddings/target_identity_embeddings.npz",
    other_npz: str | Path = "data/processed/embeddings/other_identities_embeddings.npz",
    report_json: str | Path = "results/metrics/phase7c_verification_report.json",
    summary_txt: str | Path = "results/logs/phase7c_verification_summary.txt",
    figures_dir: str | Path = "results/figures",
) -> dict[str, Any]:
    """Run genuine vs. impostor verification analysis on all valid multi-identity embeddings."""
    records, embeddings = _load_multi_identity_embeddings(multi_index_json, target_npz, other_npz)
    n = len(records)
    sim_matrix = compute_similarity_matrix(embeddings)

    ids = [r["anonymous_identity_id"] for r in records]
    aligns = [r["alignment_type"] for r in records]

    y_true: list[int] = []
    scores: list[float] = []
    pair_records: list[dict[str, Any]] = []

    genuine_by_id: dict[str, list[float]] = defaultdict(list)
    impostor_by_pair: dict[str, list[float]] = defaultdict(list)

    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_matrix[i, j])
            is_genuine = ids[i] == ids[j]
            y_true.append(1 if is_genuine else 0)
            scores.append(score)

            if is_genuine:
                genuine_by_id[ids[i]].append(score)
            else:
                pair_key = " vs ".join(sorted([ids[i], ids[j]]))
                impostor_by_pair[pair_key].append(score)

            pair_records.append(
                {
                    "is_genuine": is_genuine,
                    "id_a": ids[i],
                    "id_b": ids[j],
                    "align_a": aligns[i],
                    "align_b": aligns[j],
                    "similarity": score,
                }
            )

    y_arr = np.asarray(y_true, dtype=np.int32)
    s_arr = np.asarray(scores, dtype=np.float64)
    gen_scores = s_arr[y_arr == 1]
    imp_scores = s_arr[y_arr == 0]

    # Overlap analysis
    imp_max = float(np.max(imp_scores))
    gen_min = float(np.min(gen_scores))
    gen_below_imp_max = int(np.sum(gen_scores <= imp_max))
    imp_above_gen_min = int(np.sum(imp_scores >= gen_min))

    # Exploratory threshold sweep (similarity >= threshold => accept)
    candidate_thresholds = [round(t, 2) for t in np.arange(0.0, 0.96, 0.05)]
    sweep_results = sweep_thresholds(y_arr, s_arr, candidate_thresholds)
    eer_info = compute_eer(y_arr, s_arr)
    fprs, tprs, _, roc_auc = compute_roc_curve(y_arr, s_arr)
    eer_metrics = compute_verification_metrics(y_arr, s_arr, eer_info["eer_threshold"])

    # Supplementary confounder analysis: aligned_5pt-only pairs vs fallback-involved pairs
    gen_5pt = np.array(
        [p["similarity"] for p in pair_records if p["is_genuine"] and p["align_a"] == "aligned_5pt" and p["align_b"] == "aligned_5pt"],
        dtype=np.float64,
    )
    gen_fb = np.array(
        [p["similarity"] for p in pair_records if p["is_genuine"] and (p["align_a"] != "aligned_5pt" or p["align_b"] != "aligned_5pt")],
        dtype=np.float64,
    )
    imp_5pt = np.array(
        [p["similarity"] for p in pair_records if (not p["is_genuine"]) and p["align_a"] == "aligned_5pt" and p["align_b"] == "aligned_5pt"],
        dtype=np.float64,
    )

    y_5pt = np.concatenate([np.ones(len(gen_5pt), dtype=np.int32), np.zeros(len(imp_5pt), dtype=np.int32)])
    s_5pt = np.concatenate([gen_5pt, imp_5pt])
    eer_5pt = compute_eer(y_5pt, s_5pt)
    _, _, _, auc_5pt = compute_roc_curve(y_5pt, s_5pt)

    # Visualizations
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    f_dist = fig_dir / "phase7c_genuine_vs_impostor_dist.png"
    f_far_frr = fig_dir / "phase7c_far_frr_vs_threshold.png"
    f_roc = fig_dir / "phase7c_roc_curve.png"
    f_overlap = fig_dir / "phase7c_similarity_overlap.png"
    f_align = fig_dir / "phase7c_alignment_confounder_comparison.png"

    _plot_distributions(gen_scores, imp_scores, eer_info["eer_threshold"], f_dist)
    _plot_far_frr(sweep_results, eer_info, f_far_frr)
    _plot_roc(fprs, tprs, roc_auc, f_roc)
    _plot_overlap(gen_scores, imp_scores, gen_min, imp_max, f_overlap)
    _plot_alignment_confounder(gen_5pt, gen_fb, imp_5pt, f_align)

    payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "threshold_convention": "similarity >= threshold => ACCEPT (match); similarity < threshold => REJECT",
        "identity_embedding_counts": {
            id_name: sum(1 for x in ids if x == id_name) for id_name in sorted(set(ids))
        },
        "total_valid_embeddings": n,
        "total_unique_pairs": len(pair_records),
        "genuine_pair_counts": {
            "total": int(len(gen_scores)),
            "by_identity": {k: len(v) for k, v in sorted(genuine_by_id.items())},
        },
        "impostor_pair_counts": {
            "total": int(len(imp_scores)),
            "by_identity_pair": {k: len(v) for k, v in sorted(impostor_by_pair.items())},
        },
        "score_distributions": {
            "genuine_all": _stats_dict(gen_scores),
            "impostor_all": _stats_dict(imp_scores),
            "combined_all": _stats_dict(s_arr),
            "genuine_by_identity": {k: _stats_dict(np.array(v)) for k, v in sorted(genuine_by_id.items())},
            "impostor_by_identity_pair": {k: _stats_dict(np.array(v)) for k, v in sorted(impostor_by_pair.items())},
        },
        "overlap_analysis": {
            "genuine_min": round(gen_min, 4),
            "impostor_max": round(imp_max, 4),
            "overlap_interval": [round(gen_min, 4), round(imp_max, 4)] if gen_min <= imp_max else None,
            "genuine_pairs_at_or_below_impostor_max": gen_below_imp_max,
            "impostor_pairs_at_or_above_genuine_min": imp_above_gen_min,
        },
        "exploratory_eer": {
            "method": "Linear interpolation of (FAR, FRR) over sorted unique score thresholds where FAR - FRR crosses zero.",
            "eer": eer_info["eer"],
            "eer_threshold": eer_info["eer_threshold"],
            "metrics_at_eer_threshold": eer_metrics,
            "roc_auc": roc_auc,
        },
        "threshold_sweep": sweep_results,
        "confounder_analysis": {
            "aligned_5pt_only_genuine": _stats_dict(gen_5pt),
            "fallback_involved_genuine": _stats_dict(gen_fb),
            "aligned_5pt_only_impostor": _stats_dict(imp_5pt),
            "aligned_5pt_only_eer": eer_5pt,
            "aligned_5pt_only_roc_auc": auc_5pt,
            "near_duplicate_note": (
                "The previously flagged near-duplicate pair (8.52.11 AM.jpeg vs 8.52.27 AM.jpeg) "
                "is not present in the 52-embedding pool because 8.52.11 AM.jpeg was excluded at Phase 3 (no_face)."
            ),
        },
        "scientific_limitations": [
            "Only 3 identities (1 target + 2 impostors); pairwise scores are non-independent because images/identities are reused across pairs.",
            "An independent calibration/test split without identity or image leakage cannot be constructed with only 2 impostor identities.",
            "Exploratory EER and threshold sweep results must NOT be treated as final calibration or production FAR/FRR guarantees.",
        ],
        "figures": {
            "distributions": f_dist.as_posix(),
            "far_frr": f_far_frr.as_posix(),
            "roc_curve": f_roc.as_posix(),
            "overlap": f_overlap.as_posix(),
            "alignment_confounder": f_align.as_posix(),
        },
    }

    rep_file = Path(report_json)
    rep_file.parent.mkdir(parents=True, exist_ok=True)
    rep_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    txt_file = Path(summary_txt)
    txt_file.parent.mkdir(parents=True, exist_ok=True)
    txt_file.write_text(_format_summary(payload), encoding="utf-8")
    return payload


def _plot_distributions(gen: np.ndarray, imp: np.ndarray, eer_th: float, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.hist(imp, bins=20, density=True, alpha=0.65, color="#E45756", label=f"Impostor (n={len(imp)})")
    ax.hist(gen, bins=20, density=True, alpha=0.65, color="#4C78A8", label=f"Genuine (n={len(gen)})")
    ax.axvline(eer_th, color="black", linestyle="--", linewidth=1.3, label=f"Exploratory EER Thresh ({eer_th:.3f})")
    ax.set_title("Genuine vs. Impostor Cosine Similarity Distributions (Accept if sim >= threshold)")
    ax.set_xlabel("Cosine Similarity Score (not a probability)")
    ax.set_ylabel("Density")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def _plot_far_frr(sweep: list[dict[str, Any]], eer_info: dict[str, float], out: Path) -> None:
    ths = [r["threshold"] for r in sweep]
    fars = [r["far"] for r in sweep]
    frrs = [r["frr"] for r in sweep]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.plot(ths, fars, marker="o", markersize=4, color="#E45756", label="FAR (False Accept Rate)")
    ax.plot(ths, frrs, marker="s", markersize=4, color="#4C78A8", label="FRR (False Reject Rate)")
    ax.scatter([eer_info["eer_threshold"]], [eer_info["eer"]], color="black", zorder=5, label=f"Exploratory EER={eer_info['eer']:.3f} @ {eer_info['eer_threshold']:.3f}")
    ax.set_title("FAR and FRR vs. Cosine Similarity Threshold (sim >= threshold => Accept)")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Error Rate")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def _plot_roc(fprs: np.ndarray, tprs: np.ndarray, auc: float, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot(fprs, tprs, color="#4C78A8", linewidth=2.0, label=f"ROC (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0, label="Random Baseline")
    ax.set_title("Exploratory Verification ROC Curve")
    ax.set_xlabel("False Accept Rate (FAR)")
    ax.set_ylabel("True Accept Rate (1 - FRR)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def _plot_overlap(gen: np.ndarray, imp: np.ndarray, gen_min: float, imp_max: float, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    ax.hist(imp, bins=25, alpha=0.65, color="#E45756", label=f"Impostor (max={imp_max:.3f})")
    ax.hist(gen, bins=25, alpha=0.65, color="#4C78A8", label=f"Genuine (min={gen_min:.3f})")
    if gen_min <= imp_max:
        ax.axvspan(gen_min, imp_max, color="#F58518", alpha=0.22, label=f"Overlap [{gen_min:.3f}, {imp_max:.3f}]")
    ax.set_title("Genuine vs. Impostor Score Overlap (Raw Pair Counts)")
    ax.set_xlabel("Cosine Similarity Score")
    ax.set_ylabel("Pair Count")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def _plot_alignment_confounder(
    gen_5pt: np.ndarray,
    gen_fb: np.ndarray,
    imp_5pt: np.ndarray,
    out: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    labels = [
        f"Genuine: 5pt-only\n(n={len(gen_5pt)})",
        f"Genuine: fallback-involved\n(n={len(gen_fb)})",
        f"Impostor: 5pt-only\n(n={len(imp_5pt)})",
    ]
    ax.boxplot(
        [gen_5pt, gen_fb, imp_5pt],
        tick_labels=labels,
        patch_artist=True,
        boxprops=dict(facecolor="#72B7B2", alpha=0.75),
    )
    ax.set_title("Confounder Check: Alignment Type vs. Genuine/Impostor Cosine Similarity")
    ax.set_ylabel("Cosine Similarity Score")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def _format_summary(p: dict[str, Any]) -> str:
    lines = [
        "=== Phase 7C: Genuine & Impostor Verification Analysis ===",
        f"Generated At: {p['generated_at']}",
        f"Threshold Convention: {p['threshold_convention']}",
        f"Identities & Embeddings: {p['identity_embedding_counts']} (Total={p['total_valid_embeddings']})",
        f"Genuine Pairs: {p['genuine_pair_counts']}",
        f"Impostor Pairs: {p['impostor_pair_counts']}",
        "",
        "Score Distributions:",
        f"  Genuine:  {p['score_distributions']['genuine_all']}",
        f"  Impostor: {p['score_distributions']['impostor_all']}",
        f"Overlap: {p['overlap_analysis']}",
        "",
        f"Exploratory EER: {p['exploratory_eer']['eer']} at threshold={p['exploratory_eer']['eer_threshold']} (ROC-AUC={p['exploratory_eer']['roc_auc']})",
        f"Aligned-5pt-Only Exploratory EER: {p['confounder_analysis']['aligned_5pt_only_eer']} (ROC-AUC={p['confounder_analysis']['aligned_5pt_only_roc_auc']})",
        "",
        "Limitations:",
    ]
    lines.extend(f"  - {lim}" for lim in p["scientific_limitations"])
    return "\n".join(lines) + "\n"
