"""Phase 8C updated multi-identity verification analysis on v2 embedding index."""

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

from src.evaluation.phase7e_recovery import _evaluate_cohort


def _load_v2_embeddings(
    v2_index_json: str | Path,
    target_npz: str | Path,
    other_npz: str | Path,
    phase8b_npz: str | Path,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Load valid extracted embeddings referenced in ``multi_identity_embeddings_index_v2.json``."""
    v2_data = json.loads(Path(v2_index_json).read_text(encoding="utf-8"))
    extracted = [r for r in v2_data["records"] if r.get("processing_status") == "extracted"]

    t_emb = np.asarray(np.load(target_npz)["embeddings"], dtype=np.float32)
    o_emb = np.asarray(np.load(other_npz)["embeddings"], dtype=np.float32)
    p8_emb = np.asarray(np.load(phase8b_npz)["embeddings"], dtype=np.float32)

    vectors: list[np.ndarray] = []
    for rec in extracted:
        emb_file = rec["embedding_file"]
        emb_idx = int(rec["embedding_index"])
        if "target_identity_embeddings" in emb_file:
            vectors.append(t_emb[emb_idx])
        elif "other_identities_embeddings" in emb_file:
            vectors.append(o_emb[emb_idx])
        elif "phase8b_new_embeddings" in emb_file:
            vectors.append(p8_emb[emb_idx])
        else:
            raise ValueError(f"Unknown embedding file reference in v2 index: {emb_file}")

    matrix = np.vstack(vectors).astype(np.float32)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Loaded v2 embeddings contain non-finite values.")
    return extracted, matrix


def run_phase8c_verification(
    v2_index_json: str | Path = "data/processed/embeddings/multi_identity_embeddings_index_v2.json",
    target_npz: str | Path = "data/processed/embeddings/target_identity_embeddings.npz",
    other_npz: str | Path = "data/processed/embeddings/other_identities_embeddings.npz",
    phase8b_npz: str | Path = "data/processed/embeddings/phase8b_new_embeddings.npz",
    phase7e_report_json: str | Path = "results/metrics/phase7e_verification_report.json",
    report_json: str | Path = "results/metrics/phase8c_verification_report.json",
    summary_txt: str | Path = "results/logs/phase8c_verification_summary.txt",
    cohort_csv: str | Path = "results/metrics/phase8c_cohort_comparison.csv",
    figures_dir: str | Path = "results/figures",
) -> dict[str, Any]:
    """Evaluate all-valid and strict aligned_5pt cohorts on v2 index and compare to Phase 7C/7E."""
    records, matrix = _load_v2_embeddings(v2_index_json, target_npz, other_npz, phase8b_npz)

    all_cohort = _evaluate_cohort(records, matrix, "Phase 8C: All Valid Embeddings (v2)")
    strict_indices = [i for i, r in enumerate(records) if r.get("alignment_type") == "aligned_5pt"]
    strict_records = [records[i] for i in strict_indices]
    strict_matrix = matrix[strict_indices]
    strict_cohort = _evaluate_cohort(
        strict_records, strict_matrix, "Phase 8C: Strict aligned_5pt Cohort (v2)"
    )

    # Load Phase 7C/7E baseline and strict cohorts for comparison (read-only)
    p7e = json.loads(Path(phase7e_report_json).read_text(encoding="utf-8"))
    p7c_baseline = p7e["cohort_a_baseline"]
    p7e_strict = p7e["cohort_b_strict_aligned"]

    # Save comparison CSV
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
        for c in (p7c_baseline, p7e_strict, all_cohort, strict_cohort):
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

    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    f_roc = fig_dir / "phase8c_roc_comparison.png"
    f_err = fig_dir / "phase8c_far_frr_curves.png"
    _plot_roc(all_cohort, strict_cohort, f_roc)
    _plot_far_frr(all_cohort, strict_cohort, f_err)

    all_pub = {k: v for k, v in all_cohort.items() if k != "_roc"}
    strict_pub = {k: v for k, v in strict_cohort.items() if k != "_roc"}

    payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_index": Path(v2_index_json).as_posix(),
        "threshold_convention": "similarity >= threshold => ACCEPT; similarity < threshold => REJECT",
        "all_valid_cohort": all_pub,
        "strict_aligned_cohort": strict_pub,
        "prior_comparison": {
            "phase7c_baseline": p7c_baseline,
            "phase7e_strict": p7e_strict,
            "population_change_note": (
                "Phase 8C expands the dataset from 52 to 83 valid embeddings (+21 target_001, "
                "+5 person_002, +5 person_003), increasing genuine pairs from 881 to 2,043 and "
                "impostor pairs from 445 to 1,360. Metrics are not from an identical population."
            ),
        },
        "scientific_limitations": [
            "Only 3 identities (target_001, person_002, person_003); pairwise scores are non-independent.",
            "Does not establish production-level accuracy, general open-set performance, or age-invariant recognition.",
            "Must not be used to select a final universal production threshold.",
        ],
        "figures": {
            "roc_comparison": f_roc.as_posix(),
            "far_frr_curves": f_err.as_posix(),
        },
    }

    j_file = Path(report_json)
    j_file.parent.mkdir(parents=True, exist_ok=True)
    j_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    s_file = Path(summary_txt)
    s_file.parent.mkdir(parents=True, exist_ok=True)
    s_file.write_text(_format_summary(payload), encoding="utf-8")
    return payload


def _plot_roc(c_all: dict[str, Any], c_strict: dict[str, Any], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(c_all["_roc"][0], c_all["_roc"][1], color="#E45756", linewidth=2, label=f"All Valid (n=83, AUC={c_all['roc_auc']:.4f})")
    ax.plot(c_strict["_roc"][0], c_strict["_roc"][1], color="#4C78A8", linewidth=2, label=f"Strict 5pt (n=76, AUC={c_strict['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_title("Phase 8C ROC Curve Comparison (v2 Index)")
    ax.set_xlabel("False Accept Rate (FAR)")
    ax.set_ylabel("True Accept Rate (1 - FRR)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def _plot_far_frr(c_all: dict[str, Any], c_strict: dict[str, Any], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, c, title in [
        (axes[0], c_all, f"All Valid (n=83, EER={c_all['eer']:.3f})"),
        (axes[1], c_strict, f"Strict 5pt (n=76, EER={c_strict['eer']:.3f})"),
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


def _format_summary(p: dict[str, Any]) -> str:
    ca = p["all_valid_cohort"]
    cs = p["strict_aligned_cohort"]
    lines = [
        "=== Phase 8C: Updated Multi-Identity Verification Summary (v2 Index) ===",
        f"Generated At: {p['generated_at']}",
        f"Threshold Convention: {p['threshold_convention']}",
        "",
        f"1) All Valid Cohort (n={ca['embedding_count']}, {ca['identity_counts']}):",
        f"   Unique Pairs={ca['total_unique_pairs']} | Genuine={ca['genuine_pair_count']} {ca['genuine_by_identity']} | Impostor={ca['impostor_pair_count']} {ca['impostor_by_pair']}",
        f"   Genuine Mean={ca['genuine_stats']['mean']} (std={ca['genuine_stats']['std']}) | Impostor Mean={ca['impostor_stats']['mean']} (std={ca['impostor_stats']['std']})",
        f"   Overlap={ca['overlap_interval']} | EER={ca['eer']} @ {ca['eer_threshold']} | ROC-AUC={ca['roc_auc']}",
        "",
        f"2) Strict aligned_5pt Cohort (n={cs['embedding_count']}, {cs['identity_counts']}):",
        f"   Unique Pairs={cs['total_unique_pairs']} | Genuine={cs['genuine_pair_count']} {cs['genuine_by_identity']} | Impostor={cs['impostor_pair_count']} {cs['impostor_by_pair']}",
        f"   Genuine Mean={cs['genuine_stats']['mean']} (std={cs['genuine_stats']['std']}) | Impostor Mean={cs['impostor_stats']['mean']} (std={cs['impostor_stats']['std']})",
        f"   Overlap={cs['overlap_interval']} | EER={cs['eer']} @ {cs['eer_threshold']} | ROC-AUC={cs['roc_auc']}",
    ]
    return "\n".join(lines) + "\n"
