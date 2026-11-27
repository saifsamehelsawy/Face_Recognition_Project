"""Phase 8E Enrollment-Probe 1:1 Face Verification Simulation."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation.metrics import compute_verification_metrics
from src.evaluation.phase8c_verification import _load_v2_embeddings
from src.recognition.face_matcher import cosine_similarity


def build_normalized_template(enroll_embeddings: np.ndarray) -> np.ndarray:
    """Compute an L2-normalized mean embedding template from enrollment vectors."""
    if enroll_embeddings.ndim != 2 or enroll_embeddings.shape[0] == 0:
        raise ValueError("Enrollment embeddings must be a non-empty 2-D array.")
    mean_vec = np.mean(enroll_embeddings.astype(np.float64), axis=0)
    norm = float(np.linalg.norm(mean_vec))
    if norm < 1e-12 or not np.all(np.isfinite(mean_vec)):
        raise ValueError("Enrollment template has zero norm or non-finite values.")
    return (mean_vec / norm).astype(np.float32)


def _run_single_split(
    records: list[dict[str, Any]],
    matrix: np.ndarray,
    seed: int,
    thresholds: dict[str, float],
    cohort_name: str,
) -> dict[str, Any]:
    """Execute one deterministic 50/50 enrollment-probe split and 1:1 verification."""
    rng = np.random.default_rng(seed)
    by_id: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_id[rec["anonymous_identity_id"]].append(idx)

    enroll_indices: dict[str, list[int]] = {}
    probe_indices: dict[str, list[int]] = {}
    templates: dict[str, np.ndarray] = {}

    for id_name, idxs in sorted(by_id.items()):
        perm = rng.permutation(idxs).tolist()
        n_enroll = max(1, len(perm) // 2)
        e_idx = perm[:n_enroll]
        p_idx = perm[n_enroll:]
        if set(e_idx) & set(p_idx):
            raise RuntimeError(f"Split leakage detected for {id_name}.")
        enroll_indices[id_name] = e_idx
        probe_indices[id_name] = p_idx
        templates[id_name] = build_normalized_template(matrix[e_idx])

    probe_rows: list[dict[str, Any]] = []
    y_true: list[int] = []
    scores: list[float] = []

    for true_id, p_idxs in sorted(probe_indices.items()):
        for idx in p_idxs:
            rec = records[idx]
            probe_vec = matrix[idx]
            for claimed_id, tmpl in sorted(templates.items()):
                sim = cosine_similarity(probe_vec, tmpl)
                is_genuine = true_id == claimed_id
                y_true.append(1 if is_genuine else 0)
                scores.append(sim)
                probe_rows.append(
                    {
                        "cohort": cohort_name,
                        "seed": seed,
                        "probe_filename": rec["original_filename"],
                        "probe_alignment": rec["alignment_type"],
                        "true_identity": true_id,
                        "claimed_identity": claimed_id,
                        "comparison_type": "genuine" if is_genuine else "impostor",
                        "cosine_similarity": round(sim, 4),
                    }
                )

    y_arr = np.asarray(y_true, dtype=np.int32)
    s_arr = np.asarray(scores, dtype=np.float64)
    gen_scores = s_arr[y_arr == 1]
    imp_scores = s_arr[y_arr == 0]

    thresh_metrics: dict[str, dict[str, Any]] = {}
    per_id_metrics: dict[str, dict[str, Any]] = {}

    for th_name, th_val in thresholds.items():
        m = compute_verification_metrics(y_arr, s_arr, th_val)
        m["gar"] = m["tar"]
        m["irr"] = round(1.0 - m["far"], 6)
        thresh_metrics[th_name] = m

        id_break: dict[str, Any] = {}
        for id_name in sorted(by_id.keys()):
            id_gen = [
                r["cosine_similarity"]
                for r in probe_rows
                if r["true_identity"] == id_name and r["comparison_type"] == "genuine"
            ]
            id_imp = [
                r["cosine_similarity"]
                for r in probe_rows
                if r["claimed_identity"] == id_name and r["comparison_type"] == "impostor"
            ]
            ta = sum(1 for s in id_gen if s >= th_val)
            fa = sum(1 for s in id_imp if s >= th_val)
            id_break[id_name] = {
                "genuine_probes": len(id_gen),
                "impostor_attempts": len(id_imp),
                "gar": round(ta / len(id_gen), 4) if id_gen else None,
                "frr": round(1.0 - (ta / len(id_gen)), 4) if id_gen else None,
                "far": round(fa / len(id_imp), 4) if id_imp else None,
                "irr": round(1.0 - (fa / len(id_imp)), 4) if id_imp else None,
                "genuine_mean": round(float(np.mean(id_gen)), 4),
                "impostor_mean": round(float(np.mean(id_imp)), 4),
            }
        per_id_metrics[th_name] = id_break

    return {
        "cohort": cohort_name,
        "seed": seed,
        "enroll_counts": {k: len(v) for k, v in enroll_indices.items()},
        "probe_counts": {k: len(v) for k, v in probe_indices.items()},
        "genuine_attempts": int(len(gen_scores)),
        "impostor_attempts": int(len(imp_scores)),
        "genuine_mean": round(float(np.mean(gen_scores)), 4),
        "genuine_min": round(float(np.min(gen_scores)), 4),
        "impostor_mean": round(float(np.mean(imp_scores)), 4),
        "impostor_max": round(float(np.max(imp_scores)), 4),
        "threshold_metrics": thresh_metrics,
        "per_identity_metrics": per_id_metrics,
        "probe_rows": probe_rows,
    }


def _aggregate_repeated_splits(
    split_results: list[dict[str, Any]],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Compute mean, std, min, and max of FAR/FRR/GAR/IRR across repeated splits."""
    agg: dict[str, Any] = {}
    for th_name in thresholds:
        fars = [r["threshold_metrics"][th_name]["far"] for r in split_results]
        frrs = [r["threshold_metrics"][th_name]["frr"] for r in split_results]
        gars = [r["threshold_metrics"][th_name]["gar"] for r in split_results]
        irrs = [r["threshold_metrics"][th_name]["irr"] for r in split_results]
        agg[th_name] = {
            "threshold": thresholds[th_name],
            "num_splits": len(split_results),
            "far": _agg_stats(fars),
            "frr": _agg_stats(frrs),
            "gar": _agg_stats(gars),
            "irr": _agg_stats(irrs),
        }
    return agg


def _agg_stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=0)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def run_phase8e_simulation(
    v2_index_json: str | Path = "data/processed/embeddings/multi_identity_embeddings_index_v2.json",
    target_npz: str | Path = "data/processed/embeddings/target_identity_embeddings.npz",
    other_npz: str | Path = "data/processed/embeddings/other_identities_embeddings.npz",
    phase8b_npz: str | Path = "data/processed/embeddings/phase8b_new_embeddings.npz",
    phase8c_report_json: str | Path = "results/metrics/phase8c_verification_report.json",
    report_json: str | Path = "results/metrics/phase8e_enrollment_probe_report.json",
    summary_txt: str | Path = "results/logs/phase8e_enrollment_probe_summary.txt",
    probe_results_csv: str | Path = "results/metrics/phase8e_probe_results.csv",
    split_metrics_csv: str | Path = "results/metrics/phase8e_split_metrics.csv",
    figures_dir: str | Path = "results/figures",
    seeds: tuple[int, ...] = tuple(range(42, 52)),
) -> dict[str, Any]:
    """Run primary and repeated-split enrollment-probe simulations for All-Valid and Strict cohorts."""
    records, matrix = _load_v2_embeddings(v2_index_json, target_npz, other_npz, phase8b_npz)
    p8c = json.loads(Path(phase8c_report_json).read_text(encoding="utf-8"))
    thresholds = {
        "ref_all_valid_eer": float(p8c["all_valid_cohort"]["eer_threshold"]),
        "ref_strict_5pt_eer": float(p8c["strict_aligned_cohort"]["eer_threshold"]),
    }

    strict_idx = [i for i, r in enumerate(records) if r.get("alignment_type") == "aligned_5pt"]
    strict_records = [records[i] for i in strict_idx]
    strict_matrix = matrix[strict_idx]

    cohorts = [
        ("All Valid (n=83)", records, matrix),
        ("Strict aligned_5pt (n=76)", strict_records, strict_matrix),
    ]

    primary_results: dict[str, Any] = {}
    repeated_agg: dict[str, Any] = {}
    all_probe_rows: list[dict[str, Any]] = []
    split_metric_rows: list[dict[str, Any]] = []

    for cohort_name, c_recs, c_mat in cohorts:
        splits = [
            _run_single_split(c_recs, c_mat, seed=s, thresholds=thresholds, cohort_name=cohort_name)
            for s in seeds
        ]
        primary = splits[0]
        all_probe_rows.extend(primary["probe_rows"])
        primary_pub = {k: v for k, v in primary.items() if k != "probe_rows"}
        primary_results[cohort_name] = primary_pub
        repeated_agg[cohort_name] = _aggregate_repeated_splits(splits, thresholds)

        for sp in splits:
            for th_name, tm in sp["threshold_metrics"].items():
                split_metric_rows.append(
                    {
                        "cohort": cohort_name,
                        "seed": sp["seed"],
                        "threshold_name": th_name,
                        "threshold": tm["threshold"],
                        "genuine_attempts": sp["genuine_attempts"],
                        "impostor_attempts": sp["impostor_attempts"],
                        "far": tm["far"],
                        "frr": tm["frr"],
                        "gar": tm["gar"],
                        "irr": tm["irr"],
                    }
                )

    _write_csv(probe_results_csv, list(all_probe_rows[0].keys()), all_probe_rows)
    _write_csv(split_metrics_csv, list(split_metric_rows[0].keys()), split_metric_rows)

    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    f_scores = fig_dir / "phase8e_probe_score_distributions.png"
    _plot_probe_scores(all_probe_rows, thresholds, f_scores)

    payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": {
            "split_strategy": "Per-identity 50/50 deterministic random split (no image overlap between enrollment and probe).",
            "template_method": "Mean of enrollment embeddings per identity followed by L2 normalization.",
            "verification_mode": "1:1 claimed-identity verification (distinct from 1:N identification).",
            "threshold_convention": "similarity >= threshold => ACCEPT; similarity < threshold => REJECT",
            "primary_seed": seeds[0],
            "repeated_seeds": list(seeds),
            "reference_thresholds": thresholds,
        },
        "primary_split_results": primary_results,
        "repeated_splits_summary": repeated_agg,
        "scientific_limitations": [
            "Only 3 identities available; repeated image splits do not represent unseen identities or external sessions.",
            "Does not establish production accuracy, universal thresholds, or age-invariant recognition.",
        ],
        "figures": {"probe_score_distributions": f_scores.as_posix()},
    }

    Path(report_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    Path(summary_txt).write_text(_format_summary(payload), encoding="utf-8")
    return payload


def _write_csv(path: str | Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_probe_scores(
    probe_rows: list[dict[str, Any]],
    thresholds: dict[str, float],
    out: Path,
) -> None:
    cohorts = ["All Valid (n=83)", "Strict aligned_5pt (n=76)"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, c_name in zip(axes, cohorts):
        gen = [r["cosine_similarity"] for r in probe_rows if r["cohort"] == c_name and r["comparison_type"] == "genuine"]
        imp = [r["cosine_similarity"] for r in probe_rows if r["cohort"] == c_name and r["comparison_type"] == "impostor"]
        ax.hist(imp, bins=15, alpha=0.65, color="#E45756", label=f"Impostor (n={len(imp)})")
        ax.hist(gen, bins=15, alpha=0.65, color="#4C78A8", label=f"Genuine (n={len(gen)})")
        ax.axvline(thresholds["ref_strict_5pt_eer"], color="black", linestyle="--", linewidth=1.2, label=f"Ref 5pt ({thresholds['ref_strict_5pt_eer']:.3f})")
        ax.set_title(f"Primary Split (seed=42): {c_name}")
        ax.set_xlabel("Probe-to-Template Cosine Similarity")
        ax.legend()
    axes[0].set_ylabel("Probe Attempt Count")
    plt.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def _format_summary(p: dict[str, Any]) -> str:
    lines = [
        "=== Phase 8E: Enrollment-Probe 1:1 Verification Simulation ===",
        f"Generated At: {p['generated_at']}",
        f"Protocol: {p['protocol']['split_strategy']}",
        f"Template: {p['protocol']['template_method']}",
        "",
    ]
    for c_name, res in p["primary_split_results"].items():
        lines.append(f"Primary Split (seed={res['seed']}) — {c_name}:")
        lines.append(f"  Enroll: {res['enroll_counts']} | Probe: {res['probe_counts']}")
        for th_name, tm in res["threshold_metrics"].items():
            lines.append(
                f"  @ {th_name} ({tm['threshold']:.4f}): FAR={tm['far']:.4f}, FRR={tm['frr']:.4f}, GAR={tm['gar']:.4f}, IRR={tm['irr']:.4f}"
            )
        rep_agg = p["repeated_splits_summary"][c_name]
        lines.append(f"  Repeated Splits (10 seeds):")
        for th_name, agg in rep_agg.items():
            lines.append(
                f"    @ {th_name}: FAR={agg['far']['mean']}±{agg['far']['std']} [{agg['far']['min']},{agg['far']['max']}], "
                f"FRR={agg['frr']['mean']}±{agg['frr']['std']} [{agg['frr']['min']},{agg['frr']['max']}]"
            )
    return "\n".join(lines) + "\n"
