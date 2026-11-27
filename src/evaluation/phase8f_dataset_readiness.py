"""Phase 8F Dataset Readiness Audit and Independent Evaluation Planning (read-only)."""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


def run_phase8f_readiness_audit(
    v2_index_json: str | Path = "data/processed/embeddings/multi_identity_embeddings_index_v2.json",
    dataset_csv: str | Path = "data/metadata/dataset.csv",
    manual_template_csv: str | Path = "data/processed/metadata/manual_review_template.csv",
    phase8e_report_json: str | Path = "results/metrics/phase8e_enrollment_probe_report.json",
    report_json: str | Path = "results/metrics/phase8f_dataset_readiness_report.json",
    summary_txt: str | Path = "results/logs/phase8f_dataset_readiness_summary.txt",
    readiness_csv: str | Path = "results/metrics/phase8f_readiness_matrix.csv",
    collection_plan_csv: str | Path = "results/metrics/phase8f_data_collection_plan.csv",
) -> dict[str, Any]:
    """Audit dataset diversity, session metadata availability, and readiness for evaluation."""
    v2_data = json.loads(Path(v2_index_json).read_text(encoding="utf-8"))
    records = v2_data["records"]
    valid_records = [r for r in records if r.get("processing_status") == "extracted"]

    id_total_counts = Counter(r["anonymous_identity_id"] for r in records)
    id_valid_counts = Counter(r["anonymous_identity_id"] for r in valid_records)
    align_counts = Counter(r.get("alignment_type", "unknown") for r in records)

    # Check metadata availability for session, pose, lighting, distance, quality
    with Path(dataset_csv).open("r", newline="", encoding="utf-8") as handle:
        ds_rows = list(csv.DictReader(handle))

    with Path(manual_template_csv).open("r", newline="", encoding="utf-8") as handle:
        man_rows = list(csv.DictReader(handle))

    has_session_col = any("session" in k.lower() for k in ds_rows[0].keys()) if ds_rows else False
    populated_pose = sum(1 for r in man_rows if r.get("pose_category", "").strip())
    populated_lighting = sum(1 for r in man_rows if r.get("lighting_category", "").strip())
    populated_quality = sum(1 for r in man_rows if r.get("image_quality", "").strip())
    populated_age = sum(1 for r in ds_rows if r.get("age_group", "unknown") != "unknown")

    session_audit = {
        "session_metadata_available": False,
        "session_column_present_in_dataset_csv": has_session_col,
        "populated_pose_labels": populated_pose,
        "populated_lighting_labels": populated_lighting,
        "populated_quality_labels": populated_quality,
        "populated_age_group_labels": populated_age,
        "camera_distance_metadata": "unavailable",
        "session_independence_status": (
            "Unavailable: reliable capture-session IDs and lighting/pose/distance metadata are not "
            "recorded in dataset.csv or manual_review_template.csv; session independence cannot be verified."
        ),
    }

    p8e = json.loads(Path(phase8e_report_json).read_text(encoding="utf-8"))
    strict_res = p8e["primary_split_results"]["Strict aligned_5pt (n=76)"]

    readiness_matrix = [
        {
            "objective": "Exploratory face verification",
            "status": "Sufficient for exploratory analysis",
            "evidence": (
                f"3 identities ({dict(sorted(id_valid_counts.items()))}), 83 valid 512-D embeddings, "
                f"and 3,403 non-self pairs (2,043 genuine / 1,360 impostor) support exploratory analysis."
            ),
        },
        {
            "objective": "Threshold calibration",
            "status": "Insufficient",
            "evidence": (
                "Only 2 impostor identities (10 images each) are available; insufficient identity "
                "diversity for a dedicated calibration split separate from held-out evaluation."
            ),
        },
        {
            "objective": "Independent-session evaluation",
            "status": "Insufficient",
            "evidence": (
                "Capture-session IDs are unavailable; Phase 8E image-level splits may share images "
                "from the same capture session or burst."
            ),
        },
        {
            "objective": "Unseen-identity evaluation",
            "status": "Insufficient",
            "evidence": (
                "Only 3 identities total; splitting identities into separate calibration vs. unseen-test "
                "impostor sets leaves too few identities to measure generalization."
            ),
        },
        {
            "objective": "Appearance and age-variation research",
            "status": "Partially sufficient",
            "evidence": (
                "target_001 (63 valid embeddings) exhibits real pose/lighting/fallback variation, "
                f"with Strict aligned_5pt GAR={strict_res['threshold_metrics']['ref_strict_5pt_eer']['gar']}, "
                "but only 2 confirmed childhood images exist (1 valid embedding, 1 excluded no_face) and "
                "age/pose/lighting labels are mostly unpopulated."
            ),
        },
        {
            "objective": "Production-oriented evaluation",
            "status": "Insufficient",
            "evidence": (
                "Requires multi-session data, many diverse unseen identities, independent calibration vs. "
                "test splits, and standardized capture-condition metadata."
            ),
        },
    ]

    collection_plan = [
        {
            "dimension": "Additional impostor identities",
            "practical_project_goal": "15-30+ distinct anonymous identities (person_004+)",
            "rationale": "Enables disjoint identity-level splits between calibration and held-out test impostors.",
            "metadata_to_record": "anonymous_identity_id, consent_documented",
        },
        {
            "dimension": "Capture sessions per identity",
            "practical_project_goal": "2-4+ separate sessions per identity on different days",
            "rationale": "Prevents same-session background/lighting leakage between enrollment and probe.",
            "metadata_to_record": "capture_session_id, capture_date_bucket",
        },
        {
            "dimension": "Lighting conditions",
            "practical_project_goal": "Indoor ambient, natural daylight, side/back-lit examples per identity",
            "rationale": "Supports stratified illumination robustness evaluation.",
            "metadata_to_record": "lighting_category",
        },
        {
            "dimension": "Pose and camera distance",
            "practical_project_goal": "Frontal, mild yaw/pitch (+/-15-30 deg), varied framing (avoiding tight face crops)",
            "rationale": "Reduces OOB alignment failures (7 fallback_bbox_crop cases in target_001) and measures pose sensitivity.",
            "metadata_to_record": "pose_category, camera_distance_category",
        },
        {
            "dimension": "Natural appearance variation",
            "practical_project_goal": "Glasses vs. no-glasses, hairstyle, facial hair, neutral vs. smiling",
            "rationale": "Tests non-age appearance confounders systematically.",
            "metadata_to_record": "glasses_or_appearance_variation, expression_category",
        },
        {
            "dimension": "Target longitudinal / age periods",
            "practical_project_goal": "Additional verified photos from childhood/teenage/adult periods if obtainable",
            "rationale": "Moves beyond a 1-valid-image childhood case study toward balanced cross-age evaluation.",
            "metadata_to_record": "manual_age_group, approximate_age_or_year, consent_documented",
        },
    ]

    _write_csv(readiness_csv, ["objective", "status", "evidence"], readiness_matrix)
    _write_csv(
        collection_plan_csv,
        ["dimension", "practical_project_goal", "rationale", "metadata_to_record"],
        collection_plan,
    )

    payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "current_dataset_summary": {
            "total_identities": len(id_total_counts),
            "total_indexed_records": len(records),
            "total_valid_embeddings": len(valid_records),
            "records_per_identity": dict(sorted(id_total_counts.items())),
            "valid_embeddings_per_identity": dict(sorted(id_valid_counts.items())),
            "alignment_status_distribution": dict(sorted(align_counts.items())),
        },
        "session_and_diversity_audit": session_audit,
        "readiness_matrix": readiness_matrix,
        "data_collection_plan": collection_plan,
        "data_governance_recommendations": [
            "Assign immutable stable image_id (e.g., img_0001) and capture_session_id values.",
            "Record standardized capture-condition metadata without inferring personal attributes.",
            "Version datasets and split manifests (e.g., v2_manifest.json) with fixed random seeds.",
            "Keep raw images strictly read-only and isolate failed detections / fallback crops in benchmark cohorts.",
            "Document informed consent and non-commercial academic research scope for all identities.",
        ],
    }

    j_file = Path(report_json)
    j_file.parent.mkdir(parents=True, exist_ok=True)
    j_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    s_file = Path(summary_txt)
    s_file.parent.mkdir(parents=True, exist_ok=True)
    s_file.write_text(_format_summary(payload), encoding="utf-8")
    return payload


def _write_csv(path: str | Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _format_summary(p: dict[str, Any]) -> str:
    ds = p["current_dataset_summary"]
    sa = p["session_and_diversity_audit"]
    lines = [
        "=== Phase 8F: Dataset Readiness & Independent Evaluation Planning ===",
        f"Generated At: {p['generated_at']}",
        f"Identities: {ds['total_identities']} | Indexed Records: {ds['total_indexed_records']} | Valid Embeddings: {ds['total_valid_embeddings']}",
        f"Valid Embeddings per Identity: {ds['valid_embeddings_per_identity']}",
        f"Alignment Distribution: {ds['alignment_status_distribution']}",
        "",
        "Session & Diversity Audit:",
        f"  {sa['session_independence_status']}",
        "",
        "Readiness Matrix:",
    ]
    for row in p["readiness_matrix"]:
        lines.append(f"  - {row['objective']}: {row['status']} | {row['evidence']}")
    return "\n".join(lines) + "\n"
