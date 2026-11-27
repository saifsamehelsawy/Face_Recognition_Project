# Phase 8F Independent Evaluation Protocol (Future Dataset v3+)

## 1. Purpose
This protocol defines how future versions of the **Age-Robust Face Recognition System** dataset must be partitioned to support unbiased threshold calibration, session-independent verification, and unseen-identity evaluation.

---

## 2. Role Separation Across Subsets

| Subset | Purpose | Leakage Rule |
| :--- | :--- | :--- |
| **Enrollment** | Build per-identity L2-normalized mean templates. | Must not share capture sessions or near-duplicate images with Probe, Calibration, or Final Evaluation. |
| **Probe** | Evaluate 1:1 claimed-identity verification against Enrollment templates. | Disjoint capture sessions from Enrollment; evaluated per-identity and stratified by alignment/appearance. |
| **Development / Calibration** | Sweep candidate cosine similarity thresholds, compare alignment rules, and tune system settings. | Uses a dedicated subset of identities/sessions; **never** uses Final Evaluation data. |
| **Final Evaluation (Held-Out)** | Measure final FAR, FRR, GAR, IRR, and ROC-AUC at the locked threshold. | Strictly held out until all parameters and thresholds are frozen; evaluated **once**. |

---

## 3. Session-Level vs. Image-Level Splitting
- **Preferred Rule (Session-Level Splitting):** When `capture_session_id` is recorded, all images from a given session must belong exclusively to **one** subset (Enrollment, Probe, Calibration, or Final Evaluation).
- **Current Limitation:** The current v2 dataset (`86` records, `83` valid embeddings across `3` identities) lacks `capture_session_id` metadata, so session independence cannot be verified. Image-level random splits (as used exploratorily in Phase 8E) cannot prevent same-session background/lighting correlation and must not be used for final calibration claims.

---

## 4. Data Governance & Reproducibility
1. **Stable Identifiers:** Assign immutable `image_id`, `anonymous_identity_id`, and `capture_session_id` fields.
2. **Versioned Split Manifests:** Store frozen split assignments in versioned JSON/CSV manifests generated with fixed random seeds.
3. **Raw & Cohort Isolation:** Keep `data/raw/` strictly read-only; evaluate `aligned_5pt` separately from `fallback_bbox_crop` and exclude `no_face` records without fabricating embeddings.
4. **Consent & Privacy:** Process all face images locally and document informed consent and non-commercial academic use for every identity.
