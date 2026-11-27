# Evaluation Protocol (Phase 7A Preparation)

## 1. Multi-Identity Dataset Structure
To evaluate face verification and open-set unknown-identity rejection, images must be organized using anonymous identity IDs (never real names):

- `data/raw/target_identity/` → `target_001` (44 existing images; 42 valid embeddings)
- `data/raw/other_identities/person_002/` → `person_002` (negative/impostor identity)
- `data/raw/other_identities/person_003/` → `person_003` (negative/impostor identity)
- *(Additional identities follow `person_004`, `person_005`, ...)*

## 2. Comparison Definitions
- **Genuine Comparisons (Positive Pairs):** Pairs of valid embeddings `(e_i, e_j)` with `i < j` belonging to the **same** anonymous identity ID (excluding self-comparisons `i == j`).
- **Impostor Comparisons (Negative Pairs):** Pairs of valid embeddings `(e_i, e_j)` belonging to **different** anonymous identity IDs (`identity_i != identity_j`).

## 3. Data Leakage Prevention
- **No Near-Duplicate Leakage:** Exact duplicates (SHA-256) and near-duplicates (dHash Hamming distance `<= 4`) must never span across calibration/validation and final test splits.
- **Session / Identity Separation:** Split by capture session or identity rather than random image-level splitting so near-identical burst photos do not inflate verification scores.
- **Threshold Calibration Separation:** Candidate cosine similarity thresholds must be swept on a calibration/validation set and evaluated once on a held-out test set.

## 4. Current Dataset Limitations & Readiness
- Only **1** identity (`target_001`) is currently present; `data/raw/other_identities/` is empty.
- Therefore, **Phase 7B (threshold calibration, FAR, FRR, EER, ROC-AUC) cannot be executed yet**.
- Once at least 2+ identities (ideally 5–10+ diverse negative identities) are added to `data/raw/other_identities/` and processed through Phases 3–4, `validate_evaluation_dataset()` will verify readiness for Phase 7B.
