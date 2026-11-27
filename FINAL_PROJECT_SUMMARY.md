# Final Project Summary — Age-Robust Face Recognition System

## 1. Dataset & Embedding Inventory (v2 Index)
- **Identities:** `3` anonymous identities (`target_001`, `person_002`, `person_003`)
- **Total raw images:** `86` (`target_001`: `66`, `person_002`: `10`, `person_003`: `10`), all readable (`0` exact SHA-256 duplicates; `1` near-duplicate pair `8.52.11` vs `8.52.27` where `8.52.11` is excluded as `no_face`).
- **Total valid 512-D ArcFace embeddings:** `83` (`target_001`: `63`, `person_002`: `10`, `person_003`: `10`)
- **Alignment breakdown across 86 records:** `76` `aligned_5pt`, `7` `fallback_bbox_crop` (all `target_001` tight close-ups), `3` `no_face` (all `target_001`).

---

## 2. Main Verification Metrics (Threshold Convention: `similarity >= threshold` → Accept)

### All-Pairs Analysis (Phases 7C, 7E, 8C)
| Cohort | Embeddings | Genuine Pairs | Impostor Pairs | Genuine Mean | Impostor Mean | EER | EER Threshold | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 7C Baseline | `52` | `881` | `445` | `0.5141` | `0.1168` | `0.2100` | `0.2480` | `0.9120` |
| Phase 7E Strict `aligned_5pt` | `45` | `615` | `375` | `0.6451` | `0.1286` | `0.0187` | `0.3187` | `0.9985` |
| Phase 8C All Valid (v2) | `83` | `2,043` | `1,360` | `0.5780` | `0.1115` | `0.1459` | `0.2620` | `0.9416` |
| Phase 8C Strict `aligned_5pt` (v2) | `76` | `1,630` | `1,220` | `0.6706` | `0.1187` | `0.0123` | `0.3240` | `0.9991` |

- **Alignment-Quality Finding:** Excluding the `7` `fallback_bbox_crop` close-up images reduces exploratory EER from `14.59%` to `1.23%` and increases ROC-AUC from `0.9416` to `0.9991`. Alignment status is confounded with tight close-up framing and pose.

### Childhood Case Study (Phase 6)
- **Index 07 (`8.43.23 AM.jpeg`, `aligned_5pt`):** Mean cosine similarity to the other `41` Phase 4 embeddings was `0.2959` (`0.3425` vs `aligned_5pt`, max `0.4085`; `0.0693` vs `fallback_bbox_crop`), illustrating a clear cross-age similarity drop relative to adult-to-adult `aligned_5pt` pairs (`mean=0.6429`).
- **Index 09 (`8.44.00 AM.jpeg`, `no_face`):** Excluded quantitatively (`no_face` at YuNet threshold `0.6`, 3/4-profile with sunglasses).

### Enrollment–Probe 1:1 Simulation (Phase 8E, 10 Deterministic 50/50 Splits)
- **All Valid (`n=83`):** At `0.3240`, primary split (`seed=42`) `FAR=0.0238`, `FRR=0.0952` (`GAR=0.9048`); across 10 seeds `FAR=0.0560±0.0282`, `FRR=0.0643±0.0283`.
- **Strict `aligned_5pt` (`n=76`):** At `0.3240`, primary split (`seed=42`) `FAR=0.0263`, `FRR=0.0000` (`GAR=1.0000`); across 10 seeds `FAR=0.0526±0.0282`, `FRR=0.0000±0.0000`.

---

## 3. Dataset Readiness & Scientific Limitations (Phase 8F)
- **Readiness:** **Sufficient for exploratory analysis**; **Partially sufficient** for appearance/age variation; **Insufficient** for independent threshold calibration, session-independent evaluation, unseen-identity evaluation, or production-oriented claims.
- **Key Limitations:**
  1. Only `3` identities (`1` target + `2` impostors) are available; pairwise and repeated-split metrics are non-independent.
  2. Capture-session IDs and lighting/pose/quality labels are unpopulated (`unavailable`), so session independence cannot be verified.
  3. Only `2` confirmed childhood images exist (`1` valid embedding, `1` `no_face`), so age-invariant recognition cannot be claimed.
