# CLAUDE_REPORT_BRIEF.md
# Comprehensive Technical Brief for Academic Project Report
## Project: Age-Robust Face Recognition System (`Face_Recognition_Project`)

> **Purpose of This Document:** Factual, audit-verified technical source brief for generating a university-level academic Computer Vision project report. Every metric, file path, model specification, and limitation below was verified directly against the repository's source code, configuration, and generated JSON/CSV/TXT artifacts.

---

## 1. Project Overview

- **Project Title:** Age-Robust Face Recognition System (*Web Product Name:* Face Recognition AI)
- **System Type:** Experimental, local-first 1:1 face verification research system and web application.
- **Problem Statement:** Human facial appearance changes substantially over time and across unconstrained capture conditions (age progression from childhood to adulthood, head pose, illumination, facial hair, glasses, expression, and image framing/resolution). Standard face verification pipelines degrade when confronted with tight close-up crops, non-frontal poses, or large age gaps.
- **Motivation & Objectives:**
  1. Build a reproducible, privacy-preserving modular Computer Vision pipeline that keeps raw personal images strictly local and unmodified.
  2. Evaluate pretrained **OpenCV YuNet** face detection + **5-point similarity alignment** + **InsightFace ArcFace (`w600k_r50.onnx`)** embeddings on a real personal dataset.
  3. Quantify the impact of alignment quality (`aligned_5pt` vs. `fallback_bbox_crop`), appearance/age variation (including a childhood case study), and 1:1 enrollment–probe template matching.
  4. Audit dataset readiness and design a leakage-free independent evaluation protocol for future data collection.
- **Scope & Scientific Framing:** This is an **exploratory academic research project** evaluated on 3 anonymous identities (`86` raw images, `83` valid embeddings). It is **not** a production-certified biometric system and does **not** claim guaranteed age-invariant recognition or unseen-identity generalization.

---

## 2. Complete Technical Architecture

All runtime parameters are centralized in `config/config.yaml`.

### 2.1 Face Detection (`src/detection/face_detector.py`, `src/detection/pipeline.py`)
- **Model:** OpenCV Zoo **YuNet** (`cv2.FaceDetectorYN`, `models/pretrained/face_detection_yunet_2023mar.onnx`, `232,589` bytes, SHA-256 `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`, Apache-2.0).
- **Configuration:** `confidence_threshold = 0.6`, `nms_threshold = 0.3`, `top_k = 5000`, `min_face_size = 20`.
- **Orientation Handling:** Images are loaded via Pillow with `ImageOps.exif_transpose` to respect EXIF orientation. If `0°` detection yields 0 faces, `_detect_with_orientation_fallback` tests `90° CW`, `180°`, and `90° CCW` on working copies only (never modifying raw files).
- **Target Face Selection (`select_target_face`):** When multiple faces appear, candidates are ranked by a weighted composite score: `0.40 * confidence + 0.35 * normalized_area + 0.25 * center_proximity`.

### 2.2 Face Alignment & Quality Validation (`src/detection/face_alignment.py`)
- **Method:** 5-point similarity transform (`cv2.estimateAffinePartial2D` with `cv2.LMEDS` — uniform scale, rotation, translation; zero shear/stretching) mapping YuNet's 5 landmarks (`right eye, left eye, nose tip, right mouth corner, left mouth corner`) to InsightFace's canonical `arcface_dst` proportions scaled to `224 x 224` (`margin_scale = 1.0`, `BORDER_CONSTANT` black padding to prevent border reflection artifacts).
- **Geometric Quality Validation:** Rejects alignments that violate any of:
  1. Finite landmarks within `[-10%, +110%]` of image bounds and inter-ocular distance `>= 2.0 px`.
  2. At least `4/5` landmarks inside the detected bounding box (`±20%` margin).
  3. Scale in `[0.05, 10.0]` and rotation `|angle| <= 45.0°`.
  4. Mean landmark reprojection error `<= 0.15 * 224` (`33.6 px`) and all warped landmarks within `[5%, 95%]` of the output frame.
  5. Out-of-bounds canvas area `oob_fraction <= 0.35` (`35%`).
- **Fallback Behavior:** If 5-point validation fails but a valid bounding box (`>= 10x10 px`) exists, `FaceAligner` performs an aspect-ratio-preserving padded bounding-box crop (`fallback_bbox_crop`).

### 2.3 Feature Extraction (`src/recognition/feature_extractor.py`)
- **Model:** Pretrained **InsightFace ArcFace ResNet-50** (`w600k_r50.onnx` from `buffalo_l` v0.7, `174,383,860` bytes / `166.31 MB`, SHA-256 `4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43`, non-commercial academic/research license). **Used strictly as a pretrained feature extractor; no training or fine-tuning was performed.**
- **Runtime:** `onnxruntime` (`CPUExecutionProvider`).
- **Preprocessing:** `224x224` BGR crop → `112x112` (`cv2.INTER_AREA` downsampling) → BGR-to-RGB → `float32` normalized via `(x - 127.5) / 127.5` → NCHW `(1, 3, 112, 112)`.
- **Postprocessing:** Validates `512`-D finite, non-zero output and applies explicit **L2 normalization** (`emb / ||emb||_2`, since raw `ArcFaceONNX` outputs are unnormalized).

### 2.4 Face Matching & 1:1 Verification (`src/recognition/face_matcher.py`, `app/app.py`)
- **Similarity Metric:** Cosine similarity in `[-1.0, 1.0]` (`compute_similarity_matrix` and `cosine_similarity`).
- **Enrolled Template (`build_normalized_template`):** Mean of an identity's `aligned_5pt` enrollment embeddings followed by L2 normalization.
- **Verification vs. Identification:** Implements **1:1 Face Verification** (comparing a probe against a *single claimed identity* template; `similarity >= threshold` → `ACCEPT`, `< threshold` → `REJECT`), distinct from 1:N open-set identification.
- **Exploratory Threshold:** `0.323974` (Phase 8C strict `aligned_5pt` EER reference threshold; explicitly labeled exploratory).

---

## 3. Dataset & Data Preparation Summary

| Identity ID | Folder | Raw Images | Valid Embeddings | `aligned_5pt` | `fallback_bbox_crop` | `no_face` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `target_001` | `data/raw/target_identity/` | `66` | `63` | `56` | `7` | `3` |
| `person_002` | `data/raw/other_identities/person_002/` | `10` | `10` | `10` | `0` | `0` |
| `person_003` | `data/raw/other_identities/person_003/` | `10` | `10` | `10` | `0` | `0` |
| **Total (v2 Index)** | — | **`86`** | **`83`** | **`76`** | **`7`** | **`3`** |

- **Readability & Duplicates (`phase8a_dataset_validation_report.json`):** `86/86` readable, `0` below `80 px`, `0` exact SHA-256 duplicates, `1` near-duplicate pair (`8.52.11 AM.jpeg` vs `8.52.27 AM.jpeg`, `dHash=3`, where `8.52.11` is `no_face` and excluded from embeddings).
- **Age & Session Metadata:** `age_group` is `unknown` for all automated records (except 2 user-confirmed childhood photos in Phase 6); `capture_session_id` is unavailable.
- **Privacy Protections:** `.gitignore` excludes `data/raw/`, `data/processed/`, and `models/pretrained/*`; no personal images or embeddings are committed to Git.

---

## 4. Complete Research Phases History (Phases 1–8F)

| Phase | Title & Focus | Key Actions & Decisions | Key Artifacts |
| :---: | :--- | :--- | :--- |
| **1** | Project Initialization & Architecture | Created modular `src/`, `config/config.yaml`, `dataset.csv` (44 raw target paths), `.gitignore`, `README.md`. | `config/config.yaml`, `data/metadata/dataset.csv` |
| **2** | Dataset Validation & EDA | Validated 44 raw `.jpeg` images (`3.296 MB`, `152x151`–`899x1599`), 0 corrupt, 0 SHA-256 duplicates; generated 44-tile contact sheet & EDA notebook. | `src/data/data_validator.py`, `notebooks/01_data_exploration.ipynb`, `results/figures/dataset_contact_sheet.jpg` |
| **3** | Face Detection, Alignment & Quality Audit | Selected YuNet; initial run had border-reflection artifacts from `BORDER_REFLECT_101` + `margin_scale=0.72`. Audited & fixed with `BORDER_CONSTANT`, `margin_scale=1.0`, OOB `<= 0.35` check, and orientation fallback (`8.51.49` recovered at `90° CCW`, `conf=0.9007`). Result: `42/44` detected (`35` `aligned_5pt`, `7` `fallback_bbox_crop`, `2` `no_face`). | `src/detection/face_detector.py`, `face_alignment.py`, `pipeline.py`, `results/metrics/face_detection_report.json` |
| **4** | Pretrained ArcFace Feature Extraction | Verified `w600k_r50.onnx` (`112x112` RGB, `[-1, 1]`, `512`-D) and added L2 normalization. Extracted `42` embeddings in `3.579 s` (`35` `5pt`, `7` `fallback`, `2` skipped). | `src/recognition/feature_extractor.py`, `pipeline.py`, `data/processed/embeddings/target_identity_embeddings.npz` |
| **5** | Intra-Identity Cosine Similarity | Verified `arcface_dst` landmark order compatibility; computed `(42, 42)` matrix (`861` non-self pairs: `5pt vs 5pt` mean `0.6429`, `5pt vs fb` mean `0.1942`). | `src/recognition/face_matcher.py`, `similarity_analysis.py`, `results/metrics/similarity_analysis_report.json` |
| **6** | Robustness & Childhood Case Study | Analyzed appearance variation, alignment confounders, and user-confirmed childhood images: Index 07 (`8.43.23`, `aligned_5pt`, `41` comparisons `mean=0.2959`, `max=0.4085`) and Index 09 (`8.44.00`, `no_face`, excluded quantitatively). Created blank manual-review template. | `src/evaluation/age_evaluation.py`, `results/metrics/phase6_robustness_report.json`, `data/processed/metadata/manual_review_template.csv` |
| **7A** | Evaluation Dataset Prep & Validation | Defined anonymous IDs (`target_001`, `person_002+`), genuine/impostor protocol, dHash near-duplicate check, and leakage checks (`check_split_leakage`). | `src/data/evaluation_validator.py`, `config/evaluation_protocol.md` |
| **7B** | Multi-Identity Processing (`person_002`, `003`) | Processed `5 + 5 = 10` impostor images (`10/10` `aligned_5pt`, `512`-D L2-normalized) without touching `target_001` outputs. Built v1 index (`54` records, `52` valid). | `src/recognition/multi_identity_pipeline.py`, `data/processed/embeddings/multi_identity_embeddings_index.json` |
| **7C** | Genuine & Impostor Verification | Evaluated `1,326` pairs (`881` genuine, `445` impostor). All-valid `EER=0.2100`, `AUC=0.9120`; `aligned_5pt`-only `EER=0.0187`, `AUC=0.9985`. | `src/evaluation/metrics.py`, `verification_analysis.py`, `results/metrics/phase7c_verification_report.json` |
| **7D** | Alignment Quality Review & Recovery Plan | Audited all `7` `fallback_bbox_crop` images (`OOB=0.4373–0.5945`, `reproj=3.24–5.06 px`). Recommended `2` for `retry_alignment` and `5` for exclusion pending review. | `src/evaluation/alignment_audit.py`, `results/metrics/phase7d_fallback_review_table.csv` |
| **7E** | Controlled Alignment Recovery | Tested `2` candidates (`8.53.59`, `8.54.03`) under strict `OOB <= 0.35` without weakening rules; `0/2` accepted (`49.7%` and `43.7%` OOB). Compared Cohort A (`n=52`) vs Cohort B (`n=45`). | `src/evaluation/phase7e_recovery.py`, `results/metrics/phase7e_cohort_comparison.csv` |
| **8A** | Validation of Newly Added Images | Audited `+32` new raw images (`+22` `target_001`, `+5` `person_002`, `+5` `person_003` → `86` total); `86/86` readable, `0` new duplicates. | `src/data/phase8a_validator.py`, `results/metrics/phase8a_new_images.csv` |
| **8B** | Incremental Face Processing | Processed only the `32` new images (`31/32` detected & `aligned_5pt`, `1` `no_face`). Built v2 index (`86` records, `83` valid embeddings). | `src/recognition/phase8b_incremental.py`, `data/processed/embeddings/multi_identity_embeddings_index_v2.json` |
| **8C** | Updated Multi-Identity Verification (v2) | Evaluated `3,403` pairs (`2,043` genuine, `1,360` impostor) on v2. All-valid `EER=0.1459`, `AUC=0.9416`; Strict `5pt` `EER=0.0123`, `AUC=0.9991`. | `src/evaluation/phase8c_verification.py`, `results/metrics/phase8c_verification_report.json` |
| **8D** | Identity-Level & Near-Duplicate Audit | Per-identity & per-image metrics; confirmed `8.52.11` is `skipped` so near-duplicate pair has `0` inflationary effect; threshold sensitivity table. | `src/evaluation/phase8d_identity_analysis.py`, `results/metrics/phase8d_identity_metrics.csv` |
| **8E** | Enrollment–Probe 1:1 Simulation | 10 deterministic `50/50` splits using L2-normalized mean templates. Strict `5pt` achieved `FRR=0.0000 ± 0.0000` (`GAR=100%`) across all 10 seeds. | `src/evaluation/phase8e_enrollment_probe.py`, `results/metrics/phase8e_enrollment_probe_report.json` |
| **8F** | Dataset Readiness & Independent Protocol | Audited session metadata (`unavailable`), rated 6 objectives (`Exploratory`: Sufficient; `Calibration/Session/Unseen/Production`: Insufficient), defined v3+ protocol. | `src/evaluation/phase8f_dataset_readiness.py`, `config/phase8f_evaluation_protocol.md` |

---

## 5. Verified Experimental Results

### 5.1 All-Pairs Verification Across Cohorts (`similarity >= threshold` → Accept)
| Cohort | Valid Emb. | Genuine Pairs | Impostor Pairs | Gen. Mean (±Std) | Imp. Mean (±Std) | Overlap Interval | EER | EER Thresh | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 7C Baseline | `52` | `881` | `445` | `0.5141 (0.2309)` | `0.1168 (0.1131)` | `[0.0080, 0.3316]` | `0.2100` | `0.2480` | `0.9120` |
| Phase 7E Strict `5pt` | `45` | `615` | `375` | `0.6451` | `0.1286` | `[0.2577, 0.3316]` | `0.0187` | `0.3187` | `0.9985` |
| Phase 8C All Valid (v2) | `83` | `2,043` | `1,360` | `0.5780 (0.2126)` | `0.1115 (0.1210)` | `[0.0080, 0.3518]` | **`0.1459`** | `0.2620` | **`0.9416`** |
| Phase 8C Strict `5pt` (v2) | `76` | `1,630` | `1,220` | `0.6706 (0.1077)` | `0.1187 (0.1235)` | `[0.2493, 0.3518]` | **`0.0123`** | `0.3240` | **`0.9991`** |

### 5.2 Identity-Level Breakdown (Phase 8D, `phase8d_identity_metrics.csv`)
- **Genuine:** `person_002` (`n=45`, `mean=0.7394`, `[0.6106, 0.8469]`), `person_003` (`n=45`, `mean=0.6886`, `[0.5640, 0.8057]`), `target_001` (`n=1,953`, `mean=0.5717`, `[0.0080, 0.9628]`).
- **Impostor:** `person_002 vs target_001` (`n=630`, `mean=0.2275`, `max=0.3518`), `person_003 vs target_001` (`n=630`, `mean=0.0094`, `max=0.1310`), `person_002 vs person_003` (`n=100`, `mean=0.0232`, `max=0.1271`).

### 5.3 Enrollment–Probe 1:1 Simulation (Phase 8E, 10 Seeds `42..51`)
- **All Valid (`n=83`, `42` genuine / `84` impostor per split):**
  - At `0.2620`: Primary `FAR=0.2619, FRR=0.0714`; 10-seed `FAR=0.2762±0.0270`, `FRR=0.0429±0.0333`.
  - At `0.3240`: Primary `FAR=0.0238, FRR=0.0952`; 10-seed `FAR=0.0560±0.0282`, `FRR=0.0643±0.0283`.
- **Strict `aligned_5pt` (`n=76`, `38` genuine / `76` impostor per split):**
  - At `0.2620`: Primary `FAR=0.2368, FRR=0.0000`; 10-seed `FAR=0.2921±0.0403`, `FRR=0.0000±0.0000`.
  - At `0.3240`: Primary `FAR=0.0263, FRR=0.0000` (`GAR=1.0000, IRR=0.9737`); 10-seed `FAR=0.0526±0.0282`, `FRR=0.0000±0.0000`.

---

## 6. End-to-End Application & Technology Stack

- **Runtime Backend:** `app/api.py` (FastAPI `GET /api/health`, `POST /api/verify` with `4 MB` limit and ephemeral `TemporaryDirectory` cleanup), `app/app.py` (`build_enrolled_templates`, `verify_image`, CLI), `app/model_loader.py` (ONNX download + SHA-256 check + `ENROLLED_TEMPLATES_JSON`), `api/index.py` (Vercel entrypoint).
- **Frontend (`frontend/src/`):** React 19, Vite 6, Tailwind CSS 4, Framer Motion 12, Lucide React (`LandingScreen.jsx` → `CameraScanner.jsx` using `getUserMedia()` + client-side canvas JPEG compression `<= 3 MB` + `Upload Photo` fallback → `ResultScreen.jsx` with 4 states: `Identity Verified` / `"Saif Sameh"`, `Unknown Person`, `No Face Detected`, `Processing Error`).
- **Actual Libraries Used:**
  - *Runtime (`requirements.txt`):* `fastapi`, `uvicorn`, `python-multipart`, `PyYAML`, `Pillow`, `numpy`, `opencv-python-headless`, `onnxruntime` (plus `opencv-python` in local `.venv`).
  - *Research & Testing (`requirements-research.txt`):* `pandas`, `matplotlib`, `insightface`, `onnx`, `pytest`, `httpx`.
  - *Frontend (`frontend/package.json`):* `react`, `react-dom`, `framer-motion`, `lucide-react`, `vite`, `@vitejs/plugin-react`, `tailwindcss`, `@tailwindcss/vite`.

---

## 7. Testing & Deployment Status

- **Test Suite Status:** Verified via `.venv\Scripts\python.exe -m pytest -v` → **`61 passed in 10.54s`** across 15 test files (`test_initialization.py`, `test_data_validation.py`, `test_face_detection.py`, `test_feature_extraction.py`, `test_face_matching.py`, `test_robustness_experiments.py`, `test_evaluation_preparation.py`, `test_multi_identity_processing.py`, `test_verification_analysis.py`, `test_alignment_quality_review.py`, `test_phase7e_recovery.py`, `test_phase8a_validation.py`, `test_phase8b_incremental.py`, `test_phase8c_verification.py`, `test_phase8d_identity_analysis.py`, `test_phase8e_enrollment_probe.py`, `test_phase8f_dataset_readiness.py`, `test_app_integration.py`, `test_api_verification.py`).
- **Frontend Production Build:** `npm.cmd run build` verified (`frontend/dist/` built in `3.77s`).
- **Deployment Status (Honest Audit):**
  - **Locally Implemented & Tested:** Yes (`uvicorn app.api:app` + `frontend/dist` verified locally on `127.0.0.1`).
  - **Pushed to GitHub:** Yes (`main` branch, commit `1804154`).
  - **Live Vercel Production Deployment:** **NOT yet verified live.** Initial Vercel deploys (`2768f34` and `1804154`) failed with `Error: [LAMBDA_SIZE_EXCEEDED] Total bundle size (658.31 MB) exceeds the maximum function size (500 MB)` on Hobby tier; resolving this requires inspecting `1804154`'s build log or enabling Vercel Large Functions / trimming serverless dependencies.

---

## 8. Visual Diagram Specifications (Mermaid)

### 8.1 Overall System Architecture
```mermaid
flowchart TB
    U["User Browser (React + Vite + Framer Motion)"] -->|"POST /api/verify (JPEG <= 3 MB)"| API["FastAPI Backend (app/api.py)"]
    API --> DET["YuNet FaceDetector (ONNX)"]
    DET --> ALN["5-Pt FaceAligner (224x224)"]
    ALN --> EXT["ArcFace FeatureExtractor (w600k_r50.onnx, CPU)"]
    EXT --> MAT["FaceMatcher (Cosine Similarity)"]
    GAL["Enrolled Templates (target_001 Mean L2 Vector)"] --> MAT
    MAT -->|"JSON Decision"| U
```

### 8.2 Face Recognition Pipeline Flowchart
```mermaid
flowchart LR
    I["Input Image"] --> EXIF["EXIF Transpose"]
    EXIF --> YN["YuNet Detection (conf >= 0.6, 0/90/180/270 deg)"]
    YN --> SEL["Target Face Selection (0.40 conf + 0.35 area + 0.25 center)"]
    SEL --> A5["5-Pt Similarity Align (OOB <= 0.35)"]
    A5 --> PRE["Resize 112x112 + RGB + (x-127.5)/127.5"]
    PRE --> ARC["ArcFace w600k_r50.onnx"]
    ARC --> L2["L2 Normalization (512-D)"]
    L2 --> COS["Cosine Similarity >= Threshold"]
```

### 8.3 Face Detection and Alignment Workflow
```mermaid
flowchart TD
    IN["Raw Image"] --> D0["YuNet at 0 deg"]
    D0 -->|"Faces > 0"| SEL["Select Target Face"]
    D0 -->|"0 Faces"| DROT["Try 90 CW / 180 / 90 CCW"]
    DROT -->|"0 Faces"| NF["no_face (Excluded)"]
    DROT -->|"Faces > 0"| SEL
    SEL --> VAL{"Geometric Checks: 5pt, angle<=45, reproj<=33.6px, OOB<=35%"}
    VAL -->|"Pass"| A5["aligned_5pt (224x224, BORDER_CONSTANT)"]
    VAL -->|"Fail + Valid BBox"| FB["fallback_bbox_crop"]
    VAL -->|"Fail + No BBox"| AF["alignment_failed"]
```

### 8.4 ArcFace Feature Extraction & Matching
```mermaid
flowchart LR
    C["224x224 BGR Crop"] --> R["cv2.INTER_AREA -> 112x112"]
    R --> RGB["BGR -> RGB, float32"]
    RGB --> N["(x - 127.5) / 127.5 -> NCHW (1,3,112,112)"]
    N --> ORT["ONNX Runtime CPUExecutionProvider"]
    ORT --> RAW["512-D Raw Vector"]
    RAW --> NORM["Unit L2 Vector"]
    NORM --> DOT["Dot Product with Enrolled Template"]
```

### 8.5 Dataset Preparation Workflow
```mermaid
flowchart LR
    RAW["data/raw/ (86 Images, Read-Only)"] --> VAL["Readability, Size, SHA-256, dHash"]
    VAL --> DET["YuNet + 5-Pt Alignment"]
    DET --> EXT["ArcFace 512-D Extraction (83 Valid)"]
    EXT --> IDX["multi_identity_embeddings_index_v2.json"]
```

### 8.6 Research Phases Timeline (Phases 1–8F)
```mermaid
flowchart LR
    P1["P1-2: Init & EDA (44 imgs)"] --> P3["P3-4: YuNet Audit & ArcFace (42 emb)"]
    P3 --> P5["P5-6: Cosine & Childhood Study"]
    P5 --> P7["P7A-7E: +person_002/003 (52 emb), Verification & Recovery"]
    P7 --> P8["P8A-8F: +32 Imgs (83 emb), Identity/Probe/Readiness Audit"]
```

### 8.7 Experimental Evaluation Workflow
```mermaid
flowchart TD
    V2["v2 Index (83 Valid Embeddings)"] --> ALL["All-Valid Cohort (n=83, 3403 pairs)"]
    V2 --> STR["Strict 5pt Cohort (n=76, 2850 pairs)"]
    ALL --> M1["Pairwise Distributions, EER=0.1459, AUC=0.9416"]
    STR --> M2["Pairwise Distributions, EER=0.0123, AUC=0.9991"]
    V2 --> EP["Phase 8E Enrollment-Probe (10 Seeds)"]
```

### 8.8 Enrollment–Probe Evaluation Diagram
```mermaid
flowchart LR
    ID["Per-Identity Valid Embeddings"] -->|"50% Deterministic Split (seed)"| ENR["Enrollment Subset"]
    ID -->|"50% Disjoint Split"| PRB["Probe Subset"]
    ENR --> TMPL["Mean + L2 Normalize -> Identity Template"]
    PRB --> SIM["1:1 Cosine Similarity vs Claimed Template"]
    TMPL --> SIM
    SIM --> MET["FAR, FRR, GAR, IRR across 10 Seeds"]
```

### 8.9 Frontend–Backend Communication Diagram
```mermaid
sequenceDiagram
    participant U as User Browser
    participant FE as React CameraScanner
    participant API as FastAPI (/api/verify)
    participant AI as verify_image()
    U->>FE: Click Start Face Scan -> Grant getUserMedia()
    U->>FE: Click Capture & Analyze
    FE->>FE: Canvas Resize/Compress (JPEG <= 3 MB)
    FE->>API: POST /api/verify (multipart/form-data)
    API->>AI: Ephemeral temp file -> YuNet + ArcFace + Cosine
    AI-->>API: VerificationOutput
    API-->>FE: JSON {status, decision, display_name, similarity_score, threshold}
    FE-->>U: Render ResultScreen (Verified / Unknown / No Face / Error)
```

### 8.10 Intended Vercel Deployment Architecture
```mermaid
flowchart TB
    GH["GitHub (main, no raw imgs/weights)"] --> V["Vercel Single Project (vercel.json)"]
    V --> CDN["Static CDN (frontend/dist)"]
    V --> PY["Python 3.12 Function (api/index.py -> app.api:app)"]
    ENV["Vercel Env Vars (YUNET_MODEL_URL, ARCFACE_MODEL_URL, ENROLLED_TEMPLATES_JSON)"] --> PY
    PY -->|"Cold-start download + SHA-256"| TMP["/tmp/models/*.onnx"]
```

---

## 9. Suggested Academic Report Structure & Glossary

### Suggested Table of Contents
1. **Introduction & Problem Statement** (Age/appearance variation, 1:1 verification vs. 1:N identification)
2. **System Architecture & Methodology** (YuNet, 5-point similarity alignment + OOB validation, ArcFace `w600k_r50.onnx`, cosine similarity)
3. **Dataset Curation, Validation & Privacy Governance** (Phases 1–2, 7A, 8A, duplicate/near-duplicate screening)
4. **Iterative Research & Engineering Pipeline** (Phases 3–8F chronological progression)
5. **Experimental Evaluation & Results** (All-valid vs. strict-5pt cohorts, childhood case study, identity-level audit, enrollment–probe simulation)
6. **Web Application & Deployment Preparation** (FastAPI, React/Framer Motion, `getUserMedia()`, Vercel configuration & status)
7. **Scientific Limitations & Future Work** (3-identity constraint, missing session metadata, bundle-size deployment blocker)
8. **Conclusion**

### Glossary of Key Terms
- **1:1 Verification:** Confirming whether a probe face matches a *single claimed* enrolled identity (`similarity >= threshold`).
- **1:N Identification:** Searching a probe face against an entire gallery of identities to determine *who* the person is.
- **Cosine Similarity:** Normalized inner product $\frac{a \cdot b}{\|a\|\|b\|} \in [-1, 1]$ between two L2-normalized 512-D embeddings.
- **FAR (False Acceptance Rate):** Fraction of impostor attempts wrongly accepted (`FA / N_impostor`).
- **FRR (False Rejection Rate):** Fraction of genuine attempts wrongly rejected (`FR / N_genuine`).
- **EER (Equal Error Rate):** Operating point where `FAR == FRR`, estimated here via linear interpolation.
- **ROC-AUC:** Area under the Receiver Operating Characteristic curve (`TAR` vs. `FAR`).
- **OOB Ratio:** Fraction of the warped `224x224` canonical face canvas falling outside source image boundaries.
