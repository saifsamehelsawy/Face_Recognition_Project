# Age-Robust Face Recognition System

An academic Computer Vision and Face Verification research project investigating identity verification across appearance and age variations using **OpenCV YuNet** face detection, **5-point similarity alignment**, and pretrained **InsightFace ArcFace (`w600k_r50.onnx`)** embeddings with **cosine similarity**.

---

## 1. Problem Statement & Scope
Face verification across significant appearance changes (age progression, pose, lighting, glasses, facial hair, framing, and image quality) remains challenging. This project builds a reproducible, privacy-preserving local pipeline to:
- Validate raw multi-identity face datasets without modifying source images.
- Detect faces and perform quality-validated 5-point landmark alignment.
- Extract L2-normalized 512-D ArcFace embeddings via ONNX Runtime (CPU).
- Evaluate intra-identity similarity, genuine vs. impostor verification, alignment confounders, and 1:1 enrollment–probe verification.

> **Research Disclaimer:** Results in this repository are **exploratory** on a 3-identity academic dataset (`83` valid embeddings). They do **not** establish production-level accuracy, age-invariant recognition, unseen-identity generalization, or a universal decision threshold.

---

## 2. System Architecture

```mermaid
flowchart LR
    A["Input Image"] --> B["EXIF Orientation + YuNet Face Detection"]
    B --> C["5-Point Similarity Alignment (224x224, OOB <= 35%)"]
    C --> D["ArcFace Preprocessing (112x112 RGB, [-1, 1])"]
    D --> E["ArcFace ONNX (w600k_r50.onnx, CPU)"]
    E --> F["L2-Normalized 512-D Embedding"]
    F --> G["Cosine Similarity vs Enrolled Template"]
    G --> H["Decision: sim >= threshold -> Accept"]
```

---

## 3. Technology Stack
- **Python:** `3.14.10` (project-local `.venv` on Windows)
- **Detection & Alignment:** `opencv-python` (`cv2.FaceDetectorYN` YuNet `face_detection_yunet_2023mar.onnx`, 5-point `cv2.estimateAffinePartial2D`)
- **Feature Extraction:** `onnxruntime` (`CPUExecutionProvider`) + `insightface` (`w600k_r50.onnx` from `buffalo_l`)
- **Data, Metrics & Visualization:** `numpy`, `pandas`, `Pillow`, `matplotlib`, `PyYAML`, `pytest`

---

## 4. Dataset & Experimental Findings Summary
- **Current Dataset (v2 Index):** `86` raw images (`target_001`: `66`, `person_002`: `10`, `person_003`: `10`) → `83` valid 512-D embeddings (`76` `aligned_5pt`, `7` `fallback_bbox_crop`, `3` `no_face`).
- **All-Pairs Verification (Phase 8C):**
  - All Valid (`n=83`, `2,043` genuine / `1,360` impostor): `EER = 0.1459` at `0.2620`, `ROC-AUC = 0.9416`.
  - Strict `aligned_5pt` (`n=76`, `1,630` genuine / `1,220` impostor): `EER = 0.0123` at `0.3240`, `ROC-AUC = 0.9991`.
- **1:1 Enrollment–Probe Simulation (Phase 8E, 10 seeds at `0.3240`):**
  - Strict `aligned_5pt` (`n=76`): `FRR = 0.0000 ± 0.0000` (`GAR = 100%`), `FAR = 0.0526 ± 0.0282`.
- **Full Details:** See [FINAL_PROJECT_SUMMARY.md](FINAL_PROJECT_SUMMARY.md) and [config/phase8f_evaluation_protocol.md](config/phase8f_evaluation_protocol.md).

---

## 5. Setup & Usage (Windows / `.venv`)

### Environment Setup
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
*(Use `python -m pip` inside `.venv` rather than global `pip.exe`.)*

### Run Web Application (FastAPI + React Frontend)
**Option 1 — Single-server production mode (serves built UI + API on port 8000):**
```powershell
cd frontend
npm.cmd install
npm.cmd run build
cd ..
.venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

**Option 2 — Development mode (Backend on 8000 + Vite HMR on 5173):**
```powershell
# Terminal 1 (Backend):
.venv\Scripts\python.exe -m uvicorn app.api:app --reload --port 8000

# Terminal 2 (Frontend):
cd frontend
npm.cmd run dev
```

### Run End-to-End 1:1 Verification CLI

---

## 6. Deploying to Vercel (Single-Project Architecture)

This repository is configured for **single-project deployment on Vercel** (`vercel.json` + `api/index.py` + `frontend/dist`), hosting both the React frontend and the FastAPI `/api/*` backend under one HTTPS domain (required for mobile/laptop `getUserMedia()` camera access with zero CORS friction).

### A. GitHub Preparation
Ensure `.gitignore` remains intact so personal raw images (`data/raw/`), processed embeddings (`data/processed/`), and large model binaries (`models/pretrained/*.onnx`) are **never** pushed to GitHub.

### B. Vercel Project Settings
- **Framework Preset:** Other (configured via `vercel.json`)
- **Root Directory:** `.` (repository root)
- **Build Command:** `cd frontend && npm install && npm run build` (auto-read from `vercel.json`)
- **Output Directory:** `frontend/dist` (auto-read from `vercel.json`)
- **Python Version:** `3.12` (configured via `.python-version`)
- **Runtime Dependencies:** `requirements.txt` (lean inference-only packages; offline research packages are in `requirements-research.txt`)

### C. Required Vercel Environment Variables
1. **`VERCEL_SUPPORT_LARGE_FUNCTIONS=1`** (Recommended: enables Vercel's Large Functions tier if `onnxruntime` + `opencv-python-headless` + `numpy` exceed the 250 MB standard uncompressed bundle limit; requires Fluid Compute / 4 GB memory tier in Vercel Function settings).
2. **`YUNET_MODEL_URL`**: HTTPS URL to `face_detection_yunet_2023mar.onnx` (verified SHA-256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`, OpenCV Zoo Apache-2.0).
3. **`ARCFACE_MODEL_URL`**: Private/authenticated HTTPS URL to `w600k_r50.onnx` (166.31 MB, SHA-256: `4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43`, InsightFace `buffalo_l` non-commercial academic/research license) or `buffalo_l.zip` (automatically extracted to `/tmp/models/`).
   - Optional: **`MODEL_DOWNLOAD_AUTH_HEADER`** (e.g., `Bearer <token>` if downloading from private object storage).
4. **`ENROLLED_TEMPLATES_JSON`**: Secret JSON string mapping `"target_001"` to its 512-D L2-normalized mean template vector (keeps raw images and full embedding archives private). Generate locally without exposing raw images:
   ```powershell
   .venv\Scripts\python.exe -c "import json; from app.app import build_enrolled_templates; t = build_enrolled_templates(); print(json.dumps({'target_001': t['target_001'].tolist()}))"
   ```
5. **Optional (Separate Projects Only):** Set `VITE_API_BASE_URL=https://your-backend.vercel.app` on the frontend and `ALLOWED_ORIGINS=https://your-frontend.vercel.app` on the backend.

### D. Post-Deployment Verification
1. Check backend health: `curl https://<your-app>.vercel.app/api/health`
2. Open `https://<your-app>.vercel.app` on laptop or phone, click **Start Face Scan**, grant camera permission, and test **Capture & Analyze**.

### E. Vercel Platform Limits & Notes
- **Request Body Limit:** Standard Vercel Functions cap inbound payloads at **4.5 MB**; both `app/api.py` (`4 MB`) and `CameraScanner.jsx` (client-side JPEG resize/compression to `<= 3 MB`) stay within this limit.
- **Cold-Start Latency:** Downloading `w600k_r50.onnx` (166 MB) into `/tmp/models` on a fresh cold start can approach or exceed default 10s timeouts; `vercel.json` sets `maxDuration: 30` (requires a plan/settings supporting 30s+ if cold-downloading large weights).
```powershell
.venv\Scripts\python.exe -m app.app --image "path\to\probe.jpg" --claimed-id target_001
```

### Run Complete Test Suite
```powershell
.venv\Scripts\python.exe -m pytest -v
```

---

## 6. Repository Structure
```text
Face_Recognition_Project/
├── app/
│   └── app.py                        # End-to-end 1:1 verification CLI
├── config/
│   ├── config.yaml                   # Central relative-path & model config
│   ├── evaluation_protocol.md        # Phase 7A evaluation protocol
│   └── phase8f_evaluation_protocol.md# Phase 8F session-independent protocol
├── data/
│   ├── metadata/dataset.csv          # Phase 1-4 target dataset metadata
│   ├── processed/                    # Aligned crops, embeddings, v1/v2 indexes
│   └── raw/                          # Read-only raw images (ignored by Git)
├── models/pretrained/                # YuNet & ArcFace ONNX weights (ignored by Git)
├── notebooks/                        # EDA & detection review notebooks
├── results/                          # Figures, JSON metrics, and TXT summaries
├── src/
│   ├── data/                         # Dataset loaders & multi-identity validators
│   ├── detection/                    # YuNet detector, 5-pt aligner & pipeline
│   ├── evaluation/                   # Metrics, Phase 6-8F audit & simulation scripts
│   ├── recognition/                  # ArcFace extractor, cosine matcher & pipelines
│   └── utils/                        # Logging, config & image utilities
├── tests/                            # Unit, integration & preservation test suite
├── FINAL_PROJECT_SUMMARY.md
├── README.md
└── requirements.txt
```

---

## 7. Future Improvements
- Collect `15–30+` anonymous impostor identities with `capture_session_id` metadata to support independent calibration vs. held-out evaluation splits.
- Add a lightweight local Streamlit demo wrapping `app.app.verify_image` for interactive visual inspection.
- Expand verified longitudinal target photos across age groups before making cross-age claims.
