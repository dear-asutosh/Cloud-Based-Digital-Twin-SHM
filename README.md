# Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest

**Degree:** Master of Computer Applications (MCA) — 3rd Semester Dissertation
**Author:** Asutosh Sahoo (Regd. No. 25240005)
**Project Guide:** Dr. Subasish Mohapatra
**Institution:** Department of Computer Science and Applications, Odisha University of Technology and Research (OUTR), Bhubaneswar

---

## 1. Project Overview

This repository contains the complete research codebase, verified experimental benchmarks, dissertation documentation, and local Digital Twin software prototype for **vibration-based Structural Health Monitoring (SHM)** of civil infrastructure using **Random Forest** alongside **SVM (RBF)** and **XGBoost** comparators.

The repository is organized into two clearly separated layers:
- **[`Guide_Submission/`](Guide_Submission/README.md)** — The **authoritative, final academic submission package** containing the curated project overview, literature review, methodology, modular source code, verified experimental results (Phases 1–5), Digital Twin prototype, and dissertation manuscript ([`FINAL_MCA_DISSERTATION_MANUSCRIPT.md`](Guide_Submission/08_Dissertation_Manuscript/FINAL_MCA_DISSERTATION_MANUSCRIPT.md)).
- **Wider Repository (`src/`, `tests/`, `Development/`, `results/`, `docs/`, `archive/`)** — The historical research workspace and standalone development scaffolding preserved for traceability.

---

## 2. Research Problem and Motivation

1. **Temporal Data Leakage:** Random window-level train/test splitting on continuous vibration time series leaks autocorrelated adjacent windows across splits, artificially inflating accuracy above 95% and masking true generalization limits.
2. **Operational Confounders & False Alarms:** Live railway train crossings and environmental/operational shifts alter vibration signatures in healthy bridges, triggering false alarms.
3. **Black-Box Opacity:** Civil engineers require physically interpretable explanations (identifying which accelerometer axes and spectral bands drive damage predictions) rather than opaque deep neural representations.

---

## 3. Main Objectives

1. **Signal Conditioning:** Filter and segment multi-channel bridge acceleration signals (zero-phase 4th-order Butterworth bandpass `0.5–40 Hz`, `1.0 s` transient edge trimming, `5.0 s` non-overlapping/overlapping windows).
2. **Domain Feature Engineering:** Extract 18 statistical and spectral features across 16 accelerometer channels (**288 features per window**).
3. **Primary Model Evaluation (Random Forest):** Evaluate `RandomForest_ClassBalanced` (300 trees) and `RandomForest_RunBalanced` under a strict physical run-disjoint partition (**Protocol B**).
4. **Comparative Machine Learning Study:** Benchmark Random Forest against **SVM (RBF)** and **XGBoost** on classification metrics, false-alarm behavior, model size, and inference latency.
5. **Explainability & Error Dissection:** Conduct per-run error analysis, operational confounder auditing, severity-tier profiling, and tri-method explainability (Gini, TreeSHAP, Permutation Feature Importance).
6. **Local Digital Twin Prototype:** Build and verify a decoupled **FastAPI + React** prototype for recorded-window telemetry playback and real-time Random Forest inference.

---

## 4. HBTA Dataset Overview

- **Benchmark:** Hell Bridge Test Arena (HBTA), Norway — a full-scale 35-meter steel railway truss bridge (Svendsen et al., 2022).
- **Sampling & Channels:** `100 Hz` sampling frequency; **16 triaxial accelerometer channels** (12 vertical $z$-axis, 4 transverse $y$-axis); `5.0 s` windows (`500` samples/window).
- **Physical Runs (50 Total):**
  - **10 Undamaged / Healthy Runs (`UDS`):** Quiet ambient baselines and live train-crossing events.
  - **40 Damaged Runs (`DS1–DS8`):** Progressive local deck damage (`DS1–DS4`) and global primary truss damage (`DS5–DS8`).
- **Source File:** `Dataset/data_100Hz.h5` (`~2.34 GB`, excluded from Git due to GitHub file-size limits).

---

## 5. Research Methodology and Protocol B

To eliminate temporal data leakage, all primary evaluations use **Protocol B** — a strict physical run-disjoint partition ($\text{Train Runs} \cap \text{Test Runs} = \emptyset$):
- **Training Partition:** **40 physical runs** (8 Healthy `UDS`, 32 Damaged `DS1–DS8`) $\rightarrow$ `10,932` windows (50% overlap).
- **Held-Out Test Partition:** **10 physical runs** (2 Healthy, 8 Damaged) $\rightarrow$ `1,370` non-overlapping windows (313 Healthy, 1,057 Damaged).
- **Zero-Leakage Scaling:** `StandardScaler` is fitted strictly on the 40 training runs and applied unchanged to the held-out test partition.

---

## 6. Feature Extraction Summary

Each `5.0 s` (`16 x 500`) window yields **288 domain-engineered features** (18 features $\times$ 16 channels):
- **Time-Domain Statistical Moments (8):** Mean, standard deviation, variance, RMS, skewness, kurtosis, peak-to-peak amplitude, zero-crossing rate.
- **Waveform Shape Indicators (4):** Crest factor, impulse factor, shape factor, clearance factor.
- **Frequency-Domain PSD Spectral Features (6):** Dominant frequency, spectral centroid, spectral spread, spectral entropy, total spectral power, spectral rolloff (85%).

---

## 7. Primary Prototype Model: Random Forest

- **Selected Prototype Model:** `RandomForest_ClassBalanced` (300 decision trees, `class_weight="balanced"`, 288 features).
- **Interpretability Findings:** Transverse ($Y$-axis) channels (25% of sensors) account for **36.60%** of Gini importance, and spectral features account for **45.93%** (top consensus feature: `AG05-y_spectral_spread`).
- **DS4 Clamped-Bearing Anomaly:** Test run `MVS_P2_DS4_SM_Y_01` accounts for **60.19%** of RF false negatives because bearing clamping stiffened the joint and suppressed lateral vibrations below baseline.
- **Supplementary Hyperparameter Optimization:** Evaluated separately in [`Guide_Submission/05_Experimental_Results/phase5_rf_optimization/`](Guide_Submission/05_Experimental_Results/phase5_rf_optimization/comparison_with_baseline.md) along with a confounder-matched undersampling ablation; the original `RandomForest_ClassBalanced` remains the locked primary prototype model.

---

## 8. Comparison Models: SVM and XGBoost

- **SVM (`RBF`):** Support Vector Machine with Radial Basis Function kernel (`class_weight="balanced"`), evaluated on standardized 288-dimensional features. Achieves the highest healthy specificity (`42.81%` TNR, `57.19%` FPR) and highest ROC-AUC (`0.5848`).
- **XGBoost:** Gradient-boosted decision trees (`tree_method="hist"`, group-isolated early stopping). Achieves the highest overall accuracy (`78.61%`), Macro-F1 (`54.94%`), and lowest latency (`0.36 ms`).
- **Class-Weighting Asymmetry Note:** `RandomForest_ClassBalanced` and `SVM_RBF` use balanced class weighting, whereas `XGBoost` is unweighted (early-stopping configuration); see [`MODEL_COMPARISON_METHODOLOGY_NOTES.md`](Guide_Submission/05_Experimental_Results/MODEL_COMPARISON_METHODOLOGY_NOTES.md).

---

## 9. Experimental Results (Locked Protocol B Historical Metrics)

| Model | Accuracy | Macro-F1 | Healthy TNR | Healthy FPR | Damaged TPR | ROC-AUC | PR-AUC | Pipeline Latency (Median) | Model Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (`ClassBalanced`)** *(Primary)* | 73.28% | 52.68% | 15.97% | 84.03% | 90.26% | 0.4521 | 0.7622 | 35.47 ms | 38.71 MB |
| **Random Forest (`RunBalanced`)** *(Supp.)* | 72.92% | 51.45% | 14.06% | 85.94% | 90.35% | 0.4507 | 0.7599 | 35.48 ms | 39.66 MB |
| **SVM (`RBF`)** | 61.97% | 53.63% | **42.81%** | **57.19%** | 67.64% | **0.5848** | **0.8196** | 1.71 ms | 18.10 MB |
| **XGBoost** | **78.61%** | **54.94%** | 13.42% | 86.58% | **97.92%** | 0.5216 | 0.7889 | **0.36 ms** | **0.17 MB** |

- **Train-Crossing Operational Confounder:** Healthy test runs with active train crossings exhibit elevated false-positive rates compared to quiet baseline runs; uncalibrated majority voting alone achieves **70.0% run-level accuracy** (7/10 runs).
- **Source of Truth:** [`results/phase3_comparative/final_comparison/metrics/comparative_summary_metrics.json`](results/phase3_comparative/final_comparison/metrics/comparative_summary_metrics.json) and [`Guide_Submission/05_Experimental_Results/Model_Comparison.md`](Guide_Submission/05_Experimental_Results/Model_Comparison.md).

---

## 10. Digital Twin Architecture

The local prototype consists of a decoupled two-tier web architecture:
1. **FastAPI Backend (`main.py`):** Loads the locked `rf_reproduced_protocol_b_cb.joblib` model, training-fitted `scaler_protocol_b.joblib`, and held-out `protocol_b_test_telemetry.npz` (1,370 windows). Exposes REST endpoints:
   - `GET /api/health`
   - `GET /api/runs`
   - `GET /api/runs/{run_id}/windows`
   - `GET /api/playback/{run_id}/{window_idx}`
   - `POST /api/predict`
   - `GET /api/metrics`
2. **React + Vite Dashboard:** Single-page UI (`API_BASE = 'http://127.0.0.1:8000'`) featuring a 10-run selector, playback controls (`0.5x–5.0x`), 16-channel HTML5 Canvas waveform visualization, live Random Forest verdict panel, cumulative majority-voting statistics, and a benchmark comparison modal.

---

## 11. Technology Stack

- **ML & Signal Processing:** Python 3.10+, NumPy, SciPy, pandas, h5py, scikit-learn, XGBoost, joblib, Matplotlib, Seaborn
- **Backend API:** FastAPI, Uvicorn, Pydantic
- **Frontend UI:** React 18, Vite 5, Tailwind CSS 3, Lucide React, HTML5 Canvas

---

## 12. Repository Structure

```text
Cloud-Based-Digital-Twin-SHM/
├── README.md                          # Root project documentation (this file)
├── .gitignore                         # Ignore rules (caches, datasets, node_modules, secrets)
├── requirements.txt                   # Root Python dependencies
├── References.md                      # Literature bibliography
│
├── Guide_Submission/                  # AUTHORITATIVE FINAL SUBMISSION PACKAGE
│   ├── README.md                      # Submission package guide
│   ├── 01_Project_Overview/           # Approved Abstract.pdf, Project_Scope.md
│   ├── 02_Literature_Review/          # Literature_Review.md, References.md
│   ├── 03_Dataset_and_Methodology/    # Dataset_Description.md, Data_Preprocessing.md, Research_Methodology.md
│   ├── 04_Implementation/             # Modular src/, tests/, requirements.txt, execution_instructions.md
│   ├── 05_Experimental_Results/       # Model_Comparison.md, metrics/, figures/, phase5_rf_optimization/
│   ├── 06_Digital_Twin_Prototype/     # FastAPI backend + React frontend prototype
│   ├── 07_Project_Status/             # Work_Completed.md, Final_Validation_Report.md
│   └── 08_Dissertation_Manuscript/    # FINAL_MCA_DISSERTATION_MANUSCRIPT.md, UNRESOLVED_ITEMS.md
│
├── Development/                       # Standalone Digital Twin development workspace
│   ├── backend/                       # FastAPI service (main.py, scaler_protocol_b.joblib)
│   └── dashboard/                     # React + Vite frontend
│
├── src/                               # Core modular ML pipeline (preprocessing, models, evaluation)
├── tests/                             # Automated unit & integration tests (43 tests)
├── results/                           # Verified Phase 2–4 metrics, figures, and model checkpoints
├── docs/                              # Supporting validation and viva documentation
├── Documents/                         # Approved abstract documents (Abstract.pdf, abstract.odt)
├── Research/                          # Reference PDFs
└── archive/                           # Preserved historical experiments (Phases 6–7 & early scripts)
```

---

## 13. Environment Setup

Requires **Python 3.10+** and **Node.js 18+** (for the frontend dashboard).

```bash
git clone https://github.com/dear-asutosh/Cloud-Based-Digital-Twin-SHM.git
cd Cloud-Based-Digital-Twin-SHM

python3 -m venv .venv
source .venv/bin/activate
pip install -r Guide_Submission/04_Implementation/requirements.txt
```

---

## 14. Backend Execution Instructions

*Note: Requires `protocol_b_test_telemetry.npz` (`83 MB`, excluded from Git via `.gitignore`) to be placed in the backend directory.*

```bash
cd Guide_Submission/06_Digital_Twin_Prototype/backend
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```

- API Base URL: `http://127.0.0.1:8000`
- Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`

*(The standalone workspace copy in `Development/backend/` runs identically.)*

---

## 15. Frontend Execution Instructions

The frontend connects to `http://127.0.0.1:8000` (configured via `API_BASE` in [`src/App.jsx`](Guide_Submission/06_Digital_Twin_Prototype/frontend/src/App.jsx)).

```bash
cd Guide_Submission/06_Digital_Twin_Prototype/frontend
npm install
npm run dev
```

- Dashboard URL: `http://127.0.0.1:5173`

---

## 16. Testing Instructions

Run the authoritative test suite from `Guide_Submission/04_Implementation/source/`:

```bash
cd Guide_Submission/04_Implementation/source
python3 -B -m unittest discover -s tests -v
```

*(Tests requiring the external raw `.h5` dataset, `.npz` feature caches, or `protocol_b_test_telemetry.npz` are automatically skipped if those excluded files are not present locally.)*

To run the wider repository test suite from the repository root:

```bash
python3 -B -m unittest discover -s tests -v
```

---

## 17. Dataset Access and External Cache Configuration

The raw HBTA dataset (`data_100Hz.h5`, `2.34 GB`), precomputed feature caches (`hbta_16ch_features_train_stride.npz`, `hbta_16ch_features_test_stride.npz`, `1.24 GB` combined), and backend playback telemetry (`protocol_b_test_telemetry.npz`, `83 MB`) are **excluded from GitHub** due to repository size limits.

- To override default paths when re-running preprocessing or training scripts, set:
  - `HBTA_DATA_PATH` — path to `data_100Hz.h5`
  - `HBTA_CACHE_DIR` — directory containing `hbta_16ch_features_train_stride.npz` and `hbta_16ch_features_test_stride.npz`
- Full regeneration instructions are documented in [`Guide_Submission/04_Implementation/execution_instructions.md`](Guide_Submission/04_Implementation/execution_instructions.md).

---

## 18. Model Artifact Information

| Artifact | Path | Size | Purpose |
| :--- | :--- | :---: | :--- |
| **Primary RF Model** | `Guide_Submission/06_Digital_Twin_Prototype/backend/models/rf_reproduced_protocol_b_cb.joblib` | 39 MB | Locked `RandomForest_ClassBalanced` (300 trees) served by Digital Twin |
| **Training Scaler** | `Guide_Submission/06_Digital_Twin_Prototype/backend/scaler_protocol_b.joblib` | 7.4 KB | `StandardScaler` fitted strictly on 40 Protocol B training runs |
| **Phase 2 RF Baseline** | `results/phase2_rf_baseline/models/rf_reproduced_protocol_b_cb.joblib`, `..._rb.joblib` | 39 MB / 40 MB | Verified baseline checkpoints |
| **Phase 3 Comparators** | `results/phase3_comparative/models/svm_rbf_protocol_b.joblib`, `xgb_standardized_protocol_b.*` | 19 MB / 0.17 MB | Comparative SVM (RBF) and XGBoost checkpoints |
| **Supp. RF Optimization** | `Guide_Submission/04_Implementation/outputs/phase5_rf_optimization/rf_optimized_protocol_b.joblib` | 35 MB | Supplementary Pipeline (`StandardScaler + RF`) |

---

## 19. Limitations and Future Work

- **Single Held-Out Run per Damage State:** Protocol B's test split contains $N=1$ physical run per condition, with train-crossing status confounded across the two healthy test runs.
- **Healthy False-Alarm Rate:** High window-level FPR during active train crossings requires calibrated decision thresholding or operational-mode gating in future work.
- **Unresolved Academic Items:** University formatting template, Guide sign-offs, selected citation verifications, and live dashboard screenshots are tracked in [`UNRESOLVED_ITEMS.md`](Guide_Submission/08_Dissertation_Manuscript/UNRESOLVED_ITEMS.md).

---

## 20. Academic Disclaimer

- **Recorded Telemetry Replay vs. Live IoT Acquisition:** The Digital Twin prototype streams pre-recorded, held-out Protocol B test windows rather than live field sensor hardware or an active MQTT/IoT broker.
- **Local Prototype vs. Production Cloud Deployment:** This implementation is a **local demonstration prototype** (`127.0.0.1:8000` / `127.0.0.1:5173`), not a production cloud deployment.
- **Implemented vs. Proposed Work:** All ML pipelines, Protocol B evaluations, XAI analyses, and the local FastAPI + React prototype are implemented and verified; live sensor streaming, cloud container orchestration, and operational-mode gating remain proposed future work.
