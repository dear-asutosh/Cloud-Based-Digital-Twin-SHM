# Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest

<div align="center">

**Master of Computer Applications (MCA) — 3rd Semester Dissertation**

**Author:** Asutosh Sahoo &nbsp;|&nbsp; Regd. No. 25240005
**Guide:** Dr. Subasish Mohapatra
**Institution:** Department of Computer Science and Applications
Odisha University of Technology and Research (OUTR), Bhubaneswar

---

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/Frontend-React+Vite-61DAFB?logo=react)](https://react.dev/)
[![ML](https://img.shields.io/badge/Model-Random%20Forest-green?logo=scikit-learn)](https://scikit-learn.org/)

</div>

---

## 🔬 Research Overview

This dissertation investigates **vibration-based Structural Health Monitoring (SHM)** of civil infrastructure — specifically railway truss bridges — using a **cloud-ready Digital Twin** architecture powered by machine learning.

The core research question: *Can an interpretable, low-cost ML classifier (Random Forest) reliably detect structural damage from raw vibration sensor data, without temporal data leakage, and serve predictions through a live cloud-hosted Digital Twin?*

**Key Findings:**
- Random Forest (`ClassBalanced`) achieves **73.28% window-level accuracy** (**52.68% Macro-F1**, **90.26% damaged recall**) under a strict, leakage-free run-disjoint evaluation protocol (Protocol B)
- Transverse (Y-axis) channels contribute **36.60%** of Gini importance despite being only 25% of sensors
- Spectral features dominate with **45.93%** importance; top feature: `AG05-y_spectral_spread`
- XGBoost achieves the highest accuracy (**78.61%**, **54.94% Macro-F1**) at a **~233× smaller model size** (`0.17 MB` vs. `38.71 MB`), but generates more healthy-structure false alarms (**86.58% FPR** vs. **84.03%** for RF and **57.19%** for SVM)
- A live FastAPI + React Digital Twin prototype demonstrates real-time damage detection

---

## 📁 Repository Structure

```
Cloud-Based-Digital-Twin-SHM/
│
├── src/                        # Core ML source code
│   ├── preprocessing/          #   Signal conditioning, feature extraction (288 features × 16 channels)
│   ├── models/                 #   Random Forest, SVM (RBF), XGBoost implementations
│   ├── evaluation/             #   Metrics, Protocol A/B evaluation
│   ├── dataset_analysis/       #   HDF5 inspection, profiling
│   ├── run_phase2_rf_baseline.py
│   └── train_comparative.py
│
├── Development/                # Live Digital Twin Prototype
│   ├── backend/                #   FastAPI server (port 8000) — serves RF model predictions
│   └── dashboard/              #   React + Vite + Tailwind dashboard — 16-channel waveform playback
│
├── results/                    # All verified experimental outputs
│   ├── figures/                #   13 publication-quality figures (fig1–fig13)
│   ├── metrics/                #   JSON/CSV benchmark metrics
│   ├── phase2_rf_baseline/     #   RF model, scaler, baseline results
│   ├── phase3_comparative/     #   RF vs SVM vs XGBoost comparison
│   └── phase4_interpretation/  #   SHAP, Gini, Permutation importance analyses
│
├── docs/                       # Research documentation
│   ├── dissertation/           #   📄 Full dissertation manuscript + Abstract PDF
│   ├── literature_review/      #   Literature review and references
│   ├── methodology/            #   Dataset description, preprocessing, research methodology
│   └── *.md                    #   Research notes, scope, viva preparation
│
├── tests/                      # Unit and integration tests
├── archive/                    # Historical experiments (traceability only)
├── ML_Experiments/             # Feature extraction outputs (.npz)
├── Dataset/                    # Raw HDF5 dataset (excluded from git, ~2.34 GB)
├── References.md               # Full bibliography
├── requirements.txt            # Python dependencies
└── README.md                   # ← You are here
```

---

## 🧪 Dataset

| Property | Value |
|---|---|
| Source | LANL SHM Benchmark — Railway Truss Bridge |
| Format | HDF5 (`Dataset/data_100Hz.h5`, ~2.34 GB) |
| Runs | 50 total (40 train / 10 test under Protocol B) |
| Channels | 16 accelerometers (12 vertical Z-axis, 4 transverse Y-axis) at 100 Hz |
| Features | 18 per channel × 16 channels = **288 features** |
| Classes | Healthy (H), Damaged Severity 1–4 (DS1–DS4) |

> **Note:** The raw dataset file is excluded from GitHub due to size. See [`docs/methodology/Dataset_Description.md`](docs/methodology/Dataset_Description.md) for full details.

---

## 📊 Experimental Results Summary

| Model | Window Accuracy | Macro-F1 | Damaged Recall (TPR) | Healthy FPR | Model Size | Inference (Pipeline) |
|---|---|---|---|---|---|---|
| **Random Forest (ClassBalanced)** | 73.28% | 52.68% | 90.26% | 84.03% | 38.71 MB | 35.47 ms |
| Random Forest (RunBalanced) | 72.92% | 51.45% | 90.35% | 85.94% | 39.66 MB | 35.48 ms |
| SVM (RBF) | 61.97% | 53.63% | 67.64% | **57.19%** | 18.10 MB | 1.71 ms |
| **XGBoost** | **78.61%** | **54.94%** | **97.92%** | 86.58% | **0.17 MB** | **0.36 ms** |

> **Primary model:** **Random Forest (ClassBalanced)** — selected for interpretability, balanced Protocol B validation, and lower healthy-structure false alarms than XGBoost (which misses fewer damaged windows at the cost of a higher FPR). Full metrics are in [`results/phase3_comparative/final_comparison/comparative_summary_table.csv`](results/phase3_comparative/final_comparison/comparative_summary_table.csv).

All figures and detailed metric breakdowns are in [`results/`](results/).

---

## 🤖 Digital Twin Prototype

The prototype pairs a **FastAPI** backend with a **React + Vite + Tailwind** dashboard:

- **16-channel waveform playback** — HTML5 Canvas rendering of real sensor telemetry
- **Live damage predictions** — Random Forest model runs in real-time per 5-second window
- **Run-level diagnostics** — cumulative stats, benchmark comparison modal
- **REST API** — `/api/playback/{run_id}/{window_idx}`, `/api/metrics`, `/api/runs`

### Quick Start

Just run the single startup script from the project root — it handles everything automatically:

```bash
./start.sh
```

This will:
- Create a Python virtual environment (first time only)
- Install backend dependencies (first time only)
- Start the **FastAPI backend** on `http://127.0.0.1:8000`
- Install npm packages (first time only)
- Start the **React dashboard** on `http://localhost:5173`

> Press **Ctrl+C** to stop both servers cleanly.
>
> **Note:** `start.sh` requires `Development/backend/protocol_b_test_telemetry.npz` (excluded from Git due to file size). Ensure this file is present locally before running.

---

## 📄 Documentation

| Document | Location |
|---|---|
| 📘 Full Dissertation Manuscript | [`docs/dissertation/DISSERTATION.md`](docs/dissertation/DISSERTATION.md) |
| 📄 Abstract (PDF) | [`docs/dissertation/Abstract.pdf`](docs/dissertation/Abstract.pdf) |
| 📚 Literature Review | [`docs/literature_review/Literature_Review.md`](docs/literature_review/Literature_Review.md) |
| 🔬 Research Methodology | [`docs/methodology/Research_Methodology.md`](docs/methodology/Research_Methodology.md) |
| 📦 Dataset Description | [`docs/methodology/Dataset_Description.md`](docs/methodology/Dataset_Description.md) |
| 📖 References | [`References.md`](References.md) |

---

## ⚙️ Installation

```bash
# Clone the repository
git clone https://github.com/dear-asutosh/Cloud-Based-Digital-Twin-SHM.git
cd Cloud-Based-Digital-Twin-SHM

# Install Python dependencies
pip install -r requirements.txt
```

---

## 👤 Author

**Asutosh Sahoo**
MCA 3rd Semester | OUTR, Bhubaneswar
Registration No: 25240005
Guide: Dr. Subasish Mohapatra
