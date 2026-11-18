# Deliverable A: Repository Audit Report

**Project Title:** Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest  
**Student:** Asutosh Sahoo (MCA 3rd Semester, Regd. No. 25240005)  
**Project Guide:** Dr. Subasish Mohapatra  
**Date:** November 13, 2026  
**Audit Purpose:** Evaluate the existing codebase against the approved research abstract, eliminate scope drift and architectural over-complication, and restructure the repository into a clean, explainable software engineering layout.

---

## 1. Executive Summary of Audit Findings

Prior to this audit, the repository had undergone significant scope drift:
1. **Scope Over-Complication:** An over-engineered semi-supervised self-training protocol (Phase 7) had emerged, involving 90 multi-seed cross-validation runs, dynamic pseudo-label registries, complex double-balancing mathematics, and Brier reliability diagnostics. While theoretically intricate, this drifted completely away from the approved MCA dissertation abstract.
2. **Missing Comparison Algorithms:** The abstract specifically requires comparing **Random Forest** (primary proposed model) against **Support Vector Machine (SVM)**, **K-Nearest Neighbors (KNN)**, and **XGBoost**. In the existing codebase, SVM and KNN had not yet been implemented as conventional supervised classifiers.
3. **Empty Scaffolding:** Several empty directories (`Development/backend/`, `Development/dashboard/`, `Development/database/`, `Development/digital_twin/`, `Reports/`) existed without documentation or code, implying unnecessary microservice complexity.
4. **Outdated Root Documentation:** `README.md` discussed discarded research directions (Z24 bridge, semi-supervised self-training), and `requirements.txt` was completely empty.

### Corrective Action Taken
A non-destructive, reversible restructuring was performed:
- **Zero Data Loss:** Raw dataset files (`Dataset/data_100Hz.h5`, 2.4 GB) and pre-extracted feature caches (`.npz`, 1.2 GB) were 100% preserved.
- **Safe Archival:** All out-of-scope Phase 6 (unsupervised) and Phase 7 (semi-supervised self-training) code and 17 technical reports were moved into `archive/`.
- **Modular Refactoring:** Clean, explainable source modules were organized under `src/` (`dataset_analysis/`, `preprocessing/`, `models/`, `evaluation/`).
- **Dependencies & Documentation:** `requirements.txt` was populated with verified packages, and `README.md` was rewritten to mirror the approved abstract.

---

## 2. Component-by-Component Classification Matrix

Each existing asset was inspected and classified into one of four categories:
- **KEEP:** Directly supports the approved research abstract.
- **SIMPLIFY:** Valuable asset, but stripped of unnecessary wrappers or abstractions.
- **REMOVE / ARCHIVE:** Irrelevant or out-of-scope; safely archived without deletion.
- **OPTIONAL:** Potentially useful later (e.g., lightweight dashboard prototype, CNN baseline).

| Component Path | Previous Role | Audit Classification | Justification & Action Taken |
| :--- | :--- | :---: | :--- |
| `Dataset/data_100Hz.h5` | Raw HDF5 benchmark (2.4 GB, 50 runs) | **KEEP** | Core empirical vibration dataset from full-scale Hell Bridge. Essential for all experiments. |
| `Research/` (2 PDFs) | Reference paper (Dang et al., 2021) & Survey | **KEEP** | Authoritative academic literature and citation sources. |
| `Documents/` (2 files) | Approved Abstract (`Abstract.pdf`, `abstract.odt`) | **KEEP** | Authoritative definition of MCA research scope and university requirements. |
| `ML_Experiments/preprocessing/signal_preprocessing.py` | Butterworth filter, trimming, windowing | **KEEP** | Implements standard vibration signal conditioning. Moved to `src/preprocessing/`. |
| `ML_Experiments/preprocessing/feature_extraction.py` | Extracts 18 features per channel (288 total) | **KEEP** | Implements the statistical and frequency-domain feature extraction required by the abstract. Moved to `src/preprocessing/`. |
| `ML_Experiments/preprocessing/data_loader.py` | Loads dataset, cache, and split definitions | **SIMPLIFY** | Preserved core cache loading and metadata lookups; isolated out complex Phase 7 budget splitters. Moved to `src/preprocessing/`. |
| `ML_Experiments/dataset_analysis/` (3 scripts) | Inspects HDF5 schema, generates run metadata | **KEEP** | Essential for dataset profiling and viva defense. Moved to `src/dataset_analysis/`. |
| `ML_Experiments/supervised/random_forest.py` | Primary Random Forest classifier | **KEEP** | The primary proposed model of the dissertation. Moved to `src/models/`. |
| `ML_Experiments/supervised/xgboost_model.py` | Comparison XGBoost classifier | **KEEP** | One of the 3 required comparison models. Moved to `src/models/`. |
| `ML_Experiments/supervised/cnn_1d.py` | PyTorch 1D-CNN baseline | **OPTIONAL** | Optional deep learning comparison from Dang et al. (2021). Moved to `src/models/`. |
| `src/models/svm_model.py` & `knn_model.py` | Conventional ML comparison models | **PENDING** | Required by abstract. Slated for implementation in the experimental phase. |
| `src/evaluation/metrics.py` | Standardized evaluation module | **SIMPLIFY** | Created clean module evaluating Accuracy, Precision, Recall, Macro-F1, and Latency. |
| `ML_Experiments/unsupervised/` (5 files) | Isolation Forest & One-Class SVM | **ARCHIVE** | Unsupervised anomaly detection is outside the abstract. Archived to `archive/unsupervised_phase6/`. |
| `ML_Experiments/semi_supervised/` (`self_training.py`) | 90-run pseudo-label self-training protocol | **ARCHIVE** | Semi-supervised learning is outside the abstract. Archived to `archive/semi_supervised_phase7/`. |
| `ML_Experiments/outputs/processed/` (2 `.npz` files) | Pre-extracted 288-feature caches (1.2 GB) | **KEEP** | Saves hours of re-computation. Linked into `results/features/`. |
| `ML_Experiments/outputs/metrics/` (metadata files) | Run metadata CSV and summary JSON | **KEEP** | Ground truth run profiles. Copied to `results/metrics/`. |
| `ML_Experiments/outputs/reports/` (24 markdown files) | Historical reports (17 from Phase 7) | **ARCHIVE** | Phase 7 and Phase 6 reports archived to `archive/`; core baseline reports retained. |
| `Development/` (`backend/`, `dashboard/`) | Empty scaffolding | **OPTIONAL** | Retained as clean placeholder directories with `.gitkeep` for future lightweight visualization. |
| `Development/` (`database/`, `digital_twin/`) | Empty scaffolding | **REMOVE** | Suggested unnecessary microservice/3D digital twin complexity. Safely deleted. |
| `requirements.txt` | Empty dependency file | **SIMPLIFY** | Populated with verified packages (`numpy`, `pandas`, `scipy`, `scikit-learn`, `xgboost`, `h5py`, `matplotlib`, `torch`). |
| `README.md` | Outdated planning document | **REWRITE** | Rewritten cleanly to present project title, abstract, student/guide info, and instructions. |

---

## 3. Structural Comparison: Before vs. After

### Before Restructuring (Disorganized & Fragmented)
```
Cloud-Based-Digital-Twin-SHM/
├── Dataset/ (data_100Hz.h5)
├── Development/ (4 empty folders: backend, dashboard, database, digital_twin)
├── Documents/ (Abstract.pdf, abstract.odt)
├── ML_Experiments/
│   ├── dataset_analysis/
│   ├── preprocessing/
│   ├── semi_supervised/        <-- Unnecessary Phase 7 research drift
│   ├── supervised/
│   ├── unsupervised/           <-- Unnecessary Phase 6 research drift
│   └── outputs/ (24 reports, scattered figures, redundant model checkpoints)
├── Reports/ (empty)
├── Research/ (PDFs)
├── info.md
├── README.md (outdated)
├── References.md
└── requirements.txt (empty)
```

### After Restructuring (Clean, Modular & Aligned)
```
Cloud-Based-Digital-Twin-SHM/
├── README.md                          # Clear, updated overview aligned with Abstract
├── requirements.txt                   # Verified Python dependencies
├── info.md                            # Directory organization map
├── References.md                      # Academic bibliography & literature notes
│
├── Documents/                         # Student's MCA Abstract & presentation docs
├── Research/                          # Literature foundation (Dang et al., 2021)
├── Dataset/                           # Raw experimental benchmark (2.4 GB HDF5)
│
├── src/                               # Clean, explainable source code
│   ├── dataset_analysis/              # HDF5 inspection & run metadata extraction
│   ├── preprocessing/                 # Signal conditioning & 288-feature extraction
│   ├── models/                        # Random Forest (Primary), XGBoost, CNN (Optional)
│   └── evaluation/                    # Unified metrics: Acc, Prec, Rec, F1, Latency
│
├── results/                           # Experimental outputs, figures, and metrics
│   ├── features/                      # Cached feature arrays (288 features)
│   ├── metrics/                       # Run metadata and evaluation tables
│   ├── figures/                       # Dataset & model comparison plots
│   └── models/                        # Serialized model checkpoints (.joblib)
│
├── docs/                              # Student guides, viva notes, and audit reports
│   ├── 01_repository_audit_report.md
│   ├── 02_final_research_scope.md
│   ├── 03_dataset_readiness_report.md
│   ├── 04_methodology_roadmap.md
│   ├── 05_learning_and_viva_notes.md
│   └── 06_project_readiness_checklist.md
│
├── Development/                       # Lightweight prototype scaffolding (optional)
│   ├── backend/                       # Python API serving
│   └── dashboard/                     # Web dashboard interface
│
└── archive/                           # Safely preserved out-of-scope explorations
    ├── unsupervised_phase6/           # Isolation Forest & One-Class SVM
    ├── semi_supervised_phase7/        # Self-training & pseudo-labeling scripts
    └── phase7_reports/                # Archived phase 7 technical notes
```

---

## 4. Reversibility and Data Integrity Guarantee
- No raw dataset records were modified or deleted.
- Pre-extracted features remain completely intact.
- Git history has been preserved without destructive rebases.
- Every archived component can be restored instantly from `archive/` if ever needed.

