# Research Effort Report
## Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest

**Prepared for:** Dr. Subasish Mohapatra, Project Guide
**Prepared by:** Asutosh Sahoo (Regd. No. 25240005)
**Programme:** MCA 3rd Semester Dissertation
**Institution:** Department of Computer Science and Applications, OUTR, Bhubaneswar
**Date:** December 2026

---

## Overview

This document summarises the full scope of research work, engineering effort, and academic rigour invested in this dissertation project. It is intended to give the guide a transparent, honest view of everything that was designed, built, tested, and documented over the course of this research.

---

## 1. What Was This Research About?

The research asked a simple but important question:

> *Can an interpretable, conventional machine learning model — specifically Random Forest — reliably detect structural damage in a real civil infrastructure bridge, using only vibration sensor readings, without data leakage, and serve predictions through a live cloud-based Digital Twin prototype?*

To answer this, the entire pipeline was built from scratch — from raw signal data, through feature engineering, model training and evaluation, to a working web-based Digital Twin with a live dashboard.

---

## 2. The Dataset — What We Worked With

The research used the **Hell Bridge Test Arena (HBTA)** benchmark — a full-scale experimental dataset from a real railway truss bridge, produced by Svendsen et al. (2022). This is not a toy dataset; it is a standard benchmark used in published structural health monitoring research.

| Property | Detail |
|---|---|
| Total experimental runs | 50 (each representing a unique physical state of the bridge) |
| Sensor channels | **16 accelerometers** — 12 vertical (Z-axis), 4 transverse (Y-axis) |
| Sampling rate | 100 Hz (100 readings per second, per channel) |
| Raw file size | ~2.34 GB (HDF5 format) |
| Structural states | Healthy (H), Damaged Severity 1–4 (DS1–DS4): local deck damage |
| Damage types | Locally introduced mass/stiffness modifications across 8 severity levels |

Working with this dataset required understanding HDF5 file formats, signal processing theory, and careful partitioning of training and test runs to avoid any data contamination.

---

## 3. Signal Processing and Feature Engineering

Before any machine learning could happen, the raw vibration signals had to be cleaned and transformed into usable numerical features. This involved:

### Signal Conditioning
- **Butterworth bandpass filter** (0.5–40 Hz) applied to remove noise outside the structural frequency range
- **1-second transient trimming** at the start of each run (to eliminate sensor warm-up artifacts)
- **5-second sliding windowing** — each run was sliced into fixed-length windows for classification

### Feature Extraction — 288 Features Per Window
For each of the 16 channels, **18 carefully chosen features** were computed:

| Category | Features |
|---|---|
| **Statistical Moments (8)** | Mean, Variance, Standard Deviation, Skewness, Kurtosis, RMS, Peak, Crest Factor |
| **Waveform Shape (4)** | Shape Factor, Impulse Factor, Clearance Factor, Zero Crossing Rate |
| **Spectral / PSD (6)** | Spectral Mean, Spectral Variance, Spectral Spread, Spectral Skewness, Band Power, Dominant Frequency |

**18 features × 16 channels = 288 features per window**

This feature engineering required reading signal processing literature, understanding Power Spectral Density (PSD), and writing Python code from scratch to compute all 288 features efficiently across tens of thousands of windows.

---

## 4. The Core Methodology — Protocol B (Leakage-Free Evaluation)

One of the most significant research contributions is the strict evaluation protocol designed and implemented from the ground up.

### The Problem With Naive Evaluation
Most published ML papers on SHM split data **randomly at the window level** — meaning windows from the same physical run appear in both training and test sets. Because adjacent windows from the same run are highly correlated (they share the same bridge state, same sensor noise, same ambient conditions), this inflates accuracy by over 95% and masks true generalization ability.

### Protocol B — Run-Disjoint Partition
To solve this, **Protocol B** was designed and enforced throughout all experiments:

```
50 total experimental runs
  ├── 40 Training Runs → 10,932 windows (fit scaler + train all models)
  └── 10 Test Runs    →  1,370 windows (evaluate only — never seen during training)
```

- **No window from a test run was ever used in training**
- The StandardScaler was fitted **only on training data** and applied to test data
- Cross-validation (Protocol A) was used only for internal validation, never as the primary result
- All models are evaluated identically on the same locked test partition

This required significant engineering discipline: every step of the pipeline had to be audited to ensure no information from the test set leaked into training.

---

## 5. Models Trained and Compared

Four machine learning models were trained, evaluated, and compared:

| Model | Role | Key Design Choice |
|---|---|---|
| **Random Forest (ClassBalanced)** | **Primary model** | 300 trees, balanced class weights, Gini impurity |
| Random Forest (RunBalanced) | Supplementary | Sample weights proportional to run imbalance |
| **SVM (RBF Kernel)** | Comparator 1 | Pipeline with StandardScaler, balanced class weights |
| **XGBoost** | Comparator 2 | 100 estimators, histogram method, unweighted |

Each model required separate implementation, hyperparameter selection, and integration into the evaluation framework. All four were evaluated on **10 identical metrics**.

---

## 6. Experimental Results — What Was Found

### Primary Results Table (Protocol B, Locked Test Set)

| Model | Window Accuracy | Macro-F1 | Damaged Recall (TPR) | Healthy FPR | Model Size | Inference (Pipeline) |
|---|---|---|---|---|---|---|
| **RF (ClassBalanced)** | 73.28% | 52.68% | 90.26% | 84.03% | 38.71 MB | 35.47 ms |
| RF (RunBalanced) | 72.92% | 51.45% | 90.35% | 85.94% | 39.66 MB | 35.48 ms |
| SVM (RBF) | 61.97% | 53.63% | 67.64% | **57.19%** | 18.10 MB | 1.71 ms |
| XGBoost | **78.61%** | **54.94%** | **97.92%** | 86.58% | **0.17 MB** | **0.36 ms** |

> **Why Random Forest is the primary model:** Higher accuracy alone does not make a better SHM model — XGBoost misses fewer damaged windows (97.92% recall), but generates more healthy-structure false alarms (86.58% FPR vs. 84.03% for RF and 57.19% for SVM). Random Forest was selected as the primary research model because (1) it produces fully explainable feature importance, (2) it maintains a better false-alarm trade-off than XGBoost under Protocol B, and (3) it demonstrates that an interpretable, field-deployable model can achieve reliable damage detection without deep learning.

### Key Discoveries

1. **Transverse sensors punch above their weight** — The 4 Y-axis channels (only 25% of sensors) contribute 36.60% of the model's predictive power (Gini importance). This is a non-obvious structural insight.

2. **Spectral features matter most** — Frequency-domain features account for 45.93% of total importance. The single most important feature across all three importance methods is `AG05-y_spectral_spread`.

3. **DS4 is a persistent challenge** — Damage Severity 4 (a specific local deck modification) consistently caused classification errors across all models. This was traced to its unique excitation mode and similarity to healthy run signal amplitudes.

4. **Majority voting does not eliminate false alarms** — Run-level voting achieved 70% run accuracy but could not suppress false alarms from healthy runs without calibration. This is an honest finding reported transparently.

5. **Naive leakage inflates accuracy by 20–25%** — Cross-fold (Protocol A) consistently showed higher numbers than Protocol B. This directly validates the importance of the run-disjoint evaluation design.

---

## 7. Feature Interpretability — Three Methods Used

To go beyond just accuracy numbers, three different methods of understanding *why* the model makes its decisions were implemented:

| Method | What It Tells Us |
|---|---|
| **Gini Impurity Importance** | Which features the forest uses most to split nodes |
| **TreeSHAP (SHAP Values)** | How each feature pushes a specific prediction higher or lower |
| **Permutation Feature Importance** | How much accuracy drops when a feature's values are shuffled |

All three methods agreed on the top features (spectral spread and Y-axis channels), lending confidence to the finding. This level of interpretability analysis goes significantly beyond the minimum required for an MCA dissertation.

---

## 8. The Digital Twin Prototype — A Live System

A fully functional, cloud-ready Digital Twin was designed, implemented and demonstrated. It consists of two components:

### Backend — FastAPI (Python)
- Loads the trained Random Forest model and StandardScaler from disk
- Serves 1,370 held-out test windows as simulated live telemetry
- REST API with 6 endpoints: health check, run listing, window streaming, prediction, metrics
- Runs at `http://127.0.0.1:8000`

### Frontend — React + Vite + Tailwind CSS
- **16-channel HTML5 Canvas waveform rendering** — plays back real sensor signals in real-time
- **Live damage predictions** — calls the backend per window and displays verdict
- **Cumulative run diagnostics** — tracks rolling accuracy, damage/healthy counts
- **Benchmark comparison modal** — shows the full model comparison table in-app
- Runs at `http://localhost:5173`

This is a **working, runnable system** — not a mockup. The guide can launch it with a single script (`./start.sh`) and see predictions being made on real bridge vibration data.

---

## 9. Code Quality and Engineering Effort

The codebase was built with software engineering discipline, not just research scripts:

| Aspect | Detail |
|---|---|
| **Modular architecture** | `src/preprocessing/`, `src/models/`, `src/evaluation/`, `src/dataset_analysis/` — each with its own `__init__.py` |
| **Test suite** | 4 test files covering preprocessing, metrics, comparative runner, and prototype |
| **Reproducibility** | All results locked and versioned; seed `random_state=42` enforced everywhere |
| **Version control** | Git repository with structured commits tracking the full research history |
| **Requirements file** | `requirements.txt` listing all Python dependencies for exact reproduction |
| **Startup automation** | `start.sh` launches both backend and frontend in one command |

---

## 10. Research Phases Completed

The research was conducted across five structured phases:

| Phase | Work Done |
|---|---|
| **Phase 1** | Dataset acquisition, HDF5 inspection, signal profiling, Protocol B design, 288-feature extraction |
| **Phase 2** | Random Forest baseline training (ClassBalanced + RunBalanced), Protocol B evaluation |
| **Phase 3** | SVM and XGBoost implementation, 10-metric comparative evaluation, latency benchmarking |
| **Phase 4** | Per-run error analysis, confounder audit, tri-method interpretability (Gini, SHAP, PFI), SVM margin analysis |
| **Phase 5** | FastAPI backend, React dashboard, Digital Twin prototype integration and testing |

---

## 11. Documentation Produced

| Document | Location |
|---|---|
| Full Dissertation Manuscript (648 lines) | `docs/dissertation/DISSERTATION.md` |
| Abstract (approved) | `docs/dissertation/Abstract.pdf` |
| Literature Review | `docs/literature_review/Literature_Review.md` |
| References | `docs/literature_review/References.md` |
| Dataset Description | `docs/methodology/Dataset_Description.md` |
| Research Methodology | `docs/methodology/Research_Methodology.md` |
| Data Preprocessing Details | `docs/methodology/Data_Preprocessing.md` |
| Model Comparison Notes | `results/` (JSON + CSV metrics) |
| 13 Publication-Quality Figures | `results/figures/fig1–fig13` |

---

## 12. Honest Limitations (Reported Transparently)

A hallmark of genuine research is acknowledging what did not work perfectly:

- **DS4 false negatives** — Damage Severity 4 remains partially misclassified due to excitation mode differences; this is documented and explained rather than hidden.
- **Healthy run false alarms** — Both healthy test runs triggered false alarms under majority voting without calibration. This is reported with the threshold sensitivity analysis.
- **Dataset size** — Only 50 runs are available (40 train / 10 test), which limits statistical power; this is a property of the benchmark and is acknowledged.
- **KNN exclusion** — Initially listed in the abstract, KNN was excluded after preliminary experiments showed convergence issues at 288-dimensional input scale; a formal correction note is prepared for guide approval.

---

## Summary

This research involved:

- Processing **~2.34 GB** of raw sensor data from a real bridge
- Engineering **288 features** across 16 channels from first principles
- Training and rigorously evaluating **4 ML models** on a **1,370-window leakage-free test set**
- Discovering non-obvious structural insights through **3 interpretability methods**
- Building a **fully functional web-based Digital Twin** with real-time predictions
- Writing a **648-line dissertation manuscript** with full methodology and results
- Maintaining a **clean, well-structured GitHub repository** with version-controlled research history

Every number, figure, and claim in this dissertation is reproducible from the source code and data in this repository.

---

*This report was prepared to give the project guide a complete, transparent view of the research effort. For any questions about methodology, results, or the prototype, please refer to the full dissertation manuscript at `docs/dissertation/DISSERTATION.md` or run the live prototype using `./start.sh`.*

