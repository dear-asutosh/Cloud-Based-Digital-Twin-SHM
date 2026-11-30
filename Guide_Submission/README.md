# Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest

**Degree:** Master of Computer Applications (MCA) — 3rd Semester Dissertation  
**Author:** Asutosh Sahoo (Regd. No. 25240005)  
**Project Guide:** Dr. Subasish Mohapatra  
**Institution:** Department of Computer Science and Applications, Odisha University of Technology and Research (OUTR), Bhubaneswar  

---

## 1. Research Title

**Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest**

## 2. Introduction

Structural Health Monitoring (SHM) ensures the safety and serviceability of aging civil infrastructure such as railway truss bridges. Combining vibration-based SHM with **Cloud-Based Digital Twin** architectures enables continuous condition assessment from multi-channel accelerometer telemetry. While deep learning methods (e.g., 1D-CNNs) have been widely explored in academic literature, field deployments require **interpretability, low computational overhead, and rigorous leakage-free validation**. This dissertation investigates **Random Forest** (alongside SVM and XGBoost comparators) on 288 domain-engineered vibration features and demonstrates a decoupled cloud-ready Digital Twin software prototype.

## 3. Research Problem

1. **Temporal Data Leakage:** Random window-level train/test splitting in vibration benchmarks leaks autocorrelated adjacent windows, inflating accuracy above 95% and masking true generalization limits.
2. **Operational Confounders & False Alarms:** Live train crossings and excitation shifts alter vibration signatures in healthy bridges, triggering false alarms.
3. **Black-Box Opacity:** Civil engineers need physically interpretable explanations (which sensor axes and spectral bands drive damage predictions) rather than opaque neural representations.

## 4. Research Objectives

1. Condition multi-channel bridge acceleration signals (Butterworth bandpass filtering, transient trimming, temporal windowing) and extract 288 statistical and spectral features across 16 channels.
2. Evaluate **Random Forest** (`ClassBalanced` and `RunBalanced`) as the primary model under a strict physical run-disjoint partition (**Protocol B**).
3. Benchmark Random Forest against **SVM (RBF)** and **XGBoost** on classification metrics, false-alarm behavior, model size, and inference latency.
4. Dissect per-run errors, operational confounders, structural severity gradients, and tri-method feature explainability (Gini, TreeSHAP, Permutation).
5. Build and verify a lightweight two-tier **Cloud-Based Digital Twin Prototype** (FastAPI + React) for telemetry playback and real-time inference.

## 5. Dataset Information

* **Benchmark:** Hell Bridge Test Arena (HBTA), Norway — a full-scale 35-meter steel railway truss bridge (Svendsen et al., 2022).
* **Source File:** `Dataset/data_100Hz.h5` (HDF5, ~2.34 GB, 50 full-scale runs, 16 accelerometer channels at 100 Hz: 12 vertical $z$-axis, 4 transverse $y$-axis). *Excluded from GitHub due to size; documented in [`03_Dataset_and_Methodology/Dataset_Description.md`](03_Dataset_and_Methodology/Dataset_Description.md).*
* **Locked Protocol B Split:**
  * **Training:** 40 physical runs (8 Healthy `UDS`, 32 Damaged `DS1–DS8`) $\rightarrow$ `10,932` windows (50% overlap).
  * **Held-Out Test:** 10 physical runs (2 Healthy, 8 Damaged) $\rightarrow$ `1,370` non-overlapping windows (313 Healthy, 1,057 Damaged).
  * **Zero Leakage:** $\text{Train Runs} \cap \text{Test Runs} = \emptyset$; `StandardScaler` fitted exclusively on training windows.

## 6. Methodology Overview

1. **Signal Conditioning:** Zero-phase 4th-order Butterworth bandpass (`0.5–40 Hz`), `1.0 s` edge trimming, `5.0 s` windows (`500` samples).
2. **Feature Engineering:** 18 features per channel (8 statistical moments, 4 waveform shape indicators, 6 PSD spectral features) $\times$ 16 channels = **288 features**.
3. **Model Evaluation:** Unified benchmarking of `RandomForest_ClassBalanced` (300 trees), `SVM_RBF`, `XGBoost`, and `RandomForest_RunBalanced` using Accuracy, Macro-F1, Recall/Specificity, FPR/FNR, ROC-AUC, PR-AUC, and latency.

## 7. Experimental Phases Completed

* **Phase 1:** Dataset profiling, signal conditioning, 288-feature extraction, and Protocol B isolation.
* **Phase 2:** Random Forest baseline training and verification (`ClassBalanced` & `RunBalanced`).
* **Phase 3:** Unified comparative study (RF vs. SVM RBF vs. XGBoost) and latency/size benchmarking.
* **Phase 4:** Physical-run error dissection, DS4 anomaly discovery, operational confounder audit, and Gini/SHAP/Permutation XAI.
* **Phase 5 & 6:** FastAPI + React Digital Twin prototype implementation, automated quality-gate verification (11 tests / 12 gates), and consolidated audit.

## 8. Important Results

| Model | Accuracy | Macro-F1 | Healthy TNR | Healthy FPR | Damaged TPR | ROC-AUC | Pipeline Latency | Model Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (`ClassBalanced`)** | 73.28% | 52.68% | 15.97% | 84.03% | 90.26% | 0.4521 | 35.47 ms | 38.71 MB |
| **SVM (`RBF`)** | 61.97% | 53.63% | **42.81%** | **57.19%** | 67.64% | **0.5848** | 1.71 ms | 18.10 MB |
| **XGBoost** | **78.61%** | **54.94%** | 13.42% | 86.58% | **97.92%** | 0.5216 | **0.36 ms** | **0.17 MB** |

* **DS4 Clamped-Bearing Anomaly:** Run `MVS_P2_DS4_SM_Y_01` accounts for **60.19%** of RF false negatives because bearing clamping stiffened the joint and suppressed lateral vibrations below baseline.
* **Transverse & Spectral Primacy:** Transverse ($Y$-axis) channels (25% of sensors) command **36.60%** of Gini importance; spectral features command **45.93%** (top consensus feature: `AG05-y_spectral_spread`).
* **Run-Level Majority Voting:** Achieves **70.0% run accuracy** (7/10 runs: 7 damaged correct, DS4 tied, both healthy runs false-alarmed), demonstrating that uncalibrated majority voting alone does not suppress operational false alarms.
* **Methodology & Scope Notes:** See [`05_Experimental_Results/MODEL_COMPARISON_METHODOLOGY_NOTES.md`](05_Experimental_Results/MODEL_COMPARISON_METHODOLOGY_NOTES.md) for the class-weighting asymmetry note (`XGBoost` unweighted vs. balanced `Random Forest` and `SVM`), [`05_Experimental_Results/phase5_rf_optimization/comparison_with_baseline.md`](05_Experimental_Results/phase5_rf_optimization/comparison_with_baseline.md) for the supplementary RF optimization & dataset-adjustment ablation (confirming the original `RandomForest_ClassBalanced` remains primary), and [`01_Project_Overview/PROPOSED_ABSTRACT_CORRECTIONS.md`](01_Project_Overview/PROPOSED_ABSTRACT_CORRECTIONS.md) for the KNN scope note awaiting guide approval.

## 9. Digital Twin Prototype Overview

Located in [`06_Digital_Twin_Prototype/`](06_Digital_Twin_Prototype/README.md), the prototype pairs a **FastAPI** backend serving the locked Random Forest model, training `StandardScaler`, and 1,370-window Protocol B telemetry slice (`protocol_b_test_telemetry.npz`) with a **React + Vite + Tailwind** dashboard featuring 16-channel HTML5 Canvas waveform playback, live damage verdicts, and cumulative run diagnostics.

## 10. Technology Stack

* **ML & Signal Processing:** Python 3.10+, NumPy, SciPy, pandas, h5py, scikit-learn, XGBoost, joblib, Matplotlib, Seaborn.
* **Prototype Backend:** FastAPI, Uvicorn, Pydantic.
* **Prototype Frontend:** React 18, Vite, Tailwind CSS, HTML5 Canvas.

## 11. Repository Structure

```text
Guide_Submission/
├── README.md
├── .gitignore
├── 01_Project_Overview/          # Approved Abstract.pdf & Project_Scope.md
├── 02_Literature_Review/         # Literature_Review.md & References.md
├── 03_Dataset_and_Methodology/   # Dataset_Description.md, Data_Preprocessing.md, Research_Methodology.md
├── 04_Implementation/            # Modular src/, tests/, requirements.txt, execution_instructions.md
├── 05_Experimental_Results/      # Model_Comparison.md, MODEL_COMPARISON_METHODOLOGY_NOTES.md,
│                                 # Evaluation_Metrics/ (Phases 1–4), Figures/
├── 06_Digital_Twin_Prototype/    # FastAPI backend (with model/scaler/telemetry), React frontend, Phase 5 report
└── 07_Project_Status/            # Work_Completed.md & Final_Validation_Report.md
```

## 12. Execution Instructions

* **Prototype Demo:** See [`06_Digital_Twin_Prototype/README.md`](06_Digital_Twin_Prototype/README.md) to launch the FastAPI backend (`uvicorn main:app --host 127.0.0.1 --port 8000`) and React dashboard (`npm run dev`).
* **ML Pipeline & Tests:** See [`04_Implementation/execution_instructions.md`](04_Implementation/execution_instructions.md).

## 13. Current Project Status

All technical phases (Phases 1–5: data pipeline, RF baseline, comparative ML study, XAI/error analysis, and Digital Twin prototype, plus final prototype validation) are **completed and verified**. Final dissertation manuscript compilation and viva preparation are **in progress**. See [`07_Project_Status/Work_Completed.md`](07_Project_Status/Work_Completed.md).

## 14. Limitations and Remaining Work

* **Single Held-Out Run per Damage State:** Test partition contains $N=1$ physical run per condition, with operational mode confounded across the two healthy runs.
* **Healthy False-Alarm Rate:** High window-level FPR under train crossings requires calibrated thresholding or operational-mode gating in future work.
* **Prototype Scope:** Uses recorded-window replay rather than live IoT DAQ hardware or 3D finite-element simulation.
* **Remaining Academic Work:** Final thesis manuscript compilation and viva defense.

