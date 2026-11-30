# Project Status Report (`Work_Completed.md`)

**Research Title:** Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest  
**Author:** Asutosh Sahoo (MCA, Regd. No. 25240005)  
**Project Guide:** Dr. Subasish Mohapatra  
**Status Date:** November 29, 2026  

---

## Completed

All core research, experimental benchmarking, explainability analysis, and software prototype milestones (Phases 1–5 and final prototype validation) have been implemented and verified in the development repository:

1. **Literature Review & Scope Finalization:**
   * Reviewed foundational cloud digital-twin SHM literature (Dang et al., 2022) and HBTA benchmark studies (Svendsen et al., 2022).
   * Finalized dissertation abstract (`01_Project_Overview/Abstract.pdf`) and locked experimental scope around Random Forest, SVM (RBF), and XGBoost (excluding 1D-CNN and KNN).
2. **Dataset Profiling & Leakage-Free Preprocessing (Phase 1):**
   * Profiled `Dataset/data_100Hz.h5` (50 physical runs, 16 accelerometer channels, 100 Hz).
   * Implemented zero-phase 4th-order Butterworth bandpass filtering (`0.5–40 Hz`), `1.0 s` transient trimming, `5.0 s` windowing, and 288-dimensional statistical/spectral feature extraction (`04_Implementation/source/src/preprocessing/`).
   * Established **Protocol B** run-disjoint split (40 train runs = 10,932 windows; 10 held-out test runs = 1,370 windows) with zero run overlap and training-only `StandardScaler`.
3. **Primary Random Forest Baseline (Phase 2):**
   * Trained and verified `RandomForest_ClassBalanced` (73.28% window accuracy, 52.68% Macro-F1, 90.26% damaged recall) and `RandomForest_RunBalanced` (72.92% accuracy, 51.45% Macro-F1).
4. **Comparative Machine Learning Benchmark (Phase 3):**
   * Implemented unified evaluation runner (`src/train_comparative.py`, `src/evaluation/metrics.py`) comparing Random Forest against SVM RBF (61.97% accuracy, 53.63% Macro-F1, 0.5848 ROC-AUC) and XGBoost (78.61% accuracy, 54.94% Macro-F1, 97.92% damaged recall, 0.36 ms pipeline latency).
5. **Physical-Structural Interpretation & XAI (Phase 4):**
   * Completed per-run error dissection (identifying the DS4 clamped-bearing anomaly accounting for 60.19% of RF misses).
   * Completed operational confounder audit (quiet vs. train-crossing false alarms) and severity tier analysis (`DS1–DS4` vs. `DS5–DS8`).
   * Completed tri-method Random Forest feature importance (Gini, TreeSHAP, Permutation) confirming transverse ($Y$-axis) and spectral feature primacy, plus SVM RKHS margin analysis.
6. **Cloud-Based Digital Twin Prototype & Audit (Phases 5–6):**
   * Built FastAPI inference & telemetry-playback microservice (`06_Digital_Twin_Prototype/backend/`) and Vite/React/Tailwind dashboard (`06_Digital_Twin_Prototype/frontend/`).
   * Verified 12 quality gates across 11 automated tests (`tests/test_phase5_prototype.py`) and clean frontend production build (`npm run build`) in the development repository.

---

## In Progress

1. **Final Dissertation Manuscript Compilation:**
   * Compiling Chapters 1–7, formatting mathematical equations, inserting verified figures/tables, and completing front-matter certificates/declarations per the internal manuscript checklist.

---

## Planned

1. **Manuscript Finalization & Viva Defense:**
   * Final proofreading, plagiarism clearance, and submission of the bound MCA dissertation and defense presentation.
2. **Future Research Extensions (Post-Dissertation Scope):**
   * Calibrated Bayesian evidence accumulation and operational-mode gating (e.g., train-passage detection) to reduce false alarms on healthy runs.
   * Live IoT data acquisition (DAQ) integration and remote cloud deployment (beyond local recorded-window replay).
   * Physics-informed or multi-bridge transfer validation.

---

> **Scope Note:** This submission repository contains exclusively the core supervised machine learning study (Random Forest, SVM RBF, XGBoost), Phase 4 interpretation/error analysis, and the Digital Twin prototype. Any earlier exploratory unsupervised/semi-supervised experiments remain archived in the separate development repository outside this submission.


---

## Additional Experiment: Controlled Random Forest Hyperparameter Optimization (`phase5_rf_optimization`)

* **Scope:** Supplementary, non-destructive `RandomizedSearchCV` (`n_iter=40`, `5`-fold `StratifiedGroupKFold` grouped by physical run ID) on the 40 training runs (`10,932` windows) optimizing Macro-F1.
* **Best CV Candidate:** `n_estimators=300`, `max_depth=None`, `min_samples_split=5`, `min_samples_leaf=1`, `max_features="sqrt"`, `class_weight="balanced"` (without compounded `sample_weight`), achieving `48.25% ± 6.16%` grouped-CV Macro-F1.
* **Independent Held-Out Test Results (`1,370` windows, `10` runs):**
  * Accuracy: `73.21%` (vs. Original Baseline `73.28%`)
  * Macro-F1: `52.79%` (vs. Original Baseline `52.68%`)
  * Healthy Recall: `16.29%` (vs. Original Baseline `15.97%`)
  * Damaged Recall: `90.07%` (vs. Original Baseline `90.26%`)
  * ROC-AUC: `0.4484` (vs. Original Baseline `0.4521`)
* **Decision:** Improvement is marginal/negligible (`+0.11` pp Macro-F1, `-0.07` pp Accuracy, `-0.0037` ROC-AUC). The **original RF baseline remains the primary model**, and the Digital Twin prototype was not modified.
* **Artifacts:** Saved separately in `05_Experimental_Results/phase5_rf_optimization/` and `04_Implementation/outputs/phase5_rf_optimization/rf_optimized_protocol_b.joblib`, verified by `04_Implementation/source/tests/test_phase5_rf_optimization.py` (5/5 passing).
* **Training-Only Dataset Adjustment Ablation (`dataset_adjustment_ablation.json`):** Evaluated 1:1 random undersampling, confounder-matched undersampling (`quiet` vs. `train_passing`, `4,208` windows), SMOTE 1:1 oversampling, and 5-fold CV OOF threshold calibration (`th = 0.41`) strictly on the 40 training runs. Confounder-matched undersampling doubled held-out Healthy Recall (`15.97%` $\rightarrow$ `33.87%` at `th = 0.50`, `23.32%` at `th = 0.41`), but reduced Damaged Recall (`90.26%` $\rightarrow$ `61.59%` / `80.98%`) and Macro-F1 (`52.68%` $\rightarrow$ `46.84%` / `52.19%`; `ROC-AUC = 0.4284`), confirming a fundamental feature-space trade-off and retaining the original `RandomForest_ClassBalanced` as the primary Digital Twin model.
