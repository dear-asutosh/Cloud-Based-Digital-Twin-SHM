# Deliverable D: Methodology Roadmap (Revised Scope)

**Project Title:** Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest  
**Student:** Asutosh Sahoo (MCA 3rd Semester, Regd. No. 25240005)  
**Project Guide:** Dr. Subasish Mohapatra  
**Status:** **PHASE 2 COMPLETED — REVISED PHASE 3 ROADMAP**  
**Revision Date:** November 14, 2026  

---

## 1. End-to-End Experimental Workflow

The dissertation methodology follows a clean, sequential, 6-stage engineering roadmap designed to be scientifically rigorous, computationally reproducible, and straightforward to defend in a viva.

```
+-------------------------------------------------------------------------------+
| STAGE 1: Dataset Finalization & Signal Preprocessing                         |
| • Hell Bridge Test Arena benchmark (50 runs, 16 accelerometer channels)       |
| • Butterworth bandpass filter (0.5 - 40.0 Hz), 1s transient trimming, 5s wins |
| • Status: COMPLETED & VERIFIED                                                |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| STAGE 2: Domain Feature Engineering & Verification                            |
| • Extract 18 features per channel (8 time moments, 4 shape, 6 spectral)       |
| • Concatenate into 288-dimensional tabular feature vector per window         |
| • Pre-compute and cache into results/features/ (Zero NaN/Inf verified)         |
| • Status: COMPLETED & VERIFIED                                                |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| STAGE 3: Random Forest Baseline Verification (PHASE 2)                        |
| • Primary Model: Random Forest (300 trees, max_features='sqrt')               |
| • Evaluated both RandomForest_ClassBalanced and RandomForest_RunBalanced     |
| • Exact decimal reproduction of Protocol B historical results (0.000000% err) |
| • Status: COMPLETED & PRESERVED in results/phase2_rf_baseline/                |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| STAGE 4: Revised Three-Model Comparative Study (PHASE 3)                      |
| • Primary Research Model: Random Forest (Preserved from Phase 2)              |
| • Comparative Model 1: Support Vector Machine (RBF kernel, StandardScaler)    |
| • Comparative Model 2: XGBoost (Hist gradient boosted trees, early stopping)  |
| • Excluded: 1D-CNN and KNN explicitly outside final comparative scope         |
| • Unified runner evaluating all 3 models on locked Protocol B partition       |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| STAGE 5: Multi-Metric Comparative Analysis & Interpretation                   |
| • Evaluate Accuracy, Precision (Macro), Recall (Macro), Macro-F1 score        |
| • Analyze Confusion Matrices, False Positive Rate (FPR), False Negative Rate  |
| • Confounder audit: False alarms under quiet vs. train-crossing conditions    |
| • Computational benchmarking: Training time, load time, latency, model size   |
| • Random Forest Gini feature importance across axes and spectral types        |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| STAGE 6: Lightweight Cloud Prototype Demonstration (Optional Post-Benchmark)  |
| • Python FastAPI / Flask model serving endpoint in Development/backend/       |
| • Clean web dashboard in Development/dashboard/ visualizing bridge status     |
+-------------------------------------------------------------------------------+
```

---

## 2. Detailed Breakdown of Each Methodology Stage

### Stage 1: Dataset Finalization & Signal Preprocessing
- **Objective:** Condition raw multi-channel accelerometer signals and convert them into standardized temporal segments.
- **Why It Matters:** Raw vibration signals from field accelerometers contain sensor DC bias, low-frequency drift, and high-frequency noise.
- **Procedure:**
  1. Load 16 active channels from `Dataset/data_100Hz.h5` (12 vertical $z$, 4 transverse $y$).
  2. Apply a zero-phase 4th-order digital Butterworth bandpass filter ($0.5\text{ Hz} \le f \le 40.0\text{ Hz}$).
  3. Trim $1.0\text{ s}$ from the beginning and end of each run to eliminate filter startup transients.
  4. Segment continuous data into $5.0\text{-second}$ windows ($500\text{ samples}$ at $100\text{ Hz}$).
- **Status:** **COMPLETED & VERIFIED** in `src/preprocessing/signal_preprocessing.py`.

### Stage 2: Domain Feature Engineering
- **Objective:** Convert high-dimensional time series ($500\text{ samples} \times 16\text{ channels} = 8,000\text{ values}$) into an explainable 288-dimensional tabular feature vector per window.
- **Why It Matters:** Conventional machine learning algorithms (Random Forest, SVM, XGBoost) require fixed-length feature vectors. Feature engineering captures structural physics (amplitude, shape, frequency shift) directly.
- **Features Extracted per Channel (18):**
  - Mean, Standard Deviation, RMS, Variance, Skewness, Kurtosis, Peak, Peak-to-Peak.
  - Crest Factor, Shape Factor, Impulse Factor, Clearance Factor.
  - Dominant Frequency, Spectral Centroid, Spectral Spread, Total Energy, Band Energy Ratio (0.5–15 Hz vs Total), Spectral Entropy.
- **Status:** **COMPLETED & VERIFIED** in `src/preprocessing/feature_extraction.py`. Caches stored in `results/features/` and verified with identical MD5 checksums.

### Stage 3: Random Forest Baseline Verification (Phase 2 Completed)
- **Objective:** Verify, execute, and reproduce the primary Random Forest baseline on the locked Protocol B benchmark.
- **Outcomes Achieved:**
  - Reproduced historical baseline metrics with 100% numerical match (0.000000000000% discrepancy).
  - Evaluated both `RandomForest_ClassBalanced` and `RandomForest_RunBalanced`.
  - Reconciled all historical window counts: 10,932 training windows (40 runs @ 50% stride) and 1,370 test windows (10 runs @ 0% stride).
  - Measured computational latency under warm-up regimes: single-window latency $= 38.30\text{ ms}$, batch latency $= 32.0\text{ microseconds}$ per window.
  - Extracted feature importances: Transverse channels accounted for $34.83\%$ of importance; spectral features represented the top 4 ranks.
- **Status:** **COMPLETED & LOCKED** in `results/phase2_rf_baseline/`.

### Stage 4: Revised Three-Model Comparative Study (Phase 3 Roadmap)
- **Objective:** Benchmark the primary Random Forest model against Support Vector Machine (SVM) and XGBoost on the locked Protocol B partition.
- **Model Suite Details:**
  1. **Random Forest (RF) — Primary Research Model:**
     - Preserved directly from Phase 2.
     - 300 estimators, `max_features='sqrt'`, unconstrained depth.
     - Evaluated with both Class-Balanced and Run-Balanced weighting.
  2. **Support Vector Machine (SVM) — Comparative Model 1:**
     - `SVC` with Radial Basis Function (RBF) kernel.
     - Hyperparameters: $C=1.0$, $\gamma=\text{'scale'}$, `probability=True`.
     - Feature standardization: `StandardScaler` fitted strictly on training partition features and applied out-of-sample to test features.
  3. **XGBoost (XGB) — Comparative Model 2:**
     - Histogram-based gradient boosted decision trees (`hist` tree method).
     - Hyperparameters: `learning_rate=0.05`, `max_depth=6`, `n_estimators=400`, `subsample=0.8`, `colsample_bytree=0.8`.
     - Early stopping: Strictly group-isolated inner validation split drawn exclusively from the 40 training runs. The 10 independent test runs must never be seen during validation.
  4. **Excluded Models:**
     - **1D-CNN:** PyTorch deep learning baseline excluded from comparative experiments; source files preserved.
     - **KNN:** Excluded due to prohibitive inference latency ($>10,900$ distance calculations per window).

### Stage 5: Multi-Metric Comparative Analysis & Interpretation
- **Objective:** Compare the three models across all operational dimensions:
  - **Accuracy:** Overall proportion of correct classifications.
  - **Precision (Macro):** Purity of damage and healthy classifications.
  - **Recall (Macro):** Sensitivity to structural defects.
  - **Macro-F1 Score:** Harmonic balance across imbalanced classes.
  - **False Positive Rate (FPR):** False alarm rate on healthy structures ($\text{FP} / (\text{TN} + \text{FP})$).
  - **False Negative Rate (FNR):** Miss rate on damaged structures ($\text{FN} / (\text{TP} + \text{FN})$).
  - **Operational Confounder Audit:** False alarms during quiet conditions vs. heavy train-crossing dynamic amplification.
  - **Computational Efficiency:** Training time, deserialization speed, single-window latency, batch latency, and disk artifact size.

### Stage 6: Lightweight Prototype Demonstration (Optional Post-Benchmark)
- **Objective:** Demonstrate the "Cloud-Based Digital Twinning" aspect via a lightweight data-driven prototype.
- **Architecture:**
  - Python model serving script in `Development/backend/` accepting vibration feature payloads.
  - Simple browser dashboard in `Development/dashboard/` showing bridge health status (Green = Normal, Red = Alert) and sensor telemetry.

---

## 3. Revised Phase 3 Implementation Steps

The implementation of Phase 3 will follow this structured sequence upon approval:

```mermaid
flowchart LR
    Step1["Step 1: Inspect & Standardize
    - Validate RF implementation
    - Standardize XGBoost runner
    - Verify group-isolated early stopping"]
    
    Step2["Step 2: Implement SVM
    - Create src/models/svm_model.py
    - RBF kernel with StandardScaler
    - Support sample weights & proba"]
    
    Step3["Step 3: Unified Runner
    - Create unified Phase 3 runner
    - Execute on locked Protocol B
    - Train RF, SVM, and XGBoost"]
    
    Step4["Step 4: Comparative Reporting
    - Tabulate multi-metric comparisons
    - Measure latency & model sizes
    - Generate comparative figures"]
    
    Step1 --> Step2 --> Step3 --> Step4
```

1. **Step 1:** Inspect and standardize existing Random Forest and XGBoost code, verifying that XGBoost's early stopping uses only inner training folds.
2. **Step 2:** Implement `src/models/svm_model.py` with RBF kernel and training-only standardization.
3. **Step 3:** Create a unified comparative benchmark execution script (`src/run_comparative_benchmark.py` or `ML_Experiments/supervised/run_phase3_comparative.py`) that executes all three models on the locked Protocol B partition.
4. **Step 4:** Record all metrics, confusion matrices, latency measurements, and model sizes into a new results directory `results/phase3_comparative/`.
5. **Step 5:** Generate comparative publication figures (ROC/PR curves, grouped performance bars, latency vs. accuracy tradeoffs).
6. **Step 6:** Compile a comprehensive Phase 3 Comparative Experiment Report.
