# Deliverable B: Final Research Scope (Revised Scope)

**Project Title:** Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest  
**Student:** Asutosh Sahoo (MCA 3rd Semester, Regd. No. 25240005)  
**Project Guide:** Dr. Subasish Mohapatra  
**Status:** **FORMALLY REVISED & LOCKED (PHASE 2 COMPLETED)**  
**Revision Date:** November 14, 2026  

---

## 1. Executive Research Scope Statement

This dissertation investigates the application of **conventional, physically explainable machine learning**, with an explicit, primary focus on **Random Forest**, for vibration-based structural health monitoring (SHM) and binary damage detection in civil infrastructure.

Following the successful completion and verification of the Phase 2 baseline experiments (`results/phase2_rf_baseline/`), the experimental methodology has been formally finalized around a **three-model traditional machine learning study**:
1. **Primary Research Model:** Random Forest Classifier (evaluating both Class-Balanced and Run-Balanced weighting strategies).
2. **Comparative Model 1:** Support Vector Machine (SVM) with Radial Basis Function (RBF) kernel.
3. **Comparative Model 2:** XGBoost Classifier (Gradient Boosted Decision Trees).

### Explicit Exclusions
- **1D Convolutional Neural Network (1D-CNN):** Outside the final comparative experimental scope.
- **K-Nearest Neighbors (KNN):** Excluded from the final experimental scope.

All existing source code, historical checkpoints, and earlier exploratory files remain preserved in the repository for auditability and academic integrity.

---

## 2. The Civil Engineering & Computing Problem

### The Engineering Challenge
Civil transportation structures (such as steel railway truss bridges) suffer progressive mechanical degradation from dynamic cyclic traffic loading, environmental thermal cycles, and corrosion. Timely, non-destructive damage detection is essential to prevent catastrophic structural collapse. While recent academic literature has proposed complex deep learning models (e.g., 1D-CNNs, Autoencoders), practical field deployments face serious challenges:
- High computational demand and power consumption during continuous inference.
- Total lack of physical explainability ("black-box" decision surfaces).
- Vulnerability to operational confounders such as train-crossing dynamic amplification.
- Impracticality for lightweight cloud-fog digital twin microservices.

### The Research Questions
1. How reliably can **Random Forest**, operating on 288 physically interpretable statistical and spectral vibration features, perform binary structural damage detection under a strict, leak-free physical run partition?
2. How does Random Forest compare against **SVM (RBF kernel)** and **XGBoost** in terms of damage sensitivity (Recall), false-alarm tendencies on healthy structures (False Positive Rate), Macro-F1, training speed, and per-window inference latency?
3. What is the impact of operational confounders (such as live train crossings) on the false-positive rate across traditional ML models?
4. Can Random Forest provide actionable structural physical insights through Gini feature importances across sensor axes and spectral metrics?

---

## 3. Reference Paper Treatment

The foundational reference paper for this dissertation is:
> **Hung V. Dang, Mallik Tatipamula, and Huan X. Nguyen**, *"Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning,"* IEEE Transactions on Industrial Informatics, Vol. 18, No. 6, pp. 3820–3830, June 2022.

### Academic Role in This Dissertation
The reference paper is retained in the literature review as academic context and background. However:
- **No Direct CNN Replication:** We are not attempting to reproduce Dang et al.'s specific 1D-CNN architecture or train it as a primary model.
- **No 92% Accuracy Target:** Dang et al. reported $92.6\%$ accuracy on a laboratory-scale model bridge and the Nam O Bridge under different experimental and environmental conditions. We do not attempt to replicate this metric on the full-scale Hell Bridge Test Arena benchmark.
- **No Superiority Claims:** We do not claim direct empirical superiority over Dang et al.'s results.
- **Literature Boundary:** The reference paper provides theoretical background for cloud digital twinning concepts, not an implementation mandate.

---

## 4. Locked Experimental Configuration (Protocol B)

To guarantee scientific validity and prevent any form of data snooping or leakage, all models must adhere strictly to the verified **Protocol B** configuration:

```
+----------------------------------------------------------------------------------------------------+
|                                    LOCKED EXPERIMENTAL CONFIGURATION                               |
+--------------------------+-------------------------------------------------------------------------+
| Parameter                | Specification                                                           |
+--------------------------+-------------------------------------------------------------------------+
| Dataset                  | Hell Bridge Test Arena (HBTA), Norway (50 full-scale test runs)         |
| Primary Task             | Binary Classification: Healthy (UDS) vs. Damaged (DS1–DS8)              |
| Feature Representation   | 288 domain-engineered features (16 channels x 18 features per window)   |
| Preprocessing            | 4th-order Butterworth bandpass (0.5–40 Hz), 1.0s trim, 5.0s window     |
| Training Partition       | 40 physical runs (10,932 windows @ 50% stride: 2,104 UDS, 8,828 DS)     |
| Test Partition           | 10 held-out runs (1,370 non-overlapping windows: 313 UDS, 1,057 DS)     |
| Run Isolation            | Strict zero-overlap: Train Runs ∩ Test Runs = ∅                        |
| Preprocessing Fit        | StandardScaler fitted EXCLUSIVELY on training features                  |
| Test Set Integrity       | Zero test-set hyperparameter tuning; strictly out-of-sample evaluation  |
+--------------------------+-------------------------------------------------------------------------+
```

---

## 5. Model Selection & Scope Definition

### 5.1 Primary Research Model: Random Forest
- **Implementation:** `src/models/random_forest.py`
- **Configuration:** 300 estimators, `max_features='sqrt'` ($m = 17$ features per split), Gini impurity, unconstrained depth, `random_state=42`.
- **Weighting Schemes Evaluated:**
  - `RandomForest_ClassBalanced`: Inversely weights classes based on global window frequency.
  - `RandomForest_RunBalanced`: Inversely weights each sample by both class prevalence and physical run window count, ensuring equal contribution per physical run.
- **Phase 2 Status:** **VERIFIED & PRESERVED** in `results/phase2_rf_baseline/`.

### 5.2 Comparative Model 1: Support Vector Machine (SVM)
- **Implementation:** `src/models/svm_model.py` (Phase 3)
- **Configuration:** `SVC` with Radial Basis Function (RBF) kernel, $C=1.0$, $\gamma=\text{'scale'}$, probability estimation enabled (`probability=True`).
- **Standardization:** Mandatory `StandardScaler` fitted strictly on training data.
- **Rationale:** Standard maximum-margin non-linear comparator for 288-dimensional tabular data.

### 5.3 Comparative Model 2: XGBoost
- **Implementation:** `src/models/xgboost_model.py` (Standardized in Phase 3)
- **Configuration:** `XGBClassifier` with histogram tree method (`hist`), `learning_rate=0.05`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8`.
- **Early Stopping Standard:** Early stopping must utilize group-isolated inner validation folds drawn strictly from the 40 training runs. The independent test set must **never** be used as an `eval_set` for early stopping.
- **Rationale:** Premier gradient-boosted decision tree ensemble for tabular benchmarks.

### 5.4 Explicitly Excluded Models (Justification & Handling)
1. **1D-CNN (PyTorch ConvNet):**
   - *Reason for Exclusion:* High computational footprint, black-box decision mechanism, and excessive parameter count for tabular statistical features.
   - *Handling:* Source files in `src/models/cnn_1d.py` and historical checkpoints in `ML_Experiments/outputs/models/` remain safely preserved for historical reference, but will not be trained, tuned, or benchmarked in the final experiments.
2. **K-Nearest Neighbors (KNN):**
   - *Reason for Exclusion:* Prohibitive inference latency. Predicting a single window requires computing Euclidean distances across all 10,932 288-dimensional training vectors ($O(N \cdot D)$ complexity), which is too slow for real-time edge/cloud digital twin processing.
   - *Handling:* Will not be implemented or benchmarked in Phase 3.

---

## 6. Summary Scope Boundary Table

| Component | Status | Location in Codebase | Role & Rationale |
| :--- | :---: | :--- | :--- |
| **Vibration Signal Conditioning** | **LOCKED** | `src/preprocessing/signal_preprocessing.py` | Butterworth bandpass (0.5–40 Hz), 1s transient trimming, 5s windowing. |
| **288 Tabular Domain Features** | **LOCKED** | `src/preprocessing/feature_extraction.py` | 18 statistical & spectral parameters across 16 channels. |
| **Protocol B Feature Caches** | **LOCKED** | `results/features/` | Bitwise-verified training (10,932) and test (1,370) caches. |
| **Random Forest Classifier** | **PRIMARY** | `src/models/random_forest.py` | Primary research model; Phase 2 baseline verified. |
| **Support Vector Machine (RBF)** | **COMPARATOR 1** | `src/models/svm_model.py` | Core traditional maximum-margin comparator (Phase 3). |
| **XGBoost Classifier** | **COMPARATOR 2** | `src/models/xgboost_model.py` | Core gradient-boosted tree comparator (Phase 3). |
| **Standardized Metrics Framework** | **LOCKED** | `src/evaluation/metrics.py` | Accuracy, Macro-F1, Precision, Recall, FPR, FNR, Latency. |
| **1D-CNN Deep Learning Model** | **EXCLUDED** | `src/models/cnn_1d.py` | Excluded from comparative experiments; preserved in codebase. |
| **K-Nearest Neighbors (KNN)** | **EXCLUDED** | *None* | Excluded due to prohibitive $O(N \cdot D)$ inference latency. |
| **Lightweight Prototype Dashboard** | **OPTIONAL** | `Development/dashboard/` | Demonstrates cloud digital twin visualization post-benchmark. |
| **Full 3D CAD/BIM Digital Twin** | **EXCLUDED** | *None* | Outside MCA project scope; unnecessary complexity. |
| **Semi-Supervised Pseudo-Labeling** | **EXCLUDED** | `archive/semi_supervised_phase7/` | Research scope drift; safely archived. |
