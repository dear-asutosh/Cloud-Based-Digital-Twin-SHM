# Phase 3 — Step 2: SVM (RBF) Implementation and Validation Report

**Project Title:** Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest  
**Student:** Asutosh Sahoo (MCA 3rd Semester, Regd. No. 25240005)  
**Project Guide:** Dr. Subasish Mohapatra  
**Date:** November 14, 2026  
**Experimental Stage:** Phase 3 — Comparative Model Development (Comparative Model 1: SVM with RBF Kernel)  

---

## 1. Executive Summary

In accordance with the locked research scope, Support Vector Machine (SVM) with a Radial Basis Function (RBF) kernel has been implemented and validated as **Comparative Model 1** alongside the primary **Random Forest** model and **XGBoost** (Comparative Model 2). All deep learning (1D-CNN) and instance-based (KNN) models remain strictly excluded.

This milestone establishes:
1. A leakage-proof `sklearn.pipeline.Pipeline` integrating `StandardScaler` and `sklearn.svm.SVC`.
2. Initial locked hyperparameters: RBF kernel, $C = 1.0$, $\gamma = \text{'scale'}$, and `class_weight = 'balanced'`.
3. 100% empirical verification of data integrity on Protocol B (10,932 training windows vs. 1,370 test windows, 0 overlapping physical runs).
4. Continuous decision scoring via `decision_function()` for threshold-independent ranking metrics (ROC-AUC and PR-AUC) without introducing probability calibration overhead.
5. Strict output isolation under `results/phase3_comparative/`, preserving all historical Phase 2 Random Forest artifacts.

---

## 2. Model Architecture and Implementation Details

The implementation resides in [`src/models/svm_model.py`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/src/models/svm_model.py).

### 2.1 Pipeline Design and Leakage Prevention
To guarantee that no statistical parameters from the independent test set contaminate feature normalization, the model is constructed as a two-stage scikit-learn `Pipeline`:

```python
Pipeline(steps=[
    ('scaler', StandardScaler()),
    ('svm', SVC(
        C=1.0,
        kernel='rbf',
        gamma='scale',
        class_weight='balanced',
        probability=False,
        random_state=42
    ))
])
```

- **Fitting Principle:** `pipeline.fit(X_train, y_train)` fits the `StandardScaler` strictly on the training partition. When `pipeline.predict(X_test)` or `pipeline.decision_function(X_test)` is called, the test samples are transformed using only the training means and variances.
- **Empirical Scaler Check:** The maximum absolute difference between the raw training feature mean ($\mu_{\text{train}}$) and the fitted scaler mean (`scaler.mean_`) was verified to be **$0.00 \times 10^0$**, proving strict adherence to isolation.

### 2.2 Decision Function vs. Probability Calibration
- Default `probability=False` was maintained. Fitting Platt scaling probabilities via 5-fold internal cross-validation is computationally expensive for large datasets ($N = 10,932$) and unnecessary for ranking evaluation.
- `predict_decision_scores()` computes the signed distance of each sample to the separating hyperplane. Positive scores indicate damage (`Class 1`), while negative scores indicate healthy state (`Class 0`).
- These continuous decision scores were used directly to compute ROC-AUC and Precision-Recall AUC (PR-AUC).

### 2.3 Modular Interface
The module provides six standardized functions:
- `build_svm_pipeline(C=1.0, gamma='scale', class_weight='balanced', probability=False, random_state=42)`
- `train_svm(pipeline, X_train, y_train, sample_weight=None)`
- `predict_svm(pipeline, X)`
- `predict_decision_scores(pipeline, X)`
- `save_svm(pipeline, filepath)`
- `load_svm(filepath)`

---

## 3. Data Integrity and Protocol Verification

Prior to model training, the dataset partitions were validated against the locked Protocol B specifications:

| Parameter | Protocol B Specification | Observed Value | Verification Status |
|---|---|---|---|
| **Training Physical Runs** | 40 runs | 40 runs | **VERIFIED** |
| **Independent Test Runs** | 10 runs | 10 runs | **VERIFIED** |
| **Physical Run Overlap** | $\emptyset$ (0 runs) | 0 runs | **VERIFIED** (Disjoint) |
| **Training Matrix Dimensions** | $10,932 \times 288$ | $10,932 \times 288$ | **VERIFIED** |
| **Test Matrix Dimensions** | $1,370 \times 288$ | $1,370 \times 288$ | **VERIFIED** |
| **Feature Quality** | No NaN / No Inf | 0 NaN, 0 Inf | **VERIFIED** |
| **Training Class Balance** | Healthy: 2,104 / Damaged: 8,828 | Healthy: 2,104 / Damaged: 8,828 | **VERIFIED** (19.2% Healthy) |
| **Test Class Balance** | Healthy: 313 / Damaged: 1,057 | Healthy: 313 / Damaged: 1,057 | **VERIFIED** (22.8% Healthy) |
| **Label Encoding** | 0 = Healthy, 1 = Damaged | 0 = Healthy, 1 = Damaged | **VERIFIED** |

---

## 4. Experimental Results and Benchmarks

The model was trained on the 40 training runs and evaluated on the locked 10-run test set using [`src/models/validate_svm.py`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/src/models/validate_svm.py).

### 4.1 Classification Performance

| Metric | SVM (RBF) Initial Result | Interpretation |
|---|---|---|
| **Accuracy** | **61.97%** (849 / 1,370) | Global classification accuracy on non-overlapping test windows |
| **Macro Precision** | **54.06%** | Unweighted average of Healthy and Damaged precision |
| **Macro Recall** | **55.23%** | Unweighted average of Healthy and Damaged recall |
| **Macro-F1 Score** | **53.63%** | Balanced harmonic mean across both classes |
| **Healthy (Class 0) Precision** | **28.15%** | 134 true healthy / (134 true healthy + 179 false alarms) |
| **Healthy (Class 0) Recall** | **42.81%** | 134 true healthy detected out of 313 ground truth healthy |
| **Healthy (Class 0) F1** | **33.97%** | Healthy detection harmonic score |
| **Damaged (Class 1) Precision** | **79.98%** | 715 true damaged / (715 true damaged + 179 false alarms) |
| **Damaged (Class 1) Recall** | **67.64%** | 715 true damaged detected out of 1,057 ground truth damaged |
| **Damaged (Class 1) F1** | **73.30%** | Damaged detection harmonic score |
| **False Positive Rate (FPR)** | **57.19%** (179 / 313) | False alarm rate on healthy structural state |
| **False Negative Rate (FNR)** | **32.36%** (342 / 1,057) | Missed detection rate on damaged structural state |
| **ROC-AUC (Decision Function)** | **0.5848** | Discriminative capacity across continuous thresholds |
| **PR-AUC (Decision Function)** | **0.8196** | Area under the precision-recall curve for the minority damage class |

### 4.2 Confusion Matrix

$$\begin{pmatrix} \text{TN}=134 & \text{FP}=179 \\ \text{FN}=342 & \text{TP}=715 \end{pmatrix}$$

- **True Negatives (TN):** 134 correctly identified healthy windows.
- **False Positives (FP):** 179 healthy windows falsely flagged as damaged (False Alarms).
- **False Negatives (FN):** 342 damaged windows misclassified as healthy (Missed Detections).
- **True Positives (TP):** 715 correctly identified damaged windows.

A visualization of this confusion matrix has been generated and saved to [`results/phase3_comparative/figures/svm_confusion_matrix.png`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/phase3_comparative/figures/svm_confusion_matrix.png).

---

## 5. Computational Efficiency Benchmarks

Benchmarks were measured on an Intel 12-logical-core x86_64 workstation running Linux 7.0 and Python 3.14.4:

| Benchmark Dimension | Measurement | Practical Significance |
|---|---|---|
| **Training Duration** | **10.06 seconds** | Fast convergence for 10,932 samples with 288 dimensions |
| **Model Size on Disk** | **18.10 MB** | Lightweight .joblib artifact suitable for edge/cloud deployment |
| **Model Load Time** | **3.7 ms** (0.0037 s) | Near-instantaneous cold-start deserialization |
| **Single-Window Latency (Mean)** | **1.482 ms** | Measured over 200 repeated warm-up inference calls |
| **Single-Window Latency (Median)** | **1.466 ms** | Highly deterministic execution time |
| **Batch Inference Latency (Total)** | **1,577.51 ms** | Total processing time for all 1,370 test windows |
| **Batch Latency per Window** | **1.152 ms/window** | Throughput of ~868 windows/second |

> [!NOTE]
> In an operational Digital Twin SHM setup running at 100 Hz with 500-sample windows (5.0 seconds of physical data per window), an inference latency of **1.48 ms per window** represents just **0.03%** of the physical window acquisition time, easily satisfying soft real-time constraints for automated monitoring.

---

## 6. Serialization and Reproducibility Verification

1. The trained pipeline was saved to `results/phase3_comparative/models/svm_rbf_protocol_b.joblib`.
2. The model was reloaded from disk into a separate Python instance.
3. Predictions were generated on the full test set ($N = 1,370$) using both the in-memory pipeline and the reloaded pipeline.
4. **Result:** `np.array_equal(in_memory_preds, loaded_preds) == True`. Zero prediction drift occurred across serialization cycles.

---

## 7. Comparative Context: SVM vs. Phase 2 Random Forest Baseline

A critical research objective is to examine how SVM compares with the verified Phase 2 Random Forest baseline on the same locked Protocol B test partition:

| Metric | Random Forest (ClassBalanced) | Random Forest (RunBalanced) | SVM (RBF, Initial $C=1.0$) |
|---|:---:|:---:|:---:|
| **Window Accuracy** | **73.28%** | 72.92% | **61.97%** |
| **Macro-F1** | 52.68% | 51.45% | **53.63%** |
| **Healthy Recall (True Negative Rate)** | 15.97% (50/313) | 14.06% (44/313) | **42.81% (134/313)** |
| **Healthy False Positive Rate (FPR)** | 84.03% (263/313) | 85.94% (269/313) | **57.19% (179/313)** |
| **Damaged Recall (True Positive Rate)** | **90.26%** (954/1057) | **90.35%** (955/1057) | 67.64% (715/1057) |
| **Damaged Miss Rate (FNR)** | **9.74%** (103/1057) | **9.65%** (102/1057) | 32.36% (342/1057) |
| **Training Time** | 2.50 s | 2.52 s | 10.06 s |
| **Single-Window Latency** | 26.26 ms | 26.04 ms | **1.48 ms** |
| **Model Artifact Size** | 38.71 MB | 39.66 MB | **18.10 MB** |

### 7.1 Analytical Observations and Scientific Nuances
1. **Accuracy Paradox:** Random Forest achieves higher overall accuracy (73.28% vs. 61.97%) predominantly because the test partition is imbalanced (77.2% Damaged windows). Because RF is heavily biased toward predicting the majority Damaged class (predicting Damaged 88.8% of the time), its high accuracy masks an alarming failure to identify healthy structures.
2. **False Alarm Trade-off:** SVM achieves a significantly lower false-alarm rate (57.19% vs. 84.03%), correctly identifying **134 healthy windows** compared to only **50** identified by Random Forest.
3. **Missed Damage Trade-off:** Conversely, SVM suffers from a much higher missed damage rate (32.36% FNR vs. 9.74% FNR for RF). In life-critical civil infrastructure monitoring, missing a true damaged state is typically penalized more heavily than false alarms.
4. **Latency and Size:** SVM demonstrates a **$17.7\times$ faster single-window inference latency** (1.48 ms vs. 26.26 ms) and half the model artifact size (18.10 MB vs. 38.71 MB) compared to the 300-tree Random Forest ensemble.
5. **Macro-F1 Equivalence:** Despite the discrepancy in raw accuracy, Macro-F1 across both models is remarkably close (**53.63% for SVM** vs. **52.68% for RF ClassBalanced**), demonstrating why multi-metric evaluation is vital.

---

## 8. Limitations and Scope Boundaries

1. **No Hyperparameter Tuning:** This evaluation was strictly conducted using default parameters ($C=1.0$, $\gamma=\text{'scale'}$). Systematic tuning of $C$ and $\gamma$ on an inner group-isolated validation split may further improve SVM's margin boundaries.
2. **Support Vector Density:** The RBF kernel creates a substantial support vector count across the 10,932 training windows, leading to an 18 MB model artifact.
3. **Run-Level Aggregation:** Results presented are window-level. Run-level majority voting will be aggregated in the unified comparative runner.

---

## 9. Artifact and Directory Inventory

All outputs are saved strictly under `results/phase3_comparative/`:
- **Model:** [`results/phase3_comparative/models/svm_rbf_protocol_b.joblib`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/phase3_comparative/models/svm_rbf_protocol_b.joblib)
- **Metrics JSON:** [`results/phase3_comparative/metrics/svm_metrics.json`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/phase3_comparative/metrics/svm_metrics.json)
- **Configuration JSON:** [`results/phase3_comparative/config/svm_config.json`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/phase3_comparative/config/svm_config.json)
- **Figure:** [`results/phase3_comparative/figures/svm_confusion_matrix.png`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/phase3_comparative/figures/svm_confusion_matrix.png)
- **Documentation:** [`docs/12_svm_implementation_report.md`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/docs/12_svm_implementation_report.md)

---

## 10. Recommended Next Step

With Step 2 (SVM Implementation and Initial Experiment) successfully verified:
- Proceed to **Step 3 — Inspect and Standardize XGBoost** (`src/models/xgboost_model.py`), verifying its binary classification configuration, group-isolated early stopping validation split, and serialization before executing the unified comparative runner.

