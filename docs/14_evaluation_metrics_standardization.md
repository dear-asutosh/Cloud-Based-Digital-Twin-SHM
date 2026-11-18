# Phase 3 — Step 4: Evaluation Metrics Standardization Report

**Project Title:** Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest  
**Student:** Asutosh Sahoo (MCA 3rd Semester, Regd. No. 25240005)  
**Project Guide:** Dr. Subasish Mohapatra  
**Date:** November 14, 2026  
**Experimental Stage:** Phase 3 — Comparative Model Development (Step 4: Unified Evaluation Framework)  

---

## 1. Executive Summary

To establish an academically rigorous, unbiased, and mathematically consistent comparison among the three locked research models:
1. **Random Forest** (Primary Research Baseline)
2. **Support Vector Machine with RBF Kernel** (Comparative Model 1)
3. **XGBoost** (Comparative Model 2)

the evaluation module [`src/evaluation/metrics.py`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/src/evaluation/metrics.py) has been standardized. 

This framework resolves interface differences, enforces locked class conventions, validates score inputs across heterogeneous estimators (probabilities vs. continuous decision functions), and guarantees 100% backward compatibility with all historical Phase 2 and Phase 3 experimental artifacts.

---

## 2. Standardized Class Conventions and Operational Definitions

In Structural Health Monitoring (SHM) on the Hell Bridge Test Arena (HBTA), binary damage detection is formulated as:

- **Class 0 (Negative Class):** Healthy / Undamaged State (`UDS`).
- **Class 1 (Positive Class):** Damaged State (`DS1` through `DS8`).

### 2.1 Confusion Matrix Matrix Layout
All confusion matrices are standardized to the canonical $2 \times 2$ format:

$$\mathbf{CM} = \begin{pmatrix} \text{TN} & \text{FP} \\ \text{FN} & \text{TP} \end{pmatrix}$$

- **True Negative (TN):** A healthy bridge window correctly classified as Healthy.
- **False Positive (FP) [False Alarm]:** A healthy bridge window incorrectly classified as Damaged.
- **False Negative (FN) [Missed Damage]:** A damaged bridge window incorrectly classified as Healthy.
- **True Positive (TP) [Detected Damage]:** A damaged bridge window correctly classified as Damaged.

### 2.2 Operational and Classification Metric Formulas

| Metric | Mathematical Formula | SHM Operational Meaning |
|---|:---:|---|
| **Accuracy** | $\frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}}$ | Global proportion of correct window assessments |
| **Healthy Precision** | $\frac{\text{TN}}{\text{TN} + \text{FN}}$ | Reliability of a "Healthy" classification |
| **Healthy Recall (TNR / Specificity)** | $\frac{\text{TN}}{\text{TN} + \text{FP}}$ | Ability to confirm undamaged structural health |
| **Healthy False Positive Rate (FPR)** | $\frac{\text{FP}}{\text{TN} + \text{FP}} = 1 - \text{TNR}$ | **False Alarm Rate** on healthy structures |
| **Damaged Precision** | $\frac{\text{TP}}{\text{TP} + \text{FP}}$ | Reliability of a "Damaged" alarm |
| **Damaged Recall (TPR / Sensitivity)** | $\frac{\text{TP}}{\text{TP} + \text{FN}}$ | **Damage Detection Rate** (Life-critical sensitivity) |
| **Damaged False Negative Rate (FNR)** | $\frac{\text{FN}}{\text{TP} + \text{FN}} = 1 - \text{TPR}$ | **Miss Rate** on damaged structures |
| **Macro Precision** | $\frac{\text{Prec}_0 + \text{Prec}_1}{2}$ | Unweighted precision across both classes |
| **Macro Recall** | $\frac{\text{Rec}_0 + \text{Rec}_1}{2}$ | Unweighted recall across both classes |
| **Macro-F1 Score** | $\frac{\text{F1}_0 + \text{F1}_1}{2}$ | Unweighted harmonic balance across both classes |
| **ROC-AUC** | $\int_0^1 \text{TPR}(t) \, d(\text{FPR}(t))$ | Threshold-free rank-ordering capacity |
| **PR-AUC** | $\int_0^1 \text{Prec}(r) \, dr$ | Area under precision-recall curve for positive class |

---

## 3. Score-Input Compatibility and Invariance

Different model families produce fundamentally different continuous outputs:

1. **Random Forest:** `model.predict_proba(X)` outputs a 2D matrix of shape $(N, 2)$ representing empirical tree voting frequencies in $[0, 1]$.
2. **SVM (RBF):** With `probability=False` (to eliminate 5-fold internal Platt calibration cost), `model.decision_function(X)` outputs a 1D array of unconstrained real-valued signed distances to the separating hyperplane in $(-\infty, +\infty)$.
3. **XGBoost:** `model.predict_proba(X)` outputs a 2D matrix of shape $(N, 2)$ representing logistic-sigmoid probabilities in $[0, 1]$.

### 3.1 Standardized Score Ingestion Engine
`validate_evaluation_inputs()` handles all representations without requiring external pre-formatting:
- **If 2D array $(N, K)$ with $K \ge 2$:** Column 1 (index 1) is automatically extracted as the positive-class confidence score $s_i = P(y_i = 1 | \mathbf{x}_i)$.
- **If 1D array $(N,)$:** Ingested directly as continuous decision scores or probabilities.
- **Continuous Score Requirement:** Discrete binary predictions $\{0, 1\}$ are strictly rejected for ranking calculations; continuous confidence values are mandatory to prevent degenerate staircase ROC/PR curves.
- **Safety Validations:** Asserts zero NaNs, zero Infs, strictly matching 1D label dimensions, and positive-class alignment.

---

## 4. Automated Unit Testing and Validation

A zero-dependency unit test suite was implemented in [`tests/test_metrics.py`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/tests/test_metrics.py) using Python's standard library `unittest`.

### 4.1 Test Suite Results
All 10 test cases passed with 100% compliance:

```text
Ran 10 tests in 16.235s

OK
```

| Test Case | Objective | Input / Condition | Result |
|---|---|---|:---:|
| `test_perfect_predictions` | Boundary Check | $y_{\text{true}} = y_{\text{pred}}$, scores well-separated | Acc=1.0, F1=1.0, FPR=0.0, FNR=0.0, ROC=1.0, PR=1.0 | **PASSED** |
| `test_completely_inverted_predictions` | Boundary Check | $y_{\text{true}} = 1 - y_{\text{pred}}$, scores inverted | Acc=0.0, F1=0.0, FPR=1.0, FNR=1.0, ROC=0.0 | **PASSED** |
| `test_missing_predicted_class_all_ones` | Edge Case | Model predicts only Damaged (Class 1) | $\text{TN}=0, \text{FP}=2, \text{FPR}=1.0$, Zero-division protected | **PASSED** |
| `test_missing_predicted_class_all_zeros` | Edge Case | Model predicts only Healthy (Class 0) | $\text{TP}=0, \text{FN}=3, \text{FNR}=1.0$, Zero-division protected | **PASSED** |
| `test_continuous_score_2d_and_1d_equiv` | Invariance Check | 2D matrix vs. 1D positive column | Identical ROC-AUC and PR-AUC to 6 decimal places | **PASSED** |
| `test_svm_decision_scores_support` | Compatibility Check | Negative & positive signed distance scores | Matches scikit-learn reference implementation | **PASSED** |
| `test_error_handling_mismatches_and_nans`| Robustness Check | Dimension mismatch, NaN labels, Inf scores | Raises explicit `ValueError` with descriptive message | **PASSED** |
| `test_historical_compatibility_rf_baseline`| Historical Check | Phase 2 RF ClassBalanced artifact on test set | **100% exact numerical match** with Phase 2 report | **PASSED** |
| `test_historical_compatibility_svm_model` | Historical Check | Phase 3 SVM RBF artifact on test set | **100% exact numerical match** with Step 2 report | **PASSED** |
| `test_historical_compatibility_xgb_model` | Historical Check | Phase 3 XGBoost artifact on test set | **100% exact numerical match** with Step 3 report | **PASSED** |

---

## 5. Historical Compatibility Verification

The standardized `evaluate_model()` function was executed against the serialized model artifacts and locked test set ($N = 1,370$). The outputs were verified against the historical JSON files:

### 5.1 Verification Matrix

| Model | Metric | Historical JSON Record | Standardized Evaluator | Status |
|---|---|:---:|:---:|:---:|
| **Random Forest (ClassBalanced)** | Accuracy | $73.2847\%$ | $73.2847\%$ | **Exact Match** |
| | Macro-F1 | $52.6821\%$ | $52.6821\%$ | **Exact Match** |
| | Confusion Matrix | $\begin{pmatrix} 50 & 263 \\ 103 & 954 \end{pmatrix}$ | $\begin{pmatrix} 50 & 263 \\ 103 & 954 \end{pmatrix}$ | **Exact Match** |
| | False Positive Rate | $84.0256\%$ | $84.0256\%$ | **Exact Match** |
| | False Negative Rate | $9.7446\%$ | $9.7446\%$ | **Exact Match** |
| | ROC-AUC | $0.452136$ | $0.452136$ | **Exact Match** |
| | PR-AUC | $0.762196$ | $0.762196$ | **Exact Match** |
| **SVM (RBF Kernel)** | Accuracy | $61.9708\%$ | $61.9708\%$ | **Exact Match** |
| | Macro-F1 | $53.6314\%$ | $53.6314\%$ | **Exact Match** |
| | Confusion Matrix | $\begin{pmatrix} 134 & 179 \\ 342 & 715 \end{pmatrix}$ | $\begin{pmatrix} 134 & 179 \\ 342 & 715 \end{pmatrix}$ | **Exact Match** |
| | False Positive Rate | $57.1885\%$ | $57.1885\%$ | **Exact Match** |
| | False Negative Rate | $32.3557\%$ | $32.3557\%$ | **Exact Match** |
| | ROC-AUC | $0.584825$ | $0.584825$ | **Exact Match** |
| | PR-AUC | $0.819586$ | $0.819586$ | **Exact Match** |
| **XGBoost (Standardized)** | Accuracy | $78.6131\%$ | $78.6131\%$ | **Exact Match** |
| | Macro-F1 | $54.9408\%$ | $54.9408\%$ | **Exact Match** |
| | Confusion Matrix | $\begin{pmatrix} 42 & 271 \\ 22 & 1035 \end{pmatrix}$ | $\begin{pmatrix} 42 & 271 \\ 22 & 1035 \end{pmatrix}$ | **Exact Match** |
| | False Positive Rate | $86.5815\%$ | $86.5815\%$ | **Exact Match** |
| | False Negative Rate | $2.0814\%$ | $2.0814\%$ | **Exact Match** |
| | ROC-AUC | $0.521598$ | $0.521598$ | **Exact Match** |
| | PR-AUC | $0.788897$ | $0.788897$ | **Exact Match** |

### 5.2 Discrepancy Clarification on Random Forest ROC-AUC
In an earlier intermediate narrative, a reference ROC-AUC of $0.5857$ was noted from exploratory development code. The audit confirmed that the verified, locked Phase 2 artifact metric recorded in [`results/phase2_rf_baseline/metrics/rf_baseline_metrics.json`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/phase2_rf_baseline/metrics/rf_baseline_metrics.json) is **$0.452136$**. The standardized evaluator reproduces this exact value down to 6 decimal places, ensuring total fidelity to the locked baseline.

---

## 6. Standardized Machine-Readable Output Schema

All evaluations exported via `save_evaluation_results()` conform to the following schema:

```json
{
  "model_name": "String (e.g. 'RandomForest_ClassBalanced', 'SVM_RBF', 'XGBoost')",
  "evaluation_timestamp": "ISO 8601 UTC Timestamp",
  "n_samples": 1370,
  "accuracy": 0.786131,
  "macro_precision": 0.724373,
  "macro_recall": 0.556686,
  "macro_f1": 0.549408,
  "weighted_f1": 0.771234,
  "false_positive_rate": 0.865815,
  "false_negative_rate": 0.020814,
  "true_negative_rate": 0.134185,
  "true_positive_rate": 0.979186,
  "roc_auc": 0.521598,
  "pr_auc": 0.788897,
  "class_metrics": {
    "healthy_class_0": { "precision": 0.65625, "recall": 0.134185, "f1": 0.222811, "support": 313 },
    "damaged_class_1": { "precision": 0.792496, "recall": 0.979186, "f1": 0.876005, "support": 1057 }
  },
  "confusion_matrix": {
    "TN": 42,
    "FP": 271,
    "FN": 22,
    "TP": 1035,
    "matrix": [[42, 271], [22, 1035]]
  },
  "classification_report": "Formatted scikit-learn text table",
  "metadata": { "optional_experiment_details": "..." }
}
```

---

## 7. Current Git Status

```bash
On branch main
Your branch is up to date with 'origin/main'.

Changes not staged for commit:
	modified:   .gitignore
	modified:   README.md
	modified:   info.md
	modified:   requirements.txt

Untracked files:
	Development/
	ML_Experiments/
	References.md
	Reports/
	archive/
	docs/
	results/
	src/
	tests/
```
*No files staged or committed. Pre-existing untracked and modified files were preserved.*

---

## 8. Recommendation for Phase 3 — Step 5

With Step 4 (Metrics Standardization) completed and verified with 10 unit and compatibility tests:
- Proceed to **Phase 3 — Step 5: Unified Comparative Experiment Runner** (`src/train_comparative.py`) to orchestrate training, evaluation, latency benchmarking, and reporting across all three research models in a single reproducible execution pipeline.

