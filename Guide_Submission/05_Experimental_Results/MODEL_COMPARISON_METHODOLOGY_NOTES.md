# Model Comparison Methodology Notes

**Document Purpose:** Document the experimental comparability and class-weighting asymmetry across Random Forest, SVM (RBF), and XGBoost without modifying any historical experimental results.

---

## 1. Frozen Protocol B Results Under Audit

Evaluated on the locked Protocol B held-out test partition (`1,370` non-overlapping windows across `10` physical runs: `313` Healthy, `1,057` Damaged):

| Model | Class-Imbalance Weighting Used | Accuracy | Macro-F1 | Healthy Recall (TNR) | Damaged Recall (TPR) | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (`ClassBalanced`)** | `class_balanced` sample weights (`3.71 s` train) | 73.28% | 52.68% | 15.97% | 90.26% | 0.4521 |
| **SVM (`RBF`)** | `class_weight="balanced"` | 61.97% | 53.63% | 42.81% | 67.64% | 0.5848 |
| **XGBoost (`Standardized`)** | **None** (`scale_pos_weight=None`, `sample_weight=None`) | 78.61% | 54.94% | 13.42% | 97.92% | 0.5216 |

*(Source: [`Evaluation_Metrics/phase3_comparative/comparative_summary_metrics.json`](Evaluation_Metrics/phase3_comparative/comparative_summary_metrics.json), [`src/models/validate_xgboost.py`](../04_Implementation/source/src/models/validate_xgboost.py), [`src/models/validate_svm.py`](../04_Implementation/source/src/models/validate_svm.py), and [`src/run_phase2_rf_baseline.py`](../04_Implementation/source/src/run_phase2_rf_baseline.py).)*

---

## 2. Why the Test Partition Makes the Evaluation Comparable

All three models were evaluated under strictly identical data conditions:
* **Identical Train/Test Split:** Same 40 training runs (`10,932` windows, 50% overlap) and 10 held-out test runs (`1,370` windows, 0% overlap) with zero run-level leakage ($\text{Train Runs} \cap \text{Test Runs} = \emptyset$).
* **Identical Feature Representation:** Same 288-dimensional statistical and spectral feature matrix.
* **Leakage-Free Scaling:** `StandardScaler` fitted exclusively on the `10,932` training windows (applied externally for RF and XGBoost; encapsulated inside `Pipeline` for SVM).
* **Unified Evaluation Harness:** Identical metric computation in `src/evaluation/metrics.py` via `src/train_comparative.py`.

---

## 3. Why Different Class-Weighting Strategies Affect Interpretation

While the data and evaluation harness are identical, **class-imbalance mitigation is asymmetric**:
* **Random Forest (`ClassBalanced`)** and **SVM (`RBF`)** explicitly upweight the minority Healthy class (`22.85%` of test windows; `313 / 1,370`) during training.
* **XGBoost** in `validate_xgboost.py` trains with `scale_pos_weight=None` (default `1.0`) and `sample_weight=None`.
* **Impact on Metrics:** Because the dataset is heavily skewed toward Damaged (`77.15%`), an unweighted classifier like XGBoost naturally optimizes overall accuracy by favoring the majority Damaged class—explaining its high Damaged Recall (`97.92%`) and Accuracy (`78.61%`), paired with the lowest Healthy Recall (`13.42%`, Healthy FPR `86.58%`). Conversely, SVM's `class_weight="balanced"` shifts the decision boundary toward the minority Healthy class, yielding the highest Healthy Recall (`42.81%`) and highest ROC-AUC (`0.5848`) at the cost of lower overall Accuracy (`61.97%`).

---

## 4. Is a Class-Balanced XGBoost Experiment Useful vs. Necessary?

* **Usefulness:** Running a supplementary `XGBoost (scale_pos_weight = N_neg / N_pos)` experiment would be **scientifically useful** as an ablation to isolate algorithmic differences (gradient boosting vs. bagging vs. RBF kernel) from class-prior weighting effects.
* **Necessity for Stated Objective:** It is **not strictly required** to fulfill the stated dissertation objective, provided the thesis text explicitly documents this weighting asymmetry when comparing Accuracy, Healthy Recall, and FPR across the three models. No retraining should be performed without explicit guide/author approval.

