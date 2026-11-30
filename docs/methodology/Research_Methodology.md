# Research Methodology

## 1. Experimental Design Overview

The research evaluates conventional, interpretable machine learning algorithms for binary structural damage detection (`Healthy [0]` vs. `Damaged [1]`) on the full-scale Hell Bridge Test Arena (HBTA) dataset under **Locked Protocol B**.

```text
Raw HBTA Signals (50 runs, 16 ch @ 100 Hz)
  └─> Bandpass Filter (0.5–40 Hz) + 1.0 s Trim + 5.0 s Windowing
        ├─> 40 Training Runs (10,932 windows) ──> Fit StandardScaler + Train Models
        └─> 10 Test Runs (1,370 windows)      ──> Transform & Out-of-Sample Evaluation
```

---

## 2. Model Specifications

| Model | Role | Key Hyperparameters & Training Protocol |
| :--- | :--- | :--- |
| **Random Forest (`ClassBalanced`)** | **Primary Research Model** | `n_estimators=300`, `max_features='sqrt'`, Gini impurity, `class_weight='balanced'`, `random_state=42`. |
| **Random Forest (`RunBalanced`)** | Supplementary Baseline | Same tree architecture, with sample weights inversely proportional to both class frequency and physical run window count. |
| **SVM (`RBF` Kernel)** | Comparative Model 1 | `SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', probability=True)` wrapped in a `StandardScaler` `Pipeline`. |
| **XGBoost** | Comparative Model 2 | `XGBClassifier(tree_method='hist', n_estimators=100, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8)`, unweighted binary cross-entropy. |

---

## 3. Evaluation Framework

All models are evaluated identically via `04_Implementation/source/src/evaluation/metrics.py`:

* **Classification Metrics:** Global Accuracy, Macro-Precision, Macro-Recall, Macro-F1, Weighted-F1, Healthy Recall (Specificity / TNR), Healthy False Positive Rate (FPR), Damaged Recall (Sensitivity / TPR), Damaged Miss Rate (FNR), ROC-AUC, and PR-AUC.
* **Computational Benchmarks:** Serialized model size (MB), single-window inference latency (model-only and scaler+model pipeline, median ms), and batch throughput.
* **Phase 4 Interpretability & Diagnostics:**
  * Per-run error dissection across all 10 held-out test runs.
  * Operational confounder audit (quiet sine-sweep vs. live train-crossing ambient runs) and structural severity hierarchy (`DS1–DS4` local deck vs. `DS5–DS8` primary truss).
  * Tri-method Random Forest feature importance: Gini Impurity, TreeSHAP, and Permutation Feature Importance.
  * SVM RKHS decision-margin and support-vector density analysis.

