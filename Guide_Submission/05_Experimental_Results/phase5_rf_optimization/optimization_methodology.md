# Phase 5: Controlled Random Forest Hyperparameter Optimization Methodology

## 1. Objective & Scope
This additional experiment investigates whether systematic hyperparameter optimization of the Random Forest classifier on the **HBTA Protocol B** training partition improves generalization—specifically **Macro-F1** and **Healthy-class recall**—without modifying the original dissertation baseline, Digital Twin prototype, or held-out test partition.

---

## 2. Dataset & Partition Integrity
- **Dataset**: Hell Bridge Test Arena (HBTA), 100 Hz sampling frequency, 16 sensor channels, 288 extracted features per 5.0 s window.
- **Training Partition**: `40` physical runs (`8` Healthy `UDS`, `32` Damaged `DS1–DS8`), `10,932` windows (stride = 250, 50% overlap; `2,104` Healthy, `8,828` Damaged).
- **Independent Held-Out Test Partition**: `10` physical runs (`PROTOCOL_B_TEST_RUNS`), `1,370` windows (stride = 500, 0% overlap; `313` Healthy, `1,057` Damaged).
- **Disjointness & Data Quality**: Verified zero run-ID overlap between train and test (`40` vs `10` runs) and zero `NaN` or `Inf` feature values.

---

## 3. Cross-Validation & Leak-Proof Pipeline
- **Pipeline**: `sklearn.pipeline.Pipeline([("scaler", StandardScaler()), ("rf", RandomForestClassifier(random_state=42, n_jobs=-1))])`
  - Encapsulating `StandardScaler` inside the `Pipeline` ensures scaling statistics are computed strictly on each CV training fold and never leak across validation folds.
  - Because `StandardScaler` is embedded inside the saved pipeline (`rf_optimized_protocol_b.joblib`), no separate duplicate scaler artifact was created.
- **Grouped CV Splitter**: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by physical run ID (`test_id`).
  - All 5 folds were audited prior to search: every fold contained both Healthy (`1–2` runs) and Damaged (`6–7` runs) validation runs with zero run-ID overlap.
- **Class Weighting Difference vs. Original Baseline**:
  - The original `RandomForest_ClassBalanced` baseline in `run_phase2_rf_baseline.py` passed **both** `class_weight="balanced"` and inverse-frequency `sample_weight=w_cb`, effectively compounding minority-class weights.
  - This optimization experiment tuned `class_weight` cleanly over `["balanced", "balanced_subsample"]` without external `sample_weight`.

---

## 4. Hyperparameter Search Space
- **Search Strategy**: `RandomizedSearchCV` (`n_iter=40`, `scoring="f1_macro"`, `refit="f1_macro"`, `random_state=42`, `n_jobs=-1`).
- **Search Grid (288 total combinations, 40 sampled)**:
  - `n_estimators`: `[100, 200, 300, 500]`
  - `max_depth`: `[None, 10, 20, 30]`
  - `min_samples_split`: `[2, 5, 10]`
  - `min_samples_leaf`: `[1, 2, 4]`
  - `max_features`: `["sqrt", "log2"]`
  - `class_weight`: `["balanced", "balanced_subsample"]`
- **Total Search Runtime**: `466.64 s` (`200` fits across 5 folds).

---

## 5. Cross-Validation Selection Results
The best candidate (`index=38`) achieved a mean 5-fold grouped-CV Macro-F1 of **`48.25% ± 6.16%`**:

- **Selected Hyperparameters**:
  - `n_estimators = 300`
  - `max_depth = None`
  - `min_samples_split = 5`
  - `min_samples_leaf = 1`
  - `max_features = "sqrt"`
  - `class_weight = "balanced"`

| CV Metric (Best Candidate) | Mean ± Std | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---:|---:|---:|---:|---:|---:|
| Macro-F1 | 48.25% ± 6.16% | 58.57% | 43.18% | 45.67% | 51.75% | 42.06% |
| Accuracy | 74.69% ± 5.10% | 81.80% | 74.87% | 73.06% | 77.38% | 66.34% |
| Macro Precision | 49.01% ± 7.75% | 58.16% | 40.49% | 46.12% | 58.30% | 42.00% |
| Macro Recall | 50.32% ± 5.59% | 59.11% | 48.94% | 48.54% | 52.89% | 42.12% |
| Healthy Recall (TNR) | 9.95% ± 10.28% | 29.44% | 0.41% | 4.67% | 10.73% | 4.51% |
| Damaged Recall (TPR) | 90.69% ± 6.20% | 88.78% | 97.47% | 92.42% | 95.06% | 79.72% |
| Healthy FPR | 90.05% ± 10.28% | 70.56% | 99.59% | 95.33% | 89.27% | 95.49% |
| ROC-AUC | 0.5039 ± 0.1705 | 0.7032 | 0.5590 | 0.6115 | 0.4360 | 0.2099 |

**Limitation Observed in CV**: Healthy-class recall is low and highly unstable across physical runs (`0.41%` to `29.44%`), and ROC-AUC varies widely (`0.2099` to `0.7032`), indicating strong cross-run domain shift and operational confounder sensitivity rather than hyperparameter under-tuning.


---

## 6. Supplementary Ablation: Training-Only Dataset Adjustment (`dataset_adjustment_ablation.json`)

To investigate whether **training-dataset balancing** could improve Healthy-class recall (`15.97%` baseline, `16.29%` hyperparameter-optimized), four training-only adjustment strategies were evaluated strictly within the **40 training runs** (`10,932` windows) using the same `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` and `RandomForestClassifier(n_estimators=300, min_samples_split=5, random_state=42)`:

1. **1:1 Random Undersampling**: Randomly subsamples Damaged (`1`) training windows inside each training fold to match the Healthy (`0`) count.
2. **Confounder-Matched Undersampling**: Matches both the `1:1` class ratio **and** the operational confounder (`train_passing` vs. `quiet`) distribution inside each training fold (`4` quiet + `4` train-passing Healthy runs vs. `22` quiet + `10` train-passing Damaged runs $\rightarrow$ `4,208` balanced windows on the full 40-run training set).
3. **SMOTE 1:1 Oversampling**: Generates synthetic Healthy (`0`) training windows via 5-nearest-neighbor interpolation strictly inside each training fold (`StandardScaler` fitted before SMOTE).
4. **Out-of-Fold (OOF) Probability Threshold Calibration**: Selects the `P(Damaged)` cutoff maximizing Macro-F1 strictly on the 5-fold grouped-CV out-of-fold predictions (`th = 0.41` for Confounder-Matched Undersampling), without touching the held-out test set.

### 5-Fold Grouped CV Comparison (40 Training Runs Only)

| Training Strategy | CV Accuracy | CV Macro-F1 | CV Healthy Recall | CV Damaged Recall | CV ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Balanced `class_weight` (Phase 5) | 74.69% | 48.25% | 9.95% | 90.69% | 0.5039 |
| 1:1 Random Undersampling | 58.02% | 45.57% | 30.88% | 65.76% | 0.5161 |
| **Confounder-Matched Undersampling** | 57.33% | 46.10% | **37.60%** | 63.06% | **0.5228** |
| **Confounder-Matched + OOF th = 0.41** | — | **49.92%** | 19.58% | 80.26% | 0.5228 |
| SMOTE 1:1 Oversampling | 73.21% | 48.10% | 11.10% | 88.62% | 0.5078 |

**Leakage Verification**: All resampling, confounder matching, `StandardScaler` fitting, and OOF threshold selection (`0.41`) were executed exclusively on the 40 training runs; the 10 held-out test runs were evaluated once after selection.
