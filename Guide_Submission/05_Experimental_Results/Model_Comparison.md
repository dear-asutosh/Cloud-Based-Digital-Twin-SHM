# Experimental Results & Model Comparison

All results below are taken directly from the verified Protocol B evaluation records in `Evaluation_Metrics/phase3_comparative/comparative_summary_table.csv` and `Evaluation_Metrics/phase4_interpretation/`.

---

## 1. Comparative Classification & Efficiency Results (Protocol B, $N = 1,370$ Test Windows)

Test partition composition: **313 Healthy (22.85%)** and **1,057 Damaged (77.15%)** across 10 held-out physical runs.

| Metric | Random Forest (`ClassBalanced`) *[Primary]* | SVM (`RBF`) *[Comp 1]* | XGBoost *[Comp 2]* | Random Forest (`RunBalanced`) *[Supp]* |
| :--- | :---: | :---: | :---: | :---: |
| **Global Accuracy** | 73.28% | 61.97% | **78.61%** | 72.92% |
| **Macro-Precision** | 55.53% | 54.06% | **72.44%** | 54.08% |
| **Macro-Recall** | 53.11% | 55.23% | **55.67%** | 52.20% |
| **Macro-F1** | 52.68% | 53.63% | **54.94%** | 51.45% |
| **Weighted-F1** | 69.64% | 64.31% | **72.68%** | 68.98% |
| **Healthy Recall (TNR)** | 15.97% (50/313) | **42.81%** (134/313) | 13.42% (42/313) | 14.06% (44/313) |
| **Healthy FPR (False Alarm)** | 84.03% (263/313) | **57.19%** (179/313) | 86.58% (271/313) | 85.94% (269/313) |
| **Damaged Recall (TPR)** | 90.26% (954/1,057) | 67.64% (715/1,057) | **97.92%** (1,035/1,057) | 90.35% (955/1,057) |
| **Damaged FNR (Miss Rate)** | 9.74% (103/1,057) | 32.36% (342/1,057) | **2.08%** (22/1,057) | 9.65% (102/1,057) |
| **ROC-AUC** | 0.4521 | **0.5848** | 0.5216 | 0.4507 |
| **PR-AUC** | 0.7622 | **0.8196** | 0.7889 | 0.7599 |
| **Model Size** | 38.71 MB | 18.10 MB | **0.17 MB** | 39.66 MB |
| **Single-Window Pipeline Latency** | 35.47 ms | 1.71 ms | **0.36 ms** | 35.48 ms |

---

## 2. Key Scientific Findings (Phase 4)

1. **Macro-F1 Parity & The Accuracy Paradox:**
   * All three algorithmic paradigms converge to a tight Macro-F1 band (**52.68%–54.94%**), showing a shared information boundary on the 288-D feature space.
   * Global accuracy is inflated by the 77.15% damaged test prevalence; tree ensembles predict "Damaged" aggressively (88.8% of windows for RF, 95.3% for XGBoost), yielding high damage recall but severe healthy false-positive rates (84.03%–86.58%). SVM provides the best healthy specificity (42.81%) and threshold-free ranking (ROC-AUC = 0.5848).
2. **DS4 Clamped Expansion Bearing Anomaly:**
   * Run `MVS_P2_DS4_SM_Y_01` accounts for **60.19% of RF false negatives** (62/103) and **72.73% of XGBoost false negatives** (16/22). Clamping the bearing stiffened the joint and suppressed lateral vibration energy below intact baseline levels.
3. **Operational Confounders & Severity Gradient:**
   * Healthy run `MVS_P2_UDS_NM_Z_02` (ambient noise + live train crossing) triggers a 93.65% window-level FPR in RF (177/189 windows), compared to 69.35% on quiet sine-sweep `MVS_P1_UDS_SM_Z_01`.
   * RF miss rate drops by $>7.2\times$ from local secondary deck damage (`DS1–DS4`: 17.94% FNR) to primary truss severance (`DS5–DS8`: 2.50% FNR).
4. **Transverse ($Y$-Axis) & Spectral Primacy (Tri-Method XAI):**
   * Despite representing 25% of sensors (4/16), transverse ($Y$-axis) channels account for **36.60%** of total Gini importance and 5 of the top 6 cross-method consensus features (led by `AG05-y_spectral_spread`).
   * Frequency-domain spectral features command **45.93%** of total Gini reliance (`spectral_spread` 11.47%, `spectral_centroid` 8.82%, `spectral_entropy` 8.54%, `band_energy_ratio` 8.17%).
5. **Run-Level Majority Voting Finding:**
   * On the 10 held-out runs, simple uncalibrated majority voting ($\tau = 0.5$) achieves **70.0% run accuracy** (7/10 runs): 7 damaged runs are correctly flagged, DS4 ties at 62 vs. 62 (resolving to Healthy), and **both** healthy runs are misclassified as Damaged. Calibrated thresholding or operational-mode gating is required for production false-alarm suppression.


---

## 3. Supplementary Phase 5 RF Optimization & Dataset Adjustment Ablation

To verify whether hyperparameter tuning or training-set balancing could resolve Random Forest's high healthy false-positive rate (`84.03%`) without modifying the locked Protocol B partition, two **training-only** supplementary studies were conducted using 5-fold `StratifiedGroupKFold` on the 40 training runs (`10,932` windows), followed by single-pass evaluation on the same `1,370` held-out test windows (full details in [`phase5_rf_optimization/`](phase5_rf_optimization/comparison_with_baseline.md)):

1. **Hyperparameter Optimization (`RandomizedSearchCV`, 40 candidates, 200 fits)**:
   * Best CV configuration (`n_estimators=300`, `max_depth=None`, `min_samples_split=5`, `min_samples_leaf=1`, `max_features="sqrt"`, `class_weight="balanced"`, without compounded `sample_weight`) achieved `48.25% ± 6.16%` CV Macro-F1 and `52.79%` test Macro-F1 (`73.21%` accuracy, `16.29%` healthy recall, `90.07%` damaged recall, `0.4484` ROC-AUC) — a negligible `+0.11` pp Macro-F1 shift.
2. **Training-Only Dataset Adjustment Ablation** (1:1 random undersampling, confounder-matched undersampling balancing `quiet` vs. `train_passing` across 4,208 windows, SMOTE 1:1 oversampling, and CV OOF threshold calibration at `th = 0.41`):
   * **5-Fold Grouped CV**: Confounder-matched undersampling achieved the highest CV Healthy Recall (`37.60%` at `th = 0.50`) and highest CV Macro-F1 (`49.92%` at OOF `th = 0.41`), outperforming random undersampling (`45.57%` F1) and SMOTE (`48.10%` F1).
   * **Independent Test (`N = 1,370`)**: Confounder-matched undersampling doubled test Healthy Recall to `33.87%` (`th = 0.50`) / `23.32%` (`th = 0.41`), but reduced Damaged Recall from `90.26%` to `61.59%` (`406` FN) / `80.98%` (`201` FN), lowering Macro-F1 to `46.84%` / `52.19%` (`ROC-AUC = 0.4284`).
   * **Primary Model Retention**: Because gaining healthy specificity on this 288-D feature space incurs severe damage-detection loss, the **original `RandomForest_ClassBalanced` model remains the primary Digital Twin model**.
