# Phase 7.0: Semi-Supervised Learning — Experimental Design and Data Audit

**Project:** Label-Efficient and Operationally Robust Machine Learning for Structural Health Monitoring Using Experimental Bridge Vibration Data  
**Dataset:** Hell Bridge Test Arena (HBTA) Experimental Benchmark (`Dataset/data_100Hz.h5`)  
**Reference Paper:** "Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning" by Hung V. Dang, Mallik Tatipamula, and Huan X. Nguyen (IEEE TII, 2021)  
**Author:** MCA Dissertation Research  
**Document Version:** 1.0 (Formal Experimental Design & Audit Gate)

---

## 1. Research Context, Objective & Core Hypotheses

### 1.1 Research Context & Motivation
In their foundational IEEE TII paper, Dang et al. (2021) established a 1D-CNN framework for vibration-based structural damage detection. In their concluding remarks, the authors explicitly highlighted a central operational limitation:
> *"The proposed digital twinning framework primarily considers predefined damage types and labelled structural conditions... investigating unsupervised and semi-supervised learning algorithms to enhance generalisation and reduce labelling dependency remains an essential open challenge."*

In Phase 5, fully supervised models (Random Forest, XGBoost, 1D-CNN) exhibited a catastrophic operational false-alarm vulnerability under physical run-level evaluation, misinterpreting high-energy railway traffic (train passages) as structural damage (FPR: 55% to 98% window-level, 100% run-level).

In Phase 6, unsupervised anomaly detection (Isolation Forest, One-Class SVM) trained exclusively on baseline healthy vibration data (`UDS`) completely suppressed false alarms (FPR: 0.96% to 4.5% window-level, 0.0% run-level). However, because unsupervised models had zero exposure to damaged vibration, their window-level damage recall was constrained below 15% under strict operational false-alarm bounds.

**Phase 7 investigates Objective C**: Can **semi-supervised learning** resolve this fundamental SHM paradox by leveraging an abundance of unlabelled operational bridge vibration data alongside a minimal budget of labelled physical runs?

### 1.2 Central Research Question
> **Can semi-supervised learning improve damage detection and reduce false alarms compared with supervised models trained on limited labelled runs, while using the same experimental bridge dataset and leakage-free evaluation protocols?**

### 1.3 Formal Hypotheses
- **Alternative Hypothesis ($H_1$ — Label Efficiency Gain):** A semi-supervised classifier trained on a limited labelled pool $L$ and an unlabelled pool $U$ achieves statistically significant improvements in damage recall ($\text{Recall}_{\text{SSL}} > \text{Recall}_{\text{LimitedSup}}$) and/or average precision ($\text{AP}_{\text{SSL}} > \text{AP}_{\text{LimitedSup}}$) compared to a purely supervised model trained solely on $L$, without increasing operational false-alarm rates.
- **Alternative Hypothesis ($H_2$ — False-Alarm Regularisation):** Exposure to unlabelled bridge vibration (encompassing diverse operational traffic and environmental dynamics) regularizes the decision boundary, reducing the false-positive rate on unseen healthy test runs compared to a limited-label supervised model.
- **Null Hypothesis ($H_0$ — Confirmation Bias & Zero Gain):** Due to high-dimensional vibration feature overlap and excitation-mode shifts, pseudo-labelling unlabelled instances reinforces erroneous classifications (confirmation bias), yielding no statistically significant improvement over the supervised baseline trained on $L$ alone ($\Delta_{\text{SSL}} \le 0$).

---

## 2. Dataset & Class-Distribution Verification

The dataset and preprocessed feature matrices have been audited and verified against disk artifacts:

### 2.1 Raw Dataset Profile (`Dataset/data_100Hz.h5`)
- **Total Physical Experimental Runs:** Exactly **50 physical runs**.
- **Sensor Array:** 16 synchronous piezoelectric acceleration channels (Channels 1–8: Upstream main truss; Channels 9–16: Downstream main truss).
- **Sampling Rate:** $f_s = 100\text{ Hz}$ (resampled from 200 Hz via polyphase decimation with anti-aliasing Chebyshev lowpass filter).
- **Signal Preprocessing:** 4th-order Second-Order Sections (SOS) Butterworth bandpass filter ($0.5\text{ Hz} \le f \le 45.0\text{ Hz}$), removing DC drift and high-frequency transducer noise.
- **Window Segmentation:** Fixed 5.0-second time windows ($N_{\text{samples}} = 500$).
  - *Training Stride (50% overlap, 2.5 s step):* **13,664 windows** cached in `hbta_16ch_features_train_stride.npz`.
  - *Test / Inference Stride (0% non-overlapping, 5.0 s step):* **6,850 windows** cached in `hbta_16ch_features_test_stride.npz`.
- **Feature Representation:** **288 engineered features per window** (18 handcrafted features $\times$ 16 acceleration channels: 9 time-domain statistical metrics, 5 frequency-domain spectral metrics, and 4 multi-band energy metrics).

### 2.2 Class Distribution and Physical Imbalance

| Structural Category | Damage States | Physical Runs ($N$) | Non-Overlapping Windows ($N$) | Overlapping Train Windows ($N$) | Operational Traffic Breakdown |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Healthy Baseline (Class 0)** | `UDS` | **10 runs** (20.0%) | **1,367 windows** (19.96%) | **2,728 windows** (19.97%) | 5 Quiet runs, 5 Train-passing runs |
| **Damaged State (Class 1)** | `DS1` through `DS8` | **40 runs** (80.0%) | **5,483 windows** (80.04%) | **10,936 windows** (80.03%) | 26 Quiet runs, 14 Train-passing runs |
| — *Local Damage Subgroup* | `DS1` to `DS4` (Deck-level) | 20 runs (40.0%) | 2,740 windows (40.00%) | 5,468 windows (40.02%) | 13 Quiet runs, 7 Train-passing runs |
| — *Global Damage Subgroup* | `DS5` to `DS8` (Truss-level) | 20 runs (40.0%) | 2,743 windows (40.04%) | 5,468 windows (40.02%) | 13 Quiet runs, 7 Train-passing runs |
| **Total Benchmark** | `All 50 Runs` | **50 runs** (100.0%) | **6,850 windows** (100.0%) | **13,664 windows** (100.0%) | 31 Quiet runs, 19 Train-passing runs |

- **Positive-Class Prevalence (Damaged):**
  - Dataset-Wide (Protocol A): $5,483 / 6,850 = \mathbf{80.04\%}$.
  - Protocol B Held-Out Test Set: $1,057 / 1,370 = \mathbf{77.15\%}$.

---

## 3. Evaluation Protocols: Scope & Independence

Phase 7 retains the established dual-protocol evaluation architecture to ensure fair, leakage-free comparison against Phase 5 and Phase 6.

### 3.1 Protocol B: Dedicated 40-Run Train / 10-Run Independent Benchmark
- **Held-Out Test Set (Untouched Benchmark):** Exactly 10 physical runs (1,370 non-overlapping windows: 313 healthy, 1,057 damaged):
  `["MVS_P1_UDS_SM_Z_01", "MVS_P2_UDS_NM_Z_02", "MVS_P1_DS1_SM_Y_01", "MVS_P2_DS2_SM_Z_01", "MVS_P1_DS3_SM_Z_01", "MVS_P2_DS4_SM_Y_01", "MVS_P1_DS5_SM_Y_01", "MVS_P2_DS6_NM_Z_01", "MVS_P1_DS7_SM_Z_01", "MVS_P2_DS8_SM_Z_01"]`
- **Training Pool:** Exactly 40 physical runs (8 Healthy UDS, 32 Damaged DS1–DS8).
- **Semi-Supervised Allocation:** Partitioning of whole physical runs into Labelled ($L$) and Unlabelled ($U$) subsets occurs **exclusively within this 40-run training pool**.
- **Isolation Guarantee:** The 10 held-out test runs remain strictly sealed until final model evaluation. Test labels are never accessed during feature scaling, pseudo-labelling iterations, confidence threshold selection, or model selection.

### 3.2 Protocol A: 5-Fold Stratified Group Cross-Validation
- **Structure:** 5 folds across all 50 physical runs, stratified by 3-class damage severity (`UDS`, `Local`, `Global`) grouped by `test_id`.
- **Per-Fold Partition:** Exactly 10 held-out test runs (2 Healthy, 8 Damaged) and 40 training-pool runs (8 Healthy, 32 Damaged) per fold.
- **Fold-Internal Allocation:** In each fold $k$, labelled ($L_k$) and unlabelled ($U_k$) physical runs are selected **exclusively from that fold's 40 training runs**.
- **No Cross-Fold Transfer:** In accordance with Phase 6.2.1, all learned transformations (scalers, pseudo-label thresholds, and run-level alarm parameters) are derived independently within each fold.
- **Seed Averaging:** To prevent single-selection bias, allocations are evaluated across 5 random seeds: `seeds = [42, 101, 202, 303, 404]`.

---

## 4. Label-Budget Allocation Strategy & Feasibility Analysis

### 4.1 Label Budget Formulation by Physical Runs
In structural health monitoring, civil engineers cannot label random 5-second windows; labelling occurs at the level of an entire inspection campaign or test run. Therefore, all budget allocations operate on **whole physical runs**.

Within a 40-run training pool, there are:
- $N_{\text{healthy}} = 8$ physical runs.
- $N_{\text{damaged}} = 32$ physical runs.

### 4.2 Feasibility Analysis of Candidate Budgets

| Budget Specification | Labelled Healthy Runs ($L_{\text{healthy}}$) | Labelled Damaged Runs ($L_{\text{damaged}}$) | Total Labelled Runs ($|L|$) | Total Unlabelled Runs ($|U|$) | Labelled Fraction of Pool | Feasibility Assessment |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Budget 1: Minimal** | 1 run (12.5% of healthy) | 1 run (3.1% of damaged) | **2 runs** | **38 runs** | **5.0%** | **Highly Feasible.** Extreme label scarcity. Damaged run represents only 1 damage state. Tests whether SSL can bootstrap from minimal guidance. |
| **Budget 2: Low** | 2 runs (25.0% of healthy) | 2 runs (6.25% of damaged) | **4 runs** | **36 runs** | **10.0%** | **Highly Feasible.** Primary recommended budget. Can cover 1 Local Damage + 1 Global Damage run, providing minimal structural coverage. |
| **Budget 3: Moderate** | 4 runs (50.0% of healthy) | 4 runs (12.5% of damaged) | **8 runs** | **32 runs** | **20.0%** | **Feasible.** Upper balanced budget. 4 healthy runs leaves 4 unlabelled healthy runs ($|U_{\text{healthy}}| = 4$). Tests whether SSL gains saturate. |
| **Budget 4: Infeasible** | 8 runs (100% of healthy) | 8 runs (25.0% of damaged) | 16 runs | 24 runs | 40.0% | **INFEASIBLE for Balanced Semi-Supervised Learning.** All 8 healthy runs would be labelled, leaving **zero unlabelled healthy runs** ($|U_{\text{healthy}}| = 0$). Violates unlabelled class balance. |

### 4.3 Structural Damage Representation Policy
When sampling the $K$ labelled damaged runs from the 32 available damaged training runs:
- **Strategy A (Uniform Random Sampling across Seeds):** For Budget 1 ($K=1$), 1 damaged run is sampled uniformly at random across seeds `[42, 101, 202, 303, 404]`. Across different seeds, this naturally exposes the model to different damage types (e.g. DS1, DS3, DS5).
- **Strategy B (Stratified Structural Representation):** For Budget 2 ($K=2$), 1 Local Damage run (DS1–DS4) and 1 Global Damage run (DS5–DS8) are sampled. For Budget 3 ($K=4$), 2 Local and 2 Global runs are sampled. This ensures that the minimal labelled budget is not accidentally populated with two identical connection cuts, providing realistic structural health representation.

---

## 5. Model Selection Justification

### 5.1 Primary Base Classifiers
We select two proven tree-based ensemble architectures operating on the validated 288-feature multi-channel matrix:
1. **Random Forest Classifier (`RandomForestClassifier`):**
   - *Architecture:* 200 trees, `max_features='sqrt'`, `min_samples_leaf=2`, `class_weight='balanced'`.
   - *Justification:* Non-parametric, robust against overfitting on small sample sizes ($N_{\text{labelled}} \approx 270$ to $1,100$ windows), provides naturally bounded out-of-bag probability estimates.
2. **XGBoost Classifier (`xgb.XGBClassifier`, `tree_method='hist'`):**
   - *Architecture:* Depth 5, learning rate $\eta = 0.05$, `subsample=0.8`, `colsample_bytree=0.8`, L1/L2 regularization ($\alpha=0.1, \lambda=1.0$).
   - *Justification:* Highly sensitive gradient boosting; provides sharp, well-calibrated class probability estimates necessary for confidence-thresholded pseudo-labelling.

### 5.2 Exclusion of Deep Learning Architectures
Deep neural networks (e.g., 1D-CNN or Semi-Supervised VAEs operating on raw acceleration tensors) are explicitly excluded from Phase 7:
- In Phase 5, the 1D-CNN operating on raw 16-channel vibration tensors required significant training duration (45 s per epoch), achieved only **56.13% accuracy** on Protocol B, suffered a **98.08% FPR**, and collapsed to an inverted ROC-AUC of **0.3459** due to operational train-passage energy confounding.
- Implementing semi-supervised deep architectures (e.g., FixMatch, MixMatch) on raw multi-channel vibration would introduce massive hyperparameter complexity without interpretability, violating the dissertation's scope.
- Tree-based models on the 288-feature matrix provide fast, reproducible, and transparent ablations directly comparable to the Phase 5 baselines.

---

## 6. Semi-Supervised Pseudo-Labelling / Self-Training Strategy

### 6.1 Algorithmic Formulation
We employ iterative **Confidence-Thresholded Self-Training** (Scarselli et al.; Triguero et al., 2015):

```
Algorithm: Confidence-Filtered Self-Training for Physical Bridge Runs
Input: 
  - Labelled feature matrix X_L with ground-truth binary labels y_L ∈ {0, 1}
  - Unlabelled feature matrix X_U (true labels hidden)
  - Base classifier f_θ (Random Forest or XGBoost)
  - Confidence threshold τ_pseudo ∈ (0.5, 1.0)
  - Maximum iterations T_max (default: 5)
Output:
  - Final semi-supervised model f_θ*

1. Fit StandardScaler on X_L (or unsupervised X_L ∪ X_U)
2. Initialize training set: D_train = {(x_i, y_i) ∈ X_L}
3. Initialize unlabelled pool: D_unlabelled = {x_j ∈ X_U}
4. For iteration t = 1 to T_max:
     a. Fit base model f_θ^(t) on D_train
     b. If D_unlabelled is empty, break
     c. Predict class probabilities on D_unlabelled:
          p_j = P(y = 1 | x_j, f_θ^(t)),  ∀ x_j ∈ D_unlabelled
     d. Identify high-confidence pseudo-labels:
          Select S_damaged = {x_j ∈ D_unlabelled | p_j ≥ τ_pseudo}  -> assign ŷ_j = 1
          Select S_healthy = {x_j ∈ D_unlabelled | p_j ≤ (1 - τ_pseudo)} -> assign ŷ_j = 0
          S_pseudo = S_damaged ∪ S_healthy
     e. If S_pseudo is empty, break (convergence reached)
     f. Augment training set: D_train = D_train ∪ S_pseudo
     g. Remove selected instances: D_unlabelled = D_unlabelled \ S_pseudo
5. Fit final classifier f_θ* on augmented dataset D_train
6. Return f_θ*
```

### 6.2 Confidence Threshold Calibration Strategy
- **Conservative Thresholding:** To prevent confirmation bias (the error-amplification feedback loop where incorrect pseudo-labels degrade model quality), we test confidence thresholds:
  - Primary conservative threshold: $\tau_{\text{pseudo}} = \mathbf{0.85}$ ($P \ge 0.85$ for damaged, $P \le 0.15$ for healthy).
  - Robustness comparison: $\tau_{\text{pseudo}} = \mathbf{0.75}$ and $\tau_{\text{pseudo}} = \mathbf{0.90}$.
- **Validation Tuning:** In Protocol B and each fold of Protocol A, candidate thresholds are tuned on training-only validation data (e.g. reserving 2 training runs for internal validation, completely disjoint from the held-out test runs). Test labels are never accessed to tune $\tau_{\text{pseudo}}$.
- **Pseudo-Label Purity Monitoring:** During post-hoc analysis (for research reporting only), we will compute the **Pseudo-Label Accuracy** $\text{Acc}_{\text{pseudo}} = \frac{1}{|S_{\text{pseudo}}|} \sum_{j \in S_{\text{pseudo}}} \mathbb{I}(\hat{y}_j = y_j^{\text{true}})$ to verify whether self-training introduces noise or genuine structural information.

---

## 7. Data Leakage Prevention & Audit Checklist

| Potential Leakage Vector | Risk Description | Mandatory Safeguard in Phase 7 | Verification Method |
| :--- | :--- | :--- | :--- |
| **Cross-Window Run Leakage** | Windows from the same physical run split between labelled $L$ and unlabelled $U$. | **Run-Level Group Allocation:** Partitioning occurs strictly on unique `test_id` strings. All windows of a run are either 100% labelled or 100% unlabelled. | `assert len(set(run_ids_L).intersection(set(run_ids_U))) == 0` |
| **Test Set Contamination** | Held-out test runs included in unlabelled training pool. | **Strict Test Exclusion:** The 10 Protocol B test runs (and 10 out-of-fold test runs in Protocol A) are excluded before any SSL allocation. | `assert set(test_runs).isdisjoint(set(train_runs))` |
| **Feature Scaler Leakage** | `StandardScaler` fitted on unlabelled test data. | **Training-Only Scaler:** Scaler is fitted strictly on labelled training runs $L$ (or unsupervised $L \cup U$). Test runs are transformed using training parameters only. | Scaler checkpoint dumped and inspected. |
| **Label Snooping in Pseudo-Labelling** | True labels of unlabelled runs used to filter pseudo-labels. | **Blind Transduction:** Unlabelled pool labels are completely masked (`y_U = -1`). Self-training algorithm receives only features $X_U$. | `assert np.all(y_input[unlabelled_indices] == -1)` |
| **Threshold Leakage** | Confidence threshold $\tau_{\text{pseudo}}$ or alarm threshold $\tau^*$ chosen using test metrics. | **Training-Only Validation:** All thresholds selected on internal training-pool splits. Test set evaluated exactly once. | No test loop in threshold selection functions. |

---

## 8. Evaluation Metrics & Comparison Matrix

### 8.1 Reporting Standards
All models will report metrics at two hierarchical levels:
1. **Window-Level (Local Streaming Metrics):**
   - Classification Accuracy
   - False-Positive Rate (FPR)
   - Damage Recall (Sensitivity)
   - Macro F1-Score
   - Receiver Operating Characteristic Area Under Curve (ROC-AUC)
   - Average Precision (AP) alongside the positive prevalence baseline (77.15% on Protocol B; 80.04% on Protocol A)
2. **Physical Run-Level (Bridge Inspection Decision Metrics):**
   - Exact confusion matrix: True Negatives ($TN$), False Positives ($FP$), False Negatives ($FN$), True Positives ($TP$)
   - Run-Level Accuracy ($N_{\text{runs}} = 10$)
   - Run-Level FPR ($\frac{FP}{FP + TN}$)
   - Run-Level Damage Recall ($\frac{TP}{TP + FN}$)
   - Evaluated under both:
     - Literature standard: Majority voting ($> 50.0\%$ anomalous windows).
     - Validation-derived operational alarm rule ($\tau^*$, derived fold-internally from healthy validation runs).

### 8.2 Three-Way Comparative Matrix
The final Phase 7 evaluation will execute the following rigorous ablation comparison:

```
┌───────────────────────────────────────────────────────────────────────────────┐
│                      PHASE 7 THREE-WAY COMPARATIVE BENCHMARK                  │
├───────────────────────────────────────────────────────────────────────────────┤
│ 1. Fully Supervised Upper Bound (Phase 5 Checkpoints):                        │
│    - Random Forest & XGBoost trained on 100% of training runs (40 runs).     │
│                                                                               │
│ 2. Limited-Label Supervised Baselines (New in Phase 7):                       │
│    - Random Forest & XGBoost trained strictly on Labelled Pool L              │
│      (Budget K ∈ {1, 2, 4} runs per class). Unlabelled pool U discarded.      │
│                                                                               │
│ 3. Semi-Supervised Self-Training (New in Phase 7):                            │
│    - Random Forest & XGBoost trained on Labelled Pool L + Unlabelled Pool U    │
│      via confidence-thresholded self-training.                                │
│                                                                               │
│ 4. Unsupervised Baseline (Phase 6 Checkpoints):                               │
│    - One-Class SVM & Isolation Forest trained on healthy runs only.           │
└───────────────────────────────────────────────────────────────────────────────┘
```

The core scientific validation requires establishing:
$$\Delta_{\text{SSL}} = \text{Metric}(\text{SemiSupervised}) - \text{Metric}(\text{LimitedSupervised})$$
Semi-supervised learning is declared successful **only if $\Delta_{\text{SSL}} > 0$** with statistical significance across multiple random seeds, proving that pseudo-labelling unlabelled bridge data extracts meaningful structural information.

---

## 9. Proposed Implementation Structure & File Map

To maintain strict modularity consistent with existing repository standards:

```
ML_Experiments/
├── semi_supervised/
│   ├── self_training.py          <- Core ConfidenceThresholdedSelfTraining estimator
│   ├── train_semi_supervised.py   <- Master runner for Protocol B and Protocol A across budgets/seeds
│   └── evaluate_semi_supervised.py<- Diagnostic figure generator and ablation table compiler
├── outputs/
│   ├── models/
│   │   ├── rf_limited_b*.joblib   <- Serialized limited-label supervised models
│   │   └── rf_ssl_b*.joblib       <- Serialized semi-supervised models
│   ├── metrics/phase7/
│   │   ├── protocol_b_ssl_results.json
│   │   ├── protocol_a_cv_ssl_results.json
│   │   └── ssl_pseudo_label_diagnostics.csv
│   └── figures/phase7/
│       ├── fig21_label_budget_recall_curves.png
│       ├── fig22_ssl_vs_supervised_roc_pr.png
│       ├── fig23_pseudo_label_purity_evolution.png
│       └── fig24_operational_confounder_ssl_audit.png
```

---

## 10. Potential Limitations & Risk Mitigation

1. **Confirmation Bias Risk:** If the initial base classifier trained on Budget 1 (1 run per class) makes erroneous high-confidence predictions on unlabelled runs, pseudo-labelling will amplify these errors.
   - *Mitigation:* Enforce conservative confidence cutoffs ($\tau_{\text{pseudo}} \ge 0.85$); evaluate multiple seeds to isolate seed sensitivity; compare Budget 1, Budget 2, and Budget 4.
2. **Excitation Mode Shift:** As proven in Phase 6.2, unlabelled white noise runs produce lower vibration amplitudes than sine sweeps.
   - *Mitigation:* Track whether self-training can bridge the excitation gap by pseudo-labelling white noise runs, directly testing the dissertation's operational robustness objective.
3. **Run-Level Sample Scarcity:** With 2 healthy runs in Protocol B, statistical uncertainty remains.
   - *Mitigation:* Protocol A (5-Fold Stratified Group CV) across 5 random seeds provides 25 independent evaluation folds, providing rigorous statistical error bounds.

---

## 11. Execution Check & Sign-Off Gate

In accordance with execution restrictions:
- No models have been trained.
- No existing Phase 5 or Phase 6 results or checkpoints have been modified.
- No dataset files have been altered.
- All code and data structures are verified and ready for Phase 7.1 implementation upon review.

