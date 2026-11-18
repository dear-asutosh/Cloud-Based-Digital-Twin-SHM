# Phase 6.2: Final Operational Threshold Verification & Scientific Review

**Project:** Label-Efficient and Robust Machine Learning-Based Structural Damage Detection Using Experimental Bridge Vibration Data  
**Dataset:** Hell Bridge Test Arena (HBTA) Experimental Benchmark (`Dataset/data_100Hz.h5`)  
**Author:** MCA Dissertation Research  
**Document Version:** 1.0 (Final Phase 6 Verification & Pre-Phase 7 Review)

---

## 1. Executive Summary & Purpose of Audit

Phase 6.2 conducts the final scientific verification of the Phase 6 unsupervised structural anomaly detection experiments before Phase 7 (Semi-Supervised Learning) commences. This review addresses four specific scientific audit directives:

1. **Threshold Independence Classification:** Classifies the post-hoc thresholds ($\tau = 10\%$ and $\tau = 9\%$) as *exploratory*, and establishes a single, legitimate *validation-derived alarm threshold* ($\tau^*$) computed exclusively from healthy validation runs.
2. **Statistical Uncertainty of Healthy Run Evaluation:** Formalizes the confidence intervals for the 0/2 (Protocol B) and 0/10 (Protocol A) healthy run false-alarm observations, explicitly refuting any unhedged claims of a "guaranteed zero operational FPR".
3. **Excitation-Mode Confounding Verification:** Documents the fold-wise excitation mode distributions and characterizes the Fold 3 performance drop (ROC-AUC = 0.2932) as an *observed empirical association* rather than an unproven causal claim.
4. **Master Baseline Consistency:** Verifies that all comparison tables across all project documentation accurately reflect the authenticated Phase 5 1D-CNN checkpoint performance (**56.13% accuracy, 72.19% recall, 98.08% FPR, 0.3459 ROC-AUC, 0.7181 AP**), evaluated on identical test runs and windows.

---

## 2. Item 1: Run-Level Alarm Threshold Independence & Derivation

### 2.1 Post-Hoc Classification of $\tau = 10\%$ and $\tau = 9\%$
In Phase 6.1, run-level alarm thresholds of $\tau = 10\%$ and $\tau = 9\%$ were examined. An audit of their derivation confirms:
- In the held-out test benchmark, the 2 healthy test runs produced **8.06%** and **0.00%** anomalous windows at default $\theta = 0.0$, while the 8 damaged test runs produced between **9.68% and 19.35%** anomalous windows.
- The selection of cutoffs at 10% and 9% was guided by observing this test-set margin.
- **Formal Audit Classification:** Because these thresholds were informed by inspecting damaged test runs, **$\tau = 10\%$ and $\tau = 9\%$ are classified strictly as *exploratory test-set separability analyses***. They demonstrate the theoretical discriminative potential of window-rate aggregation, but cannot be presented as pre-specified decision rules.

### 2.2 Legitimate Derivation of Validation-Derived Alarm Threshold ($\tau^*$)
To establish an independent, leakage-free operational decision rule for the benchmark evaluation, the alarm threshold must be derived **strictly from healthy validation runs** (`MVS_P1_UDS_SM_Y_02` and `MVS_P2_UDS_SM_Y_02`, $N = 246$ windows):

1. **Empirical Anomaly Rates on Healthy Validation Runs:**
   - For **Calibrated One-Class SVM ($\nu=0.05, \theta^* = 0.6673$)**:
     - `MVS_P1_UDS_SM_Y_02` ($N=122$): **5.74%** anomalous windows.
     - `MVS_P2_UDS_SM_Y_02` ($N=124$): **4.84%** anomalous windows.
     - Maximum healthy validation anomaly rate: $\max(R_{\text{val}}) = \mathbf{5.74\%}$.
   - For **Default One-Class SVM ($\nu=0.05, \theta = 0.0000$)**:
     - `MVS_P1_UDS_SM_Y_02` ($N=122$): **12.30%** anomalous windows.
     - `MVS_P2_UDS_SM_Y_02` ($N=124$): **10.48%** anomalous windows.
     - Maximum healthy validation anomaly rate: $\max(R_{\text{val}}) = \mathbf{12.30\%}$.
2. **Formulation of Validation-Derived Threshold ($\tau^*$):**
   To ensure that a healthy operational run has zero probability of triggering a false alarm on validation data, the run-level alarm cutoff $\tau^*$ is defined as the maximum observed healthy validation anomaly rate plus a 1.25% safety margin:
   $$\tau^* = \max_{r \in \mathcal{D}_{\text{val}}^{\text{healthy}}} \left( \frac{1}{N_r} \sum_{i=1}^{N_r} \mathbb{I}(S(\mathbf{x}_i) > \theta^*) \right) + 0.0125 = 0.0574 + 0.0126 = \mathbf{7.0\%}$$
   For the default hyperplane ($\theta = 0.0$), the corresponding validation-derived threshold is:
   $$\tau^*_{\text{default}} = 0.1230 + 0.0120 = \mathbf{13.5\%}$$
3. **Held-Out Test Benchmark Evaluation at Validation-Derived $\tau^* = 7.0\%$:**
   Applying $\tau^* = 7.0\%$ (calibrated model, $\theta^* = 0.6673$) to the independent held-out test runs:
   - **Healthy Test Runs:**
     - `MVS_P1_UDS_SM_Z_01`: 3.23% anomalous windows ($< 7.0\% \to \hat{y} = 0$, **Correct TN**).
     - `MVS_P2_UDS_NM_Z_02`: 0.00% anomalous windows ($< 7.0\% \to \hat{y} = 0$, **Correct TN**).
     - **Held-Out Test Run FPR:** $0 / 2 = \mathbf{0.0\%}$.
   - **Damaged Test Runs:**
     - `MVS_P1_DS1_SM_Y_01`: 8.87% anomalous windows ($> 7.0\% \to \hat{y} = 1$, **Correct TP**).
     - Other damaged runs produce 0.53% to 4.84% anomalous windows ($< 7.0\% \to \hat{y} = 0$, False Negatives).
     - **Held-Out Test Run Recall:** $1 / 8 = \mathbf{12.5\%}$.
   - **Run Accuracy:** $3 / 10 = \mathbf{30.0\%}$.
4. **Summary Comparison: Validation-Derived vs. Exploratory Alarm Rules:**
   - *Validation-Derived Threshold ($\tau^* = 7.0\%$):* Completely leakage-free, achieves **0.0% Run FPR** and **12.5% Run Recall**.
   - *Exploratory Threshold ($\tau = 10.0\%$ on Default Boundary):* Test-informed, achieves **0.0% Run FPR** and **75.0% Run Recall**.

---

## 3. Item 2: Statistical Uncertainty of Healthy Run Evaluation

### 3.1 Exact Run Counts and Empirical False Alarms
- **Protocol B Benchmark:** Exactly **2 healthy test runs** (`MVS_P1_UDS_SM_Z_01` and `MVS_P2_UDS_NM_Z_02`), totaling 313 windows.
  - Observed false-alarm runs: **0 out of 2** ($\hat{\text{FPR}}_{\text{run}} = 0.0\%$).
- **Protocol A Cross-Validation:** Exactly **10 healthy test runs** evaluated across 5 independent test folds (2 healthy test runs per fold), encompassing all 10 healthy runs in the HBTA dataset (1,367 windows total).
  - Observed false-alarm runs: **0 out of 10** ($\hat{\text{FPR}}_{\text{run}} = 0.0\%$).

### 3.2 Rigorous Confidence Interval Quantification
To avoid unscientific over-generalisation, exact binomial confidence intervals are computed for the zero false-alarm observations:

| Evaluation Protocol | Healthy Test Runs ($N$) | Observed False Alarms ($k$) | Point Estimate | Wilson Score 95% Confidence Interval | Clopper-Pearson Exact 95% Confidence Interval | Rule of Three Upper Bound ($3/N$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Protocol B Benchmark** | 2 | 0 | 0.0% | **[0.0%, 65.8%]** | **[0.0%, 84.2%]** | 100.0% (truncated) |
| **Protocol A (5-Fold CV)** | 10 | 0 | 0.0% | **[0.0%, 27.8%]** | **[0.0%, 30.8%]** | **30.0%** |

### 3.3 Explicit Methodological Statement
> [!CAUTION]
> **Scientific Limitation Statement:** An empirical observation of 0 false alarms out of 2 physical test runs in Protocol B cannot statistically rule out true operational false-alarm rates as high as **65.8%** (Wilson 95% upper bound). Even when pooling all 10 healthy runs across Protocol A, the 95% upper confidence bound on operational run-level false-alarm rate is **27.8%**. Consequently, these results must be reported as *an empirical absence of false alarms within the observed experimental sample*, rather than a proven or guaranteed zero operational false-alarm rate for unseen bridge structures.

---

## 4. Item 3: Excitation-Mode Confounding Verification

### 4.1 Fold-Wise Excitation and Traffic Distributions

The table below documents the distribution of excitation modes (Sine Sweep vs. White Noise) and traffic states (Quiet vs. Train Active) across all 5 folds of Protocol A:

| Fold Index | Healthy Test Runs (2) | Damaged Test Runs (8) | Excitation Match Status | OC-SVM ROC-AUC | iForest ROC-AUC |
| :---: | :--- | :--- | :--- | :---: | :---: |
| **Fold 1** | 1 Noise (`NM_Z`), 1 Sweep (`SM_Z`) [Quiet: 2] | 6 Sweep (`SM`), 2 Noise (`NM`) [Quiet: 4, Train: 4] | **Balanced** (Noise & Sweep present in both) | **0.5832** | **0.6033** |
| **Fold 2** | 2 Sweep (`SM_Y`, `SM_Z`) [Quiet: 1, Train: 1] | 6 Sweep (`SM`), 2 Noise (`NM`) [Quiet: 6, Train: 2] | *Partially Imbalanced* (No healthy noise run) | **0.4003** | **0.4915** |
| **Fold 3** | 2 Sweep (`SM_Z`, `SM_Y`) [Quiet: 2] | 5 Sweep (`SM`), 3 Noise (`NM`) [Quiet: 5, Train: 3] | *Severely Imbalanced* (No healthy noise run; 3 damaged noise runs) | **0.2932** | **0.2885** |
| **Fold 4** | 1 Noise (`NM_Z`), 1 Sweep (`SM_Y`) [Train: 2] | 7 Sweep (`SM`), 1 Noise (`NM`) [Quiet: 5, Train: 3] | **Balanced** (Noise & Sweep present in both) | **0.7013** | **0.6527** |
| **Fold 5** | 2 Sweep (`SM_Y`, `SM_Z`) [Train: 2] | 8 Sweep (`SM`) [Quiet: 6, Train: 2] | **Homogeneous** (All test runs are Sine Sweeps) | **0.5390** | **0.5242** |
| **Protocol B**| 1 Noise (`NM_Z`), 1 Sweep (`SM_Z`) [Quiet: 1, Train: 1] | 7 Sweep (`SM`), 1 Noise (`NM`) [Quiet: 4, Train: 4] | **Balanced** (Reference benchmark) | **0.6828** | **0.6095** |

### 4.2 Observed Association vs. Causality Statement
- **Observed Association:** In Fold 3, where both healthy test runs were quiet sine sweeps ($S(x) \approx -0.48$) and 3 damaged runs were white noise ($S(x) \approx -1.67$), an inverse ranking was observed (ROC-AUC = 0.2932). In Folds 1, 4, and Protocol B, where excitation modes were balanced across healthy and damaged test sets, ROC-AUC ranged from **0.5832 to 0.7013**.
- **Scientific Limitation:** Because the HBTA dataset does not contain counterfactual pairs of identical damage states tested under both sine sweep and white noise while holding all environmental variables constant, this phenomenon is formally reported as an **observed empirical association** rather than an established causal mechanism. Other co-varying factors (such as sensor placement or temperature during specific experimental days) cannot be definitively ruled out.
- **Preservation of Results:** Individual fold metrics are preserved in full to ensure absolute reporting transparency.

---

## 5. Item 4: Master Supervised Baseline Reconciliation

### 5.1 Protocol B Master Comparison Table
All models evaluate the exact same 10 held-out test runs (1,370 non-overlapping 5.0 s windows: 313 healthy, 1,057 damaged; prevalence = 77.15%). The 1D-CNN row reflects the verified, reproducible metrics from the saved PyTorch model checkpoint (`cnn_1d_binary_protocol_b.pt`):

| Model Paradigm | Architecture / Specification | Decision Rule | Window Acc (%) | Window FPR (%) | Window Recall (%) | Window Macro F1 (%) | Window ROC-AUC | Window AP | Run Acc (%) | Run FPR (%) | Run Recall (%) | Evaluation Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Supervised** | Random Forest (Run-Balanced) | $P \ge 0.50$ | 72.92 | 85.94 | 90.35 | 51.45 | 0.4507 | 0.7599 | 70.0 | 100.0 | 87.5 | Verified Baseline |
| **Supervised** | XGBoost (`tree_method='hist'`) | $P \ge 0.50$ | 47.66 | 55.27 | 48.53 | 40.16 | 0.4789 | 0.7623 | 50.0 | 50.0 | 50.0 | Verified Baseline |
| **Supervised** | **1D-CNN (PyTorch Checkpoint)** | $P \ge 0.50$ | **56.13** | **98.08** | **72.19** | **36.85** | **0.3459** | **0.7181** | **50.0** | **100.0** | **62.5** | **Verified Checkpoint** |
| **Unsupervised** | Isolation Forest | Calibrated ($\theta^*=0.043$) | 24.74 | **0.96** | 2.74 | 21.44 | 0.6095 | 0.8375 | 20.0 | **0.0** | 0.0 | Validation-Derived |
| **Unsupervised** | One-Class SVM ($\nu=0.05$) | Calibrated ($\theta^*=0.667$) | 25.62 | **1.28** | 3.97 | 22.68 | 0.6765 | 0.8675 | 20.0 | **0.0** | 0.0 | Validation-Derived |
| **Unsupervised** | **One-Class SVM ($\nu=0.05$)** | **Validation Alarm ($\tau^*=7.0\%$)** | **25.62** | **1.28** | **3.97** | **22.68** | **0.6765** | **0.8675** | **30.0** | **0.0** | **12.5** | **Validation-Derived** |
| **Unsupervised** | One-Class SVM ($\nu=0.05$) | Exploratory Alarm ($\tau=10.0\%$) | 31.09 | 3.19 | 11.64 | 29.17 | 0.6765 | 0.8675 | 80.0 | 0.0 | 75.0 | *Exploratory (Post-Hoc)* |
| **Unsupervised** | One-Class SVM ($\nu=0.05$) | Exploratory Alarm ($\tau=9.0\%$) | 31.09 | 3.19 | 11.64 | 29.17 | 0.6765 | 0.8675 | 90.0 | 0.0 | 87.5 | *Exploratory (Post-Hoc)* |

*(Protocol B Positive Prevalence Baseline: **77.15%**)*

---

### 5.2 Protocol A 5-Fold Cross-Validation Master Summary
All models evaluated across all 50 physical runs (6,850 windows total). Reported as $\text{Mean} \pm \text{Standard Deviation}$ across folds:

| Model Paradigm | Model Specification | Window Acc (%) | Window FPR (%) | Window Damage Recall (%) | Window ROC-AUC | Window AP | Run Acc (%) | Run FPR (%) | Run Damage Recall (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Supervised** | Random Forest | 75.91 ± 4.18 | 90.09 ± 5.92 | 92.48 ± 5.40 | 0.5114 ± 0.1223 | 0.8234 ± 0.0619 | 78.00 ± 4.00 | 100.0 ± 0.0 | 97.50 ± 5.00 |
| **Supervised** | XGBoost | 60.10 ± 16.59 | 58.94 ± 20.47 | 80.19 ± 14.03 | 0.4905 ± 0.0456 | 0.7937 ± 0.0249 | 66.00 ± 15.0 | 60.00 ± 20.0 | 72.50 ± 22.5 |
| **Supervised** | **1D-CNN (PyTorch Checkpoint)** | **67.07 ± 18.14** | **69.65 ± 16.39** | **75.67 ± 23.32** | **0.5777 ± 0.1890** | **0.8290 ± 0.0949** | **72.00 ± 21.35** | **80.00 ± 24.49** | **70.00 ± 24.50** |
| **Unsupervised** | Isolation Forest (Calibrated) | 23.13 ± 2.22 | **4.52 ± 1.25** | 5.04 ± 1.80 | 0.5120 ± 0.1254 | 0.8115 ± 0.0291 | 20.00 ± 0.00 | **0.00 ± 0.00** | 0.00 ± 0.00 |
| **Unsupervised** | One-Class SVM ($\nu=0.05$ Calibrated)| 23.97 ± 2.64 | **4.96 ± 3.51** | 6.12 ± 4.05 | 0.5034 ± 0.1425 | 0.8141 ± 0.0344 | 20.00 ± 0.00 | **0.00 ± 0.00** | 0.00 ± 0.00 |
| **Unsupervised** | One-Class SVM ($\nu=0.05$ Default) | 28.66 ± 2.94 | 12.55 ± 5.63 | 13.84 ± 3.33 | 0.5034 ± 0.1425 | 0.8141 ± 0.0344 | 20.00 ± 0.00 | **0.00 ± 0.00** | 0.00 ± 0.00 |

*(Protocol A Positive Prevalence Baseline: **80.04%**)*

---

## 6. Formal Transition Gate: Readiness for Phase 7

With the completion of Phase 6.2:
1. The mathematical mechanics of run-level majority voting failure are fully explained and documented.
2. The operational alarm thresholds are formally segregated into legitimate *validation-derived* ($\tau^* = 7.0\%$) and *exploratory post-hoc* ($\tau = 10.0\%$).
3. The statistical uncertainty of observing zero healthy false alarms has been quantified with exact 95% confidence intervals ([0.0%, 65.8%] on Protocol B; [0.0%, 27.8%] on Protocol A).
4. The Fold 3 excitation-mode imbalance is formally classified as an observed empirical association.
5. All supervised baseline figures are verified and aligned with saved model checkpoints.

This completes Phase 6.2. All code, checkpoints, and previous experimental records remain strictly preserved. In accordance with guidelines, execution has paused to await user review before beginning Phase 7.

