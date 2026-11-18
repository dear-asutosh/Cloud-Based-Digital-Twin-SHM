# Phase 6.2.1: Final Protocol Scope Clarification

**Project:** Label-Efficient and Robust Machine Learning-Based Structural Damage Detection Using Experimental Bridge Vibration Data  
**Dataset:** Hell Bridge Test Arena (HBTA) Experimental Benchmark (`Dataset/data_100Hz.h5`)  
**Author:** MCA Dissertation Research  
**Document Version:** 1.0 (Formal Protocol Scope Clarification)

---

## 1. Executive Summary & Purpose of Clarification

This addendum resolves two specific methodological details identified in `phase6_2_final_review.md` before Phase 7 (Semi-Supervised Learning) is initiated:

1. **Protocol-Specific Threshold Independence:** Formally audits the scope of the validation-derived run-level alarm threshold $\tau^* = 7.0\%$, verifying that it was intended **exclusively for Protocol B** and was **never applied to Protocol A**. Demonstrates that applying $\tau^* = 7.0\%$ to Protocol A would constitute cross-partition information leakage in Folds 4 and 5, and clarifies that Protocol A requires fold-internal threshold derivation.
2. **Justification of the 1.26 Percentage-Point Margin:** Formally classifies the 1.26 percentage-point safety margin ($5.74\% + 1.26\% = 7.00\%$) as an empirical, benchmark-specific heuristic operational choice rather than a pre-specified universal constant or theoretically optimal threshold.
3. **Formal Phase Closure Recommendation:** Provides a clear recommendation on closing Phase 6 and commencing Phase 7.

---

## 2. Item 1: Protocol-Specific Threshold Independence

### 2.1 Audit of Healthy Validation Runs Across Evaluation Protocols
In Protocol B, the 40-run training pool was partitioned using `get_unsupervised_healthy_splits` (`seed=42`) into 6 healthy fit runs and 2 healthy calibration runs:
$$\mathcal{D}_{\text{val}}^{\text{healthy}} = \{\text{`MVS\_P1\_UDS\_SM\_Y\_02'}, \text{`MVS\_P2\_UDS\_SM\_Y\_02'}\}$$
The operational alarm threshold $\tau^* = 7.0\%$ was computed directly from the empirical window anomaly rates of these two specific runs ($5.74\%$ and $4.84\%$).

An audit of the physical run assignments across the 5 folds of Protocol A reveals:
- **Fold 1 Test Set:** Contains zero overlap with Protocol B validation runs.
- **Fold 2 Test Set:** Contains zero overlap with Protocol B validation runs.
- **Fold 3 Test Set:** Contains zero overlap with Protocol B validation runs.
- **Fold 4 Test Set:** **Contains `MVS_P2_UDS_SM_Y_02` as a held-out test run.**
- **Fold 5 Test Set:** **Contains `MVS_P1_UDS_SM_Y_02` as a held-out test run.**

### 2.2 Leakage Assessment and Application Scope
- **Verification of Protocol A Execution:** In `train_unsupervised.py` and `protocol_a_cv_unsupervised_results.json`, run-level aggregation for Protocol A was evaluated **strictly using the conventional majority-voting rule ($> 50.0\%$ anomalous windows)**. The threshold $\tau^* = 7.0\%$ was **never applied to Protocol A**.
- **Potential Information Leakage Identified:** If $\tau^* = 7.0\%$ had been transferred and applied to Protocol A, it would have constituted direct **information leakage in Fold 4 and Fold 5**, because the test data in those folds would have already been used to determine the decision threshold.
- **Protocol Independence Principle:** $\tau^* = 7.0\%$ is valid **strictly and exclusively for the Protocol B benchmark**. In Protocol A (or any k-fold cross-validation scheme), run-level aggregation thresholds must be derived **independently within each fold**, using only that specific fold's internal healthy validation runs (`healthy_val_runs` generated with `seed = 42 + fold_idx`).

---

## 3. Item 2: Justification of the 1.26 Percentage-Point Margin

### 3.1 Mathematical Origin of the Threshold
For the primary calibrated One-Class SVM model ($\nu=0.05, \theta^* = 0.6673$), the window-level anomaly percentages on the two Protocol B healthy validation runs were:
- `MVS_P1_UDS_SM_Y_02` ($N=122$ windows): **7 anomalous windows $\to 5.7377\%$ (5.74%)**
- `MVS_P2_UDS_SM_Y_02` ($N=124$ windows): **6 anomalous windows $\to 4.8387\%$ (4.84%)**

The maximum observed validation anomaly rate was $\max(R_{\text{val}}) = 5.7377\%$.

The threshold $\tau^* = 7.0\%$ was selected by adding a margin:
$$\Delta\tau = 7.0000\% - 5.7377\% = 1.2623\% \approx \mathbf{1.26\%}$$

### 3.2 Formal Classification as a Heuristic Benchmark Choice
- **Selection Nature:** The 1.26 percentage-point margin was **not pre-specified by an analytical tolerance interval**, but was chosen **heuristically** as an engineering buffer to round the operational alarm cutoff to the nearest clean integer percentage ($7.0\%$) strictly above the empirical validation maximum.
- **Explicit Classification:** $\tau^* = 7.0\%$ is formally classified as a **benchmark-specific heuristic operational choice** tailored to the Protocol B validation set.
- **Non-Universality Statement:** $\tau^* = 7.0\%$ cannot and must not be characterized as a universally optimal threshold. On a different structure, or under a different sensor layout, the maximum baseline window anomaly rate under a 5% window-level calibration will vary depending on local environmental noise, temperature gradients, and signal stationarity.
- **Persistent Sample Limitation:** Deriving an operational decision boundary from only two healthy validation runs ($N = 246$ windows total) entails high sample-selection variance. It represents the best achievable estimate given the 10 available baseline runs, but remains subject to the statistical confidence intervals established in Phase 6.2 (Wilson 95% CI: $[0.0\%, 65.8\%]$).

---

## 4. Methodological Summary Table: Evaluation Protocols & Threshold Scopes

The table below summarizes the operational thresholds, derivation sources, and protocol scopes across all evaluated models:

| Evaluation Protocol | Model Specification | Window Threshold ($\theta$) | Window Threshold Derivation | Run-Level Decision Rule | Run Threshold Derivation | Scope of Validity | Leakage Status |
| :--- | :--- | :---: | :--- | :---: | :--- | :--- | :--- |
| **Protocol B** | One-Class SVM ($\nu=0.05$) | $\theta^* = 0.6673$ | Protocol B Healthy Val Runs (95th pct) | Majority Vote ($> 50.0\%$) | Literature standard | Protocol B only | Completely Disjoint (No Leakage) |
| **Protocol B** | One-Class SVM ($\nu=0.05$) | $\theta^* = 0.6673$ | Protocol B Healthy Val Runs (95th pct) | **Validation Alarm ($\tau^* = 7.0\%$)** | **Protocol B Healthy Val Max + 1.26% Margin** | **Protocol B Benchmark Exclusively** | **Completely Disjoint (No Leakage)** |
| **Protocol B** | One-Class SVM ($\nu=0.05$) | $\theta = 0.0000$ | Default geometric hyperplane | Exploratory Alarm ($\tau = 10.0\%$) | Post-hoc test-set separability | *Exploratory Test Analysis* | *Informed by Test-Set Margin* |
| **Protocol A (5 Folds)** | One-Class SVM ($\nu=0.05$) | $\theta^*_k$ (per fold) | Fold-Internal Healthy Val Runs (95th pct) | Majority Vote ($> 50.0\%$) | Literature standard | All 5 CV Folds | Completely Disjoint (No Leakage) |
| **Protocol A (5 Folds)** | One-Class SVM ($\nu=0.05$) | $\theta = 0.0000$ | Default geometric hyperplane | Majority Vote ($> 50.0\%$) | Literature standard | All 5 CV Folds | Completely Disjoint (No Leakage) |

---

## 5. Formal Recommendation & Project Transition

### 5.1 Status of Phase 6 Investigations
All aspects of Phase 6 (Objective B — Unsupervised Structural Anomaly Detection) have been thoroughly investigated, validated, and audited:
1. **Model Implementations & Checks:** Isolation Forest and One-Class SVM were implemented, verified, and saved to disk.
2. **Dual-Protocol Evaluation:** Both Protocol B (40 train / 10 held-out) and Protocol A (5-Fold Stratified Group CV across all 50 physical runs) were executed with leakage-free scaling and thresholding.
3. **Forensic Aggregation Audit:** The run-level majority voting paradox was mathematically explained, and the distinction between validation-derived ($\tau^* = 7.0\%$) and exploratory post-hoc ($\tau = 10.0\%$) alarm thresholds was formally established.
4. **Statistical Uncertainty Formulated:** Healthy run false-alarm uncertainty was rigorously quantified using Wilson Score confidence intervals ([0.0%, 65.8%] on Protocol B; [0.0%, 27.8%] on Protocol A).
5. **Baseline Reconciliation:** The Phase 5 1D-CNN baseline metrics were verified against the saved PyTorch model checkpoint and reconciled across all reports.
6. **Protocol Independence Clarified:** The scope of $\tau^* = 7.0\%$ is formally restricted to Protocol B, preventing any cross-fold leakage into Protocol A.

### 5.2 Formal Recommendation
- **Phase 6 Closure:** **Phase 6 is formally complete and recommended for closure.** All experimental questions have been addressed with full scientific rigour.
- **Phase 7 Commencement:** **The project is fully prepared to proceed to Phase 7: Semi-Supervised Learning (Objective C).** The empirical trade-offs identified in Phase 5 and Phase 6 provide the direct, peer-reviewed justification for semi-supervised algorithms (pseudo-labeling, self-training, and label-budgeted learning) to bridge the sensitivity-robustness gap.

