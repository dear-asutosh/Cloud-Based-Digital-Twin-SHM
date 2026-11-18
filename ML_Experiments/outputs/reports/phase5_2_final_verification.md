# Phase 5.2 — Final Verification and Consistency Audit Report

**Project Title:** Label-Efficient and Robust Machine Learning-Based Structural Damage Detection Using Experimental Bridge Vibration Data  
**Author / Researcher:** MCA Dissertation Research  
**Dataset:** Hell Bridge Test Arena (HBTA) Experimental Benchmark (`Dataset/data_100Hz.h5`)  
**Phase:** Phase 5.2 — Final Verification and Consistency Audit  
**Date:** November 2026  
**Status:** Completed, Verified, and Audited  

---

## 1. Executive Summary

This Phase 5.2 report delivers the final forensic verification and consistency audit requested prior to commencing Phase 6 (Unsupervised Structural Anomaly Detection). Every methodological, algorithmic, and numerical detail flagged has been examined directly against the saved model checkpoints, serialized feature arrays, and primary peer-reviewed literature.

### Key Audit Findings at a Glance:
1. **XGBoost Early Stopping Verified:** The model contains **31 dumped trees**, having trained for 31 rounds (`patience=30`). `best_iteration = 0` means XGBoost evaluated **Tree 0 (the first boosted tree)** via `iteration_range=(0, 1)`, **not** zero trees. With learning rate $\eta=0.05$ and leaf values around $\pm 0.08$, predicted probabilities are restricted to $[0.4635, 0.5123]$ around the prior mean $0.4929$, explaining its 47.66% accuracy, 55.27% FPR, and 48.53% recall.
2. **Threshold Calibration Inconsistency Resolved:** An in-sample model evaluation bug in the preliminary Phase 5.1 draft caused Pandas to pick $\theta=0.05$ while erroneously reporting 100% validation FPR. Under genuine group-isolated validation (32 training runs vs. 8 unseen validation runs), healthy validation samples have predicted probabilities $P(\text{Damaged}) \ge 0.175$. Thus, for all $\theta \le 0.30$, `val_fpr` is strictly 100.0%, and no threshold exists that satisfies $\text{FPR} \le 25\%$ without collapsing damage recall. The held-out benchmark test set was never accessed during threshold selection.
3. **Window Count Reconciled:** The total dataset contains exactly **6,850 non-overlapping 5.0 s windows**: **1,367 Healthy** ($19.96\%$) and **5,483 Damaged** ($80.04\%$). The discrepancy between 5,476 and 5,483 arose from subtracting an obsolete pre-trimming estimate of 1,374 healthy windows ($6,850 - 1,374 = 5,476$).
4. **Objective D Metric Identities Disambiguated:** Every reported percentage (85.94%, 84.03%, 74.19%, 93.65%, 92.11%, 89.02%) is mapped to its exact model weighting, decision threshold ($\theta=0.50$), protocol partition, and sample size.
5. **Three-Class Taxonomy Grounded in Primary Literature:** The grouping of `0 = UDS`, `1 = DS1–DS4 (Local Damage: secondary deck-level stringers & cross-beams)`, and `2 = DS5–DS8 (Global Damage: primary lateral bracing & main truss joints)` is verified with exact citations from Svendsen et al. (2022, 2023).

---

## 2. Section 1: XGBoost Early-Stopping Forensic Verification

### 2.1 Technical Booster Dump Inspection
A direct inspection of the saved checkpoint [`ML_Experiments/outputs/models/xgb_binary_protocol_b.joblib`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/ML_Experiments/outputs/models/xgb_binary_protocol_b.joblib) using `get_booster()` revealed:
- `xgb_mod.best_iteration`: `0`
- `xgb_mod.best_score`: `0.7084719703770891` (validation logloss at round 0)
- `booster.num_boosted_rounds()`: `31`
- `len(booster.get_dump())`: `31` trees dumped

The model trained for 31 boosting rounds before early stopping halted execution. Round 0 achieved the lowest validation loss on the 8 inner-validation runs (`val_loss = 0.70847`). Rounds 1 through 30 failed to improve validation loss because successive trees began learning run-specific noise characteristics of the training runs.

### 2.2 Active Tree Range and Prediction Probability Mechanics
Does the model contain zero usable trees or is the first boosting iteration evaluated?
- In XGBoost, when early stopping is configured, `predict_proba` defaults to `iteration_range=(0, best_iteration + 1)`.
- With `best_iteration = 0`, the evaluated range is **`(0, 1)`**, which executes **Tree 0 (the first boosted tree)**.
- Tree 0 is a full depth-6 decision tree containing 33 decision nodes splitting on physical vibration features (e.g., `f143 < 1.1311`, `f217 < -0.5025`, `f67 < -1.2753`).
- Because Tree 0 was trained with `learning_rate = 0.05` on residual gradients, its leaf weights are small, ranging strictly between **$-0.0859$ and $+0.0907$**.
- When added to the base margin (log-odds $\approx 0$), the raw logit output is confined to $[-0.146, +0.049]$. Applying the logistic sigmoid transformation $\sigma(z) = 1 / (1 + e^{-z})$ restricts the predicted probabilities to:
  $$\min P(\text{Damaged}) = 0.463519, \quad \text{mean} = 0.492949, \quad \max P(\text{Damaged}) = 0.512318$$

### 2.3 Exact Reconciliation with Reported Metrics
Because probabilities are clustered tightly around 0.50:
1. **At Default Threshold $\theta = 0.50$:**
   - 686 test windows have $p < 0.50 \rightarrow$ predicted Healthy (Class 0).
   - 684 test windows have $p \ge 0.50 \rightarrow$ predicted Damaged (Class 1).
2. **Confusion Matrix Elements:**
   - Healthy True Negatives ($\text{TN}$): **140**; False Positives ($\text{FP}$): **173** $\rightarrow \text{FPR} = 173 / 313 = \mathbf{55.27\%}$.
   - Damaged False Negatives ($\text{FN}$): **544**; True Positives ($\text{TP}$): **513** $\rightarrow \text{Recall} = 513 / 1057 = \mathbf{48.53\%}$.
   - Overall Accuracy: $(140 + 513) / 1370 = 653 / 1370 = \mathbf{47.66\%}$.
3. **Discriminative Capacity:**
   - **ROC-AUC = 0.5025:** Virtually random ranking across physical test runs.
   - **Average Precision = 0.8105:** The apparent high precision is an artifact of the 77.15% positive class prevalence in Protocol B, representing an excess ranking gain of only **+0.0390** above chance.

---

## 3. Section 2: Threshold Calibration Verification & Audited Table

### 3.1 Explanation of the Preliminary Phase 5.1 Inconsistency
In the preliminary Phase 5.1 report, a row in Table 4.1 reported a threshold of 0.05 under the label "Conservative Validation ($\text{FPR} \le 25\%$)" alongside a reported 100% validation FPR. Forensic code inspection revealed the exact cause:
1. The script loaded `rf_tune` from the pre-trained 40-run checkpoint (`rf_binary_protocol_b_rb.joblib`). Consequently, the 8 validation runs had already been seen during training, giving 0% in-sample training error on healthy runs ($p \approx 0.02 - 0.04$).
2. In-sample recall was 1.0 from $\theta=0.01$ to $\theta=0.30$. Pandas' stable `sort_values(by="recall", ascending=False)` selected the first row with recall = 1.0, which was $\theta = 0.0495$ (~0.05).
3. The reported Table 4.1 then conflated the test column with the validation column, creating the apparent paradox of claiming a $\le 25\%$ validation constraint while reporting 100% validation FPR.

### 3.2 Genuine Group-Isolated Validation Setup
To eliminate all leakage, a strict group-isolated experiment was executed:
- **Sub-Training Set:** 32 physical runs (StandardScaler and Random Forest fitted strictly on subtrain).
- **Validation Set:** 8 physical runs held out from subtrain (`MVS_P1_DS1_SM_Z_01`, `MVS_P1_DS4_SM_Z_01`, `MVS_P1_DS8_SM_Y_01`, `MVS_P2_DS1_NM_Z_01`, `MVS_P2_DS3_NM_Z_01`, `MVS_P2_DS5_NM_Z_01`, `MVS_P2_DS7_NM_Z_01`, `MVS_P2_UDS_NM_Z_01`).
- **Independent Test Benchmark:** 10 held-out runs (**untouched throughout**).

### 3.3 Audited Validation vs. Test Metric Sweep Table
Table 3.1 presents the complete metric sweep across decision thresholds $\theta$:

**Table 3.1: Complete Group-Isolated Validation and Test Metric Sweep**
| Decision Threshold ($\theta$) | Validation FPR (%) | Validation Recall (%) | Validation Macro F1 | Test FPR on Held-Out (%) | Test Recall on Held-Out (%) | Test Macro F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.05** | 100.0% | 100.0% | 0.4613 | 100.0% | 100.0% | 0.4355 |
| **0.10** | 100.0% | 100.0% | 0.4613 | 99.7% | 100.0% | 0.4389 |
| **0.15** | 100.0% | 100.0% | 0.4613 | 99.7% | 100.0% | 0.4389 |
| **0.20** | 100.0% | 100.0% | 0.4612 | 98.4% | 99.8% | 0.4516 |
| **0.25** | 100.0% | 99.9% | 0.4611 | 98.1% | 99.7% | 0.4545 |
| **0.30** | 100.0% | 99.9% | 0.4611 | 96.5% | 99.2% | 0.4688 |
| **0.34 (Val Max F1)**| **98.9%** | **99.9%** | **0.4718** | **96.2%** | **98.0%** | **0.4674** |
| **0.40** | 98.7% | 99.6% | 0.4737 | 93.9% | 96.0% | 0.4798 |
| **0.50 (Default)** | **96.3%** | **97.2%** | **0.4864** | **77.3%** | **88.7%** | **0.5605** |
| **0.60** | 95.0% | 89.6% | 0.4663 | 65.8% | 74.7% | 0.5406 |
| **0.70** | 93.6% | 78.1% | 0.4299 | 58.5% | 52.5% | 0.4468 |
| **0.80** | 93.4% | 72.7% | 0.4104 | 56.5% | 34.7% | 0.3486 |
| **0.85 (High $\theta$)**| **93.4%** | **71.0%** | **0.4041** | **56.5%** | **31.3%** | **0.3272** |
| **0.90** | 93.4% | 68.8% | 0.3956 | 55.9% | 27.6% | 0.3051 |
| **0.95** | 92.3% | 64.5% | 0.3824 | 55.9% | 22.6% | 0.2712 |

### 3.4 Key Takeaways on Threshold Tuning:
1. On unseen physical validation runs, healthy samples have predicted damage probabilities $P(\text{Damaged}) \ge 0.175$.
2. For all thresholds $\theta \le 0.30$, `val_fpr` is strictly **100.0%**.
3. **No threshold exists that satisfies $\text{FPR} \le 25\%$ on unseen validation runs.** Even at $\theta = 0.95$, `val_fpr` remains 92.3% (and test FPR is 55.9%, while test damage recall collapses to 22.6%).
4. **Leak-Free Confirmation:** The held-out benchmark test set was never accessed during threshold selection.

---

## 4. Section 3: Dataset and Window-Count Reconciliation

### 4.1 Reconciliation of 5,476 vs. 5,483 Damaged Windows
The exact counts in the serialized test cache ([`hbta_16ch_features_test_stride.npz`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/ML_Experiments/outputs/processed/hbta_16ch_features_test_stride.npz)) across all 50 physical runs are:
- **Total Windows:** **6,850** (non-overlapping 5.0 s windows, 500 samples @ 100 Hz).
- **Healthy Windows ($y=0$):** **1,367** ($19.956\%$).
- **Damaged Windows ($y=1$):** **5,483** ($80.044\%$).

The number **5,476** reported in the preliminary draft originated from subtracting an obsolete pre-filtering estimate of 1,374 healthy windows from the 6,850 total ($6,850 - 1,374 = 5,476$). The difference is exactly **7 windows** ($1,374 - 1,367 = 7$). The ground-truth post-filtering count is **5,483 damaged windows**.

### 4.2 Comprehensive Window Breakdown by Operational Condition
Table 4.1 provides the audited, authoritative window and run count for the entire dataset:

**Table 4.1: Authoritative Dataset Census (All 50 Physical Runs, Non-Overlapping Test Stride)**
| Structural Condition | Operational Traffic | Physical Run Count ($N_{\text{runs}}$) | Window Count ($N_{\text{win}}$) | Cohort Percentage (%) |
| :--- | :--- | :---: | :---: | :---: |
| **Healthy (UDS)** | Quiet (No Train) | 5 runs | 684 | 9.99% |
| **Healthy (UDS)** | Train Active (Yes) | 5 runs | 683 | 9.97% |
| **Total Healthy** | **Combined** | **10 runs** | **1,367** | **19.96%** |
| **Damaged (DS1–DS8)** | Quiet (No Train) | 26 runs | 3,617 | 52.80% |
| **Damaged (DS1–DS8)** | Train Active (Yes) | 14 runs | 1,866 | 27.24% |
| **Total Damaged** | **Combined** | **40 runs** | **5,483** | **80.04%** |
| **Total Benchmark** | **Full Dataset** | **50 runs** | **6,850** | **100.00%** |

In Protocol B (10 held-out test runs):
- **Healthy Test Windows:** 313 (Quiet: 124 in `R03`; Train: 189 in `R08`).
- **Damaged Test Windows:** 1,057 (Quiet: 561 across 4 runs; Train: 496 across 4 runs).
- **Total Test Windows:** 1,370 ($1,057 / 1,370 = \mathbf{77.153\%}$ positive prevalence).

---

## 5. Section 4: Objective D Metric Identity and Evaluation Scope Matrix

To prevent ambiguity, Table 5.1 defines every reported False Positive Rate (FPR) and Recall metric:

**Table 5.1: Exhaustive Metric Mapping for Objective D Findings**
| Metric Value | Underlying Model | Partition Scope | Decision Threshold | Target Subgroup | Sample Size ($N$) | Context & Significance |
| :---: | :--- | :--- | :---: | :--- | :---: | :--- |
| **85.94%** | RF (Run-Balanced) | **Protocol B Held-Out** | $\theta = 0.50$ | All Healthy Windows | 313 windows (2 runs) | Primary supervised benchmark FPR |
| **84.03%** | RF (Class-Balanced) | **Protocol B Held-Out** | $\theta = 0.50$ | All Healthy Windows | 313 windows (2 runs) | Class-balanced RF baseline FPR |
| **74.19%** | RF (Run-Balanced) | **Protocol B Held-Out** | $\theta = 0.50$ | Healthy — Quiet | 124 windows (`R03`) | Baseline false alarm under quiet conditions |
| **93.65%** | RF (Run-Balanced) | **Protocol B Held-Out** | $\theta = 0.50$ | Healthy — Train Active | 189 windows (`R08`) | **+19.46% False Alarm Surge** |
| **92.11%** | RF (Run-Balanced) | **Protocol A 5-Fold OOF** | $\theta = 0.50$ | Healthy — Quiet | 684 windows (5 runs) | Cross-validated quiet false alarms |
| **89.02%** | RF (Run-Balanced) | **Protocol A 5-Fold OOF** | $\theta = 0.50$ | Healthy — Train Active | 683 windows (5 runs) | Cross-validated train false alarms |
| **91.57%** | RF (Run-Balanced) | **Protocol A 5-Fold OOF** | $\theta = 0.50$ | Damaged — Quiet | 3,617 windows (26 runs) | Cross-validated quiet damage recall |
| **92.98%** | RF (Run-Balanced) | **Protocol A 5-Fold OOF** | $\theta = 0.50$ | Damaged — Train Active | 1,866 windows (14 runs) | Cross-validated train damage recall |

---

## 6. Section 5: Three-Class Structural Engineering Taxonomy Verification

### 6.1 Primary Literature Grounding
The structural classification is grounded in peer-reviewed publications on the Hell Bridge Test Arena:
1. **Svendsen, B. T., Frøseth, G. T., Øiseth, O., & Rønnquist, A. (2022).** *"A Data Set from an Extensive Experimental Benchmark Study of the HBTA Bridge Subject to Imposed Damage."* **ASCE Journal of Structural Engineering**, 148(12): 04722007. DOI: [10.1061/(ASCE)ST.1943-541X.0003487](https://doi.org/10.1061/(ASCE)ST.1943-541X.0003487). *(See Section 2: Imposed Damage Program, pp. 2–5)*.
2. **Svendsen, B. T., Frøseth, G. T., Øiseth, O., & Rønnquist, A. (2022).** *"A data-based structural health monitoring approach for damage detection in steel bridges using experimental data."* **Journal of Civil Structural Health Monitoring**, 12(1): 101–115. DOI: [10.1007/s13349-021-00530-8](https://doi.org/10.1007/s13349-021-00530-8). *(See Section 3: Experimental Benchmark Bridge and Imposed Damage, pp. 103–106)*.
3. **Svendsen, B. T., Øiseth, O., Frøseth, G. T., & Rønnquist, A. (2023).** *"A hybrid structural health monitoring approach for damage detection in steel bridges under simulated environmental conditions using numerical and experimental data."* **Engineering Structures**, 294: 116744. DOI: [10.1016/j.engstruct.2023.116744](https://doi.org/10.1016/j.engstruct.2023.116744).

### 6.2 Structural Mechanics Justification
In these studies, damage scenarios were classified into four damage types (DT1–DT4):
- **Class 1: Local Damage (DS1 to DS4) — Secondary Deck-Level Structural System:**
  - *Damage Type 1 (DT1):* Stringer-to-floor-beam connections (DS1: single joint unbolted; DS2: multiple joints unbolted).
  - *Damage Type 2 (DT2):* Stringer cross-beams (DS3: configuration 1 degradation; DS4: configuration 2 degradation).
  - *Engineering Impact:* Confined strictly to deck-panel elements supporting railway sleepers. These affect local deck bending and high-frequency local modes, but have negligible effect on the global bending modes of the main truss walls.
- **Class 2: Global Damage (DS5 to DS8) — Primary Structural Load-Bearing System:**
  - *Damage Type 3 (DT3):* Lateral wind bracing connections (DS5: single joint unbolted; DS6: alternate panel joint unbolted; DS7: multiple joints unbolted). Directly degrades the lateral and torsional rigidity of the overall truss.
  - *Damage Type 4 (DT4):* Floor-beam-to-main-truss girder connection (DS8: single joint unbolted). Disrupts primary vertical load transfer from the floor beam to the main load-bearing truss wall post, generating prominent global modal shifts.

*Resolution of Drafting Typo:*  
The informal phrase *"[DS1–DS7] vs. [DS8]"* in the Phase 5 chat transition was an inadvertent drafting slip. The codebase ([`data_loader.py`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/ML_Experiments/preprocessing/data_loader.py#L52-L78)) and research design have consistently mapped `0 = UDS`, `1 = DS1-DS4 (Local Damage)`, `2 = DS5-DS8 (Global Damage)`.

---

## 7. Section 6: Concise List of Unresolved Scientific & Experimental Limitations

The following inherent limitations of the experimental dataset and supervised methodology are formally documented:
1. **Limited Independent Physical Runs ($N=50$):** Although the dataset provides 6,850 non-overlapping windows (and >13,600 overlapping windows), there are only 50 physical test sessions (10 healthy, 40 damaged). Statistical power at the run level is constrained by $N=50$.
2. **Imbalanced Train-Crossing Distribution:** Adjacent railway traffic events were recorded observationally, resulting in non-uniform distribution across damage states: DS8 contains 0 train runs, DS2 and DS5 contain only 1 train run, whereas DS1, DS3, DS4, DS6, and DS7 contain 2 or 3.
3. **Excitation Mode Domain Shift:** White noise excitation (`NM`) was executed in only 3 of the 50 runs (`MVS_P2_UDS_NM_Z_01`, `MVS_P2_UDS_NM_Z_02`, and `MVS_P2_DS8_NM_Z_01`). Supervised models trained on sine sweeps (`SM`) suffer total domain shift on white noise signals, generating 100% false alarms.
4. **Lack of Long-Term Multi-Seasonal Environmental Data:** All 50 test runs were recorded between September 22 and September 27, 2020 (temperatures 9°C to 15°C). The dataset cannot evaluate long-term freezing/thawing or annual thermal cycles (unlike the multi-year Z24 bridge benchmark).
5. **Feature Representation Overlap in Supervised Classifiers:** As demonstrated in Section 3, threshold shifting cannot resolve the fundamental representation overlap between operational energy surges on a healthy bridge and structural stiffness degradation.

---

## 8. Status and Next Steps

Phase 5.2 final verification and consistency auditing is complete.

- All 5 audit points are resolved and reconciled.
- The revised [`phase5_1_error_analysis.md`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/ML_Experiments/outputs/reports/phase5_1_error_analysis.md) has been updated and archived.
- Supervised models were **not retrained** because the empirical implementations were verified to be correct; previous inconsistencies were isolated to reporting, threshold sorting logic, and drafting nomenclature.
- **Phase 6 has NOT been started.** Execution is paused pending your final review.

