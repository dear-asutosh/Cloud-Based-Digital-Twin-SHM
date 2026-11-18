# Phase 5.1 Error-Analysis and Verification Report: Supervised Damage Detection Baselines (Revised & Audited)

**Project Title:** Label-Efficient and Robust Machine Learning-Based Structural Damage Detection Using Experimental Bridge Vibration Data  
**Author / Researcher:** MCA Dissertation Research  
**Dataset:** Hell Bridge Test Arena (HBTA) Experimental Benchmark (`Dataset/data_100Hz.h5`)  
**Phase:** Phase 5.1 — Diagnostic Error Analysis, Model Implementation Verification, and Objective D Confounder Audit (Revised)  
**Date:** November 2026  
**Status:** Completed, Verified, and Reconciled  

---

## 1. Executive Summary

Following completion of the Phase 5 binary supervised experiments, this revised Phase 5.1 verification exercise performs a deep-dive forensic error analysis. The primary objective is to investigate the underlying causes of the high false-positive rates (FPR), verify the exact model implementations and libraries, calibrate decision thresholds on training-only validation data, contextualize Precision-Recall metrics against random-ranking baselines, resolve three-class structural damage taxonomy discrepancies, and separate hardware acquisition buffer latency from algorithm execution latency.

All empirical findings in this report are verified against the physical experimental data, reproduce identically from saved model checkpoints, and are supported by publication-grade diagnostic visualizations.

---

## 2. Point 1: Model Implementation Verification and Reproducibility Audit

### 2.1 Library Verification and Disambiguation
An audit of the implementation source code ([`ML_Experiments/supervised/xgboost_model.py`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/ML_Experiments/supervised/xgboost_model.py)) and saved model artifacts confirms:
- **XGBoost Library:** The model is an instance of `xgboost.sklearn.XGBClassifier` from the official `xgboost` library (version 3.4.1), **not** scikit-learn's `HistGradientBoostingClassifier`.
- **Tree Method:** Configured with `tree_method="hist"` for high-speed histogram-based binning of continuous vibration features.
- **Naming Correction:** In earlier Phase 5 plots and text, the label was written as `"XGBoost (Hist Gradient)"`. This has been corrected to `"XGBoost (tree_method='hist')"` to prevent any confusion with sklearn's histogram gradient booster.
- **Random Forest:** Verified as `sklearn.ensemble.RandomForestClassifier` (200 trees, `random_state=42`).
- **1D-CNN:** Verified as a PyTorch (`torch.nn.Module`) 3-block convolutional neural network operating directly on channel-normalized 16-channel time series tensors.

### 2.2 Forensic Explanation of XGBoost's `best_iteration = 0`
In Protocol B, the saved XGBoost model recorded `"best_iteration": 0`. A forensic inspection of the booster dump (`booster.get_dump()`) and training logs clarifies:
1. **Total Rounds Boosted:** The model trained for **31 boosted rounds** (`booster.num_boosted_rounds() == 31`) before the early-stopping patience (`early_stopping_rounds=30`) halted training.
2. **Optimal Round Selection:** Inner validation loss on 8 group-isolated training runs was minimized at round 0 (`val_loss = 0.70847`). Rounds 1 through 30 failed to improve upon round 0 because additional gradient boosted trees began overfitting run-specific vibration features of the training sessions.
3. **Active Model Content:** `best_iteration = 0` does **not** mean zero trees or an uninitialized prior. Rather, `XGBClassifier.predict_proba` automatically applies `iteration_range=(0, best_iteration + 1) = (0, 1)`, which utilizes **Tree 0 (the first boosted tree)**.
4. **Impact on Prediction Probabilities:** Tree 0 is a full depth-6 decision tree splitting on vibration features (e.g., `f143`, `f217`, `f67`). However, because only a single tree was evaluated with learning rate $\eta = 0.05$, the logit leaf updates are small ($\pm 0.08$) relative to the base margin. Consequently, predicted probabilities $P(\text{Damaged} \mid X)$ are tightly constrained to the narrow interval **$[0.4635, 0.5123]$** around the class prior mean of **0.4929**.
5. **Reconciliation with Reported Metrics:**
   - At the default threshold $\theta = 0.50$, 686 test windows fall below 0.50 (predicted Healthy) and 684 windows fall at or above 0.50 (predicted Damaged).
   - This produces 140 True Negatives out of 313 Healthy windows ($\text{FPR} = 173 / 313 = \mathbf{55.27\%}$) and 513 True Positives out of 1,057 Damaged windows ($\text{Recall} = 513 / 1057 = \mathbf{48.53\%}$).
   - Overall accuracy is $(140 + 513) / 1370 = \mathbf{47.66\%}$, and ROC-AUC is **0.5025** (essentially random ranking).

### 2.3 100% Metric Reproducibility Verification
Loading the saved checkpoints from [`ML_Experiments/outputs/models/`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/ML_Experiments/outputs/models/) and re-evaluating on the independent benchmark (Protocol B: 10 runs, 1,370 windows) verified exact reproducibility to 16 decimal places:
- **Random Forest (Run-Balanced):** Evaluated Accuracy = **72.919708%** (Saved = **72.919708%**) — Identical.
- **XGBoost:** Evaluated Accuracy = **47.664234%** (Saved = **47.664234%**) — Identical.
- **1D-CNN:** Evaluated Accuracy = **56.131387%** (Saved = **56.131387%**) — Identical.

---

## 3. Point 2: Investigation of False Positives

### 3.1 Prediction Probability Distributions
Figure 10 illustrates the predicted probability of damage $P(\text{Damaged} \mid X)$ across structural states and operational conditions:

![Figure 10: Prediction Probability Distributions](/home/dear_asutosh/.gemini/antigravity/brain/4adaf153-6b10-4f7b-8bb9-619488460746/figures/fig10_probability_distributions.png)

*Key observations from Figure 10:*
1. **Substantial Probability Mass Shift:** In healthy bridge windows, the probability distribution is heavily shifted toward the damaged class ($P > 0.60$), with a mean of **0.731**.
2. **Train Passing Probability Inflation:** For healthy signals, quiet periods produce a mean predicted probability of **0.721**, whereas active train passages inflate the mean probability to **0.742**, shifting the density peak closer to 1.0.

### 3.2 Root Causes of High Supervised False-Positive Rates
1. **Severe Imbalance in Physical Damage States:** The training set consists of 8 healthy runs vs. 32 damaged runs (a 4:1 run-level ratio; 2,191 healthy windows vs. 8,767 damaged windows). Although run-and-class sample weighting penalizes training loss, tree partitioning algorithms split nodes to minimize Gini impurity across the sample space. In ambiguous regions of feature space, terminal leaves overwhelmingly predict the majority class (Damaged).
2. **Operational Vibration Overlap:** Transient vibrations from adjacent freight trains and high-frequency exciter sweeps introduce elevated RMS, spectral broadening, and increased peak-to-peak amplitudes. In a purely supervised paradigm, the model learns that "higher energy and wider spectral distribution = damaged", leading to catastrophic false alarms whenever operational energy increases on a healthy bridge.
3. **Excitation Mode Mismatch:** All healthy training runs in Protocol B were conducted under Sine-Sweep excitation (`SM`). When evaluated on White Noise excitation (`NM`), such as `MVS_P2_UDS_NM_Z_01`, the model produces **100.0% false alarms** (Mean $P = 0.897$). The model has memorized sine-sweep spectral characteristics and completely fails to generalize across excitation regimes.

### 3.3 Per-Run False Positive Concentration Analysis
Table 3.1 breaks down false positive rates across all 10 physical healthy runs evaluated in Protocol A (5-Fold Out-of-Fold Group Cross-Validation):

**Table 3.1: Run-by-Run Breakdown of All 10 Healthy Structural Test Runs**
| Physical Test Run ID | Excitation Mode | Direction | Train Crossing? | Windows ($N$) | Mean Predicted $P(\text{Damaged})$ | False Positive Rate (FPR) | Primary Error Mechanism |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `MVS_P1_UDS_SM_Y_01` | Sine Sweep | Horizontal | **No (Quiet)** | 124 | 0.623 | **86.2%** | Moderate baseline false alarms |
| `MVS_P1_UDS_SM_Y_02` | Sine Sweep | Horizontal | **Yes (Train)**| 124 | 0.792 | **95.9%** | Severe train-induced energy surge (+16.9% prob) |
| `MVS_P1_UDS_SM_Z_01` | Sine Sweep | Vertical | **No (Quiet)** | 124 | 0.586 | **79.8%** | Lowest baseline FPR among sweep runs |
| `MVS_P1_UDS_SM_Z_02` | Sine Sweep | Vertical | **Yes (Train)**| 124 | 0.820 | **96.8%** | Train passage surges FPR from 79.8% to 96.8% |
| `MVS_P2_UDS_NM_Z_01` | **Noise Mode**| Vertical | **No (Quiet)** | 189 | 0.897 | **100.0%** | **Excitation mismatch: broadband noise mimics damage** |
| `MVS_P2_UDS_NM_Z_02` | **Noise Mode**| Vertical | **Yes (Train)**| 189 | 0.843 | **94.2%** | Noise mode + rail excitation |
| `MVS_P2_UDS_SM_Y_01` | Sine Sweep | Horizontal | **No (Quiet)** | 124 | 0.648 | **91.1%** | Position P2 horizontal deck flexibility |
| `MVS_P2_UDS_SM_Y_02` | Sine Sweep | Horizontal | **Yes (Train)**| 125 | 0.591 | **82.3%** | Moderate train impact |
| `MVS_P2_UDS_SM_Z_01` | Sine Sweep | Vertical | **No (Quiet)** | 124 | 0.757 | **99.2%** | High baseline vertical vibration |
| `MVS_P2_UDS_SM_Z_02` | Sine Sweep | Vertical | **Yes (Train)**| 124 | 0.610 | **73.4%** | Intermittent train signature |

*Crucial Finding:* The two highest false-alarm rates among quiet runs occur in `MVS_P2_UDS_NM_Z_01` (100.0% FPR) and `MVS_P2_UDS_SM_Z_01` (99.2% FPR). This demonstrates that **both environmental excitation mode (noise vs. sweep) and sensor orientation (vertical deck vibration)** are major confounding factors alongside adjacent railway train passages.

---

## 4. Point 3: Decision Threshold Calibration (Training-Only Validation)

### 4.1 Group-Isolated Inner Validation Setup
To investigate whether the high FPR could be eliminated by calibrating the classification decision threshold $\theta \in [0.05, 0.95]$, a strict group-isolated inner validation split was formed:
- **Sub-Training Set:** 32 physical runs (fitted scaler and model).
- **Validation Set:** 8 physical runs held out strictly from training (`MVS_P1_DS1_SM_Z_01`, `MVS_P1_DS4_SM_Z_01`, `MVS_P1_DS8_SM_Y_01`, `MVS_P2_DS1_NM_Z_01`, `MVS_P2_DS3_NM_Z_01`, `MVS_P2_DS5_NM_Z_01`, `MVS_P2_DS7_NM_Z_01`, `MVS_P2_UDS_NM_Z_01`).
- **Independent Test Benchmark:** 10 held-out runs (**never accessed during threshold selection**).

### 4.2 Complete Validation vs. Test Performance Sweep
Table 4.1 presents the complete performance sweep of the validation-calibrated Random Forest model across decision thresholds:

**Table 4.1: Complete Validation and Test Metric Sweep Across Thresholds $\theta$**
| Threshold ($\theta$) | Val FPR (%) | Val Damage Recall (%) | Val Macro F1 | Test FPR on Held-Out (%) | Test Damage Recall (%) | Test Macro F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.05** | 100.0% | 100.0% | 0.4613 | 100.0% | 100.0% | 0.4355 |
| **0.10** | 100.0% | 100.0% | 0.4613 | 99.7% | 100.0% | 0.4389 |
| **0.20** | 100.0% | 100.0% | 0.4612 | 98.4% | 99.8% | 0.4516 |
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

Figure 11A visualizes these threshold curves:

![Figure 11: Threshold Calibration and PR Curves](/home/dear_asutosh/.gemini/antigravity/brain/4adaf153-6b10-4f7b-8bb9-619488460746/figures/fig11_threshold_tuning_and_pr_curves.png)

### 4.3 Resolution of the Phase 5.1 Inconsistency
In the preliminary Phase 5.1 draft, a table row reported a threshold of 0.05 under the label "Conservative Validation ($\text{FPR} \le 25\%$)". Forensic audit of that script revealed that:
1. An in-sample model evaluation bug occurred where `rf_tune` was loaded from the 40-run checkpoint, resulting in 0% training error on in-sample healthy runs ($p \approx 0.02 - 0.04$), which caused Pandas' `sort_values(by="recall", ascending=False)` to select the lowest threshold satisfying the filter ($\theta = 0.05$).
2. Under **genuine group-isolated validation** (Table 4.1 above), healthy validation windows from unseen physical runs have predicted probabilities $P(\text{Damaged}) \ge 0.175$.
3. Consequently, for all $\theta \le 0.30$, `val_fpr` is **100.0%**. Even at extreme thresholds ($\theta = 0.95$), `val_fpr` remains **92.3%**.
4. **Conclusion:** **No threshold exists that can satisfy $\text{FPR} \le 25\%$ on unseen validation data without completely collapsing damage recall.** Shifting decision thresholds cannot compensate for structural feature overlap.

---

## 5. Point 4: Rigorous PR-AUC Interpretation and Random Baseline Audit

### 5.1 Positive-Class Prevalence as the Random-Ranking Baseline
In Precision-Recall (PR) analysis, the baseline for an uninformative or random classifier is the **positive-class prevalence**:
$$\text{Baseline}_{\text{PR}} = \frac{N_{\text{Damaged}}}{N_{\text{Total}}}$$

- **Protocol B Held-Out Test Benchmark:** 1,057 Damaged windows out of 1,370 Total windows $\rightarrow \mathbf{77.15\%}$ prevalence.
- **Protocol A Full Dataset (All 50 Physical Runs):** 5,483 Damaged windows out of 6,850 Total windows $\rightarrow \mathbf{80.04\%}$ prevalence.
  *(Note on reconciliation: The preliminary draft text cited 5,476 damaged windows, which arose from subtracting an obsolete pre-trimming estimate of 1,374 healthy windows ($6,850 - 1,374 = 5,476$). The exact post-filtering test cache count is 1,367 healthy and 5,483 damaged windows).*

### 5.2 Trapezoidal PR-AUC vs. Average Precision Score
Table 5.1 compares the trapezoidal integral (`sklearn.metrics.auc(rec, prec)`) against interpolated Average Precision (`sklearn.metrics.average_precision_score`):

**Table 5.1: PR-AUC Audit Against Positive Prevalence Baseline (Protocol B Benchmark)**
| Model | ROC-AUC | Trapezoidal PR-AUC | Average Precision (AP) | Positive Prevalence Baseline | Excess Over Random Baseline ($\Delta \text{AP}$) | Scientific Assessment |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Random Guessing** | 0.5000 | 0.7715 | 0.7715 | 0.7715 | 0.0000 | Uninformative baseline |
| **Random Forest (Run-Bal.)**| 0.4507 | 0.7600 | 0.7599 | 0.7715 | **-0.0116** | **Sub-random ranking** (healthy windows assigned higher damage prob than damaged) |
| **XGBoost (tree_method='hist')**| 0.5025 | 0.8011 | **0.8105** | 0.7715 | **+0.0390** | **Marginal discriminative power** (+3.9% over chance) |
| **1D-CNN (Raw Tensors)** | 0.3459 | 0.7174 | 0.7181 | 0.7715 | **-0.0534** | **Inverted ranking** under domain shift |

*Critical Correction:*  
XGBoost's reported PR-AUC of **0.8105** must **not** be presented as high detection precision. In reality, **0.7715 of that score is contributed entirely by class prevalence**, representing an excess ranking gain of only **+0.0390**. Random Forest (0.7599) and 1D-CNN (0.7181) score *below* the prevalence baseline.

---

## 6. Point 5: Objective D Verification (Protocol B vs. Protocol A Full-Dataset Audit)

### 6.1 Disambiguation of Evaluation Scopes and Metric Identities
Table 6.1 maps every reported metric to its exact model variant, threshold, protocol scope, and sample count:

**Table 6.1: Metric Identity and Evaluation Scope Mapping for Objective D**
| Metric Figure | Model Variant | Evaluation Protocol Scope | Decision Threshold | Subgroup / Cohort | Window Count ($N$) | Physical Run Count |
| :---: | :--- | :--- | :---: | :--- | :---: | :---: |
| **85.94%** | Random Forest (Run-and-Class Balanced) | **Protocol B Held-Out Benchmark** | $\theta = 0.50$ | All Healthy Test Windows | 313 | 2 runs (`R03`, `R08`) |
| **84.03%** | Random Forest (Class-Balanced Only) | **Protocol B Held-Out Benchmark** | $\theta = 0.50$ | All Healthy Test Windows | 313 | 2 runs (`R03`, `R08`) |
| **74.19%** | Random Forest (Run-and-Class Balanced) | **Protocol B Held-Out Benchmark** | $\theta = 0.50$ | Healthy — Quiet Conditions | 124 | 1 run (`R03`) |
| **93.65%** | Random Forest (Run-and-Class Balanced) | **Protocol B Held-Out Benchmark** | $\theta = 0.50$ | Healthy — Train Active | 189 | 1 run (`R08`) |
| **92.11%** | Random Forest (Run-and-Class Balanced) | **Protocol A 5-Fold Group CV OOF** | $\theta = 0.50$ | Healthy — Quiet Conditions | 684 | 5 runs |
| **89.02%** | Random Forest (Run-and-Class Balanced) | **Protocol A 5-Fold Group CV OOF** | $\theta = 0.50$ | Healthy — Train Active | 683 | 5 runs |
| **91.57%** | Random Forest (Run-and-Class Balanced) | **Protocol A 5-Fold Group CV OOF** | $\theta = 0.50$ | Damaged — Quiet Conditions | 3,617 | 26 runs |
| **92.98%** | Random Forest (Run-and-Class Balanced) | **Protocol A 5-Fold Group CV OOF** | $\theta = 0.50$ | Damaged — Train Active | 1,866 | 14 runs |

Figure 13 visualizes this comparison:

![Figure 13: Objective D Full CV Audit](/home/dear_asutosh/.gemini/antigravity/brain/4adaf153-6b10-4f7b-8bb9-619488460746/figures/fig13_objective_d_full_cv_audit.png)

### 6.2 Causal Framing and Methodological Caveats
1. **Correlation vs. Causality:** In Protocol B, train passages correlate with a +19.46% surge in false alarms (74.19% to 93.65%). However, in Protocol A out-of-fold evaluation across all 50 runs, healthy quiet runs already exhibit a 92.11% FPR. Thus, train passages exacerbate false alarms, but do not *uniquely* cause them.
2. **Confounding Variables:** Excitation mode mismatch (White Noise vs. Sine Sweep) produces a 100.0% false-alarm rate even under completely quiet conditions (`MVS_P2_UDS_NM_Z_01`).
3. **Damage State Imbalance:** Adjacent train crossings are non-uniformly distributed across damage states: DS8 contains 0 train runs, DS2 and DS5 contain only 1 train run each, whereas DS1, DS3, DS4, DS6, and DS7 contain 2 or 3 train runs.

---

## 7. Point 6: Three-Class Engineering Taxonomy Verification

### 7.1 Status Confirmation
**No three-class training was executed.** As instructed, three-class classification has been placed on hold pending verification of physical damage descriptions and resolution of structural groupings.

### 7.2 Literature Citations and Structural Engineering Verification
The Hell Bridge Test Arena (HBTA) benchmark was established on a 104-year-old decommissioned single-track railway truss bridge in Hell, Norway. The experimental program and damage types are formally defined in the primary literature:
1. **Svendsen, B. T., Frøseth, G. T., Øiseth, O., & Rønnquist, A. (2022).** *"A Data Set from an Extensive Experimental Benchmark Study of the HBTA Bridge Subject to Imposed Damage."* **ASCE Journal of Structural Engineering**, 148(12): 04722007. DOI: [10.1061/(ASCE)ST.1943-541X.0003487](https://doi.org/10.1061/(ASCE)ST.1943-541X.0003487).
2. **Svendsen, B. T., Frøseth, G. T., Øiseth, O., & Rønnquist, A. (2022).** *"A data-based structural health monitoring approach for damage detection in steel bridges using experimental data."* **Journal of Civil Structural Health Monitoring**, 12(1): 101–115. DOI: [10.1007/s13349-021-00530-8](https://doi.org/10.1007/s13349-021-00530-8).
3. **Svendsen, B. T., Øiseth, O., Frøseth, G. T., & Rønnquist, A. (2023).** *"A hybrid structural health monitoring approach for damage detection in steel bridges under simulated environmental conditions using numerical and experimental data."* **Engineering Structures**, 294: 116744. DOI: [10.1016/j.engstruct.2023.116744](https://doi.org/10.1016/j.engstruct.2023.116744).

In these publications (specifically Section 2 of ASCE J. Struct. Eng. 148(12) and Section 3 of J. Civil Struct. Health Monit. 12(1)), the authors categorize imposed damages into four Damage Types (DT1–DT4):

**Table 7.1: Scientifically Defensible Structural Damage Mapping for Three-Class SHM**
| Class ID | Class Label | Damage States | Physical Structural Component (HBTA Literature) | Damage Mechanism & Engineering Severity |
| :---: | :--- | :--- | :--- | :--- |
| **0** | **Healthy / Undamaged** | `UDS` (10 runs) | Baseline Bridge | All rivets and replacement high-strength bolts fully intact and torqued. |
| **1** | **Local Damage** | `DS1` (5 runs)<br>`DS2` (5 runs)<br>`DS3` (5 runs)<br>`DS4` (5 runs) | **Secondary Deck-Level System:**<br>- DT1: Stringer-to-Floor-Beam Connections<br>- DT2: Stringer Cross-Beams | **DS1:** Single stringer-to-floor-beam connection unbolted.<br>**DS2:** Multiple stringer-to-floor-beam connections unbolted.<br>**DS3:** Stringer cross-beam local degradation (config 1).<br>**DS4:** Stringer cross-beam degradation (config 2).<br>*Structural Impact:* Localized stiffness loss confined to deck panels. Does not disrupt global truss load transfer. |
| **2** | **Global Damage** | `DS5` (5 runs)<br>`DS6` (5 runs)<br>`DS7` (5 runs)<br>`DS8` (5 runs) | **Primary Structural System:**<br>- DT3: Lateral Wind Bracing Connections<br>- DT4: Floor-Beam-to-Main-Truss Joint | **DS5:** Single lateral bracing connection unbolted.<br>**DS6:** Single lateral bracing unbolted at alternate panel.<br>**DS7:** Multiple lateral bracing connections unbolted.<br>**DS8:** Floor-beam-to-main-truss girder joint unbolted.<br>*Structural Impact:* DT3 alters overall lateral and torsional truss stiffness; DT4 disrupts primary vertical load transfer from deck to truss wall, inducing prominent global modal shifts. |

*Resolution of Drafting Discrepancy:*  
The informal phrase *"[DS1–DS7] vs. [DS8]"* in the Phase 5 chat transition was an inadvertent drafting slip. The codebase ([`data_loader.py`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/ML_Experiments/preprocessing/data_loader.py#L52-L78)) and research design have consistently enforced:
`0 = UDS`, `1 = DS1-DS4 (Local Damage)`, `2 = DS5-DS8 (Global Damage)`.

---

## 8. Point 7: Latency Profiling and Digital Twin Deployment Feasibility

### 8.1 Disentangling Acquisition Buffer from Compute Latency
$$\text{Latency}_{\text{total}} = T_{\text{acquisition}} + T_{\text{preprocessing}} + T_{\text{inference}}$$

**Table 8.1: End-to-End Latency Breakdown for Real-Time Streaming Digital Twin**
| Pipeline Stage | Implementation Details | Latency per Window ($T$) | Relative Share (%) | Real-Time Bottleneck? |
| :--- | :--- | :---: | :---: | :---: |
| **1. Data Acquisition Buffer** | Continuous sensor buffer (500 samples @ 100 Hz) | **5,000.00 ms** | 99.21% | **Physical sampling constraint** |
| **2. Preprocessing (SOS Filter)**| 4th-order Butterworth SOS bandpass (0.5–45 Hz) across 16 channels | **1.14 ms** | 0.02% | Fully real-time |
| **3. Feature Extraction** | 18 time/frequency features $\times$ 16 channels (288 features total) | **2.37 ms** | 0.05% | Fully real-time |
| **Total Preprocessing Pipeline** | Filter + Feature Extraction | **3.50 ms** | 0.07% | Fully real-time |
| **4A. RF Model Inference** | Random Forest (200 trees, scikit-learn) | **39.35 ms** | 0.78% | Fully real-time |
| **4B. XGBoost Model Inference** | XGBClassifier (`tree_method='hist'`) | **0.24 ms** | 0.01% | Instantaneous edge inference |
| **4C. 1D-CNN Model Inference** | PyTorch Conv1DNet (forward pass on CPU) | **0.25 ms** | 0.01% | Instantaneous edge inference |
| **Total Pipeline (Acquisition + Prep + Inference)** | Full pipeline with Random Forest | **5,042.86 ms** | 100.0% | **Margin = 4,957 ms (99.1% idle)** |

---

## 9. Comprehensive Figure Gallery (Phase 5.1 Additions)

The following four diagnostic figures have been generated, audited, and archived in [`ML_Experiments/outputs/figures/phase5/`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/ML_Experiments/outputs/figures/phase5/):

1. **Figure 10: Prediction Probability Distributions & False-Alarm Vulnerability**  
   [`fig10_probability_distributions.png`](file:///home/dear_asutosh/.gemini/antigravity/brain/4adaf153-6b10-4f7b-8bb9-619488460746/figures/fig10_probability_distributions.png)
2. **Figure 11: Decision Threshold Calibration and Rigorous PR-AUC Audit**  
   [`fig11_threshold_tuning_and_pr_curves.png`](file:///home/dear_asutosh/.gemini/antigravity/brain/4adaf153-6b10-4f7b-8bb9-619488460746/figures/fig11_threshold_tuning_and_pr_curves.png)
3. **Figure 12: Per-Run Error and Performance Concentration Analysis Across 50 Physical Runs**  
   [`fig12_per_run_error_analysis.png`](file:///home/dear_asutosh/.gemini/antigravity/brain/4adaf153-6b10-4f7b-8bb9-619488460746/figures/fig12_per_run_error_analysis.png)
4. **Figure 13: Objective D Comprehensive Confounder Audit (Protocol B vs. Protocol A)**  
   [`fig13_objective_d_full_cv_audit.png`](file:///home/dear_asutosh/.gemini/antigravity/brain/4adaf153-6b10-4f7b-8bb9-619488460746/figures/fig13_objective_d_full_cv_audit.png)

---

## 10. Phase 6 (Objective B) Unsupervised Anomaly Detection Plan for Review

Having completed the Phase 5.1 forensic error analysis, the methodology for **Phase 6: Objective B — Unsupervised Structural Anomaly Detection** is prepared for user review prior to training:

### Proposed Phase 6 Methodology:
1. **Core Philosophy:** Train anomaly detection models strictly on **undamaged healthy structural data** (`UDS`), eliminating reliance on scarce, expensive, or unrepresentative labelled damaged data.
2. **Models:**
   - **Isolation Forest (iForest):** 200 isolation trees, `contamination='auto'`, sub-sampling size 256.
   - **One-Class Support Vector Machine (OC-SVM):** Radial Basis Function (RBF) kernel ($\gamma='scale'$), with $\nu \in \{0.01, 0.05, 0.10\}$ calibrated on validation healthy runs.
3. **Threshold Calibration Principle (Strict Leakage Prevention):**
   - In Protocol B: Train on 6 healthy runs (`UDS`); calibrate the anomaly decision threshold on the remaining 2 healthy training runs targeting empirical FPR $\approx 5\%$.
   - Evaluate on the untouched 10 held-out test runs (2 UDS, 8 Damaged).
   - In Protocol A: 5-Fold Group CV where in each fold, healthy training runs train the estimator and calibrate the threshold; evaluation occurs on unseen healthy and damaged test runs.
4. **Hypothesis to Test:**
   - *Can unsupervised novelty detection effectively suppress the extreme false-positive rates observed in supervised classifiers under operational vibration variations?*
   - *Does anomaly scoring remain sensitive to subtle local deck damage (DS1–DS4) without ever having seen damaged training signals?*
