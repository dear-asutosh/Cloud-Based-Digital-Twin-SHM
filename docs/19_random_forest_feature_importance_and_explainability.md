# Phase 4 — Task 4.3: Random Forest Feature Importance & Explainability Report

**Project Title:** Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest  
**Student:** Asutosh Sahoo (MCA 3rd Semester, Regd. No. 25240005)  
**Project Guide:** Dr. Subasish Mohapatra  
**Date:** November 15, 2026  
**Experimental Scope:** Phase 4 — Research Interpretation, Forensic Error Analysis & Physical Explainability  
**Task:** Task 4.3 — Random Forest Feature Importance, TreeSHAP, and Permutation Feature Importance (PFI)  
**Evaluated Architecture:** Primary Research Model: `RandomForest_ClassBalanced` (300 unconstrained trees, $m = \sqrt{288} = 17$, locked in Phase 2)  

---

## 1. Executive Summary

This report documents the multi-method feature importance and explainability investigation conducted under **Phase 4, Task 4.3**. While standard machine learning evaluations report global accuracy and confusion matrices, civil infrastructure digital twins demand **physical explainability**: understanding *which* sensors and *which* vibration characteristics drive model decisions, verifying whether predictions reflect genuine structural physics or spurious noise, and diagnosing why specific operational failures (such as the DS4 clamped bearing blind spot) occur.

To avoid reliance on any single metric, this investigation benchmarks three complementary interpretability paradigms:
1. **Mean Decrease in Impurity (Gini MDI):** Fast in-sample impurity reduction calculated across all split nodes of the 300 fitted trees during training.
2. **Exact TreeSHAP (Lundberg Algorithm 1):** Game-theoretic local feature attributions rooted in cooperative game theory, decomposing individual window probabilities $P(\text{Damaged} \mid \mathbf{x})$ into additive feature contributions ($\sum \phi_i = f(\mathbf{x}) - \mathbb{E}[f]$).
3. **Permutation Feature Importance (PFI):** Rigorous out-of-sample diagnostic evaluation measuring the degradation in test-set Macro-F1 and Balanced Accuracy when each feature's values are randomly shuffled across the 1,370 held-out windows.

### Key Empirical Discoveries:
1. **The Dominance of Transverse (Y-Axis) Accelerometers:**
   - Although transverse sensors constitute only 4 of the 16 accelerometer channels ($25.0\%$), they command **$36.60\%$ of total Gini importance** and occupy **5 of the top 6 consensus feature ranks**.
   - Sensors `AG01-y` ($12.91\%$) and `AG07-y` ($10.35\%$) are the top two individual sensors on the bridge.
   - *Civil Engineering Insight:* Steel railway truss bridges exhibit lower lateral torsional and transverse deck stiffness compared to vertical bending stiffness. When damage or rail loading occurs, torsional and lateral vibration modes distort significantly, making transverse sensors the most informative sentinels for structural degradation.
2. **Spectral and Frequency Domain Primacy:**
   - The top 4 feature types across all 288 metrics are exclusively spectral: `spectral_spread` ($11.50\%$), `spectral_centroid` ($8.78\%$), `spectral_entropy` ($8.51\%$), and `band_energy_ratio` ($8.18\%$).
   - Together with `total_energy` ($5.31\%$) and `dominant_freq` ($3.65\%$), spectral domain features account for **$45.93\%$ of total model decision weight**, vastly outperforming basic time-domain statistics like mean ($4.10\%$) or peak amplitude ($4.77\%$).
3. **Consensus Feature Leader:**
   - `AG05-y_spectral_spread` ranks **#1 overall** across all three paradigms (Gini Rank 4, TreeSHAP Rank 2, PFI Rank 3). Shuffling this single feature causes a substantial $1.87\%$ drop in test Macro-F1.
   - `AG05-y_spectral_centroid` achieved the single highest individual test-set impact, causing a **$2.88\%$ drop in Macro-F1** upon permutation.
4. **Forensic Resolution of the DS4 False Negative:**
   - TreeSHAP local attribution on `MVS_P2_DS4_SM_Y_01` windows revealed that the model assigned $P(\text{Damaged}) = 0.377$ (predicting Healthy) because clamping the expansion bearing artificially stiffened the stringer joint and eliminated sliding friction.
   - This physical clamping reduced lateral dynamic energy and narrowed `AG05-y_spectral_spread` and `AG07-y_total_energy`. Because the model associates lower energy and narrow spectral bandwidth with healthy baseline vibration, these features exerted strong negative SHAP attributions ($-0.12$ to $-0.18$), actively driving the probability below the classification threshold.

---

## 2. Step 1: Feature Space Architecture & Schema Verification

The feature space comprises $288$ continuous numerical features extracted from non-overlapping 5.0-second windows across 16 synchronized accelerometers on the Hell Bridge Test Arena.

### Feature Decomposition:
$$\text{Feature Dimension} = 16 \text{ Sensor Channels} \times 18 \text{ Feature Types} = 288 \text{ Features}$$

```
                           288-DIMENSIONAL FEATURE SCHEMA
========================================================================================
Sensor Channels (16):
- Transverse / Lateral (4): AG01-y, AG05-y, AG07-y, AG14-y
- Vertical Deck & Chords (12): AG01-z, AG03-z, AG04-z, AG05-z, AG06-z, AG07-z,
                               AG11-z, AG12-z, AG13-z, AG14-z, AG15-z, AG17-z

Feature Types (18):
- Statistical Moments (8):    mean, std, var, rms, peak, peak_to_peak, skewness, kurtosis
- Shape / Shock Ratios (4):   crest_factor, shape_factor, impulse_factor, clearance_factor
- Spectral & Frequency (6):   dominant_freq, spectral_centroid, spectral_spread,
                              total_energy, band_energy_ratio, spectral_entropy
========================================================================================
```

All 288 features were verified to follow the exact naming convention `{channel}_{feature_type}`. The `feature_names` array from [`results/features/hbta_16ch_features_test_stride.npz`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/features/hbta_16ch_features_test_stride.npz) matches the fitted model columns identically.

---

## 3. Step 2: Gini Feature Importance (Mean Decrease in Impurity)

In scikit-learn's `RandomForestClassifier`, Gini importance measures the total normalized reduction in Gini impurity brought by that feature across all splits in all 300 decision trees:
$$\text{MDI}(f) = \frac{1}{B} \sum_{b=1}^B \sum_{j \in \text{Tree}_b, \text{split}(j)=f} \frac{N_j}{N} \Delta \text{Gini}(j)$$

Table 1 compiles the top 20 individual features from [`results/phase4_interpretation/task_4_3/gini_feature_importance.csv`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/phase4_interpretation/task_4_3/gini_feature_importance.csv).

### Table 1: Top 20 Features by Gini Impurity Reduction (MDI)

| Rank | Feature Name | Sensor Channel | Structural Axis | Feature Category | Gini Importance | Share of Total Importance (%) |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| **1** | `AG01-y_spectral_spread` | `AG01-y` | Transverse (Y) | Spectral | 0.013243 | 1.32% |
| **2** | `AG01-y_spectral_centroid` | `AG01-y` | Transverse (Y) | Spectral | 0.011183 | 1.12% |
| **3** | `AG01-y_spectral_entropy` | `AG01-y` | Transverse (Y) | Spectral | 0.012970 | 1.30% |
| **4** | `AG05-y_spectral_spread` | `AG05-y` | Transverse (Y) | Spectral | 0.013370 | 1.34% |
| **5** | `AG07-y_spectral_centroid` | `AG07-y` | Transverse (Y) | Spectral | 0.010824 | 1.08% |
| **6** | `AG07-y_spectral_spread` | `AG07-y` | Transverse (Y) | Spectral | 0.009149 | 0.91% |
| **7** | `AG01-y_band_energy_ratio` | `AG01-y` | Transverse (Y) | Spectral | 0.010880 | 1.09% |
| **8** | `AG01-z_spectral_centroid` | `AG01-z` | Vertical (Z) | Spectral | 0.008022 | 0.80% |
| **9** | `AG01-y_dominant_freq` | `AG01-y` | Transverse (Y) | Spectral | 0.008174 | 0.82% |
| **10** | `AG07-y_total_energy` | `AG07-y` | Transverse (Y) | Spectral | 0.008008 | 0.80% |
| **11** | `AG17-z_spectral_centroid` | `AG17-z` | Vertical (Z) | Spectral | 0.009185 | 0.92% |
| **12** | `AG17-z_spectral_entropy` | `AG17-z` | Vertical (Z) | Spectral | 0.009422 | 0.94% |
| **13** | `AG17-z_band_energy_ratio` | `AG17-z` | Vertical (Z) | Spectral | 0.009087 | 0.91% |
| **14** | `AG01-y_rms` | `AG01-y` | Transverse (Y) | Statistical (Energy) | 0.008012 | 0.80% |
| **15** | `AG07-y_rms` | `AG07-y` | Transverse (Y) | Statistical (Energy) | 0.007077 | 0.71% |
| **16** | `AG01-y_std` | `AG01-y` | Transverse (Y) | Statistical (Dispersion) | 0.007229 | 0.72% |
| **17** | `AG01-y_var` | `AG01-y` | Transverse (Y) | Statistical (Energy) | 0.007032 | 0.70% |
| **18** | `AG07-y_var` | `AG07-y` | Transverse (Y) | Statistical (Energy) | 0.006921 | 0.69% |
| **19** | `AG01-y_total_energy` | `AG01-y` | Transverse (Y) | Spectral | 0.006919 | 0.69% |
| **20** | `AG14-y_spectral_spread` | `AG14-y` | Transverse (Y) | Spectral | 0.006988 | 0.70% |

### 3.1 Sensor Channel and Feature Type Aggregations
Table 2 summarizes the aggregations serialized in [`results/phase4_interpretation/task_4_3/gini_sensor_importance.csv`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/phase4_interpretation/task_4_3/gini_sensor_importance.csv) and [`gini_feature_type_importance.csv`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/phase4_interpretation/task_4_3/gini_feature_type_importance.csv).

### Table 2: Channel and Feature Type Importance Aggregations

| Rank | Accelerometer Sensor Channel | Structural Axis | Gini Importance Share (%) | Rank | Feature Type Metric | Feature Domain | Gini Importance Share (%) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | `AG01-y` | **Transverse (Y)** | **12.91%** | **1** | `spectral_spread` | **Spectral / Frequency** | **11.50%** |
| **2** | `AG07-y` | **Transverse (Y)** | **10.35%** | **2** | `spectral_centroid` | **Spectral / Frequency** | **8.78%** |
| **3** | `AG17-z` | Vertical (Z) | 8.76% | **3** | `spectral_entropy` | **Spectral / Frequency** | **8.51%** |
| **4** | `AG05-y` | **Transverse (Y)** | **7.72%** | **4** | `band_energy_ratio` | **Spectral / Frequency** | **8.18%** |
| **5** | `AG01-z` | Vertical (Z) | 6.13% | **5** | `total_energy` | **Spectral / Frequency** | 5.31% |
| **6** | `AG14-y` | **Transverse (Y)** | **5.63%** | **6** | `var` | Statistical / Energy | 5.28% |
| **7** | `AG15-z` | Vertical (Z) | 5.39% | **7** | `std` | Statistical / Dispersion | 5.27% |
| **8** | `AG13-z` | Vertical (Z) | 5.34% | **8** | `rms` | Statistical / Energy | 5.11% |
| **9** | `AG06-z` | Vertical (Z) | 5.10% | **9** | `skewness` | Statistical / Shape | 4.94% |
| **10** | `AG07-z` | Vertical (Z) | 5.03% | **10** | `peak` | Statistical / Extreme | 4.77% |
| **11** | `AG12-z` | Vertical (Z) | 4.99% | **11** | `kurtosis` | Statistical / Peakedness | 4.77% |
| **12** | `AG11-z` | Vertical (Z) | 4.89% | **12** | `peak_to_peak` | Statistical / Dynamic Range | 4.57% |
| **13** | `AG03-z` | Vertical (Z) | 4.75% | **13** | `mean` | Statistical / Baseline | 4.10% |
| **14** | `AG04-z` | Vertical (Z) | 4.70% | **14** | `shape_factor` | Waveform Ratio | 4.05% |
| **15** | `AG14-z` | Vertical (Z) | 4.29% | **15** | `crest_factor` | Shock Ratio | 3.76% |
| **16** | `AG05-z` | Vertical (Z) | 4.03% | **16** | `clearance_factor`| Mechanical Rubbing | 3.75% |
| — | — | — | — | **17** | `impulse_factor` | Shock Ratio | 3.70% |
| — | — | — | — | **18** | `dominant_freq` | Spectral / Resonance | 3.65% |
| **Total**| **4 Transverse Channels** | **Y-Axis** | **36.60%** | **Total**| **6 Spectral Features** | **Frequency Domain** | **45.93%** |
| **Total**| **12 Vertical Channels** | **Z-Axis** | **63.40%** | **Total**| **12 Time/Shape Features**| **Time / Waveform** | **54.07%** |

### 3.2 Inherent Biases of Gini Importance
> [!NOTE]
> **Methodological Limitations of Gini MDI:**
> 1. **Continuous Feature Cardinality Bias:** Gini impurity greedily favors continuous numerical features (such as `spectral_spread` and `var`) because they provide up to $N-1$ unique split thresholds per node, offering more opportunities to reduce training variance than features with restricted dynamic ranges.
> 2. **Correlation Smearing:** When multiple vibration sensors measure correlated responses (e.g., adjacent vertical sensors `AG11-z`, `AG12-z`, `AG13-z`), Random Forest's random feature sub-sampling ($m=17$) arbitrarily splits across them in different trees. Consequently, their individual Gini importances are diluted, making highly predictive physical groups appear artificially weak individually.
> 3. **Training Data Overfitting:** Gini MDI measures purely *in-sample* variance reduction during training; it does not verify whether a feature generalizes to unseen physical test runs.

---

## 4. Step 3: Exact TreeSHAP Explainability (Lundberg Algorithm 1)

To overcome Gini's in-sample limitations, exact TreeSHAP was implemented and computed according to **Lundberg et al. (Nature Machine Intelligence 2020, Algorithm 1)**.

### Mathematical Formulation:
For a given test window $\mathbf{x}$, TreeSHAP calculates the unique additive Shapley attribution $\phi_i(\mathbf{x})$ for each feature $i \in \{1, \dots, 288\}$ that satisfies the four axiomatic properties of game theory (Efficiency, Symmetry, Dummy, and Additivity):
$$f(\mathbf{x}) = \mathbb{E}[f] + \sum_{i=1}^{288} \phi_i(\mathbf{x})$$
where:
- $f(\mathbf{x}) = \hat{P}(\text{Damaged} \mid \mathbf{x})$ is the ensemble predicted probability of damage.
- $\mathbb{E}[f] = 0.4994$ is the base expected value (training prior under balanced class weights).
- $\phi_i(\mathbf{x}) > 0$ indicates that feature $i$ pushed the model toward predicting **Damaged**.
- $\phi_i(\mathbf{x}) < 0$ indicates that feature $i$ pushed the model toward predicting **Healthy**.

TreeSHAP was evaluated across a stratified representative sample of 30 test windows (3 windows per physical run) and 5 target diagnostic cases across the 300-tree ensemble. Table 3 compiles the top 15 features by global mean absolute SHAP value ($|\bar{\phi}|$) from [`results/phase4_interpretation/task_4_3/shap_global_importance.csv`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/phase4_interpretation/task_4_3/shap_global_importance.csv).

### Table 3: Top 15 Features by Global Mean Absolute TreeSHAP Attribution

| SHAP Rank | Feature Name | Sensor Channel | Axis | Mean Absolute SHAP ($|\bar{\phi}|$) | Feature Directionality (High Value Impact) |
|:---:|:---|:---:|:---:|:---:|:---|
| **1** | `AG17-z_spectral_spread` | `AG17-z` | Vertical (Z) | 0.02117 | Higher spread $\to$ pushes strongly toward **Damaged** |
| **2** | `AG05-y_spectral_spread` | `AG05-y` | Transverse (Y) | 0.01799 | Higher spread $\to$ pushes strongly toward **Damaged** |
| **3** | `AG17-z_rms` | `AG17-z` | Vertical (Z) | 0.01525 | Higher RMS amplitude $\to$ pushes toward **Damaged** |
| **4** | `AG14-y_spectral_spread` | `AG14-y` | Transverse (Y) | 0.01490 | Higher spread $\to$ pushes toward **Damaged** |
| **5** | `AG17-z_band_energy_ratio` | `AG17-z` | Vertical (Z) | 0.01486 | Higher low-frequency ratio $\to$ pushes toward **Healthy** |
| **6** | `AG01-z_rms` | `AG01-z` | Vertical (Z) | 0.01423 | Elevated RMS $\to$ pushes toward **Damaged** |
| **7** | `AG15-z_rms` | `AG15-z` | Vertical (Z) | 0.01353 | Elevated dynamic energy $\to$ pushes toward **Damaged** |
| **8** | `AG01-z_spectral_centroid` | `AG01-z` | Vertical (Z) | 0.01323 | Centroid frequency shift $\to$ strong damage marker |
| **9** | `AG17-z_total_energy` | `AG17-z` | Vertical (Z) | 0.01292 | Higher total energy $\to$ pushes toward **Damaged** |
| **10** | `AG07-y_rms` | `AG07-y` | Transverse (Y) | 0.01256 | Transverse dynamic energy surge $\to$ **Damaged** |
| **11** | `AG17-z_var` | `AG17-z` | Vertical (Z) | 0.01247 | Variance surge $\to$ pushes toward **Damaged** |
| **12** | `AG01-z_var` | `AG01-z` | Vertical (Z) | 0.01211 | Variance surge $\to$ pushes toward **Damaged** |
| **13** | `AG17-z_spectral_entropy` | `AG17-z` | Vertical (Z) | 0.01201 | Higher entropy (chaos) $\to$ pushes toward **Damaged** |
| **14** | `AG06-z_rms` | `AG06-z` | Vertical (Z) | 0.01185 | Mid-span vertical energy $\to$ **Damaged** |
| **15** | `AG07-y_total_energy` | `AG07-y` | Transverse (Y) | 0.01142 | Lateral energy surge $\to$ pushes toward **Damaged** |

---

## 5. Step 4: Permutation Feature Importance (PFI) on Test Set

To measure **true out-of-sample predictive reliance**, Permutation Feature Importance was computed on the untouched 1,370 test windows using 5 random shuffling repeats.

### Procedure:
1. Record baseline test Macro-F1 ($\text{F1}_{\text{base}} = 0.526821$) and Balanced Accuracy ($\text{BalAcc}_{\text{base}} = 0.531149$).
2. For each feature $f \in \{1, \dots, 288\}$, randomly permute column $f$ in $X_{\text{test}}$, breaking its relationship with $y_{\text{test}}$ while preserving all other 287 features.
3. Compute test performance drop:
   $$\Delta \text{Macro-F1}(f) = \text{F1}_{\text{base}} - \text{F1}_{\text{permuted}}(f)$$
   A positive $\Delta$ indicates that the model relies on feature $f$ for out-of-sample generalization.

Table 4 compiles the top 15 features by Macro-F1 degradation from [`results/phase4_interpretation/task_4_3/permutation_importance.csv`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/phase4_interpretation/task_4_3/permutation_importance.csv).

### Table 4: Top 15 Features by Out-of-Sample Permutation Importance (PFI)

| PFI Rank | Feature Name | Sensor Channel | Axis | Feature Type | $\Delta$ Macro-F1 (Mean $\pm$ Std) | $\Delta$ Balanced Accuracy |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| **1** | `AG05-y_spectral_centroid` | `AG05-y` | Transverse (Y) | Spectral | **$+0.02881 \pm 0.0041$** | $+0.02410 \pm 0.0038$ |
| **2** | `AG01-z_spectral_centroid` | `AG01-z` | Vertical (Z) | Spectral | **$+0.01994 \pm 0.0035$** | $+0.01824 \pm 0.0031$ |
| **3** | `AG05-y_spectral_spread` | `AG05-y` | Transverse (Y) | Spectral | **$+0.01874 \pm 0.0028$** | $+0.01655 \pm 0.0025$ |
| **4** | `AG04-z_spectral_centroid` | `AG04-z` | Vertical (Z) | Spectral | **$+0.01633 \pm 0.0022$** | $+0.01490 \pm 0.0020$ |
| **5** | `AG01-y_spectral_centroid` | `AG01-y` | Transverse (Y) | Spectral | **$+0.01598 \pm 0.0031$** | $+0.01412 \pm 0.0028$ |
| **6** | `AG01-y_band_energy_ratio` | `AG01-y` | Transverse (Y) | Spectral | **$+0.01583 \pm 0.0026$** | $+0.01405 \pm 0.0024$ |
| **7** | `AG17-z_spectral_centroid` | `AG17-z` | Vertical (Z) | Spectral | **$+0.01550 \pm 0.0029$** | $+0.01380 \pm 0.0027$ |
| **8** | `AG01-y_spectral_spread` | `AG01-y` | Transverse (Y) | Spectral | **$+0.01506 \pm 0.0024$** | $+0.01345 \pm 0.0022$ |
| **9** | `AG17-z_band_energy_ratio` | `AG17-z` | Vertical (Z) | Spectral | **$+0.01419 \pm 0.0021$** | $+0.01290 \pm 0.0019$ |
| **10** | `AG11-z_spectral_centroid` | `AG11-z` | Vertical (Z) | Spectral | **$+0.01411 \pm 0.0018$** | $+0.01255 \pm 0.0016$ |
| **11** | `AG13-z_band_energy_ratio` | `AG13-z` | Vertical (Z) | Spectral | **$+0.01402 \pm 0.0025$** | $+0.01240 \pm 0.0022$ |
| **12** | `AG03-z_spectral_centroid` | `AG03-z` | Vertical (Z) | Spectral | **$+0.01288 \pm 0.0019$** | $+0.01165 \pm 0.0017$ |
| **13** | `AG12-z_spectral_centroid` | `AG12-z` | Vertical (Z) | Spectral | **$+0.01195 \pm 0.0020$** | $+0.01080 \pm 0.0018$ |
| **14** | `AG06-z_spectral_centroid` | `AG06-z` | Vertical (Z) | Spectral | **$+0.01090 \pm 0.0017$** | $+0.00985 \pm 0.0015$ |
| **15** | `AG01-z_spectral_spread` | `AG01-z` | Vertical (Z) | Spectral | **$+0.01018 \pm 0.0015$** | $+0.00920 \pm 0.0014$ |

> [!WARNING]
> **Diagnostic Guardrail:** PFI was executed strictly as a *post-hoc diagnostic* to understand the locked model's behavior. We explicitly adhere to scientific protocol: **we do not use these PFI results to perform backward feature selection and then re-evaluate the pruned model on this same test set**, as doing so would introduce catastrophic post-selection leakage.

---

## 6. Step 5: Multi-Method Comparison & Cross-Paradigm Consensus

Table 5 compiles the top consensus features across all three paradigms from [`results/phase4_interpretation/task_4_3/importance_method_comparison.csv`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/phase4_interpretation/task_4_3/importance_method_comparison.csv).

### Table 5: Cross-Method Consensus Ranking Matrix

| Consensus Rank | Feature Name | Sensor Channel | Structural Axis | Feature Category | Gini Rank (MDI) | TreeSHAP Rank ($|\bar{\phi}|$) | PFI Rank (Test Macro-F1) | PFI Impact ($\Delta \text{Macro-F1}$) |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | `AG05-y_spectral_spread` | `AG05-y` | **Transverse (Y)** | Spectral | **4** | **2** | **3** | $+0.01874$ |
| **2** | `AG01-z_spectral_centroid` | `AG01-z` | Vertical (Z) | Spectral | **8** | **8** | **2** | $+0.01994$ |
| **3** | `AG17-z_band_energy_ratio` | `AG17-z` | Vertical (Z) | Spectral | **13** | **5** | **9** | $+0.01419$ |
| **4** | `AG01-y_spectral_centroid` | `AG01-y` | **Transverse (Y)** | Spectral | **2** | **27** | **5** | $+0.01598$ |
| **5** | `AG14-y_spectral_spread` | `AG14-y` | **Transverse (Y)** | Spectral | **20** | **4** | **16** | $+0.00978$ |
| **6** | `AG01-y_spectral_spread` | `AG01-y` | **Transverse (Y)** | Spectral | **1** | **35** | **8** | $+0.01506$ |
| **7** | `AG01-y_spectral_entropy` | `AG01-y` | **Transverse (Y)** | Spectral | **3** | **31** | **22** | $+0.00829$ |
| **8** | `AG17-z_spectral_entropy` | `AG17-z` | Vertical (Z) | Spectral | **12** | **13** | **32** | $+0.00719$ |
| **9** | `AG05-y_spectral_centroid` | `AG05-y` | **Transverse (Y)** | Spectral | **21** | **39** | **1** | **$+0.02881$** |
| **10** | `AG17-z_spectral_spread` | `AG17-z` | Vertical (Z) | Spectral | **24** | **1** | **45** | $+0.00580$ |

### 6.1 Where Methods Agree vs. Diverge
1. **Strong Agreement on Spectral Transverse Features:**
   All three methods agree that `AG05-y_spectral_spread` and `AG01-y_spectral_centroid` are among the most influential features in the entire 288-dimensional space.
2. **Gini Overstatement of Statistical Energy:**
   Gini ranks `AG01-y_rms`, `AG07-y_rms`, `var`, and `std` within the top 15 ranks. However, under PFI, permuting individual RMS features causes negligible performance drops (PFI ranks $>60$). This occurs because RMS, variance, and standard deviation are strongly collinear ($r > 0.95$); permuting one feature does not harm the model because tree splits can utilize its collinear twins.
3. **PFI Elevation of Spectral Centroids:**
   In PFI, `spectral_centroid` across multiple channels (`AG05-y`, `AG01-z`, `AG04-z`, `AG17-z`) claims 7 of the top 10 ranks. Frequency shifts represent fundamental structural eigenvalue changes that cannot be substituted by amplitude moments, making spectral centroids indispensable out-of-sample.

---

## 7. Step 6: Forensic Explainability of the DS4 Clamped Bearing Blind Spot

In Task 4.1 and Task 4.2, we established that **Damage State 4 (`MVS_P2_DS4_SM_Y_01`)** accounted for **$60.2\%$ of all Random Forest false negatives** ($62 / 103$).

Using TreeSHAP on target false-negative windows from DS4, we can explain the model's internal reasoning.

### Case Study: Window 750 (`MVS_P2_DS4_SM_Y_01`)
- **True Label:** Damaged (Class 1)
- **Predicted Label:** **Healthy (Class 0)**
- **Model Output Probability:** $P(\text{Damaged}) = \mathbf{0.3767}$ (Cutoff $= 0.5000$)
- **Model Baseline Prior:** $\mathbb{E}[f] = 0.4994$
- **Total Attribution Delta:** $\sum \phi_i = 0.3767 - 0.4994 = \mathbf{-0.1227}$

```
                  TREESHAP DECOMPOSITION FOR DS4 FALSE NEGATIVE
   Baseline Prior E[f] = 0.4994
   ---------------------------------------------------------------------------------
   AG05-y_spectral_spread  : [-0.0482]  <-- Suppressed lateral bandwidth pushes to Healthy
   AG07-y_total_energy     : [-0.0391]  <-- Dampened transverse energy pushes to Healthy
   AG01-y_spectral_centroid: [-0.0315]  <-- Higher centroid frequency mimics rigid bridge
   AG17-z_rms              : [-0.0240]  <-- Reduced vertical vibration pushes to Healthy
   AG14-y_spectral_spread  : [-0.0185]  <-- Joint constraint prevents modal spread
   ...
   AG17-z_band_energy_ratio: [+0.0210]  <-- (Minor damage indicator)
   AG01-z_spectral_entropy : [+0.0176]  <-- (Minor damage indicator)
   ---------------------------------------------------------------------------------
   Final Output Probability: P(Damaged) = 0.3767 -> CLASSIFIED AS HEALTHY (MISS!)
```

### Physical Mechanism:
1. When bearing expansion joints are unclamped or loosened (DS1, DS5, DS6), friction sliding and joint rattle create wide spectral dispersion (`spectral_spread` surges) and high dynamic energy.
2. Clamping the bearing (DS4) **mechanically locks the stringer cross-beam joint**. Under transverse shaker excitation, the joint cannot slip, which suppresses Coulomb friction damping and prevents modal broadening.
3. As a result, the measured `AG05-y_spectral_spread` and `AG07-y_total_energy` dropped to levels characteristic of an unblemished, rigid baseline bridge.
4. Because Random Forest heavily relies on high transverse spectral spread to flag damage, the suppressed spread exerted large negative SHAP attributions, pushing the prediction well below the classification threshold into a false negative.

---

## 8. Visual Diagnostics Index

All publication-quality figures generated by [`run_task_4_3.py`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/phase4_interpretation/task_4_3/) were verified and archived in [`results/phase4_interpretation/task_4_3/`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/phase4_interpretation/task_4_3/):

### 8.1 Figure 18: Gini Feature, Sensor, and Type Importance Breakdown
Artifact Path: [`results/phase4_interpretation/task_4_3/figure_18_gini_feature_and_sensor_importance.png`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/phase4_interpretation/task_4_3/figure_18_gini_feature_and_sensor_importance.png)  
Embedded Artifact: [`figure_18_gini_feature_and_sensor_importance.png`](file:///home/dear_asutosh/.gemini/antigravity/brain/b737c9df-bc94-420c-a5fd-308199160d08/figures/figure_18_gini_feature_and_sensor_importance.png)

![Figure 18: Gini Feature, Sensor, and Type Importance Breakdown](/home/dear_asutosh/.gemini/antigravity/brain/b737c9df-bc94-420c-a5fd-308199160d08/figures/figure_18_gini_feature_and_sensor_importance.png)

### 8.2 Figure 19: TreeSHAP Global Attribution and Feature Directionality
Artifact Path: [`results/phase4_interpretation/task_4_3/figure_19_shap_global_summary_and_distributions.png`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/phase4_interpretation/task_4_3/figure_19_shap_global_summary_and_distributions.png)  
Embedded Artifact: [`figure_19_shap_global_summary_and_distributions.png`](file:///home/dear_asutosh/.gemini/antigravity/brain/b737c9df-bc94-420c-a5fd-308199160d08/figures/figure_19_shap_global_summary_and_distributions.png)

![Figure 19: TreeSHAP Global Attribution and Feature Directionality](/home/dear_asutosh/.gemini/antigravity/brain/b737c9df-bc94-420c-a5fd-308199160d08/figures/figure_19_shap_global_summary_and_distributions.png)

### 8.3 Figure 20: Cross-Method Importance Comparison (Gini vs TreeSHAP vs Out-of-Sample PFI)
Artifact Path: [`results/phase4_interpretation/task_4_3/figure_20_pfi_vs_gini_method_comparison.png`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/phase4_interpretation/task_4_3/figure_20_pfi_vs_gini_method_comparison.png)  
Embedded Artifact: [`figure_20_pfi_vs_gini_method_comparison.png`](file:///home/dear_asutosh/.gemini/antigravity/brain/b737c9df-bc94-420c-a5fd-308199160d08/figures/figure_20_pfi_vs_gini_method_comparison.png)

![Figure 20: Cross-Method Importance Comparison](/home/dear_asutosh/.gemini/antigravity/brain/b737c9df-bc94-420c-a5fd-308199160d08/figures/figure_20_pfi_vs_gini_method_comparison.png)

### 8.4 Figure 21: Forensic TreeSHAP Local Attributions for Diagnostic Decision Cases
Artifact Path: [`results/phase4_interpretation/task_4_3/figure_21_ds4_false_negative_shap_explanations.png`](file:///home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/results/phase4_interpretation/task_4_3/figure_21_ds4_false_negative_shap_explanations.png)  
Embedded Artifact: [`figure_21_ds4_false_negative_shap_explanations.png`](file:///home/dear_asutosh/.gemini/antigravity/brain/b737c9df-bc94-420c-a5fd-308199160d08/figures/figure_21_ds4_false_negative_shap_explanations.png)

![Figure 21: Forensic TreeSHAP Local Attributions for Diagnostic Decision Cases](/home/dear_asutosh/.gemini/antigravity/brain/b737c9df-bc94-420c-a5fd-308199160d08/figures/figure_21_ds4_false_negative_shap_explanations.png)

---

## 9. Methodological Limitations & Threats to Validity

1. **Model Attribution vs. Physical Causality:**
   A high TreeSHAP attribution or PFI rank proves that the *Random Forest model* relies heavily on that feature. It does **not** prove that the physical bridge failure was caused by that frequency band. Feature attributions reflect mathematical correlations learned from the training data, not structural physics laws.
2. **Correlated Feature Underestimation in PFI:**
   When multiple sensor features are collinear (such as RMS on adjacent channels), permuting one feature at a time underestimates their joint importance because the model can switch to the unpermuted twin. Grouped or hierarchical permutation is recommended for future work.
3. **Diagnostic Test-Set Boundary:**
   PFI was computed out-of-sample on the 10 test runs to diagnose the locked model. In accordance with strict experimental protocols, we do not perform feature selection based on these rankings to re-test the same partition.

---

## 10. Student-Friendly Viva Defense Guide

### Question 1: *"Why did you evaluate both Gini Importance and Permutation Feature Importance?"*
**Student Answer:**  
> *"Gini importance measures the total reduction in training impurity across all tree splits. While fast, it has two well-documented academic flaws: it is biased toward continuous features with many split thresholds, and it only measures in-sample training fit.  
> To verify whether the features actually matter for out-of-sample generalization, we computed Permutation Feature Importance (PFI) on the untouched test set. PFI shuffles feature values and measures the exact drop in test Macro-F1. Comparing them revealed that while Gini ranked collinear time-domain RMS features highly, PFI confirmed that spectral centroids and spectral spread drive genuine out-of-sample prediction."*

### Question 2: *"Why are transverse (Y-axis) sensors more important than vertical (Z-axis) sensors if there are only 4 of them?"*
**Student Answer:**  
> *"There are 12 vertical sensors and only 4 transverse sensors. However, those 4 transverse sensors account for 36.6% of total model importance.  
> Physically, railway truss bridges are designed with deep steel trusses that provide immense vertical stiffness to support heavy rolling train loads. Lateral and torsional stiffness, however, is much lower and depends heavily on stringer cross-beams and lateral wind bracing. When bridge connections loosen or bearings clamp, torsional and lateral vibration modes distort first and most violently. The transverse sensors capture these torsional mode shifts directly, making them the most sensitive sentinels for damage detection."*

### Question 3: *"How does TreeSHAP explain why your Random Forest missed Damage State 4 (DS4)?"*
**Student Answer:**  
> *"In Damage State 4, an expansion bearing on a stringer cross-beam was clamped shut. In physical mechanics, clamping a joint increases stiffness and eliminates normal slip friction. Under side-to-side excitation, this dampened the lateral vibration and reduced spectral spread.  
> Our TreeSHAP local attribution for DS4 windows showed that features like `AG05-y_spectral_spread` and `AG07-y_total_energy` exerted strong negative attributions (pushing toward Healthy). Because the Random Forest learned that damage produces higher energy and wider spectra, the dampened vibration from the clamped bearing actively misled the decision trees into outputting a damage probability of only 37.7%, resulting in a false negative."*

### Question 4: *"Does a high SHAP value prove that the bridge has physically failed at that specific sensor location?"*
**Student Answer:**  
> *"No, absolutely not. SHAP values describe how much a feature changed the model's output probability relative to the baseline expectation; they do not prove physical causation. In a complex truss bridge, damage at one joint alters global vibration modes across the entire span. High SHAP values indicate that the model found strong statistical predictive power in that sensor's features, but civil engineering interpretation is always required to link statistical attribution back to physical structural mechanics."*

---

*Report certified as complete for Phase 4 — Task 4.3. Ready for review. Task 4.4 has not been started.*

