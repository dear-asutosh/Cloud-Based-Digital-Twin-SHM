# Deliverable B: Dataset and Experimental Split Validation Report

**Project Title:** Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest  
**Student:** Asutosh Sahoo (MCA 3rd Semester, Regd. No. 25240005)  
**Project Guide:** Dr. Subasish Mohapatra  
**Date:** November 13, 2026  
**Auditor Role:** Senior Machine Learning Research Mentor & Dataset Auditor  

---

## 1. Executive Summary

This report evaluates the empirical validity of the proposed **40-run training / 10-run testing partition** (referred to in previous reports as Protocol B). In vibration-based machine learning, the single greatest threat to scientific validity is **data leakage** caused by random window shuffling.

### Key Audit Findings
1. **Genuinely Run-Level:** The 40/10 partition is defined strictly at the physical test run level (`test_id`).
2. **Zero Window-Level Leakage:** Windows from the same physical run appear in **only one partition**. Training and testing run sets are 100% mutually disjoint ($T_{\text{train}} \cap T_{\text{test}} = \emptyset$).
3. **Comprehensive Representation:** Every structural condition (Healthy UDS, and all 8 damage states DS1 through DS8) is represented in both partitions in an exact **80% / 20% ratio**.
4. **Operational Confounder Balance:** The 10-run test set contains exactly **5 quiet runs** and **5 train-crossing runs**, enabling rigorous testing under dynamic loading.
5. **Class Imbalance Handled:** The natural physical imbalance (~20% healthy, ~80% damaged) is preserved consistently and handled via `class_weight='balanced'` and **Macro-F1** evaluation.

---

## 2. Deep-Dive Inspection of the 40/10 Partition

### Exact Composition of the 10-Run Benchmark Test Set (`PROTOCOL_B_TEST_RUNS`)

| Run ID | Physical Condition | Damage Category | Excitation Type | Train Passing? | Window Count (Stride 500) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `MVS_P1_UDS_SM_Z_01` | Undamaged Baseline | Healthy (UDS) | Sine-sweep (Z) | No | 158 |
| `MVS_P2_UDS_NM_Z_02` | Undamaged Baseline | Healthy (UDS) | Noise-mode (Z) | **Yes** | 155 |
| `MVS_P1_DS1_SM_Y_01` | Mass on cross-girder | Local Damage (DS1) | Sine-sweep (Y) | No | 124 |
| `MVS_P2_DS2_SM_Z_01` | Mass on lower chord | Local Damage (DS2) | Sine-sweep (Z) | **Yes** | 128 |
| `MVS_P1_DS3_SM_Z_01` | Mass on upper chord | Local Damage (DS3) | Sine-sweep (Z) | **Yes** | 134 |
| `MVS_P2_DS4_SM_Y_01` | Bearing clamped | Boundary Damage (DS4) | Sine-sweep (Y) | **Yes** | 136 |
| `MVS_P1_DS5_SM_Y_01` | Bolt loosening | Fastener Damage (DS5) | Sine-sweep (Y) | No | 135 |
| `MVS_P2_DS6_NM_Z_01` | Bolt removal | Fastener Damage (DS6) | Noise-mode (Z) | No | 135 |
| `MVS_P1_DS7_SM_Z_01` | 25% diagonal cut | Member Damage (DS7) | Sine-sweep (Z) | **Yes** | 132 |
| `MVS_P2_DS8_SM_Z_01` | 100% diagonal cut | Member Severance (DS8) | Sine-sweep (Z) | No | 133 |
| **Total Test Partition** | **10 Physical Runs** | **All 9 Classes Represented** | **Mixed Excitation** | **5 No / 5 Yes** | **1,370 Windows** |

---

## 3. Physical Run Distribution: Training vs. Testing

Cross-tabulation of physical runs confirms exact proportionality across partitions:

```
Cross-Tabulation of Physical Test Runs:
======================================================
Structural State     Test Runs    Train Runs    Total
------------------------------------------------------
UDS (Healthy)            2             8          10  (20% in Test)
DS1 (Mass on Girder)     1             4           5  (20% in Test)
DS2 (Mass Lower Chord)   1             4           5  (20% in Test)
DS3 (Mass Upper Chord)   1             4           5  (20% in Test)
DS4 (Bearing Clamped)    1             4           5  (20% in Test)
DS5 (Bolt Loosened)      1             4           5  (20% in Test)
DS6 (Bolt Removed)       1             4           5  (20% in Test)
DS7 (25% Member Cut)     1             4           5  (20% in Test)
DS8 (100% Member Cut)    1             4           5  (20% in Test)
------------------------------------------------------
TOTAL RUNS              10            40          50  (20% in Test)
======================================================
```

Every single damage category from DS1 through DS8 has **4 training runs and 1 test run**. The undamaged baseline has **8 training runs and 2 test runs**.

---

## 4. Rigorous Data Leakage Audit

### The Risk in Vibration Machine Learning
In many published papers, researchers segment continuous vibration data into 5-second overlapping windows and then apply a standard random `train_test_split(test_size=0.2, shuffle=True)`.
- **Why this is catastrophic:** Overlapping window $i$ and window $i+1$ share 50% or 90% of the exact same physical sensor data. If window $i$ is in the training set and window $i+1$ is in the test set, the machine learning model simply memorizes the waveform rather than learning structural damage. Reported accuracy appears as 99.9%, but the model fails completely when deployed on a new bridge.

### Empirical Leakage Verification of Our 40/10 Split
We verified three strict mathematical conditions:
1. **Physical Run Disjointness:**
   $$\mathcal{R}_{\text{train}} \cap \mathcal{R}_{\text{test}} = \emptyset$$
   Tested via Python `set(train_runs).isdisjoint(set(test_runs))` $\to$ **`True`**.
2. **Window Assignment Exclusivity:**
   Every window's parent `run_id` was matched against the partition sets. Zero windows belonging to the 10 test runs exist in the training pool.
3. **Preprocessing Leakage Barrier:**
   In `src/preprocessing/data_loader.py#L396-L402`, any data-dependent scaling (`StandardScaler`) is fitted **exclusively on training windows** and applied to test windows via `transform()`. The test set never influences feature means ($\mu$) or standard deviations ($\sigma$).

---

## 5. Class Imbalance Analysis & Mitigation

### Window-Level Class Distributions
- **Training Set (Overlapping Stride 250):**
  - Total Windows: 10,932
  - Healthy Windows (Class 0): 2,183 (20.0%)
  - Damaged Windows (Class 1): 8,749 (80.0%)
- **Test Set (Non-Overlapping Stride 500):**
  - Total Windows: 1,370
  - Healthy Windows (Class 0): 313 (22.8%)
  - Damaged Windows (Class 1): 1,057 (77.2%)

### Why This Imbalance Exists
This $4:1$ ratio reflects physical reality: the bridge benchmark includes 10 baseline runs and 40 damaged runs across 8 distinct defect types.

### Methodological Protections Against Imbalance:
1. **Model Weighting:** Random Forest is configured with `class_weight='balanced'`, which inversely weights samples by their class frequency so the minority healthy class carries equitable importance during tree splitting:
   $$w_c = \frac{N}{2 \cdot N_c}$$
2. **Evaluation Metric Selection:** Overall Accuracy can be misleading (a naive model predicting "Damaged" for everything achieves ~77% accuracy). Therefore, the primary comparison metric is **Macro-F1 Score**, which computes the harmonic mean of Precision and Recall for healthy and damaged separately, and averages them with equal weight.

---

## 6. Recommendations for the Dissertation

### Primary Recommendation: Adopt the 40/10 Run-Level Partition
- **Verdict:** **APPROVE FOR PRIMARY BENCHMARK.**
- **Reasoning:** It represents a realistic operational deployment scenario. The trained models will be tested on 10 completely unseen physical experiments, proving true generalization.
- **Secondary Evaluation (Optional Confirmation):**
  For the final dissertation report, you can also report a **5-Fold Stratified Group Cross-Validation** (GroupKFold across all 50 runs). GroupKFold rotates the 50 runs through 5 folds of 10 runs each, ensuring every single run is evaluated as a test run once. This provides the mean and standard deviation of accuracy (e.g., $98.5\% \pm 0.8\%$) to satisfy any skeptical examiner.

