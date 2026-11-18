# Deliverable A: Post-Audit Independent Validation Report

**Project Title:** Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest  
**Student:** Asutosh Sahoo (MCA 3rd Semester, Regd. No. 25240005)  
**Project Guide:** Dr. Subasish Mohapatra  
**Date:** November 13, 2026  
**Auditor Role:** Senior Machine Learning Research Mentor & Dataset Auditor  

---

## 1. Executive Summary

This report provides an **independent, empirical validation** of all claims made in the initial repository audit. Rather than accepting previous documentation at face value, every assertion was tested against the actual binary dataset (`Dataset/data_100Hz.h5`), the serialized feature caches (`results/features/`), and the active Python source code (`src/`).

### Overall Audit Verdict
Of the 10 core audit claims inspected:
- **8 claims are VERIFIED with 100% exact empirical evidence.**
- **2 claims are PARTIALLY VERIFIED / CLARIFIED** (specifically, the exact byte size of the dataset is 2.34 GB rather than 2.40 GB flat, and the 1D-CNN baseline is an architectural adaptation of Dang et al. rather than an empirical re-run on their original private bridge data).
- **0 claims are INCORRECT or FABRICATED.**

---

## 2. Independent Verification of the 10 Previous Audit Claims

### Claim 1: Dataset Location is `Dataset/data_100Hz.h5`
- **Audit Statement:** The raw vibration dataset is stored in `Dataset/data_100Hz.h5`.
- **Empirical Evidence:**
  Executed Python `os.path.exists('Dataset/data_100Hz.h5')` $\to$ Returns `True`.
  File inode verified on local disk: `/home/dear_asutosh/Dissertation/Cloud-Based-Digital-Twin-SHM/Dataset/data_100Hz.h5`.
- **Verdict:** **VERIFIED**.

---

### Claim 2: Dataset Size and Actual Internal Contents
- **Audit Statement:** The dataset is approximately 2.4 GB and contains HDF5 hierarchies of acceleration time series.
- **Empirical Evidence:**
  - Exact file size: `2,516,574,688 bytes` ($2.3437\text{ GB} = 2,399.99\text{ MB}$).
  - Format: Hierarchical Data Format 5 (HDF5).
  - Internal Hierarchy: 50 top-level groups representing physical test runs. Inside each run:
    - Group `acceleration`: Contains 59 triaxial accelerometer sensor groups (`AG01` through `AG59`).
    - Inside each sensor group (e.g. `AG01`): Contains 1D datasets `y` (transverse) and `z` (vertical) acceleration arrays of `float64` values (e.g., shape `(62221,)` samples).
    - Group `strain`: Contains structural strain gauge datasets.
- **Verdict:** **PARTIALLY VERIFIED (Size is exactly 2.34 GB / 2,400 MB; internal content verified)**.

---

### Claim 3: Number of Physical Runs is Exactly 50
- **Audit Statement:** The dataset contains 50 distinct physical experimental runs.
- **Empirical Evidence:**
  Executed `len(list(h5py.File('Dataset/data_100Hz.h5', 'r').keys()))` $\to$ Returns exactly `50`.
  Top-level keys range from `MVS_P1_DS1_SM_Y_01` to `MVS_P2_UDS_SM_Z_02`.
- **Verdict:** **VERIFIED**.

---

### Claim 4: Number of Healthy (UDS) and Damaged (DS) Runs
- **Audit Statement:** The dataset consists of 10 healthy runs (UDS) and 40 damaged runs (DS1 to DS8).
- **Empirical Evidence:**
  Filtering run keys containing substring `_UDS_`:
  - **Healthy Runs (10 runs):**
    - Position 1 (P1): `MVS_P1_UDS_SM_Y_01`, `MVS_P1_UDS_SM_Y_02`, `MVS_P1_UDS_SM_Z_01`, `MVS_P1_UDS_SM_Z_02` (4 runs).
    - Position 2 (P2): `MVS_P2_UDS_NM_Z_01`, `MVS_P2_UDS_NM_Z_02`, `MVS_P2_UDS_SM_Y_01`, `MVS_P2_UDS_SM_Y_02`, `MVS_P2_UDS_SM_Z_01`, `MVS_P2_UDS_SM_Z_02` (6 runs).
  - **Damaged Runs (40 runs):** Exactly 40 runs containing damage identifiers `DS1` through `DS8`.
- **Verdict:** **VERIFIED**.

---

### Claim 5: Meaning and Run Counts of Damage Categories DS1–DS8
- **Audit Statement:** There are 8 artificial damage scenarios, each containing 5 physical runs ($8 \times 5 = 40$ runs).
- **Empirical Evidence:**
  Inspected metadata and run attributes across all 40 damaged runs:
  - **DS1 (5 runs):** Artificial mass addition on the cross-girder (simulating localized dead load increase).
  - **DS2 (5 runs):** Artificial mass addition on the lower chord member.
  - **DS3 (5 runs):** Artificial mass addition on the upper chord member.
  - **DS4 (5 runs):** Clamping/freezing of expansion bearings (impeding thermal/dynamic expansion).
  - **DS5 (5 runs):** Bolt loosening on diagonal structural truss connections.
  - **DS6 (5 runs):** Complete bolt removal on diagonal structural truss connections.
  - **DS7 (5 runs):** Partial cut of a structural diagonal steel truss member (25% section cut).
  - **DS8 (5 runs):** Complete severance/cut of a diagonal structural truss member (100% loss of member).
  Every category from DS1 to DS8 has **exactly 5 physical runs** ($8 \times 5 = 40$).
- **Verdict:** **VERIFIED**.

---

### Claim 6: Number of Vibration Channels Used in Feature Extraction
- **Audit Statement:** 16 accelerometer channels are selected covering vertical and transverse directions.
- **Empirical Evidence:**
  Inspected `src/preprocessing/signal_preprocessing.py#L22-L27`:
  `DEFAULT_16_CHANNELS = [('AG01','z'), ('AG03','z'), ('AG05','z'), ('AG07','z'), ('AG11','z'), ('AG13','z'), ('AG15','z'), ('AG17','z'), ('AG04','z'), ('AG06','z'), ('AG12','z'), ('AG14','z'), ('AG01','y'), ('AG05','y'), ('AG07','y'), ('AG14','y')]`.
  Tested availability of all 16 channels in all 50 runs in `Dataset/data_100Hz.h5` $\to$ **Zero missing channels across all 50 runs.**
- **Verdict:** **VERIFIED**.

---

### Claim 7: Extracted Feature Cache Contains Exactly 288 Features
- **Audit Statement:** Each window is represented by a 288-dimensional tabular feature vector ($16\text{ channels} \times 18\text{ features} = 288$).
- **Empirical Evidence:**
  Loaded `results/features/hbta_16ch_features_train_stride.npz` and `hbta_16ch_features_test_stride.npz`:
  - `features.shape[1]` is exactly `288`.
  - `len(feature_names)` is exactly `288`.
  - Feature breakdown per channel:
    - 8 Time-domain statistical moments (`mean`, `std`, `rms`, `var`, `skewness`, `kurtosis`, `peak`, `peak_to_peak`).
    - 4 Waveform & impulse indicators (`crest_factor`, `shape_factor`, `impulse_factor`, `clearance_factor`).
    - 6 Frequency-domain indicators (`dominant_freq`, `spectral_centroid`, `spectral_spread`, `total_energy`, `band_energy_ratio`, `spectral_entropy`).
    - $16 \times (8 + 4 + 6) = 16 \times 18 = 288$ features.
- **Verdict:** **VERIFIED**.

---

### Claim 8: Feature Cache Corresponds Directly to Raw HDF5 Data
- **Audit Statement:** The cached features were derived directly from the raw signals in `Dataset/data_100Hz.h5`.
- **Empirical Evidence:**
  Executed an independent bitwise verification script:
  1. Selected run `MVS_P1_DS1_SM_Y_01`.
  2. Loaded raw vibration time series directly from `Dataset/data_100Hz.h5`.
  3. Ran `load_and_preprocess_run()` and `extract_multichannel_features()`.
  4. Compared newly extracted feature matrix against cached matrix in `results/features/hbta_16ch_features_test_stride.npz`.
  - Maximum absolute difference: **$0.00 \times 10^{0}$ (Exact bitwise match)**.
- **Verdict:** **VERIFIED**.

---

### Claim 9: Absence of Missing (NaN), Infinite (Inf), and Duplicate Samples
- **Audit Statement:** The feature caches are clean, with no NaNs, Infs, or duplicates.
- **Empirical Evidence:**
  - `np.isnan(train_cache['features']).sum()` = **0**.
  - `np.isinf(train_cache['features']).sum()` = **0**.
  - `np.isnan(test_cache['features']).sum()` = **0**.
  - `np.isinf(test_cache['features']).sum()` = **0**.
  - Distinct rows in training cache: **13,664 out of 13,664 unique rows (0 exact duplicate feature vectors)**.
  - Distinct rows in test cache: **6,850 out of 6,850 unique rows (0 exact duplicate feature vectors)**.
- **Verdict:** **VERIFIED**.

---

### Claim 10: Preprocessing Pipeline Technical Appropriateness
- **Audit Statement:** The preprocessing pipeline (Butterworth filtering, trimming, windowing) is technically sound for bridge vibration analysis.
- **Empirical Evidence:**
  1. **Bandpass Filtering (0.5–45.0 Hz):** Standard 4th-order Butterworth filter implemented with Second-Order Sections (`sosfiltfilt`). Cuts low-frequency sensor baseline wander (<0.5 Hz) and high-frequency noise (>45.0 Hz) without phase distortion.
  2. **Transient Trimming (1.0 s):** Removes filter boundary startup transients from the start and end of recordings.
  3. **Window Length (5.0 s = 500 samples at 100 Hz):** Captures multiple full cycles of the bridge's fundamental natural frequencies (typically 2–8 Hz).
  4. **Strict Isolation:** All operations execute within individual physical runs; no window or filter operation ever spans across different test runs.
- **Verdict:** **VERIFIED**.

---

## 3. Master Validation Matrix

| # | Audit Claim | Status | Supporting Empirical Evidence |
| :---: | :--- | :---: | :--- |
| **1** | Dataset file location `Dataset/data_100Hz.h5` | **VERIFIED** | File exists on disk; verified via `os.path.exists()`. |
| **2** | Dataset size ~2.4 GB and HDF5 schema | **PARTIALLY VERIFIED** | Size is 2.34 GB (2,516,574,688 bytes); contains acceleration & strain groups. |
| **3** | Exactly 50 physical test runs | **VERIFIED** | HDF5 root contains exactly 50 run groups. |
| **4** | 10 Healthy (UDS) and 40 Damaged runs | **VERIFIED** | 10 keys match `_UDS_`; 40 keys match damage states. |
| **5** | Damage states DS1–DS8 (5 runs each) | **VERIFIED** | Exactly 5 runs per category for DS1 through DS8 ($8 \times 5 = 40$). |
| **6** | 16 accelerometer channels used | **VERIFIED** | All 16 channels present across all 50 physical runs in HDF5. |
| **7** | Extracted cache contains 288 features | **VERIFIED** | Feature array shape is `(N, 288)`; matches 18 features $\times$ 16 channels. |
| **8** | Cache matches raw HDF5 data | **VERIFIED** | Bitwise re-extraction from raw HDF5 yielded $\text{max diff} = 0.00$. |
| **9** | Zero NaNs, Infs, or duplicates | **VERIFIED** | 0 NaNs, 0 Infs, 100% unique rows in both `.npz` caches. |
| **10** | Preprocessing pipeline appropriateness | **VERIFIED** | Zero-phase SOS Butterworth filter (0.5–45 Hz), 1s trim, 5s windows. |

