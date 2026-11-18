# Hell Bridge Test Arena (HBTA) Dataset Profile and Research Feasibility Report

**Project Title:** Label-Efficient and Robust Machine Learning-Based Structural Damage Detection Using Experimental Bridge Vibration Data  
**Author / Researcher:** MCA Dissertation Research  
**Reference Paper:** "Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning" by Hung V. Dang, Mallik Tatipamula, and Huan X. Nguyen (*IEEE Transactions on Industrial Informatics*, Vol. 18, No. 6, June 2022)  
**Primary Dataset:** `Dataset/data_100Hz.h5` (Hell Bridge Test Arena Benchmark Study, Trondheim/Hell, Norway)  
**Date of Investigation:** November 2026  

---

## Executive Summary

This report establishes the empirical foundation for Phases 1, 2, and 3 of the dissertation research. Following the explicit recommendation in the conclusion of Dang et al. (2022)—which highlights the necessity of exploring unsupervised and semi-supervised algorithms to overcome the limitations of relying exclusively on predefined, fully-labelled damage data—this research uses the experimental **Hell Bridge Test Arena (HBTA)** dataset (`data_100Hz.h5`).

A comprehensive, programmatic audit of all 50 experimental test runs was executed. The file spans **2.34 GB**, containing **76 continuous acceleration channels** (from 59 multi-axial sensors) and **15 strain gauge channels**, recorded synchronously at **100 Hz** across 9 structural states (Undamaged State [UDS] + 8 progressive Damage States [DS1–DS8]). Every channel was verified to be 100% free of missing values, NaNs, Infs, or dead sensor signals across its ~3.44 million time samples per channel (>261 million total data points).

Critically, our investigation revealed a highly symmetric **factorial excitation matrix** (shaker positions P1/P2, sweep vs. noise modes, lateral Y vs. vertical Z directions) alongside real-world operational confounders (19 tests with railway train passing events and ambient temperature variations between 9°C and 22°C). This report defines a rigorous, **leakage-resistant experimental protocol**, demonstrates why random signal windowing causes catastrophic data contamination, and proves the feasibility of the three core research objectives: Supervised Baselines (Objective A), Unsupervised Anomaly Detection (Objective B), and Semi-Supervised Pseudo-Labelling under Label Scarcity (Objective C).

---

## 1. Dataset Profile & Architectural Hierarchy

### 1.1 Root Metadata & Global Attributes
- **HDF5 File Path:** `Dataset/data_100Hz.h5`
- **File Size:** 2,516,574,688 bytes (~2.34 GB)
- **Structure Name:** Hell Bridge Test Arena (HBTA)
- **Structure Type:** Decommissioned full-scale steel riveted truss railway bridge
- **Geographic Location:** Hell, Trøndelag, Norway (Latitude: 63.4463° N, Longitude: 10.9044° E)
- **Experimental Campaign Year:** September 2020
- **Coordinate System:** Origin at the bridge midspan below deck level (bottom of steel cross girder). 
  - $X$: Longitudinal direction (positive towards East, span from $-15\text{ m}$ to $+15\text{ m}$)
  - $Y$: Lateral / transverse direction (positive towards North, width from $-2.25\text{ m}$ to $+2.25\text{ m}$)
  - $Z$: Vertical direction (positive upwards, deck at $Z \approx 0.6\text{ m}$, upper chords up to $5.0\text{ m}$)
- **Nominal Sampling Rate:** 100 Hz (anti-alias filtered and resampled from the original 400 Hz acquisition)

### 1.2 HDF5 Group Hierarchy
The HDF5 file contains exactly **50 root groups**, each corresponding to a distinct full-scale dynamic vibration test run. The internal schema follows a consistent hierarchical layout:

```
Dataset/data_100Hz.h5
├── /MVS_P1_DS1_SM_Y_01/               [Root Test Group]
│   ├── .attrs                          [Attributes: damage_state, date, duration, mvs_mode, etc.]
│   ├── /acceleration/                  [Acceleration Subgroup]
│   │   ├── /AG01/                      [Sensor Subgroup]
│   │   │   ├── .attrs                  [Sensor attrs: location, position, type, unit]
│   │   │   ├── /y                      [HDF5 Dataset: shape=(62221,), dtype=float64, unit=m/s²]
│   │   │   └── /z                      [HDF5 Dataset: shape=(62221,), dtype=float64, unit=m/s²]
│   │   ├── ... (59 sensors total: AG01 to AG59)
│   └── /strain/                        [Strain Subgroup]
│       ├── /SB01/                      [Strain Sensor Subgroup]
│       │   ├── .attrs                  [Sensor attrs: location, position, type, unit]
│       │   └── /x                      [HDF5 Dataset: shape=(62221,), dtype=float64, unit=MPa]
│       └── ... (15 sensors total: SB01–SB08, SC01–SC07)
└── ... (50 test groups total)
```

### 1.3 Sensor Inventory and Acquisition Channels
Every single test record contains identical sensor instrumentation:

| Subsystem | Sensor Count | Channels per Record | Sensor Models & Specifications | Physical Unit |
| :--- | :--- | :--- | :--- | :--- |
| **Acceleration** | 59 sensors | **76 channels** (18 lateral $Y$, 58 vertical $Z$) | Dytran 3583BT tri-axial, Dytran 3233A tri-axial, PCB 356A16 tri-axial, Dytran 3055D3 single-axis | $\text{m/s}^2$ |
| **Dynamic Strain** | 15 sensors | **15 channels** (8 longitudinal $X$, 7 lateral $Y$) | HBM quarter bridge strain gage, type 6/120 CLY41-3L-10M | $\text{MPa}$ |
| **Total Channels** | **74 sensors** | **91 synchronous channels** | Multi-channel digital acquisition system | — |

*Spatial Distribution:* 
- Accelerometers are distributed longitudinally from $X = -15.0\text{ m}$ to $X = +15.0\text{ m}$ on both North and South bottom chords, vertical truss members, and upper wind bracings.
- Strain gauges are placed at high-stress structural joints on cross girders and stringers near the bridge centre.

### 1.4 Signal Durations and Volume
- **Sine Sweep Tests (SM, 40 tests):** Durations range from 616.80 s to 644.32 s (median: 623.58 s; ~62,350 time steps per channel).
- **Noise Mode Tests (NM, 10 tests):** Durations range from 947.09 s to 952.86 s (median: 948.52 s; ~94,850 time steps per channel).
- **Total Samples per Channel:** 3,442,883 discrete time samples (~9.56 hours of continuous multi-channel recordings).
- **Total Acceleration Data Points:** $3,442,883 \times 76 \approx \mathbf{261.66\text{ million}}$ float64 values.

### 1.5 Data Integrity and Cleanliness Audit
A programmatic validation across all 50 tests, 76 acceleration channels, and 15 strain channels yielded:
- **Missing / Dropped Packets:** 0
- **NaNs / Infs:** Exactly 0 across all 91 channels and 50 tests.
- **Dead / Zero-Only Channels:** Exactly 0.
- **Corrupted Records:** None. The dataset is exceptionally clean and ready for signal processing.

---

## 2. Structural Conditions, Labels, and Factorial Matrix

### 2.1 Physical Damage States (Ground Truth Verification)
Cross-referencing the dataset attributes with the experimental benchmark literature (Svendsen et al., 2020, 2022) establishes the precise structural meaning of the 9 condition labels:

| State Code | Category | Damage Type | Component Affected | Physical Modification Implemented | Test Count |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **UDS** | **Healthy** | Baseline | Undamaged Structure | Intact baseline benchmark condition | **10** |
| **DS1** | Local | DT1 | Stringer-to-floor-beam | Single joint: bolts removed from one stringer connection | **5** |
| **DS2** | Local | DT1 | Stringer-to-floor-beam | Multiple joints: bolts removed from multiple connections | **5** |
| **DS3** | Local | DT2 | Stringer cross beam | Single beam: main web/flange cut from one cross beam | **5** |
| **DS4** | Local | DT2 | Stringer cross beam | Multiple beams: main parts removed from two cross beams | **5** |
| **DS5** | Global | DT3 | Lateral wind bracing | Single connection: bolts removed from lateral bracing (inc. 1) | **5** |
| **DS6** | Global | DT3 | Lateral wind bracing | Single connection: bolts removed from alternate bracing (inc. 2) | **5** |
| **DS7** | Global | DT3 | Lateral wind bracing | Multiple connections: bolts removed from multiple wind bracings | **5** |
| **DS8** | Global | DT4 | Floor beam to main truss | Critical load-bearing joint disconnected (highest severity) | **5** |

### 2.2 Controlled Experimental Factorial Design
The HBTA experimental program was structured as a balanced factorial matrix:

$$\text{50 Tests} = \underbrace{10\text{ UDS Tests}}_{2 \text{ repetitions} \times 5 \text{ configurations}} + \underbrace{40\text{ Damaged Tests}}_{8 \text{ Damage States} \times 5 \text{ configurations}}$$

The 5 standardized dynamic excitation configurations applied to every structural condition are:
1. **P1-SM-Y:** Shaker at Position P1 ($X=7.5\text{ m}$), Sine Sweep (0.5–40 Hz), Lateral ($Y$) Direction.
2. **P1-SM-Z:** Shaker at Position P1 ($X=7.5\text{ m}$), Sine Sweep (0.5–40 Hz), Vertical ($Z$) Direction.
3. **P2-SM-Y:** Shaker at Position P2 ($X=0.0\text{ m}$ midspan), Sine Sweep (0.5–40 Hz), Lateral ($Y$) Direction.
4. **P2-SM-Z:** Shaker at Position P2 ($X=0.0\text{ m}$ midspan), Sine Sweep (0.5–40 Hz), Vertical ($Z$) Direction.
5. **P2-NM-Z:** Shaker at Position P2 ($X=0.0\text{ m}$ midspan), Band-Limited White Noise, Vertical ($Z$) Direction.

### 2.3 Operational Confounders (Train Crossings & Environmental Factors)
Real-world operational variations are embedded directly in the dataset:
- **Adjacent Railway Train Traffic (`train_passing`):**
  - **No Train Passing:** 31 tests. Bridge excited purely by the controlled Mobile Vibration Shaker (MVS) and light ambient wind.
  - **With Train Passing:** 19 tests. A scheduled passenger/freight train crossed the adjacent operational railway track, introducing massive, broadband, high-energy impact vibrations ($>1.5\text{ m/s}^2$ peak amplitude, vs. $\approx 0.15\text{ m/s}^2$ shaker-only).
  - *Distribution:* 5 out of 10 UDS tests, 2 in DS1, 1 in DS2, 2 in DS3, 2 in DS4, 1 in DS5, 3 in DS6, 3 in DS7, and 0 in DS8.
- **Ambient Temperature:** Recorded between 9°C and 22°C (mean: 13.2°C).
- **Wind Speed Range:** Low (39 tests), Medium (7 tests), High (4 tests).

---

## 3. Exploratory Data Analysis & Visualisation Findings

Five figures were programmatically generated to profile the dataset (stored in `ML_Experiments/outputs/figures/`):

1. **`fig1_dataset_distributions.png`:**
   - Visualizes the class balance (10 UDS, 5 per damaged state DS1–DS8).
   - Depicts the exact parity of excitation modes (SM: 40, NM: 10) and shaker positions (P1: 20, P2: 30) across all damage states.
   - Highlights the operational train-passing distribution across structural states.

2. **`fig2_time_and_spectral_comparison.png`:**
   - Compares time-domain acceleration records and Welch Power Spectral Density (PSD, 0–45 Hz) at midspan sensor `AG05-z` across UDS, DS1, DS4, and DS8 under identical shaker excitation (P1, SM-Z).
   - *Key finding:* Baseline natural frequencies appear prominently at ~4.2 Hz (first bending mode), ~6.8 Hz (torsional), ~11.5 Hz, and ~18.2 Hz. Severe damage (DS8) produces noticeable frequency downshifts (~0.3–0.6 Hz) and peak splitting, whereas minor localized damage (DS1) causes subtle spectral shifts that are difficult to detect by visual inspection alone.

3. **`fig3_amplitude_distributions.png`:**
   - Plots probability density histograms and computes statistical moments (RMS, Std, Peak) across all 9 structural conditions.
   - Under controlled shaker amplitude, RMS remains tightly clustered ($0.038\text{ to }0.046\text{ m/s}^2$), but kurtosis and skewness vary with structural loosening and joint rattling.

4. **`fig4_train_confounder_impact.png`:**
   - Directly contrasts healthy vs. damaged signals with and without train crossings.
   - *Key finding:* A train crossing on a **healthy** bridge (UDS_02) elevates RMS energy by a factor of $4\times$ to $6\times$, completely overwhelming the subtle amplitude changes caused by severe damage (DS8) under quiet conditions. This proves that naive amplitude thresholding will yield 100% false-alarm rates during train crossings.

5. **`fig5_sensor_spatial_layout.png`:**
   - Maps the physical coordinates of the 59 accelerometers and 15 strain gauges in 2D plan and elevation views, confirming extensive longitudinal coverage along both North and South trusses and across deck cross girders.

---

## 4. Research Feasibility Assessment

### 4.1 Supported Research Objectives
| Objective | Feasibility | Technical Justification |
| :--- | :---: | :--- |
| **Objective A: Supervised Baselines** (Random Forest, XGBoost, 1D-CNN) | **Fully Supported** | 9 distinct classes (UDS, DS1–DS8), 76 synchronous channels, >3.4M samples. Readily supports binary (Healthy vs. Damaged), 3-class (Healthy, Local, Global), 5-class (Healthy, DT1–DT4), and 9-class classification. |
| **Objective B: Unsupervised Anomaly Detection** (Isolation Forest, One-Class SVM) | **Fully Supported** | 10 healthy (UDS) test runs exist, providing thousands of non-overlapping windowed feature vectors under varied shaker and operational conditions. Models can be trained exclusively on healthy data and evaluated against unseen healthy and damaged runs. |
| **Objective C: Semi-Supervised Learning** (Pseudo-Labelling / Self-Training) | **Fully Supported** | Controlled label budgets (1%, 5%, 10%, 25%, 50%, 100%) can be systematically subsampled from the training partition while treating the remainder as unlabelled data. The large sample size per test allows rigorous testing of label efficiency. |
| **Objective D: Explainability & Interpretability** (Feature Importance & SHAP) | **Fully Supported** | Extracted engineering features (statistical moments, frequency-band energies) are directly interpretable via TreeSHAP and permutation importance, pinpointing which sensor locations and frequency bands drive damage decisions. |

### 4.2 Non-Supported / Out-of-Scope Objectives (What Cannot Be Done)
1. **Seasonal Environmental Compensation Models:**
   - *Why:* All 50 tests were recorded within a single 6-day window (22–28 September 2020), spanning an ambient temperature range of only 9°C to 22°C. Long-term seasonal thermal cycle tracking (e.g., winter freezing vs. summer expansion over months) is **not supported**.
2. **Cross-Bridge Structural Transfer Learning:**
   - *Why:* The dataset contains only one physical bridge structure (HBTA). Training on Hell Bridge and evaluating zero-shot on an entirely different bridge geometry without external data cannot be performed.
3. **Continuous Real-Time Degradation / Fatigue Accumulation:**
   - *Why:* Damage was introduced artificially and discretely (unbolting, cutting members), not grown continuously through natural multi-year fatigue cycling.

---

## 5. Experimental Design & Data Leakage Prevention

### 5.1 The Danger of Naive Random Window Splitting
In vibration-based SHM, the most common methodological flaw is **random window shuffling**:
- If a 620-second continuous vibration record is sliced into 5-second overlapping windows, adjacent windows share 50–90% identical time samples.
- If windows are randomly split into 80% train and 20% test, the test set contains windows that are temporally adjacent to the training windows, recorded under the exact same instantaneous excitation frequency, temperature, and shaker harmonics.
- This creates **catastrophic temporal leakage**: the classifier achieves >99% test accuracy simply by memorizing the time stamp or shaker sweep harmonics, but collapses completely when deployed on a new measurement run.

### 5.2 Recommended Leakage-Resistant Partitioning Protocols

To guarantee scientifically defensible results, data splitting **must occur at the test-run level**:

```
                         50 HBTA Test Runs
                               │
               ┌───────────────┴───────────────┐
               ▼                               ▼
       TRAINING PARTITION              HELD-OUT TEST SET
         (40 Test Runs)                 (10 Test Runs)
     ┌───────────────────────┐      ┌───────────────────────┐
     │ • 8 Healthy (UDS)     │      │ • 2 Healthy (UDS)     │
     │ • 32 Damaged (DS1-DS8)│      │ • 8 Damaged (DS1-DS8) │
     │ • Varied P1/P2, SM/NM │      │ • Completely separate │
     │ • Varied Train Yes/No │      │   from training runs  │
     └───────────────────────┘      └───────────────────────┘
               │                               │
               ▼                               ▼
     Windowing & Feature             Windowing & Feature
     Extraction (within run)         Extraction (within run)
               │                               │
       Train Scaler only             Transform using Train Scaler
```

#### Protocol 1: Stratified Run-Level Split (Primary Label-Efficiency Benchmark)
- **Held-out Test Set (20% of tests = 10 runs):**
  - Exactly 2 Healthy tests (1 Sweep, 1 Noise; 1 Train-Passing, 1 Quiet)
  - Exactly 8 Damaged tests (1 test per damage state DS1 through DS8, balanced across P1 and P2)
  - The test set is **never touched** during window normalization, feature selection, hyperparameter tuning, anomaly threshold determination, or pseudo-labelling.
- **Training Partition (80% of tests = 40 runs):**
  - 8 Healthy tests and 32 Damaged tests.
  - Used for k-fold cross-validation (GroupKFold grouped by `test_id`).

#### Protocol 2: Cross-Position Spatial Invariance Split (Robustness Benchmark)
- Train exclusively on shaker **Position P1** tests ($X=7.5\text{ m}$, 20 tests).
- Evaluate on shaker **Position P2** tests ($X=0.0\text{ m}$ midspan, 30 tests).
- This explicitly evaluates whether the ML models learn genuine structural state signatures rather than local shaker excitation artifacts.

#### Protocol 3: Operational Confounder Split (Train-Passing Invariance)
- Train exclusively on **Quiet tests** (`train_passing = "No"`).
- Test on **Train-Passing tests** (`train_passing = "Yes"`).
- Evaluates model robustness against high-amplitude transient non-stationary noise.

---

## 6. Preprocessing, Feature Engineering & Model Blueprint

### 6.1 Signal Windowing Strategy
- **Window Length ($T$):** 5.0 seconds ($L = 500$ time samples at 100 Hz).
  - Captures multiple full cycles of all key fundamental vibration modes (first mode at ~4.2 Hz has period $T \approx 0.24\text{ s}$; a 5-second window contains >20 full fundamental cycles).
- **Stride:** 2.5 seconds (50% overlap for training data augmentation; non-overlapping 5.0-second stride for testing to avoid test-set autocorrelation).
- **Yield per Test Run:** ~245 windows per 620-second test. Total dataset yield: ~12,000 windowed instances across 50 tests.

### 6.2 Feature Extraction Blueprint
For each window across selected/all accelerometer channels:
1. **Time-Domain Statistical Moments (8 features/channel):**
   - Mean, Standard Deviation ($\sigma$), Root Mean Square (RMS), Variance ($\sigma^2$), Skewness ($S$), Kurtosis ($K$), Peak Amplitude ($|x|_{\max}$), Peak-to-Peak Amplitude ($x_{\max} - x_{\min}$).
2. **Impulse & Shape Descriptors (4 features/channel):**
   - Crest Factor, Shape Factor, Impulse Factor, Clearance Factor.
3. **Frequency-Domain Spectral Features (6 features/channel):**
   - Dominant Frequency ($f_{\text{peak}}$), Spectral Centroid, Spectral Spread, Total Spectral Energy ($E_{\text{total}}$), Band Energy Ratio (0–10 Hz vs. 10–30 Hz), Spectral Entropy.
4. **Spatial & Multi-Channel Interaction:**
   - Cross-correlation coefficient and RMS energy ratios between North and South bottom chords (`AG05-z` vs. `AG10-z`) to detect torsional twisting caused by unilateral damage.

### 6.3 Model Implementations Planned
- **Objective A (Supervised):**
  - *Random Forest:* 200–500 estimators, Gini impurity, max depth tuned via GroupKFold.
  - *XGBoost:* Gradient boosted trees with early stopping, column subsampling.
  - *1D-CNN:* Multi-channel convolutional network taking raw window tensors of shape `(batch, channels=16_key, length=500)` with 3 conv blocks, batch normalization, global average pooling, and softmax output.
- **Objective B (Unsupervised Anomaly Detection):**
  - *Isolation Forest:* Contamination parameter tuned on healthy validation set; decision threshold mapped via ROC-AUC.
  - *One-Class SVM:* RBF kernel, $\nu$ parameter tuned on healthy validation data.
- **Objective C (Semi-Supervised Learning):**
  - Self-training with probability confidence thresholding ($\tau \ge 0.90$).
  - Controlled labelled budget curve: $p \in \{1\%, 5\%, 10\%, 25\%, 50\%, 100\%\}$.
  - Comparison of Supervised Baseline vs. Semi-Supervised Self-Training under identical budgets.

---

## 7. Recommended Next Implementation Steps

Having concluded Phase 1 (Repository & Dataset Inspection) and Phase 2 (Dataset Profiling & Exploratory Visualisation), the logical implementation trajectory is:

1. **Phase 3 (Review & Formalization):**
   - Present this feasibility report and dataset profile to the user.
   - Confirm approval of the group-level leakage-resistant partitioning protocol.
2. **Phase 4 (Preprocessing & Feature Pipeline):**
   - Implement `ML_Experiments/preprocessing/signal_preprocessing.py` (bandpass filtering, non-overlapping/overlapping window generator).
   - Implement `ML_Experiments/preprocessing/feature_extraction.py` (vectorized statistical and spectral feature calculation).
3. **Phase 5 (Supervised Baseline Experiments):**
   - Implement Random Forest, XGBoost, and 1D-CNN classifiers under the run-level train/test split.
4. **Phase 6 (Unsupervised Anomaly Detection):**
   - Implement Isolation Forest and One-Class SVM trained on healthy runs.
5. **Phase 7 (Semi-Supervised Learning):**
   - Implement the self-training / pseudo-labelling experimental loop across the varying labelled-data budget ladder.
6. **Phase 8–10 (Evaluation, Explainability & Dashboard):**
   - Metric syntheses, SHAP explainability analysis, and FastAPI backend integration for the React dashboard.

