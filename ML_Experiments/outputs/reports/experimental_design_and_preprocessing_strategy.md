# Leakage-Resistant Experimental Design and Preprocessing Strategy (Revised)

**Project Title:** Label-Efficient and Robust Machine Learning-Based Structural Damage Detection Using Experimental Bridge Vibration Data  
**Author / Researcher:** MCA Dissertation Research  
**Reference Paper:** "Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning" by Hung V. Dang, Mallik Tatipamula, and Huan X. Nguyen (*IEEE Transactions on Industrial Informatics*, Vol. 18, No. 6, June 2022)  
**Dataset:** Hell Bridge Test Arena (HBTA) Experimental Benchmark (`Dataset/data_100Hz.h5`)  
**Status:** Phase 3 Methodological Revision — Approved in Principle, Updated with Methodological Corrections & Formal Research Objective D  

---

## 1. Executive Summary & Review Incorporations

This document incorporates all methodological corrections and requirements established following the review of the dataset profile and initial design:

1. **Semi-Supervised Run-Level Label Allocation:**
   - Overlapping windows from the same run are strictly prohibited from being split between labelled and unlabelled pools.
   - Label scarcity budgets are defined at the **macro-run level**, evaluating realistic budgets (e.g., 1 run per class, 2 runs per class, 25%, 50%, 100% of training runs) across multiple random seeds (seeds 42, 101, 202, 303, 404).
   - The independent test set remains 100% untouched.
2. **Scientific Validity of Frequency-Domain Features under Sine-Sweep Excitation:**
   - The physical effect of sine-sweep excitation (0.5 to 40 Hz over ~620 s) on short-time Fourier transforms is rigorously addressed: a 5-second window's dominant FFT peak tracks the *instantaneous shaker driving frequency*, not a free-vibration modal frequency.
   - Spectral resonance tracking is achieved through energy envelope metrics (RMS, Spectral Centroid, Spectral Spread, Spectral Entropy), cross-sensor transfer ratios, and comparison with stationary band-limited white noise runs (`P2-NM-Z`).
3. **Formal Inclusion of Research Objective D:**
   - **Operational Robustness and False-Positive Reduction in Structural Health Monitoring:** Investigating the impact of railway train-passing events and excitation variations on false alarms (FPR) and damage recall, evaluating feature-level and training-level mitigation strategies without making unsupported claims of complete operational invariance.
4. **Strict Isolation of Anomaly Threshold Selection:**
   - Threshold tuning for unsupervised models (Isolation Forest, One-Class SVM) is conducted exclusively on healthy validation runs reserved from the training partition. Independent test samples are never accessed during threshold determination.
5. **Accurate Characterization of Statistical Independence:**
   - Acknowledging temporal autocorrelation within continuous physical recordings; results are reported at both **window level** and **experimental-run level** (aggregated via majority voting and run-averaged anomaly scores).
6. **Separation of Evaluation Protocols:**
   - Protocol A (5-Fold Stratified Group CV) and Protocol B (Independent 40/10 Benchmark) are maintained as separate experimental protocols, with explicit documentation that they operate on the same 50 physical runs and do not represent independent replications of each other.
7. **Feature Engineering Prioritization & Numerical Stability:**
   - Phase 4 begins with the **16 verified spatial acceleration channels** (288 engineered features) with strict numerical stability guards ($\epsilon = 10^{-12}$). The full 76-channel set is reserved for subsequent scaling comparisons.
8. **Filtering Integrity & Boundary Edge Removal:**
   - 4th-order zero-phase Butterworth bandpass filtering (0.5–45.0 Hz) applied strictly within individual runs. Boundary transients are eliminated by trimming the initial 1.0 s and trailing 1.0 s of each run prior to windowing.

---

## 2. Leakage-Resistant Data Partitioning Framework

### 2.1 The Data Leakage Threat Model in Vibration SHM
In structural health monitoring, dynamic vibration models process short time windows (e.g., 5 seconds) extracted from continuous time series. Randomly shuffling and splitting individual windows introduces three critical modes of data leakage:
- **Autocorrelation & Sample Overlap:** Consecutive windows share substantial time samples. If window $t$ is in the training set and window $t+1$ is in the test set, the classifier evaluates on near-duplicate time steps.
- **Instantaneous Shaker Phase Memorization:** In forced sine sweeps (0.5–40 Hz), a specific instantaneous frequency corresponds to a specific timestamp. Random splitting enables the model to memorize the sweep schedule rather than structural damage states.
- **Confounder Leakage:** Macro-level environmental variables (ambient temperature, wind, shaker mount position) remain constant across an individual test run.

> [!IMPORTANT]
> **Mandatory Rule:** **All data splitting is performed strictly at the physical test-run level (`test_id`). All windows from an experimental run must remain in the same partition. Windows from the same run are never divided between training and testing.**

---

### 2.2 Protocol A: 5-Fold Stratified Group Cross-Validation

Protocol A evaluates model performance across the complete dataset using `StratifiedGroupKFold(n_splits=5)`:
- **Grouping Variable:** `test_id` (ensures 100% of windows from any physical test run stay together).
- **Stratification Target:** Condition category (Healthy UDS, Local Damage DS1–DS4, Global Damage DS5–DS8).

| Fold | Training Runs | Test Runs | Test Damage States Included | Test Shaker Positions | Test Train Events |
| :---: | :---: | :---: | :--- | :---: | :---: |
| **Fold 1** | 40 | 10 | 2 UDS, 2 DS1, 2 DS3, 1 DS5, 1 DS6, 1 DS7, 1 DS8 | 4 P1, 6 P2 | 4 Yes, 6 No |
| **Fold 2** | 40 | 10 | 2 UDS, 1 DS1, 1 DS2, 1 DS3, 1 DS4, 1 DS5, 2 DS6, 1 DS7 | 4 P1, 6 P2 | 3 Yes, 7 No |
| **Fold 3** | 40 | 10 | 2 UDS, 2 DS2, 2 DS4, 1 DS5, 1 DS6, 1 DS7, 1 DS8 | 4 P1, 6 P2 | 5 Yes, 5 No |
| **Fold 4** | 40 | 10 | 2 UDS, 1 DS1, 1 DS2, 1 DS3, 1 DS4, 1 DS5, 2 DS7, 1 DS8 | 4 P1, 6 P2 | 4 Yes, 6 No |
| **Fold 5** | 40 | 10 | 2 UDS, 1 DS1, 1 DS2, 1 DS3, 1 DS4, 1 DS5, 1 DS6, 2 DS8 | 4 P1, 6 P2 | 3 Yes, 7 No |

**Scientific Purpose:**
- Guarantees complete out-of-fold predictions on all 50 physical runs without window contamination.
- Reports cross-validated performance (Mean $\pm$ Standard Deviation) across folds to capture sensitivity to test partition composition.

---

### 2.3 Protocol B: Independent Held-Out Benchmark Partition

Protocol B defines a static, dedicated benchmark partition specifically designed for controlled experiments where cross-validation would introduce confounding variability (specifically the label-scarcity budgeting in Objective C and unsupervised threshold evaluation in Objective B):

- **Held-Out Test Set (10 Runs = 20%):**
  - **Healthy (2 runs):**
    - `MVS_P1_UDS_SM_Z_01` (P1, Sweep-Z, Vertical, Quiet, 15°C)
    - `MVS_P2_UDS_NM_Z_02` (P2, Noise-Z, Vertical, Train Passing, 10°C)
  - **Local Damage (4 runs):**
    - `MVS_P1_DS1_SM_Y_01` (DS1, P1, Sweep-Y, Quiet, 12°C)
    - `MVS_P2_DS2_SM_Z_01` (DS2, P2, Sweep-Z, Train Passing, 15°C)
    - `MVS_P1_DS3_SM_Z_01` (DS3, P1, Sweep-Z, Train Passing, 10°C)
    - `MVS_P2_DS4_SM_Y_01` (DS4, P2, Sweep-Y, Train Passing, 19°C)
  - **Global Damage (4 runs):**
    - `MVS_P1_DS5_SM_Y_01` (DS5, P1, Sweep-Y, Quiet, 9°C)
    - `MVS_P2_DS6_NM_Z_01` (DS6, P2, Noise-Z, Quiet, 13°C)
    - `MVS_P1_DS7_SM_Z_01` (DS7, P1, Sweep-Z, Train Passing, 12°C)
    - `MVS_P2_DS8_SM_Z_01` (DS8, P2, Sweep-Z, Quiet, 12°C)
- **Training Partition (40 Runs = 80%):**
  - 8 Healthy runs (UDS) and 32 Damaged runs (4 per state DS1–DS8).
  - Out of the 8 Healthy training runs, **2 runs are strictly reserved as an inner healthy validation set** for unsupervised anomaly threshold selection.

> [!WARNING]
> **Methodological Relationship Between Protocols:** Protocol A and Protocol B use the same underlying 50 experimental runs. They represent alternative validation viewpoints (5-fold group cross-validation vs. fixed independent test partition) and **must not be presented as independent experimental replications of each other**.

---

### 2.4 Statistical Independence and Reporting Levels
- **Window Level:** Slicing continuous signals into non-overlapping 5.0-second test windows eliminates shared samples, but temporal autocorrelation remains between successive windows within the same physical test.
- **Run Level (Aggregated):** To ensure scientific defensibility, model evaluations will be reported at two levels:
  1. **Window-Level Metrics:** Precision, Recall, F1, and ROC-AUC calculated across all independent test windows.
  2. **Run-Level Aggregated Metrics:** Macro-level damage decisions per physical test run obtained via majority voting (for classification) or mean anomaly score thresholding (for anomaly detection).

---

## 3. Classification Strategy & Task Hierarchy

Experiments follow a three-tier hierarchy:
1. **Primary Task: Binary Damage Detection (Healthy vs. Damaged)**
   - *Classes:* Healthy ($y=0$, UDS) vs. Damaged ($y=1$, DS1–DS8).
   - *Target:* Minimizing operational false alarms ($FPR \to 0$) while maintaining high damage recall ($Recall \ge 0.95$).
2. **Secondary Task: Three-Class Damage Severity Classification**
   - *Classes:* Healthy ($y=0$), Local Damage ($y=1$, DT1 & DT2: stringers and cross beams), Global Damage ($y=2$, DT3 & DT4: wind bracings and primary truss joints).
   - *Target:* Distinguishing serviceable secondary member damage from safety-critical primary structural failures.
3. **Exploratory Task: Nine-Class Damage State Diagnosis**
   - *Classes:* Individual states UDS, DS1 through DS8.
   - *Target:* Multi-class damage diagnosis, tracking severity progression with explicit acknowledgement of sample size constraints (5 runs per damage state).

---

## 4. Signal Preprocessing & Feature Extraction Strategy

### 4.1 Digital Filtering & Boundary Transient Removal
- **Filter Specifications:** 4th-order zero-phase Butterworth bandpass filter.
  - Passband: **0.5 Hz to 45.0 Hz** (preserves fundamental and higher-order structural modes while removing DC sensor drift and high-frequency electrical noise up to the 50 Hz Nyquist limit).
  - Applied forward-backward (`scipy.signal.filtfilt`) independently within each physical test run.
- **Filter Boundary Edge Removal:**
  - Butterworth filtering can introduce startup and wind-down transients at the signal boundaries.
  - **Trimming:** The first **1.0 second** (100 samples) and the last **1.0 second** (100 samples) of each test run are trimmed before windowing.

### 4.2 Signal Windowing & Stride Specification
- **Window Length ($L$):** $L = 500$ samples ($T = 5.0\text{ s}$ at 100 Hz).
  - Captures $>21$ full fundamental cycles of Hell Bridge ($f_1 \approx 4.2\text{ Hz}$, $T_1 \approx 0.238\text{ s}$).
- **Window Strides:**
  - **Training Windows (with Overlap):** Stride $S_{\text{train}} = 250$ samples ($2.5\text{ s}$, 50% overlap) for sample augmentation within training runs.
  - **Validation & Test Windows (Non-Overlapping):** Stride $S_{\text{test}} = 500$ samples ($5.0\text{ s}$, 0% overlap) to prevent sample overlap in evaluation.
- **Yield per Test Run (after trimming):**
  - ~620 s sweep run: ~246 training windows, ~123 test windows.
  - ~948 s noise run: ~377 training windows, ~188 test windows.
  - Total across all 50 runs: $\approx \mathbf{13,600\text{ training windows}}$ and $\approx \mathbf{6,800\text{ non-overlapping test windows}}$.

---

### 4.3 Spatial Accelerometer Channel Selection

Phase 4 feature extraction prioritizes **16 spatially representative acceleration channels** that span the primary structural members and load paths:

| Channel ID | Sensor | Axis | Location on Hell Bridge | Structural Significance |
| :---: | :---: | :---: | :--- | :--- |
| **Ch 01** | `AG01` | `z` | North wall, deck level ($X = -14.0\text{ m}$) | West end vertical support boundary |
| **Ch 02** | `AG03` | `z` | North wall, deck level ($X = -7.0\text{ m}$) | West quarter-span deck vertical response |
| **Ch 03** | `AG05` | `z` | North wall, deck level ($X = 0.0\text{ m}$) | Midspan North deck vertical response (primary bending) |
| **Ch 04** | `AG07` | `z` | North wall, deck level ($X = +7.0\text{ m}$) | East quarter-span deck vertical response |
| **Ch 05** | `AG11` | `z` | South wall, deck level ($X = -10.5\text{ m}$) | South deck vertical response |
| **Ch 06** | `AG13` | `z` | South wall, deck level ($X = -3.5\text{ m}$) | South deck vertical response near midspan |
| **Ch 07` | `AG15` | `z` | South wall, deck level ($X = +3.5\text{ m}$) | South deck vertical response near midspan |
| **Ch 08** | `AG17` | `z` | South wall, deck level ($X = +10.5\text{ m}$) | East end South deck vertical response |
| **Ch 09** | `AG04` | `z` | North top girder ($X = -3.5\text{ m}, Z = 4.9\text{ m}$) | Upper North truss chord vertical vibration |
| **Ch 10** | `AG06` | `z` | North top girder ($X = +3.5\text{ m}, Z = 4.9\text{ m}$) | Upper North truss chord vertical vibration |
| **Ch 11** | `AG12` | `z` | South top girder ($X = -7.0\text{ m}, Z = 4.6\text{ m}$) | Upper South truss chord vertical vibration |
| **Ch 12** | `AG14` | `z` | South top girder ($X = 0.0\text{ m}, Z = 5.0\text{ m}$) | Apex midspan top chord vertical vibration |
| **Ch 13** | `AG01` | `y` | North wall, deck level ($X = -14.0\text{ m}$) | Transverse lateral support vibration |
| **Ch 14** | `AG05` | `y` | North wall, deck level ($X = 0.0\text{ m}$) | Midspan transverse lateral bending response |
| **Ch 15** | `AG07` | `y` | North wall, deck level ($X = +7.0\text{ m}$) | East transverse lateral response |
| **Ch 16** | `AG14` | `y` | South top girder ($X = 0.0\text{ m}, Z = 5.0\text{ m}$) | Upper wind-bracing lateral vibration (DT3 sensitive) |

*Full 76-Channel Set:* Maintained as an experimental ablation comparison in subsequent phases.

---

### 4.4 Feature Engineering Blueprint & Numerical Stability

18 features are extracted per channel ($16 \times 18 = \mathbf{288\text{ features}}$ per window instance):

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        ENGINEERED FEATURE TAXONOMY (18 PER CHANNEL)                   │
├────────────────────────┬───────────────────────────────┬───────────────────────────────┤
│ 1. Time-Domain Moments │ 2. Waveform & Impulse Factors │ 3. Frequency-Domain Spectral  │
├────────────────────────┼───────────────────────────────┼───────────────────────────────┤
│ • Mean (μ)             │ • Crest Factor (Peak/RMS)     │ • Dominant Peak Frequency     │
│ • Standard Dev (σ)     │ • Shape Factor (RMS/Mean_abs) │ • Spectral Centroid           │
│ • Root Mean Square(RMS)│ • Impulse Factor(Peak/Mean_abs│ • Spectral Spread             │
│ • Variance (σ²)        │ • Clearance Factor            │ • Total Spectral Energy       │
│ • Skewness (S)         │                               │ • Band Energy Ratio (0-10Hz   │
│ • Kurtosis (K)         │                               │   vs 10-30Hz)                 │
│ • Peak Amplitude       │                               │ • Spectral Entropy            │
│ • Peak-to-Peak Range   │                               │                               │
└────────────────────────┴───────────────────────────────┴───────────────────────────────┘
```

#### Numerical Stability Guards:
All feature calculations incorporate an epsilon parameter $\epsilon = 10^{-12}$ to prevent division by zero or log of zero:
- $\text{Skewness} = \frac{\frac{1}{L}\sum (x_i - \mu)^3}{(\sigma^2 + \epsilon)^{1.5}}$
- $\text{Kurtosis} = \frac{\frac{1}{L}\sum (x_i - \mu)^4}{(\sigma^2 + \epsilon)^2} - 3$ (excess kurtosis)
- $\text{Crest Factor} = \frac{\text{Peak}}{\text{RMS} + \epsilon}$
- $\text{Spectral Entropy} = -\sum \hat{P}_k \ln(\hat{P}_k + \epsilon)$, where $\hat{P}_k = \frac{P_k}{\sum P_k + \epsilon}$

#### Scientific Validity of Spectral Features under Sine Sweeps:
1. **Short-Window Limitation:** In a 5.0-second window during a sine sweep, the dominant FFT peak tracks the instantaneous driving frequency ($f_{\text{exc}}(t) \approx 0.5 + 0.0637 t\text{ Hz}$), **not** a free modal frequency.
2. **Scientifically Valid Spectral Indicators:**
   - **Resonance Envelope:** When the sweep traverses structural resonances (~4.2 Hz, ~6.8 Hz, ~11.5 Hz), the structural response power surges. Features such as Total Spectral Energy, Spectral Centroid, and Sub-band Energy Ratio ($E_{0-10\text{Hz}} / E_{10-30\text{Hz}}$) capture this dynamic amplification envelope.
   - **Stationary Noise Runs (`P2-NM-Z`):** Under white noise excitation, spectral peak and centroid directly correspond to the structural modal frequencies.
   - **Cross-Channel Spectral Ratios:** Evaluating the ratio of deck midspan (`AG05-z`) to support (`AG01-z`) normalizes the instantaneous input amplitude and isolates structural frequency response function (FRF) changes.

---

## 5. Research Objectives & Experimental Framework

### 5.1 Objective A: Supervised Baseline Models
- **Models:** Random Forest (300 estimators), XGBoost (early stopping on validation fold), 1D-CNN (3-block convolutional network operating on normalized $16 \times 500$ raw window tensors).
- **Evaluation:** Evaluated under both Protocol A (5-Fold Stratified Group CV) and Protocol B (Independent Benchmark).

---

### 5.2 Objective B: Unsupervised Structural Anomaly Detection
- **Training Pool:** Strictly healthy UDS test runs from the training partition.
- **Models:** Isolation Forest (`contamination='auto'`) and One-Class SVM (RBF kernel, $\nu \in [0.01, 0.1]$).
- **Threshold Selection:** Tuned **exclusively on the 2 healthy validation runs** reserved from the training partition, calibrated to achieve a target false-positive rate ($FPR \le 5\%$).
- **Test Set Protection:** Independent test runs (both healthy and damaged) are **never accessed** during threshold selection.
- **Evaluation:** Reports ROC-AUC, PR-AUC, F1-score, and false-alarm rates across quiet vs. train-crossing runs.

---

### 5.3 Objective C: Semi-Supervised Learning under Run-Level Label Budgets
- **Run-Level Label Allocation:** Entire physical runs are allocated to the labelled set ($L$) or unlabelled set ($U$). Overlapping windows from the same run are never divided between $L$ and $U$.
- **Feasible Label Budgets (Derived from 40 Training Runs):**
  - **Budget 1 (Minimal Viable: 1 run per class):**
    - Binary Task: 1 UDS run + 1 Damaged run = 2 runs (5% of training data).
    - 3-Class Task: 1 UDS run + 1 Local Damage run + 1 Global Damage run = 3 runs (7.5% of training data).
    - 9-Class Task: 1 run per damage state = 9 runs (22.5% of training data).
  - **Budget 2 (Low Budget: 2 runs per class):**
    - 3-Class Task: 2 UDS + 2 Local + 2 Global = 6 runs (15% of training data).
  - **Budget 3 (Moderate Budget: 25% of training runs):** 10 runs (2 UDS + 4 Local + 4 Global).
  - **Budget 4 (Half Budget: 50% of training runs):** 20 runs (4 UDS + 8 Local + 8 Global).
  - **Budget 5 (Full Budget: 100% of training runs):** All 40 training runs (fully supervised reference ceiling).
- **Multi-Seed Evaluation:** To prevent selection bias, each budget level is evaluated across **5 random seeds** (seeds 42, 101, 202, 303, 404), reporting mean $\pm$ standard deviation.
- **Self-Training Workflow:**
  1. Train initial classifier $M_0$ on labelled runs $L$.
  2. Predict probabilities on unlabelled runs $U$.
  3. Filter high-confidence predictions ($\max_c \hat{P}(y=c \mid x) \ge \tau$, with $\tau = 0.90$).
  4. Augment training set with pseudo-labelled instances and retrain.
  5. Evaluate on the untouched **Independent Held-Out Test Set**.

---

### 5.4 Objective D: Operational Robustness and False-Positive Reduction in Structural Health Monitoring

#### Problem Statement:
Vibration-based structural damage detection models may incorrectly classify healthy structural conditions as damaged when subjected to operational vibration variations—particularly railway train-passing events and different excitation conditions. This generates false alarms and undermines the operational trust required for autonomous SHM systems.

#### Research Objective:
Investigate how operational vibration variations affect supervised and anomaly-detection models, and evaluate strategies to reduce false-positive damage predictions without compromising damage detection recall.

#### Required Experiments:
1. **Healthy Condition False-Alarm Audit:** Compare model predictions on healthy bridge measurements under quiet vs. train-passing conditions, calculating and comparing $FPR_{\text{quiet}}$ vs. $FPR_{\text{train}}$.
2. **Feature Confounder Sensitivity:** Quantify the vulnerability of raw amplitude features (RMS, Peak) to train-passing events compared to frequency-domain features (spectral centroid, band energy ratios) and impulse shape factors.
3. **Operational Robustness Training:** Investigate whether training models with balanced representation of operational train variations reduces false alarms on unseen operational tests.
4. **Matched-Condition Damage Recall Audit:** Evaluate damage detection recall on damaged bridge measurements under train-passing conditions vs. quiet conditions across structural damage states that contain train events (DS1, DS3, DS4, DS6, DS7).
5. **Mitigation via Temporal Run-Level Aggregation:** Evaluate whether aggregating window-level predictions over a run (e.g., persistence filtering, majority voting) eliminates transient false alarms caused by brief train passages.

#### Important Constraints & Limitations:
- The natural imbalance of train events (5/10 in UDS, 7/20 in Local, 7/20 in Global, and 0/5 in DS8) is accounted for in all comparative groups.
- Complete operational invariance is **not claimed**; the limits of model discrimination under extreme train-induced transients will be documented transparently.
- Abnormal signals are not automatically interpreted as structural damage.

---

## 6. Implementation Plan for Phase 4

Phase 4 focuses exclusively on building the modular, reproducible, and thoroughly tested preprocessing and data pipeline:

```
ML_Experiments/preprocessing/
├── signal_preprocessing.py        [Butterworth bandpass filter, boundary trimming, window generator]
├── feature_extraction.py          [Vectorized 18 statistical & spectral features with numerical stability]
├── data_loader.py                 [Protocol A 5-fold StratifiedGroupKFold & Protocol B benchmark splitters]
└── tests/
    └── test_preprocessing.py      [Automated unit tests for filtering, windowing, features, and leakage]
```

### Verification Criteria Before Proceeding to Model Training:
1. Unit tests pass with 100% assertions satisfied.
2. Verified zero sample overlap between train and test runs in both Protocol A and Protocol B.
3. Verified numerical stability across all 288 feature calculations with zero NaNs or Infs.
4. Execution time and memory footprint measured and documented.
