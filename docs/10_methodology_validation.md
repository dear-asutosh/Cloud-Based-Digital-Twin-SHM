# Deliverable C: Methodology Validation & Algorithm Review

**Project Title:** Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest  
**Student:** Asutosh Sahoo (MCA 3rd Semester, Regd. No. 25240005)  
**Project Guide:** Dr. Subasish Mohapatra  
**Date:** November 13, 2026  
**Auditor Role:** Senior Machine Learning Research Mentor & Python Code Reviewer  

---

## 1. Preprocessing Pipeline Deep Dive

The preprocessing implementation is contained in three active files under `src/preprocessing/`:
1. `signal_preprocessing.py`
2. `feature_extraction.py`
3. `data_loader.py`

### 1.1 `src/preprocessing/signal_preprocessing.py`

#### Stage 1: Bandpass Filtering (`apply_bandpass_filter`)
- **Input:** Raw acceleration array of shape `(n_channels, n_samples)` in float64.
- **Operation:** Applies a 4th-order zero-phase Butterworth bandpass filter ($0.5\text{ Hz} \le f \le 45.0\text{ Hz}$) using Second-Order Sections (`sosfiltfilt`).
- **Why It Is Necessary:**
  - Raw accelerometers suffer from thermal sensor drift and DC gravity offsets (frequencies $<0.5\text{ Hz}$).
  - High-frequency noise ($>45.0\text{ Hz}$) from electrical power and electromagnetic interference obscures structural modes.
  - The Nyquist frequency at $f_s = 100\text{ Hz}$ is $50.0\text{ Hz}$. A cutoff of $45.0\text{ Hz}$ leaves a healthy anti-aliasing guard band.
  - Zero-phase filtering (`sosfiltfilt`) runs the filter forwards and backwards, completely eliminating phase lag so peaks do not shift in time.
- **Output:** Filtered acceleration array of identical shape `(16, n_samples)`.
- **Contribution to Damage Detection:** Preserves the core natural vibration frequencies of the bridge (fundamental bending and torsional modes, typically 2.0 to 35.0 Hz) while discarding irrelevant electrical noise.

#### Stage 2: Boundary Transient Trimming (`trim_boundary_transients`)
- **Input:** Filtered signal array.
- **Operation:** Slices off $1.0\text{ second}$ ($100\text{ samples}$ at $100\text{ Hz}$) from the beginning and end of each test run.
- **Why It Is Necessary:** Infinite Impulse Response (IIR) filters like Butterworth exhibit initial filter settling transients (startup ringing spikes) before reaching steady state.
- **Output:** Cleaned signal array of length $N - 200\text{ samples}$.
- **Contribution to Damage Detection:** Prevents artificial edge spikes from inflating peak and crest factor features.

#### Stage 3: Temporal Windowing (`generate_windows`)
- **Input:** Filtered, trimmed signal.
- **Operation:** Slices the continuous multi-channel signal into discrete segments of length $W = 500\text{ samples}$ ($5.0\text{ seconds}$).
  - In training mode: Stride $S = 250\text{ samples}$ ($2.5\text{ s}$ step, 50% overlap) to augment training examples.
  - In testing mode: Stride $S = 500\text{ samples}$ ($5.0\text{ s}$ step, 0% overlap) to ensure completely independent, non-overlapping evaluation windows.
- **Why It Is Necessary:** Continuous time series cannot be classified as a single infinite block. Dividing into 5-second windows provides repeated statistical observations.
- **Output:** 3D array of shape `(n_windows, 16_channels, 500_samples)`.

---

## 2. Feature Extraction Deep Dive (`src/preprocessing/feature_extraction.py`)

For every 5-second window on each of the 16 channels, exactly 18 features are calculated. Across 16 channels, this yields the **288-dimensional tabular feature vector**:
$$\mathbf{x} \in \mathbb{R}^{288}$$

### Physical Interpretation of Implemented Features

| Feature Name | Mathematical Definition | Physical Meaning in Structural Health Monitoring |
| :--- | :---: | :--- |
| **Mean ($\mu$)** | $\frac{1}{N}\sum x_i$ | DC baseline level; should remain $\approx 0$ for dynamic vibration. |
| **Standard Deviation ($\sigma$)** | $\sqrt{\frac{1}{N}\sum(x_i - \mu)^2}$ | Energy dispersion of the vibration around the mean. |
| **Variance ($\sigma^2$)** | $\sigma^2$ | Instantaneous dynamic vibration power. |
| **Root Mean Square (RMS)** | $\sqrt{\frac{1}{N}\sum x_i^2}$ | Overall vibration intensity. Structural damage increases vibration amplitude and RMS under dynamic loads. |
| **Peak Amplitude** | $\max(|x_i|)$ | Extreme displacement shock experienced by the bridge joint. |
| **Peak-to-Peak** | $\max(x_i) - \min(x_i)$ | Total dynamic range of vibration displacement. |
| **Skewness** | $\frac{\frac{1}{N}\sum(x_i-\mu)^3}{\sigma^3}$ | Asymmetry of vibration. Symmetrical vibration $\approx 0$; cracks or boundary clamping cause asymmetric motion. |
| **Excess Kurtosis** | $\frac{\frac{1}{N}\sum(x_i-\mu)^4}{\sigma^4} - 3$ | Peakedness / heavy tails. Loose bolts, rattling joints, and structural impacts generate sharp spikes, causing high kurtosis ($>0$). |
| **Crest Factor** | $\frac{\text{Peak}}{\text{RMS}}$ | Ratio of extreme shock to continuous background vibration. Detects sudden localized impacts. |
| **Shape Factor** | $\frac{\text{RMS}}{\frac{1}{N}\sum\|x_i\|}$ | Waveform distortion indicator. Sensitive to changes in structural modal shapes. |
| **Impulse Factor** | $\frac{\text{Peak}}{\frac{1}{N}\sum\|x_i\|}$ | Sensitive to isolated impulsive structural shocks. |
| **Clearance Factor** | $\frac{\text{Peak}}{(\frac{1}{N}\sum\sqrt{\|x_i\|})^2}$ | Sensitive to mechanical rubbing or loosened structural pin connections. |
| **Dominant Frequency** | $\arg\max_f (\text{PSD}(f))$ | The fundamental resonant natural frequency of the bridge. Shifts downward when stiffness is lost. |
| **Spectral Centroid** | $\frac{\sum f \cdot \text{PSD}(f)}{\sum \text{PSD}(f)}$ | "Center of mass" of vibration spectrum. Damage shifts vibration energy toward lower frequencies. |
| **Spectral Spread** | $\sqrt{\frac{\sum(f - f_c)^2 \cdot \text{PSD}(f)}{\sum \text{PSD}(f)}}$ | Bandwidth of vibration energy across the frequency spectrum. |
| **Total Spectral Energy** | $\sum \text{PSD}(f) \cdot \Delta f$ | Total energy across all frequencies, verifying Parseval's theorem. |
| **Band Energy Ratio** | $\frac{E_{0-10\text{ Hz}}}{E_{10-30\text{ Hz}}}$ | Ratio of energy in primary bending modes (0–10 Hz) vs. higher torsional modes (10–30 Hz). |
| **Spectral Entropy** | $-\sum p_i \log_2(p_i)$ | Measure of spectral randomness. Undamaged bridges show organized modal peaks; damaged bridges show chaotic broadband response. |

---

## 3. Data Loader & Caching (`src/preprocessing/data_loader.py`)

- **Feature Caching:** Extracting 288 features from 2.4 GB of raw vibration data requires approximately 10–15 minutes of compute time. The `HBTAFeatureCache` class pre-extracts and serializes all 50 runs into compressed NumPy arrays (`results/features/hbta_16ch_features_train_stride.npz` and `test_stride.npz`).
- **Feature Scaling (`StandardScaler`):**
  - Conventional models like **SVM** and **KNN** rely on geometric distances ($L_2$ Euclidean norm) and are severely distorted if features with large numerical magnitudes (e.g., Total Energy $\sim 10^3$) dominate features with small numerical values (e.g., RMS $\sim 10^{-2}$).
  - Random Forest and XGBoost are invariant to monotonic feature scaling because decision trees split on individual feature thresholds.
  - **Leakage-Safe Scaling:** `StandardScaler.fit()` is computed **strictly on training windows** ($\boldsymbol{\mu}_{\text{train}}, \boldsymbol{\sigma}_{\text{train}}$) and applied to test windows via `transform()`.

---

## 4. Machine Learning Methodology Validation

### 4.1 Random Forest (Primary Proposed Model)
- **Architecture:** `RandomForestClassifier(n_estimators=100, max_depth=15, max_features='sqrt', class_weight='balanced')`.
- **How It Works:**
  1. Draws $B = 100$ bootstrap datasets from training windows with replacement.
  2. For each tree, at each decision split, randomly selects $m = \sqrt{288} \approx 17$ candidate features.
  3. Splits on the feature threshold that maximizes Gini impurity reduction.
  4. Aggregate prediction is computed via majority voting across all 100 trees.
- **Why Suitable for SHM:**
  - Robust against non-Gaussian noise and sensor anomalies.
  - Captures complex non-linear interactions between vibration features.
  - Provides **Gini Feature Importances**, enabling physical interpretation of which sensors and features detected the damage.

### 4.2 XGBoost (Gradient Boosted Decision Trees)
- **Architecture:** `xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8)`.
- **How It Differs from Random Forest:**
  - Random Forest builds trees **in parallel and independently** using bagging.
  - XGBoost builds trees **sequentially** using boosting: each successive tree predicts the negative gradient (residuals) of the cross-entropy loss function from previous trees.
  - Uses $L_1$ and $L_2$ regularization on tree leaf weights to prevent overfitting.

### 4.3 Support Vector Machine (SVM) — Required Comparison
- **Role in Research:** Represents **maximum-margin geometric learning**.
- **How It Works:** Maps 288-dimensional feature vectors into an infinite-dimensional Hilbert space using the Radial Basis Function (RBF) kernel:
  $$K(\mathbf{x}, \mathbf{z}) = \exp(-\gamma \|\mathbf{x} - \mathbf{z}\|^2)$$
  Finds the optimal separating hyperplane that maximizes the geometric distance (margin) to the nearest support vectors.
- **Why It Is Useful:** Highly effective in high-dimensional feature spaces ($D=288$), providing a mathematical contrast to tree-based partitioning.

### 4.4 K-Nearest Neighbors (KNN) — Required Comparison
- **Role in Research:** Represents **instance-based (lazy) non-parametric learning**.
- **How It Works:** Stores all training feature vectors. When classifying an unseen 5-second test window, computes Euclidean distances to all training points, identifies the $k = 5$ closest neighbors, and assigns the majority label.
- **Why It Is Useful:** Serves as the most intuitive, assumption-free baseline. Demonstrates whether structural damage can be detected purely through geometric proximity in feature space.

---

## 5. Review of the 1D-CNN Baseline Claim

The previous audit described `src/models/cnn_1d.py` as an optional baseline associated with the reference paper:
> *Dang, Tatipamula, & Nguyen (2021). "Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning." IEEE Transactions on Industrial Informatics.*

### Independent Audit of the Reference Paper vs. Repository
1. **The Reference Paper Did NOT Use Hell Bridge:**
   - Dang et al. (2021) validated their deep learning framework on:
     - Case Study 1: A laboratory-scale model bridge (numerical and experimental simulation).
     - Case Study 2: The **Nam O railway bridge** in Da Nang, Vietnam.
   - The Hell Bridge dataset (`Dataset/data_100Hz.h5`) was collected in Norway by **Svendsen et al. (2022)**.
2. **What `cnn_1d.py` Actually Implements:**
   - It implements a 3-block 1D Convolutional Neural Network with Batch Normalization, ReLU, Global Average Pooling, and a Linear classification head in PyTorch.
   - It accepts raw multi-channel acceleration windows of shape `(Batch, Channels=16, Length=500)`.
3. **Academic Conclusion:**
   - `cnn_1d.py` is an **architectural adaptation** of Dang et al.'s deep learning approach, evaluated on the Hell Bridge dataset.
   - It is **NOT an exact empirical reproduction** of Dang et al.'s published numbers, because the bridge structure, sensor array, and vibration data are entirely different.
   - **Recommendation:** Keep `cnn_1d.py` as an **optional deep learning reference baseline**. Clearly explain in your dissertation that you tested Dang et al.'s proposed 1D-CNN architecture on the full-scale Hell Bridge benchmark to compare deep learning against conventional Random Forest.

