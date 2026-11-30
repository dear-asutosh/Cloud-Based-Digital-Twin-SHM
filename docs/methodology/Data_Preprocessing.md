# Data Preprocessing & Feature Extraction

**Source Modules:** `04_Implementation/source/src/preprocessing/signal_preprocessing.py`, `feature_extraction.py`, and `data_loader.py`.

---

## 1. Signal Conditioning Pipeline

Raw multi-channel acceleration recordings from `data_100Hz.h5` ($f_s = 100.0\text{ Hz}$) undergo three deterministic conditioning steps:

1. **Bandpass Filtering:** Zero-phase 4th-order digital Butterworth bandpass filter applied via `scipy.signal.sosfiltfilt` to remove sensor DC offset, low-frequency thermal drift, and high-frequency aliasing noise.
   * *Configuration Note:* `signal_preprocessing.py` (`apply_bandpass_filter` and `load_and_preprocess_run`) defaults to `lowcut=0.5 Hz`, `highcut=45.0 Hz`, and `data_loader.py` (`HBTAFeatureCache.process_and_cache_all_runs`) invokes `load_and_preprocess_run` with default `highcut=45.0 Hz`. Earlier project summary documents (`README.md`, `Project_Scope.md`) refer to `0.5–40.0 Hz`; the actual cached feature matrices used in the experiments correspond to the `0.5–45.0 Hz` implementation default.
2. **Transient Edge Trimming:** $1.0\text{ second}$ ($100$ samples) is trimmed from both the start and end of each filtered physical run to eliminate filter startup/edge transients.
3. **Temporal Window Segmentation:** Continuous signals are segmented into $5.0\text{-second}$ windows ($500$ samples $\times 16$ channels):
   * **Training Partition (40 runs):** $50\%$ overlap stride ($2.5\text{ s}$ step) $\rightarrow 10,932$ windows.
   * **Held-Out Test Partition (10 runs):** $0\%$ overlap (non-overlapping $5.0\text{ s}$ step) $\rightarrow 1,370$ windows.

---

## 2. 288-Dimensional Domain Feature Engineering

From each $500 \times 16$ window, **18 domain-engineered features** are extracted per accelerometer channel ($18 \times 16 = 288$ features per window):

### Time-Domain Statistical Moments (8 per channel)
1. Mean ($\mu$)
2. Standard Deviation ($\sigma$)
3. Variance ($\sigma^2$)
4. Root Mean Square (RMS)
5. Skewness
6. Excess Kurtosis
7. Peak Amplitude ($\max |x|$)
8. Peak-to-Peak Range ($\max x - \min x$)

### Impulse & Waveform Shape Indicators (4 per channel)
9. Crest Factor ($\text{Peak} / \text{RMS}$)
10. Shape Factor ($\text{RMS} / \text{mean}(|x|)$)
11. Impulse Factor ($\text{Peak} / \text{mean}(|x|)$)
12. Clearance Factor ($\text{Peak} / (\text{mean}(\sqrt{|x|}))^2$)

### Frequency-Domain Spectral Features (6 per channel)
Computed from the single-sided Power Spectral Density (PSD):
13. Dominant Frequency ($f_{\text{dom}}$)
14. Spectral Centroid
15. Spectral Spread
16. Total Spectral Energy
17. Band Energy Ratio ($0.5\text{–}15\text{ Hz}$ energy / Total energy)
18. Spectral Entropy

---

## 3. Leakage-Free Feature Standardization

* `StandardScaler` (`scikit-learn`) is fitted **exclusively** on the $10,932$ training windows (`scaler_protocol_b.joblib`, included in `06_Digital_Twin_Prototype/backend/`).
* The $1,370$ held-out test windows are transformed using the frozen training mean and variance, guaranteeing zero test-set statistical leakage.

