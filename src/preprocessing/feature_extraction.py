#!/usr/bin/env python3
"""
feature_extraction.py
---------------------
Vectorized, numerically stable feature extraction for vibration-based SHM.

Extracts 18 engineered features per acceleration channel:
1. Time-Domain Moments (8):
   - Mean, Standard Deviation, Root Mean Square (RMS), Variance, Skewness, Kurtosis (excess), Peak, Peak-to-Peak
2. Waveform & Impulse Indicators (4):
   - Crest Factor, Shape Factor, Impulse Factor, Clearance Factor
3. Frequency-Domain Spectral Indicators (6):
   - Dominant Peak Frequency, Spectral Centroid, Spectral Spread, Total Spectral Energy,
     Band Energy Ratio (0-10 Hz vs. 10-30 Hz), Spectral Entropy

Numerical stability guards:
- All divisions and logarithms are protected by epsilon = 1e-12.
- Clean vectorization across all windows in a batch for high throughput.
"""

from typing import List, Optional, Tuple
import numpy as np

EPSILON = 1e-12

FEATURE_NAMES_PER_CHANNEL = [
    "mean",
    "std",
    "rms",
    "var",
    "skewness",
    "kurtosis",
    "peak",
    "peak_to_peak",
    "crest_factor",
    "shape_factor",
    "impulse_factor",
    "clearance_factor",
    "dominant_freq",
    "spectral_centroid",
    "spectral_spread",
    "total_energy",
    "band_energy_ratio",
    "spectral_entropy"
]


def extract_single_channel_features(
    channel_windows: np.ndarray,
    fs: float = 100.0,
    eps: float = EPSILON
) -> np.ndarray:
    """
    Extracts 18 engineered features for a single channel across multiple windows.

    Parameters:
        channel_windows: 2D array of shape (n_windows, window_len).
        fs: Sampling frequency in Hz (default: 100.0).
        eps: Small epsilon to prevent zero division or log(0) (default: 1e-12).

    Returns:
        2D array of shape (n_windows, 18) containing float64 feature vectors.
    """
    if channel_windows.ndim != 2:
        raise ValueError(f"Expected 2D array (n_windows, window_len), got {channel_windows.shape}")

    n_windows, window_len = channel_windows.shape
    if n_windows == 0:
        return np.empty((0, len(FEATURE_NAMES_PER_CHANNEL)), dtype=np.float64)

    x = channel_windows.astype(np.float64)

    # 1. Statistical Moments
    mean = np.mean(x, axis=-1)
    var = np.var(x, axis=-1)
    std = np.sqrt(np.maximum(0.0, var))
    rms = np.sqrt(np.mean(x**2, axis=-1))

    # Centered data for higher-order moments
    x_centered = x - mean[:, np.newaxis]
    skewness = np.mean(x_centered**3, axis=-1) / ((var + eps)**1.5)
    # Excess kurtosis (normal distribution = 0)
    kurtosis = (np.mean(x_centered**4, axis=-1) / ((var**2) + eps)) - 3.0

    peak = np.max(np.abs(x), axis=-1)
    peak_to_peak = np.max(x, axis=-1) - np.min(x, axis=-1)

    # 2. Waveform & Impulse Indicators
    abs_x = np.abs(x)
    abs_mean = np.mean(abs_x, axis=-1)

    crest_factor = peak / (rms + eps)
    shape_factor = rms / (abs_mean + eps)
    impulse_factor = peak / (abs_mean + eps)

    sqrt_abs_mean = np.mean(np.sqrt(abs_x), axis=-1)
    clearance_factor = peak / ((sqrt_abs_mean**2) + eps)

    # 3. Frequency-Domain Spectral Features via FFT
    # Window length determines FFT frequency bins
    rfft_vals = np.fft.rfft(x, axis=-1)
    psd = (np.abs(rfft_vals)**2) / window_len
    freqs = np.fft.rfftfreq(window_len, d=1.0 / fs)

    total_energy = np.sum(psd, axis=-1)
    p_norm = psd / (total_energy[:, np.newaxis] + eps)

    # Dominant peak frequency
    dom_idx = np.argmax(psd, axis=-1)
    dominant_freq = freqs[dom_idx]

    # Spectral Centroid (mean frequency weighted by power)
    spectral_centroid = np.sum(freqs[np.newaxis, :] * p_norm, axis=-1)

    # Spectral Spread (spectral standard deviation)
    freq_diff_sq = (freqs[np.newaxis, :] - spectral_centroid[:, np.newaxis])**2
    spectral_spread = np.sqrt(np.maximum(0.0, np.sum(freq_diff_sq * p_norm, axis=-1)))

    # Band Energy Ratio: Energy in [0, 10 Hz] vs. Energy in [10, 30 Hz]
    mask_0_10 = (freqs >= 0.0) & (freqs <= 10.0)
    mask_10_30 = (freqs > 10.0) & (freqs <= 30.0)

    e_0_10 = np.sum(psd[:, mask_0_10], axis=-1)
    e_10_30 = np.sum(psd[:, mask_10_30], axis=-1)
    band_energy_ratio = e_0_10 / (e_10_30 + eps)

    # Spectral Entropy (Wiener-like information entropy of normalized spectrum)
    # p_norm is in [0, 1], sum(p_norm) = 1.0
    spectral_entropy = -np.sum(p_norm * np.log(p_norm + eps), axis=-1)

    # Stack features into (n_windows, 18)
    features = np.column_stack([
        mean,
        std,
        rms,
        var,
        skewness,
        kurtosis,
        peak,
        peak_to_peak,
        crest_factor,
        shape_factor,
        impulse_factor,
        clearance_factor,
        dominant_freq,
        spectral_centroid,
        spectral_spread,
        total_energy,
        band_energy_ratio,
        spectral_entropy
    ])

    return features


def extract_multichannel_features(
    windows: np.ndarray,
    channel_names: Optional[List[str]] = None,
    fs: float = 100.0,
    eps: float = EPSILON
) -> Tuple[np.ndarray, List[str]]:
    """
    Extracts engineered features across all channels for multi-channel vibration windows.

    Parameters:
        windows: 3D array of shape (n_windows, n_channels, window_len).
        channel_names: Optional list of channel names (length n_channels).
        fs: Sampling frequency in Hz.
        eps: Numerical stability constant.

    Returns:
        feature_matrix: 2D array of shape (n_windows, n_channels * 18).
        full_feature_names: List of strings e.g. ['AG01-z_mean', 'AG01-z_std', ...].
    """
    if windows.ndim != 3:
        raise ValueError(f"Expected 3D array (n_windows, n_channels, window_len), got {windows.shape}")

    n_windows, n_channels, window_len = windows.shape

    if channel_names is None:
        channel_names = [f"ch_{i:02d}" for i in range(n_channels)]
    elif len(channel_names) != n_channels:
        raise ValueError(
            f"Length of channel_names ({len(channel_names)}) does not match n_channels ({n_channels})."
        )

    all_channel_features = []
    full_feature_names = []

    for ch_idx in range(n_channels):
        ch_name = channel_names[ch_idx]
        ch_windows = windows[:, ch_idx, :]
        ch_feats = extract_single_channel_features(ch_windows, fs=fs, eps=eps)
        all_channel_features.append(ch_feats)

        for feat_name in FEATURE_NAMES_PER_CHANNEL:
            full_feature_names.append(f"{ch_name}_{feat_name}")

    if n_channels > 0 and n_windows > 0:
        feature_matrix = np.hstack(all_channel_features)
    else:
        feature_matrix = np.empty((n_windows, n_channels * len(FEATURE_NAMES_PER_CHANNEL)), dtype=np.float64)

    return feature_matrix, full_feature_names

