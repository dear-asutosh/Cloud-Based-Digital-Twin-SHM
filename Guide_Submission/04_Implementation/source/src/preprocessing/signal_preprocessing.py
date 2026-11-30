#!/usr/bin/env python3
"""
signal_preprocessing.py
-----------------------
Modular signal conditioning, filtering, and windowing pipeline for the Hell Bridge Test Arena dataset.

Key components:
1. 4th-order zero-phase Butterworth bandpass filter (0.5 Hz - 45.0 Hz).
2. Boundary transient removal (trimming 1.0 s startup and wind-down edges).
3. Run-level sliding window generation (5.0 s windows, parameterized strides).
4. Full run-level data loader with metadata association.

All operations preserve run-level integrity: no window ever spans multiple physical test runs.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from scipy import signal
import h5py

# Default 16 spatially representative acceleration channels
DEFAULT_16_CHANNELS = [
    ("AG01", "z"), ("AG03", "z"), ("AG05", "z"), ("AG07", "z"),
    ("AG11", "z"), ("AG13", "z"), ("AG15", "z"), ("AG17", "z"),
    ("AG04", "z"), ("AG06", "z"), ("AG12", "z"), ("AG14", "z"),
    ("AG01", "y"), ("AG05", "y"), ("AG07", "y"), ("AG14", "y")
]


def apply_bandpass_filter(
    data: np.ndarray,
    fs: float = 100.0,
    lowcut: float = 0.5,
    highcut: float = 45.0,
    order: int = 4
) -> np.ndarray:
    """
    Applies a zero-phase Butterworth bandpass filter using Second-Order Sections (SOS)
    for superior numerical stability and frequency response fidelity.

    Parameters:
        data: 1D or 2D array of shape (n_samples,) or (n_channels, n_samples).
        fs: Sampling frequency in Hz (default: 100.0).
        lowcut: Lower cut-off frequency in Hz (default: 0.5).
        highcut: Upper cut-off frequency in Hz (default: 45.0).
        order: Filter order (default: 4).

    Returns:
        Filtered array with identical shape and float64 dtype.
    """
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    # Use Second-Order Sections (SOS) for numerical stability and zero phase distortion
    sos = signal.butter(order, [low, high], btype='bandpass', output='sos')

    if data.ndim == 1:
        return signal.sosfiltfilt(sos, data)
    elif data.ndim == 2:
        return signal.sosfiltfilt(sos, data, axis=-1)
    else:
        raise ValueError(f"Expected 1D or 2D input array, got shape {data.shape}")


def trim_boundary_transients(
    data: np.ndarray,
    fs: float = 100.0,
    trim_sec: float = 1.0
) -> np.ndarray:
    """
    Trims filter startup and wind-down boundary transient regions from beginning and end.

    Parameters:
        data: Array with time dimension along the last axis.
        fs: Sampling frequency in Hz (default: 100.0).
        trim_sec: Duration in seconds to trim from each boundary (default: 1.0 s).

    Returns:
        Trimmed array along the time axis.
    """
    trim_samples = int(round(trim_sec * fs))
    if trim_samples <= 0:
        return data

    n_samples = data.shape[-1]
    if 2 * trim_samples >= n_samples:
        raise ValueError(
            f"Cannot trim {trim_samples*2} samples from signal of length {n_samples}."
        )

    if data.ndim == 1:
        return data[trim_samples:-trim_samples]
    elif data.ndim == 2:
        return data[:, trim_samples:-trim_samples]
    else:
        return data[..., trim_samples:-trim_samples]


def generate_windows(
    data: np.ndarray,
    window_len: int = 500,
    stride: int = 250
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Slices a continuous multi-channel signal into sliding time windows.

    Parameters:
        data: Array of shape (n_channels, n_samples) or (n_samples,).
        window_len: Number of discrete samples per window (default: 500 = 5.0 s @ 100 Hz).
        stride: Stride in samples between successive windows (default: 250 = 2.5 s for 50% overlap).

    Returns:
        windows: Array of shape (n_windows, n_channels, window_len) if 2D, or (n_windows, window_len) if 1D.
        start_indices: 1D array of sample start indices for each window.
    """
    if data.ndim == 1:
        n_samples = len(data)
        n_channels = 1
        data_2d = data[np.newaxis, :]
    elif data.ndim == 2:
        n_channels, n_samples = data.shape
        data_2d = data
    else:
        raise ValueError(f"Expected 1D or 2D array, got shape {data.shape}")

    if n_samples < window_len:
        return np.empty((0, n_channels, window_len), dtype=data.dtype), np.empty((0,), dtype=int)

    start_indices = np.arange(0, n_samples - window_len + 1, stride)
    n_windows = len(start_indices)

    windows = np.empty((n_windows, n_channels, window_len), dtype=data.dtype)
    for i, start_idx in enumerate(start_indices):
        windows[i] = data_2d[:, start_idx : start_idx + window_len]

    if data.ndim == 1:
        windows = windows[:, 0, :]

    return windows, start_indices


def load_raw_run_channels(
    h5_file: h5py.File,
    test_id: str,
    selected_channels: Optional[List[Tuple[str, str]]] = None
) -> Tuple[np.ndarray, List[str]]:
    """
    Loads raw continuous time series for the specified channels from an HDF5 run group.

    Parameters:
        h5_file: Open h5py.File object in read mode.
        test_id: Name of the test group (e.g., 'MVS_P1_DS1_SM_Y_01').
        selected_channels: List of (sensor_id, axis) tuples. Defaults to DEFAULT_16_CHANNELS.

    Returns:
        raw_signals: Array of shape (n_channels, n_samples) of dtype float64.
        channel_names: List of formatted strings (e.g., ['AG01-z', 'AG03-z', ...]).
    """
    if selected_channels is None:
        selected_channels = DEFAULT_16_CHANNELS

    if test_id not in h5_file:
        raise KeyError(f"Test ID '{test_id}' not found in HDF5 file.")

    test_grp = h5_file[test_id]
    acc_grp = test_grp["acceleration"]

    channel_data = []
    channel_names = []

    for sensor_name, axis in selected_channels:
        if sensor_name not in acc_grp:
            raise KeyError(f"Sensor '{sensor_name}' not found under '{test_id}/acceleration'.")
        s_grp = acc_grp[sensor_name]
        if axis not in s_grp:
            raise KeyError(f"Axis '{axis}' not found under '{test_id}/acceleration/{sensor_name}'.")

        sig = s_grp[axis][:]
        channel_data.append(sig)
        channel_names.append(f"{sensor_name}-{axis}")

    raw_signals = np.array(channel_data, dtype=np.float64)
    return raw_signals, channel_names


def load_and_preprocess_run(
    h5_file: h5py.File,
    test_id: str,
    selected_channels: Optional[List[Tuple[str, str]]] = None,
    fs: float = 100.0,
    filter_signal: bool = True,
    lowcut: float = 0.5,
    highcut: float = 45.0,
    filter_order: int = 4,
    trim_sec: float = 1.0,
    window_len: int = 500,
    stride: int = 250
) -> Dict[str, Union[np.ndarray, str, int, float, List[str]]]:
    """
    Loads, filters, trims, and windows vibration signals for a single experimental run.

    Parameters:
        h5_file: Open h5py.File object.
        test_id: Group key for the run.
        selected_channels: List of (sensor, axis) tuples.
        fs: Sampling rate (Hz).
        filter_signal: Whether to apply the bandpass filter.
        lowcut, highcut, filter_order: Filter parameters.
        trim_sec: Seconds to trim from start and end.
        window_len: Window length in samples.
        stride: Window stride in samples.

    Returns:
        Dictionary containing:
            - 'windows': Array of shape (n_windows, n_channels, window_len)
            - 'start_indices': Array of window start sample indices
            - 'channel_names': List of channel names
            - 'test_id': Test ID string
            - 'damage_state': e.g., 'UDS', 'DS1', ...
            - 'binary_label': 0 for UDS, 1 for DS1-DS8
            - 'three_class_label': 0 for UDS, 1 for Local, 2 for Global
            - 'nine_class_label': 0 for UDS, 1-8 for DS1-DS8
            - 'mvs_mode': 'Sweep mode (sine)' or 'Noise mode'
            - 'mvs_position': 'Position P1' or 'Position P2'
            - 'mvs_direction': 'Horizontal lateral ...' or 'Vertical ...'
            - 'train_passing': 'Yes' or 'No'
            - 'temperature': Ambient temperature (int/float)
            - 'date': Date string
    """
    # 1. Load raw channels
    raw_signals, channel_names = load_raw_run_channels(h5_file, test_id, selected_channels)

    # 2. Apply bandpass filter
    if filter_signal:
        processed_signals = apply_bandpass_filter(
            raw_signals, fs=fs, lowcut=lowcut, highcut=highcut, order=filter_order
        )
    else:
        processed_signals = raw_signals

    # 3. Trim boundary transients
    if trim_sec > 0.0:
        processed_signals = trim_boundary_transients(processed_signals, fs=fs, trim_sec=trim_sec)

    # 4. Generate sliding windows
    windows, start_indices = generate_windows(processed_signals, window_len=window_len, stride=stride)

    # 5. Extract metadata attributes
    attrs = dict(h5_file[test_id].attrs)
    damage_state = str(attrs.get("damage_state", "UNKNOWN"))

    binary_label = 0 if damage_state == "UDS" else 1

    if damage_state == "UDS":
        three_class_label = 0
        nine_class_label = 0
    elif damage_state in ["DS1", "DS2", "DS3", "DS4"]:
        three_class_label = 1
        nine_class_label = int(damage_state.replace("DS", ""))
    elif damage_state in ["DS5", "DS6", "DS7", "DS8"]:
        three_class_label = 2
        nine_class_label = int(damage_state.replace("DS", ""))
    else:
        three_class_label = -1
        nine_class_label = -1

    return {
        "windows": windows,
        "start_indices": start_indices,
        "channel_names": channel_names,
        "test_id": test_id,
        "damage_state": damage_state,
        "binary_label": binary_label,
        "three_class_label": three_class_label,
        "nine_class_label": nine_class_label,
        "mvs_mode": str(attrs.get("mvs_mode", "UNKNOWN")),
        "mvs_position": str(attrs.get("mvs_position", "UNKNOWN")),
        "mvs_direction": str(attrs.get("mvs_direction", "UNKNOWN")),
        "train_passing": str(attrs.get("train_passing", "UNKNOWN")),
        "temperature": int(attrs.get("temperature", -999)),
        "date": str(attrs.get("date", "UNKNOWN")),
        "n_samples_processed": processed_signals.shape[-1]
    }

