#!/usr/bin/env python3
"""
test_preprocessing.py
---------------------
Automated unit test suite verifying Phase 4 signal preprocessing, feature extraction,
data loading, leakage prevention, and numerical stability.
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd
import h5py

# Add parent directory to path so imports work cleanly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing.signal_preprocessing import (
    apply_bandpass_filter,
    trim_boundary_transients,
    generate_windows,
    load_raw_run_channels,
    load_and_preprocess_run,
    DEFAULT_16_CHANNELS
)
from src.preprocessing.feature_extraction import (
    extract_single_channel_features,
    extract_multichannel_features,
    FEATURE_NAMES_PER_CHANNEL
)
from src.preprocessing.data_loader import (
    load_dataset_metadata,
    get_protocol_a_folds,
    get_protocol_b_split,
    get_semi_supervised_budget_split,
    get_unsupervised_healthy_splits,
    get_operational_robustness_splits,
    get_partition_data,
    load_cached_dataset,
    PROTOCOL_B_TEST_RUNS,
    DEFAULT_H5_PATH,
    DEFAULT_METADATA_PATH,
)

H5_PATH = DEFAULT_H5_PATH
METADATA_PATH = DEFAULT_METADATA_PATH


class TestSignalPreprocessing(unittest.TestCase):
    """Tests for signal filtering, trimming, and window generation."""

    def setUp(self):
        self.fs = 100.0
        self.n_samples = 2000
        self.time = np.arange(self.n_samples) / self.fs
        # Composite signal: DC offset + 5 Hz (pass) + 15 Hz (pass) + 48 Hz (attenuate)
        self.signal_1d = (
            2.0 +
            1.5 * np.sin(2 * np.pi * 5.0 * self.time) +
            0.8 * np.sin(2 * np.pi * 15.0 * self.time) +
            1.0 * np.sin(2 * np.pi * 48.0 * self.time)
        )
        self.signal_2d = np.vstack([self.signal_1d, self.signal_1d * 0.5])

    def test_bandpass_filter_1d_and_2d(self):
        """Verify filter shapes and DC/high-frequency attenuation."""
        filtered_1d = apply_bandpass_filter(self.signal_1d, fs=self.fs, lowcut=0.5, highcut=45.0)
        self.assertEqual(filtered_1d.shape, self.signal_1d.shape)
        # DC component (mean of 2.0) should be suppressed close to 0
        self.assertAlmostEqual(np.mean(filtered_1d), 0.0, places=1)

        filtered_2d = apply_bandpass_filter(self.signal_2d, fs=self.fs, lowcut=0.5, highcut=45.0)
        self.assertEqual(filtered_2d.shape, self.signal_2d.shape)
        self.assertAlmostEqual(np.mean(filtered_2d[0]), 0.0, places=1)
        self.assertAlmostEqual(np.mean(filtered_2d[1]), 0.0, places=1)

    def test_trim_boundary_transients(self):
        """Verify exact sample trimming from boundaries."""
        trimmed = trim_boundary_transients(self.signal_2d, fs=self.fs, trim_sec=1.0)
        expected_len = self.n_samples - 2 * int(1.0 * self.fs)
        self.assertEqual(trimmed.shape, (2, expected_len))

    def test_generate_windows(self):
        """Verify sliding window generation shapes and strides."""
        # 2 channels, 1000 samples
        data = np.ones((2, 1000))
        # 50% overlap: window=500, stride=250 -> 3 windows: 0, 250, 500
        windows, start_idx = generate_windows(data, window_len=500, stride=250)
        self.assertEqual(windows.shape, (3, 2, 500))
        np.testing.assert_array_equal(start_idx, np.array([0, 250, 500]))

        # Non-overlapping: window=500, stride=500 -> 2 windows: 0, 500
        windows_non_ov, start_idx_non_ov = generate_windows(data, window_len=500, stride=500)
        self.assertEqual(windows_non_ov.shape, (2, 2, 500))
        np.testing.assert_array_equal(start_idx_non_ov, np.array([0, 500]))


class TestFeatureExtraction(unittest.TestCase):
    """Tests for numerical stability and correctness of 18 engineered features."""

    def setUp(self):
        self.fs = 100.0
        self.window_len = 500
        self.n_windows = 4

    def test_numerical_stability_edge_cases(self):
        """Ensure no NaNs or Infs for flatline, impulse, or zero signals."""
        # Edge Case 1: All zeros (flatline dead sensor)
        zeros_win = np.zeros((self.n_windows, self.window_len))
        feats_zeros = extract_single_channel_features(zeros_win, fs=self.fs)
        self.assertEqual(feats_zeros.shape, (self.n_windows, 18))
        self.assertFalse(np.isnan(feats_zeros).any(), "NaN found in all-zero features")
        self.assertFalse(np.isinf(feats_zeros).any(), "Inf found in all-zero features")

        # Edge Case 2: Constant non-zero signal (variance = 0)
        const_win = np.full((self.n_windows, self.window_len), 3.14159)
        feats_const = extract_single_channel_features(const_win, fs=self.fs)
        self.assertFalse(np.isnan(feats_const).any(), "NaN found in constant signal features")
        self.assertFalse(np.isinf(feats_const).any(), "Inf found in constant signal features")

        # Edge Case 3: Impulse signal (single spike)
        impulse_win = np.zeros((self.n_windows, self.window_len))
        impulse_win[:, 250] = 10.0
        feats_impulse = extract_single_channel_features(impulse_win, fs=self.fs)
        self.assertFalse(np.isnan(feats_impulse).any(), "NaN found in impulse signal features")
        self.assertFalse(np.isinf(feats_impulse).any(), "Inf found in impulse signal features")

    def test_sine_wave_features(self):
        """Verify frequency and amplitude properties of a pure sine wave."""
        t = np.arange(self.window_len) / self.fs
        freq_target = 8.0  # 8 Hz
        amplitude = 2.0
        sine_win = amplitude * np.sin(2 * np.pi * freq_target * t)
        sine_batch = np.tile(sine_win, (2, 1))

        feats = extract_single_channel_features(sine_batch, fs=self.fs)
        # Check RMS = A / sqrt(2) = 2.0 / 1.414 = 1.414
        self.assertAlmostEqual(feats[0, 2], amplitude / np.sqrt(2), places=1)
        # Check Peak = 2.0
        self.assertAlmostEqual(feats[0, 6], amplitude, places=1)
        # Check Dominant frequency = 8 Hz
        self.assertAlmostEqual(feats[0, 12], freq_target, places=0)

    def test_multichannel_feature_extraction(self):
        """Verify multichannel extraction shapes and feature naming."""
        windows_3d = np.random.randn(5, 16, self.window_len)
        ch_names = [f"AG{i:02d}-z" for i in range(1, 17)]
        feat_matrix, names = extract_multichannel_features(windows_3d, channel_names=ch_names, fs=self.fs)

        self.assertEqual(feat_matrix.shape, (5, 16 * 18))
        self.assertEqual(len(names), 16 * 18)
        self.assertEqual(names[0], "AG01-z_mean")
        self.assertEqual(names[17], "AG01-z_spectral_entropy")
        self.assertFalse(np.isnan(feat_matrix).any())


class TestDataLoaderAndPartitions(unittest.TestCase):
    """Tests for run-level partitioning, protocol isolation, and leakage prevention."""

    def setUp(self):
        self.df_meta = load_dataset_metadata(METADATA_PATH)

    def test_metadata_integrity(self):
        """Verify that metadata loads all 50 runs with required columns and labels."""
        self.assertEqual(len(self.df_meta), 50)
        required_cols = [
            "test_id", "damage_state", "binary_label",
            "three_class_label", "nine_class_label", "train_passing"
        ]
        for col in required_cols:
            self.assertIn(col, self.df_meta.columns)
        self.assertEqual(self.df_meta["binary_label"].sum(), 40)  # 40 damaged, 10 healthy

    def test_protocol_a_folds_isolation(self):
        """Verify 5-Fold Stratified Group CV partitions and zero leakage."""
        folds = get_protocol_a_folds(self.df_meta, n_splits=5, seed=42)
        self.assertEqual(len(folds), 5)

        all_test_runs = []
        for f in folds:
            train_runs = f["train_runs"]
            test_runs = f["test_runs"]
            self.assertEqual(len(train_runs), 40)
            self.assertEqual(len(test_runs), 10)

            # Strict run-level disjointness assertion
            inter = set(train_runs).intersection(set(test_runs))
            self.assertEqual(len(inter), 0, f"Leakage detected in Fold {f['fold']}: {inter}")
            all_test_runs.extend(test_runs)

        # Every run tested exactly once
        self.assertEqual(len(all_test_runs), 50)
        self.assertEqual(set(all_test_runs), set(self.df_meta["test_id"]))

    def test_protocol_b_split(self):
        """Verify Protocol B independent 40-run train / 10-run test benchmark."""
        split_b = get_protocol_b_split(self.df_meta)
        train_runs = split_b["train_runs"]
        test_runs = split_b["test_runs"]

        self.assertEqual(len(train_runs), 40)
        self.assertEqual(len(test_runs), 10)
        self.assertTrue(set(train_runs).isdisjoint(set(test_runs)))

        # Verify class distribution in test set
        df_test = self.df_meta[self.df_meta["test_id"].isin(test_runs)]
        self.assertEqual((df_test["three_class_label"] == 0).sum(), 2)  # 2 Healthy
        self.assertEqual((df_test["three_class_label"] == 1).sum(), 4)  # 4 Local
        self.assertEqual((df_test["three_class_label"] == 2).sum(), 4)  # 4 Global

    def test_semi_supervised_budget_splits(self):
        """Verify run-level allocation for all label budgets."""
        split_b = get_protocol_b_split(self.df_meta)
        train_runs = split_b["train_runs"]

        for budget in ["minimal", "low", "25pct", "50pct", "100pct"]:
            budget_dict = get_semi_supervised_budget_split(
                train_runs, self.df_meta, budget_level=budget, seed=42
            )
            l_runs = budget_dict["labelled_runs"]
            u_runs = budget_dict["unlabelled_runs"]

            self.assertTrue(set(l_runs).isdisjoint(set(u_runs)))
            self.assertEqual(len(l_runs) + len(u_runs), 40)

            # Verify presence of all 3 categories in labelled pool (except if 0)
            df_l = self.df_meta[self.df_meta["test_id"].isin(l_runs)]
            self.assertGreaterEqual((df_l["three_class_label"] == 0).sum(), 1)
            self.assertGreaterEqual((df_l["three_class_label"] == 1).sum(), 1)
            self.assertGreaterEqual((df_l["three_class_label"] == 2).sum(), 1)

    def test_unsupervised_healthy_splits(self):
        """Verify healthy validation runs are taken strictly from healthy training partition."""
        split_b = get_protocol_b_split(self.df_meta)
        train_runs = split_b["train_runs"]

        unsup_dict = get_unsupervised_healthy_splits(train_runs, self.df_meta, n_val_runs=2, seed=42)
        h_train = unsup_dict["healthy_train_runs"]
        h_val = unsup_dict["healthy_val_runs"]

        self.assertEqual(len(h_val), 2)
        self.assertEqual(len(h_train), 6)
        self.assertTrue(set(h_val).isdisjoint(set(h_train)))

        # Assert all reserved runs are strictly healthy UDS
        for r in h_train + h_val:
            state = self.df_meta[self.df_meta["test_id"] == r]["damage_state"].values[0]
            self.assertEqual(state, "UDS")

    def test_operational_robustness_splits(self):
        """Verify isolation of matched quiet vs. train-passing cohorts."""
        rob_dict = get_operational_robustness_splits(self.df_meta)
        # 10 UDS runs: 5 quiet, 5 train-passing
        self.assertEqual(len(rob_dict["healthy_quiet_runs"]), 5)
        self.assertEqual(len(rob_dict["healthy_train_runs"]), 5)
        # 40 Damaged runs: 26 quiet, 14 train-passing
        self.assertEqual(len(rob_dict["damaged_quiet_runs"]), 26)
        self.assertEqual(len(rob_dict["damaged_train_runs"]), 14)

    def test_get_partition_data_and_leakage_assertion(self):
        """Verify that get_partition_data extracts scaled features and prevents leakage."""
        split_b = get_protocol_b_split(self.df_meta)
        try:
            part_data = get_partition_data(
                train_run_ids=split_b["train_runs"],
                test_run_ids=split_b["test_runs"],
                label_type="binary",
                scale_features=True
            )
        except FileNotFoundError as exc:
            self.skipTest(f"External feature cache not available: {exc}")

        X_train = part_data["X_train"]
        X_test = part_data["X_test"]
        y_train = part_data["y_train"]
        y_test = part_data["y_test"]

        self.assertEqual(X_train.shape[1], 288)
        self.assertEqual(X_test.shape[1], 288)
        self.assertEqual(len(y_train), X_train.shape[0])
        self.assertEqual(len(y_test), X_test.shape[0])

        # Assert no NaNs or Infs
        self.assertFalse(np.isnan(X_train).any())
        self.assertFalse(np.isnan(X_test).any())

        # Assert zero overlap between train and test run IDs
        train_unique_runs = set(part_data["train_runs"])
        test_unique_runs = set(part_data["test_runs"])
        self.assertTrue(train_unique_runs.isdisjoint(test_unique_runs))


class TestRealHBTARunPipeline(unittest.TestCase):
    """Integrative test running real HDF5 data through filtering, windowing, and feature extraction."""

    def test_process_real_run(self):
        """Load one real run, filter, trim, window, and extract 288 features."""
        if not os.path.exists(H5_PATH):
            self.skipTest(f"{H5_PATH} not found.")

        with h5py.File(H5_PATH, "r") as f:
            test_id = "MVS_P1_UDS_SM_Z_01"
            res = load_and_preprocess_run(
                h5_file=f,
                test_id=test_id,
                selected_channels=DEFAULT_16_CHANNELS,
                fs=100.0,
                filter_signal=True,
                trim_sec=1.0,
                window_len=500,
                stride=500  # non-overlapping
            )

        windows = res["windows"]
        self.assertEqual(windows.ndim, 3)
        self.assertEqual(windows.shape[1], 16)  # 16 channels
        self.assertEqual(windows.shape[2], 500)  # 500 samples
        self.assertGreater(windows.shape[0], 100)  # ~123 windows

        feats, fnames = extract_multichannel_features(windows, channel_names=res["channel_names"], fs=100.0)
        self.assertEqual(feats.shape, (windows.shape[0], 16 * 18))
        self.assertFalse(np.isnan(feats).any(), "Found NaN in features from real HBTA run")
        self.assertFalse(np.isinf(feats).any(), "Found Inf in features from real HBTA run")


if __name__ == "__main__":
    unittest.main()
