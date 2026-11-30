#!/usr/bin/env python3
"""
data_loader.py
--------------
Dataset management, partition builders, and feature caching for the Hell Bridge Test Arena benchmark.

Guarantees:
1. Strict run-level partitioning: all windows from a physical test run remain strictly in the same partition.
2. Protocol A: 5-Fold Stratified Group Cross-Validation (StratifiedGroupKFold on test_id).
3. Protocol B: Dedicated 40-run training / 10-run held-out benchmark partition.
4. Semi-Supervised Run-Level Budget Allocator: assigns entire runs to labelled (L) vs. unlabelled (U) pools across random seeds.
5. Unsupervised Anomaly Splitter: reserves healthy validation runs strictly from the training partition for threshold tuning.
6. Operational Confounder Partitions: isolates train-passing vs. quiet runs for matched robustness audits.
"""

from typing import Dict, List, Optional, Tuple, Union
import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import h5py

try:
    from .signal_preprocessing import (
        DEFAULT_16_CHANNELS,
        load_and_preprocess_run
    )
    from .feature_extraction import extract_multichannel_features
except ImportError:
    from signal_preprocessing import (
        DEFAULT_16_CHANNELS,
        load_and_preprocess_run
    )
    from feature_extraction import extract_multichannel_features

# Protocol B Fixed Held-Out Test Set (10 runs = 20%)
PROTOCOL_B_TEST_RUNS = [
    "MVS_P1_UDS_SM_Z_01",  # UDS: P1, Sweep-Z, Quiet
    "MVS_P2_UDS_NM_Z_02",  # UDS: P2, Noise-Z, Train Passing
    "MVS_P1_DS1_SM_Y_01",  # Local DS1: P1, Sweep-Y, Quiet
    "MVS_P2_DS2_SM_Z_01",  # Local DS2: P2, Sweep-Z, Train Passing
    "MVS_P1_DS3_SM_Z_01",  # Local DS3: P1, Sweep-Z, Train Passing
    "MVS_P2_DS4_SM_Y_01",  # Local DS4: P2, Sweep-Y, Train Passing
    "MVS_P1_DS5_SM_Y_01",  # Global DS5: P1, Sweep-Y, Quiet
    "MVS_P2_DS6_NM_Z_01",  # Global DS6: P2, Noise-Z, Quiet
    "MVS_P1_DS7_SM_Z_01",  # Global DS7: P1, Sweep-Z, Train Passing
    "MVS_P2_DS8_SM_Z_01",  # Global DS8: P2, Sweep-Z, Quiet
]


# Standalone Guide_Submission root and default data/metadata paths
GUIDE_SUBMISSION_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")
)
DEFAULT_METADATA_PATH = os.path.join(
    GUIDE_SUBMISSION_ROOT, "05_Experimental_Results", "Evaluation_Metrics", "dataset_records_metadata.csv"
)
DEFAULT_CACHE_DIR = os.environ.get(
    "HBTA_CACHE_DIR", os.path.join(GUIDE_SUBMISSION_ROOT, "data", "processed")
)
DEFAULT_H5_PATH = os.environ.get(
    "HBTA_DATA_PATH", os.path.join(GUIDE_SUBMISSION_ROOT, "data", "data_100Hz.h5")
)


def load_dataset_metadata(
    csv_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Loads dataset metadata and adds standardized categorical and integer class labels.

    Labels added:
        - binary_label: 0 for UDS, 1 for DS1-DS8
        - three_class_label: 0 for UDS, 1 for Local (DS1-DS4), 2 for Global (DS5-DS8)
        - three_class_name: 'Healthy', 'Local Damage', 'Global Damage'
        - nine_class_label: 0 for UDS, 1 to 8 for DS1 to DS8
    """
    if csv_path is None:
        csv_path = DEFAULT_METADATA_PATH
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Metadata file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    df["binary_label"] = (df["damage_state"] != "UDS").astype(int)

    def map_three_class(ds: str) -> int:
        if ds == "UDS":
            return 0
        elif ds in ["DS1", "DS2", "DS3", "DS4"]:
            return 1
        elif ds in ["DS5", "DS6", "DS7", "DS8"]:
            return 2
        return -1

    def map_three_class_name(ds: str) -> str:
        if ds == "UDS":
            return "Healthy"
        elif ds in ["DS1", "DS2", "DS3", "DS4"]:
            return "Local Damage"
        elif ds in ["DS5", "DS6", "DS7", "DS8"]:
            return "Global Damage"
        return "Unknown"

    def map_nine_class(ds: str) -> int:
        if ds == "UDS":
            return 0
        return int(ds.replace("DS", ""))

    df["three_class_label"] = df["damage_state"].apply(map_three_class)
    df["three_class_name"] = df["damage_state"].apply(map_three_class_name)
    df["nine_class_label"] = df["damage_state"].apply(map_nine_class)

    return df


def get_protocol_a_folds(
    df_meta: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42
) -> List[Dict[str, Union[int, List[str]]]]:
    """
    Constructs 5-Fold Stratified Group Cross-Validation partitions across all 50 physical runs.

    Parameters:
        df_meta: Metadata DataFrame containing test_id and three_class_label.
        n_splits: Number of folds (default: 5).
        seed: Random seed for shuffle stability (default: 42).

    Returns:
        List of 5 dictionaries, each containing:
            - 'fold': Fold index (1 to 5)
            - 'train_runs': List of test_id strings in training partition (40 runs)
            - 'test_runs': List of test_id strings in test partition (10 runs)
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []

    X_dummy = np.zeros(len(df_meta))
    y = df_meta["three_class_label"].values
    groups = df_meta["test_id"].values

    for fold_idx, (train_idx, test_idx) in enumerate(sgkf.split(X_dummy, y, groups=groups)):
        train_runs = df_meta.iloc[train_idx]["test_id"].tolist()
        test_runs = df_meta.iloc[test_idx]["test_id"].tolist()

        # Strict leakage assertion: disjoint sets
        intersection = set(train_runs).intersection(set(test_runs))
        assert len(intersection) == 0, f"Data leakage detected in Fold {fold_idx+1}: {intersection}"

        folds.append({
            "fold": fold_idx + 1,
            "train_runs": train_runs,
            "test_runs": test_runs
        })

    return folds


def get_protocol_b_split(df_meta: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Returns the fixed, independent 40-run training / 10-run held-out benchmark partition.

    Returns:
        Dictionary with:
            - 'train_runs': 40 test_id strings
            - 'test_runs': 10 test_id strings
    """
    all_runs = set(df_meta["test_id"].tolist())
    test_runs = set(PROTOCOL_B_TEST_RUNS)

    # Validate that all defined test runs exist in metadata
    missing = test_runs - all_runs
    if missing:
        raise ValueError(f"Defined Protocol B test runs not found in metadata: {missing}")

    train_runs = list(all_runs - test_runs)
    test_runs = list(test_runs)

    assert len(train_runs) == 40, f"Expected 40 training runs, got {len(train_runs)}"
    assert len(test_runs) == 10, f"Expected 10 test runs, got {len(test_runs)}"
    assert set(train_runs).isdisjoint(set(test_runs)), "Overlap detected between Protocol B train and test!"

    return {
        "train_runs": sorted(train_runs),
        "test_runs": sorted(test_runs)
    }


def get_semi_supervised_budget_split(
    train_runs: List[str],
    df_meta: pd.DataFrame,
    budget_level: str = "minimal",
    seed: int = 42
) -> Dict[str, List[str]]:
    """
    Allocates physical training runs into labelled (L) and unlabelled (U) pools based on budget.

    Budget levels:
        - 'minimal': 1 run per 3-class category = 3 runs (7.5%)
        - 'low': 2 runs per 3-class category = 6 runs (15%)
        - '25pct': 10 runs (2 UDS, 4 Local, 4 Global) = 25%
        - '50pct': 20 runs (4 UDS, 8 Local, 8 Global) = 50%
        - '100pct': All 40 training runs = 100%

    Parameters:
        train_runs: List of 40 test_ids in the training pool.
        df_meta: Metadata DataFrame.
        budget_level: Budget specification string.
        seed: Random seed for reproducible run sampling.

    Returns:
        Dictionary with 'labelled_runs' and 'unlabelled_runs'.
    """
    rng = np.random.RandomState(seed)
    df_train = df_meta[df_meta["test_id"].isin(train_runs)].copy()

    uds_runs = df_train[df_train["three_class_label"] == 0]["test_id"].tolist()
    local_runs = df_train[df_train["three_class_label"] == 1]["test_id"].tolist()
    global_runs = df_train[df_train["three_class_label"] == 2]["test_id"].tolist()

    # Shuffle each category with the seed
    rng.shuffle(uds_runs)
    rng.shuffle(local_runs)
    rng.shuffle(global_runs)

    if budget_level == "minimal":
        # 1 run per category (3 runs total = 7.5%)
        n_uds, n_local, n_global = 1, 1, 1
    elif budget_level == "low":
        # 2 runs per category (6 runs total = 15%)
        n_uds, n_local, n_global = 2, 2, 2
    elif budget_level == "25pct":
        # 10 runs total (25%)
        n_uds, n_local, n_global = 2, 4, 4
    elif budget_level == "50pct":
        # 20 runs total (50%)
        n_uds, n_local, n_global = 4, 8, 8
    elif budget_level == "100pct":
        # All 40 runs (100%)
        n_uds, n_local, n_global = len(uds_runs), len(local_runs), len(global_runs)
    else:
        raise ValueError(f"Unknown budget level: '{budget_level}'. Choose from: 'minimal', 'low', '25pct', '50pct', '100pct'")

    labelled_runs = uds_runs[:n_uds] + local_runs[:n_local] + global_runs[:n_global]
    unlabelled_runs = [r for r in train_runs if r not in labelled_runs]

    assert len(labelled_runs) + len(unlabelled_runs) == len(train_runs)
    assert set(labelled_runs).isdisjoint(set(unlabelled_runs))

    return {
        "budget_level": budget_level,
        "seed": seed,
        "n_labelled_runs": len(labelled_runs),
        "n_unlabelled_runs": len(unlabelled_runs),
        "labelled_runs": sorted(labelled_runs),
        "unlabelled_runs": sorted(unlabelled_runs)
    }


def get_unsupervised_healthy_splits(
    train_runs: List[str],
    df_meta: pd.DataFrame,
    n_val_runs: int = 2,
    seed: int = 42
) -> Dict[str, List[str]]:
    """
    Reserves healthy (UDS) validation runs strictly from the training partition for anomaly threshold selection.

    Parameters:
        train_runs: List of test_ids in the training pool.
        df_meta: Metadata DataFrame.
        n_val_runs: Number of healthy validation runs to reserve (default: 2).
        seed: Random seed.

    Returns:
        Dictionary with:
            - 'healthy_train_runs': Healthy runs used for training the anomaly detector
            - 'healthy_val_runs': Healthy runs used strictly for threshold tuning
    """
    df_train = df_meta[df_meta["test_id"].isin(train_runs)]
    healthy_runs = df_train[df_train["damage_state"] == "UDS"]["test_id"].tolist()

    if len(healthy_runs) < n_val_runs + 1:
        raise ValueError(f"Not enough healthy training runs ({len(healthy_runs)}) to reserve {n_val_runs} for validation.")

    rng = np.random.RandomState(seed)
    shuffled = healthy_runs.copy()
    rng.shuffle(shuffled)

    val_runs = sorted(shuffled[:n_val_runs])
    train_healthy = sorted(shuffled[n_val_runs:])

    assert set(val_runs).isdisjoint(set(train_healthy))
    return {
        "healthy_train_runs": train_healthy,
        "healthy_val_runs": val_runs
    }


def get_operational_robustness_splits(
    df_meta: pd.DataFrame,
    test_runs: Optional[List[str]] = None
) -> Dict[str, List[str]]:
    """
    Isolates matched quiet and train-passing test runs for operational robustness audits (Objective D).

    Parameters:
        df_meta: Metadata DataFrame.
        test_runs: Optional list of test_ids to restrict to. If None, uses all runs in df_meta.

    Returns:
        Dictionary containing matched cohorts:
            - 'healthy_quiet_runs'
            - 'healthy_train_runs'
            - 'damaged_quiet_runs'
            - 'damaged_train_runs'
    """
    df = df_meta if test_runs is None else df_meta[df_meta["test_id"].isin(test_runs)]

    healthy_quiet = df[(df["damage_state"] == "UDS") & (df["train_passing"] == "No")]["test_id"].tolist()
    healthy_train = df[(df["damage_state"] == "UDS") & (df["train_passing"] == "Yes")]["test_id"].tolist()

    damaged_quiet = df[(df["damage_state"] != "UDS") & (df["train_passing"] == "No")]["test_id"].tolist()
    damaged_train = df[(df["damage_state"] != "UDS") & (df["train_passing"] == "Yes")]["test_id"].tolist()

    return {
        "healthy_quiet_runs": sorted(healthy_quiet),
        "healthy_train_runs": sorted(healthy_train),
        "damaged_quiet_runs": sorted(damaged_quiet),
        "damaged_train_runs": sorted(damaged_train)
    }


def load_cached_dataset(
    cache_dir: Optional[str] = None,
    stride_mode: str = "train"
) -> Dict[str, np.ndarray]:
    """
    Loads precomputed feature and window arrays from NPZ cache.

    Parameters:
        cache_dir: Directory containing cache files (defaults to HBTA_CACHE_DIR or Guide_Submission/data/processed).
        stride_mode: 'train' (50% overlap, ~13.6k windows) or 'test' (0% non-overlapping, ~6.8k windows).

    Returns:
        Dictionary with features, windows, run_ids, damage_states, labels, metadata.
    """
    if cache_dir is None:
        cache_dir = DEFAULT_CACHE_DIR
    filename = (
        "hbta_16ch_features_train_stride.npz"
        if stride_mode == "train"
        else "hbta_16ch_features_test_stride.npz"
    )
    filepath = os.path.join(cache_dir, filename)
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Cache file not found at {filepath}. Run HBTAFeatureCache.process_and_cache_all_runs() first."
        )

    with np.load(filepath, allow_pickle=True) as data:
        return {k: data[k] for k in data.files}


def get_partition_data(
    train_run_ids: List[str],
    test_run_ids: List[str],
    cache_dir: Optional[str] = None,
    label_type: str = "binary",
    scale_features: bool = True
) -> Dict[str, Union[np.ndarray, object, List[str]]]:
    """
    Constructs leakage-proof training and test feature matrices.

    Features for training runs are taken from the training-stride cache (50% overlap).
    Features for test runs are taken from the test-stride cache (0% non-overlapping).
    The StandardScaler is fitted strictly on the training partition features.

    Parameters:
        train_run_ids: List of run strings in the training set.
        test_run_ids: List of run strings in the test set.
        cache_dir: Path to NPZ cache directory.
        label_type: 'binary', 'three_class', or 'nine_class'.
        scale_features: Whether to fit and apply StandardScaler.

    Returns:
        Dictionary containing:
            - 'X_train': (n_train, 288) array (scaled if scale_features=True)
            - 'y_train': (n_train,) integer labels
            - 'train_runs': (n_train,) run IDs per window
            - 'X_test': (n_test, 288) array (scaled using training scaler)
            - 'y_test': (n_test,) integer labels
            - 'test_runs': (n_test,) run IDs per window
            - 'scaler': Fitted StandardScaler (or None)
            - 'feature_names': List of 288 feature name strings
    """
    # Strict leakage check
    inter = set(train_run_ids).intersection(set(test_run_ids))
    assert len(inter) == 0, f"Critical error: Run-level leakage detected between train and test: {inter}"

    train_cache = load_cached_dataset(cache_dir=cache_dir, stride_mode="train")
    test_cache = load_cached_dataset(cache_dir=cache_dir, stride_mode="test")

    train_mask = np.isin(train_cache["run_ids"], train_run_ids)
    test_mask = np.isin(test_cache["run_ids"], test_run_ids)

    X_train = train_cache["features"][train_mask]
    X_test = test_cache["features"][test_mask]

    label_key = f"{label_type}_labels"
    if label_key not in train_cache:
        raise ValueError(f"Invalid label_type '{label_type}'. Available: 'binary', 'three_class', 'nine_class'.")

    y_train = train_cache[label_key][train_mask]
    y_test = test_cache[label_key][test_mask]

    train_runs_arr = train_cache["run_ids"][train_mask]
    test_runs_arr = test_cache["run_ids"][test_mask]

    scaler = None
    if scale_features:
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "train_runs": train_runs_arr,
        "X_test": X_test,
        "y_test": y_test,
        "test_runs": test_runs_arr,
        "scaler": scaler,
        "feature_names": train_cache["feature_names"].tolist()
    }


class HBTAFeatureCache:
    """
    Manages end-to-end preprocessing, feature extraction, and disk caching for all 50 HBTA runs.
    """

    def __init__(
        self,
        h5_path: Optional[str] = None,
        cache_dir: Optional[str] = None,
        selected_channels: Optional[List[Tuple[str, str]]] = None,
        fs: float = 100.0,
        trim_sec: float = 1.0,
        window_len: int = 500
    ):
        self.h5_path = h5_path if h5_path is not None else DEFAULT_H5_PATH
        self.cache_dir = cache_dir if cache_dir is not None else DEFAULT_CACHE_DIR
        self.selected_channels = selected_channels if selected_channels is not None else DEFAULT_16_CHANNELS
        self.fs = fs
        self.trim_sec = trim_sec
        self.window_len = window_len
        os.makedirs(self.cache_dir, exist_ok=True)

    def process_and_cache_all_runs(
        self,
        stride_train: int = 250,
        stride_test: int = 500,
        force_recompute: bool = False
    ) -> Dict[str, str]:
        """
        Preprocesses and extracts 18 features per channel for all 50 runs, caching results in NPZ files.

        Saves two caches:
            1. 'hbta_16ch_features_train_stride.npz': Training stride (50% overlap, 2.5s)
            2. 'hbta_16ch_features_test_stride.npz': Test stride (0% overlap, 5.0s non-overlapping)
        """
        cache_train_path = os.path.join(self.cache_dir, "hbta_16ch_features_train_stride.npz")
        cache_test_path = os.path.join(self.cache_dir, "hbta_16ch_features_test_stride.npz")

        if (not force_recompute and
            os.path.exists(cache_train_path) and
            os.path.exists(cache_test_path)):
            print(f"Caches already exist at {self.cache_dir}. Skipping recomputation.")
            return {"train_cache": cache_train_path, "test_cache": cache_test_path}

        print(f"Processing and caching 16-channel features for all 50 runs from {self.h5_path}...")

        with h5py.File(self.h5_path, "r") as f:
            all_test_ids = sorted(list(f.keys()))

            # Dictionaries to collect data
            train_data = self._process_runs(f, all_test_ids, stride=stride_train, desc="Train Stride (50% overlap)")
            test_data = self._process_runs(f, all_test_ids, stride=stride_test, desc="Test Stride (0% non-overlapping)")

        # Save to disk
        print(f"Saving training stride cache to {cache_train_path}...")
        np.savez_compressed(cache_train_path, **train_data)

        print(f"Saving test stride cache to {cache_test_path}...")
        np.savez_compressed(cache_test_path, **test_data)

        print("All caches written successfully.")
        return {"train_cache": cache_train_path, "test_cache": cache_test_path}

    def _process_runs(
        self,
        h5_file: h5py.File,
        test_ids: List[str],
        stride: int,
        desc: str = ""
    ) -> Dict[str, np.ndarray]:
        """Processes a list of runs and returns arrays for NPZ serialization."""
        all_features = []
        all_windows = []
        run_ids = []
        damage_states = []
        binary_labels = []
        three_class_labels = []
        nine_class_labels = []
        train_passing_flags = []
        mvs_positions = []
        mvs_modes = []
        feature_names = None

        for idx, tid in enumerate(test_ids):
            run_dict = load_and_preprocess_run(
                h5_file=h5_file,
                test_id=tid,
                selected_channels=self.selected_channels,
                fs=self.fs,
                filter_signal=True,
                trim_sec=self.trim_sec,
                window_len=self.window_len,
                stride=stride
            )

            wins = run_dict["windows"]  # (n_win, 16, 500)
            ch_names = run_dict["channel_names"]

            feats, fnames = extract_multichannel_features(wins, channel_names=ch_names, fs=self.fs)
            if feature_names is None:
                feature_names = fnames

            n_w = len(wins)
            all_features.append(feats)
            all_windows.append(wins)
            run_ids.extend([tid] * n_w)
            damage_states.extend([run_dict["damage_state"]] * n_w)
            binary_labels.extend([run_dict["binary_label"]] * n_w)
            three_class_labels.extend([run_dict["three_class_label"]] * n_w)
            nine_class_labels.extend([run_dict["nine_class_label"]] * n_w)
            train_passing_flags.extend([run_dict["train_passing"]] * n_w)
            mvs_positions.extend([run_dict["mvs_position"]] * n_w)
            mvs_modes.extend([run_dict["mvs_mode"]] * n_w)

        return {
            "features": np.vstack(all_features),
            "windows": np.vstack(all_windows),
            "run_ids": np.array(run_ids, dtype=object),
            "damage_states": np.array(damage_states, dtype=object),
            "binary_labels": np.array(binary_labels, dtype=np.int32),
            "three_class_labels": np.array(three_class_labels, dtype=np.int32),
            "nine_class_labels": np.array(nine_class_labels, dtype=np.int32),
            "train_passing": np.array(train_passing_flags, dtype=object),
            "mvs_positions": np.array(mvs_positions, dtype=object),
            "mvs_modes": np.array(mvs_modes, dtype=object),
            "feature_names": np.array(feature_names, dtype=object)
        }
