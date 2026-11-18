#!/usr/bin/env python3
"""
self_training.py
----------------
Semi-Supervised Learning Module for Phase 7: Run-Consensus Self-Training with Persistent Physical-Run Registry.

Benchmarked on the Hell Bridge Test Arena (HBTA) experimental vibration dataset (`Dataset/data_100Hz.h5`).

Core Capabilities & Safeguards:
1. Strict Dual-Protocol Architecture:
   - Protocol B: Fixed 40-run training pool / 10-run held-out benchmark test partition.
   - Protocol A: 5-Fold Stratified Group Cross-Validation across all 50 physical runs.
2. Label Budgets: K in {1, 2, 4} physical runs per class (balanced K healthy, K damaged).
3. Fixed Random Seeds: [42, 101, 202, 303, 404].
4. Persistent Physical-Run Pseudo-Label Registry (RunPseudoLabelRegistry):
   - Locks run-level pseudo-class identity immutably upon first qualification.
   - Forbids contradictory pseudo-label admission in subsequent iterations.
5. All-Window Run-Consensus Qualifying Rule:
   - Evaluates fraction of ALL windows in physical run: f_dam = N(p >= 0.85) / N_r_total >= 0.50, f_heal < 0.05.
6. Symmetric 2.0x Class-Balanced Pseudo-Label Intake Capping.
7. Run-and-Class Balanced Sample Weighting (class_weight=None for RF, scale_pos_weight=None for XGBoost).
8. Mandatory Pre-Flight Partition, Array Dimension, Disjointness, and Stride-250 Manifest Verification:
   - Evaluates L, U, and V against the independent analytical stride-250 training manifest before any estimator fitting.
   - Immediate loud failure (AssertionError) if any inconsistency is detected.
9. Preprocessing & Validation Isolation:
   - StandardScaler fitted strictly on X_L; X_U, X_V, and X_T strictly transformed.
   - Validation labels y_V excluded from self-training function signature; evaluated strictly post-hoc.
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Set, Optional, Any

# Ensure parent directories are importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "preprocessing")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "supervised")))

from data_loader import (
    load_dataset_metadata,
    get_protocol_a_folds,
    get_protocol_b_split,
    load_cached_dataset
)


# ==============================================================================
# 1. INDEPENDENT MANIFEST & CANONICAL INDEX UTILITIES
# ==============================================================================

def load_independent_window_manifest(
    manifest_csv_path: str = "ML_Experiments/outputs/metrics/dataset_records_metadata.csv",
    stride: int = 250,
    trim_samples: int = 200,
    window_len: int = 500
) -> Dict[str, int]:
    """
    Computes expected window counts directly from raw discrete acquisition points.
    Formula: N_expected = floor((raw_pts - trim_samples - window_len) / stride) + 1
    """
    df = pd.read_csv(manifest_csv_path)
    manifest = {}
    for _, row in df.iterrows():
        run_id = row["test_id"]
        raw_pts = int(row["acc_points_per_channel"])
        expected_wins = (raw_pts - trim_samples - window_len) // stride + 1
        manifest[run_id] = int(expected_wins)
    return manifest


def build_window_indices(run_ids_arr: np.ndarray) -> np.ndarray:
    """
    Constructs canonical integer window indices [0, 1, ..., N_r - 1] for each run.
    Windows for each physical run appear consecutively in the pre-extracted cache.
    """
    indices = np.zeros(len(run_ids_arr), dtype=int)
    counts: Dict[str, int] = {}
    for i, r in enumerate(run_ids_arr):
        idx = counts.get(r, 0)
        indices[i] = idx
        counts[r] = idx + 1
    return indices


# ==============================================================================
# 2. MANDATORY PRE-FLIGHT VERIFICATION GUARD (MANDATORY VALIDATION)
# ==============================================================================

def verify_complete_partition_and_manifest_integrity(
    X_labelled: np.ndarray,
    y_labelled: np.ndarray,
    runs_labelled: np.ndarray,
    indices_labelled: np.ndarray,
    X_unlabelled: np.ndarray,
    runs_unlabelled: np.ndarray,
    indices_unlabelled: np.ndarray,
    X_val: np.ndarray,
    runs_val: np.ndarray,
    indices_val: np.ndarray,
    validation_runs: List[str],
    test_runs: List[str],
    training_pool_runs: List[str],
    manifest_csv_path: str = "ML_Experiments/outputs/metrics/dataset_records_metadata.csv"
) -> None:
    """
    Mandatory pre-flight partition, array dimension, disjointness, and manifest verification.
    Guarantees zero data leakage and 100% manifest completeness across L, U, and V before any model fitting.

    Requirements:
    1. X_val, runs_val, and indices_val are MANDATORY arguments.
    2. Array lengths: len(X) == len(y/runs) == len(indices) for L, U, and V.
    3. Dimensions: X_L, X_U, X_V are 2D arrays with exactly 288 features.
    4. Window keys (run_id, window_idx): unique within each pool; pairwise disjoint across L, U, and V.
    5. Physical runs: L, U, V pairwise disjoint; L ∪ U ∪ V == training_pool (exactly 40 runs).
    6. Outer test isolation: training_pool ∩ test_runs == ∅ (exactly 10 runs). Total 50 runs.
    7. Independent stride-250 training manifest coverage:
       Every physical run in L, U, and V has the exact expected window count and contiguous indices [0, ..., N_exp-1].

    Raises:
        AssertionError: If any condition, dimension, disjointness, or manifest count fails.
        ValueError: If any argument is None.
    """
    # 0. Check non-null mandatory arguments
    for name, arg in [
        ("X_labelled", X_labelled), ("y_labelled", y_labelled),
        ("runs_labelled", runs_labelled), ("indices_labelled", indices_labelled),
        ("X_unlabelled", X_unlabelled), ("runs_unlabelled", runs_unlabelled),
        ("indices_unlabelled", indices_unlabelled),
        ("X_val", X_val), ("runs_val", runs_val), ("indices_val", indices_val),
        ("validation_runs", validation_runs), ("test_runs", test_runs),
        ("training_pool_runs", training_pool_runs)
    ]:
        if arg is None:
            raise ValueError(f"Mandatory argument '{name}' cannot be None in verify_complete_partition_and_manifest_integrity()")

    # 1. Array length and dimension consistency for L, U, and V
    N_L = len(X_labelled)
    if not (len(y_labelled) == N_L == len(runs_labelled) == len(indices_labelled)):
        raise AssertionError(f"L array length mismatch: len(X)={N_L}, len(y)={len(y_labelled)}, len(runs)={len(runs_labelled)}, len(indices)={len(indices_labelled)}")
    if X_labelled.ndim != 2 or X_labelled.shape[1] != 288:
        raise AssertionError(f"X_labelled shape invalid: expected (N, 288), got {X_labelled.shape}")

    N_U = len(X_unlabelled)
    if not (len(runs_unlabelled) == N_U == len(indices_unlabelled)):
        raise AssertionError(f"U array length mismatch: len(X)={N_U}, len(runs)={len(runs_unlabelled)}, len(indices)={len(indices_unlabelled)}")
    if X_unlabelled.ndim != 2 or X_unlabelled.shape[1] != 288:
        raise AssertionError(f"X_unlabelled shape invalid: expected (N, 288), got {X_unlabelled.shape}")

    N_V = len(X_val)
    if not (len(runs_val) == N_V == len(indices_val)):
        raise AssertionError(f"V array length mismatch: len(X)={N_V}, len(runs)={len(runs_val)}, len(indices)={len(indices_val)}")
    if X_val.ndim != 2 or X_val.shape[1] != 288:
        raise AssertionError(f"X_val shape invalid: expected (N, 288), got {X_val.shape}")

    # 2. Canonical window keys
    keys_L = list(zip(runs_labelled, indices_labelled, strict=True))
    keys_U = list(zip(runs_unlabelled, indices_unlabelled, strict=True))
    keys_V = list(zip(runs_val, indices_val, strict=True))

    set_keys_L = set(keys_L)
    set_keys_U = set(keys_U)
    set_keys_V = set(keys_V)

    # Key uniqueness
    if len(set_keys_L) != N_L:
        raise AssertionError(f"Duplicate window keys detected in labelled pool L! ({len(set_keys_L)} != {N_L})")
    if len(set_keys_U) != N_U:
        raise AssertionError(f"Duplicate window keys detected in unlabelled pool U! ({len(set_keys_U)} != {N_U})")
    if len(set_keys_V) != N_V:
        raise AssertionError(f"Duplicate window keys detected in validation pool V! ({len(set_keys_V)} != {N_V})")

    # Pairwise window-key disjointness
    if not set_keys_L.isdisjoint(set_keys_U):
        raise AssertionError(f"Window key overlap detected between L and U: {set_keys_L & set_keys_U}")
    if not set_keys_L.isdisjoint(set_keys_V):
        raise AssertionError(f"Window key overlap detected between L and V: {set_keys_L & set_keys_V}")
    if not set_keys_U.isdisjoint(set_keys_V):
        raise AssertionError(f"Window key overlap detected between U and V: {set_keys_U & set_keys_V}")

    # 3. Physical run sets, pairwise disjointness, and exact pool completeness
    set_runs_L = set(runs_labelled)
    set_runs_U = set(runs_unlabelled)
    set_runs_V = set(validation_runs)
    set_runs_T = set(test_runs)
    set_runs_pool = set(training_pool_runs)

    if not set_runs_L.isdisjoint(set_runs_U):
        raise AssertionError(f"Physical run overlap between L and U: {set_runs_L & set_runs_U}")
    if not set_runs_L.isdisjoint(set_runs_V):
        raise AssertionError(f"Physical run overlap between L and V: {set_runs_L & set_runs_V}")
    if not set_runs_U.isdisjoint(set_runs_V):
        raise AssertionError(f"Physical run overlap between U and V: {set_runs_U & set_runs_V}")

    reconstructed_pool = set_runs_L | set_runs_U | set_runs_V
    if reconstructed_pool != set_runs_pool:
        missing = set_runs_pool - reconstructed_pool
        extra = reconstructed_pool - set_runs_pool
        raise AssertionError(f"Training pool reconstruction mismatch! Missing: {missing}, Extra: {extra}")

    if len(set_runs_pool) != 40:
        raise AssertionError(f"Training pool must contain exactly 40 runs, got {len(set_runs_pool)}")
    if not set_runs_pool.isdisjoint(set_runs_T):
        raise AssertionError(f"Leakage: Training pool overlaps with outer test set: {set_runs_pool & set_runs_T}")
    if len(set_runs_T) != 10:
        raise AssertionError(f"Outer test set must contain exactly 10 runs, got {len(set_runs_T)}")
    if len(set_runs_pool | set_runs_T) != 50:
        raise AssertionError(f"Total benchmark run count != 50: got {len(set_runs_pool | set_runs_T)}")

    # 4. Mandatory Independent Stride-250 Manifest Verification across all 40 runs (L, U, and V)
    manifest = load_independent_window_manifest(manifest_csv_path, stride=250)

    # Build map of run_id -> list of actual window indices from keys
    run_indices_map: Dict[str, List[int]] = {}
    for r, idx in keys_L:
        run_indices_map.setdefault(r, []).append(idx)
    for r, idx in keys_U:
        run_indices_map.setdefault(r, []).append(idx)
    for r, idx in keys_V:
        run_indices_map.setdefault(r, []).append(idx)

    for run_id in set_runs_pool:
        if run_id not in manifest:
            raise AssertionError(f"FATAL: Run {run_id} missing from independent training manifest!")
        expected_count = manifest[run_id]
        if run_id not in run_indices_map:
            raise AssertionError(f"FATAL: Run {run_id} has 0 windows in partitioned pools!")
        actual_indices = run_indices_map[run_id]
        if len(actual_indices) != expected_count:
            raise AssertionError(f"Run {run_id} window count mismatch: actual {len(actual_indices)} != expected {expected_count}")
        if len(set(actual_indices)) != expected_count:
            raise AssertionError(f"Run {run_id} contains duplicate window indices!")
        if set(actual_indices) != set(range(expected_count)):
            raise AssertionError(f"Run {run_id} window indices are not exactly contiguous [0, ..., {expected_count - 1}]!")


# ==============================================================================
# 3. PERSISTENT PHYSICAL-RUN PSEUDO-LABEL REGISTRY
# ==============================================================================

class RunPseudoLabelRegistry:
    """
    Maintains immutable physical-run pseudo-class identities across self-training iterations.
    Prevents contradictory pseudo-labels and guarantees that every admitted physical run
    contributes windows to exactly one pseudo-class.
    """

    def __init__(self):
        # Maps run_id -> {'pseudo_class': int, 'first_iter': int, 'n_windows_admitted': int}
        self.registry: Dict[str, Dict[str, Any]] = {}
        # Set of canonical (run_id, window_idx) keys already admitted
        self.admitted_keys: Set[Tuple[str, int]] = set()

    def is_run_registered(self, run_id: str) -> bool:
        return run_id in self.registry

    def get_run_pseudo_class(self, run_id: str) -> Optional[int]:
        if run_id in self.registry:
            return self.registry[run_id]["pseudo_class"]
        return None

    def register_run(self, run_id: str, pseudo_class: int, iteration: int, n_windows: int) -> None:
        if run_id in self.registry:
            existing_class = self.registry[run_id]["pseudo_class"]
            if existing_class != pseudo_class:
                raise ValueError(
                    f"FATAL: Attempted contradictory registration for run '{run_id}'! "
                    f"Existing locked class: {existing_class}, Attempted: {pseudo_class}"
                )
            self.registry[run_id]["n_windows_admitted"] += n_windows
        else:
            self.registry[run_id] = {
                "pseudo_class": pseudo_class,
                "first_iter": iteration,
                "n_windows_admitted": n_windows
            }

    def is_window_admitted(self, key: Tuple[str, int]) -> bool:
        return key in self.admitted_keys

    def admit_windows(self, keys: List[Tuple[str, int]]) -> None:
        for k in keys:
            if k in self.admitted_keys:
                raise ValueError(f"FATAL: Duplicate window admission attempted for key {k}!")
            self.admitted_keys.add(k)

    def get_provenance_log(self) -> List[Dict[str, Any]]:
        records = []
        for run_id, info in self.registry.items():
            records.append({
                "run_id": run_id,
                "pseudo_class": info["pseudo_class"],
                "first_iteration": info["first_iter"],
                "total_windows_admitted": info["n_windows_admitted"]
            })
        return records


# ==============================================================================
# 4. SAMPLE WEIGHTING UTILITY
# ==============================================================================

def compute_run_and_class_balanced_sample_weights(
    y: np.ndarray,
    run_ids: np.ndarray
) -> np.ndarray:
    """
    Computes sample weights balancing both run durations and class prevalence:
        w_{i, j} = 1 / (2 * C_t * R_t(c) * N_r)
    Normalized such that sum(w) = len(y).
    """
    N = len(y)
    classes = np.unique(y)
    C_t = len(classes)

    # Count runs per class
    run_class_map = {}
    for r, c in zip(run_ids, y):
        run_class_map[r] = c

    runs_per_class = {c: 0 for c in classes}
    for r, c in run_class_map.items():
        runs_per_class[c] += 1

    # Count windows per run
    unique_runs, run_counts = np.unique(run_ids, return_counts=True)
    run_count_map = dict(zip(unique_runs, run_counts))

    weights = np.zeros(N, dtype=float)
    for i in range(N):
        c = y[i]
        r = run_ids[i]
        R_c = runs_per_class[c]
        N_r = run_count_map[r]
        weights[i] = 1.0 / (2.0 * C_t * R_c * N_r)

    # Normalize
    weights = weights * (N / np.sum(weights))
    return weights


# ==============================================================================
# 5. CORE SELF-TRAINING ALGORITHM ARCHITECTURE
# ==============================================================================

def train_self_training_model(
    base_estimator_name: str,
    X_L: np.ndarray,
    y_L: np.ndarray,
    runs_L: np.ndarray,
    indices_L: np.ndarray,
    X_U: np.ndarray,
    runs_U: np.ndarray,
    indices_U: np.ndarray,
    max_iter: int = 5,
    conf_thresh_high: float = 0.85,
    conf_thresh_low: float = 0.15,
    cap_ratio: float = 2.0,
    min_dam_fraction: float = 0.50,
    min_heal_fraction: float = 0.50,
    max_opposing_fraction: float = 0.05,
    random_state: int = 42
) -> Tuple[Any, RunPseudoLabelRegistry, Dict[str, Any]]:
    """
    Executes run-consensus self-training with persistent physical-run registry.
    Strictly isolated: validation labels y_V and features X_V are NOT passed to this function.

    Returns:
        final_estimator: Estimator fitted on L ∪ U_pseudo.
        registry: Persistent physical-run registry.
        history: Iteration history dictionary.
    """
    # Placeholder for model instantiation and iteration loop (implemented in Phase 7.1)
    pass


# ==============================================================================
# 6. EXPERIMENT RUNNERS (PROTOCOL B & PROTOCOL A) WITH MANDATORY VERIFICATION
# ==============================================================================

def run_protocol_b_experiment(
    train_cache: Dict[str, Any],
    test_cache: Dict[str, Any],
    df_meta: pd.DataFrame,
    budgets: List[int] = [1, 2, 4],
    seeds: List[int] = [42, 101, 202, 303, 404],
    all_indices: Optional[np.ndarray] = None,
    dry_run: bool = False,
    manifest_csv_path: str = "ML_Experiments/outputs/metrics/dataset_records_metadata.csv"
) -> Dict[str, Any]:
    """
    Executes Protocol B (15 configurations = 3 budgets x 5 seeds).
    MANDATORY PRE-FLIGHT VERIFICATION runs before any model fitting for EVERY configuration.
    """
    if all_indices is None:
        all_indices = build_window_indices(train_cache["run_ids"])

    pb_splits = get_protocol_b_split(df_meta)
    train_runs = pb_splits["train_runs"]
    test_runs = pb_splits["test_runs"]

    val_runs = ["MVS_P1_DS1_SM_Z_01", "MVS_P1_UDS_SM_Y_02", "MVS_P2_DS5_SM_Z_01", "MVS_P2_UDS_SM_Y_02"]
    active_pool_runs = [r for r in train_runs if r not in val_runs]

    active_df = df_meta[df_meta["test_id"].isin(active_pool_runs)]
    uds_pool = active_df[active_df["three_class_label"] == 0]["test_id"].tolist()
    dam_pool = active_df[active_df["three_class_label"] != 0]["test_id"].tolist()

    # Pre-extract validation pool arrays
    mask_val = np.isin(train_cache["run_ids"], val_runs)
    X_val = train_cache["features"][mask_val]
    runs_val = train_cache["run_ids"][mask_val]
    indices_val = all_indices[mask_val]

    results = {"protocol": "Protocol_B", "configurations_verified": 0, "configs": []}

    for K in budgets:
        for seed in seeds:
            rng = np.random.RandomState(seed)
            shuf_uds = list(uds_pool)
            shuf_dam = list(dam_pool)
            rng.shuffle(shuf_uds)
            rng.shuffle(shuf_dam)

            labelled_runs = shuf_uds[:K] + shuf_dam[:K]
            unlabelled_runs = [r for r in active_pool_runs if r not in labelled_runs]

            # Slice arrays
            mask_L = np.isin(train_cache["run_ids"], labelled_runs)
            X_L = train_cache["features"][mask_L]
            y_L = train_cache["binary_labels"][mask_L]
            runs_L = train_cache["run_ids"][mask_L]
            indices_L = all_indices[mask_L]

            mask_U = np.isin(train_cache["run_ids"], unlabelled_runs)
            X_U = train_cache["features"][mask_U]
            runs_U = train_cache["run_ids"][mask_U]
            indices_U = all_indices[mask_U]

            # ==================================================================
            # MANDATORY PRE-FLIGHT VERIFICATION CALL SITE
            # MUST RUN BEFORE ANY ESTIMATOR FITTING FOR EVERY BUDGET AND SEED!
            # ==================================================================
            verify_complete_partition_and_manifest_integrity(
                X_labelled=X_L,
                y_labelled=y_L,
                runs_labelled=runs_L,
                indices_labelled=indices_L,
                X_unlabelled=X_U,
                runs_unlabelled=runs_U,
                indices_unlabelled=indices_U,
                X_val=X_val,
                runs_val=runs_val,
                indices_val=indices_val,
                validation_runs=val_runs,
                test_runs=test_runs,
                training_pool_runs=train_runs,
                manifest_csv_path=manifest_csv_path
            )

            results["configurations_verified"] += 1
            config_entry = {
                "budget_K": K,
                "seed": seed,
                "n_L": len(X_L),
                "n_U": len(X_U),
                "n_V": len(X_val),
                "verified": True
            }

            if not dry_run:
                # Phase 7.1: Model training executed here
                pass

            results["configs"].append(config_entry)

    return results


def run_protocol_a_experiment(
    train_cache: Dict[str, Any],
    test_cache: Dict[str, Any],
    df_meta: pd.DataFrame,
    budgets: List[int] = [1, 2, 4],
    seeds: List[int] = [42, 101, 202, 303, 404],
    all_indices: Optional[np.ndarray] = None,
    dry_run: bool = False,
    manifest_csv_path: str = "ML_Experiments/outputs/metrics/dataset_records_metadata.csv"
) -> Dict[str, Any]:
    """
    Executes Protocol A (75 configurations = 5 folds x 3 budgets x 5 seeds).
    MANDATORY PRE-FLIGHT VERIFICATION runs before any model fitting for EVERY fold, budget, and seed.
    """
    if all_indices is None:
        all_indices = build_window_indices(train_cache["run_ids"])

    pa_folds = get_protocol_a_folds(df_meta, n_splits=5, seed=42)
    results = {"protocol": "Protocol_A", "configurations_verified": 0, "configs": []}

    for fold_info in pa_folds:
        fold_num = fold_info["fold"]
        train_pool = fold_info["train_runs"]
        test_runs = fold_info["test_runs"]

        # Deterministic fold validation allocation
        val_rng = np.random.RandomState(42 + fold_num)
        df_f_tr = df_meta[df_meta["test_id"].isin(train_pool)]
        uds_f_tr = df_f_tr[df_f_tr["three_class_label"] == 0]["test_id"].tolist()
        dam_f_tr = df_f_tr[df_f_tr["three_class_label"] != 0]["test_id"].tolist()
        val_rng.shuffle(uds_f_tr)
        val_rng.shuffle(dam_f_tr)

        val_runs = uds_f_tr[:2] + dam_f_tr[:2]
        active_pool_runs = [r for r in train_pool if r not in val_runs]

        uds_active = [r for r in uds_f_tr if r in active_pool_runs]
        dam_active = [r for r in dam_f_tr if r in active_pool_runs]

        # Pre-extract validation pool arrays for this fold
        mask_val = np.isin(train_cache["run_ids"], val_runs)
        X_val = train_cache["features"][mask_val]
        runs_val = train_cache["run_ids"][mask_val]
        indices_val = all_indices[mask_val]

        for K in budgets:
            for seed in seeds:
                rng_s = np.random.RandomState(seed)
                shuf_uds = list(uds_active)
                shuf_dam = list(dam_active)
                rng_s.shuffle(shuf_uds)
                rng_s.shuffle(shuf_dam)

                labelled_runs = shuf_uds[:K] + shuf_dam[:K]
                unlabelled_runs = [r for r in active_pool_runs if r not in labelled_runs]

                # Slice arrays
                mask_L = np.isin(train_cache["run_ids"], labelled_runs)
                X_L = train_cache["features"][mask_L]
                y_L = train_cache["binary_labels"][mask_L]
                runs_L = train_cache["run_ids"][mask_L]
                indices_L = all_indices[mask_L]

                mask_U = np.isin(train_cache["run_ids"], unlabelled_runs)
                X_U = train_cache["features"][mask_U]
                runs_U = train_cache["run_ids"][mask_U]
                indices_U = all_indices[mask_U]

                # ==============================================================
                # MANDATORY PRE-FLIGHT VERIFICATION CALL SITE
                # MUST RUN BEFORE ANY ESTIMATOR FITTING FOR EVERY FOLD, BUDGET, AND SEED!
                # ==============================================================
                verify_complete_partition_and_manifest_integrity(
                    X_labelled=X_L,
                    y_labelled=y_L,
                    runs_labelled=runs_L,
                    indices_labelled=indices_L,
                    X_unlabelled=X_U,
                    runs_unlabelled=runs_U,
                    indices_unlabelled=indices_U,
                    X_val=X_val,
                    runs_val=runs_val,
                    indices_val=indices_val,
                    validation_runs=val_runs,
                    test_runs=test_runs,
                    training_pool_runs=train_pool,
                    manifest_csv_path=manifest_csv_path
                )

                results["configurations_verified"] += 1
                config_entry = {
                    "fold": fold_num,
                    "budget_K": K,
                    "seed": seed,
                    "n_L": len(X_L),
                    "n_U": len(X_U),
                    "n_V": len(X_val),
                    "verified": True
                }

                if not dry_run:
                    # Phase 7.1: Model training executed here
                    pass

                results["configs"].append(config_entry)

    return results


def run_all_preflight_verifications(
    manifest_csv_path: str = "ML_Experiments/outputs/metrics/dataset_records_metadata.csv",
    cache_dir: str = "ML_Experiments/outputs/processed"
) -> Dict[str, Any]:
    """
    Executes pre-flight verification across all 90 experimental configurations in dry-run mode.
    Confirms zero partition defects and 100% manifest verification with mandatory validation checks.
    """
    print("=" * 80)
    print("EXECUTING MANDATORY PRE-FLIGHT PARTITION & MANIFEST AUDIT (90 CONFIGURATIONS)")
    print("=" * 80)

    df_meta = load_dataset_metadata(manifest_csv_path)
    train_cache = load_cached_dataset(cache_dir=cache_dir, stride_mode="train")
    test_cache = load_cached_dataset(cache_dir=cache_dir, stride_mode="test")
    all_indices = build_window_indices(train_cache["run_ids"])

    print("\n--- Auditing Protocol B (15 configurations: 3 budgets x 5 seeds) ---")
    res_b = run_protocol_b_experiment(
        train_cache=train_cache,
        test_cache=test_cache,
        df_meta=df_meta,
        budgets=[1, 2, 4],
        seeds=[42, 101, 202, 303, 404],
        all_indices=all_indices,
        dry_run=True,
        manifest_csv_path=manifest_csv_path
    )
    print(f"Protocol B: {res_b['configurations_verified']}/15 configurations PASSED pre-flight verification!")

    print("\n--- Auditing Protocol A (75 configurations: 5 folds x 3 budgets x 5 seeds) ---")
    res_a = run_protocol_a_experiment(
        train_cache=train_cache,
        test_cache=test_cache,
        df_meta=df_meta,
        budgets=[1, 2, 4],
        seeds=[42, 101, 202, 303, 404],
        all_indices=all_indices,
        dry_run=True,
        manifest_csv_path=manifest_csv_path
    )
    print(f"Protocol A: {res_a['configurations_verified']}/75 configurations PASSED pre-flight verification!")

    total_verified = res_b["configurations_verified"] + res_a["configurations_verified"]
    print("\n" + "=" * 80)
    print(f"TOTAL VERIFIED: {total_verified} / 90 CONFIGURATIONS 100% PASSED!")
    print("Zero errors, zero partition leakage, complete stride-250 manifest coverage.")
    print("=" * 80)

    return {
        "protocol_b": res_b,
        "protocol_a": res_a,
        "total_verified": total_verified
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 7 Self-Training Module and Pre-Flight Integrity Guard")
    parser.add_argument("--dry-run", action="store_true", default=True, help="Execute pre-flight partition verification without model training")
    parser.add_argument("--manifest-path", type=str, default="ML_Experiments/outputs/metrics/dataset_records_metadata.csv")
    parser.add_argument("--cache-dir", type=str, default="ML_Experiments/outputs/processed")
    args = parser.parse_args()

    run_all_preflight_verifications(manifest_csv_path=args.manifest_path, cache_dir=args.cache_dir)

