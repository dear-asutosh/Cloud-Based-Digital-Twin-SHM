#!/usr/bin/env python3
"""
train_supervised.py
-------------------
Execution script for Phase 5 Supervised Baseline Experiments on the Hell Bridge dataset.

Covers:
1. Primary Task: Binary Classification (Healthy [UDS] vs. Damaged [DS1-DS8]).
2. Models: Random Forest and XGBoost.
3. Dual-Protocol Evaluation:
   - Protocol A: 5-Fold Stratified Group Cross-Validation across all 50 physical runs.
   - Protocol B: Dedicated 40-run train / 10-run held-out benchmark partition.
4. Run-level sample weighting vs. class-balanced weighting comparison.
5. Group-isolated early stopping for XGBoost.
6. Objective D preview: Operational False-Positive Rate (FPR) on quiet vs. train-crossing healthy runs.
7. Saves serialized model checkpoints and JSON results to ML_Experiments/outputs/.
"""

import os
import sys
import time
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
# Ensure parent preprocessing directory is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "preprocessing")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from data_loader import (
    load_dataset_metadata,
    get_protocol_a_folds,
    get_protocol_b_split,
    load_cached_dataset
)
from random_forest import build_random_forest, train_random_forest, evaluate_predictions
from xgboost_model import build_xgboost, train_xgboost

OUTPUT_MODELS_DIR = "ML_Experiments/outputs/models"
OUTPUT_METRICS_DIR = "ML_Experiments/outputs/metrics/phase5"
os.makedirs(OUTPUT_MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUT_METRICS_DIR, exist_ok=True)


def compute_sample_weights(
    y: np.ndarray,
    run_ids: np.ndarray,
    mode: str = "run_and_class_balanced"
) -> np.ndarray:
    """
    Computes sample weights to counteract both run duration imbalance and class imbalance.

    Parameters:
        y: Integer class labels.
        run_ids: Parent run ID for each sample.
        mode:
            - 'none': uniform weights (all 1.0)
            - 'class_balanced': standard sklearn inverse class frequency
            - 'run_and_class_balanced': weights each window inversely proportional to run size
              and class prevalence, so each physical run and class carries equitable weight.

    Returns:
        weights: 1D array of sample weights, normalized such that sum(weights) = len(y).
    """
    N = len(y)
    if mode == "none" or mode is None:
        return np.ones(N, dtype=np.float64)

    classes, class_counts = np.unique(y, return_counts=True)
    K = len(classes)
    class_weight_map = {c: N / (K * cnt) for c, cnt in zip(classes, class_counts)}

    if mode == "class_balanced":
        weights = np.array([class_weight_map[label] for label in y], dtype=np.float64)
        return weights * (N / np.sum(weights))

    # mode == 'run_and_class_balanced'
    unique_runs, run_counts = np.unique(run_ids, return_counts=True)
    run_count_map = dict(zip(unique_runs, run_counts))

    weights = np.zeros(N, dtype=np.float64)
    for i in range(N):
        r = run_ids[i]
        c = y[i]
        # Weight inversely proportional to samples in that run, scaled by class weight
        weights[i] = class_weight_map[c] / run_count_map[r]

    # Normalize so sum equals total sample count
    return weights * (N / np.sum(weights))


def evaluate_operational_confounders(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    test_runs: np.ndarray,
    df_meta: pd.DataFrame
) -> Dict[str, float]:
    """
    Isolates healthy test windows under quiet vs. train-crossing conditions
    to evaluate operational false-alarm rates (Objective D preview).
    """
    tp_map = dict(zip(df_meta["test_id"], df_meta["train_passing"]))
    train_flags = np.array([tp_map.get(r, "No") for r in test_runs])

    # Healthy windows only (y_true == 0)
    healthy_mask = (y_true == 0)
    quiet_mask = healthy_mask & (train_flags == "No")
    train_mask = healthy_mask & (train_flags == "Yes")

    fpr_quiet = float(np.mean(y_pred[quiet_mask] == 1)) if np.sum(quiet_mask) > 0 else 0.0
    fpr_train = float(np.mean(y_pred[train_mask] == 1)) if np.sum(train_mask) > 0 else 0.0

    # Damaged windows only (y_true == 1)
    damaged_mask = (y_true == 1)
    dam_quiet_mask = damaged_mask & (train_flags == "No")
    dam_train_mask = damaged_mask & (train_flags == "Yes")

    rec_quiet = float(np.mean(y_pred[dam_quiet_mask] == 1)) if np.sum(dam_quiet_mask) > 0 else 0.0
    rec_train = float(np.mean(y_pred[dam_train_mask] == 1)) if np.sum(dam_train_mask) > 0 else 0.0

    return {
        "fpr_healthy_quiet": fpr_quiet,
        "fpr_healthy_train": fpr_train,
        "recall_damaged_quiet": rec_quiet,
        "recall_damaged_train": rec_train,
        "n_healthy_quiet_windows": int(np.sum(quiet_mask)),
        "n_healthy_train_windows": int(np.sum(train_mask)),
        "n_damaged_quiet_windows": int(np.sum(dam_quiet_mask)),
        "n_damaged_train_windows": int(np.sum(dam_train_mask))
    }


def run_protocol_b_benchmarks(
    train_cache: Dict,
    test_cache: Dict,
    df_meta: pd.DataFrame
) -> Dict:
    """
    Runs Random Forest and XGBoost on Protocol B (Independent 40-run train / 10-run test).
    """
    print("\n" + "="*70)
    print("RUNNING PROTOCOL B: INDEPENDENT 40/10 BENCHMARK (BINARY CLASSIFICATION)")
    print("="*70)

    split_b = get_protocol_b_split(df_meta)
    train_run_ids = split_b["train_runs"]
    test_run_ids = split_b["test_runs"]

    # 1. Mask data
    train_mask = np.isin(train_cache["run_ids"], train_run_ids)
    test_mask = np.isin(test_cache["run_ids"], test_run_ids)

    X_train_raw = train_cache["features"][train_mask]
    y_train = train_cache["binary_labels"][train_mask]
    train_runs_arr = train_cache["run_ids"][train_mask]

    X_test_raw = test_cache["features"][test_mask]
    y_test = test_cache["binary_labels"][test_mask]
    test_runs_arr = test_cache["run_ids"][test_mask]

    # Raw window tensors (retained for future use)
    # W_train = train_cache["windows"][train_mask]
    # W_test = test_cache["windows"][test_mask]

    # 2. Fit StandardScaler strictly on training features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    # 3. Create Group-Based Inner Validation for early stopping (4 runs: 1 UDS, 1 Local, 2 Global)
    df_train_meta = df_meta[df_meta["test_id"].isin(train_run_ids)].copy()
    gkf = GroupKFold(n_splits=5)
    inner_train_idx, inner_val_idx = next(gkf.split(
        df_train_meta, groups=df_train_meta["test_id"]
    ))
    inner_val_runs = df_train_meta.iloc[inner_val_idx]["test_id"].tolist()
    inner_train_runs = df_train_meta.iloc[inner_train_idx]["test_id"].tolist()

    val_mask = np.isin(train_runs_arr, inner_val_runs)
    core_train_mask = np.isin(train_runs_arr, inner_train_runs)

    X_core_train = X_train[core_train_mask]
    y_core_train = y_train[core_train_mask]
    runs_core_train = train_runs_arr[core_train_mask]

    X_val = X_train[val_mask]
    y_val = y_train[val_mask]

    # Compute sample weights
    w_class_balanced = compute_sample_weights(y_train, train_runs_arr, mode="class_balanced")
    w_run_balanced = compute_sample_weights(y_train, train_runs_arr, mode="run_and_class_balanced")
    w_core_run_balanced = compute_sample_weights(y_core_train, runs_core_train, mode="run_and_class_balanced")

    results = {}

    # -------------------------------------------------------------
    # Model 1A: Random Forest (Class-Balanced Weighting)
    # -------------------------------------------------------------
    print("\n--- Training Model 1A: Random Forest (Class-Balanced) ---")
    rf_cb = build_random_forest(n_estimators=300, class_weight="balanced", random_state=42)
    rf_cb, t_train_rf_cb = train_random_forest(rf_cb, X_train, y_train, sample_weight=w_class_balanced)
    t0_inf = time.time()
    rf_cb_preds = rf_cb.predict(X_test)
    rf_cb_probs = rf_cb.predict_proba(X_test)
    t_inf_rf_cb = (time.time() - t0_inf) / len(X_test) * 1000.0

    eval_rf_cb = evaluate_predictions(y_test, rf_cb_preds, rf_cb_probs, test_runs_arr, n_classes=2)
    eval_rf_cb["training_time_sec"] = t_train_rf_cb
    eval_rf_cb["inference_latency_ms"] = t_inf_rf_cb
    eval_rf_cb["confounder_audit"] = evaluate_operational_confounders(y_test, rf_cb_preds, test_runs_arr, df_meta)
    results["RandomForest_ClassBalanced"] = eval_rf_cb
    joblib.dump(rf_cb, os.path.join(OUTPUT_MODELS_DIR, "rf_binary_protocol_b_cb.joblib"))

    # -------------------------------------------------------------
    # Model 1B: Random Forest (Run-and-Class Balanced Weighting)
    # -------------------------------------------------------------
    print("--- Training Model 1B: Random Forest (Run-and-Class Balanced) ---")
    rf_rb = build_random_forest(n_estimators=300, class_weight=None, random_state=42)
    rf_rb, t_train_rf_rb = train_random_forest(rf_rb, X_train, y_train, sample_weight=w_run_balanced)
    t0_inf = time.time()
    rf_rb_preds = rf_rb.predict(X_test)
    rf_rb_probs = rf_rb.predict_proba(X_test)
    t_inf_rf_rb = (time.time() - t0_inf) / len(X_test) * 1000.0

    eval_rf_rb = evaluate_predictions(y_test, rf_rb_preds, rf_rb_probs, test_runs_arr, n_classes=2)
    eval_rf_rb["training_time_sec"] = t_train_rf_rb
    eval_rf_rb["inference_latency_ms"] = t_inf_rf_rb
    eval_rf_rb["confounder_audit"] = evaluate_operational_confounders(y_test, rf_rb_preds, test_runs_arr, df_meta)
    results["RandomForest_RunBalanced"] = eval_rf_rb
    joblib.dump(rf_rb, os.path.join(OUTPUT_MODELS_DIR, "rf_binary_protocol_b_rb.joblib"))

    # -------------------------------------------------------------
    # Model 2: XGBoost (Group-Isolated Early Stopping)
    # -------------------------------------------------------------
    print("--- Training Model 2: XGBoost (Group-Isolated Early Stopping) ---")
    xgb_mod = build_xgboost(n_estimators=400, learning_rate=0.05, max_depth=6, random_state=42)
    xgb_mod, t_train_xgb, best_iter = train_xgboost(
        xgb_mod,
        X_train=X_core_train,
        y_train=y_core_train,
        X_val=X_val,
        y_val=y_val,
        sample_weight=w_core_run_balanced,
        early_stopping_rounds=30
    )
    t0_inf = time.time()
    xgb_preds = xgb_mod.predict(X_test)
    xgb_probs = xgb_mod.predict_proba(X_test)
    t_inf_xgb = (time.time() - t0_inf) / len(X_test) * 1000.0

    eval_xgb = evaluate_predictions(y_test, xgb_preds, xgb_probs, test_runs_arr, n_classes=2)
    eval_xgb["training_time_sec"] = t_train_xgb
    eval_xgb["inference_latency_ms"] = t_inf_xgb
    eval_xgb["best_iteration"] = int(best_iter)
    eval_xgb["confounder_audit"] = evaluate_operational_confounders(y_test, xgb_preds, test_runs_arr, df_meta)
    results["XGBoost"] = eval_xgb
    joblib.dump(xgb_mod, os.path.join(OUTPUT_MODELS_DIR, "xgb_binary_protocol_b.joblib"))

    # Save Protocol B JSON
    out_json = os.path.join(OUTPUT_METRICS_DIR, "protocol_b_binary_results.json")
    with open(out_json, "w") as fp:
        json.dump(results, fp, indent=2)
    print(f"\nProtocol B Results saved to {out_json}")

    return results


def run_protocol_a_cross_validation(
    train_cache: Dict,
    test_cache: Dict,
    df_meta: pd.DataFrame
) -> Dict:
    """
    Executes 5-Fold Stratified Group Cross-Validation across all 50 physical runs.
    Reports cross-validated Mean and Standard Deviation for Random Forest and XGBoost.
    """
    print("\n" + "="*70)
    print("RUNNING PROTOCOL A: 5-FOLD STRATIFIED GROUP CV (BINARY CLASSIFICATION)")
    print("="*70)

    folds = get_protocol_a_folds(df_meta, n_splits=5, seed=42)

    fold_metrics = {
        "RandomForest": [],
        "XGBoost": []
    }

    for fold_info in folds:
        fold_num = fold_info["fold"]
        train_run_ids = fold_info["train_runs"]
        test_run_ids = fold_info["test_runs"]

        print(f"\n>>> Running Fold {fold_num} / 5 (Train={len(train_run_ids)} runs, Test={len(test_run_ids)} runs) <<<")

        train_mask = np.isin(train_cache["run_ids"], train_run_ids)
        test_mask = np.isin(test_cache["run_ids"], test_run_ids)

        X_train_raw = train_cache["features"][train_mask]
        y_train = train_cache["binary_labels"][train_mask]
        train_runs_arr = train_cache["run_ids"][train_mask]

        X_test_raw = test_cache["features"][test_mask]
        y_test = test_cache["binary_labels"][test_mask]
        test_runs_arr = test_cache["run_ids"][test_mask]

        # Fit StandardScaler strictly on training partition
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_raw)
        X_test = scaler.transform(X_test_raw)

        # Inner Group Split from training runs for early stopping
        df_fold_train = df_meta[df_meta["test_id"].isin(train_run_ids)].copy()
        gkf = GroupKFold(n_splits=5)
        it_idx, iv_idx = next(gkf.split(df_fold_train, groups=df_fold_train["test_id"]))
        inner_val_runs = df_fold_train.iloc[iv_idx]["test_id"].tolist()
        inner_train_runs = df_fold_train.iloc[it_idx]["test_id"].tolist()

        val_mask = np.isin(train_runs_arr, inner_val_runs)
        core_train_mask = np.isin(train_runs_arr, inner_train_runs)

        X_core_train = X_train[core_train_mask]
        y_core_train = y_train[core_train_mask]
        X_val = X_train[val_mask]
        y_val = y_train[val_mask]

        w_run_balanced = compute_sample_weights(y_train, train_runs_arr, mode="run_and_class_balanced")
        w_core_run_balanced = compute_sample_weights(y_core_train, train_runs_arr[core_train_mask], mode="run_and_class_balanced")

        # 1. Random Forest
        rf = build_random_forest(n_estimators=300, random_state=42 + fold_num)
        rf, _ = train_random_forest(rf, X_train, y_train, sample_weight=w_run_balanced)
        rf_preds = rf.predict(X_test)
        rf_probs = rf.predict_proba(X_test)
        fold_metrics["RandomForest"].append(
            evaluate_predictions(y_test, rf_preds, rf_probs, test_runs_arr, n_classes=2)
        )

        # 2. XGBoost
        xgb_m = build_xgboost(n_estimators=400, learning_rate=0.05, max_depth=6, random_state=42 + fold_num)
        xgb_m, _, _ = train_xgboost(
            xgb_m, X_core_train, y_core_train, X_val, y_val,
            sample_weight=w_core_run_balanced, early_stopping_rounds=30
        )
        xgb_preds = xgb_m.predict(X_test)
        xgb_probs = xgb_m.predict_proba(X_test)
        fold_metrics["XGBoost"].append(
            evaluate_predictions(y_test, xgb_preds, xgb_probs, test_runs_arr, n_classes=2)
        )

    # Aggregate cross-validation statistics (Mean ± Std)
    cv_summary = {}
    metric_keys = [
        "window_accuracy", "window_precision_macro", "window_recall_macro",
        "window_f1_macro", "window_f1_weighted", "window_fpr", "window_roc_auc", "window_pr_auc",
        "run_accuracy", "run_precision_macro", "run_recall_macro", "run_f1_macro", "run_fpr"
    ]

    for model_name, folds_list in fold_metrics.items():
        cv_summary[model_name] = {"folds": folds_list, "summary": {}}
        for m in metric_keys:
            vals = [f[m] for f in folds_list]
            cv_summary[model_name]["summary"][f"{m}_mean"] = float(np.mean(vals))
            cv_summary[model_name]["summary"][f"{m}_std"] = float(np.std(vals))

    out_json = os.path.join(OUTPUT_METRICS_DIR, "protocol_a_cv_binary_results.json")
    with open(out_json, "w") as fp:
        json.dump(cv_summary, fp, indent=2)
    print(f"\nProtocol A Results saved to {out_json}")

    return cv_summary


if __name__ == "__main__":
    t_start = time.time()
    df_meta = load_dataset_metadata()

    print("Loading precomputed feature caches...")
    train_cache = load_cached_dataset(stride_mode="train")
    test_cache = load_cached_dataset(stride_mode="test")

    # 1. Run Protocol B Benchmark
    res_b = run_protocol_b_benchmarks(train_cache, test_cache, df_meta)

    # 2. Run Protocol A 5-Fold Group Cross-Validation
    res_a = run_protocol_a_cross_validation(train_cache, test_cache, df_meta)

    total_time = time.time() - t_start
    print(f"\nAll Phase 5 Binary Classification Experiments completed in {total_time:.2f} seconds!")

