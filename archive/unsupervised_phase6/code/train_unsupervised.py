#!/usr/bin/env python3
"""
train_unsupervised.py
---------------------
Execution script for Phase 6 Unsupervised Structural Anomaly Detection on the Hell Bridge dataset.

Covers:
1. Models:
   - Isolation Forest (200 trees, max_samples=256, contamination="auto")
   - One-Class SVM (RBF kernel, gamma="scale", nu in {0.01, 0.05, 0.10})
2. Leakage-Proof Unsupervised Protocol:
   - Models trained EXCLUSIVELY on healthy (UDS) bridge vibration measurements.
   - StandardScaler fitted strictly on healthy training runs.
   - Anomaly thresholds calibrated on separate healthy validation runs (targeting nominal 5% FPR).
   - Zero damaged samples or test runs inspected during training/calibration.
3. Dual-Protocol Evaluation:
   - Protocol B: Dedicated 40-run training (6 healthy train, 2 healthy val) / 10-run held-out benchmark.
   - Protocol A: 5-Fold Stratified Group Cross-Validation across all 50 physical runs.
4. Comprehensive Metric Reporting:
   - Window-level and Run-level (majority voting) metrics.
   - Severity subgroup breakdown: Local Damage (DS1-DS4) vs. Global Damage (DS5-DS8).
   - Operational confounder breakdown (Objective D): Quiet vs. Train-Passing healthy FPR and damaged recall.
   - Excitation generalization breakdown: Sine-Sweep vs. White Noise.
   - Comparison with Phase 5 Supervised baselines.
5. Saves serialized model checkpoints and JSON results to ML_Experiments/outputs/.
"""

import os
import sys
import time
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Ensure preprocessing and unsupervised directories are in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "preprocessing")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from data_loader import (
    load_dataset_metadata,
    get_protocol_a_folds,
    get_protocol_b_split,
    get_unsupervised_healthy_splits,
    load_cached_dataset
)
from isolation_forest import (
    build_isolation_forest,
    compute_anomaly_scores,
    calibrate_threshold,
    evaluate_unsupervised_predictions
)
from one_class_svm import (
    build_one_class_svm,
    compute_ocsvm_anomaly_scores
)

OUTPUT_MODELS_DIR = "ML_Experiments/outputs/models"
OUTPUT_METRICS_DIR = "ML_Experiments/outputs/metrics/phase6"


def run_protocol_b_unsupervised(
    df_meta: pd.DataFrame,
    train_cache: dict,
    test_cache: dict
) -> dict:
    """
    Executes Phase 6 Unsupervised Anomaly Detection under Protocol B:
    - 40 training runs (8 UDS, 32 Damaged)
    - 10 held-out test runs (2 UDS, 8 Damaged, 1370 non-overlapping windows)
    - Training pool healthy split: 6 healthy fit runs, 2 healthy validation runs.
    """
    print("\n" + "=" * 80)
    print("PHASE 6: PROTOCOL B UNSUPERVISED BENCHMARK EVALUATION")
    print("=" * 80)

    split_b = get_protocol_b_split(df_meta)
    train_runs = split_b["train_runs"]
    test_runs = split_b["test_runs"]

    # 1. Split training runs into healthy training and healthy validation
    healthy_split = get_unsupervised_healthy_splits(train_runs, df_meta, n_val_runs=2, seed=42)
    h_train_runs = healthy_split["healthy_train_runs"]
    h_val_runs = healthy_split["healthy_val_runs"]

    print(f"Total training pool runs: {len(train_runs)} (8 Healthy UDS, 32 Damaged)")
    print(f"  -> Healthy training runs (fit): {len(h_train_runs)} runs: {h_train_runs}")
    print(f"  -> Healthy validation runs (calibration): {len(h_val_runs)} runs: {h_val_runs}")
    print(f"Held-out test benchmark runs: {len(test_runs)} (2 Healthy UDS, 8 Damaged)")

    # 2. Extract feature slices
    # Training: use train cache (50% overlap for dense healthy representation)
    mask_h_train = np.isin(train_cache["run_ids"], h_train_runs)
    X_h_train_raw = train_cache["features"][mask_h_train]
    y_h_train = train_cache["binary_labels"][mask_h_train]

    # Validation: use test cache (0% non-overlapping windows for realistic evaluation)
    mask_h_val = np.isin(test_cache["run_ids"], h_val_runs)
    X_h_val_raw = test_cache["features"][mask_h_val]
    y_h_val = test_cache["binary_labels"][mask_h_val]

    # Test: use test cache (0% non-overlapping windows)
    mask_test = np.isin(test_cache["run_ids"], test_runs)
    X_test_raw = test_cache["features"][mask_test]
    y_test = test_cache["binary_labels"][mask_test]
    test_run_ids = test_cache["run_ids"][mask_test]

    print(f"\nFeature window counts:")
    print(f"  -> Healthy training windows (train stride): {X_h_train_raw.shape[0]}")
    print(f"  -> Healthy validation windows (test stride): {X_h_val_raw.shape[0]}")
    print(f"  -> Held-out test windows (test stride): {X_test_raw.shape[0]} "
          f"({np.sum(y_test == 0)} healthy, {np.sum(y_test == 1)} damaged, "
          f"prevalence={np.mean(y_test):.4f})")

    # 3. Fit StandardScaler STRICTLY on healthy training runs
    scaler = StandardScaler()
    X_h_train = scaler.fit_transform(X_h_train_raw)
    X_h_val = scaler.transform(X_h_val_raw)
    X_test = scaler.transform(X_test_raw)

    scaler_path = os.path.join(OUTPUT_MODELS_DIR, "scaler_unsupervised_protocol_b.joblib")
    joblib.dump(scaler, scaler_path)
    print(f"Saved fitted StandardScaler to: {scaler_path}")

    results = {}
    predictions_cache = {
        "y_test": y_test,
        "test_run_ids": test_run_ids,
        "test_runs": np.array(test_runs),
        "h_val_runs": np.array(h_val_runs),
        "h_train_runs": np.array(h_train_runs)
    }

    # ---------------------------------------------------------
    # Model 1: Isolation Forest
    # ---------------------------------------------------------
    print("\n--- Training Model 1: Isolation Forest (200 trees, max_samples=256) ---")
    iforest = build_isolation_forest(n_estimators=200, max_samples=256, contamination="auto", random_state=42)

    t0 = time.time()
    iforest.fit(X_h_train)
    t_fit_if = time.time() - t0

    # Validation scoring and threshold calibration
    val_scores_if = compute_anomaly_scores(iforest, X_h_val)
    theta_star_if = calibrate_threshold(val_scores_if, target_fpr=0.05)
    val_fpr_if = float(np.mean(val_scores_if > theta_star_if))

    print(f"Isolation Forest trained in {t_fit_if:.3f} s.")
    print(f"  Calibrated threshold (95th pct on healthy val): theta* = {theta_star_if:.6f}")
    print(f"  Validation FPR at theta*: {val_fpr_if * 100:.2f}% (nominal target: 5.00%)")

    # Held-out test inference
    t0 = time.time()
    test_scores_if = compute_anomaly_scores(iforest, X_test)
    t_inf_if = (time.time() - t0) / len(X_test) * 1000.0

    eval_if = evaluate_unsupervised_predictions(
        y_true=y_test,
        anomaly_scores=test_scores_if,
        threshold=theta_star_if,
        run_ids=test_run_ids,
        df_meta=df_meta
    )
    eval_if["training_time_sec"] = t_fit_if
    eval_if["inference_latency_ms"] = t_inf_if
    eval_if["validation_fpr_calibrated"] = val_fpr_if
    results["IsolationForest"] = eval_if

    # Save model
    if_path = os.path.join(OUTPUT_MODELS_DIR, "isolation_forest_protocol_b.joblib")
    joblib.dump(iforest, if_path)
    print(f"Saved Isolation Forest to: {if_path}")

    predictions_cache["iforest_val_scores"] = val_scores_if
    predictions_cache["iforest_test_scores"] = test_scores_if
    predictions_cache["iforest_threshold"] = theta_star_if

    # Print summary
    w_if = eval_if["window_metrics"]
    r_if = eval_if["run_metrics"]
    print(f"  [Window-Level] Acc: {w_if['accuracy']*100:.2f}%, FPR: {w_if['fpr']*100:.2f}%, "
          f"Recall: {w_if['recall']*100:.2f}%, F1-Macro: {w_if['f1_macro']*100:.2f}%, "
          f"ROC-AUC: {w_if['roc_auc']:.4f}, AP: {w_if['average_precision']:.4f}")
    print(f"  [Run-Level]    Acc: {r_if['accuracy']*100:.2f}%, FPR: {r_if['fpr']*100:.2f}%, "
          f"Recall: {r_if['recall']*100:.2f}%, F1-Macro: {r_if['f1_macro']*100:.2f}%")

    # ---------------------------------------------------------
    # Model 2: One-Class SVM with RBF kernel (nu in {0.01, 0.05, 0.10})
    # ---------------------------------------------------------
    for nu in [0.01, 0.05, 0.10]:
        model_name = f"OneClassSVM_nu{int(nu*100):02d}"
        print(f"\n--- Training Model: {model_name} (RBF kernel, nu={nu}) ---")
        ocsvm = build_one_class_svm(kernel="rbf", gamma="scale", nu=nu)

        t0 = time.time()
        ocsvm.fit(X_h_train)
        t_fit_svm = time.time() - t0

        val_scores_svm = compute_ocsvm_anomaly_scores(ocsvm, X_h_val)
        theta_star_svm = calibrate_threshold(val_scores_svm, target_fpr=0.05)
        val_fpr_svm = float(np.mean(val_scores_svm > theta_star_svm))

        t0 = time.time()
        test_scores_svm = compute_ocsvm_anomaly_scores(ocsvm, X_test)
        t_inf_svm = (time.time() - t0) / len(X_test) * 1000.0

        # Evaluation at Calibrated Threshold
        eval_svm_cal = evaluate_unsupervised_predictions(
            y_true=y_test,
            anomaly_scores=test_scores_svm,
            threshold=theta_star_svm,
            run_ids=test_run_ids,
            df_meta=df_meta
        )
        eval_svm_cal["training_time_sec"] = t_fit_svm
        eval_svm_cal["inference_latency_ms"] = t_inf_svm
        eval_svm_cal["validation_fpr_calibrated"] = val_fpr_svm
        results[f"{model_name}_Calibrated"] = eval_svm_cal

        # Evaluation at Default Hyperplane (theta = 0.0)
        eval_svm_def = evaluate_unsupervised_predictions(
            y_true=y_test,
            anomaly_scores=test_scores_svm,
            threshold=0.0,
            run_ids=test_run_ids,
            df_meta=df_meta
        )
        eval_svm_def["training_time_sec"] = t_fit_svm
        eval_svm_def["inference_latency_ms"] = t_inf_svm
        eval_svm_def["validation_fpr_default"] = float(np.mean(val_scores_svm > 0.0))
        results[f"{model_name}_Default"] = eval_svm_def

        # Save model
        svm_path = os.path.join(OUTPUT_MODELS_DIR, f"ocsvm_nu{int(nu*100):02d}_protocol_b.joblib")
        joblib.dump(ocsvm, svm_path)
        print(f"Saved {model_name} to: {svm_path}")

        predictions_cache[f"{model_name}_val_scores"] = val_scores_svm
        predictions_cache[f"{model_name}_test_scores"] = test_scores_svm
        predictions_cache[f"{model_name}_threshold"] = theta_star_svm

        w_cal = eval_svm_cal["window_metrics"]
        r_cal = eval_svm_cal["run_metrics"]
        print(f"  [Calibrated theta*={theta_star_svm:.4f}] Window Acc: {w_cal['accuracy']*100:.2f}%, "
              f"FPR: {w_cal['fpr']*100:.2f}%, Recall: {w_cal['recall']*100:.2f}%, "
              f"F1-Macro: {w_cal['f1_macro']*100:.2f}%, ROC-AUC: {w_cal['roc_auc']:.4f}, "
              f"AP: {w_cal['average_precision']:.4f}")
        print(f"  [Run-Level Calibrated] Acc: {r_cal['accuracy']*100:.2f}%, FPR: {r_cal['fpr']*100:.2f}%, "
              f"Recall: {r_cal['recall']*100:.2f}%, F1-Macro: {r_cal['f1_macro']*100:.2f}%")

        w_def = eval_svm_def["window_metrics"]
        r_def = eval_svm_def["run_metrics"]
        print(f"  [Default theta=0.0]     Window Acc: {w_def['accuracy']*100:.2f}%, "
              f"FPR: {w_def['fpr']*100:.2f}%, Recall: {w_def['recall']*100:.2f}% | "
              f"Run Acc: {r_def['accuracy']*100:.2f}%, FPR: {r_def['fpr']*100:.2f}%, Recall: {r_def['recall']*100:.2f}%")

    # Save Protocol B JSON metrics
    json_path = os.path.join(OUTPUT_METRICS_DIR, "protocol_b_unsupervised_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Protocol B Unsupervised results to: {json_path}")

    return results, predictions_cache


def run_protocol_a_unsupervised(
    df_meta: pd.DataFrame,
    train_cache: dict,
    test_cache: dict
) -> dict:
    """
    Executes Phase 6 Unsupervised Anomaly Detection under Protocol A:
    - 5-Fold Stratified Group Cross-Validation across all 50 physical runs.
    - Each fold: 40 train runs (8 UDS) / 10 test runs (2 UDS).
    - 8 UDS train runs split into 6 healthy fit runs and 2 healthy validation runs.
    - StandardScaler fitted strictly on healthy training runs in each fold.
    - Aggregates Mean and Std across folds.
    """
    print("\n" + "=" * 80)
    print("PHASE 6: PROTOCOL A 5-FOLD STRATIFIED GROUP CROSS-VALIDATION")
    print("=" * 80)

    folds = get_protocol_a_folds(df_meta, n_splits=5, seed=42)
    models_to_eval = [
        "IsolationForest",
        "OneClassSVM_nu05_Calibrated",
        "OneClassSVM_nu05_Default",
        "OneClassSVM_nu01_Calibrated",
        "OneClassSVM_nu10_Calibrated"
    ]

    fold_results = {m: [] for m in models_to_eval}
    oof_predictions = {
        m: {
            "y_true": [],
            "scores": [],
            "y_pred": [],
            "run_ids": []
        } for m in models_to_eval
    }

    for fold_info in folds:
        fold_idx = fold_info["fold"]
        train_runs = fold_info["train_runs"]
        test_runs = fold_info["test_runs"]

        print(f"\n>>> Executing Fold {fold_idx} / 5 <<<")
        # Healthy split inside fold
        healthy_split = get_unsupervised_healthy_splits(train_runs, df_meta, n_val_runs=2, seed=42 + fold_idx)
        h_train_runs = healthy_split["healthy_train_runs"]
        h_val_runs = healthy_split["healthy_val_runs"]

        # Feature extraction
        mask_h_train = np.isin(train_cache["run_ids"], h_train_runs)
        X_h_train_raw = train_cache["features"][mask_h_train]

        mask_h_val = np.isin(test_cache["run_ids"], h_val_runs)
        X_h_val_raw = test_cache["features"][mask_h_val]

        mask_test = np.isin(test_cache["run_ids"], test_runs)
        X_test_raw = test_cache["features"][mask_test]
        y_test = test_cache["binary_labels"][mask_test]
        test_run_ids = test_cache["run_ids"][mask_test]

        # Scaler fitted strictly on fold healthy train runs
        scaler = StandardScaler()
        X_h_train = scaler.fit_transform(X_h_train_raw)
        X_h_val = scaler.transform(X_h_val_raw)
        X_test = scaler.transform(X_test_raw)

        # 1. Isolation Forest
        iforest = build_isolation_forest(n_estimators=200, max_samples=256, contamination="auto", random_state=42 + fold_idx)
        iforest.fit(X_h_train)
        val_scores_if = compute_anomaly_scores(iforest, X_h_val)
        theta_star_if = calibrate_threshold(val_scores_if, target_fpr=0.05)
        test_scores_if = compute_anomaly_scores(iforest, X_test)
        eval_if = evaluate_unsupervised_predictions(y_test, test_scores_if, theta_star_if, test_run_ids, df_meta)
        eval_if["fold"] = fold_idx
        fold_results["IsolationForest"].append(eval_if)

        oof_predictions["IsolationForest"]["y_true"].extend(y_test.tolist())
        oof_predictions["IsolationForest"]["scores"].extend(test_scores_if.tolist())
        oof_predictions["IsolationForest"]["y_pred"].extend((test_scores_if > theta_star_if).astype(int).tolist())
        oof_predictions["IsolationForest"]["run_ids"].extend(test_run_ids.tolist())

        # 2. OC-SVM models
        for nu in [0.01, 0.05, 0.10]:
            nu_key = f"nu{int(nu*100):02d}"
            ocsvm = build_one_class_svm(kernel="rbf", gamma="scale", nu=nu)
            ocsvm.fit(X_h_train)
            val_scores_svm = compute_ocsvm_anomaly_scores(ocsvm, X_h_val)
            theta_star_svm = calibrate_threshold(val_scores_svm, target_fpr=0.05)
            test_scores_svm = compute_ocsvm_anomaly_scores(ocsvm, X_test)

            # Calibrated
            m_cal_name = f"OneClassSVM_{nu_key}_Calibrated"
            eval_cal = evaluate_unsupervised_predictions(y_test, test_scores_svm, theta_star_svm, test_run_ids, df_meta)
            eval_cal["fold"] = fold_idx
            fold_results[m_cal_name].append(eval_cal)

            oof_predictions[m_cal_name]["y_true"].extend(y_test.tolist())
            oof_predictions[m_cal_name]["scores"].extend(test_scores_svm.tolist())
            oof_predictions[m_cal_name]["y_pred"].extend((test_scores_svm > theta_star_svm).astype(int).tolist())
            oof_predictions[m_cal_name]["run_ids"].extend(test_run_ids.tolist())

            # Default for nu=0.05
            if nu == 0.05:
                m_def_name = f"OneClassSVM_{nu_key}_Default"
                eval_def = evaluate_unsupervised_predictions(y_test, test_scores_svm, 0.0, test_run_ids, df_meta)
                eval_def["fold"] = fold_idx
                fold_results[m_def_name].append(eval_def)

                oof_predictions[m_def_name]["y_true"].extend(y_test.tolist())
                oof_predictions[m_def_name]["scores"].extend(test_scores_svm.tolist())
                oof_predictions[m_def_name]["y_pred"].extend((test_scores_svm > 0.0).astype(int).tolist())
                oof_predictions[m_def_name]["run_ids"].extend(test_run_ids.tolist())

        print(f"  Fold {fold_idx} done: iForest Window FPR={eval_if['window_metrics']['fpr']*100:.1f}%, "
              f"Recall={eval_if['window_metrics']['recall']*100:.1f}%, Run FPR={eval_if['run_metrics']['fpr']*100:.1f}%, "
              f"Run Recall={eval_if['run_metrics']['recall']*100:.1f}%")

    # Aggregate cross-validation statistics across folds
    cv_summary = {}
    print("\n" + "=" * 80)
    print("PROTOCOL A 5-FOLD CV SUMMARY (MEAN +/- STD)")
    print("=" * 80)

    for m in models_to_eval:
        f_list = fold_results[m]

        def get_stat(key_path):
            vals = []
            for item in f_list:
                curr = item
                for p in key_path:
                    curr = curr[p]
                vals.append(float(curr))
            return float(np.mean(vals)), float(np.std(vals))

        w_acc_m, w_acc_s = get_stat(["window_metrics", "accuracy"])
        w_fpr_m, w_fpr_s = get_stat(["window_metrics", "fpr"])
        w_rec_m, w_rec_s = get_stat(["window_metrics", "recall"])
        w_f1_m, w_f1_s = get_stat(["window_metrics", "f1_macro"])
        w_auc_m, w_auc_s = get_stat(["window_metrics", "roc_auc"])
        w_ap_m, w_ap_s = get_stat(["window_metrics", "average_precision"])

        r_acc_m, r_acc_s = get_stat(["run_metrics", "accuracy"])
        r_fpr_m, r_fpr_s = get_stat(["run_metrics", "fpr"])
        r_rec_m, r_rec_s = get_stat(["run_metrics", "recall"])
        r_f1_m, r_f1_s = get_stat(["run_metrics", "f1_macro"])

        loc_rec_m, loc_rec_s = get_stat(["severity_subgroups", "local_damage_recall"])
        glob_rec_m, glob_rec_s = get_stat(["severity_subgroups", "global_damage_recall"])

        h_quiet_fpr_m, h_quiet_fpr_s = get_stat(["operational_confounders", "fpr_healthy_quiet"])
        h_train_fpr_m, h_train_fpr_s = get_stat(["operational_confounders", "fpr_healthy_train"])
        d_quiet_rec_m, d_quiet_rec_s = get_stat(["operational_confounders", "recall_damaged_quiet"])
        d_train_rec_m, d_train_rec_s = get_stat(["operational_confounders", "recall_damaged_train"])

        cv_summary[m] = {
            "window_accuracy_mean": w_acc_m, "window_accuracy_std": w_acc_s,
            "window_fpr_mean": w_fpr_m, "window_fpr_std": w_fpr_s,
            "window_recall_mean": w_rec_m, "window_recall_std": w_rec_s,
            "window_f1_macro_mean": w_f1_m, "window_f1_macro_std": w_f1_s,
            "window_roc_auc_mean": w_auc_m, "window_roc_auc_std": w_auc_s,
            "window_average_precision_mean": w_ap_m, "window_average_precision_std": w_ap_s,
            "run_accuracy_mean": r_acc_m, "run_accuracy_std": r_acc_s,
            "run_fpr_mean": r_fpr_m, "run_fpr_std": r_fpr_s,
            "run_recall_mean": r_rec_m, "run_recall_std": r_rec_s,
            "run_f1_macro_mean": r_f1_m, "run_f1_macro_std": r_f1_s,
            "local_damage_recall_mean": loc_rec_m, "local_damage_recall_std": loc_rec_s,
            "global_damage_recall_mean": glob_rec_m, "global_damage_recall_std": glob_rec_s,
            "fpr_healthy_quiet_mean": h_quiet_fpr_m, "fpr_healthy_quiet_std": h_quiet_fpr_s,
            "fpr_healthy_train_mean": h_train_fpr_m, "fpr_healthy_train_std": h_train_fpr_s,
            "recall_damaged_quiet_mean": d_quiet_rec_m, "recall_damaged_quiet_std": d_quiet_rec_s,
            "recall_damaged_train_mean": d_train_rec_m, "recall_damaged_train_std": d_train_rec_s,
            "per_fold_evaluations": f_list
        }

        print(f"\nModel: {m}")
        print(f"  Window Level: Acc={w_acc_m*100:.2f}+/-{w_acc_s*100:.2f}%, FPR={w_fpr_m*100:.2f}+/-{w_fpr_s*100:.2f}%, "
              f"Recall={w_rec_m*100:.2f}+/-{w_rec_s*100:.2f}%, F1-Macro={w_f1_m*100:.2f}+/-{w_f1_s*100:.2f}%, "
              f"ROC-AUC={w_auc_m:.4f}+/-{w_auc_s:.4f}, AP={w_ap_m:.4f}+/-{w_ap_s:.4f}")
        print(f"  Run Level:    Acc={r_acc_m*100:.2f}+/-{r_acc_s*100:.2f}%, FPR={r_fpr_m*100:.2f}+/-{r_fpr_s*100:.2f}%, "
              f"Recall={r_rec_m*100:.2f}+/-{r_rec_s*100:.2f}%, F1-Macro={r_f1_m*100:.2f}+/-{r_f1_s*100:.2f}%")
        print(f"  Damage Split: Local Recall={loc_rec_m*100:.2f}+/-{loc_rec_s*100:.2f}%, "
              f"Global Recall={glob_rec_m*100:.2f}+/-{glob_rec_s*100:.2f}%")
        print(f"  Traffic (Obj D): Quiet Healthy FPR={h_quiet_fpr_m*100:.2f}+/-{h_quiet_fpr_s*100:.2f}%, "
              f"Train Healthy FPR={h_train_fpr_m*100:.2f}+/-{h_train_fpr_s*100:.2f}%")

    json_path = os.path.join(OUTPUT_METRICS_DIR, "protocol_a_cv_unsupervised_results.json")
    with open(json_path, "w") as f:
        json.dump(cv_summary, f, indent=2)
    print(f"\nSaved Protocol A CV Unsupervised results to: {json_path}")

    return cv_summary, oof_predictions


def main():
    print("=" * 80)
    print("STARTING PHASE 6 UNSUPERVISED STRUCTURAL ANOMALY DETECTION EXPERIMENTS")
    print("=" * 80)

    os.makedirs(OUTPUT_MODELS_DIR, exist_ok=True)
    os.makedirs(OUTPUT_METRICS_DIR, exist_ok=True)

    # 1. Load Metadata
    df_meta = load_dataset_metadata()
    print(f"Loaded dataset metadata for {len(df_meta)} physical experimental runs.")

    # 2. Load Caches
    print("Loading precomputed feature caches...")
    train_cache = load_cached_dataset("ML_Experiments/outputs/processed", stride_mode="train")
    test_cache = load_cached_dataset("ML_Experiments/outputs/processed", stride_mode="test")
    print(f"Train cache loaded: {train_cache['features'].shape[0]} windows, 288 features.")
    print(f"Test cache loaded:  {test_cache['features'].shape[0]} windows, 288 features.")

    # 3. Execute Protocol B
    proto_b_results, proto_b_preds = run_protocol_b_unsupervised(df_meta, train_cache, test_cache)

    # 4. Execute Protocol A
    proto_a_results, proto_a_oof = run_protocol_a_unsupervised(df_meta, train_cache, test_cache)

    # 5. Save comprehensive predictions cache for plotting
    cache_path = os.path.join(OUTPUT_METRICS_DIR, "unsupervised_predictions_cache.npz")
    np.savez_compressed(
        cache_path,
        # Protocol B
        b_y_test=proto_b_preds["y_test"],
        b_test_run_ids=proto_b_preds["test_run_ids"],
        b_test_runs=proto_b_preds["test_runs"],
        b_h_val_runs=proto_b_preds["h_val_runs"],
        b_h_train_runs=proto_b_preds["h_train_runs"],
        b_iforest_val_scores=proto_b_preds["iforest_val_scores"],
        b_iforest_test_scores=proto_b_preds["iforest_test_scores"],
        b_iforest_threshold=proto_b_preds["iforest_threshold"],
        b_ocsvm_nu05_val_scores=proto_b_preds["OneClassSVM_nu05_val_scores"],
        b_ocsvm_nu05_test_scores=proto_b_preds["OneClassSVM_nu05_test_scores"],
        b_ocsvm_nu05_threshold=proto_b_preds["OneClassSVM_nu05_threshold"],
        b_ocsvm_nu01_val_scores=proto_b_preds["OneClassSVM_nu01_val_scores"],
        b_ocsvm_nu01_test_scores=proto_b_preds["OneClassSVM_nu01_test_scores"],
        b_ocsvm_nu01_threshold=proto_b_preds["OneClassSVM_nu01_threshold"],
        b_ocsvm_nu10_val_scores=proto_b_preds["OneClassSVM_nu10_val_scores"],
        b_ocsvm_nu10_test_scores=proto_b_preds["OneClassSVM_nu10_test_scores"],
        b_ocsvm_nu10_threshold=proto_b_preds["OneClassSVM_nu10_threshold"],
        # Protocol A OOF
        a_oof_iforest_scores=np.array(proto_a_oof["IsolationForest"]["scores"]),
        a_oof_iforest_ypred=np.array(proto_a_oof["IsolationForest"]["y_pred"]),
        a_oof_iforest_ytrue=np.array(proto_a_oof["IsolationForest"]["y_true"]),
        a_oof_iforest_runids=np.array(proto_a_oof["IsolationForest"]["run_ids"]),
        a_oof_ocsvm_scores=np.array(proto_a_oof["OneClassSVM_nu05_Calibrated"]["scores"]),
        a_oof_ocsvm_ypred=np.array(proto_a_oof["OneClassSVM_nu05_Calibrated"]["y_pred"]),
        a_oof_ocsvm_ytrue=np.array(proto_a_oof["OneClassSVM_nu05_Calibrated"]["y_true"]),
        a_oof_ocsvm_runids=np.array(proto_a_oof["OneClassSVM_nu05_Calibrated"]["run_ids"])
    )
    print(f"\nSaved comprehensive unsupervised predictions cache to: {cache_path}")
    print("\nPhase 6 Unsupervised Model Training & Evaluation COMPLETE!")


if __name__ == "__main__":
    main()

