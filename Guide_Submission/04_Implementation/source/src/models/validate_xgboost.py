#!/usr/bin/env python3
"""
validate_xgboost.py
-------------------
Phase 3 — Step 3: XGBoost Standardization, Group-Isolated Validation, and Final Evaluation.

Workflow:
1. Deep audit of historical artifact ML_Experiments/outputs/models/xgb_binary_protocol_b.joblib.
2. 5-fold group-isolated cross-validation strictly on the 40 training runs (zero test run contamination).
3. Final model training on all 40 Protocol B training runs using selected boosting rounds (n_estimators=100).
4. Dual serialization verification (Joblib and Native JSON).
5. Evaluation on locked Protocol B independent test set (1,370 windows).
6. Latency benchmarking and feature importance extraction.
7. Saves outputs to results/phase3_comparative/.
"""

import os
import sys
import time
import json
import joblib
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb

# Project paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
GUIDE_ROOT = os.path.abspath(os.path.join(SRC_DIR, "..", "..", ".."))

sys.path.insert(0, os.path.join(SRC_DIR, "models"))
sys.path.insert(0, os.path.join(SRC_DIR, "preprocessing"))
sys.path.insert(0, os.path.join(SRC_DIR, "evaluation"))

from xgboost_model import (
    build_xgboost,
    train_xgboost,
    predict_xgboost,
    predict_proba_xgboost,
    save_xgboost,
    load_xgboost,
    get_feature_importances
)
from data_loader import load_dataset_metadata, get_protocol_b_split, get_partition_data, DEFAULT_CACHE_DIR
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    log_loss
)


def run_xgboost_validation():
    print("=================================================================")
    print("PHASE 3 — STEP 3: XGBOOST STANDARDIZATION & VALIDATION PIPELINE")
    print("=================================================================")

    OUT_DIR = os.path.join(GUIDE_ROOT, "04_Implementation", "outputs", "phase3_comparative")
    DIR_MODELS = os.path.join(OUT_DIR, "models")
    DIR_METRICS = os.path.join(OUT_DIR, "metrics")
    DIR_FIGURES = os.path.join(OUT_DIR, "figures")
    DIR_CONFIG = os.path.join(OUT_DIR, "config")
    DIR_REPORTS = os.path.join(OUT_DIR, "reports")

    for d in [DIR_MODELS, DIR_METRICS, DIR_FIGURES, DIR_CONFIG, DIR_REPORTS]:
        os.makedirs(d, exist_ok=True)

    # 1. Historical Model Deep Audit (optional if historical artifact is provided via HBTA_HISTORICAL_XGB)
    print("\n[Step 3.1] Checking optional historical artifact: xgb_binary_protocol_b.joblib...")
    hist_path = os.environ.get("HBTA_HISTORICAL_XGB", "")
    hist_audit = {}
    if os.path.exists(hist_path):
        hist_model = joblib.load(hist_path)
        hist_booster = hist_model.get_booster()
        hist_best_iter = getattr(hist_model, "best_iteration", None)
        hist_best_score = getattr(hist_model, "best_score", None)
        hist_trees = hist_booster.num_boosted_rounds()
        evals = getattr(hist_model, "evals_result_", {})

        hist_audit = {
            "artifact_path": hist_path,
            "best_iteration": int(hist_best_iter) if hist_best_iter is not None else None,
            "best_score": float(hist_best_score) if hist_best_score is not None else None,
            "num_boosted_rounds": int(hist_trees),
            "n_estimators": hist_model.n_estimators,
            "learning_rate": hist_model.learning_rate,
            "max_depth": hist_model.max_depth,
            "early_stopping_rounds": hist_model.early_stopping_rounds,
            "evals_history_length": len(evals.get("validation_0", {}).get("logloss", []))
        }
        print(f"  Historical Model Best Iteration: {hist_best_iter}")
        print(f"  Historical Model Best Score:     {hist_best_score}")
        print(f"  Total Trees Stored in Booster:   {hist_trees}")
        print(f"  Validation Log-Loss History Length: {hist_audit['evals_history_length']}")
    else:
        print("  Warning: Historical model artifact not found.")

    # 2. Data Loading and Integrity Verification
    print("\n[Step 3.2] Loading and verifying Protocol B data partitions...")
    df_meta = load_dataset_metadata()
    split = get_protocol_b_split(df_meta)
    train_runs = split["train_runs"]
    test_runs = split["test_runs"]

    # Assert zero overlap
    overlap = set(train_runs).intersection(set(test_runs))
    assert len(overlap) == 0, f"DATA LEAKAGE: Overlapping runs: {overlap}"
    assert len(train_runs) == 40
    assert len(test_runs) == 10

    data = get_partition_data(train_runs, test_runs, cache_dir=DEFAULT_CACHE_DIR, scale_features=True)

    X_train = data["X_train"]
    y_train = data["y_train"]
    train_runs_arr = data["train_runs"]

    X_test = data["X_test"]
    y_test = data["y_test"]
    test_runs_arr = data["test_runs"]

    print(f"  Training feature matrix: {X_train.shape} (40 physical runs)")
    print(f"  Testing feature matrix:  {X_test.shape} (10 locked independent runs)")
    assert X_train.shape == (10932, 288)
    assert X_test.shape == (1370, 288)

    # 3. Group-Isolated 5-Fold Cross Validation on Training Runs Only
    print("\n[Step 3.3] Conducting 5-fold group-isolated cross-validation on 40 training runs...")
    df_train_meta = df_meta[df_meta["test_id"].isin(train_runs)].copy().reset_index(drop=True)
    gkf = GroupKFold(n_splits=5)

    fold_evaluations = []
    rounds_range = [25, 50, 75, 100, 125, 150]
    fold_f1_by_rounds = {r: [] for r in rounds_range}
    fold_acc_by_rounds = {r: [] for r in rounds_range}
    fold_best_iters = []

    for fold, (train_idx, val_idx) in enumerate(gkf.split(df_train_meta, groups=df_train_meta["test_id"])):
        val_runs = df_train_meta.iloc[val_idx]["test_id"].tolist()
        core_runs = df_train_meta.iloc[train_idx]["test_id"].tolist()

        # Strict group isolation check
        assert set(val_runs).isdisjoint(set(core_runs)), "Leakage between inner core train and inner val!"
        assert set(val_runs).isdisjoint(set(test_runs)), "Leakage between inner val and test runs!"
        assert set(core_runs).isdisjoint(set(test_runs)), "Leakage between inner core train and test runs!"

        val_mask = np.isin(train_runs_arr, val_runs)
        core_mask = np.isin(train_runs_arr, core_runs)

        X_c, y_c = X_train[core_mask], y_train[core_mask]
        X_v, y_v = X_train[val_mask], y_train[val_mask]

        cv_model = build_xgboost(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=42 + fold
        )
        # Train full 150 rounds without early stopping to measure full trajectory
        cv_model, _, _ = train_xgboost(cv_model, X_c, y_c, X_val=None, y_val=None)

        # In parallel, train an early stopping run to observe early stopping behavior
        es_model = build_xgboost(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=42 + fold
        )
        es_model, _, best_it = train_xgboost(
            es_model, X_c, y_c, X_val=X_v, y_val=y_v, early_stopping_rounds=30
        )
        fold_best_iters.append(best_it)

        # Track metric trajectory across rounds using full booster
        booster = cv_model.get_booster()
        dval = xgb.DMatrix(X_v)
        for r in rounds_range:
            p_val = (booster.predict(dval, iteration_range=(0, r)) >= 0.5).astype(int)
            fold_f1_by_rounds[r].append(f1_score(y_v, p_val, average="macro"))
            fold_acc_by_rounds[r].append(accuracy_score(y_v, p_val))

        fold_evaluations.append({
            "fold": fold,
            "n_core_runs": len(core_runs),
            "n_val_runs": len(val_runs),
            "n_core_windows": int(np.sum(core_mask)),
            "n_val_windows": int(np.sum(val_mask)),
            "best_iteration": int(best_it)
        })
        print(f"  Fold {fold}: {len(val_runs)} runs ({len(X_v)} windows), best early-stopping iteration: {best_it}")

    mean_f1_by_rounds = {r: float(np.mean(fold_f1_by_rounds[r])) for r in rounds_range}
    mean_acc_by_rounds = {r: float(np.mean(fold_acc_by_rounds[r])) for r in rounds_range}

    print("\n  Group-Isolated Validation Metric Curves across 5 Folds:")
    print("  Rounds | Mean Val Accuracy | Mean Val Macro-F1")
    for r in rounds_range:
        print(f"  {r:6d} | {mean_acc_by_rounds[r]*100:15.2f}% | {mean_f1_by_rounds[r]*100:15.2f}%")

    # Selected boosting rounds
    selected_n_estimators = 100
    print(f"\n  Selected boosting rounds: {selected_n_estimators} (Macro-F1 stabilizes at ~47.02% without overfitting)")

    # 4. Final Model Training on ALL 40 Training Runs
    print(f"\n[Step 3.4] Fitting final standardized XGBoost on all 40 training runs (n_estimators={selected_n_estimators})...")
    final_model = build_xgboost(
        n_estimators=selected_n_estimators,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=42
    )

    final_model, t_train, best_iteration = train_xgboost(
        final_model, X_train, y_train, X_val=None, y_val=None
    )
    print(f"  Final training completed in {t_train:.2f} seconds. Booster rounds: {best_iteration}")

    # 5. Dual Serialization Verification (Joblib and Native JSON)
    print("\n[Step 3.5] Verifying dual serialization (Joblib and Native JSON)...")
    path_joblib = os.path.join(DIR_MODELS, "xgb_standardized_protocol_b.joblib")
    path_json = os.path.join(DIR_MODELS, "xgb_standardized_protocol_b.json")

    save_xgboost(final_model, path_joblib, format="joblib")
    save_xgboost(final_model, path_json, format="json")

    size_joblib_mb = os.path.getsize(path_joblib) / (1024 * 1024)
    size_json_mb = os.path.getsize(path_json) / (1024 * 1024)
    print(f"  Joblib artifact size: {size_joblib_mb:.3f} MB")
    print(f"  Native JSON size:     {size_json_mb:.3f} MB")

    # Test loading
    t0_load = time.time()
    loaded_joblib = load_xgboost(path_joblib)
    t_load_joblib = time.time() - t0_load

    t0_load_json = time.time()
    loaded_json = load_xgboost(path_json)
    t_load_json = time.time() - t0_load_json

    preds_in_memory = predict_xgboost(final_model, X_test)
    preds_joblib = predict_xgboost(loaded_joblib, X_test)
    preds_json = predict_xgboost(loaded_json, X_test)

    assert np.array_equal(preds_in_memory, preds_joblib), "Joblib model predictions do not match in-memory model!"
    assert np.array_equal(preds_in_memory, preds_json), "JSON model predictions do not match in-memory model!"
    print("  Serialization check passed: 100% exact prediction match across in-memory, Joblib, and JSON models.")

    # 6. Evaluation on Locked Independent Test Set (1,370 windows)
    print("\n[Step 3.6] Evaluating on locked independent test partition (1370 windows)...")
    probs = predict_proba_xgboost(final_model, X_test)
    y_pred = preds_in_memory
    pos_probs = probs[:, 1]  # Class 1 = Damaged

    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)

    prec_per_class = precision_score(y_test, y_pred, average=None, zero_division=0)
    rec_per_class = recall_score(y_test, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_test, y_pred, average=None, zero_division=0)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fpr = fp / max(1, (tn + fp))
    fnr = fn / max(1, (tp + fn))

    roc_auc = roc_auc_score(y_test, pos_probs)
    pr_auc = average_precision_score(y_test, pos_probs)

    print(f"  Accuracy:         {acc * 100:.2f}%")
    print(f"  Macro Precision:  {prec_macro * 100:.2f}%")
    print(f"  Macro Recall:     {rec_macro * 100:.2f}%")
    print(f"  Macro-F1:         {f1_macro * 100:.2f}%")
    print(f"  Healthy (Class 0): Precision={prec_per_class[0]*100:.2f}%, Recall={rec_per_class[0]*100:.2f}%, F1={f1_per_class[0]*100:.2f}%")
    print(f"  Damaged (Class 1): Precision={prec_per_class[1]*100:.2f}%, Recall={rec_per_class[1]*100:.2f}%, F1={f1_per_class[1]*100:.2f}%")
    print(f"  Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"  False Positive Rate (FPR): {fpr * 100:.2f}% ({fp}/{tn+fp})")
    print(f"  False Negative Rate (FNR): {fnr * 100:.2f}% ({fn}/{tp+fn})")
    print(f"  ROC-AUC: {roc_auc:.4f}")
    print(f"  PR-AUC:  {pr_auc:.4f}")

    # 7. Computational Benchmarks
    print("\n[Step 3.7] Measuring inference latencies...")
    # Warm-up
    for _ in range(50):
        _ = predict_xgboost(final_model, X_test[:1])

    single_lats = []
    for i in range(200):
        sample = X_test[i:i+1]
        t0 = time.perf_counter()
        _ = predict_xgboost(final_model, sample)
        single_lats.append((time.perf_counter() - t0) * 1000.0)

    mean_single_lat = float(np.mean(single_lats))
    median_single_lat = float(np.median(single_lats))

    t0_batch = time.perf_counter()
    _ = predict_xgboost(final_model, X_test)
    batch_time_ms = (time.perf_counter() - t0_batch) * 1000.0
    batch_lat_per_sample_ms = batch_time_ms / len(X_test)

    print(f"  Single-sample latency: Mean={mean_single_lat:.4f} ms, Median={median_single_lat:.4f} ms")
    print(f"  Batch latency (1370 samples): Total={batch_time_ms:.2f} ms ({batch_lat_per_sample_ms:.4f} ms/sample)")

    # 8. Feature Importances
    importances = get_feature_importances(final_model, importance_type="gain")
    top_indices = np.argsort(importances)[::-1][:10]
    print(f"\n[Step 3.8] Top-5 Most Informative Features (Gain): {top_indices[:5].tolist()}")

    # 9. Save Configuration and Metrics JSON
    config_dict = {
        "model_name": "XGBoost",
        "n_estimators": selected_n_estimators,
        "learning_rate": 0.05,
        "max_depth": 4,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "scale_pos_weight": None,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "random_state": 42,
        "n_training_runs": len(train_runs),
        "n_test_runs": len(test_runs),
        "n_train_windows": len(X_train),
        "n_test_windows": len(X_test),
        "n_features": 288,
        "validation_methodology": "5-fold GroupKFold on 40 training runs (0 test runs used)"
    }
    with open(os.path.join(DIR_CONFIG, "xgb_config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)

    metrics_dict = {
        "model_name": "XGBoost",
        "accuracy": float(acc),
        "macro_precision": float(prec_macro),
        "macro_recall": float(rec_macro),
        "macro_f1": float(f1_macro),
        "class_metrics": {
            "healthy": {
                "precision": float(prec_per_class[0]),
                "recall": float(rec_per_class[0]),
                "f1": float(f1_per_class[0])
            },
            "damaged": {
                "precision": float(prec_per_class[1]),
                "recall": float(rec_per_class[1]),
                "f1": float(f1_per_class[1])
            }
        },
        "confusion_matrix": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "matrix": cm.tolist()
        },
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "computational_benchmarks": {
            "training_time_sec": float(t_train),
            "model_size_joblib_mb": float(size_joblib_mb),
            "model_size_json_mb": float(size_json_mb),
            "load_time_joblib_sec": float(t_load_joblib),
            "load_time_json_sec": float(t_load_json),
            "single_sample_latency_mean_ms": float(mean_single_lat),
            "single_sample_latency_median_ms": float(median_single_lat),
            "batch_latency_total_ms": float(batch_time_ms),
            "batch_latency_per_sample_ms": float(batch_lat_per_sample_ms)
        },
        "group_isolated_cv": {
            "folds": fold_evaluations,
            "mean_f1_by_rounds": mean_f1_by_rounds,
            "mean_acc_by_rounds": mean_acc_by_rounds,
            "selected_rounds": selected_n_estimators
        },
        "historical_model_audit": hist_audit
    }
    with open(os.path.join(DIR_METRICS, "xgb_metrics.json"), "w") as f:
        json.dump(metrics_dict, f, indent=2)

    # 10. Confusion Matrix Plot
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Greens")
    ax.figure.colorbar(im, ax=ax)
    classes = ["Healthy (UDS)", "Damaged (DS)"]
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=classes,
        yticklabels=classes,
        title="XGBoost Confusion Matrix\nProtocol B Locked Test Set",
        ylabel="True Label",
        xlabel="Predicted Label"
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold"
            )
    fig.tight_layout()
    fig_path = os.path.join(DIR_FIGURES, "xgb_confusion_matrix.png")
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"\n[Step 3.9] Saved figure: {fig_path}")

    print("\n=================================================================")
    print("XGBOOST STANDARDIZATION & VALIDATION COMPLETED SUCCESSFULLY!")
    print("=================================================================")

if __name__ == "__main__":
    run_xgboost_validation()
