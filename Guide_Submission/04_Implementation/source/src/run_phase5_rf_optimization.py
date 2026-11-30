#!/usr/bin/env python3
"""
run_phase5_rf_optimization.py
-----------------------------
Controlled Random Forest Hyperparameter Optimization Experiment (Phase 5)
for Protocol B of the Hell Bridge Test Arena (HBTA) dataset.

Experimental Safeguards:
1. Strict preservation: Never modifies original baseline model, scaler, Digital Twin,
   or historical metrics under 05_Experimental_Results/Evaluation_Metrics/.
2. Locked Protocol B partition: 40 physical training runs (10,932 windows) /
   10 held-out test runs (1,370 windows).
3. Training-only grouped CV: StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
   grouped by physical run ID (test_id).
4. Leak-proof preprocessing: StandardScaler is encapsulated inside an sklearn Pipeline
   fitted strictly on each CV training fold (and then on all 40 training runs for final fit).
5. Clean class weighting: Tunes class_weight in ["balanced", "balanced_subsample"]
   without compounding with external sample_weight.
6. Single held-out evaluation: Evaluates the CV-selected best pipeline exactly once
   on the 10 held-out test runs.
"""

import os
import sys
import time
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    make_scorer,
)

# Project paths
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))
GUIDE_ROOT = os.path.abspath(os.path.join(SOURCE_DIR, "..", ".."))

sys.path.insert(0, os.path.join(SRC_DIR, "preprocessing"))
from data_loader import load_dataset_metadata, get_protocol_b_split, load_cached_dataset, DEFAULT_CACHE_DIR

# Output paths (strictly separate from baseline and Digital Twin)
RESULTS_DIR = os.path.join(GUIDE_ROOT, "05_Experimental_Results", "phase5_rf_optimization")
MODEL_OUTPUT_DIR = os.path.join(GUIDE_ROOT, "04_Implementation", "outputs", "phase5_rf_optimization")
BASELINE_METRICS_PATH = os.path.join(
    GUIDE_ROOT, "05_Experimental_Results", "Evaluation_Metrics", "phase2_rf_baseline", "rf_baseline_metrics.json"
)

RANDOM_STATE = 42
N_SPLITS = 5
N_ITER = 40


def healthy_fpr_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """False positive rate on Healthy class (class 0): FP / (TN + FP)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp = cm[0, 0], cm[0, 1]
    return float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0


def verify_and_load_data(cache_dir: str = None) -> dict:
    """Loads Protocol B data and performs strict integrity assertions."""
    if cache_dir is None:
        cache_dir = DEFAULT_CACHE_DIR

    df_meta = load_dataset_metadata()
    split_b = get_protocol_b_split(df_meta)
    train_runs = split_b["train_runs"]
    test_runs = split_b["test_runs"]

    assert len(train_runs) == 40, f"Expected 40 train runs, got {len(train_runs)}"
    assert len(test_runs) == 10, f"Expected 10 test runs, got {len(test_runs)}"
    assert set(train_runs).isdisjoint(set(test_runs)), "Run-level leakage between train and test!"

    train_cache = load_cached_dataset(cache_dir, stride_mode="train")
    test_cache = load_cached_dataset(cache_dir, stride_mode="test")

    train_mask = np.isin(train_cache["run_ids"], train_runs)
    test_mask = np.isin(test_cache["run_ids"], test_runs)

    X_train = train_cache["features"][train_mask]
    y_train = train_cache["binary_labels"][train_mask]
    g_train = train_cache["run_ids"][train_mask]

    X_test = test_cache["features"][test_mask]
    y_test = test_cache["binary_labels"][test_mask]
    g_test = test_cache["run_ids"][test_mask]

    assert X_train.shape == (10932, 288), f"Unexpected X_train shape: {X_train.shape}"
    assert X_test.shape == (1370, 288), f"Unexpected X_test shape: {X_test.shape}"
    assert len(np.unique(g_train)) == 40, f"Expected 40 unique train runs in cache, got {len(np.unique(g_train))}"
    assert len(np.unique(g_test)) == 10, f"Expected 10 unique test runs in cache, got {len(np.unique(g_test))}"
    assert set(g_train).isdisjoint(set(g_test)), "Cache run IDs overlap between train and test!"
    assert not np.isnan(X_train).any() and not np.isinf(X_train).any(), "NaN/Inf in X_train!"
    assert not np.isnan(X_test).any() and not np.isinf(X_test).any(), "NaN/Inf in X_test!"

    return {
        "df_meta": df_meta,
        "train_runs": train_runs,
        "test_runs": test_runs,
        "X_train": X_train,
        "y_train": y_train,
        "g_train": g_train,
        "X_test": X_test,
        "y_test": y_test,
        "g_test": g_test,
        "feature_names": train_cache["feature_names"].tolist(),
    }


def audit_grouped_cv_folds(sgkf: StratifiedGroupKFold, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> list:
    """Verifies zero run leakage and class representation across all CV folds."""
    fold_reports = []
    for fold_idx, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups=groups)):
        tr_runs = set(groups[tr_idx])
        va_runs = set(groups[va_idx])
        assert tr_runs.isdisjoint(va_runs), f"Fold {fold_idx} has overlapping run IDs!"

        y_tr_f, y_va_f = y[tr_idx], y[va_idx]
        tr_classes = np.unique(y_tr_f)
        va_classes = np.unique(y_va_f)
        if len(tr_classes) < 2 or len(va_classes) < 2:
            raise ValueError(
                f"Fold {fold_idx} is missing a class! train={tr_classes.tolist()}, val={va_classes.tolist()}"
            )

        va_run_labels = {r: int(y[groups == r][0]) for r in va_runs}
        fold_reports.append({
            "fold": fold_idx + 1,
            "n_train_windows": int(len(tr_idx)),
            "n_val_windows": int(len(va_idx)),
            "n_train_runs": int(len(tr_runs)),
            "n_val_runs": int(len(va_runs)),
            "val_healthy_runs": int(sum(1 for v in va_run_labels.values() if v == 0)),
            "val_damaged_runs": int(sum(1 for v in va_run_labels.values() if v == 1)),
            "val_healthy_windows": int(np.sum(y_va_f == 0)),
            "val_damaged_windows": int(np.sum(y_va_f == 1)),
        })
    return fold_reports


def benchmark_latency(pipeline: Pipeline, model_path: str, X_test: np.ndarray,
                      n_warmup: int = 100, n_single_trials: int = 500, n_batch_trials: int = 50) -> dict:
    """Benchmarks model loading, full-pipeline inference, and pure RF prediction latency."""
    load_times = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = joblib.load(model_path)
        load_times.append((time.perf_counter() - t0) * 1000.0)

    scaler = pipeline.named_steps["scaler"]
    rf = pipeline.named_steps["rf"]
    X_test_scaled = scaler.transform(X_test)

    # Warmup
    for i in range(min(n_warmup, len(X_test))):
        _ = pipeline.predict(X_test[i:i+1])
        _ = rf.predict(X_test_scaled[i:i+1])

    # 1. Full pipeline (StandardScaler + RF) single-window latency
    pipe_single = []
    for i in range(n_single_trials):
        sample = X_test[i % len(X_test): (i % len(X_test)) + 1]
        t0 = time.perf_counter()
        _ = pipeline.predict(sample)
        pipe_single.append((time.perf_counter() - t0) * 1000.0)

    # 2. Pure RF model single-window latency (pre-scaled input)
    rf_single = []
    for i in range(n_single_trials):
        sample = X_test_scaled[i % len(X_test_scaled): (i % len(X_test_scaled)) + 1]
        t0 = time.perf_counter()
        _ = rf.predict(sample)
        rf_single.append((time.perf_counter() - t0) * 1000.0)

    # 3. Batch latency (full 1,370-window test set)
    pipe_batch_tot, rf_batch_tot = [], []
    for _ in range(n_batch_trials):
        t0 = time.perf_counter()
        _ = pipeline.predict(X_test)
        pipe_batch_tot.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = rf.predict(X_test_scaled)
        rf_batch_tot.append((time.perf_counter() - t0) * 1000.0)

    size_bytes = os.path.getsize(model_path)

    def _stats(arr):
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean": float(np.mean(a)),
            "std": float(np.std(a)),
            "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)),
            "min": float(np.min(a)),
            "max": float(np.max(a)),
            "n_trials": int(len(a)),
        }

    return {
        "model_loading_time_ms": _stats(load_times),
        "pipeline_single_window_latency_ms": _stats(pipe_single),
        "rf_model_single_window_latency_ms": _stats(rf_single),
        "pipeline_batch_latency": {
            "batch_size": int(len(X_test)),
            "total_ms_mean": float(np.mean(pipe_batch_tot)),
            "total_ms_median": float(np.median(pipe_batch_tot)),
            "per_sample_ms_mean": float(np.mean(pipe_batch_tot) / len(X_test)),
            "per_sample_ms_median": float(np.median(pipe_batch_tot) / len(X_test)),
            "n_trials": int(n_batch_trials),
        },
        "rf_model_batch_latency": {
            "batch_size": int(len(X_test)),
            "total_ms_mean": float(np.mean(rf_batch_tot)),
            "total_ms_median": float(np.median(rf_batch_tot)),
            "per_sample_ms_mean": float(np.mean(rf_batch_tot) / len(X_test)),
            "per_sample_ms_median": float(np.median(rf_batch_tot) / len(X_test)),
            "n_trials": int(n_batch_trials),
        },
        "artifact_size": {
            "bytes": int(size_bytes),
            "megabytes": float(size_bytes / (1024 * 1024)),
        },
    }


def evaluate_test_set(pipeline: Pipeline, X_test: np.ndarray, y_test: np.ndarray,
                      g_test: np.ndarray, df_meta: pd.DataFrame) -> dict:
    """Computes window-level, run-level, and confounder metrics on the held-out test set."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    acc = float(accuracy_score(y_test, y_pred))
    prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    prec_cls = precision_score(y_test, y_pred, labels=[0, 1], average=None, zero_division=0)
    rec_cls = recall_score(y_test, y_pred, labels=[0, 1], average=None, zero_division=0)
    f1_cls = f1_score(y_test, y_pred, labels=[0, 1], average=None, zero_division=0)

    healthy_fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
    damaged_fnr = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_test, y_prob))
    pr_auc = float(average_precision_score(y_test, y_prob))

    # Run-level majority vote
    unique_runs = np.unique(g_test)
    r_true, r_pred = [], []
    for r in unique_runs:
        m = (g_test == r)
        r_true.append(int(y_test[m][0]))
        r_pred.append(int(np.bincount(y_pred[m], minlength=2).argmax()))
    r_true = np.array(r_true)
    r_pred = np.array(r_pred)
    cm_run = confusion_matrix(r_true, r_pred, labels=[0, 1])

    # Confounder audit
    tp_map = dict(zip(df_meta["test_id"], df_meta["train_passing"]))
    train_flags = np.array([tp_map.get(r, "No") for r in g_test])
    h_quiet = (y_test == 0) & (train_flags == "No")
    h_train = (y_test == 0) & (train_flags == "Yes")
    d_quiet = (y_test == 1) & (train_flags == "No")
    d_train = (y_test == 1) & (train_flags == "Yes")

    return {
        "window_metrics": {
            "accuracy": acc,
            "macro_precision": prec_macro,
            "macro_recall": rec_macro,
            "macro_f1": f1_macro,
            "weighted_f1": f1_weighted,
            "healthy_recall_tnr": float(rec_cls[0]),
            "damaged_recall_tpr": float(rec_cls[1]),
            "healthy_fpr": healthy_fpr,
            "damaged_fnr": damaged_fnr,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "class_metrics": {
                "healthy_class_0": {
                    "precision": float(prec_cls[0]),
                    "recall": float(rec_cls[0]),
                    "f1": float(f1_cls[0]),
                    "support": int(tn + fp),
                },
                "damaged_class_1": {
                    "precision": float(prec_cls[1]),
                    "recall": float(rec_cls[1]),
                    "f1": float(f1_cls[1]),
                    "support": int(tp + fn),
                },
            },
            "confusion_matrix": {
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp,
                "matrix_raw": cm.tolist(),
            },
            "n_samples": int(len(y_test)),
        },
        "run_metrics": {
            "accuracy": float(accuracy_score(r_true, r_pred)),
            "macro_f1": float(f1_score(r_true, r_pred, average="macro", zero_division=0)),
            "confusion_matrix": cm_run.tolist(),
            "n_runs": int(len(unique_runs)),
        },
        "confounder_audit": {
            "fpr_healthy_quiet": float(np.mean(y_pred[h_quiet] == 1)) if np.any(h_quiet) else 0.0,
            "fpr_healthy_train": float(np.mean(y_pred[h_train] == 1)) if np.any(h_train) else 0.0,
            "recall_damaged_quiet": float(np.mean(y_pred[d_quiet] == 1)) if np.any(d_quiet) else 0.0,
            "recall_damaged_train": float(np.mean(y_pred[d_train] == 1)) if np.any(d_train) else 0.0,
        },
    }


def plot_confusion_matrices(cm_baseline: np.ndarray, cm_optimized: np.ndarray, out_path: str) -> None:
    """Plots side-by-side confusion matrices for Original RF Baseline vs Optimized RF."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=200)
    labels = ["Healthy (0)", "Damaged (1)"]

    configs = [
        ("Original RF Baseline\n(n_estimators=300, compounded weights)", cm_baseline, axes[0]),
        ("Optimized RF (CV-Selected)\n(StandardScaler + RF Pipeline)", cm_optimized, axes[1]),
    ]

    for title, cm, ax in configs:
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.set_yticklabels(labels, fontsize=9.5)
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("True Label", fontsize=10)

        thresh = cm.max() / 2.0
        row_sums = cm.sum(axis=1, keepdims=True)
        for i in range(2):
            for j in range(2):
                pct = (cm[i, j] / row_sums[i, 0]) * 100.0 if row_sums[i, 0] > 0 else 0.0
                ax.text(
                    j, i, f"{cm[i, j]}\n({pct:.1f}%)",
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=10.5, fontweight="bold",
                )

    fig.suptitle("Protocol B Held-Out Test Confusion Matrices (N = 1,370 windows, 10 runs)",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

    print("=== Phase 5: Controlled Random Forest Hyperparameter Optimization ===")
    data = verify_and_load_data()
    X_train, y_train, g_train = data["X_train"], data["y_train"], data["g_train"]
    X_test, y_test, g_test = data["X_test"], data["y_test"], data["g_test"]
    print(f"Verified Train: {X_train.shape} (40 runs) | Test: {X_test.shape} (10 runs)")

    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    fold_audit = audit_grouped_cv_folds(sgkf, X_train, y_train, g_train)
    print(f"Grouped CV Audit PASSED across {N_SPLITS} folds.")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
    ])

    param_distributions = {
        "rf__n_estimators": [100, 200, 300, 500],
        "rf__max_depth": [None, 10, 20, 30],
        "rf__min_samples_split": [2, 5, 10],
        "rf__min_samples_leaf": [1, 2, 4],
        "rf__max_features": ["sqrt", "log2"],
        "rf__class_weight": ["balanced", "balanced_subsample"],
    }

    scoring = {
        "f1_macro": "f1_macro",
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "healthy_recall": make_scorer(recall_score, pos_label=0, zero_division=0),
        "damaged_recall": make_scorer(recall_score, pos_label=1, zero_division=0),
        "healthy_fpr": make_scorer(healthy_fpr_score),
        "roc_auc": "roc_auc",
    }

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=N_ITER,
        scoring=scoring,
        refit="f1_macro",
        cv=sgkf,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        return_train_score=True,
        verbose=1,
    )

    t0_search = time.perf_counter()
    search.fit(X_train, y_train, groups=g_train)
    total_search_time_sec = time.perf_counter() - t0_search

    # Explicitly time a clean final fit on all 40 training runs for exact training time measurement
    best_params_clean = {k.replace("rf__", ""): v for k, v in search.best_params_.items()}
    final_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(**best_params_clean, random_state=RANDOM_STATE, n_jobs=-1)),
    ])
    t0_fit = time.perf_counter()
    final_pipeline.fit(X_train, y_train)
    final_train_time_sec = time.perf_counter() - t0_fit

    # Save CV results CSV
    cv_df = pd.DataFrame(search.cv_results_)
    cv_csv_path = os.path.join(RESULTS_DIR, "cv_results.csv")
    cv_df.to_csv(cv_csv_path, index=False)

    # Save best parameters JSON
    best_params_payload = {
        "experiment": "Phase 5 Controlled Random Forest Hyperparameter Optimization",
        "selection_metric": "mean_test_f1_macro",
        "cv_strategy": f"StratifiedGroupKFold(n_splits={N_SPLITS}, shuffle=True, random_state={RANDOM_STATE})",
        "n_iter": N_ITER,
        "random_state": RANDOM_STATE,
        "class_weighting_note": (
            "Optimized RF uses RandomForestClassifier(class_weight=...) without external sample_weight, "
            "unlike the original baseline which compounded class_weight='balanced' with inverse-frequency sample_weight."
        ),
        "best_index": int(search.best_index_),
        "best_cv_macro_f1": float(search.best_score_),
        "best_pipeline_params": search.best_params_,
        "best_rf_params": best_params_clean,
    }
    with open(os.path.join(RESULTS_DIR, "best_parameters.json"), "w") as f:
        json.dump(best_params_payload, f, indent=2)

    # Build validation summary JSON
    best_idx = int(search.best_index_)
    cv_res = search.cv_results_
    metrics_keys = ["f1_macro", "accuracy", "precision_macro", "recall_macro",
                    "healthy_recall", "damaged_recall", "healthy_fpr", "roc_auc"]
    best_cv_metrics = {}
    for mk in metrics_keys:
        fold_vals = [float(cv_res[f"split{i}_test_{mk}"][best_idx]) for i in range(N_SPLITS)]
        best_cv_metrics[mk] = {
            "mean": float(cv_res[f"mean_test_{mk}"][best_idx]),
            "std": float(cv_res[f"std_test_{mk}"][best_idx]),
            "per_fold": fold_vals,
        }

    validation_summary = {
        "cv_strategy": f"StratifiedGroupKFold(n_splits={N_SPLITS}, shuffle=True, random_state={RANDOM_STATE})",
        "total_search_time_sec": float(total_search_time_sec),
        "n_candidates_evaluated": N_ITER,
        "fold_distribution": fold_audit,
        "best_candidate": {
            "best_index": best_idx,
            "params": best_params_clean,
            "mean_fit_time_sec": float(cv_res["mean_fit_time"][best_idx]),
            "std_fit_time_sec": float(cv_res["std_fit_time"][best_idx]),
            "metrics": best_cv_metrics,
        },
    }
    with open(os.path.join(RESULTS_DIR, "validation_summary.json"), "w") as f:
        json.dump(validation_summary, f, indent=2)

    # Save optimized pipeline artifact (StandardScaler is inside the Pipeline)
    model_path = os.path.join(MODEL_OUTPUT_DIR, "rf_optimized_protocol_b.joblib")
    joblib.dump(final_pipeline, model_path)

    # Single independent evaluation on held-out test set
    test_eval = evaluate_test_set(final_pipeline, X_test, y_test, g_test, data["df_meta"])
    latency_bench = benchmark_latency(final_pipeline, model_path, X_test)

    with open(BASELINE_METRICS_PATH, "r") as f:
        baseline_json = json.load(f)
    base_cb = baseline_json["RandomForest_ClassBalanced"]

    final_test_metrics = {
        "experiment": "Phase 5 Controlled Random Forest Optimization - Independent Test Evaluation",
        "partition": {
            "n_train_runs": 40,
            "n_test_runs": 10,
            "n_train_windows": 10932,
            "n_test_windows": 1370,
            "n_features": 288,
        },
        "optimized_rf": {
            "best_params": best_params_clean,
            "training_time_sec": float(final_train_time_sec),
            "scaler_inside_pipeline": True,
            "model_artifact_path": os.path.relpath(model_path, GUIDE_ROOT),
            **test_eval,
            "computational_performance": latency_bench,
        },
        "baseline_rf_reference": {
            "model_name": "RandomForest_ClassBalanced",
            "source_file": os.path.relpath(BASELINE_METRICS_PATH, GUIDE_ROOT),
            "window_metrics": base_cb["window_metrics"],
            "computational_performance": base_cb["computational_performance"],
        },
    }
    with open(os.path.join(RESULTS_DIR, "final_test_metrics.json"), "w") as f:
        json.dump(final_test_metrics, f, indent=2)

    # Plot confusion matrix comparison
    cm_base = np.array(base_cb["window_metrics"]["confusion_matrix"]["matrix_raw"])
    cm_opt = np.array(test_eval["window_metrics"]["confusion_matrix"]["matrix_raw"])
    plot_confusion_matrices(cm_base, cm_opt, os.path.join(RESULTS_DIR, "confusion_matrix.png"))

    wm = test_eval["window_metrics"]
    print("\n=== Independent Test Results (Optimized RF) ===")
    print(f"Best CV Macro-F1: {search.best_score_*100:.2f}% (+/- {best_cv_metrics['f1_macro']['std']*100:.2f}%)")
    print(f"Test Accuracy:    {wm['accuracy']*100:.2f}% (Baseline: {base_cb['window_metrics']['accuracy']*100:.2f}%)")
    print(f"Test Macro-F1:    {wm['macro_f1']*100:.2f}% (Baseline: {base_cb['window_metrics']['macro_f1']*100:.2f}%)")
    print(f"Healthy Recall:   {wm['healthy_recall_tnr']*100:.2f}% (Baseline: {base_cb['window_metrics']['class_metrics']['healthy_class_0']['recall']*100:.2f}%)")
    print(f"Damaged Recall:   {wm['damaged_recall_tpr']*100:.2f}% (Baseline: {base_cb['window_metrics']['class_metrics']['damaged_class_1']['recall']*100:.2f}%)")
    print(f"Healthy FPR:      {wm['healthy_fpr']*100:.2f}% (Baseline: {base_cb['window_metrics']['fpr']*100:.2f}%)")
    print(f"ROC-AUC:          {wm['roc_auc']:.4f} (Baseline: {base_cb['window_metrics']['roc_auc']:.4f})")
    print(f"Confusion Matrix: TN={wm['confusion_matrix']['TN']}, FP={wm['confusion_matrix']['FP']}, FN={wm['confusion_matrix']['FN']}, TP={wm['confusion_matrix']['TP']}")
    print("All artifacts saved successfully.")


if __name__ == "__main__":
    main()

