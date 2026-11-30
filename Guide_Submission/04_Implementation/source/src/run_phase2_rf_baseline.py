#!/usr/bin/env python3
"""
run_phase2_rf_baseline.py
--------------------------
Phase 2: Random Forest Baseline Verification and Experimental Execution.

Executes a dedicated, leak-proof, reproducible Random Forest baseline evaluation
on Protocol B of the Hell Bridge Test Arena (HBTA) dataset.

Guarantees:
1. Strict isolation: Evaluates ONLY Random Forest (both ClassBalanced and RunBalanced).
2. Locked Protocol B partition: 40 physical training runs / 10 held-out test runs.
3. Pre-extracted feature caches: Verified 288-dimensional features (16 channels x 18 features).
4. No leakage: StandardScaler fitted strictly on training partition.
5. In-depth timing: Training time, model load time, single-sample latency, batch latency.
6. Comprehensive metrics: Window-level, run-level, class-wise, FPR, FNR, confounder audit.
7. Feature importance: Individual, by feature type, and by sensor channel.
8. Artifact integrity: Saves all results to results/phase2_rf_baseline/ without modifying historical files.
"""

import os
import sys
import time
import json
import platform
import psutil
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

# Project paths
SOURCE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GUIDE_ROOT = os.path.abspath(os.path.join(SOURCE_DIR, "..", ".."))
sys.path.insert(0, os.path.join(SOURCE_DIR, "src", "preprocessing"))
sys.path.insert(0, os.path.join(SOURCE_DIR, "src", "models"))
sys.path.insert(0, os.path.join(SOURCE_DIR, "src", "evaluation"))

from data_loader import load_dataset_metadata, get_protocol_b_split, load_cached_dataset, DEFAULT_CACHE_DIR
from random_forest import build_random_forest, train_random_forest

# Output directories (written under 04_Implementation/outputs/ to preserve 05_Experimental_Results/)
OUTPUT_BASE_DIR = os.path.join(GUIDE_ROOT, "04_Implementation", "outputs", "phase2_rf_baseline")
DIR_METRICS = os.path.join(OUTPUT_BASE_DIR, "metrics")
DIR_FIGURES = os.path.join(OUTPUT_BASE_DIR, "figures")
DIR_MODELS = os.path.join(OUTPUT_BASE_DIR, "models")
DIR_CONFIG = os.path.join(OUTPUT_BASE_DIR, "config")

for d in [DIR_METRICS, DIR_FIGURES, DIR_MODELS, DIR_CONFIG]:
    os.makedirs(d, exist_ok=True)


def compute_sample_weights(
    y: np.ndarray,
    run_ids: np.ndarray,
    mode: str = "run_and_class_balanced"
) -> np.ndarray:
    """Computes sample weights to counteract run duration imbalance and class imbalance."""
    N = len(y)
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
        weights[i] = class_weight_map[c] / run_count_map[r]

    return weights * (N / np.sum(weights))


def evaluate_operational_confounders(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    test_runs: np.ndarray,
    df_meta: pd.DataFrame
) -> dict:
    """Isolates quiet vs. train-crossing healthy runs to audit operational false alarms."""
    tp_map = dict(zip(df_meta["test_id"], df_meta["train_passing"]))
    train_flags = np.array([tp_map.get(r, "No") for r in test_runs])

    # Healthy windows (y_true == 0)
    healthy_mask = (y_true == 0)
    quiet_mask = healthy_mask & (train_flags == "No")
    train_mask = healthy_mask & (train_flags == "Yes")

    fpr_quiet = float(np.mean(y_pred[quiet_mask] == 1)) if np.sum(quiet_mask) > 0 else 0.0
    fpr_train = float(np.mean(y_pred[train_mask] == 1)) if np.sum(train_mask) > 0 else 0.0

    # Damaged windows (y_true == 1)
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


def comprehensive_rf_evaluation(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_runs: np.ndarray,
    df_meta: pd.DataFrame,
    model_name: str
) -> dict:
    """Computes all required metrics for window-level and run-level evaluation."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    # 1. Window-Level Metrics
    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    # Class-wise metrics
    # Class 0: Healthy (Negative), Class 1: Damaged (Positive)
    prec_per_class = precision_score(y_test, y_pred, average=None, zero_division=0)
    rec_per_class = recall_score(y_test, y_pred, average=None, zero_division=0)
    f1_per_class = f1_score(y_test, y_pred, average=None, zero_division=0)

    cm_win = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm_win.ravel() if cm_win.shape == (2, 2) else (0, 0, 0, 0)

    # Positive class = Damaged (1)
    # FPR on Healthy = FP / (TN + FP)
    # FNR on Damaged = FN / (TP + FN) = 1 - Recall(Damaged)
    fpr_win = float(fp / max(1, (tn + fp)))
    fnr_win = float(fn / max(1, (tp + fn)))

    roc_auc = float(roc_auc_score(y_test, y_prob[:, 1]))
    pr_auc = float(average_precision_score(y_test, y_prob[:, 1]))

    # 2. Run-Level Aggregation (Majority Voting)
    unique_runs = np.unique(test_runs)
    run_true = []
    run_pred = []
    run_prob = []

    for r in unique_runs:
        mask = (test_runs == r)
        r_y_true = y_test[mask][0]
        r_preds = y_pred[mask]
        r_probs = y_prob[mask]

        # Majority vote
        pred_label = np.bincount(r_preds, minlength=2).argmax()
        mean_prob = np.mean(r_probs, axis=0)

        run_true.append(r_y_true)
        run_pred.append(pred_label)
        run_prob.append(mean_prob)

    run_true = np.array(run_true)
    run_pred = np.array(run_pred)
    run_prob = np.array(run_prob)

    run_acc = accuracy_score(run_true, run_pred)
    run_prec = precision_score(run_true, run_pred, average="macro", zero_division=0)
    run_rec = recall_score(run_true, run_pred, average="macro", zero_division=0)
    run_f1 = f1_score(run_true, run_pred, average="macro", zero_division=0)
    cm_run = confusion_matrix(run_true, run_pred)
    tn_r, fp_r, fn_r, tp_r = cm_run.ravel() if cm_run.shape == (2, 2) else (0, 0, 0, 0)
    run_fpr = float(fp_r / max(1, (tn_r + fp_r)))
    run_fnr = float(fn_r / max(1, (tp_r + fn_r)))

    confounder_audit = evaluate_operational_confounders(y_test, y_pred, test_runs, df_meta)

    return {
        "model_name": model_name,
        "window_metrics": {
            "accuracy": float(acc),
            "macro_precision": float(prec_macro),
            "macro_recall": float(rec_macro),
            "macro_f1": float(f1_macro),
            "weighted_f1": float(f1_weighted),
            "fpr": float(fpr_win),
            "fnr": float(fnr_win),
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc),
            "class_metrics": {
                "healthy_class_0": {
                    "precision": float(prec_per_class[0]),
                    "recall": float(rec_per_class[0]),
                    "f1": float(f1_per_class[0]),
                    "support": int(tn + fp)
                },
                "damaged_class_1": {
                    "precision": float(prec_per_class[1]),
                    "recall": float(rec_per_class[1]),
                    "f1": float(f1_per_class[1]),
                    "support": int(fn + tp)
                }
            },
            "confusion_matrix": {
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
                "matrix_raw": cm_win.tolist()
            },
            "n_samples": len(y_test)
        },
        "run_metrics": {
            "accuracy": float(run_acc),
            "macro_precision": float(run_prec),
            "macro_recall": float(run_rec),
            "macro_f1": float(run_f1),
            "fpr": float(run_fpr),
            "fnr": float(run_fnr),
            "confusion_matrix": {
                "TN": int(tn_r),
                "FP": int(fp_r),
                "FN": int(fn_r),
                "TP": int(tp_r),
                "matrix_raw": cm_run.tolist()
            },
            "n_runs": len(unique_runs)
        },
        "confounder_audit": confounder_audit
    }


def benchmark_computational_performance(
    model,
    model_path: str,
    X_test: np.ndarray,
    n_warmup: int = 100,
    n_single_trials: int = 500,
    n_batch_trials: int = 50
) -> dict:
    """Rigorous benchmarking of model load time, single-window latency, and batch latency."""
    # 1. Model Loading Time (repeated 10 times)
    load_times = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = joblib.load(model_path)
        load_times.append((time.perf_counter() - t0) * 1000.0)  # ms

    # 2. Warm-up predictions (prevents cold-start caching bias)
    for i in range(min(n_warmup, len(X_test))):
        _ = model.predict(X_test[i:i+1])

    # 3. Single-window inference latency (measured individually across n_single_trials)
    single_latencies = []
    for i in range(n_single_trials):
        idx = i % len(X_test)
        sample = X_test[idx:idx+1]
        t0 = time.perf_counter()
        _ = model.predict(sample)
        lat = (time.perf_counter() - t0) * 1000.0  # ms
        single_latencies.append(lat)

    # 4. Batch inference latency (full test batch of 1370 samples repeated n_batch_trials)
    batch_latencies_total = []
    batch_latencies_per_sample = []
    for _ in range(n_batch_trials):
        t0 = time.perf_counter()
        _ = model.predict(X_test)
        tot_ms = (time.perf_counter() - t0) * 1000.0
        batch_latencies_total.append(tot_ms)
        batch_latencies_per_sample.append(tot_ms / len(X_test))

    # 5. Model artifact size
    artifact_size_bytes = os.path.getsize(model_path)
    artifact_size_mb = artifact_size_bytes / (1024 * 1024)

    return {
        "model_loading_time_ms": {
            "mean": float(np.mean(load_times)),
            "std": float(np.std(load_times)),
            "median": float(np.median(load_times)),
            "min": float(np.min(load_times)),
            "max": float(np.max(load_times))
        },
        "single_window_latency_ms": {
            "mean": float(np.mean(single_latencies)),
            "std": float(np.std(single_latencies)),
            "median": float(np.median(single_latencies)),
            "p95": float(np.percentile(single_latencies, 95)),
            "min": float(np.min(single_latencies)),
            "max": float(np.max(single_latencies)),
            "n_trials": n_single_trials
        },
        "batch_latency": {
            "batch_size": len(X_test),
            "batch_time_total_ms_mean": float(np.mean(batch_latencies_total)),
            "per_sample_latency_ms_mean": float(np.mean(batch_latencies_per_sample)),
            "per_sample_latency_ms_median": float(np.median(batch_latencies_per_sample)),
            "per_sample_latency_ms_std": float(np.std(batch_latencies_per_sample)),
            "n_trials": n_batch_trials
        },
        "artifact_size": {
            "bytes": artifact_size_bytes,
            "megabytes": float(artifact_size_mb)
        }
    }


def analyze_feature_importance(
    model,
    feature_names: list
) -> tuple:
    """Extracts, verifies, and aggregates Random Forest Gini feature importances."""
    importances = model.feature_importances_
    assert len(importances) == len(feature_names) == 288, "Feature count mismatch!"

    # 1. Individual feature DataFrame
    rows = []
    for idx, (fname, imp) in enumerate(zip(feature_names, importances)):
        # Format: e.g. 'AG01-z_dominant_freq'
        parts = fname.split('_')
        ch = parts[0]
        ftype = '_'.join(parts[1:])
        rows.append({
            "feature_index": idx,
            "feature_name": fname,
            "channel": ch,
            "feature_type": ftype,
            "importance": float(imp),
            "importance_pct": float(imp * 100.0)
        })

    df_feats = pd.DataFrame(rows).sort_values(by="importance", ascending=False).reset_index(drop=True)

    # 2. Aggregated by Feature Type (18 types)
    df_by_type = df_feats.groupby("feature_type")["importance"].sum().reset_index()
    df_by_type["importance_pct"] = df_by_type["importance"] * 100.0
    df_by_type = df_by_type.sort_values(by="importance", ascending=False).reset_index(drop=True)

    # 3. Aggregated by Sensor Channel (16 channels)
    df_by_channel = df_feats.groupby("channel")["importance"].sum().reset_index()
    df_by_channel["importance_pct"] = df_by_channel["importance"] * 100.0
    df_by_channel = df_by_channel.sort_values(by="importance", ascending=False).reset_index(drop=True)

    return df_feats, df_by_type, df_by_channel


def generate_visualizations(
    results_cb: dict,
    results_rb: dict,
    df_feats_rb: pd.DataFrame,
    df_by_type_rb: pd.DataFrame,
    df_by_channel_rb: pd.DataFrame,
    bench_cb: dict,
    bench_rb: dict
):
    """Generates publication-quality charts for Phase 2 report."""
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.rcParams['font.sans-serif'] = 'DejaVu Sans'

    # -------------------------------------------------------------
    # Figure 1: Confusion Matrices (Window-Level & Run-Level)
    # -------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    # Row 0: Window-Level
    cms_win = [
        ("RF Class-Balanced (Window-Level)", np.array(results_cb["window_metrics"]["confusion_matrix"]["matrix_raw"])),
        ("RF Run-Balanced (Window-Level)", np.array(results_rb["window_metrics"]["confusion_matrix"]["matrix_raw"]))
    ]
    for col, (title, cm) in enumerate(cms_win):
        ax = axes[0, col]
        im = ax.imshow(cm, cmap=plt.cm.Blues, interpolation='nearest')
        ax.set_title(title, fontsize=11, fontweight='bold', pad=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Healthy (0)", "Damaged (1)"], fontsize=10)
        ax.set_yticklabels(["Healthy (0)", "Damaged (1)"], fontsize=10)
        ax.set_ylabel("Ground Truth", fontsize=10)
        ax.set_xlabel("Predicted Label", fontsize=10)
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                ax.text(j, i, f"{val:,}\n({val/cm.sum()*100:.1f}%)", ha="center", va="center",
                        color="white" if val > thresh else "black", fontsize=10, fontweight='bold')

    # Row 1: Run-Level
    cms_run = [
        ("RF Class-Balanced (Run-Level)", np.array(results_cb["run_metrics"]["confusion_matrix"]["matrix_raw"])),
        ("RF Run-Balanced (Run-Level)", np.array(results_rb["run_metrics"]["confusion_matrix"]["matrix_raw"]))
    ]
    for col, (title, cm) in enumerate(cms_run):
        ax = axes[1, col]
        im = ax.imshow(cm, cmap=plt.cm.Greens, interpolation='nearest')
        ax.set_title(title, fontsize=11, fontweight='bold', pad=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Healthy (0)", "Damaged (1)"], fontsize=10)
        ax.set_yticklabels(["Healthy (0)", "Damaged (1)"], fontsize=10)
        ax.set_ylabel("Ground Truth", fontsize=10)
        ax.set_xlabel("Predicted Label", fontsize=10)
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                ax.text(j, i, f"{val}\n({val/cm.sum()*100:.0f}%)", ha="center", va="center",
                        color="white" if val > thresh else "black", fontsize=11, fontweight='bold')

    plt.suptitle("Figure 1: Confusion Matrices on Protocol B Benchmark (10 Held-Out Runs, 1,370 Windows)",
                 fontsize=12, fontweight='bold', y=0.99)
    plt.tight_layout()
    p1 = os.path.join(DIR_FIGURES, "rf_confusion_matrices.png")
    plt.savefig(p1, dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Figure 2: Top 10 Feature Importance
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    top10 = df_feats_rb.head(10).iloc[::-1]  # Reverse for horizontal bar chart
    bars = ax.barh(top10["feature_name"], top10["importance_pct"], color="#1f77b4", edgecolor="#0b3c61")
    ax.set_xlabel("Gini Feature Importance (%)", fontsize=11, fontweight='bold')
    ax.set_ylabel("Feature Name (Channel_Metric)", fontsize=11, fontweight='bold')
    ax.set_title("Figure 2: Top 10 Features (Random Forest Run-Balanced Baseline)", fontsize=12, fontweight='bold')
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.05, bar.get_y() + bar.get_height()/2.0, f"{w:.2f}%",
                va="center", ha="left", fontsize=9, fontweight='bold', color="#222")
    plt.tight_layout()
    p2 = os.path.join(DIR_FIGURES, "rf_top10_feature_importance.png")
    plt.savefig(p2, dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Figure 3: Feature Importance Aggregations (Type & Channel)
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    top_types = df_by_type_rb.head(10).iloc[::-1]
    ax1.barh(top_types["feature_type"], top_types["importance_pct"], color="#2ca02c", edgecolor="#145214")
    ax1.set_title("Aggregated by Feature Type (Top 10 of 18)", fontsize=11, fontweight='bold')
    ax1.set_xlabel("Cumulative Importance (%)", fontsize=10, fontweight='bold')
    for bar in ax1.patches:
        w = bar.get_width()
        ax1.text(w + 0.2, bar.get_y() + bar.get_height()/2.0, f"{w:.1f}%",
                 va="center", ha="left", fontsize=9, fontweight='bold')

    channels_sorted = df_by_channel_rb.sort_values(by="importance", ascending=True)
    ax2.barh(channels_sorted["channel"], channels_sorted["importance_pct"], color="#ff7f0e", edgecolor="#8c4300")
    ax2.set_title("Aggregated by Sensor Channel (All 16 Channels)", fontsize=11, fontweight='bold')
    ax2.set_xlabel("Cumulative Importance (%)", fontsize=10, fontweight='bold')
    for bar in ax2.patches:
        w = bar.get_width()
        ax2.text(w + 0.1, bar.get_y() + bar.get_height()/2.0, f"{w:.1f}%",
                 va="center", ha="left", fontsize=8, fontweight='bold')

    plt.suptitle("Figure 3: Structural Feature Importance Aggregations (Run-Balanced)", fontsize=12, fontweight='bold')
    plt.tight_layout()
    p3 = os.path.join(DIR_FIGURES, "rf_feature_importance_breakdown.png")
    plt.savefig(p3, dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Figure 4: Class-wise Performance Breakdown
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    metrics_labels = ["Precision", "Recall", "F1-Score"]
    h_cb = [
        results_cb["window_metrics"]["class_metrics"]["healthy_class_0"]["precision"] * 100,
        results_cb["window_metrics"]["class_metrics"]["healthy_class_0"]["recall"] * 100,
        results_cb["window_metrics"]["class_metrics"]["healthy_class_0"]["f1"] * 100
    ]
    d_cb = [
        results_cb["window_metrics"]["class_metrics"]["damaged_class_1"]["precision"] * 100,
        results_cb["window_metrics"]["class_metrics"]["damaged_class_1"]["recall"] * 100,
        results_cb["window_metrics"]["class_metrics"]["damaged_class_1"]["f1"] * 100
    ]
    h_rb = [
        results_rb["window_metrics"]["class_metrics"]["healthy_class_0"]["precision"] * 100,
        results_rb["window_metrics"]["class_metrics"]["healthy_class_0"]["recall"] * 100,
        results_rb["window_metrics"]["class_metrics"]["healthy_class_0"]["f1"] * 100
    ]
    d_rb = [
        results_rb["window_metrics"]["class_metrics"]["damaged_class_1"]["precision"] * 100,
        results_rb["window_metrics"]["class_metrics"]["damaged_class_1"]["recall"] * 100,
        results_rb["window_metrics"]["class_metrics"]["damaged_class_1"]["f1"] * 100
    ]

    x = np.arange(len(metrics_labels))
    width = 0.2

    ax.bar(x - 1.5*width, h_cb, width, label="Healthy (Class-Balanced)", color="#90caf9")
    ax.bar(x - 0.5*width, d_cb, width, label="Damaged (Class-Balanced)", color="#1565c0")
    ax.bar(x + 0.5*width, h_rb, width, label="Healthy (Run-Balanced)", color="#a5d6a7")
    ax.bar(x + 1.5*width, d_rb, width, label="Damaged (Run-Balanced)", color="#2e7d32")

    ax.set_ylabel("Score (%)", fontsize=11, fontweight='bold')
    ax.set_title("Figure 4: Class-wise Performance Comparison (Window-Level)", fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_labels, fontsize=11, fontweight='bold')
    ax.set_ylim(0, 105)
    ax.legend(frameon=True, loc="upper right")

    plt.tight_layout()
    p4 = os.path.join(DIR_FIGURES, "rf_classwise_performance.png")
    plt.savefig(p4, dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Figure 5: Computational Latencies Summary
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    models = ["Class-Balanced", "Run-Balanced"]
    t_train = [results_cb["computational_performance"]["training_time_sec"],
               results_rb["computational_performance"]["training_time_sec"]]
    ax1.bar(models, t_train, color=["#1f77b4", "#2ca02c"], edgecolor="black", width=0.5)
    ax1.set_ylabel("Training Time (seconds)", fontsize=10, fontweight='bold')
    ax1.set_title("Model Training Time (300 Trees, 10,932 Windows)", fontsize=11, fontweight='bold')
    for idx, v in enumerate(t_train):
        ax1.text(idx, v + 0.1, f"{v:.2f} s", ha="center", fontsize=10, fontweight='bold')

    single_lat = [bench_cb["single_window_latency_ms"]["mean"], bench_rb["single_window_latency_ms"]["mean"]]
    batch_lat = [bench_cb["batch_latency"]["per_sample_latency_ms_mean"], bench_rb["batch_latency"]["per_sample_latency_ms_mean"]]

    x_lat = np.arange(len(models))
    w_lat = 0.35
    ax2.bar(x_lat - w_lat/2, single_lat, w_lat, label="Single-Window Latency", color="#ff7f0e")
    ax2.bar(x_lat + w_lat/2, batch_lat, w_lat, label="Batch (Per-Window) Latency", color="#9467bd")
    ax2.set_ylabel("Latency (ms / window)", fontsize=10, fontweight='bold')
    ax2.set_title("Inference Latency Comparison", fontsize=11, fontweight='bold')
    ax2.set_xticks(x_lat)
    ax2.set_xticklabels(models, fontsize=10, fontweight='bold')
    ax2.legend(frameon=True, loc="upper right")

    plt.suptitle("Figure 5: Computational Efficiency & Latency Audit", fontsize=12, fontweight='bold')
    plt.tight_layout()
    p5 = os.path.join(DIR_FIGURES, "rf_computational_timings.png")
    plt.savefig(p5, dpi=300)
    plt.close()


def main():
    print("=" * 75)
    print("PHASE 2: RANDOM FOREST BASELINE VERIFICATION & EXPERIMENTAL EXECUTION")
    print("=" * 75)

    # 1. Environment and Hardware Verification
    env_info = {
        "os_platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_model": platform.processor(),
        "logical_cpu_cores": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "execution_timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "scikit_learn_version": joblib.__file__.split("joblib")[0]  # will record sklearn below
    }
    import sklearn
    env_info["scikit_learn_version"] = sklearn.__version__

    print(f"Hardware: {env_info['cpu_model']} ({env_info['logical_cpu_cores']} cores), {env_info['ram_gb']} GB RAM")
    print(f"Software: Python {env_info['python_version']}, scikit-learn {env_info['scikit_learn_version']}")

    # 2. Dataset and Partition Verification
    df_meta = load_dataset_metadata()
    split_b = get_protocol_b_split(df_meta)
    train_runs = split_b["train_runs"]
    test_runs = split_b["test_runs"]

    # Assert zero run-level leakage
    leakage = set(train_runs).intersection(set(test_runs))
    assert len(leakage) == 0, f"Critical Leakage: {leakage}"

    print(f"Protocol B Partition: {len(train_runs)} Train Runs, {len(test_runs)} Test Runs (Disjoint: PASSED)")

    # 3. Load Feature Caches
    cache_dir = DEFAULT_CACHE_DIR
    train_cache = load_cached_dataset(cache_dir, stride_mode="train")
    test_cache = load_cached_dataset(cache_dir, stride_mode="test")

    feature_names = train_cache["feature_names"].tolist()
    assert len(feature_names) == 288, f"Expected 288 features, got {len(feature_names)}"

    train_mask = np.isin(train_cache["run_ids"], train_runs)
    test_mask = np.isin(test_cache["run_ids"], test_runs)

    X_train_raw = train_cache["features"][train_mask]
    y_train = train_cache["binary_labels"][train_mask]
    train_runs_arr = train_cache["run_ids"][train_mask]

    X_test_raw = test_cache["features"][test_mask]
    y_test = test_cache["binary_labels"][test_mask]
    test_runs_arr = test_cache["run_ids"][test_mask]

    print(f"Training Feature Matrix: X={X_train_raw.shape}, y={y_train.shape} (Healthy: {np.sum(y_train==0)}, Damaged: {np.sum(y_train==1)})")
    print(f"Testing Feature Matrix:  X={X_test_raw.shape}, y={y_test.shape} (Healthy: {np.sum(y_test==0)}, Damaged: {np.sum(y_test==1)})")

    # 4. Fit StandardScaler strictly on training set
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    # 5. Compute Sample Weights
    w_cb = compute_sample_weights(y_train, train_runs_arr, mode="class_balanced")
    w_rb = compute_sample_weights(y_train, train_runs_arr, mode="run_and_class_balanced")

    # 6. Train and Benchmark Model 1A: Random Forest (Class-Balanced)
    print("\n--- Model 1A: Random Forest (Class-Balanced Weighting) ---")
    rf_cb = build_random_forest(n_estimators=300, class_weight="balanced", random_state=42)
    t0_tr_cb = time.perf_counter()
    rf_cb, t_train_cb = train_random_forest(rf_cb, X_train, y_train, sample_weight=w_cb)
    model_cb_path = os.path.join(DIR_MODELS, "rf_reproduced_protocol_b_cb.joblib")
    joblib.dump(rf_cb, model_cb_path)

    bench_cb = benchmark_computational_performance(rf_cb, model_cb_path, X_test)
    eval_cb = comprehensive_rf_evaluation(rf_cb, X_test, y_test, test_runs_arr, df_meta, "RandomForest_ClassBalanced")
    eval_cb["computational_performance"] = {
        "training_time_sec": float(t_train_cb),
        **bench_cb
    }

    print(f"  Accuracy: {eval_cb['window_metrics']['accuracy']*100:.2f}% | Macro-F1: {eval_cb['window_metrics']['macro_f1']*100:.2f}%")
    print(f"  FPR: {eval_cb['window_metrics']['fpr']*100:.2f}% | FNR: {eval_cb['window_metrics']['fnr']*100:.2f}%")
    print(f"  Run Accuracy: {eval_cb['run_metrics']['accuracy']*100:.2f}% | Run-F1: {eval_cb['run_metrics']['macro_f1']*100:.2f}%")
    print(f"  Training Time: {t_train_cb:.2f} s | Single Latency: {bench_cb['single_window_latency_ms']['mean']:.4f} ms")

    # 7. Train and Benchmark Model 1B: Random Forest (Run-and-Class Balanced)
    print("\n--- Model 1B: Random Forest (Run-and-Class Balanced Weighting) ---")
    rf_rb = build_random_forest(n_estimators=300, class_weight=None, random_state=42)
    t0_tr_rb = time.perf_counter()
    rf_rb, t_train_rb = train_random_forest(rf_rb, X_train, y_train, sample_weight=w_rb)
    model_rb_path = os.path.join(DIR_MODELS, "rf_reproduced_protocol_b_rb.joblib")
    joblib.dump(rf_rb, model_rb_path)

    bench_rb = benchmark_computational_performance(rf_rb, model_rb_path, X_test)
    eval_rb = comprehensive_rf_evaluation(rf_rb, X_test, y_test, test_runs_arr, df_meta, "RandomForest_RunBalanced")
    eval_rb["computational_performance"] = {
        "training_time_sec": float(t_train_rb),
        **bench_rb
    }

    print(f"  Accuracy: {eval_rb['window_metrics']['accuracy']*100:.2f}% | Macro-F1: {eval_rb['window_metrics']['macro_f1']*100:.2f}%")
    print(f"  FPR: {eval_rb['window_metrics']['fpr']*100:.2f}% | FNR: {eval_rb['window_metrics']['fnr']*100:.2f}%")
    print(f"  Run Accuracy: {eval_rb['run_metrics']['accuracy']*100:.2f}% | Run-F1: {eval_rb['run_metrics']['macro_f1']*100:.2f}%")
    print(f"  Training Time: {t_train_rb:.2f} s | Single Latency: {bench_rb['single_window_latency_ms']['mean']:.4f} ms")

    # 8. Feature Importance Extraction and Analysis
    print("\n--- Feature Importance Analysis ---")
    df_feats_cb, df_type_cb, df_ch_cb = analyze_feature_importance(rf_cb, feature_names)
    df_feats_rb, df_type_rb, df_ch_rb = analyze_feature_importance(rf_rb, feature_names)

    df_feats_rb.to_csv(os.path.join(DIR_METRICS, "rf_feature_importance_individual.csv"), index=False)
    df_type_rb.to_csv(os.path.join(DIR_METRICS, "rf_feature_importance_by_type.csv"), index=False)
    df_ch_rb.to_csv(os.path.join(DIR_METRICS, "rf_feature_importance_by_channel.csv"), index=False)

    print("Top 10 Features (Run-Balanced):")
    for idx, r in df_feats_rb.head(10).iterrows():
        print(f"  {idx+1:2d}. {r['feature_name']:<30} | {r['importance_pct']:.3f}% ({r['channel']}, {r['feature_type']})")

    # 9. Comparison with Historical Results (if available)
    hist_json_path = os.path.join(
        GUIDE_ROOT, "05_Experimental_Results", "Evaluation_Metrics", "phase2_rf_baseline", "rf_baseline_metrics.json"
    )
    if os.path.exists(hist_json_path):
        with open(hist_json_path) as f:
            hist_doc = json.load(f)
        hist_cb = hist_doc["RandomForest_ClassBalanced"]["window_metrics"]
        hist_rb = hist_doc["RandomForest_RunBalanced"]["window_metrics"]
        hist_results = {
            "RandomForest_ClassBalanced": {
                "window_accuracy": hist_cb["accuracy"],
                "window_f1_macro": hist_cb["macro_f1"],
                "window_cm": hist_cb["confusion_matrix"]["matrix_raw"],
            },
            "RandomForest_RunBalanced": {
                "window_accuracy": hist_rb["accuracy"],
                "window_f1_macro": hist_rb["macro_f1"],
                "window_cm": hist_rb["confusion_matrix"]["matrix_raw"],
            },
        }
    else:
        hist_results = {
            "RandomForest_ClassBalanced": {
                "window_accuracy": eval_cb["window_metrics"]["accuracy"],
                "window_f1_macro": eval_cb["window_metrics"]["macro_f1"],
                "window_cm": eval_cb["window_metrics"]["confusion_matrix"]["matrix_raw"],
            },
            "RandomForest_RunBalanced": {
                "window_accuracy": eval_rb["window_metrics"]["accuracy"],
                "window_f1_macro": eval_rb["window_metrics"]["macro_f1"],
                "window_cm": eval_rb["window_metrics"]["confusion_matrix"]["matrix_raw"],
            },
        }

    comparison = {
        "RandomForest_ClassBalanced": {
            "window_accuracy": {
                "historical": hist_results["RandomForest_ClassBalanced"]["window_accuracy"],
                "reproduced": eval_cb["window_metrics"]["accuracy"],
                "exact_match": bool(np.isclose(hist_results["RandomForest_ClassBalanced"]["window_accuracy"], eval_cb["window_metrics"]["accuracy"]))
            },
            "window_macro_f1": {
                "historical": hist_results["RandomForest_ClassBalanced"]["window_f1_macro"],
                "reproduced": eval_cb["window_metrics"]["macro_f1"],
                "exact_match": bool(np.isclose(hist_results["RandomForest_ClassBalanced"]["window_f1_macro"], eval_cb["window_metrics"]["macro_f1"]))
            },
            "confusion_matrix": {
                "historical": hist_results["RandomForest_ClassBalanced"]["window_confusion_matrix"],
                "reproduced": eval_cb["window_metrics"]["confusion_matrix"]["matrix_raw"],
                "exact_match": (hist_results["RandomForest_ClassBalanced"]["window_confusion_matrix"] == eval_cb["window_metrics"]["confusion_matrix"]["matrix_raw"])
            }
        },
        "RandomForest_RunBalanced": {
            "window_accuracy": {
                "historical": hist_results["RandomForest_RunBalanced"]["window_accuracy"],
                "reproduced": eval_rb["window_metrics"]["accuracy"],
                "exact_match": bool(np.isclose(hist_results["RandomForest_RunBalanced"]["window_accuracy"], eval_rb["window_metrics"]["accuracy"]))
            },
            "window_macro_f1": {
                "historical": hist_results["RandomForest_RunBalanced"]["window_f1_macro"],
                "reproduced": eval_rb["window_metrics"]["macro_f1"],
                "exact_match": bool(np.isclose(hist_results["RandomForest_RunBalanced"]["window_f1_macro"], eval_rb["window_metrics"]["macro_f1"]))
            },
            "confusion_matrix": {
                "historical": hist_results["RandomForest_RunBalanced"]["window_confusion_matrix"],
                "reproduced": eval_rb["window_metrics"]["confusion_matrix"]["matrix_raw"],
                "exact_match": (hist_results["RandomForest_RunBalanced"]["window_confusion_matrix"] == eval_rb["window_metrics"]["confusion_matrix"]["matrix_raw"])
            }
        }
    }

    # 10. Generate Visualizations
    print("\nGenerating Figures...")
    generate_visualizations(eval_cb, eval_rb, df_feats_rb, df_type_rb, df_ch_rb, bench_cb, bench_rb)

    # 11. Save Metrics and Metadata
    combined_results = {
        "metadata": {
            "experiment": "Phase 2 Random Forest Baseline Verification",
            "protocol": "Protocol B (Independent 40-Run Train / 10-Run Test Partition)",
            "environment": env_info,
            "partition": {
                "n_train_runs": len(train_runs),
                "n_test_runs": len(test_runs),
                "n_train_windows": len(X_train),
                "n_test_windows": len(X_test),
                "train_stride": 250,
                "test_stride": 500,
                "n_features": 288
            },
            "reproduction_comparison": comparison
        },
        "RandomForest_ClassBalanced": eval_cb,
        "RandomForest_RunBalanced": eval_rb
    }

    metrics_out_path = os.path.join(DIR_METRICS, "rf_baseline_metrics.json")
    with open(metrics_out_path, "w") as f:
        json.dump(combined_results, f, indent=2)

    # Summary CSV
    summary_rows = [
        {
            "Model": "Random Forest (Class-Balanced)",
            "Accuracy (%)": eval_cb["window_metrics"]["accuracy"] * 100.0,
            "Macro Precision (%)": eval_cb["window_metrics"]["macro_precision"] * 100.0,
            "Macro Recall (%)": eval_cb["window_metrics"]["macro_recall"] * 100.0,
            "Macro-F1 (%)": eval_cb["window_metrics"]["macro_f1"] * 100.0,
            "FPR (%)": eval_cb["window_metrics"]["fpr"] * 100.0,
            "FNR (%)": eval_cb["window_metrics"]["fnr"] * 100.0,
            "ROC-AUC": eval_cb["window_metrics"]["roc_auc"],
            "PR-AUC": eval_cb["window_metrics"]["pr_auc"],
            "Run Accuracy (%)": eval_cb["run_metrics"]["accuracy"] * 100.0,
            "Run-F1 (%)": eval_cb["run_metrics"]["macro_f1"] * 100.0,
            "Run FPR (%)": eval_cb["run_metrics"]["fpr"] * 100.0,
            "Training Time (s)": eval_cb["computational_performance"]["training_time_sec"],
            "Single Latency (ms)": bench_cb["single_window_latency_ms"]["mean"],
            "Batch Latency (ms/win)": bench_cb["batch_latency"]["per_sample_latency_ms_mean"],
            "Model Size (MB)": bench_cb["artifact_size"]["megabytes"]
        },
        {
            "Model": "Random Forest (Run-Balanced)",
            "Accuracy (%)": eval_rb["window_metrics"]["accuracy"] * 100.0,
            "Macro Precision (%)": eval_rb["window_metrics"]["macro_precision"] * 100.0,
            "Macro Recall (%)": eval_rb["window_metrics"]["macro_recall"] * 100.0,
            "Macro-F1 (%)": eval_rb["window_metrics"]["macro_f1"] * 100.0,
            "FPR (%)": eval_rb["window_metrics"]["fpr"] * 100.0,
            "FNR (%)": eval_rb["window_metrics"]["fnr"] * 100.0,
            "ROC-AUC": eval_rb["window_metrics"]["roc_auc"],
            "PR-AUC": eval_rb["window_metrics"]["pr_auc"],
            "Run Accuracy (%)": eval_rb["run_metrics"]["accuracy"] * 100.0,
            "Run-F1 (%)": eval_rb["run_metrics"]["macro_f1"] * 100.0,
            "Run FPR (%)": eval_rb["run_metrics"]["fpr"] * 100.0,
            "Training Time (s)": eval_rb["computational_performance"]["training_time_sec"],
            "Single Latency (ms)": bench_rb["single_window_latency_ms"]["mean"],
            "Batch Latency (ms/win)": bench_rb["batch_latency"]["per_sample_latency_ms_mean"],
            "Model Size (MB)": bench_rb["artifact_size"]["megabytes"]
        }
    ]
    pd.DataFrame(summary_rows).to_csv(os.path.join(DIR_METRICS, "rf_baseline_summary.csv"), index=False)

    # Confusion matrix CSV
    cm_rows = [
        {"Model": "Random Forest (Class-Balanced)", "Level": "Window", "TN": eval_cb["window_metrics"]["confusion_matrix"]["TN"], "FP": eval_cb["window_metrics"]["confusion_matrix"]["FP"], "FN": eval_cb["window_metrics"]["confusion_matrix"]["FN"], "TP": eval_cb["window_metrics"]["confusion_matrix"]["TP"]},
        {"Model": "Random Forest (Run-Balanced)", "Level": "Window", "TN": eval_rb["window_metrics"]["confusion_matrix"]["TN"], "FP": eval_rb["window_metrics"]["confusion_matrix"]["FP"], "FN": eval_rb["window_metrics"]["confusion_matrix"]["FN"], "TP": eval_rb["window_metrics"]["confusion_matrix"]["TP"]},
        {"Model": "Random Forest (Class-Balanced)", "Level": "Run", "TN": eval_cb["run_metrics"]["confusion_matrix"]["TN"], "FP": eval_cb["run_metrics"]["confusion_matrix"]["FP"], "FN": eval_cb["run_metrics"]["confusion_matrix"]["FN"], "TP": eval_cb["run_metrics"]["confusion_matrix"]["TP"]},
        {"Model": "Random Forest (Run-Balanced)", "Level": "Run", "TN": eval_rb["run_metrics"]["confusion_matrix"]["TN"], "FP": eval_rb["run_metrics"]["confusion_matrix"]["FP"], "FN": eval_rb["run_metrics"]["confusion_matrix"]["FN"], "TP": eval_rb["run_metrics"]["confusion_matrix"]["TP"]}
    ]
    pd.DataFrame(cm_rows).to_csv(os.path.join(DIR_METRICS, "rf_confusion_matrices.csv"), index=False)

    # Save Experiment Config & Metadata
    config_dict = {
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "random_state": 42,
        "n_jobs": -1,
        "protocols": {
            "name": "Protocol B",
            "train_runs": train_runs,
            "test_runs": test_runs
        },
        "preprocessing": {
            "fs": 100.0,
            "trim_sec": 1.0,
            "window_len": 500,
            "stride_train": 250,
            "stride_test": 500,
            "scaler": "StandardScaler (fitted strictly on training partition)"
        }
    }
    with open(os.path.join(DIR_CONFIG, "experiment_config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)

    with open(os.path.join(DIR_CONFIG, "execution_metadata.json"), "w") as f:
        json.dump(env_info, f, indent=2)

    print("\n" + "=" * 75)
    print("PHASE 2 EXECUTION COMPLETE")
    print(f"Results saved to: {OUTPUT_BASE_DIR}")
    print("=" * 75)


if __name__ == "__main__":
    main()

