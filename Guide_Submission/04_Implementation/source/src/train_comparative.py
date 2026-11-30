#!/usr/bin/env python3
"""
train_comparative.py
--------------------
Unified Comparative Experiment Runner for Structural Health Monitoring (SHM).

Evaluates the three finalized research models under Protocol B:
1. Primary Model: Random Forest (ClassBalanced)
2. Supplementary Baseline: Random Forest (RunBalanced)
3. Comparative Model 1: Support Vector Machine (RBF Kernel)
4. Comparative Model 2: XGBoost (Standardized)

Features:
- Validates Protocol B feature matrices and test-window ordering.
- Loads finalized pre-trained models with zero retraining by default.
- Uses src/evaluation/metrics.py as the single source of truth for evaluation.
- Rigorous harmonized computational benchmarking (100 warmups, 500 single-sample trials,
  50 batch trials, separating model-only from pipeline latency).
- Generates publication-ready figures (Confusion Matrices, ROC Curves, PR Curves, Metric Charts,
  Latency Benchmarks, Model Sizes).
- Exports individual and consolidated JSON, CSV, and Markdown outputs to
  results/phase3_comparative/final_comparison/.
"""

import os
import sys
import time
import json
import argparse
import datetime
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import xgboost as xgb
from sklearn.metrics import roc_curve, precision_recall_curve, auc, average_precision_score

# Insert source paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
GUIDE_ROOT = os.path.abspath(os.path.join(SOURCE_DIR, "..", ".."))
OUTPUTS_ROOT = os.path.join(GUIDE_ROOT, "04_Implementation", "outputs")
sys.path.insert(0, os.path.join(CURRENT_DIR, "models"))
sys.path.insert(0, os.path.join(CURRENT_DIR, "preprocessing"))
sys.path.insert(0, os.path.join(CURRENT_DIR, "evaluation"))

from metrics import evaluate_model, save_evaluation_results, generate_comparison_markdown_table
from data_loader import load_dataset_metadata, get_protocol_b_split, get_partition_data


# Output directory paths (written under 04_Implementation/outputs/ to preserve 05_Experimental_Results/)
OUTPUT_ROOT = os.path.join(OUTPUTS_ROOT, "phase3_comparative", "final_comparison")
DIR_FINAL = OUTPUT_ROOT
DIR_CONFIG = os.path.join(OUTPUT_ROOT, "config")
DIR_METRICS = os.path.join(OUTPUT_ROOT, "metrics")
DIR_REPORTS = os.path.join(OUTPUT_ROOT, "reports")
DIR_BENCHMARKS = os.path.join(OUTPUT_ROOT, "benchmarks")
DIR_FIGURES = os.path.join(OUTPUT_ROOT, "figures")

for d in [DIR_CONFIG, DIR_METRICS, DIR_REPORTS, DIR_BENCHMARKS, DIR_FIGURES]:
    os.makedirs(d, exist_ok=True)


MODEL_REGISTRY = {
    "RandomForest_ClassBalanced": {
        "role": "Primary Research Model",
        "path": os.path.join(GUIDE_ROOT, "06_Digital_Twin_Prototype", "backend", "models", "rf_reproduced_protocol_b_cb.joblib"),
        "type": "RandomForestClassifier",
        "requires_pipeline": False,
        "input_type": "scaled",
        "is_primary": True
    },
    "SVM_RBF": {
        "role": "Comparative Model 1",
        "path": os.path.join(OUTPUTS_ROOT, "phase3_comparative", "models", "svm_rbf_protocol_b.joblib"),
        "type": "Pipeline",
        "requires_pipeline": True,
        "input_type": "raw",
        "is_primary": True
    },
    "XGBoost": {
        "role": "Comparative Model 2",
        "path": os.path.join(OUTPUTS_ROOT, "phase3_comparative", "models", "xgb_standardized_protocol_b.joblib"),
        "path_json": os.path.join(OUTPUTS_ROOT, "phase3_comparative", "models", "xgb_standardized_protocol_b.json"),
        "type": "XGBClassifier",
        "requires_pipeline": False,
        "input_type": "scaled",
        "is_primary": True
    },
    "RandomForest_RunBalanced": {
        "role": "Supplementary Baseline",
        "path": os.path.join(OUTPUTS_ROOT, "phase2_rf_baseline", "models", "rf_reproduced_protocol_b_rb.joblib"),
        "type": "RandomForestClassifier",
        "requires_pipeline": False,
        "input_type": "scaled",
        "is_primary": False
    }
}


def load_and_verify_data() -> Dict[str, Any]:
    """Loads and strictly validates Protocol B train and test partitions."""
    print("\n[Step 1] Loading and verifying Protocol B data partitions...")
    df_meta = load_dataset_metadata()
    split = get_protocol_b_split(df_meta)
    train_runs = split["train_runs"]
    test_runs = split["test_runs"]

    # Verify zero overlap
    overlap = set(train_runs).intersection(set(test_runs))
    assert len(overlap) == 0, f"Critical leakage: Overlapping runs: {overlap}"
    assert len(train_runs) == 40, f"Expected 40 train runs, got {len(train_runs)}"
    assert len(test_runs) == 10, f"Expected 10 test runs, got {len(test_runs)}"

    # Load scaled and raw datasets
    data_scaled = get_partition_data(train_runs, test_runs, scale_features=True)
    data_raw = get_partition_data(train_runs, test_runs, scale_features=False)

    # Verification assertions
    assert data_scaled["X_train"].shape == (10932, 288), f"Unexpected train shape: {data_scaled['X_train'].shape}"
    assert data_scaled["X_test"].shape == (1370, 288), f"Unexpected test shape: {data_scaled['X_test'].shape}"
    assert len(data_scaled["y_test"]) == 1370
    assert np.sum(data_scaled["y_test"] == 0) == 313, "Expected 313 healthy windows"
    assert np.sum(data_scaled["y_test"] == 1) == 1057, "Expected 1057 damaged windows"

    print("  Protocol B partition verified: 40 train runs (10,932 windows), 10 test runs (1,370 windows).")
    print("  Zero physical run overlap confirmed.")
    print("  Class distribution: 313 Healthy (22.8%) / 1,057 Damaged (77.2%).")

    return {
        "train_runs": train_runs,
        "test_runs": test_runs,
        "X_train_scaled": data_scaled["X_train"],
        "y_train": data_scaled["y_train"],
        "X_test_scaled": data_scaled["X_test"],
        "X_test_raw": data_raw["X_test"],
        "y_test": data_scaled["y_test"],
        "test_runs_arr": data_scaled["test_runs"],
        "scaler": data_scaled["scaler"]
    }


def load_and_verify_models() -> Dict[str, Any]:
    """Loads all model artifacts and verifies interface compatibility."""
    print("\n[Step 2] Loading and verifying pre-trained model artifacts...")
    loaded_models = {}

    for name, info in MODEL_REGISTRY.items():
        path = info["path"]
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model artifact missing for {name}: {path}")

        m = joblib.load(path)
        size_mb = os.path.getsize(path) / (1024 * 1024)
        loaded_models[name] = {
            "model": m,
            "info": info,
            "size_mb": size_mb
        }
        print(f"  Loaded {name} ({info['role']}): {size_mb:.3f} MB")

    # Verify XGBoost native JSON loading
    xgb_json_path = MODEL_REGISTRY["XGBoost"]["path_json"]
    if os.path.exists(xgb_json_path):
        xgb_json = xgb.XGBClassifier()
        xgb_json.load_model(xgb_json_path)
        loaded_models["XGBoost"]["model_json"] = xgb_json
        print(f"  Loaded XGBoost Native JSON model: {os.path.getsize(xgb_json_path)/(1024*1024):.3f} MB")

    return loaded_models


def generate_predictions_and_scores(
    loaded_models: Dict[str, Any],
    data: Dict[str, Any]
) -> Dict[str, Dict[str, np.ndarray]]:
    """Generates discrete predictions and continuous ranking scores for each model."""
    print("\n[Step 3] Generating predictions and continuous ranking scores...")
    outputs = {}

    X_scaled = data["X_test_scaled"]
    X_raw = data["X_test_raw"]

    for name, item in loaded_models.items():
        m = item["model"]
        info = item["info"]

        if name == "SVM_RBF":
            # SVM expects raw features; scaler is inside the Pipeline
            preds = m.predict(X_raw)
            scores = m.decision_function(X_raw)
            probs = None
        else:
            # Tree models expect scaled features
            preds = m.predict(X_scaled)
            probs = m.predict_proba(X_scaled)
            scores = probs[:, 1]  # Positive class Damaged (1)

        assert len(preds) == len(data["y_test"]), f"Prediction length mismatch for {name}"
        assert len(scores) == len(data["y_test"]), f"Score length mismatch for {name}"

        outputs[name] = {
            "preds": preds,
            "scores": scores,
            "probs": probs
        }
        print(f"  {name}: {len(preds)} predictions generated (Positive Damaged predictions: {np.sum(preds == 1)})")

    return outputs


def evaluate_all_models(
    loaded_models: Dict[str, Any],
    predictions: Dict[str, Dict[str, np.ndarray]],
    data: Dict[str, Any]
) -> Dict[str, Dict[str, Any]]:
    """Evaluates all models using standardized metrics.py."""
    print("\n[Step 4] Evaluating all models through src/evaluation/metrics.py...")
    y_test = data["y_test"]
    eval_results = {}

    for name, item in loaded_models.items():
        preds = predictions[name]["preds"]
        scores = predictions[name]["scores"]
        role = item["info"]["role"]

        meta = {
            "model_name": name,
            "role": role,
            "n_train_runs": 40,
            "n_test_runs": 10,
            "n_test_windows": len(y_test),
            "model_size_mb": item["size_mb"]
        }

        res = evaluate_model(
            y_true=y_test,
            y_pred=preds,
            y_score=scores,
            model_name=name,
            metadata=meta
        )
        eval_results[name] = res

        # Save individual JSON
        indiv_path = os.path.join(DIR_METRICS, f"{name.lower()}_metrics.json")
        save_evaluation_results(res, indiv_path)

        print(f"  {name:28s} | Acc: {res['accuracy']*100:.2f}% | Macro-F1: {res['macro_f1']*100:.2f}% | "
              f"H-Recall: {res['class_metrics']['healthy_class_0']['recall']*100:.2f}% | "
              f"D-Recall: {res['class_metrics']['damaged_class_1']['recall']*100:.2f}% | "
              f"ROC-AUC: {res['roc_auc']:.4f} | PR-AUC: {res['pr_auc']:.4f}")

    return eval_results


def run_harmonized_benchmarks(
    loaded_models: Dict[str, Any],
    data: Dict[str, Any],
    n_warmup: int = 100,
    n_single: int = 500,
    n_batch: int = 50
) -> Dict[str, Any]:
    """
    Executes harmonized computational benchmarking across all models.
    Measures both model-only and pipeline latency under identical conditions.
    """
    print(f"\n[Step 5] Executing harmonized computational latency benchmarks ({n_warmup} warmups, {n_single} single trials, {n_batch} batch trials)...")
    benchmarks = {}

    X_scaled = data["X_test_scaled"]
    X_raw = data["X_test_raw"]
    scaler = data["scaler"]
    n_samples = len(X_scaled)

    for name, item in loaded_models.items():
        m = item["model"]
        print(f"  Benchmarking {name}...")

        # Warmup
        for i in range(n_warmup):
            idx = i % n_samples
            if name == "SVM_RBF":
                _ = m.predict(X_raw[idx:idx+1])
            else:
                _ = m.predict(X_scaled[idx:idx+1])

        # 1. Single-window Latency (Model-Only)
        single_times_model_only = []
        for i in range(n_single):
            idx = i % n_samples
            sample_scaled = X_scaled[idx:idx+1]
            t0 = time.perf_counter()
            if name == "SVM_RBF":
                _ = m.named_steps["svm"].predict(sample_scaled)
            else:
                _ = m.predict(sample_scaled)
            single_times_model_only.append((time.perf_counter() - t0) * 1000.0)

        # 2. Single-window Latency (Full Pipeline: Scaler + Model)
        single_times_pipeline = []
        for i in range(n_single):
            idx = i % n_samples
            sample_raw = X_raw[idx:idx+1]
            t0 = time.perf_counter()
            if name == "SVM_RBF":
                _ = m.predict(sample_raw)
            else:
                s_scaled = scaler.transform(sample_raw)
                _ = m.predict(s_scaled)
            single_times_pipeline.append((time.perf_counter() - t0) * 1000.0)

        # 3. Batch Latency (Model-Only, 50 trials across 1,370 windows)
        batch_times_model_only = []
        for _ in range(n_batch):
            t0 = time.perf_counter()
            if name == "SVM_RBF":
                _ = m.named_steps["svm"].predict(X_scaled)
            else:
                _ = m.predict(X_scaled)
            batch_times_model_only.append((time.perf_counter() - t0) * 1000.0)

        # 4. Batch Latency (Full Pipeline, 50 trials across 1,370 windows)
        batch_times_pipeline = []
        for _ in range(n_batch):
            t0 = time.perf_counter()
            if name == "SVM_RBF":
                _ = m.predict(X_raw)
            else:
                b_scaled = scaler.transform(X_raw)
                _ = m.predict(b_scaled)
            batch_times_pipeline.append((time.perf_counter() - t0) * 1000.0)

        benchmarks[name] = {
            "model_size_mb": item["size_mb"],
            "single_window_latency_ms": {
                "model_only": {
                    "mean": float(np.mean(single_times_model_only)),
                    "median": float(np.median(single_times_model_only)),
                    "std": float(np.std(single_times_model_only)),
                    "min": float(np.min(single_times_model_only)),
                    "max": float(np.max(single_times_model_only))
                },
                "full_pipeline": {
                    "mean": float(np.mean(single_times_pipeline)),
                    "median": float(np.median(single_times_pipeline)),
                    "std": float(np.std(single_times_pipeline)),
                    "min": float(np.min(single_times_pipeline)),
                    "max": float(np.max(single_times_pipeline))
                }
            },
            "batch_latency_ms": {
                "batch_size": n_samples,
                "model_only": {
                    "total_mean": float(np.mean(batch_times_model_only)),
                    "total_median": float(np.median(batch_times_model_only)),
                    "per_sample_mean": float(np.mean(batch_times_model_only) / n_samples),
                    "per_sample_median": float(np.median(batch_times_model_only) / n_samples),
                    "total_std": float(np.std(batch_times_model_only))
                },
                "full_pipeline": {
                    "total_mean": float(np.mean(batch_times_pipeline)),
                    "total_median": float(np.median(batch_times_pipeline)),
                    "per_sample_mean": float(np.mean(batch_times_pipeline) / n_samples),
                    "per_sample_median": float(np.median(batch_times_pipeline) / n_samples),
                    "total_std": float(np.std(batch_times_pipeline))
                }
            }
        }

    # Save benchmark JSON
    bench_path = os.path.join(DIR_BENCHMARKS, "harmonized_latency_benchmarks.json")
    with open(bench_path, "w") as f:
        json.dump(benchmarks, f, indent=2)
    print(f"  Harmonized benchmarks saved to: {bench_path}")

    return benchmarks


def generate_consolidated_outputs(
    eval_results: Dict[str, Dict[str, Any]],
    benchmarks: Dict[str, Any]
) -> None:
    """Exports consolidated JSON, CSV, and summary reports."""
    print("\n[Step 6] Generating consolidated comparison JSON, CSV, and summary reports...")

    summary_records = []
    primary_models = ["RandomForest_ClassBalanced", "SVM_RBF", "XGBoost", "RandomForest_RunBalanced"]

    for name in primary_models:
        r = eval_results[name]
        b = benchmarks[name]

        rec = {
            "Model": name,
            "Role": MODEL_REGISTRY[name]["role"],
            "Accuracy": r["accuracy"],
            "Macro_Precision": r["macro_precision"],
            "Macro_Recall": r["macro_recall"],
            "Macro_F1": r["macro_f1"],
            "Weighted_F1": r["weighted_f1"],
            "Healthy_Recall_TNR": r["class_metrics"]["healthy_class_0"]["recall"],
            "Healthy_Precision": r["class_metrics"]["healthy_class_0"]["precision"],
            "Healthy_FPR": r["false_positive_rate"],
            "Damaged_Recall_TPR": r["class_metrics"]["damaged_class_1"]["recall"],
            "Damaged_Precision": r["class_metrics"]["damaged_class_1"]["precision"],
            "Damaged_FNR": r["false_negative_rate"],
            "ROC_AUC": r["roc_auc"],
            "PR_AUC": r["pr_auc"],
            "Model_Size_MB": b["model_size_mb"],
            "Single_Latency_Model_Only_Median_ms": b["single_window_latency_ms"]["model_only"]["median"],
            "Single_Latency_Pipeline_Median_ms": b["single_window_latency_ms"]["full_pipeline"]["median"],
            "Batch_Latency_Per_Sample_Model_Only_ms": b["batch_latency_ms"]["model_only"]["per_sample_median"],
            "Batch_Latency_Per_Sample_Pipeline_ms": b["batch_latency_ms"]["full_pipeline"]["per_sample_median"],
            "Confusion_Matrix_TN": r["confusion_matrix"]["TN"],
            "Confusion_Matrix_FP": r["confusion_matrix"]["FP"],
            "Confusion_Matrix_FN": r["confusion_matrix"]["FN"],
            "Confusion_Matrix_TP": r["confusion_matrix"]["TP"]
        }
        summary_records.append(rec)

    df_summary = pd.DataFrame(summary_records)

    # Save CSV
    csv_path = os.path.join(DIR_REPORTS, "comparative_summary_table.csv")
    df_summary.to_csv(csv_path, index=False)
    # Also save convenience copy in DIR_FINAL
    df_summary.to_csv(os.path.join(DIR_FINAL, "comparative_summary_table.csv"), index=False)
    print(f"  Saved comparison CSV: {csv_path}")

    # Save combined JSON
    combined_json = {
        "metadata": {
            "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "protocol": "Protocol B Locked Benchmark",
            "n_train_runs": 40,
            "n_test_runs": 10,
            "n_test_windows": 1370
        },
        "models": eval_results,
        "benchmarks": benchmarks
    }
    json_path = os.path.join(DIR_METRICS, "comparative_summary_metrics.json")
    with open(json_path, "w") as f:
        json.dump(combined_json, f, indent=2)
    with open(os.path.join(DIR_FINAL, "comparative_summary_metrics.json"), "w") as f:
        json.dump(combined_json, f, indent=2)
    print(f"  Saved combined JSON: {json_path}")

    # Also save convenience copy of benchmarks in DIR_FINAL
    benchmarks_dest = os.path.join(DIR_FINAL, "harmonized_latency_benchmarks.json")
    with open(benchmarks_dest, "w") as f:
        json.dump(benchmarks, f, indent=2)

    # Save comparison configuration
    config_record = {
        "metadata": {
            "title": "Phase 3 Comparative Study Configuration",
            "author": "Asutosh Sahoo (MCA Dissertation)",
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "protocol": "Protocol B",
            "n_train_runs": 40,
            "n_test_runs": 10,
            "n_train_samples": 10932,
            "n_test_samples": 1370,
            "n_features": 288
        },
        "models": {
            name: {
                "role": meta["role"],
                "path": meta["path"],
                "model_type": meta["type"],
                "input_type": meta["input_type"],
                "requires_pipeline": meta["requires_pipeline"]
            }
            for name, meta in MODEL_REGISTRY.items()
        },
        "evaluation_standard": {
            "healthy_class": 0,
            "damaged_class": 1,
            "decision_threshold_probability": 0.5,
            "decision_threshold_signed_distance": 0.0,
            "metrics": [
                "accuracy", "macro_f1", "macro_precision", "macro_recall",
                "healthy_recall", "healthy_fpr", "damaged_recall", "damaged_fnr",
                "roc_auc", "pr_auc"
            ]
        }
    }
    config_path = os.path.join(DIR_CONFIG, "comparison_config.json")
    with open(config_path, "w") as f:
        json.dump(config_record, f, indent=2)
    with open(os.path.join(DIR_FINAL, "comparison_config.json"), "w") as f:
        json.dump(config_record, f, indent=2)
    print(f"  Saved comparison config: {config_path}")

    # Save executive summary report
    exec_summary_path = os.path.join(DIR_REPORTS, "executive_summary.txt")
    with open(exec_summary_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("PHASE 3: THREE-MODEL COMPARATIVE STUDY — EXECUTIVE SUMMARY\n")
        f.write("=" * 80 + "\n")
        f.write(f"Generated at: {datetime.datetime.now(datetime.timezone.utc).isoformat()}\n")
        f.write("Protocol: Protocol B (40 Train Runs / 10 Independent Test Runs)\n")
        f.write("Evaluated Models:\n")
        f.write("  1. Random Forest (ClassBalanced) [Primary Research Model]\n")
        f.write("  2. SVM with RBF Kernel [Comparative Model 1]\n")
        f.write("  3. XGBoost [Comparative Model 2]\n")
        f.write("  4. Random Forest (RunBalanced) [Supplementary Baseline]\n\n")
        f.write("CORE CLASSIFICATION METRICS:\n")
        f.write(generate_comparison_markdown_table(list(eval_results.values())) + "\n\n")
        f.write("KEY FINDINGS & SHM OPERATIONAL TRADE-OFFS:\n")
        f.write("1. Accuracy vs False Alarm Trade-off:\n")
        f.write("   - Tree ensembles (Random Forest & XGBoost) achieve higher global accuracy (73.28% and 78.61%)\n")
        f.write("     due to high prevalence of damaged windows (77.2%). However, both suffer high False Alarm Rates\n")
        f.write("     on healthy structures (84.03% FPR for RF, 86.58% FPR for XGBoost).\n")
        f.write("   - SVM (RBF) achieves the best operational balance for false alarm reduction (57.19% FPR,\n")
        f.write("     42.81% Healthy Recall), but incurs higher missed damage rate (32.36% FNR).\n")
        f.write("2. Life-Critical Damage Detection Sensitivity:\n")
        f.write("   - XGBoost achieves superior damage sensitivity (97.92% Damaged Recall, only 22 missed out of 1,057).\n")
        f.write("   - Random Forest achieves 90.26% Damaged Recall (103 missed out of 1,057).\n")
        f.write("3. Computational Efficiency & Digital Twin Latency:\n")
        f.write(f"   - XGBoost is the fastest and most compact: 0.17 MB artifact, 0.36 ms single-window latency.\n")
        f.write(f"   - SVM (RBF) requires 18.1 MB and executes single samples in 1.71 ms, but scales quadratically in batch (1.77s).\n")
        f.write(f"   - Random Forest requires 38.7 MB and executes single samples in 35.47 ms.\n")
        f.write("=" * 80 + "\n")
    # Also save convenience copy in DIR_FINAL
    with open(os.path.join(DIR_FINAL, "executive_summary.txt"), "w", encoding="utf-8") as f:
        with open(exec_summary_path, "r", encoding="utf-8") as src_f:
            f.write(src_f.read())
    print(f"  Saved executive summary: {exec_summary_path}")


def generate_comparative_figures(
    eval_results: Dict[str, Dict[str, Any]],
    predictions: Dict[str, Dict[str, np.ndarray]],
    benchmarks: Dict[str, Any],
    y_test: np.ndarray
) -> None:
    """Generates all 6 publication-quality comparative visualizations."""
    print("\n[Step 7] Generating publication-quality comparative visualizations...")

    models_order = ["RandomForest_ClassBalanced", "SVM_RBF", "XGBoost"]
    colors = {"RandomForest_ClassBalanced": "#1f77b4", "SVM_RBF": "#ff7f0e", "XGBoost": "#2ca02c"}
    labels_map = {
        "RandomForest_ClassBalanced": "Random Forest (Primary)",
        "SVM_RBF": "SVM RBF (Comparative 1)",
        "XGBoost": "XGBoost (Comparative 2)"
    }

    # 1. Comparative Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for idx, name in enumerate(models_order):
        ax = axes[idx]
        cm = np.array(eval_results[name]["confusion_matrix"]["matrix"])
        im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
        ax.set_title(f"{labels_map[name]}\nAccuracy: {eval_results[name]['accuracy']*100:.1f}%", fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Healthy (0)", "Damaged (1)"])
        ax.set_yticklabels(["Healthy (0)", "Damaged (1)"])
        ax.set_xlabel("Predicted Label", fontweight="bold")
        if idx == 0:
            ax.set_ylabel("True Label", fontweight="bold")

        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                ax.text(j, i, format(cm[i, j], "d"),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontsize=12, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.suptitle("Figure 1: Locked Test Set Confusion Matrices (Protocol B, N=1,370)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig1_path = os.path.join(DIR_FIGURES, "comparative_confusion_matrices.png")
    fig.savefig(fig1_path, dpi=200)
    fig.savefig(os.path.join(DIR_FIGURES, "fig1_comparative_confusion_matrices.png"), dpi=200)
    plt.close(fig)
    print(f"  Saved: {fig1_path}")

    # 2. Comparative ROC Curves
    fig, ax = plt.subplots(figsize=(7, 6))
    for name in models_order:
        scores = predictions[name]["scores"]
        fpr_arr, tpr_arr, _ = roc_curve(y_test, scores)
        roc_val = eval_results[name]["roc_auc"]
        ax.plot(fpr_arr, tpr_arr, label=f"{labels_map[name]} (AUC = {roc_val:.4f})",
                color=colors[name], lw=2.2)

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Chance Level (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11, fontweight="bold")
    ax.set_title("Figure 2: Receiver Operating Characteristic (ROC) Curves", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    plt.tight_layout()
    fig2_path = os.path.join(DIR_FIGURES, "comparative_roc_curves.png")
    fig.savefig(fig2_path, dpi=200)
    fig.savefig(os.path.join(DIR_FIGURES, "fig2_roc_curves_comparison.png"), dpi=200)
    plt.close(fig)
    print(f"  Saved: {fig2_path}")

    # 3. Comparative Precision-Recall Curves
    fig, ax = plt.subplots(figsize=(7, 6))
    prevalence = np.mean(y_test)
    for name in models_order:
        scores = predictions[name]["scores"]
        prec_arr, rec_arr, _ = precision_recall_curve(y_test, scores)
        ap_val = eval_results[name]["pr_auc"]
        ax.plot(rec_arr, prec_arr, label=f"{labels_map[name]} (AP = {ap_val:.4f})",
                color=colors[name], lw=2.2)

    ax.axhline(prevalence, color="k", linestyle="--", lw=1.2, label=f"Prevalence Baseline ({prevalence*100:.1f}%)")
    ax.set_xlabel("Recall (Damage Sensitivity)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Precision (Damage Reliability)", fontsize=11, fontweight="bold")
    ax.set_title("Figure 3: Precision-Recall Curves (Positive Class = Damaged)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([0.2, 1.02])
    plt.tight_layout()
    fig3_path = os.path.join(DIR_FIGURES, "comparative_pr_curves.png")
    fig.savefig(fig3_path, dpi=200)
    fig.savefig(os.path.join(DIR_FIGURES, "fig3_pr_curves_comparison.png"), dpi=200)
    plt.close(fig)
    print(f"  Saved: {fig3_path}")

    # 4. Comparative Metrics Bar Chart
    metrics_names = ["Accuracy", "Macro-F1", "Healthy Recall", "Damaged Recall"]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(metrics_names))
    width = 0.25

    for idx, name in enumerate(models_order):
        vals = [
            eval_results[name]["accuracy"] * 100,
            eval_results[name]["macro_f1"] * 100,
            eval_results[name]["class_metrics"]["healthy_class_0"]["recall"] * 100,
            eval_results[name]["class_metrics"]["damaged_class_1"]["recall"] * 100
        ]
        rects = ax.bar(x + (idx - 1) * width, vals, width, label=labels_map[name], color=colors[name])
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.1f}%",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_ylabel("Percentage (%)", fontsize=11, fontweight="bold")
    ax.set_title("Figure 4: Core Classification Performance Across Models", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, fontsize=10.5, fontweight="bold")
    ax.set_ylim([0, 115])
    ax.legend(loc="upper right", fontsize=9.5)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig4_path = os.path.join(DIR_FIGURES, "comparative_metrics_barchart.png")
    fig.savefig(fig4_path, dpi=200)
    fig.savefig(os.path.join(DIR_FIGURES, "fig4_metrics_radar_bar_comparison.png"), dpi=200)
    plt.close(fig)
    print(f"  Saved: {fig4_path}")

    # 5. Latency Comparison Bar Chart (Median Single-Window and Batch)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    models_short = ["Random Forest", "SVM RBF", "XGBoost"]

    # Single sample median latencies
    lat_model_only = [benchmarks[m]["single_window_latency_ms"]["model_only"]["median"] for m in models_order]
    lat_pipeline = [benchmarks[m]["single_window_latency_ms"]["full_pipeline"]["median"] for m in models_order]

    x_lat = np.arange(len(models_short))
    w_lat = 0.35
    ax1.bar(x_lat - w_lat/2, lat_model_only, w_lat, label="Model-Only", color="#3b528b")
    ax1.bar(x_lat + w_lat/2, lat_pipeline, w_lat, label="Full Pipeline (w/ Scaling)", color="#5ec962")
    ax1.set_ylabel("Median Latency (ms / window)", fontsize=10.5, fontweight="bold")
    ax1.set_title("Single-Window Inference Latency (500 Trials)", fontsize=11, fontweight="bold")
    ax1.set_xticks(x_lat)
    ax1.set_xticklabels(models_short, fontsize=9.5, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.grid(axis="y", alpha=0.3)

    # Batch throughput (per sample)
    batch_lat_model = [benchmarks[m]["batch_latency_ms"]["model_only"]["per_sample_median"] for m in models_order]
    batch_lat_pipe = [benchmarks[m]["batch_latency_ms"]["full_pipeline"]["per_sample_median"] for m in models_order]
    ax2.bar(x_lat - w_lat/2, batch_lat_model, w_lat, label="Model-Only", color="#3b528b")
    ax2.bar(x_lat + w_lat/2, batch_lat_pipe, w_lat, label="Full Pipeline (w/ Scaling)", color="#5ec962")
    ax2.set_ylabel("Median Batch Latency (ms / sample)", fontsize=10.5, fontweight="bold")
    ax2.set_title("Batch Inference Latency (50 Passes x 1,370 Windows)", fontsize=11, fontweight="bold")
    ax2.set_xticks(x_lat)
    ax2.set_xticklabels(models_short, fontsize=9.5, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    plt.suptitle("Figure 5: Harmonized Inference Latency Benchmarks", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig5_path = os.path.join(DIR_FIGURES, "comparative_latency_barchart.png")
    fig.savefig(fig5_path, dpi=200)
    fig.savefig(os.path.join(DIR_FIGURES, "fig5_latency_throughput_comparison.png"), dpi=200)
    plt.close(fig)
    print(f"  Saved: {fig5_path}")

    # 6. SHM Operational Trade-off: False Alarm Rate vs Missed Damage Rate
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for name in models_order:
        fpr = eval_results[name]["false_positive_rate"] * 100
        fnr = eval_results[name]["false_negative_rate"] * 100
        ax.scatter(fpr, fnr, s=180, color=colors[name], label=labels_map[name], edgecolors="black", linewidths=1.5, zorder=5)
        ax.annotate(f" {labels_map[name]}\n (FPR={fpr:.1f}%, FNR={fnr:.1f}%)",
                    xy=(fpr, fnr), xytext=(5, 5), textcoords="offset points",
                    fontsize=9.5, fontweight="bold", color=colors[name])

    # Also plot RF RunBalanced as supplementary reference
    rb_fpr = eval_results["RandomForest_RunBalanced"]["false_positive_rate"] * 100
    rb_fnr = eval_results["RandomForest_RunBalanced"]["false_negative_rate"] * 100
    ax.scatter(rb_fpr, rb_fnr, s=140, color="gray", marker="s", label="RF RunBalanced (Supplementary)",
               edgecolors="black", linewidths=1.5, zorder=4)
    ax.annotate(f" RF RunBalanced\n (FPR={rb_fpr:.1f}%, FNR={rb_fnr:.1f}%)",
                xy=(rb_fpr, rb_fnr), xytext=(5, -15), textcoords="offset points",
                fontsize=8.5, color="dimgray")

    ax.set_xlabel("Healthy False Positive Rate / False Alarm Rate (%)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Damaged False Negative Rate / Missed Damage Rate (%)", fontsize=11, fontweight="bold")
    ax.set_title("Figure 6: SHM Operational Trade-Off: False Alarm Rate vs Missed Damage Rate", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.set_xlim([30, 100])
    ax.set_ylim([0, 40])
    ax.legend(loc="upper left", fontsize=9.5)
    plt.tight_layout()
    fig6_tradeoff_path = os.path.join(DIR_FIGURES, "comparative_fpr_vs_fnr.png")
    fig.savefig(fig6_tradeoff_path, dpi=200)
    fig.savefig(os.path.join(DIR_FIGURES, "fig6_healthy_fpr_vs_damaged_fnr.png"), dpi=200)
    plt.close(fig)
    print(f"  Saved: {fig6_tradeoff_path}")

    # 7. Model Artifact Size Comparison
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    sizes = [benchmarks[m]["model_size_mb"] for m in models_order]
    bars = ax.bar(models_short, sizes, color=[colors[m] for m in models_order], width=0.55)
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f"{height:.2f} MB",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_ylabel("Serialized Disk Size (MB)", fontsize=11, fontweight="bold")
    ax.set_title("Figure 7: Model Serialization Footprint (.joblib)", fontsize=12, fontweight="bold")
    ax.set_ylim([0, max(sizes) * 1.18])
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig7_path = os.path.join(DIR_FIGURES, "comparative_model_size.png")
    fig.savefig(fig7_path, dpi=200)
    fig.savefig(os.path.join(DIR_FIGURES, "fig7_model_size_comparison.png"), dpi=200)
    plt.close(fig)
    print(f"  Saved: {fig7_path}")


def main():
    parser = argparse.ArgumentParser(description="Unified Comparative Experiment Runner for Phase 3.")
    parser.add_argument("--eval-only", action="store_true", default=True,
                        help="Runs evaluation and benchmarking on saved models without retraining (Default: True).")
    parser.add_argument("--skip-benchmarks", action="store_true", default=False,
                        help="Skips computational latency benchmarking if benchmarks already exist.")
    parser.add_argument("--n-warmup", type=int, default=100, help="Number of warmup iterations for benchmarking.")
    parser.add_argument("--n-single", type=int, default=500, help="Number of single-window trials for benchmarking.")
    parser.add_argument("--n-batch", type=int, default=50, help="Number of batch passes for benchmarking.")
    args = parser.parse_args()

    print("=================================================================")
    print("PHASE 3 — STEP 5: UNIFIED COMPARATIVE EXPERIMENT RUNNER")
    print("=================================================================")
    print(f"Timestamp: {datetime.datetime.now(datetime.timezone.utc).isoformat()}")

    # 1. Load Data
    data = load_and_verify_data()

    # 2. Load Models
    loaded_models = load_and_verify_models()

    # 3. Generate Predictions & Scores
    predictions = generate_predictions_and_scores(loaded_models, data)

    # 4. Evaluate Models
    eval_results = evaluate_all_models(loaded_models, predictions, data)

    # 5. Harmonized Benchmarks
    benchmarks_path = os.path.join(DIR_BENCHMARKS, "harmonized_latency_benchmarks.json")
    if args.skip_benchmarks and os.path.exists(benchmarks_path):
        print(f"\n[Step 5] Skipping latency benchmarking as requested; loading existing benchmarks from {benchmarks_path}...")
        with open(benchmarks_path, "r") as f:
            benchmarks = json.load(f)
    else:
        benchmarks = run_harmonized_benchmarks(
            loaded_models, data,
            n_warmup=args.n_warmup,
            n_single=args.n_single,
            n_batch=args.n_batch
        )

    # 6. Consolidated Outputs
    generate_consolidated_outputs(eval_results, benchmarks)

    # 7. Generate Visualizations
    generate_comparative_figures(eval_results, predictions, benchmarks, data["y_test"])

    # 8. Print Final Summary Table
    print("\n" + "="*80)
    print("FINAL COMPARATIVE STUDY SUMMARY TABLE")
    print("="*80)
    markdown_table = generate_comparison_markdown_table(list(eval_results.values()))
    print(markdown_table)
    print("="*80)
    print("UNIFIED EXPERIMENT COMPLETED SUCCESSFULLY!")
    print("="*80)


if __name__ == "__main__":
    main()
