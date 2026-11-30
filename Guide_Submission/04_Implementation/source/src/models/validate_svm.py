#!/usr/bin/env python3
"""
validate_svm.py
---------------
Step 2: Training and validation script for SVM (RBF) on Protocol B.

Strict Protocol Checks:
- Raw features loaded without prior scaling (StandardScaler is in Pipeline).
- Verifies shapes: Train (10932, 288), Test (1370, 288).
- Verifies zero NaNs, zero Infs.
- Verifies train/test run isolation (zero overlap).
- Verifies Scaler is fitted strictly on training data.
- Measures training time, artifact size, loading time, and inference latencies.
- Evaluates discrete predictions and continuous decision scores (ROC-AUC, PR-AUC).
- Verifies 100% serialization fidelity.
- Saves all artifacts to results/phase3_comparative/.
"""

import os
import sys
import time
import json
import joblib
import numpy as np
import matplotlib.pyplot as plt

# Insert src directories into path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
sys.path.insert(0, os.path.join(SRC_DIR, "models"))
sys.path.insert(0, os.path.join(SRC_DIR, "preprocessing"))
sys.path.insert(0, os.path.join(SRC_DIR, "evaluation"))

from svm_model import build_svm_pipeline, train_svm, predict_svm, predict_decision_scores, save_svm, load_svm
from data_loader import load_dataset_metadata, get_protocol_b_split, get_partition_data, DEFAULT_CACHE_DIR
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

def run_validation():
    print("=================================================================")
    print("PHASE 3 — STEP 2: SVM (RBF) IMPLEMENTATION & INITIAL EXPERIMENT")
    print("=================================================================")

    # 1. Output directories (written under 04_Implementation/outputs/ to preserve 05_Experimental_Results/)
    GUIDE_ROOT = os.path.abspath(os.path.join(SRC_DIR, "..", "..", ".."))
    OUT_DIR = os.path.join(GUIDE_ROOT, "04_Implementation", "outputs", "phase3_comparative")
    DIR_MODELS = os.path.join(OUT_DIR, "models")
    DIR_METRICS = os.path.join(OUT_DIR, "metrics")
    DIR_FIGURES = os.path.join(OUT_DIR, "figures")
    DIR_CONFIG = os.path.join(OUT_DIR, "config")
    DIR_REPORTS = os.path.join(OUT_DIR, "reports")

    for d in [DIR_MODELS, DIR_METRICS, DIR_FIGURES, DIR_CONFIG, DIR_REPORTS]:
        os.makedirs(d, exist_ok=True)

    # 2. Data Integrity and Loading
    print("\n[Step 2.1] Loading and verifying Protocol B data partitions...")
    df_meta = load_dataset_metadata()
    split = get_protocol_b_split(df_meta)
    train_runs = split["train_runs"]
    test_runs = split["test_runs"]

    # Verify zero overlap
    overlap = set(train_runs).intersection(set(test_runs))
    assert len(overlap) == 0, f"DATA LEAKAGE: Overlapping runs: {overlap}"
    assert len(train_runs) == 40, f"Expected 40 training runs, found {len(train_runs)}"
    assert len(test_runs) == 10, f"Expected 10 test runs, found {len(test_runs)}"

    # Load unscaled raw features (StandardScaler will be fitted inside Pipeline)
    data = get_partition_data(train_runs, test_runs, cache_dir=DEFAULT_CACHE_DIR, scale_features=False)

    X_train = data["X_train"]
    y_train = data["y_train"]
    train_runs_arr = data["train_runs"]

    X_test = data["X_test"]
    y_test = data["y_test"]
    test_runs_arr = data["test_runs"]

    # Integrity Assertions
    print(f"  Training feature matrix: {X_train.shape} (Expected: 10932, 288)")
    print(f"  Testing feature matrix:  {X_test.shape} (Expected: 1370, 288)")
    assert X_train.shape == (10932, 288), f"Unexpected train shape: {X_train.shape}"
    assert X_test.shape == (1370, 288), f"Unexpected test shape: {X_test.shape}"

    assert not np.isnan(X_train).any(), "NaN found in X_train"
    assert not np.isinf(X_train).any(), "Inf found in X_train"
    assert not np.isnan(X_test).any(), "NaN found in X_test"
    assert not np.isinf(X_test).any(), "Inf found in X_test"

    # Label integrity
    train_classes = np.unique(y_train)
    test_classes = np.unique(y_test)
    print(f"  Training label distribution: Healthy(0)={np.sum(y_train==0)}, Damaged(1)={np.sum(y_train==1)}")
    print(f"  Testing label distribution:  Healthy(0)={np.sum(y_test==0)}, Damaged(1)={np.sum(y_test==1)}")
    assert np.array_equal(train_classes, [0, 1]), f"Unexpected train classes: {train_classes}"
    assert np.array_equal(test_classes, [0, 1]), f"Unexpected test classes: {test_classes}"

    # 3. Build SVM Pipeline
    print("\n[Step 2.2] Building SVM Pipeline (StandardScaler + SVC)...")
    svm_pipeline = build_svm_pipeline(
        C=1.0,
        gamma="scale",
        class_weight="balanced",
        probability=False,
        random_state=42
    )
    print("  Pipeline steps:", [step[0] for step in svm_pipeline.steps])

    # 4. Train Model
    print("\n[Step 2.3] Training SVM model on training partition...")
    t0_train = time.time()
    trained_pipeline, training_time = train_svm(svm_pipeline, X_train, y_train)
    print(f"  Training completed in: {training_time:.2f} seconds")

    # Verify scaler in pipeline was fitted strictly on training data
    fitted_scaler = trained_pipeline.named_steps["scaler"]
    train_mean = np.mean(X_train, axis=0)
    scaler_mean = fitted_scaler.mean_
    mean_diff = np.max(np.abs(train_mean - scaler_mean))
    print(f"  Verification: Max absolute difference between training mean and fitted scaler mean: {mean_diff:.2e}")
    assert mean_diff < 1e-10, "Scaler was not strictly fitted on training data!"

    # 5. Serialization and Loading Validation
    print("\n[Step 2.4] Serializing model and validating reproducibility...")
    model_path = os.path.join(DIR_MODELS, "svm_rbf_protocol_b.joblib")
    save_svm(trained_pipeline, model_path)
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"  Saved model size: {model_size_mb:.2f} MB")

    t0_load = time.time()
    loaded_pipeline = load_svm(model_path)
    load_time = time.time() - t0_load
    print(f"  Loaded model in: {load_time:.4f} seconds")

    # Check prediction match
    in_memory_preds = predict_svm(trained_pipeline, X_test)
    loaded_preds = predict_svm(loaded_pipeline, X_test)
    assert np.array_equal(in_memory_preds, loaded_preds), "Loaded model predictions do not match in-memory model!"
    print("  Serialization check passed: 100% exact match between in-memory and deserialized model.")

    # 6. Test Set Evaluation
    print("\n[Step 2.5] Evaluating on independent test partition (1370 windows)...")
    y_pred = in_memory_preds
    decision_scores = predict_decision_scores(trained_pipeline, X_test)

    # Core metrics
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

    roc_auc = roc_auc_score(y_test, decision_scores)
    pr_auc = average_precision_score(y_test, decision_scores)

    print(f"  Accuracy:         {acc * 100:.2f}%")
    print(f"  Macro Precision:  {prec_macro * 100:.2f}%")
    print(f"  Macro Recall:     {rec_macro * 100:.2f}%")
    print(f"  Macro-F1:         {f1_macro * 100:.2f}%")
    print(f"  Healthy (Class 0): Precision={prec_per_class[0]*100:.2f}%, Recall={rec_per_class[0]*100:.2f}%, F1={f1_per_class[0]*100:.2f}%")
    print(f"  Damaged (Class 1): Precision={prec_per_class[1]*100:.2f}%, Recall={rec_per_class[1]*100:.2f}%, F1={f1_per_class[1]*100:.2f}%")
    print(f"  Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"  False Positive Rate (FPR): {fpr * 100:.2f}% ({fp}/{tn+fp})")
    print(f"  False Negative Rate (FNR): {fnr * 100:.2f}% ({fn}/{tp+fn})")
    print(f"  ROC-AUC (decision scores): {roc_auc:.4f}")
    print(f"  PR-AUC (decision scores):  {pr_auc:.4f}")

    # 7. Computational Benchmarks
    print("\n[Step 2.6] Benchmarking inference latency...")
    # Warm-up
    for _ in range(50):
        _ = predict_svm(trained_pipeline, X_test[:1])

    # Single-window latency measurements (200 trials)
    single_latencies_ms = []
    for i in range(200):
        sample = X_test[i:i+1]
        t0 = time.perf_counter()
        _ = predict_svm(trained_pipeline, sample)
        single_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_single_lat = float(np.mean(single_latencies_ms))
    median_single_lat = float(np.median(single_latencies_ms))

    # Batch latency (over 1370 samples)
    t0_batch = time.perf_counter()
    _ = predict_svm(trained_pipeline, X_test)
    batch_time_ms = (time.perf_counter() - t0_batch) * 1000.0
    batch_lat_per_sample_ms = batch_time_ms / len(X_test)

    print(f"  Single-sample latency: Mean={mean_single_lat:.4f} ms, Median={median_single_lat:.4f} ms")
    print(f"  Batch latency (1370 samples): Total={batch_time_ms:.2f} ms ({batch_lat_per_sample_ms:.4f} ms/sample)")

    # 8. Save Configuration and Metrics JSON
    config_dict = {
        "model_name": "SVM_RBF",
        "kernel": "rbf",
        "C": 1.0,
        "gamma": "scale",
        "class_weight": "balanced",
        "probability": False,
        "random_state": 42,
        "preprocessing": "StandardScaler inside sklearn.pipeline.Pipeline",
        "training_runs": train_runs,
        "test_runs": test_runs,
        "n_train_windows": len(X_train),
        "n_test_windows": len(X_test),
        "n_features": 288
    }
    with open(os.path.join(DIR_CONFIG, "svm_config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)

    metrics_dict = {
        "model_name": "SVM_RBF",
        "accuracy": float(acc),
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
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
        "benchmarks": {
            "training_time_sec": float(training_time),
            "model_size_mb": float(model_size_mb),
            "load_time_sec": float(load_time),
            "single_sample_latency_mean_ms": float(mean_single_lat),
            "single_sample_latency_median_ms": float(median_single_lat),
            "batch_latency_total_ms": float(batch_time_ms),
            "batch_latency_per_sample_ms": float(batch_lat_per_sample_ms)
        }
    }
    with open(os.path.join(DIR_METRICS, "svm_metrics.json"), "w") as f:
        json.dump(metrics_dict, f, indent=2)

    # 9. Plot Confusion Matrix
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    classes = ["Healthy (UDS)", "Damaged (DS)"]
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=classes,
        yticklabels=classes,
        title="SVM (RBF) Confusion Matrix\nProtocol B Locked Test Set",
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
    fig_path = os.path.join(DIR_FIGURES, "svm_confusion_matrix.png")
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"\n[Step 2.7] Saved figure: {fig_path}")

    print("\n=================================================================")
    print("SVM EXPERIMENT COMPLETED SUCCESSFULLY!")
    print("=================================================================")

if __name__ == "__main__":
    run_validation()

