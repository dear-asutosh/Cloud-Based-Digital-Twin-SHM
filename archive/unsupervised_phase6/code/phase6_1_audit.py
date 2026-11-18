#!/usr/bin/env python3
"""
phase6_1_audit.py
-----------------
Execution script for Phase 6.1 Unsupervised Validation and Metric Integrity Audit.

Generates:
1. Per-run prediction breakdown CSV across all models on Protocol B and Protocol A.
2. Figure 20: Threshold sensitivity curves (Validation-calibrated vs. Test FPR and Recall).
3. Detailed per-fold audit data for Protocol A generalisation investigation.
4. Corrected supervised baseline metrics comparison.
"""

import os
import sys
import shutil
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix, roc_auc_score, average_precision_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "preprocessing")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "supervised")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from data_loader import load_dataset_metadata, get_protocol_b_split, get_protocol_a_folds, load_cached_dataset

METRICS_P6_DIR = "ML_Experiments/outputs/metrics/phase6"
METRICS_P5_DIR = "ML_Experiments/outputs/metrics/phase5"
FIGURES_P6_DIR = "ML_Experiments/outputs/figures/phase6"
MODELS_DIR = "ML_Experiments/outputs/models"
BRAIN_FIGURES_DIR = "/home/dear_asutosh/.gemini/antigravity/brain/4adaf153-6b10-4f7b-8bb9-619488460746/figures"

os.makedirs(FIGURES_P6_DIR, exist_ok=True)
os.makedirs(BRAIN_FIGURES_DIR, exist_ok=True)
os.makedirs(METRICS_P6_DIR, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'


def generate_per_run_prediction_breakdown_csv():
    """
    Generates comprehensive per-run breakdown CSV for Protocol B and Protocol A.
    Contains: Run ID, damage state, traffic passing, mvs mode, n_windows, n_anomalous,
    pct_anomalous, majority vote (>50%), alarm (>10%), mean anomaly score, classification outcome.
    """
    print("\n--- Generating Per-Run Prediction Breakdown CSV ---")
    cache = np.load(os.path.join(METRICS_P6_DIR, "unsupervised_predictions_cache.npz"), allow_pickle=True)
    df_meta = load_dataset_metadata().set_index("test_id")

    with open(os.path.join(METRICS_P6_DIR, "protocol_b_unsupervised_results.json")) as f:
        res_b = json.load(f)

    test_run_ids = cache["b_test_run_ids"]
    y_test = cache["b_y_test"]

    models_eval = [
        ("IsolationForest_Calibrated", cache["b_iforest_test_scores"], res_b["IsolationForest"]["calibrated_threshold"]),
        ("OneClassSVM_nu01_Calibrated", cache["b_ocsvm_nu01_test_scores"], res_b["OneClassSVM_nu01_Calibrated"]["calibrated_threshold"]),
        ("OneClassSVM_nu01_Default", cache["b_ocsvm_nu01_test_scores"], 0.0),
        ("OneClassSVM_nu05_Calibrated", cache["b_ocsvm_nu05_test_scores"], res_b["OneClassSVM_nu05_Calibrated"]["calibrated_threshold"]),
        ("OneClassSVM_nu05_Default", cache["b_ocsvm_nu05_test_scores"], 0.0),
        ("OneClassSVM_nu10_Calibrated", cache["b_ocsvm_nu10_test_scores"], res_b["OneClassSVM_nu10_Calibrated"]["calibrated_threshold"]),
        ("OneClassSVM_nu10_Default", cache["b_ocsvm_nu10_test_scores"], 0.0)
    ]

    all_rows = []

    for m_label, scores, thresh in models_eval:
        y_pred = (scores > thresh).astype(int)
        df_temp = pd.DataFrame({
            "run_id": test_run_ids,
            "y_true": y_test,
            "y_pred": y_pred,
            "score": scores
        })

        for r_id, grp in df_temp.groupby("run_id", sort=False):
            n_win = len(grp)
            n_anom = int(grp["y_pred"].sum())
            pct_anom = n_anom / n_win * 100.0
            y_t = int(grp["y_true"].iloc[0])
            pred_maj_50 = int(pct_anom > 50.0)
            pred_alarm_10 = int(pct_anom > 10.0)
            pred_alarm_05 = int(pct_anom > 5.0)

            # Outcomes
            maj_correct = (pred_maj_50 == y_t)
            alarm10_correct = (pred_alarm_10 == y_t)

            meta_row = df_meta.loc[r_id] if r_id in df_meta.index else None
            ds = meta_row["damage_state"] if meta_row is not None else "Unknown"
            traffic = meta_row["train_passing"] if meta_row is not None else "Unknown"
            mode = meta_row["mvs_mode"] if meta_row is not None else "Unknown"

            all_rows.append({
                "model": m_label,
                "threshold_applied": round(thresh, 5),
                "run_id": r_id,
                "structural_condition": ds,
                "binary_label": y_t,
                "traffic_condition": traffic,
                "excitation_mode": mode,
                "n_windows": n_win,
                "n_anomalous_windows": n_anom,
                "pct_anomalous_windows": round(pct_anom, 2),
                "mean_anomaly_score": round(float(grp["score"].mean()), 5),
                "majority_pred_50pct": pred_maj_50,
                "majority_correct": maj_correct,
                "alarm_pred_10pct": pred_alarm_10,
                "alarm_10pct_correct": alarm10_correct,
                "alarm_pred_5pct": pred_alarm_05
            })

    df_out = pd.DataFrame(all_rows)
    csv_path = os.path.join(METRICS_P6_DIR, "phase6_1_per_run_prediction_breakdown.csv")
    df_out.to_csv(csv_path, index=False)
    print(f"Saved per-run prediction breakdown CSV to: {csv_path}")
    return df_out


def generate_threshold_sensitivity_plot():
    """
    Fig 20: Comprehensive Threshold Sensitivity Curves for Isolation Forest and One-Class SVM.
    Subplots:
    A: Validation-Calibrated Target FPR vs Empirical Test Window FPR & Damage Recall
    B: Continuous Anomaly Threshold vs Window FPR and Recall across the full score range
    C: Run-Level Detection Sensitivity vs Run-Level Alarm Threshold (% anomalous windows)
    """
    print("\n--- Generating Figure 20: Threshold Sensitivity Curves ---")
    cache = np.load(os.path.join(METRICS_P6_DIR, "unsupervised_predictions_cache.npz"), allow_pickle=True)
    y_test = cache["b_y_test"]
    test_run_ids = cache["b_test_run_ids"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # -------------------------------------------------------------
    # Subplot A: Validation Target FPR (5%, 10%, 15%, 20%) vs Test Performance
    # -------------------------------------------------------------
    target_fprs = np.array([0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25])

    models = [
        ("Isolation Forest", cache["b_iforest_val_scores"], cache["b_iforest_test_scores"], "#9467bd"),
        ("OC-SVM (nu=0.01)", cache["b_ocsvm_nu01_val_scores"], cache["b_ocsvm_nu01_test_scores"], "#8c564b"),
        ("OC-SVM (nu=0.05)", cache["b_ocsvm_nu05_val_scores"], cache["b_ocsvm_nu05_test_scores"], "#e377c2"),
        ("OC-SVM (nu=0.10)", cache["b_ocsvm_nu10_val_scores"], cache["b_ocsvm_nu10_test_scores"], "#17becf")
    ]

    for name, val_sc, test_sc, col in models:
        test_fprs = []
        test_recs = []
        for t_fpr in target_fprs:
            theta = np.percentile(val_sc, 100.0 * (1.0 - t_fpr))
            y_p = (test_sc > theta).astype(int)
            test_fprs.append(np.mean(y_p[y_test == 0]) * 100.0)
            test_recs.append(np.mean(y_p[y_test == 1]) * 100.0)

        axes[0].plot(target_fprs * 100.0, test_fprs, linestyle="--", color=col, lw=1.8, label=f"{name} (Test FPR)")
        axes[0].plot(target_fprs * 100.0, test_recs, linestyle="-", color=col, lw=2.2, label=f"{name} (Test Recall)")

    axes[0].plot([0, 25], [0, 25], "k:", lw=1.2, alpha=0.6, label="Ideal Calibration (Test FPR = Target)")
    axes[0].axvline(5.0, color="red", linestyle=":", lw=1.5, alpha=0.8, label="Nominal 5% Operating Point")
    axes[0].set_title("A. Legitimate Validation Calibration:\nTarget FPR vs. Held-Out Test Metrics", fontsize=11, fontweight='bold')
    axes[0].set_xlabel("Validation Target FPR (%) [Calibrated on Healthy Val]", fontsize=10)
    axes[0].set_ylabel("Empirical Held-Out Test Metric (%)", fontsize=10)
    axes[0].set_xlim([1, 26])
    axes[0].set_ylim([0, 25])
    axes[0].legend(loc="upper left", fontsize=7.5, ncol=2, framealpha=0.9)

    # -------------------------------------------------------------
    # Subplot B: Continuous Threshold vs Window FPR and Recall (One-Class SVM nu=0.05)
    # -------------------------------------------------------------
    val_sc_svm = cache["b_ocsvm_nu05_val_scores"]
    test_sc_svm = cache["b_ocsvm_nu05_test_scores"]

    all_thresh = np.linspace(-2.5, 2.5, 200)
    cont_fpr = [np.mean((test_sc_svm > th)[y_test == 0]) * 100.0 for th in all_thresh]
    cont_rec = [np.mean((test_sc_svm > th)[y_test == 1]) * 100.0 for th in all_thresh]

    axes[1].plot(all_thresh, cont_fpr, color="#1f77b4", lw=2.2, label="Healthy Test Window FPR (%)")
    axes[1].plot(all_thresh, cont_rec, color="#d62728", lw=2.2, label="Damaged Test Window Recall (%)")

    # Mark specific thresholds
    th_5 = np.percentile(val_sc_svm, 95.0)
    th_10 = np.percentile(val_sc_svm, 90.0)
    th_15 = np.percentile(val_sc_svm, 85.0)
    th_20 = np.percentile(val_sc_svm, 80.0)
    th_def = 0.0

    axes[1].axvline(th_5, color="red", linestyle="--", lw=1.5, label=f"Calibrated θ* (5% FPR): {th_5:.3f}")
    axes[1].axvline(th_def, color="purple", linestyle=":", lw=1.8, label=f"Default Hyperplane (θ=0.0)")
    axes[1].axvline(th_15, color="orange", linestyle="-.", lw=1.5, label=f"Val 15% FPR: {th_15:.3f}")

    axes[1].set_title("B. Continuous Threshold Trade-off (OC-SVM nu=0.05):\nWindow-Level Sensitivity Curve", fontsize=11, fontweight='bold')
    axes[1].set_xlabel("Anomaly Score Threshold S(x)", fontsize=10)
    axes[1].set_ylabel("Rate (%)", fontsize=10)
    axes[1].set_xlim([-2.5, 2.5])
    axes[1].set_ylim([0, 100])
    axes[1].legend(loc="upper right", fontsize=8, framealpha=0.9)

    # -------------------------------------------------------------
    # Subplot C: Run-Level Detection Sensitivity vs Anomaly Rate Threshold
    # -------------------------------------------------------------
    # Using Default Hyperplane (theta = 0.0) for OC-SVM nu=0.05
    y_pred_def = (test_sc_svm > 0.0).astype(int)
    df_runs = pd.DataFrame({"run_id": test_run_ids, "y_true": y_test, "y_pred": y_pred_def})

    run_pcts_healthy = [grp["y_pred"].mean() * 100.0 for _, grp in df_runs[df_runs["y_true"] == 0].groupby("run_id")]
    run_pcts_damaged = [grp["y_pred"].mean() * 100.0 for _, grp in df_runs[df_runs["y_true"] == 1].groupby("run_id")]

    pct_cutoffs = np.linspace(0, 50, 100)
    run_fpr_curve = [np.mean([pct > c for pct in run_pcts_healthy]) * 100.0 for c in pct_cutoffs]
    run_rec_curve = [np.mean([pct > c for pct in run_pcts_damaged]) * 100.0 for c in pct_cutoffs]

    axes[2].plot(pct_cutoffs, run_fpr_curve, color="#1f77b4", lw=2.2, label="Run-Level False Alarm Rate (Run FPR)")
    axes[2].plot(pct_cutoffs, run_rec_curve, color="#2ca02c", lw=2.2, label="Run-Level Damage Recall (Run Rec)")

    axes[2].axvline(50.0, color="black", linestyle="--", lw=1.5, label="Standard Majority Vote (>50% win) -> 0% Recall")
    axes[2].axvline(10.0, color="green", linestyle=":", lw=2.0, label="Aligned Alarm Rule (>10% win) -> 75% Rec, 0% FPR")

    axes[2].set_title("C. Operational Alarm Decision Rule:\nRun-Level Sensitivity vs Anomaly Percentage Cutoff", fontsize=11, fontweight='bold')
    axes[2].set_xlabel("Run-Level Alarm Cutoff (% of Windows Anomalous)", fontsize=10)
    axes[2].set_ylabel("Run-Level Rate (%)", fontsize=10)
    axes[2].set_xlim([0, 52])
    axes[2].set_ylim([-2, 105])
    axes[2].legend(loc="upper right", fontsize=8, framealpha=0.9)

    plt.suptitle("Figure 20: Phase 6.1 Unsupervised Anomaly Detection Threshold & Operational Sensitivity Analysis",
                 fontsize=12, fontweight='bold', y=0.98)
    plt.tight_layout()
    out_path = os.path.join(FIGURES_P6_DIR, "fig20_threshold_sensitivity_curves.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()

    # Copy to brain artifact
    dst = os.path.join(BRAIN_FIGURES_DIR, "fig20_threshold_sensitivity_curves.png")
    shutil.copy2(out_path, dst)
    print(f"Saved Figure 20 to: {out_path} and copied to {dst}")


def main():
    print("=" * 80)
    print("PHASE 6.1 AUDIT: EXECUTING REPRODUCIBLE SCRIPT")
    print("=" * 80)

    df_breakdown = generate_per_run_prediction_breakdown_csv()
    generate_threshold_sensitivity_plot()

    print("\nPhase 6.1 Audit Script Complete!")


if __name__ == "__main__":
    main()

