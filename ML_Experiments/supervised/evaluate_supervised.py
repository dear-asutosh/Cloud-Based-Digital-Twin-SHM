#!/usr/bin/env python3
"""
evaluate_supervised.py
----------------------
Generates publication-quality comparative evaluation figures and tables for Phase 5.

Produces:
1. Fig 6: Confusion matrices (Window-Level and Run-Level) for Random Forest and XGBoost.
2. Fig 7: ROC and Precision-Recall Curves on the Independent Benchmark (Protocol B).
3. Fig 8: Protocol A 5-Fold Group Cross-Validation Performance Comparison (Mean ± Std).
4. Fig 9: Objective D Operational Confounder Audit: False-Positive Rates during Train-Crossing vs. Quiet.
5. Saves summary metric tables to Markdown and JSON.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import roc_curve, precision_recall_curve, auc

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "preprocessing")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from data_loader import load_dataset_metadata, get_protocol_b_split, load_cached_dataset

METRICS_DIR = "ML_Experiments/outputs/metrics/phase5"
FIGURES_DIR = "ML_Experiments/outputs/figures/phase5"
MODELS_DIR = "ML_Experiments/outputs/models"
os.makedirs(FIGURES_DIR, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'


def plot_confusion_matrices():
    """Plots window-level and run-level confusion matrices for Protocol B."""
    with open(os.path.join(METRICS_DIR, "protocol_b_binary_results.json")) as f:
        res = json.load(f)

    models = ["RandomForest_RunBalanced", "XGBoost"]
    display_names = ["Random Forest (Run-Balanced)", "XGBoost (Hist Gradient)"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    for idx, (m_key, d_name) in enumerate(zip(models, display_names)):
        m_data = res[m_key]
        cm_win = np.array(m_data["window_confusion_matrix"])
        cm_run = np.array(m_data["run_confusion_matrix"])

        # Row 1: Window-Level
        im1 = axes[0, idx].imshow(cm_win, interpolation='nearest', cmap=plt.cm.Blues)
        axes[0, idx].set_title(f"{d_name}\nWindow-Level (N={m_data['n_test_windows']})", fontsize=11, fontweight='bold')
        axes[0, idx].set_xticks([0, 1])
        axes[0, idx].set_yticks([0, 1])
        axes[0, idx].set_xticklabels(["Healthy", "Damaged"], fontsize=10)
        axes[0, idx].set_yticklabels(["Healthy", "Damaged"], fontsize=10)
        axes[0, idx].set_ylabel("True Condition", fontsize=10)
        axes[0, idx].set_xlabel("Predicted Condition", fontsize=10)

        # Annotate numbers
        thresh_win = cm_win.max() / 2.
        for i in range(2):
            for j in range(2):
                val = cm_win[i, j]
                axes[0, idx].text(j, i, f"{val:,}\n({val/cm_win.sum()*100:.1f}%)",
                                  ha="center", va="center",
                                  color="white" if val > thresh_win else "black", fontsize=10)

        # Row 2: Run-Level
        im2 = axes[1, idx].imshow(cm_run, interpolation='nearest', cmap=plt.cm.Greens)
        axes[1, idx].set_title(f"{d_name}\nRun-Level (N={m_data['n_test_runs']} Physical Runs)", fontsize=11, fontweight='bold')
        axes[1, idx].set_xticks([0, 1])
        axes[1, idx].set_yticks([0, 1])
        axes[1, idx].set_xticklabels(["Healthy", "Damaged"], fontsize=10)
        axes[1, idx].set_yticklabels(["Healthy", "Damaged"], fontsize=10)
        axes[1, idx].set_ylabel("True Condition", fontsize=10)
        axes[1, idx].set_xlabel("Predicted Condition", fontsize=10)

        thresh_run = cm_run.max() / 2.
        for i in range(2):
            for j in range(2):
                val = cm_run[i, j]
                axes[1, idx].text(j, i, f"{val}\n({val/cm_run.sum()*100:.0f}%)",
                                  ha="center", va="center",
                                  color="white" if val > thresh_run else "black", fontsize=11, fontweight='bold')

    plt.suptitle("Figure 6: Confusion Matrices on Independent Benchmark (Protocol B: 10 Held-Out Runs)",
                 fontsize=13, fontweight='bold', y=0.99)
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig6_confusion_matrices.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_roc_pr_curves():
    """Generates ROC and Precision-Recall Curves for Protocol B models."""
    df_meta = load_dataset_metadata()
    split_b = get_protocol_b_split(df_meta)
    test_run_ids = split_b["test_runs"]
    train_run_ids = split_b["train_runs"]

    train_cache = load_cached_dataset(stride_mode="train")
    test_cache = load_cached_dataset(stride_mode="test")

    train_mask = np.isin(train_cache["run_ids"], train_run_ids)
    test_mask = np.isin(test_cache["run_ids"], test_run_ids)

    X_train_raw = train_cache["features"][train_mask]
    X_test_raw = test_cache["features"][test_mask]
    y_test = test_cache["binary_labels"][test_mask]

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    scaler.fit(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    # Load trained models
    rf_mod = joblib.load(os.path.join(MODELS_DIR, "rf_binary_protocol_b_rb.joblib"))
    xgb_mod = joblib.load(os.path.join(MODELS_DIR, "xgb_binary_protocol_b.joblib"))

    rf_probs = rf_mod.predict_proba(X_test)[:, 1]
    xgb_probs = xgb_mod.predict_proba(X_test)[:, 1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    models_eval = [
        ("Random Forest (Run-Balanced)", rf_probs, "#1f77b4"),
        ("XGBoost", xgb_probs, "#ff7f0e")
    ]

    for name, probs, col in models_eval:
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_val = auc(fpr, tpr)
        ax1.plot(fpr, tpr, color=col, lw=2.0, label=f"{name} (AUC = {roc_val:.4f})")

        prec, rec, _ = precision_recall_curve(y_test, probs)
        pr_val = auc(rec, prec)
        ax2.plot(rec, prec, color=col, lw=2.0, label=f"{name} (PR-AUC = {pr_val:.4f})")

    ax1.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5, label="Random Guess (0.5000)")
    ax1.set_title("A. Receiver Operating Characteristic (ROC)", fontsize=11, fontweight='bold')
    ax1.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=10)
    ax1.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=10)
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2.set_title("B. Precision-Recall Curve", fontsize=11, fontweight='bold')
    ax2.set_xlabel("Recall (Coverage of Damage)", fontsize=10)
    ax2.set_ylabel("Precision (Positive Predictive Value)", fontsize=10)
    ax2.legend(loc="lower left", fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.suptitle("Figure 7: ROC and Precision-Recall Curves on Held-Out Test Runs (Protocol B)",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig7_roc_pr_curves.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_protocol_a_cv_comparison():
    """Compares 5-Fold Stratified Group CV metrics across models."""
    with open(os.path.join(METRICS_DIR, "protocol_a_cv_binary_results.json")) as f:
        cv_data = json.load(f)

    models = ["RandomForest", "XGBoost"]
    labels = ["Random Forest", "XGBoost"]
    colors = ["#1f77b4", "#ff7f0e"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 1. Window-Level vs Run-Level F1-Score
    w_f1_means = [cv_data[m]["summary"]["window_f1_macro_mean"] for m in models]
    w_f1_stds = [cv_data[m]["summary"]["window_f1_macro_std"] for m in models]
    r_f1_means = [cv_data[m]["summary"]["run_f1_macro_mean"] for m in models]
    r_f1_stds = [cv_data[m]["summary"]["run_f1_macro_std"] for m in models]

    x = np.arange(len(models))
    width = 0.35

    axes[0].bar(x - width/2, w_f1_means, width, yerr=w_f1_stds, label="Window-Level Macro F1",
                capsize=5, color=colors, alpha=0.7, edgecolor='black')
    axes[0].bar(x + width/2, r_f1_means, width, yerr=r_f1_stds, label="Run-Level Macro F1",
                capsize=5, color=colors, alpha=0.95, edgecolor='black', hatch='//')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=10)
    axes[0].set_ylabel("Macro F1-Score", fontsize=10)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_title("A. Cross-Validated Macro F1 (Mean ± Std)", fontsize=11, fontweight='bold')
    axes[0].legend(loc="lower right", fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # 2. False-Positive Rate (FPR) on Healthy State
    w_fpr_means = [cv_data[m]["summary"]["window_fpr_mean"] * 100 for m in models]
    w_fpr_stds = [cv_data[m]["summary"]["window_fpr_std"] * 100 for m in models]
    r_fpr_means = [cv_data[m]["summary"]["run_fpr_mean"] * 100 for m in models]
    r_fpr_stds = [cv_data[m]["summary"]["run_fpr_std"] * 100 for m in models]

    axes[1].bar(x - width/2, w_fpr_means, width, yerr=w_fpr_stds, label="Window FPR (%)",
                capsize=5, color='#d62728', alpha=0.7, edgecolor='black')
    axes[1].bar(x + width/2, r_fpr_means, width, yerr=r_fpr_stds, label="Run FPR (%)",
                capsize=5, color='#d62728', alpha=0.95, edgecolor='black', hatch='//')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=10)
    axes[1].set_ylabel("False-Positive Rate (%)", fontsize=10)
    axes[1].set_ylim(0.0, 105.0)
    axes[1].set_title("B. False-Alarm Rate (Lower is Better)", fontsize=11, fontweight='bold')
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(True, alpha=0.3)

    # 3. ROC-AUC and PR-AUC
    roc_means = [cv_data[m]["summary"]["window_roc_auc_mean"] for m in models]
    roc_stds = [cv_data[m]["summary"]["window_roc_auc_std"] for m in models]
    pr_means = [cv_data[m]["summary"]["window_pr_auc_mean"] for m in models]
    pr_stds = [cv_data[m]["summary"]["window_pr_auc_std"] for m in models]

    axes[2].bar(x - width/2, roc_means, width, yerr=roc_stds, label="ROC-AUC",
                capsize=5, color='#9467bd', alpha=0.7, edgecolor='black')
    axes[2].bar(x + width/2, pr_means, width, yerr=pr_stds, label="PR-AUC",
                capsize=5, color='#8c564b', alpha=0.85, edgecolor='black')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=10)
    axes[2].set_ylabel("Area Under Curve", fontsize=10)
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_title("C. Discriminative Power (ROC vs PR AUC)", fontsize=11, fontweight='bold')
    axes[2].legend(loc="lower right", fontsize=9)
    axes[2].grid(True, alpha=0.3)

    plt.suptitle("Figure 8: Protocol A 5-Fold Stratified Group Cross-Validation Across All 50 Physical Runs",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig8_protocol_a_cv_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def plot_objective_d_operational_confounders():
    """Visualizes FPR and Recall under Quiet vs. Train-Passing conditions."""
    with open(os.path.join(METRICS_DIR, "protocol_b_binary_results.json")) as f:
        res = json.load(f)

    models = ["RandomForest_RunBalanced", "XGBoost"]
    labels = ["Random Forest", "XGBoost"]

    fpr_quiet = [res[m]["confounder_audit"]["fpr_healthy_quiet"] * 100 for m in models]
    fpr_train = [res[m]["confounder_audit"]["fpr_healthy_train"] * 100 for m in models]

    rec_quiet = [res[m]["confounder_audit"]["recall_damaged_quiet"] * 100 for m in models]
    rec_train = [res[m]["confounder_audit"]["recall_damaged_train"] * 100 for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(models))
    width = 0.35

    # False Positive Rates
    ax1.bar(x - width/2, fpr_quiet, width, label="Healthy — Quiet Conditions", color='#2ca02c', edgecolor='black', alpha=0.85)
    ax1.bar(x + width/2, fpr_train, width, label="Healthy — Train Crossing Active", color='#d62728', edgecolor='black', alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_ylabel("False-Positive Rate (%)", fontsize=10)
    ax1.set_title("A. False-Alarm Susceptibility to Railway Train Passages", fontsize=11, fontweight='bold')
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Damage Recalls
    ax2.bar(x - width/2, rec_quiet, width, label="Damaged — Quiet Conditions", color='#1f77b4', edgecolor='black', alpha=0.85)
    ax2.bar(x + width/2, rec_train, width, label="Damaged — Train Crossing Active", color='#ff7f0e', edgecolor='black', alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=10)
    ax2.set_ylabel("Damage Detection Recall (%)", fontsize=10)
    ax2.set_ylim(0, 105)
    ax2.set_title("B. Damage Detection Recall Under Operational Traffic", fontsize=11, fontweight='bold')
    ax2.legend(loc="lower left", fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.suptitle("Figure 9: Objective D Operational Confounder Audit (Impact of Adjacent Railway Traffic)",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig9_operational_confounder_audit.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    plot_confusion_matrices()
    plot_roc_pr_curves()
    plot_protocol_a_cv_comparison()
    plot_objective_d_operational_confounders()
    print("All Phase 5 evaluation figures generated successfully!")
