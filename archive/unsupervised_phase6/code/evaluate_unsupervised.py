#!/usr/bin/env python3
"""
evaluate_unsupervised.py
------------------------
Generates publication-quality diagnostic plots and figures for Phase 6
Unsupervised Structural Anomaly Detection on the Hell Bridge dataset.

Produces:
1. Fig 14: Anomaly Score Distributions (Healthy Quiet vs. Healthy Train vs. Local Damaged vs. Global Damaged)
2. Fig 15: Confusion Matrices (Window-Level & Run-Level Majority Vote) for Protocol B
3. Fig 16: ROC and Precision-Recall Curves (Unsupervised vs. Supervised Baselines & Prevalence Baseline)
4. Fig 17: Protocol A 5-Fold Group CV Comparison (Mean +/- Std)
5. Fig 18: Objective D Operational Traffic Confounder Audit (Quiet vs. Train-Passing FPR & Recall)
6. Fig 19: Damage Severity Sensitivity Profile (Recall across DS1 through DS8)
7. Automatically copies figures to brain artifact directory.
"""

import os
import sys
import shutil
import json
import joblib
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, auc, confusion_matrix

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "preprocessing")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "supervised")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from data_loader import load_dataset_metadata, get_protocol_b_split, load_cached_dataset
try:
    from cnn_1d import Conv1DNet, ChannelNormalizer, predict_1d_cnn
except ImportError:
    Conv1DNet = ChannelNormalizer = predict_1d_cnn = None

METRICS_P6_DIR = "ML_Experiments/outputs/metrics/phase6"
METRICS_P5_DIR = "ML_Experiments/outputs/metrics/phase5"
FIGURES_P6_DIR = "ML_Experiments/outputs/figures/phase6"
MODELS_DIR = "ML_Experiments/outputs/models"
BRAIN_FIGURES_DIR = "/home/dear_asutosh/.gemini/antigravity/brain/4adaf153-6b10-4f7b-8bb9-619488460746/figures"

os.makedirs(FIGURES_P6_DIR, exist_ok=True)
os.makedirs(BRAIN_FIGURES_DIR, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8


def copy_to_brain(filename: str):
    """Copies a generated figure to the brain artifact directory."""
    src = os.path.join(FIGURES_P6_DIR, filename)
    dst = os.path.join(BRAIN_FIGURES_DIR, filename)
    shutil.copy2(src, dst)
    print(f"Copied figure to brain artifact: {dst}")


def plot_fig14_score_distributions():
    """
    Fig 14: Anomaly score distributions across Healthy Quiet, Healthy Train, Local Damage, Global Damage.
    """
    print("\nGenerating Figure 14: Anomaly Score Distributions...")
    cache = np.load(os.path.join(METRICS_P6_DIR, "unsupervised_predictions_cache.npz"), allow_pickle=True)
    df_meta = load_dataset_metadata()
    df_meta_by_id = df_meta.set_index("test_id")

    test_run_ids = cache["b_test_run_ids"]
    y_test = cache["b_y_test"]

    ds_series = pd.Series(test_run_ids).map(df_meta_by_id["damage_state"]).values
    tp_series = pd.Series(test_run_ids).map(df_meta_by_id["train_passing"]).values

    # Cohort masks
    m_h_quiet = (y_test == 0) & (tp_series == "No")
    m_h_train = (y_test == 0) & (tp_series == "Yes")
    m_local = np.isin(ds_series, ["DS1", "DS2", "DS3", "DS4"])
    m_global = np.isin(ds_series, ["DS5", "DS6", "DS7", "DS8"])

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    models_info = [
        ("A. Isolation Forest Continuous Score S(x) = -score_samples(x)",
         cache["b_iforest_test_scores"],
         float(cache["b_iforest_threshold"]),
         None,
         axes[0]),
        ("B. One-Class SVM (nu=0.05, RBF) Distance Score S(x) = -decision_function(x)",
         cache["b_ocsvm_nu05_test_scores"],
         float(cache["b_ocsvm_nu05_threshold"]),
         0.0,
         axes[1])
    ]

    palette = {
        "Healthy (Quiet, N=124)": "#1f77b4",
        "Healthy (Train-Crossing, N=189)": "#17becf",
        "Local Damage (DS1-DS4, N=496)": "#ff7f0e",
        "Global Damage (DS5-DS8, N=561)": "#d62728"
    }

    for title, scores, thresh, def_thresh, ax in models_info:
        sns.kdeplot(scores[m_h_quiet], ax=ax, label="Healthy (Quiet, N=124)", color=palette["Healthy (Quiet, N=124)"], lw=2.2, fill=True, alpha=0.15)
        sns.kdeplot(scores[m_h_train], ax=ax, label="Healthy (Train-Crossing, N=189)", color=palette["Healthy (Train-Crossing, N=189)"], lw=2.2, fill=True, alpha=0.15)
        sns.kdeplot(scores[m_local], ax=ax, label="Local Damage (DS1-DS4, N=496)", color=palette["Local Damage (DS1-DS4, N=496)"], lw=2.2, fill=True, alpha=0.15)
        sns.kdeplot(scores[m_global], ax=ax, label="Global Damage (DS5-DS8, N=561)", color=palette["Global Damage (DS5-DS8, N=561)"], lw=2.2, fill=True, alpha=0.15)

        # Draw calibrated threshold
        ax.axvline(thresh, color="red", linestyle="--", lw=2.0, label=f"Calibrated Threshold θ* ({thresh:.4f})")
        if def_thresh is not None:
            ax.axvline(def_thresh, color="purple", linestyle=":", lw=2.0, label=f"Default Hyperplane θ = {def_thresh:.1f}")

        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel("Anomaly Score S(x)", fontsize=10)
        ax.set_ylabel("Kernel Density Estimate", fontsize=10)
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    plt.suptitle("Figure 14: Anomaly Score Distributions across Operational & Structural Subgroups (Protocol B Held-Out Test Set)",
                 fontsize=12, fontweight='bold', y=0.98)
    plt.tight_layout()
    out_path = os.path.join(FIGURES_P6_DIR, "fig14_anomaly_score_distributions.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    copy_to_brain("fig14_anomaly_score_distributions.png")


def plot_fig15_confusion_matrices():
    """
    Fig 15: Window-level and run-level confusion matrices for Protocol B.
    """
    print("\nGenerating Figure 15: Confusion Matrices...")
    with open(os.path.join(METRICS_P6_DIR, "protocol_b_unsupervised_results.json")) as f:
        res = json.load(f)

    models = [
        ("IsolationForest", "Isolation Forest\n(Calibrated θ*=0.0432)"),
        ("OneClassSVM_nu05_Calibrated", "One-Class SVM (nu=0.05)\n(Calibrated θ*=0.6673)"),
        ("OneClassSVM_nu05_Default", "One-Class SVM (nu=0.05)\n(Default Hyperplane θ=0.0)")
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    for idx, (m_key, d_name) in enumerate(models):
        m_data = res[m_key]
        cm_win = np.array(m_data["window_metrics"]["confusion_matrix"])
        cm_run = np.array(m_data["run_metrics"]["confusion_matrix"])

        w_fpr = m_data["window_metrics"]["fpr"] * 100.0
        w_rec = m_data["window_metrics"]["recall"] * 100.0
        r_fpr = m_data["run_metrics"]["fpr"] * 100.0
        r_rec = m_data["run_metrics"]["recall"] * 100.0

        # Row 1: Window-Level
        axes[0, idx].imshow(cm_win, interpolation='nearest', cmap=plt.cm.Blues)
        axes[0, idx].set_title(f"{d_name}\nWindow-Level (N=1,370)\nFPR: {w_fpr:.2f}% | Recall: {w_rec:.2f}%",
                               fontsize=10.5, fontweight='bold')
        axes[0, idx].set_xticks([0, 1])
        axes[0, idx].set_yticks([0, 1])
        axes[0, idx].set_xticklabels(["Healthy", "Damaged"], fontsize=10)
        axes[0, idx].set_yticklabels(["Healthy", "Damaged"], fontsize=10)
        axes[0, idx].set_ylabel("True Condition", fontsize=10)
        axes[0, idx].set_xlabel("Predicted Condition", fontsize=10)

        for i in range(2):
            for j in range(2):
                val = cm_win[i, j]
                pct = val / cm_win.sum() * 100.0
                text_col = "white" if val > cm_win.max() / 2 else "black"
                axes[0, idx].text(j, i, f"{val:,}\n({pct:.1f}%)", ha="center", va="center",
                                  color=text_col, fontsize=10, fontweight='bold')

        # Row 2: Run-Level
        axes[1, idx].imshow(cm_run, interpolation='nearest', cmap=plt.cm.Greens)
        axes[1, idx].set_title(f"{d_name}\nRun-Level Majority Vote (N=10)\nFPR: {r_fpr:.1f}% | Recall: {r_rec:.1f}%",
                               fontsize=10.5, fontweight='bold')
        axes[1, idx].set_xticks([0, 1])
        axes[1, idx].set_yticks([0, 1])
        axes[1, idx].set_xticklabels(["Healthy", "Damaged"], fontsize=10)
        axes[1, idx].set_yticklabels(["Healthy", "Damaged"], fontsize=10)
        axes[1, idx].set_ylabel("True Condition", fontsize=10)
        axes[1, idx].set_xlabel("Predicted Condition", fontsize=10)

        for i in range(2):
            for j in range(2):
                val = cm_run[i, j]
                pct = val / cm_run.sum() * 100.0
                text_col = "white" if val > cm_run.max() / 2 else "black"
                axes[1, idx].text(j, i, f"{val} runs\n({pct:.1f}%)", ha="center", va="center",
                                  color=text_col, fontsize=10, fontweight='bold')

    plt.suptitle("Figure 15: Window-Level and Run-Level Confusion Matrices for Unsupervised Anomaly Detection (Protocol B)",
                 fontsize=12, fontweight='bold', y=0.99)
    plt.tight_layout()
    out_path = os.path.join(FIGURES_P6_DIR, "fig15_confusion_matrices.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    copy_to_brain("fig15_confusion_matrices.png")


def plot_fig16_roc_pr_curves():
    """
    Fig 16: ROC and Precision-Recall Curves comparing Unsupervised vs. Supervised baselines.
    """
    print("\nGenerating Figure 16: ROC and Precision-Recall Curves...")
    cache = np.load(os.path.join(METRICS_P6_DIR, "unsupervised_predictions_cache.npz"), allow_pickle=True)
    y_test = cache["b_y_test"]

    # Load Phase 5 Supervised probabilities
    from sklearn.preprocessing import StandardScaler
    df_meta = load_dataset_metadata()
    split_b = get_protocol_b_split(df_meta)
    train_cache = load_cached_dataset(stride_mode="train")
    test_cache = load_cached_dataset(stride_mode="test")

    train_mask = np.isin(train_cache["run_ids"], split_b["train_runs"])
    test_mask = np.isin(test_cache["run_ids"], split_b["test_runs"])

    scaler = StandardScaler()
    scaler.fit(train_cache["features"][train_mask])
    X_test_sup = scaler.transform(test_cache["features"][test_mask])

    rf = joblib.load(os.path.join(MODELS_DIR, "rf_binary_protocol_b_rb.joblib"))
    rf_probs = rf.predict_proba(X_test_sup)[:, 1]

    xgb = joblib.load(os.path.join(MODELS_DIR, "xgb_binary_protocol_b.joblib"))
    xgb_probs = xgb.predict_proba(X_test_sup)[:, 1]

    norm = ChannelNormalizer()
    norm.fit(train_cache["windows"][train_mask])
    W_test_norm = norm.transform(test_cache["windows"][test_mask])

    cnn = Conv1DNet(in_channels=16, n_classes=2)
    cnn.load_state_dict(torch.load(os.path.join(MODELS_DIR, "cnn_1d_binary_protocol_b.pt")))
    _, cnn_probs_all, _ = predict_1d_cnn(cnn, W_test_norm)
    cnn_probs = cnn_probs_all[:, 1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5))

    # All models to plot
    models_to_plot = [
        # Supervised baselines (dashed lines)
        ("Supervised RF (Run-Balanced)", rf_probs, "#1f77b4", "--", 1.8),
        ("Supervised XGBoost (Tree-0)", xgb_probs, "#ff7f0e", "--", 1.8),
        ("Supervised 1D-CNN", cnn_probs, "#2ca02c", "--", 1.8),
        # Unsupervised models (solid lines)
        ("Unsupervised Isolation Forest", cache["b_iforest_test_scores"], "#9467bd", "-", 2.2),
        ("Unsupervised OC-SVM (nu=0.01)", cache["b_ocsvm_nu01_test_scores"], "#8c564b", "-", 2.2),
        ("Unsupervised OC-SVM (nu=0.05)", cache["b_ocsvm_nu05_test_scores"], "#e377c2", "-", 2.5),
        ("Unsupervised OC-SVM (nu=0.10)", cache["b_ocsvm_nu10_test_scores"], "#17becf", "-", 2.2)
    ]

    prevalence = float(np.mean(y_test))

    for name, scores, col, ls, lw in models_to_plot:
        fpr, tpr, _ = roc_curve(y_test, scores)
        roc_val = auc(fpr, tpr)
        ax1.plot(fpr, tpr, color=col, linestyle=ls, lw=lw, label=f"{name} (AUC = {roc_val:.4f})")

        prec, rec, _ = precision_recall_curve(y_test, scores)
        pr_val = auc(rec, prec)
        ax2.plot(rec, prec, color=col, linestyle=ls, lw=lw, label=f"{name} (AP = {pr_val:.4f})")

    # Baselines
    ax1.plot([0, 1], [0, 1], "k:", lw=1.2, alpha=0.7, label="Chance Baseline (AUC = 0.5000)")
    ax1.set_title("A. Receiver Operating Characteristic (ROC)", fontsize=11, fontweight='bold')
    ax1.set_xlabel("False Positive Rate (FPR)", fontsize=10)
    ax1.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=10)
    ax1.set_xlim([-0.02, 1.02])
    ax1.set_ylim([-0.02, 1.02])
    ax1.legend(loc="lower right", fontsize=8.5, framealpha=0.9)

    ax2.axhline(prevalence, color="k", linestyle=":", lw=1.2, alpha=0.7,
                label=f"Prevalence Baseline (AP = {prevalence:.4f})")
    ax2.set_title("B. Precision-Recall Curves (Positive Prevalence = 77.15%)", fontsize=11, fontweight='bold')
    ax2.set_xlabel("Recall (True Positive Rate)", fontsize=10)
    ax2.set_ylabel("Precision (Positive Predictive Value)", fontsize=10)
    ax2.set_xlim([-0.02, 1.02])
    ax2.set_ylim([0.45, 1.02])
    ax2.legend(loc="lower left", fontsize=8.5, framealpha=0.9)

    plt.suptitle("Figure 16: ROC and Precision-Recall Curves Comparing Unsupervised Anomaly Detectors vs. Phase 5 Supervised Baselines (Protocol B)",
                 fontsize=12, fontweight='bold', y=0.99)
    plt.tight_layout()
    out_path = os.path.join(FIGURES_P6_DIR, "fig16_roc_pr_curves.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    copy_to_brain("fig16_roc_pr_curves.png")


def plot_fig17_protocol_a_cv_comparison():
    """
    Fig 17: Protocol A 5-Fold Group CV Comparison (Mean +/- Std) across Supervised and Unsupervised paradigms.
    """
    print("\nGenerating Figure 17: Protocol A 5-Fold CV Comparison...")
    with open(os.path.join(METRICS_P6_DIR, "protocol_a_cv_unsupervised_results.json")) as f:
        res_u = json.load(f)
    with open(os.path.join(METRICS_P5_DIR, "protocol_a_cv_binary_results.json")) as f:
        res_s = json.load(f)

    def get_sup_cv_stats(m_key):
        summary = res_s[m_key]["summary"]
        acc_m = summary["window_accuracy_mean"] * 100
        acc_s = summary["window_accuracy_std"] * 100
        fpr_m = summary["window_fpr_mean"] * 100
        fpr_s = summary["window_fpr_std"] * 100
        rfpr_m = summary["run_fpr_mean"] * 100
        rfpr_s = summary["run_fpr_std"] * 100

        recs = []
        for f in res_s[m_key]["folds"]:
            cm = f["window_confusion_matrix"]
            tp = cm[1][1]
            fn = cm[1][0]
            recs.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        rec_m = float(np.mean(recs)) * 100
        rec_s = float(np.std(recs)) * 100
        return acc_m, acc_s, fpr_m, fpr_s, rec_m, rec_s, rfpr_m, rfpr_s

    rf_acc_m, rf_acc_s, rf_fpr_m, rf_fpr_s, rf_rec_m, rf_rec_s, rf_rfpr_m, rf_rfpr_s = get_sup_cv_stats("RandomForest")
    xgb_acc_m, xgb_acc_s, xgb_fpr_m, xgb_fpr_s, xgb_rec_m, xgb_rec_s, xgb_rfpr_m, xgb_rfpr_s = get_sup_cv_stats("XGBoost")
    cnn_acc_m, cnn_acc_s, cnn_fpr_m, cnn_fpr_s, cnn_rec_m, cnn_rec_s, cnn_rfpr_m, cnn_rfpr_s = get_sup_cv_stats("1D-CNN")

    models = [
        ("Random Forest (Supervised)",
         rf_acc_m, rf_acc_s, rf_fpr_m, rf_fpr_s, rf_rec_m, rf_rec_s, rf_rfpr_m, rf_rfpr_s),
        ("XGBoost (Supervised)",
         xgb_acc_m, xgb_acc_s, xgb_fpr_m, xgb_fpr_s, xgb_rec_m, xgb_rec_s, xgb_rfpr_m, xgb_rfpr_s),
        ("1D-CNN (Supervised)",
         cnn_acc_m, cnn_acc_s, cnn_fpr_m, cnn_fpr_s, cnn_rec_m, cnn_rec_s, cnn_rfpr_m, cnn_rfpr_s),
        ("Isolation Forest (Unsupervised)",
         res_u["IsolationForest"]["window_accuracy_mean"]*100, res_u["IsolationForest"]["window_accuracy_std"]*100,
         res_u["IsolationForest"]["window_fpr_mean"]*100, res_u["IsolationForest"]["window_fpr_std"]*100,
         res_u["IsolationForest"]["window_recall_mean"]*100, res_u["IsolationForest"]["window_recall_std"]*100,
         res_u["IsolationForest"]["run_fpr_mean"]*100, res_u["IsolationForest"]["run_fpr_std"]*100),
        ("OC-SVM nu=0.05 Cal (Unsupervised)",
         res_u["OneClassSVM_nu05_Calibrated"]["window_accuracy_mean"]*100, res_u["OneClassSVM_nu05_Calibrated"]["window_accuracy_std"]*100,
         res_u["OneClassSVM_nu05_Calibrated"]["window_fpr_mean"]*100, res_u["OneClassSVM_nu05_Calibrated"]["window_fpr_std"]*100,
         res_u["OneClassSVM_nu05_Calibrated"]["window_recall_mean"]*100, res_u["OneClassSVM_nu05_Calibrated"]["window_recall_std"]*100,
         res_u["OneClassSVM_nu05_Calibrated"]["run_fpr_mean"]*100, res_u["OneClassSVM_nu05_Calibrated"]["run_fpr_std"]*100),
        ("OC-SVM nu=0.05 Def (Unsupervised)",
         res_u["OneClassSVM_nu05_Default"]["window_accuracy_mean"]*100, res_u["OneClassSVM_nu05_Default"]["window_accuracy_std"]*100,
         res_u["OneClassSVM_nu05_Default"]["window_fpr_mean"]*100, res_u["OneClassSVM_nu05_Default"]["window_fpr_std"]*100,
         res_u["OneClassSVM_nu05_Default"]["window_recall_mean"]*100, res_u["OneClassSVM_nu05_Default"]["window_recall_std"]*100,
         res_u["OneClassSVM_nu05_Default"]["run_fpr_mean"]*100, res_u["OneClassSVM_nu05_Default"]["run_fpr_std"]*100)
    ]

    names = [m[0] for m in models]
    acc_m = [m[1] for m in models]
    acc_s = [m[2] for m in models]
    fpr_m = [m[3] for m in models]
    fpr_s = [m[4] for m in models]
    rec_m = [m[5] for m in models]
    rec_s = [m[6] for m in models]
    rfpr_m = [m[7] for m in models]
    rfpr_s = [m[8] for m in models]

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#e377c2", "#17becf"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # 1. Window FPR (Highlighting the dramatic false-alarm drop!)
    axes[0, 0].barh(names, fpr_m, xerr=fpr_s, color=colors, alpha=0.85, capsize=4, edgecolor='black', lw=0.7)
    axes[0, 0].set_title("A. Window False-Positive Rate (FPR, %)\n[Lower is Better - Solves Supervised False Alarm Catastrophe]",
                         fontsize=11, fontweight='bold')
    axes[0, 0].set_xlabel("Window FPR (%)", fontsize=10)
    axes[0, 0].set_xlim([0, 100])
    for i, (m_val, s_val) in enumerate(zip(fpr_m, fpr_s)):
        axes[0, 0].text(m_val + s_val + 1.5, i, f"{m_val:.1f}±{s_val:.1f}%", va='center', fontsize=9, fontweight='bold')

    # 2. Run-Level FPR (Majority Voting)
    axes[0, 1].barh(names, rfpr_m, xerr=rfpr_s, color=colors, alpha=0.85, capsize=4, edgecolor='black', lw=0.7)
    axes[0, 1].set_title("B. Run-Level False-Positive Rate (Majority Voting, %)\n[Drop from 100% to 0% in Anomaly Detectors]",
                         fontsize=11, fontweight='bold')
    axes[0, 1].set_xlabel("Run FPR (%)", fontsize=10)
    axes[0, 1].set_xlim([0, 105])
    for i, (m_val, s_val) in enumerate(zip(rfpr_m, rfpr_s)):
        axes[0, 1].text(m_val + s_val + 1.5, i, f"{m_val:.1f}±{s_val:.1f}%", va='center', fontsize=9, fontweight='bold')

    # 3. Window Recall
    axes[1, 0].barh(names, rec_m, xerr=rec_s, color=colors, alpha=0.85, capsize=4, edgecolor='black', lw=0.7)
    axes[1, 0].set_title("C. Window Damage Recall (%)\n[Reveals the Trade-off: Healthy-Only Threshold Restricts Recall]",
                         fontsize=11, fontweight='bold')
    axes[1, 0].set_xlabel("Window Recall (%)", fontsize=10)
    axes[1, 0].set_xlim([0, 105])
    for i, (m_val, s_val) in enumerate(zip(rec_m, rec_s)):
        axes[1, 0].text(m_val + s_val + 1.5, i, f"{m_val:.1f}±{s_val:.1f}%", va='center', fontsize=9, fontweight='bold')

    # 4. Window Accuracy
    axes[1, 1].barh(names, acc_m, xerr=acc_s, color=colors, alpha=0.85, capsize=4, edgecolor='black', lw=0.7)
    axes[1, 1].set_title("D. Window Classification Accuracy (%)\n[Governed by 80.04% Damaged Prevalence]",
                         fontsize=11, fontweight='bold')
    axes[1, 1].set_xlabel("Window Accuracy (%)", fontsize=10)
    axes[1, 1].set_xlim([0, 100])
    for i, (m_val, s_val) in enumerate(zip(acc_m, acc_s)):
        axes[1, 1].text(m_val + s_val + 1.5, i, f"{m_val:.1f}±{s_val:.1f}%", va='center', fontsize=9, fontweight='bold')

    plt.suptitle("Figure 17: Protocol A 5-Fold Stratified Group Cross-Validation Performance Comparison (Mean ± Std)",
                 fontsize=12, fontweight='bold', y=0.99)
    plt.tight_layout()
    out_path = os.path.join(FIGURES_P6_DIR, "fig17_protocol_a_cv_comparison.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    copy_to_brain("fig17_protocol_a_cv_comparison.png")


def plot_fig18_operational_confounder_audit():
    """
    Fig 18: Objective D Operational Traffic Confounder Audit (Quiet vs. Train-Passing FPR & Recall).
    """
    print("\nGenerating Figure 18: Objective D Operational Traffic Confounder Audit...")
    with open(os.path.join(METRICS_P6_DIR, "protocol_b_unsupervised_results.json")) as f:
        res_u = json.load(f)
    with open(os.path.join(METRICS_P5_DIR, "protocol_b_binary_results.json")) as f:
        res_s = json.load(f)

    models = [
        "Random Forest\n(Run-Balanced)",
        "XGBoost\n(Tree-0)",
        "1D-CNN\n(Deep)",
        "Isolation Forest\n(Calibrated)",
        "OC-SVM nu=0.05\n(Calibrated)",
        "OC-SVM nu=0.05\n(Default)"
    ]

    # FPR Healthy: Quiet vs Train
    fpr_quiet = [
        res_s["RandomForest_RunBalanced"]["confounder_audit"]["fpr_healthy_quiet"] * 100,
        res_s["XGBoost"]["confounder_audit"]["fpr_healthy_quiet"] * 100,
        res_s["1D-CNN"]["confounder_audit"]["fpr_healthy_quiet"] * 100,
        res_u["IsolationForest"]["operational_confounders"]["fpr_healthy_quiet"] * 100,
        res_u["OneClassSVM_nu05_Calibrated"]["operational_confounders"]["fpr_healthy_quiet"] * 100,
        res_u["OneClassSVM_nu05_Default"]["operational_confounders"]["fpr_healthy_quiet"] * 100
    ]
    fpr_train = [
        res_s["RandomForest_RunBalanced"]["confounder_audit"]["fpr_healthy_train"] * 100,
        res_s["XGBoost"]["confounder_audit"]["fpr_healthy_train"] * 100,
        res_s["1D-CNN"]["confounder_audit"]["fpr_healthy_train"] * 100,
        res_u["IsolationForest"]["operational_confounders"]["fpr_healthy_train"] * 100,
        res_u["OneClassSVM_nu05_Calibrated"]["operational_confounders"]["fpr_healthy_train"] * 100,
        res_u["OneClassSVM_nu05_Default"]["operational_confounders"]["fpr_healthy_train"] * 100
    ]

    # Recall Damaged: Quiet vs Train
    rec_quiet = [
        res_s["RandomForest_RunBalanced"]["confounder_audit"]["recall_damaged_quiet"] * 100,
        res_s["XGBoost"]["confounder_audit"]["recall_damaged_quiet"] * 100,
        res_s["1D-CNN"]["confounder_audit"]["recall_damaged_quiet"] * 100,
        res_u["IsolationForest"]["operational_confounders"]["recall_damaged_quiet"] * 100,
        res_u["OneClassSVM_nu05_Calibrated"]["operational_confounders"]["recall_damaged_quiet"] * 100,
        res_u["OneClassSVM_nu05_Default"]["operational_confounders"]["recall_damaged_quiet"] * 100
    ]
    rec_train = [
        res_s["RandomForest_RunBalanced"]["confounder_audit"]["recall_damaged_train"] * 100,
        res_s["XGBoost"]["confounder_audit"]["recall_damaged_train"] * 100,
        res_s["1D-CNN"]["confounder_audit"]["recall_damaged_train"] * 100,
        res_u["IsolationForest"]["operational_confounders"]["recall_damaged_train"] * 100,
        res_u["OneClassSVM_nu05_Calibrated"]["operational_confounders"]["recall_damaged_train"] * 100,
        res_u["OneClassSVM_nu05_Default"]["operational_confounders"]["recall_damaged_train"] * 100
    ]

    x = np.arange(len(models))
    w = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # A: Healthy FPR
    b1 = ax1.bar(x - w/2, fpr_quiet, width=w, label="Quiet Healthy (N=124)", color="#1f77b4", alpha=0.85, edgecolor='black', lw=0.6)
    b2 = ax1.bar(x + w/2, fpr_train, width=w, label="Train-Crossing Healthy (N=189)", color="#d62728", alpha=0.85, edgecolor='black', lw=0.6)
    ax1.set_title("A. Healthy False-Positive Rate (FPR, %)\n[Supervised Models Surge During Train Passages; Anomaly Detectors Suppress False Alarms]",
                  fontsize=10.5, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9)
    ax1.set_ylabel("False Positive Rate (%)", fontsize=10)
    ax1.set_ylim([0, 110])
    ax1.legend(loc="upper right", fontsize=9.5)

    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., h + 1.5, f"{h:.1f}%", ha='center', va='bottom', fontsize=8, fontweight='bold')
    for bar in b2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., h + 1.5, f"{h:.1f}%", ha='center', va='bottom', fontsize=8, fontweight='bold')

    # B: Damaged Recall
    b3 = ax2.bar(x - w/2, rec_quiet, width=w, label="Quiet Damaged (N=561)", color="#2ca02c", alpha=0.85, edgecolor='black', lw=0.6)
    b4 = ax2.bar(x + w/2, rec_train, width=w, label="Train-Crossing Damaged (N=496)", color="#ff7f0e", alpha=0.85, edgecolor='black', lw=0.6)
    ax2.set_title("B. Damaged State Recall (%)\n[Recall Stability across Operational Traffic Conditions]",
                  fontsize=10.5, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=9)
    ax2.set_ylabel("Damage Recall (%)", fontsize=10)
    ax2.set_ylim([0, 110])
    ax2.legend(loc="upper right", fontsize=9.5)

    for bar in b3:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., h + 1.5, f"{h:.1f}%", ha='center', va='bottom', fontsize=8, fontweight='bold')
    for bar in b4:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., h + 1.5, f"{h:.1f}%", ha='center', va='bottom', fontsize=8, fontweight='bold')

    plt.suptitle("Figure 18: Objective D Operational Robustness Audit: Train-Crossing Dynamic Excitation Impact on Protocol B Models",
                 fontsize=12, fontweight='bold', y=0.99)
    plt.tight_layout()
    out_path = os.path.join(FIGURES_P6_DIR, "fig18_operational_confounder_audit.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    copy_to_brain("fig18_operational_confounder_audit.png")


def plot_fig19_damage_severity_profile():
    """
    Fig 19: Damage recall across individual damage states DS1 through DS8.
    """
    print("\nGenerating Figure 19: Damage Severity Sensitivity Profile...")
    with open(os.path.join(METRICS_P6_DIR, "protocol_b_unsupervised_results.json")) as f:
        res_u = json.load(f)

    # Load Phase 5 test predictions to calculate DS1-DS8 recall for Supervised models
    from sklearn.preprocessing import StandardScaler
    df_meta = load_dataset_metadata()
    split_b = get_protocol_b_split(df_meta)
    train_cache = load_cached_dataset(stride_mode="train")
    test_cache = load_cached_dataset(stride_mode="test")

    train_mask = np.isin(train_cache["run_ids"], split_b["train_runs"])
    test_mask = np.isin(test_cache["run_ids"], split_b["test_runs"])

    scaler = StandardScaler()
    scaler.fit(train_cache["features"][train_mask])
    X_test_sup = scaler.transform(test_cache["features"][test_mask])

    rf = joblib.load(os.path.join(MODELS_DIR, "rf_binary_protocol_b_rb.joblib"))
    rf_pred = rf.predict(X_test_sup)

    cnn = Conv1DNet(in_channels=16, n_classes=2)
    cnn.load_state_dict(torch.load(os.path.join(MODELS_DIR, "cnn_1d_binary_protocol_b.pt")))
    norm = ChannelNormalizer()
    norm.fit(train_cache["windows"][train_mask])
    W_test_norm = norm.transform(test_cache["windows"][test_mask])
    cnn_pred, _, _ = predict_1d_cnn(cnn, W_test_norm)

    test_ds = test_cache["damage_states"][test_mask]

    ds_labels = ["DS1", "DS2", "DS3", "DS4", "DS5", "DS6", "DS7", "DS8"]
    ds_names = [
        "DS1\n(Cut C2)",
        "DS2\n(Cut C1)",
        "DS3\n(C1+C2)",
        "DS4\n(C1+C2+C3)",
        "DS5\n(Diag Bracing)",
        "DS6\n(Both Bracings)",
        "DS7\n(Upper Joint)",
        "DS8\n(Upper+Lower)"
    ]

    rf_rec_ds = [float(np.mean(rf_pred[test_ds == ds])) * 100 for ds in ds_labels]
    cnn_rec_ds = [float(np.mean(cnn_pred[test_ds == ds])) * 100 for ds in ds_labels]

    if_rec_ds = [res_u["IsolationForest"]["severity_subgroups"]["per_damage_state_recall"][ds] * 100 for ds in ds_labels]
    svm_cal_rec_ds = [res_u["OneClassSVM_nu05_Calibrated"]["severity_subgroups"]["per_damage_state_recall"][ds] * 100 for ds in ds_labels]
    svm_def_rec_ds = [res_u["OneClassSVM_nu05_Default"]["severity_subgroups"]["per_damage_state_recall"][ds] * 100 for ds in ds_labels]
    svm_nu10_rec_ds = [res_u["OneClassSVM_nu10_Default"]["severity_subgroups"]["per_damage_state_recall"][ds] * 100 for ds in ds_labels]

    x = np.arange(len(ds_labels))
    w = 0.14

    fig, ax = plt.subplots(figsize=(15, 6.5))

    # Add background shading for Local vs Global damage
    ax.axvspan(-0.5, 3.5, color='#e6f2ff', alpha=0.5, label='Secondary System Damage (Local: DS1–DS4, Stringer/Floor Beam Connections DT1 & DT2)')
    ax.axvspan(3.5, 7.5, color='#fff0e6', alpha=0.5, label='Primary Structural System Damage (Global: DS5–DS8, Wind Bracing DT3 & Truss Joints DT4)')

    ax.bar(x - 2.5*w, rf_rec_ds, width=w, label="Supervised RF (Run-Balanced)", color="#1f77b4", alpha=0.85, edgecolor='black', lw=0.6)
    ax.bar(x - 1.5*w, cnn_rec_ds, width=w, label="Supervised 1D-CNN", color="#2ca02c", alpha=0.85, edgecolor='black', lw=0.6)
    ax.bar(x - 0.5*w, if_rec_ds, width=w, label="Unsupervised iForest (Calibrated θ*)", color="#9467bd", alpha=0.85, edgecolor='black', lw=0.6)
    ax.bar(x + 0.5*w, svm_cal_rec_ds, width=w, label="Unsupervised OC-SVM nu=0.05 (Calibrated θ*)", color="#e377c2", alpha=0.85, edgecolor='black', lw=0.6)
    ax.bar(x + 1.5*w, svm_def_rec_ds, width=w, label="Unsupervised OC-SVM nu=0.05 (Default θ=0.0)", color="#ff7f0e", alpha=0.85, edgecolor='black', lw=0.6)
    ax.bar(x + 2.5*w, svm_nu10_rec_ds, width=w, label="Unsupervised OC-SVM nu=0.10 (Default θ=0.0)", color="#17becf", alpha=0.85, edgecolor='black', lw=0.6)

    # Dividing line
    ax.axvline(3.5, color="black", linestyle="--", lw=1.2, alpha=0.7)
    ax.text(1.5, 103, "LOCAL DAMAGE (DS1 - DS4)\nSecondary Deck System", ha="center", va="center", fontsize=10, fontweight='bold', color="#004085")
    ax.text(5.5, 103, "GLOBAL DAMAGE (DS5 - DS8)\nPrimary Truss & Bracing System", ha="center", va="center", fontsize=10, fontweight='bold', color="#856404")

    ax.set_title("Figure 19: Damage Severity Sensitivity Profile Across Individual Damage States (DS1 to DS8) on Protocol B",
                 fontsize=12, fontweight='bold', y=1.04)
    ax.set_xticks(x)
    ax.set_xticklabels(ds_names, fontsize=9.5)
    ax.set_ylabel("Damage Detection Recall (%)", fontsize=10.5)
    ax.set_ylim([0, 112])
    ax.legend(loc="upper right", fontsize=8.5, ncol=2, framealpha=0.95)

    plt.tight_layout()
    out_path = os.path.join(FIGURES_P6_DIR, "fig19_damage_severity_profile.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    copy_to_brain("fig19_damage_severity_profile.png")


def main():
    print("=" * 80)
    print("STARTING PHASE 6 FIGURE GENERATION & EVALUATION")
    print("=" * 80)

    plot_fig14_score_distributions()
    plot_fig15_confusion_matrices()
    plot_fig16_roc_pr_curves()
    plot_fig17_protocol_a_cv_comparison()
    plot_fig18_operational_confounder_audit()
    plot_fig19_damage_severity_profile()

    print("\nAll 6 publication-quality Phase 6 figures successfully generated and copied to brain artifacts!")


if __name__ == "__main__":
    main()
