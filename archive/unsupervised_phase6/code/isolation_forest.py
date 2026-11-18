#!/usr/bin/env python3
"""
isolation_forest.py
--------------------
Isolation Forest model implementation for unsupervised structural anomaly detection
on the Hell Bridge Test Arena (HBTA) dataset.

Design:
- Trained strictly on healthy (UDS) vibration measurements.
- Uses continuous anomaly score: S(x) = -decision_function(x).
- Decision threshold calibrated strictly on separate healthy validation runs.
- Evaluates window-level and run-level anomaly detection metrics.
"""

from typing import Dict, List, Optional, Tuple, Union
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score
)


def build_isolation_forest(
    n_estimators: int = 200,
    max_samples: Union[int, float] = 256,
    contamination: Union[str, float] = "auto",
    random_state: int = 42,
    n_jobs: int = -1
) -> IsolationForest:
    """Builds and returns an IsolationForest instance."""
    return IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        contamination=contamination,
        random_state=random_state,
        n_jobs=n_jobs
    )


def compute_anomaly_scores(model: IsolationForest, X: np.ndarray) -> np.ndarray:
    """
    Computes continuous anomaly score S(x) = -decision_function(x).
    Higher score indicates higher degree of abnormality.
    """
    # In sklearn: decision_function is positive for inliers, negative for outliers.
    # Negating aligns higher scores with anomalies (damaged state).
    return -model.decision_function(X)


def calibrate_threshold(
    val_scores: np.ndarray,
    target_fpr: float = 0.05
) -> float:
    """
    Calibrates anomaly decision threshold strictly using healthy validation scores.
    
    Parameters:
        val_scores: Anomaly scores on healthy validation runs.
        target_fpr: Nominal false-positive rate target (default: 0.05 for 5%).
        
    Returns:
        threshold: Score threshold corresponding to the (1 - target_fpr) quantile.
    """
    percentile = 100.0 * (1.0 - target_fpr)
    return float(np.percentile(val_scores, percentile))


def evaluate_unsupervised_predictions(
    y_true: np.ndarray,
    anomaly_scores: np.ndarray,
    threshold: float,
    run_ids: np.ndarray,
    df_meta: pd.DataFrame
) -> Dict[str, Union[float, int, List, Dict]]:
    """
    Evaluates unsupervised anomaly detection predictions at window and run levels.
    """
    y_pred = (anomaly_scores > threshold).astype(int)
    
    # 1. Window-level metrics
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    n_healthy = tn + fp
    n_damaged = tp + fn
    
    fpr = fp / n_healthy if n_healthy > 0 else 0.0
    recall = tp / n_damaged if n_damaged > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro")
    f1_weighted = f1_score(y_true, y_pred, average="weighted")
    
    # Ranking metrics on continuous scores
    roc_auc = roc_auc_score(y_true, anomaly_scores) if len(np.unique(y_true)) > 1 else 0.5
    ap = average_precision_score(y_true, anomaly_scores) if len(np.unique(y_true)) > 1 else 0.0
    prevalence = float(np.mean(y_true))
    
    # 2. Run-level metrics via majority voting
    df_runs = pd.DataFrame({
        "run_id": run_ids,
        "y_true": y_true,
        "y_pred": y_pred,
        "score": anomaly_scores
    })
    
    run_evals = []
    for r_id, grp in df_runs.groupby("run_id"):
        true_label = grp["y_true"].iloc[0]
        # Flag physical run anomalous if >50% of its windows exceed threshold
        pred_label = int(np.mean(grp["y_pred"]) > 0.5)
        run_evals.append({
            "run_id": r_id,
            "y_true": true_label,
            "y_pred": pred_label,
            "mean_score": float(np.mean(grp["score"])),
            "window_count": len(grp)
        })
        
    df_run_eval = pd.DataFrame(run_evals)
    r_true = df_run_eval["y_true"].values
    r_pred = df_run_eval["y_pred"].values
    
    r_tn, r_fp, r_fn, r_tp = confusion_matrix(r_true, r_pred, labels=[0, 1]).ravel()
    r_fpr = r_fp / (r_fp + r_tn) if (r_fp + r_tn) > 0 else 0.0
    r_rec = r_tp / (r_tp + r_fn) if (r_tp + r_fn) > 0 else 0.0
    r_acc = accuracy_score(r_true, r_pred)
    r_f1 = f1_score(r_true, r_pred, average="macro")
    
    # 3. Severity subgroup breakdown (Local: DS1-DS4 vs. Global: DS5-DS8)
    df_meta_by_id = df_meta.set_index("test_id")
    df_runs["damage_state"] = df_runs["run_id"].map(df_meta_by_id["damage_state"])
    df_runs["train_passing"] = df_runs["run_id"].map(df_meta_by_id["train_passing"])
    df_runs["mvs_mode"] = df_runs["run_id"].map(df_meta_by_id["mvs_mode"])
    
    local_mask = df_runs["damage_state"].isin(["DS1", "DS2", "DS3", "DS4"])
    global_mask = df_runs["damage_state"].isin(["DS5", "DS6", "DS7", "DS8"])
    
    local_rec = float(np.mean(df_runs.loc[local_mask, "y_pred"])) if np.sum(local_mask) > 0 else 0.0
    global_rec = float(np.mean(df_runs.loc[global_mask, "y_pred"])) if np.sum(global_mask) > 0 else 0.0
    
    # Per damage state recall (DS1 through DS8)
    ds_recalls = {}
    for ds in ["DS1", "DS2", "DS3", "DS4", "DS5", "DS6", "DS7", "DS8"]:
        m = df_runs["damage_state"] == ds
        ds_recalls[ds] = float(np.mean(df_runs.loc[m, "y_pred"])) if np.sum(m) > 0 else None
        
    # 4. Objective D Operational Traffic Breakdown
    h_quiet = df_runs[(df_runs["y_true"] == 0) & (df_runs["train_passing"] == "No")]
    h_train = df_runs[(df_runs["y_true"] == 0) & (df_runs["train_passing"] == "Yes")]
    d_quiet = df_runs[(df_runs["y_true"] == 1) & (df_runs["train_passing"] == "No")]
    d_train = df_runs[(df_runs["y_true"] == 1) & (df_runs["train_passing"] == "Yes")]
    
    fpr_quiet = float(np.mean(h_quiet["y_pred"])) if len(h_quiet) > 0 else 0.0
    fpr_train = float(np.mean(h_train["y_pred"])) if len(h_train) > 0 else 0.0
    rec_quiet = float(np.mean(d_quiet["y_pred"])) if len(d_quiet) > 0 else 0.0
    rec_train = float(np.mean(d_train["y_pred"])) if len(d_train) > 0 else 0.0
    
    # 5. Excitation Mode Breakdown
    m_sweep = df_runs["mvs_mode"].str.contains("Sweep", case=False, na=False)
    m_noise = df_runs["mvs_mode"].str.contains("Noise", case=False, na=False)
    
    h_sweep = df_runs[(df_runs["y_true"] == 0) & m_sweep]
    h_noise = df_runs[(df_runs["y_true"] == 0) & m_noise]
    fpr_sweep = float(np.mean(h_sweep["y_pred"])) if len(h_sweep) > 0 else 0.0
    fpr_noise = float(np.mean(h_noise["y_pred"])) if len(h_noise) > 0 else 0.0
    
    return {
        "calibrated_threshold": threshold,
        "window_metrics": {
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(recall),
            "fpr": float(fpr),
            "f1_macro": float(f1_macro),
            "f1_weighted": float(f1_weighted),
            "roc_auc": float(roc_auc),
            "average_precision": float(ap),
            "positive_prevalence_baseline": prevalence,
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "n_healthy": int(n_healthy),
            "n_damaged": int(n_damaged),
            "n_total": len(y_true)
        },
        "run_metrics": {
            "accuracy": float(r_acc),
            "fpr": float(r_fpr),
            "recall": float(r_rec),
            "f1_macro": float(r_f1),
            "confusion_matrix": [[int(r_tn), int(r_fp)], [int(r_fn), int(r_tp)]],
            "n_healthy_runs": int(r_tn + r_fp),
            "n_damaged_runs": int(r_tp + r_fn),
            "n_total_runs": len(df_run_eval)
        },
        "severity_subgroups": {
            "local_damage_recall": local_rec,
            "global_damage_recall": global_rec,
            "per_damage_state_recall": ds_recalls
        },
        "operational_confounders": {
            "fpr_healthy_quiet": fpr_quiet,
            "fpr_healthy_train": fpr_train,
            "recall_damaged_quiet": rec_quiet,
            "recall_damaged_train": rec_train,
            "n_healthy_quiet_windows": len(h_quiet),
            "n_healthy_train_windows": len(h_train),
            "n_damaged_quiet_windows": len(d_quiet),
            "n_damaged_train_windows": len(d_train)
        },
        "excitation_modes": {
            "fpr_healthy_sweep": fpr_sweep,
            "fpr_healthy_noise": fpr_noise,
            "n_healthy_sweep_windows": len(h_sweep),
            "n_healthy_noise_windows": len(h_noise)
        }
    }

