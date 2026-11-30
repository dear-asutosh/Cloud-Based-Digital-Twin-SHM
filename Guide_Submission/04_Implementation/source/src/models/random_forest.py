#!/usr/bin/env python3
"""
random_forest.py
----------------
Random Forest classifier for structural damage detection on the Hell Bridge dataset.

Features:
- Configurable estimators, depth, and leaf parameters.
- Support for sample weighting (run-balanced and class-balanced).
- Window-level and run-level aggregated evaluations.
- Measures training time and inference latency per window.
"""

from typing import Dict, List, Optional, Tuple, Union
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)


def build_random_forest(
    n_estimators: int = 300,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 1,
    max_features: str = "sqrt",
    class_weight: Optional[Union[str, Dict]] = "balanced",
    random_state: int = 42,
    n_jobs: int = -1
) -> RandomForestClassifier:
    """Builds and returns a configured RandomForestClassifier."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=n_jobs
    )


def train_random_forest(
    model: RandomForestClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: Optional[np.ndarray] = None
) -> Tuple[RandomForestClassifier, float]:
    """
    Fits the Random Forest model and records training time.

    Returns:
        model: Trained classifier.
        training_time_sec: Wall-clock training duration in seconds.
    """
    t0 = time.time()
    model.fit(X_train, y_train, sample_weight=sample_weight)
    training_time = time.time() - t0
    return model, training_time


def evaluate_predictions(
    y_true_windows: np.ndarray,
    y_pred_windows: np.ndarray,
    y_prob_windows: np.ndarray,
    test_run_ids: np.ndarray,
    n_classes: int = 2
) -> Dict[str, Union[float, np.ndarray, Dict]]:
    """
    Calculates window-level and run-level evaluation metrics.

    Parameters:
        y_true_windows: Ground truth window labels.
        y_pred_windows: Predicted window labels.
        y_prob_windows: Predicted class probabilities (n_windows, n_classes).
        test_run_ids: Parent run ID for each test window.
        n_classes: 2 for binary, 3 for three-class, 9 for nine-class.

    Returns:
        Dictionary of comprehensive evaluation metrics.
    """
    # 1. Window-Level Metrics
    acc = accuracy_score(y_true_windows, y_pred_windows)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true_windows, y_pred_windows, average="macro", zero_division=0
    )
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_true_windows, y_pred_windows, average="weighted", zero_division=0
    )
    cm_windows = confusion_matrix(y_true_windows, y_pred_windows)

    # False-Positive Rate (FPR) on healthy windows
    if n_classes == 2:
        # Binary: class 0 = Healthy, class 1 = Damaged
        # TN = cm[0,0], FP = cm[0,1]
        tn, fp = cm_windows[0, 0], cm_windows[0, 1]
        fpr = fp / (tn + fp + 1e-12)
        roc_auc = roc_auc_score(y_true_windows, y_prob_windows[:, 1])
        pr_auc = average_precision_score(y_true_windows, y_prob_windows[:, 1])
    else:
        # Multiclass: Macro FPR on healthy class 0
        tn = np.sum(cm_windows[1:, 1:])
        fp = np.sum(cm_windows[0, 1:])
        fpr = fp / (cm_windows[0, 0] + fp + 1e-12)
        try:
            roc_auc = roc_auc_score(y_true_windows, y_prob_windows, multi_class="ovr", average="macro")
            pr_auc = average_precision_score(y_true_windows, y_prob_windows, average="macro")
        except ValueError:
            roc_auc = float("nan")
            pr_auc = float("nan")

    # 2. Run-Level Aggregated Metrics (Majority Voting)
    unique_runs = np.unique(test_run_ids)
    run_true = []
    run_pred = []
    run_prob = []

    for r in unique_runs:
        mask = (test_run_ids == r)
        r_y_true = y_true_windows[mask][0]  # all windows in run share the same ground truth
        r_preds = y_pred_windows[mask]
        r_probs = y_prob_windows[mask]

        # Majority vote
        pred_label = np.bincount(r_preds, minlength=n_classes).argmax()
        mean_prob = np.mean(r_probs, axis=0)

        run_true.append(r_y_true)
        run_pred.append(pred_label)
        run_prob.append(mean_prob)

    run_true = np.array(run_true)
    run_pred = np.array(run_pred)
    run_prob = np.array(run_prob)

    run_acc = accuracy_score(run_true, run_pred)
    run_prec, run_rec, run_f1, _ = precision_recall_fscore_support(
        run_true, run_pred, average="macro", zero_division=0
    )
    cm_run = confusion_matrix(run_true, run_pred)

    if n_classes == 2:
        tn_r, fp_r = cm_run[0, 0], cm_run[0, 1] if cm_run.shape == (2, 2) else (0, 0)
        run_fpr = fp_r / (tn_r + fp_r + 1e-12)
    else:
        run_fpr = cm_run[0, 1:].sum() / (cm_run[0].sum() + 1e-12)

    return {
        "window_accuracy": float(acc),
        "window_precision_macro": float(prec),
        "window_recall_macro": float(rec),
        "window_f1_macro": float(f1),
        "window_f1_weighted": float(f1_w),
        "window_fpr": float(fpr),
        "window_roc_auc": float(roc_auc),
        "window_pr_auc": float(pr_auc),
        "window_confusion_matrix": cm_windows.tolist(),
        "run_accuracy": float(run_acc),
        "run_precision_macro": float(run_prec),
        "run_recall_macro": float(run_rec),
        "run_f1_macro": float(run_f1),
        "run_fpr": float(run_fpr),
        "run_confusion_matrix": cm_run.tolist(),
        "n_test_runs": len(unique_runs),
        "n_test_windows": len(y_true_windows)
    }

