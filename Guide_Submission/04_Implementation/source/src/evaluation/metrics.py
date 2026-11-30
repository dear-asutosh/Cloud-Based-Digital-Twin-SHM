#!/usr/bin/env python3
"""
metrics.py
----------
Standardized Model Evaluation Framework for Structural Health Monitoring (SHM).

Scope:
- Primary Model: Random Forest
- Comparative Model 1: SVM (RBF)
- Comparative Model 2: XGBoost

Class Conventions:
- Class 0: Healthy / Undamaged State (UDS) - Negative Class
- Class 1: Damaged States (DS1 to DS8) - Positive Class

Operational Definitions:
- True Negative (TN): Healthy window correctly identified as Healthy.
- False Positive (FP): Healthy window falsely flagged as Damaged (False Alarm).
- False Negative (FN): Damaged window falsely classified as Healthy (Missed Damage).
- True Positive (TP): Damaged window correctly identified as Damaged.
- False Positive Rate (FPR / False Alarm Rate): FP / (TN + FP) [evaluated on Healthy ground truth].
- False Negative Rate (FNR / Miss Rate): FN / (TP + FN) [evaluated on Damaged ground truth].

Score Inputs:
- Supports both 1D decision scores (from SVM decision_function) and 1D/2D probabilities
  (from Random Forest and XGBoost predict_proba).
"""

import os
import json
import datetime
from typing import Dict, Any, Optional, Union, Tuple
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    classification_report
)


def validate_evaluation_inputs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Validates array shapes, types, and values for evaluation.
    """
    if not isinstance(y_true, np.ndarray):
        y_true = np.asarray(y_true)
    if not isinstance(y_pred, np.ndarray):
        y_pred = np.asarray(y_pred)

    if y_true.ndim != 1:
        raise ValueError(f"y_true must be a 1D array, got shape {y_true.shape}")
    if y_pred.ndim != 1:
        raise ValueError(f"y_pred must be a 1D array, got shape {y_pred.shape}")
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_true)} vs len(y_pred)={len(y_pred)}")

    if np.isnan(y_true).any() or np.isinf(y_true).any():
        raise ValueError("y_true contains NaN or Infinity values")
    if np.isnan(y_pred).any() or np.isinf(y_pred).any():
        raise ValueError("y_pred contains NaN or Infinity values")

    # Score validation if provided
    extracted_score = None
    if y_score is not None:
        if not isinstance(y_score, np.ndarray):
            y_score = np.asarray(y_score)
        if np.isnan(y_score).any() or np.isinf(y_score).any():
            raise ValueError("y_score contains NaN or Infinity values")

        if y_score.ndim == 1:
            if len(y_score) != len(y_true):
                raise ValueError(f"Length mismatch: len(y_score)={len(y_score)} vs len(y_true)={len(y_true)}")
            extracted_score = y_score
        elif y_score.ndim == 2:
            if y_score.shape[0] != len(y_true):
                raise ValueError(f"Sample count mismatch: y_score rows={y_score.shape[0]} vs len(y_true)={len(y_true)}")
            if y_score.shape[1] < 2:
                raise ValueError(f"2D y_score must have at least 2 columns for binary classification, got shape {y_score.shape}")
            # Column 1 corresponds to positive class (Damaged = 1)
            extracted_score = y_score[:, 1]
        else:
            raise ValueError(f"y_score must be 1D or 2D, got shape {y_score.shape}")

    return y_true, y_pred, extracted_score


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """
    Computes confusion matrix with fixed labels [0, 1] guaranteeing 2x2 shape.
    Class 0 = Healthy, Class 1 = Damaged.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "matrix": cm.tolist()
    }


def compute_operational_rates(cm: Dict[str, Any]) -> Dict[str, float]:
    """
    Calculates False Positive Rate (FPR) and False Negative Rate (FNR).

    - FPR (False Alarm Rate): FP / (TN + FP) -> Ratio of healthy windows incorrectly flagged as damaged.
    - FNR (Miss Rate): FN / (TP + FN) -> Ratio of damaged windows incorrectly classified as healthy.
    """
    tn = cm["TN"]
    fp = cm["FP"]
    fn = cm["FN"]
    tp = cm["TP"]

    fpr = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
    fnr = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0
    tnr = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    return {
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "true_negative_rate": tnr,
        "true_positive_rate": tpr
    }


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """
    Calculates standard multi-class and class-wise metrics with zero_division protection.
    """
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # Class-wise metrics for [0, 1]
    prec_classes = precision_score(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)
    rec_classes = recall_score(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)
    f1_classes = f1_score(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)

    support_healthy = int(np.sum(y_true == 0))
    support_damaged = int(np.sum(y_true == 1))

    return {
        "accuracy": acc,
        "macro_precision": prec_macro,
        "macro_recall": rec_macro,
        "macro_f1": f1_macro,
        "weighted_f1": f1_weighted,
        "class_metrics": {
            "healthy_class_0": {
                "precision": float(prec_classes[0]),
                "recall": float(rec_classes[0]),
                "f1": float(f1_classes[0]),
                "support": support_healthy
            },
            "damaged_class_1": {
                "precision": float(prec_classes[1]),
                "recall": float(rec_classes[1]),
                "f1": float(f1_classes[1]),
                "support": support_damaged
            }
        }
    }


def compute_ranking_metrics(
    y_true: np.ndarray,
    y_score: Optional[np.ndarray]
) -> Dict[str, Optional[float]]:
    """
    Calculates ROC-AUC and Precision-Recall AUC (PR-AUC) using continuous scores.
    Accepts continuous probabilities (RF/XGBoost) or decision function scores (SVM).
    """
    if y_score is None:
        return {"roc_auc": None, "pr_auc": None}

    # Ensure both classes exist in y_true
    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        return {"roc_auc": None, "pr_auc": None}

    try:
        roc_auc = float(roc_auc_score(y_true, y_score))
    except ValueError:
        roc_auc = None

    try:
        pr_auc = float(average_precision_score(y_true, y_score))
    except ValueError:
        pr_auc = None

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc
    }


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None,
    model_name: str = "Model",
    metadata: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Comprehensive evaluation interface unifying classification, operational, and ranking metrics.

    Parameters:
        y_true: Ground truth binary labels (0 = Healthy, 1 = Damaged).
        y_pred: Predicted binary labels (0 or 1).
        y_score: Optional 1D or 2D array of continuous confidence scores (probabilities or decision scores).
        model_name: Descriptive name of the model.
        metadata: Optional dictionary of experiment/partition metadata.

    Returns:
        Structured dictionary of evaluation metrics.
    """
    y_true_clean, y_pred_clean, score_clean = validate_evaluation_inputs(y_true, y_pred, y_score)

    cm = compute_confusion_matrix(y_true_clean, y_pred_clean)
    op_rates = compute_operational_rates(cm)
    clf_metrics = compute_classification_metrics(y_true_clean, y_pred_clean)
    ranking = compute_ranking_metrics(y_true_clean, score_clean)

    report_str = classification_report(
        y_true_clean,
        y_pred_clean,
        labels=[0, 1],
        target_names=["Healthy (0)", "Damaged (1)"],
        zero_division=0
    )

    results = {
        "model_name": model_name,
        "evaluation_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "n_samples": int(len(y_true_clean)),
        "accuracy": clf_metrics["accuracy"],
        "macro_precision": clf_metrics["macro_precision"],
        "macro_recall": clf_metrics["macro_recall"],
        "macro_f1": clf_metrics["macro_f1"],
        "weighted_f1": clf_metrics["weighted_f1"],
        "false_positive_rate": op_rates["false_positive_rate"],
        "false_negative_rate": op_rates["false_negative_rate"],
        "true_negative_rate": op_rates["true_negative_rate"],
        "true_positive_rate": op_rates["true_positive_rate"],
        "roc_auc": ranking["roc_auc"],
        "pr_auc": ranking["pr_auc"],
        "class_metrics": clf_metrics["class_metrics"],
        "confusion_matrix": cm,
        "classification_report": report_str
    }

    if metadata is not None:
        results["metadata"] = metadata

    return results


def save_evaluation_results(eval_results: Dict[str, Any], filepath: str) -> None:
    """
    Saves evaluation dictionary to a formatted JSON file.
    """
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(eval_results, f, indent=2)


def generate_comparison_markdown_table(eval_list: list) -> str:
    """
    Generates a GitHub-flavored Markdown table comparing multiple evaluated models.
    """
    headers = [
        "Model", "Accuracy (%)", "Macro-F1 (%)", "Healthy Recall (%)",
        "Healthy FPR (%)", "Damaged Recall (%)", "Damaged FNR (%)", "ROC-AUC", "PR-AUC"
    ]
    rows = []
    for r in eval_list:
        name = r.get("model_name", "Model")
        acc = f"{r.get('accuracy', 0.0) * 100:.2f}%"
        f1 = f"{r.get('macro_f1', 0.0) * 100:.2f}%"
        h_rec = f"{r['class_metrics']['healthy_class_0']['recall'] * 100:.2f}%"
        fpr = f"{r.get('false_positive_rate', 0.0) * 100:.2f}%"
        d_rec = f"{r['class_metrics']['damaged_class_1']['recall'] * 100:.2f}%"
        fnr = f"{r.get('false_negative_rate', 0.0) * 100:.2f}%"
        roc = f"{r.get('roc_auc', 0.0):.4f}" if r.get("roc_auc") is not None else "N/A"
        pr = f"{r.get('pr_auc', 0.0):.4f}" if r.get("pr_auc") is not None else "N/A"

        rows.append(f"| **{name}** | {acc} | {f1} | {h_rec} | {fpr} | {d_rec} | {fnr} | {roc} | {pr} |")

    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join([":---" if i == 0 else ":---:" for i in range(len(headers))]) + " |"
    return "\n".join([header_line, sep_line] + rows)
