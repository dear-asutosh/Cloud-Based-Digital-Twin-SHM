#!/usr/bin/env python3
"""
xgboost_model.py
----------------
XGBoost classifier for structural damage detection on the Hell Bridge Test Arena (HBTA) dataset.

Standardized for Phase 3 Comparative Study:
- Objective: binary:logistic for binary damage detection.
- Metric: logloss.
- Tree method: hist (fast, memory-efficient histogram-based splitting).
- Exposes scale_pos_weight and sample_weight for class imbalance mitigation.
- Supports group-isolated inner validation early stopping as well as full training.
- Standardized predict, predict_proba, save (Joblib and Native JSON), load, and feature importance interfaces.
"""

import os
import time
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import xgboost as xgb
import joblib


def build_xgboost(
    n_estimators: int = 100,
    learning_rate: float = 0.05,
    max_depth: int = 4,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    reg_alpha: float = 0.5,
    reg_lambda: float = 2.0,
    scale_pos_weight: Optional[float] = None,
    n_classes: int = 2,
    random_state: int = 42,
    n_jobs: int = -1
) -> xgb.XGBClassifier:
    """
    Builds and returns a configured XGBClassifier instance.

    Parameters:
        n_estimators: Number of gradient boosted trees (boosting rounds).
        learning_rate: Boosting shrinkage parameter (eta).
        max_depth: Maximum tree depth for base learners.
        subsample: Subsample ratio of training instances.
        colsample_bytree: Subsample ratio of columns when constructing each tree.
        reg_alpha: L1 regularization term on weights.
        reg_lambda: L2 regularization term on weights.
        scale_pos_weight: Balancing of positive and negative weights (e.g. N_neg / N_pos).
        n_classes: Number of classes (2 for binary classification).
        random_state: Random number seed for reproducibility.
        n_jobs: Number of parallel threads (-1 for all cores).

    Returns:
        Configured XGBClassifier.
    """
    objective = "binary:logistic" if n_classes == 2 else "multi:softprob"
    eval_metric = "logloss" if n_classes == 2 else "mlogloss"

    return xgb.XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        reg_alpha=reg_alpha,
        reg_lambda=reg_lambda,
        scale_pos_weight=scale_pos_weight,
        objective=objective,
        eval_metric=eval_metric,
        tree_method="hist",
        random_state=random_state,
        n_jobs=n_jobs
    )


def train_xgboost(
    model: xgb.XGBClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    sample_weight: Optional[np.ndarray] = None,
    early_stopping_rounds: Optional[int] = None
) -> Tuple[xgb.XGBClassifier, float, int]:
    """
    Fits the XGBoost model on the training data.
    Supports optional group-isolated early stopping when X_val and y_val are provided.

    Parameters:
        model: XGBClassifier instance.
        X_train, y_train: Training feature matrix and labels.
        X_val, y_val: Optional group-isolated validation data from separate physical runs.
        sample_weight: Optional per-window sample weights.
        early_stopping_rounds: Optional early stopping patience rounds.

    Returns:
        model: Trained XGBClassifier.
        training_time_sec: Wall-clock training duration in seconds.
        best_iteration: Optimal boosting iteration (or n_estimators if full training).
    """
    t0 = time.time()

    if X_val is not None and y_val is not None and early_stopping_rounds is not None and early_stopping_rounds > 0:
        model.set_params(early_stopping_rounds=early_stopping_rounds)
        model.fit(
            X_train,
            y_train,
            sample_weight=sample_weight,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        best_iteration = getattr(model, "best_iteration", model.n_estimators)
    else:
        model.fit(X_train, y_train, sample_weight=sample_weight, verbose=False)
        best_iteration = getattr(model, "best_iteration", model.n_estimators)
        if best_iteration is None:
            best_iteration = model.n_estimators

    training_time = time.time() - t0
    return model, training_time, int(best_iteration)


def predict_xgboost(model: xgb.XGBClassifier, X: np.ndarray) -> np.ndarray:
    """
    Generates discrete class predictions (0 = Healthy, 1 = Damaged).

    Parameters:
        model: Trained XGBClassifier.
        X: Feature matrix.

    Returns:
        1D numpy array of predicted labels.
    """
    return model.predict(X)


def predict_proba_xgboost(model: xgb.XGBClassifier, X: np.ndarray) -> np.ndarray:
    """
    Computes class probabilities for continuous evaluation metrics (ROC-AUC, PR-AUC).

    Parameters:
        model: Trained XGBClassifier.
        X: Feature matrix.

    Returns:
        2D array of shape (N, n_classes) with class probabilities.
    """
    return model.predict_proba(X)


def save_xgboost(model: xgb.XGBClassifier, filepath: str, format: str = "auto") -> None:
    """
    Serializes trained XGBoost model to disk. Supports both Joblib and native XGBoost JSON.

    Parameters:
        model: Trained XGBClassifier.
        filepath: Destination file path.
        format: 'auto' (inferred from file extension), 'joblib', or 'json'.
    """
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    ext = os.path.splitext(filepath)[1].lower()

    if format == "json" or (format == "auto" and ext == ".json"):
        model.save_model(filepath)
    else:
        joblib.dump(model, filepath)


def load_xgboost(filepath: str) -> xgb.XGBClassifier:
    """
    Deserializes an XGBoost model from disk (.joblib or .json).

    Parameters:
        filepath: Path to the serialized model file.

    Returns:
        Loaded XGBClassifier.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found at: {filepath}")

    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".json":
        model = xgb.XGBClassifier()
        model.load_model(filepath)
        return model
    else:
        return joblib.load(filepath)


def get_feature_importances(
    model: xgb.XGBClassifier,
    importance_type: str = "gain"
) -> np.ndarray:
    """
    Extracts feature importances from the booster.

    Parameters:
        model: Trained XGBClassifier.
        importance_type: 'gain', 'weight', or 'cover'. Default is 'gain'.

    Returns:
        1D array of feature importance scores of length n_features.
    """
    if hasattr(model, "feature_importances_"):
        return model.feature_importances_
    booster = model.get_booster()
    score_dict = booster.get_score(importance_type=importance_type)
    n_features = getattr(model, "n_features_in_", 288)
    importances = np.zeros(n_features, dtype=np.float32)
    for k, v in score_dict.items():
        if k.startswith("f"):
            try:
                idx = int(k[1:])
                if idx < n_features:
                    importances[idx] = v
            except ValueError:
                pass
    total = np.sum(importances)
    if total > 0:
        importances /= total
    return importances
