#!/usr/bin/env python3
"""
xgboost_model.py
----------------
XGBoost classifier for structural damage detection on the Hell Bridge dataset.

Features:
- Configurable gradient boosting hyperparameters.
- Group-based inner validation subset from training runs for early stopping.
- Window-level and run-level evaluations.
- Support for run-balanced and class-balanced sample weighting.
- Measures training time and inference latency per window.
"""

from typing import Dict, List, Optional, Tuple, Union
import time
import numpy as np
import xgboost as xgb
from random_forest import evaluate_predictions


def build_xgboost(
    n_estimators: int = 400,
    learning_rate: float = 0.05,
    max_depth: int = 6,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    reg_alpha: float = 0.1,
    reg_lambda: float = 1.0,
    n_classes: int = 2,
    random_state: int = 42,
    n_jobs: int = -1
) -> xgb.XGBClassifier:
    """Builds and returns a configured XGBClassifier."""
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
        objective=objective,
        eval_metric=eval_metric,
        random_state=random_state,
        n_jobs=n_jobs,
        tree_method="hist"
    )


def train_xgboost(
    model: xgb.XGBClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    sample_weight: Optional[np.ndarray] = None,
    early_stopping_rounds: int = 30
) -> Tuple[xgb.XGBClassifier, float, int]:
    """
    Fits the XGBoost model with group-isolated validation early stopping.

    Parameters:
        model: XGBClassifier instance.
        X_train, y_train: Training data.
        X_val, y_val: Inner-validation data from separate physical training runs.
        sample_weight: Optional sample weights.
        early_stopping_rounds: Early stopping patience.

    Returns:
        model: Trained classifier.
        training_time_sec: Training duration in seconds.
        best_iteration: Iteration with optimal validation loss.
    """
    t0 = time.time()

    if X_val is not None and y_val is not None:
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
        best_iteration = model.n_estimators

    training_time = time.time() - t0
    return model, training_time, best_iteration

