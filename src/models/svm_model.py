#!/usr/bin/env python3
"""
svm_model.py
------------
Support Vector Machine (SVM) classifier with Radial Basis Function (RBF) kernel
for structural damage detection on the Hell Bridge Test Arena (HBTA) dataset.

Design Guarantees:
- Encapsulates StandardScaler and SVC in an sklearn.pipeline.Pipeline to guarantee
  that scaling parameters are estimated strictly from training data without leakage.
- RBF kernel with configurable C, gamma, and class_weight (defaults to C=1.0, gamma='scale',
  class_weight='balanced').
- probability=False by default to minimize training overhead; provides continuous
  decision scores via decision_function() for ROC-AUC and PR-AUC ranking evaluations.
- Consistent modular interface matching Random Forest and XGBoost components.
"""

import os
import time
from typing import Optional, Tuple, Union, Dict, Any
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_svm_pipeline(
    C: float = 1.0,
    gamma: Union[str, float] = "scale",
    class_weight: Optional[Union[str, Dict[int, float]]] = "balanced",
    probability: bool = False,
    random_state: int = 42
) -> Pipeline:
    """
    Constructs an sklearn Pipeline containing:
      1. 'scaler': StandardScaler()
      2. 'svm': SVC(kernel='rbf', ...)

    Parameters:
        C: Regularization parameter. Default: 1.0.
        gamma: Kernel coefficient ('scale', 'auto', or float). Default: 'scale'.
        class_weight: Imbalance mitigation ('balanced' or dict). Default: 'balanced'.
        probability: Whether to enable Platt scaling probability estimation. Default: False.
        random_state: Random state seed.

    Returns:
        Configured sklearn.pipeline.Pipeline.
    """
    svc = SVC(
        C=C,
        kernel="rbf",
        gamma=gamma,
        class_weight=class_weight,
        probability=probability,
        random_state=random_state
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", svc)
    ])
    return pipeline


def train_svm(
    pipeline: Pipeline,
    X_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: Optional[np.ndarray] = None
) -> Tuple[Pipeline, float]:
    """
    Fits the SVM Pipeline (StandardScaler + SVC) strictly on training data.

    Parameters:
        pipeline: Unfitted sklearn Pipeline.
        X_train: Raw training feature matrix (N_train, N_features).
        y_train: Binary training labels (N_train,).
        sample_weight: Optional sample weights for individual windows.

    Returns:
        pipeline: Fitted Pipeline.
        training_time_sec: Wall-clock training duration in seconds.
    """
    t0 = time.time()
    fit_params = {}
    if sample_weight is not None:
        fit_params["svm__sample_weight"] = sample_weight

    pipeline.fit(X_train, y_train, **fit_params)
    training_time = time.time() - t0
    return pipeline, training_time


def predict_svm(pipeline: Pipeline, X: np.ndarray) -> np.ndarray:
    """
    Generates discrete binary class predictions (0 = Healthy, 1 = Damaged).

    Parameters:
        pipeline: Fitted SVM Pipeline.
        X: Feature matrix.

    Returns:
        Predicted binary labels.
    """
    return pipeline.predict(X)


def predict_decision_scores(pipeline: Pipeline, X: np.ndarray) -> np.ndarray:
    """
    Computes continuous decision function values for ranking metrics (ROC-AUC, PR-AUC).
    In binary classification, positive values correspond to Damaged (class 1)
    and negative values correspond to Healthy (class 0).

    Parameters:
        pipeline: Fitted SVM Pipeline.
        X: Feature matrix.

    Returns:
        1D array of decision function scores.
    """
    return pipeline.decision_function(X)


def save_svm(pipeline: Pipeline, filepath: str) -> None:
    """
    Serializes the fitted SVM pipeline to disk using joblib.

    Parameters:
        pipeline: Fitted Pipeline.
        filepath: Destination file path (.joblib).
    """
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    joblib.dump(pipeline, filepath)


def load_svm(filepath: str) -> Pipeline:
    """
    Deserializes a saved SVM pipeline from disk.

    Parameters:
        filepath: Path to the .joblib file.

    Returns:
        Loaded sklearn Pipeline.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found at: {filepath}")
    return joblib.load(filepath)

