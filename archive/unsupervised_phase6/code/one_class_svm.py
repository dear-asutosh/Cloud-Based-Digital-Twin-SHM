#!/usr/bin/env python3
"""
one_class_svm.py
-----------------
One-Class Support Vector Machine (OC-SVM) model implementation with RBF kernel
for unsupervised structural anomaly detection on the Hell Bridge dataset.

Design:
- Trained strictly on healthy (UDS) vibration measurements.
- Uses RBF kernel with configurable nu in {0.01, 0.05, 0.10}.
- Continuous anomaly score: S(x) = -decision_function(x).
- Threshold calibrated on separate healthy validation runs (and default hyperplane at 0.0).
- Comprehensive window-level and run-level metric reporting.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.svm import OneClassSVM
from isolation_forest import evaluate_unsupervised_predictions, calibrate_threshold


def build_one_class_svm(
    kernel: str = "rbf",
    gamma: Union[str, float] = "scale",
    nu: float = 0.05
) -> OneClassSVM:
    """Builds and returns a OneClassSVM instance."""
    return OneClassSVM(
        kernel=kernel,
        gamma=gamma,
        nu=nu
    )


def compute_ocsvm_anomaly_scores(model: OneClassSVM, X: np.ndarray) -> np.ndarray:
    """
    Computes continuous anomaly score S(x) = -decision_function(x).
    Higher values indicate greater distance outside the healthy boundary.
    """
    return -model.decision_function(X)

