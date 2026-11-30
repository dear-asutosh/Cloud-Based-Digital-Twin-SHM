#!/usr/bin/env python3
"""
test_phase5_rf_optimization.py
------------------------------
Unit and integrity tests for Phase 5 Controlled Random Forest Optimization.
Verifies:
1. Correct grouped splitting (StratifiedGroupKFold) with zero run-level leakage.
2. Search result serialization (cv_results.csv, validation_summary.json).
3. Best parameter persistence (best_parameters.json).
4. Optimized pipeline artifact loading and prediction shape/values.
5. Metric computation consistency on held-out test set.
6. Baseline & Digital Twin artifact preservation (untouched).
"""

import os
import sys
import json
import unittest
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIR = os.path.abspath(os.path.join(TESTS_DIR, ".."))
GUIDE_ROOT = os.path.abspath(os.path.join(SOURCE_DIR, "..", ".."))

sys.path.insert(0, os.path.join(SOURCE_DIR, "src"))
sys.path.insert(0, os.path.join(SOURCE_DIR, "src", "preprocessing"))

from run_phase5_rf_optimization import audit_grouped_cv_folds, healthy_fpr_score
from data_loader import load_dataset_metadata, get_protocol_b_split, load_cached_dataset, DEFAULT_CACHE_DIR

RESULTS_DIR = os.path.join(GUIDE_ROOT, "05_Experimental_Results", "phase5_rf_optimization")
MODEL_PATH = os.path.join(GUIDE_ROOT, "04_Implementation", "outputs", "phase5_rf_optimization", "rf_optimized_protocol_b.joblib")
BASELINE_MODEL_PATH = os.path.join(GUIDE_ROOT, "06_Digital_Twin_Prototype", "backend", "models", "rf_reproduced_protocol_b_cb.joblib")
BASELINE_SCALER_PATH = os.path.join(GUIDE_ROOT, "06_Digital_Twin_Prototype", "backend", "scaler_protocol_b.joblib")
BASELINE_METRICS_PATH = os.path.join(GUIDE_ROOT, "05_Experimental_Results", "Evaluation_Metrics", "phase2_rf_baseline", "rf_baseline_metrics.json")


class TestPhase5RFOptimization(unittest.TestCase):

    def test_01_grouped_cv_no_run_leakage(self):
        """Verify StratifiedGroupKFold keeps all windows of each run in one fold."""
        rng = np.random.RandomState(42)
        n_runs = 40
        groups = np.repeat([f"RUN_{i:02d}" for i in range(n_runs)], 20)
        run_labels = np.array([0] * 8 + [1] * 32)
        y = np.repeat(run_labels, 20)
        X = rng.randn(len(y), 10)

        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        fold_reports = audit_grouped_cv_folds(sgkf, X, y, groups)
        self.assertEqual(len(fold_reports), 5)
        for rep in fold_reports:
            self.assertGreater(rep["val_healthy_runs"], 0)
            self.assertGreater(rep["val_damaged_runs"], 0)

    def test_02_cv_results_and_best_params_serialized(self):
        """Verify cv_results.csv, best_parameters.json, and validation_summary.json exist and are valid."""
        cv_csv = os.path.join(RESULTS_DIR, "cv_results.csv")
        best_json = os.path.join(RESULTS_DIR, "best_parameters.json")
        val_json = os.path.join(RESULTS_DIR, "validation_summary.json")

        for path in [cv_csv, best_json, val_json]:
            self.assertTrue(os.path.exists(path), f"Missing artifact: {path}")

        df_cv = pd.read_csv(cv_csv)
        self.assertEqual(len(df_cv), 40)
        self.assertIn("mean_test_f1_macro", df_cv.columns)

        with open(best_json, "r") as f:
            bp = json.load(f)
        self.assertEqual(bp["n_iter"], 40)
        self.assertEqual(bp["random_state"], 42)
        self.assertIn("best_rf_params", bp)

        with open(val_json, "r") as f:
            vs = json.load(f)
        self.assertEqual(len(vs["fold_distribution"]), 5)
        self.assertAlmostEqual(
            vs["best_candidate"]["metrics"]["f1_macro"]["mean"],
            bp["best_cv_macro_f1"],
            places=8,
        )

    def test_03_optimized_pipeline_loads_and_predicts(self):
        """Verify optimized pipeline loads cleanly and matches reported test metrics."""
        self.assertTrue(os.path.exists(MODEL_PATH), f"Missing model: {MODEL_PATH}")
        pipe = joblib.load(MODEL_PATH)
        self.assertIsInstance(pipe, Pipeline)
        self.assertIn("scaler", pipe.named_steps)
        self.assertIn("rf", pipe.named_steps)

        cache_test_path = os.path.join(DEFAULT_CACHE_DIR, "hbta_16ch_features_test_stride.npz")
        if not os.path.exists(cache_test_path):
            self.skipTest("Feature cache not present in DEFAULT_CACHE_DIR / HBTA_CACHE_DIR")

        df_meta = load_dataset_metadata()
        split_b = get_protocol_b_split(df_meta)
        test_cache = load_cached_dataset(DEFAULT_CACHE_DIR, stride_mode="test")
        test_mask = np.isin(test_cache["run_ids"], split_b["test_runs"])
        X_test = test_cache["features"][test_mask]
        y_test = test_cache["binary_labels"][test_mask]

        y_pred = pipe.predict(X_test)
        self.assertEqual(y_pred.shape, (1370,))
        self.assertTrue(set(np.unique(y_pred)).issubset({0, 1}))

        with open(os.path.join(RESULTS_DIR, "final_test_metrics.json"), "r") as f:
            ftm = json.load(f)
        rep = ftm["optimized_rf"]["window_metrics"]

        self.assertAlmostEqual(accuracy_score(y_test, y_pred), rep["accuracy"], places=6)
        self.assertAlmostEqual(f1_score(y_test, y_pred, average="macro"), rep["macro_f1"], places=6)
        self.assertEqual(confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(), rep["confusion_matrix"]["matrix_raw"])

    def test_04_healthy_fpr_metric_definition(self):
        """Verify healthy_fpr_score matches FP / (TN + FP)."""
        y_true = np.array([0, 0, 0, 0, 1, 1])
        y_pred = np.array([0, 1, 1, 1, 1, 0])
        self.assertAlmostEqual(healthy_fpr_score(y_true, y_pred), 0.75, places=8)

    def test_05_baseline_artifacts_preserved(self):
        """Verify original baseline model, scaler, and historical metrics remain intact."""
        for path in [BASELINE_MODEL_PATH, BASELINE_SCALER_PATH, BASELINE_METRICS_PATH]:
            self.assertTrue(os.path.exists(path), f"Baseline artifact missing: {path}")

        with open(BASELINE_METRICS_PATH, "r") as f:
            bm = json.load(f)
        cb = bm["RandomForest_ClassBalanced"]["window_metrics"]
        self.assertAlmostEqual(cb["accuracy"], 0.7328467153284671, places=8)
        self.assertAlmostEqual(cb["macro_f1"], 0.5268212033021165, places=8)
        self.assertEqual(cb["confusion_matrix"]["matrix_raw"], [[50, 263], [103, 954]])


if __name__ == "__main__":
    unittest.main()

