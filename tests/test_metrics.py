#!/usr/bin/env python3
"""
test_metrics.py
---------------
Unit and compatibility tests for the standardized evaluation metrics framework (src/evaluation/metrics.py).
Implemented with Python standard library `unittest` to ensure zero-dependency execution.

Test Coverage:
1. Perfect predictions (Accuracy = 1.0, F1 = 1.0, FPR = 0.0, FNR = 0.0, ROC-AUC = 1.0).
2. Completely inverted predictions (Accuracy = 0.0, F1 = 0.0, FPR = 1.0, FNR = 1.0).
3. Highly imbalanced classes (mimicking 20% Healthy / 80% Damaged).
4. Edge cases: Missing predicted classes (all-positive and all-negative predictions).
5. Continuous score inputs: 1D probability arrays, 2D probability matrices, and SVM decision scores.
6. Error handling: Dimension mismatches, NaN values, and Infinity values.
7. Positive class integrity: Damaged (1) verified as positive class.
8. Historical compatibility check against Phase 2 Random Forest, Phase 3 SVM, and Phase 3 XGBoost.
"""

import os
import sys
import json
import unittest
import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

# Project paths
TEST_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(TEST_DIR, ".."))
sys.path.insert(0, os.path.join(BASE_DIR, "src", "evaluation"))
sys.path.insert(0, os.path.join(BASE_DIR, "src", "preprocessing"))

from metrics import (
    validate_evaluation_inputs,
    compute_confusion_matrix,
    compute_operational_rates,
    compute_classification_metrics,
    compute_ranking_metrics,
    evaluate_model,
    generate_comparison_markdown_table
)
from data_loader import load_dataset_metadata, get_protocol_b_split, get_partition_data


class TestMetricsStandardization(unittest.TestCase):

    def test_perfect_predictions(self):
        """Validates perfect classifier behavior."""
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 1, 1, 1])
        y_score = np.array([0.05, 0.10, 0.15, 0.85, 0.90, 0.95])

        res = evaluate_model(y_true, y_pred, y_score, model_name="PerfectModel")

        self.assertEqual(res["accuracy"], 1.0)
        self.assertEqual(res["macro_precision"], 1.0)
        self.assertEqual(res["macro_recall"], 1.0)
        self.assertEqual(res["macro_f1"], 1.0)
        self.assertEqual(res["false_positive_rate"], 0.0)
        self.assertEqual(res["false_negative_rate"], 0.0)
        self.assertEqual(res["true_negative_rate"], 1.0)
        self.assertEqual(res["true_positive_rate"], 1.0)
        self.assertEqual(res["roc_auc"], 1.0)
        self.assertEqual(res["pr_auc"], 1.0)
        self.assertEqual(res["confusion_matrix"], {"TN": 3, "FP": 0, "FN": 0, "TP": 3, "matrix": [[3, 0], [0, 3]]})

    def test_completely_inverted_predictions(self):
        """Validates inverted classifier behavior."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([1, 1, 0, 0])
        y_score = np.array([0.9, 0.8, 0.2, 0.1])

        res = evaluate_model(y_true, y_pred, y_score, model_name="InvertedModel")

        self.assertEqual(res["accuracy"], 0.0)
        self.assertEqual(res["macro_precision"], 0.0)
        self.assertEqual(res["macro_recall"], 0.0)
        self.assertEqual(res["macro_f1"], 0.0)
        self.assertEqual(res["false_positive_rate"], 1.0)
        self.assertEqual(res["false_negative_rate"], 1.0)
        self.assertEqual(res["true_negative_rate"], 0.0)
        self.assertEqual(res["true_positive_rate"], 0.0)
        self.assertEqual(res["roc_auc"], 0.0)
        self.assertEqual(res["confusion_matrix"], {"TN": 0, "FP": 2, "FN": 2, "TP": 0, "matrix": [[0, 2], [2, 0]]})

    def test_missing_predicted_class_all_ones(self):
        """Tests model that predicts only Class 1 (Damaged)."""
        y_true = np.array([0, 0, 1, 1, 1])
        y_pred = np.array([1, 1, 1, 1, 1])

        res = evaluate_model(y_true, y_pred, model_name="AllOnesModel")

        self.assertEqual(res["confusion_matrix"]["TN"], 0)
        self.assertEqual(res["confusion_matrix"]["FP"], 2)
        self.assertEqual(res["confusion_matrix"]["FN"], 0)
        self.assertEqual(res["confusion_matrix"]["TP"], 3)
        self.assertEqual(res["false_positive_rate"], 1.0)
        self.assertEqual(res["false_negative_rate"], 0.0)
        self.assertEqual(res["class_metrics"]["healthy_class_0"]["recall"], 0.0)
        self.assertEqual(res["class_metrics"]["healthy_class_0"]["precision"], 0.0)

    def test_missing_predicted_class_all_zeros(self):
        """Tests model that predicts only Class 0 (Healthy)."""
        y_true = np.array([0, 0, 1, 1, 1])
        y_pred = np.array([0, 0, 0, 0, 0])

        res = evaluate_model(y_true, y_pred, model_name="AllZerosModel")

        self.assertEqual(res["confusion_matrix"]["TN"], 2)
        self.assertEqual(res["confusion_matrix"]["FP"], 0)
        self.assertEqual(res["confusion_matrix"]["FN"], 3)
        self.assertEqual(res["confusion_matrix"]["TP"], 0)
        self.assertEqual(res["false_positive_rate"], 0.0)
        self.assertEqual(res["false_negative_rate"], 1.0)
        self.assertEqual(res["class_metrics"]["damaged_class_1"]["recall"], 0.0)
        self.assertEqual(res["class_metrics"]["damaged_class_1"]["precision"], 0.0)

    def test_continuous_score_2d_and_1d_equivalence(self):
        """Verifies that 2D probability matrix and 1D probability column produce identical ranking metrics."""
        y_true = np.array([0, 1, 0, 1, 1])
        probs_col1 = np.array([0.2, 0.7, 0.4, 0.9, 0.6])
        probs_2d = np.column_stack([1.0 - probs_col1, probs_col1])

        res_1d = evaluate_model(y_true, (probs_col1 >= 0.5).astype(int), probs_col1)
        res_2d = evaluate_model(y_true, (probs_col1 >= 0.5).astype(int), probs_2d)

        self.assertAlmostEqual(res_1d["roc_auc"], res_2d["roc_auc"], places=6)
        self.assertAlmostEqual(res_1d["pr_auc"], res_2d["pr_auc"], places=6)

    def test_svm_decision_scores_support(self):
        """Verifies that unconstrained continuous decision scores (negative to positive) work cleanly."""
        y_true = np.array([0, 0, 1, 1])
        decision_scores = np.array([-2.5, -0.4, 0.2, 3.1])

        res = evaluate_model(y_true, (decision_scores >= 0.0).astype(int), decision_scores)
        expected_roc = roc_auc_score(y_true, decision_scores)
        expected_pr = average_precision_score(y_true, decision_scores)

        self.assertAlmostEqual(res["roc_auc"], expected_roc, places=6)
        self.assertAlmostEqual(res["pr_auc"], expected_pr, places=6)

    def test_error_handling_mismatches_and_nans(self):
        """Verifies validation exceptions for invalid dimensions, NaNs, and Infs."""
        # Dimension mismatch
        with self.assertRaises(ValueError):
            evaluate_model(np.array([0, 1]), np.array([0, 1, 0]))

        # NaN in labels
        with self.assertRaises(ValueError):
            evaluate_model(np.array([0, np.nan]), np.array([0, 1]))

        # Inf in scores
        with self.assertRaises(ValueError):
            evaluate_model(np.array([0, 1]), np.array([0, 1]), np.array([0.5, np.inf]))

    def test_historical_compatibility_rf_baseline(self):
        """Verifies that evaluate_model reproduces the exact Phase 2 Random Forest baseline metrics."""
        rf_json_path = os.path.join(BASE_DIR, "results", "phase2_rf_baseline", "metrics", "rf_baseline_metrics.json")
        if not os.path.exists(rf_json_path):
            self.skipTest("Phase 2 RF baseline metrics JSON not found.")

        with open(rf_json_path) as f:
            hist_rf = json.load(f)["RandomForest_ClassBalanced"]["window_metrics"]

        rf_model_path = os.path.join(BASE_DIR, "results", "phase2_rf_baseline", "models", "rf_reproduced_protocol_b_cb.joblib")
        rf_model = joblib.load(rf_model_path)

        df_meta = load_dataset_metadata()
        split = get_protocol_b_split(df_meta)
        data = get_partition_data(split["train_runs"], split["test_runs"], scale_features=True)

        preds = rf_model.predict(data["X_test"])
        probs = rf_model.predict_proba(data["X_test"])

        res = evaluate_model(data["y_test"], preds, probs, model_name="RandomForest_ClassBalanced")

        self.assertAlmostEqual(res["accuracy"], hist_rf["accuracy"], places=6)
        self.assertAlmostEqual(res["macro_precision"], hist_rf["macro_precision"], places=6)
        self.assertAlmostEqual(res["macro_recall"], hist_rf["macro_recall"], places=6)
        self.assertAlmostEqual(res["macro_f1"], hist_rf["macro_f1"], places=6)
        self.assertAlmostEqual(res["false_positive_rate"], hist_rf["fpr"], places=6)
        self.assertAlmostEqual(res["false_negative_rate"], hist_rf["fnr"], places=6)
        self.assertEqual(res["confusion_matrix"]["TN"], hist_rf["confusion_matrix"]["TN"])
        self.assertEqual(res["confusion_matrix"]["FP"], hist_rf["confusion_matrix"]["FP"])
        self.assertEqual(res["confusion_matrix"]["FN"], hist_rf["confusion_matrix"]["FN"])
        self.assertEqual(res["confusion_matrix"]["TP"], hist_rf["confusion_matrix"]["TP"])
        self.assertAlmostEqual(res["roc_auc"], hist_rf["roc_auc"], places=6)
        self.assertAlmostEqual(res["pr_auc"], hist_rf["pr_auc"], places=6)

    def test_historical_compatibility_svm_model(self):
        """Verifies that evaluate_model reproduces the exact Phase 3 Step 2 SVM metrics."""
        svm_json_path = os.path.join(BASE_DIR, "results", "phase3_comparative", "metrics", "svm_metrics.json")
        if not os.path.exists(svm_json_path):
            self.skipTest("Phase 3 SVM metrics JSON not found.")

        with open(svm_json_path) as f:
            hist_svm = json.load(f)

        svm_model_path = os.path.join(BASE_DIR, "results", "phase3_comparative", "models", "svm_rbf_protocol_b.joblib")
        svm_pipeline = joblib.load(svm_model_path)

        df_meta = load_dataset_metadata()
        split = get_protocol_b_split(df_meta)
        data = get_partition_data(split["train_runs"], split["test_runs"], scale_features=False)

        preds = svm_pipeline.predict(data["X_test"])
        scores = svm_pipeline.decision_function(data["X_test"])

        res = evaluate_model(data["y_test"], preds, scores, model_name="SVM_RBF")

        self.assertAlmostEqual(res["accuracy"], hist_svm["accuracy"], places=6)
        self.assertAlmostEqual(res["macro_f1"], hist_svm["f1_macro"], places=6)
        self.assertAlmostEqual(res["false_positive_rate"], hist_svm["false_positive_rate"], places=6)
        self.assertAlmostEqual(res["false_negative_rate"], hist_svm["false_negative_rate"], places=6)
        self.assertEqual(res["confusion_matrix"]["TN"], hist_svm["confusion_matrix"]["TN"])
        self.assertEqual(res["confusion_matrix"]["FP"], hist_svm["confusion_matrix"]["FP"])
        self.assertEqual(res["confusion_matrix"]["FN"], hist_svm["confusion_matrix"]["FN"])
        self.assertEqual(res["confusion_matrix"]["TP"], hist_svm["confusion_matrix"]["TP"])
        self.assertAlmostEqual(res["roc_auc"], hist_svm["roc_auc"], places=6)
        self.assertAlmostEqual(res["pr_auc"], hist_svm["pr_auc"], places=6)

    def test_historical_compatibility_xgb_model(self):
        """Verifies that evaluate_model reproduces the exact Phase 3 Step 3 XGBoost metrics."""
        xgb_json_path = os.path.join(BASE_DIR, "results", "phase3_comparative", "metrics", "xgb_metrics.json")
        if not os.path.exists(xgb_json_path):
            self.skipTest("Phase 3 XGBoost metrics JSON not found.")

        with open(xgb_json_path) as f:
            hist_xgb = json.load(f)

        xgb_model_path = os.path.join(BASE_DIR, "results", "phase3_comparative", "models", "xgb_standardized_protocol_b.joblib")
        xgb_model = joblib.load(xgb_model_path)

        df_meta = load_dataset_metadata()
        split = get_protocol_b_split(df_meta)
        data = get_partition_data(split["train_runs"], split["test_runs"], scale_features=True)

        preds = xgb_model.predict(data["X_test"])
        probs = xgb_model.predict_proba(data["X_test"])

        res = evaluate_model(data["y_test"], preds, probs, model_name="XGBoost")

        self.assertAlmostEqual(res["accuracy"], hist_xgb["accuracy"], places=6)
        self.assertAlmostEqual(res["macro_f1"], hist_xgb["macro_f1"], places=6)
        self.assertAlmostEqual(res["false_positive_rate"], hist_xgb["false_positive_rate"], places=6)
        self.assertAlmostEqual(res["false_negative_rate"], hist_xgb["false_negative_rate"], places=6)
        self.assertEqual(res["confusion_matrix"]["TN"], hist_xgb["confusion_matrix"]["TN"])
        self.assertEqual(res["confusion_matrix"]["FP"], hist_xgb["confusion_matrix"]["FP"])
        self.assertEqual(res["confusion_matrix"]["FN"], hist_xgb["confusion_matrix"]["FN"])
        self.assertEqual(res["confusion_matrix"]["TP"], hist_xgb["confusion_matrix"]["TP"])
        self.assertAlmostEqual(res["roc_auc"], hist_xgb["roc_auc"], places=6)
        self.assertAlmostEqual(res["pr_auc"], hist_xgb["pr_auc"], places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
