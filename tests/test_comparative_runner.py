"""
Unit and Integration Tests for Comparative Experiment Runner (Phase 3 Step 5)
=============================================================================
Author: Asutosh Sahoo (MCA Dissertation)
Project: Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest
Framework: unittest (Zero external testing dependencies)

Verifies:
1. Model loading across all 4 models (RF CB, SVM RBF, XGB, RF RB).
2. Protocol B test feature matrix shape (1370, 288), labels, and run isolation.
3. Prediction output shapes, alignment, and discrete binary values {0, 1}.
4. Output directory structure and existence of all required summary files.
5. comparative_summary_metrics.json schema and valid numeric bounds [0.0, 1.0].
6. harmonized_latency_benchmarks.json schema and positive latency metrics.
7. Repeatability: 100% deterministic predictions across consecutive evaluation passes.
"""

import os
import sys
import json
import unittest
import numpy as np
import pandas as pd
import joblib

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_FINAL = os.path.join(BASE_DIR, "results", "phase3_comparative", "final_comparison")
sys.path.insert(0, os.path.join(BASE_DIR, "src", "preprocessing"))
sys.path.insert(0, os.path.join(BASE_DIR, "src", "evaluation"))
from data_loader import load_dataset_metadata, get_protocol_b_split, get_partition_data

MODEL_PATHS = {
    "RandomForest_ClassBalanced": os.path.join(
        BASE_DIR, "results", "phase2_rf_baseline", "models", "rf_reproduced_protocol_b_cb.joblib"
    ),
    "SVM_RBF": os.path.join(
        BASE_DIR, "results", "phase3_comparative", "models", "svm_rbf_protocol_b.joblib"
    ),
    "XGBoost": os.path.join(
        BASE_DIR, "results", "phase3_comparative", "models", "xgb_standardized_protocol_b.joblib"
    ),
    "RandomForest_RunBalanced": os.path.join(
        BASE_DIR, "results", "phase2_rf_baseline", "models", "rf_reproduced_protocol_b_rb.joblib"
    ),
}


class TestComparativeRunner(unittest.TestCase):
    """Test suite verifying the unified comparative experiment pipeline."""

    @classmethod
    def setUpClass(cls):
        """Load and verify Protocol B partition data."""
        df_meta = load_dataset_metadata()
        split = get_protocol_b_split(df_meta)
        cls.train_runs = split["train_runs"]
        cls.test_runs = split["test_runs"]

        cls.data_scaled = get_partition_data(cls.train_runs, cls.test_runs, scale_features=True)
        cls.data_raw = get_partition_data(cls.train_runs, cls.test_runs, scale_features=False)

        cls.X_test_scaled = cls.data_scaled["X_test"]
        cls.X_test_raw = cls.data_raw["X_test"]
        cls.y_test = cls.data_scaled["y_test"]
        cls.test_runs_arr = cls.data_scaled["test_runs"]

    def test_01_feature_cache_dimensions_and_integrity(self):
        """Verify Protocol B test feature matrix shape (1370, 288) and class balance."""
        self.assertEqual(self.X_test_scaled.shape, (1370, 288))
        self.assertEqual(self.X_test_raw.shape, (1370, 288))
        self.assertEqual(self.y_test.shape, (1370,))
        self.assertFalse(np.isnan(self.X_test_scaled).any(), "NaN values found in X_test")
        self.assertFalse(np.isinf(self.X_test_scaled).any(), "Inf values found in X_test")

        # Class balance: 313 Healthy (0), 1057 Damaged (1)
        unique, counts = np.unique(self.y_test, return_counts=True)
        dist = dict(zip(unique, counts))
        self.assertEqual(dist[0], 313)
        self.assertEqual(dist[1], 1057)

        # 10 physical test runs
        unique_runs = np.unique(self.test_runs_arr)
        self.assertEqual(len(unique_runs), 10)

        # Zero train/test overlap
        overlap = set(self.train_runs).intersection(set(self.test_runs))
        self.assertEqual(len(overlap), 0)

    def test_02_all_models_load_successfully(self):
        """Verify that all four model artifacts load without error and have valid types."""
        for name, path in MODEL_PATHS.items():
            self.assertTrue(os.path.exists(path), f"Model artifact not found: {path}")
            model = joblib.load(path)
            self.assertIsNotNone(model, f"Loaded model {name} is None")

            if "RandomForest" in name:
                from sklearn.ensemble import RandomForestClassifier
                self.assertIsInstance(model, RandomForestClassifier)
            elif name == "SVM_RBF":
                from sklearn.pipeline import Pipeline
                from sklearn.preprocessing import StandardScaler
                from sklearn.svm import SVC
                self.assertIsInstance(model, Pipeline)
                self.assertIsInstance(model.named_steps["scaler"], StandardScaler)
                self.assertIsInstance(model.named_steps["svm"], SVC)
            elif name == "XGBoost":
                self.assertTrue(hasattr(model, "predict"))

    def test_03_prediction_generation_and_shape_alignment(self):
        """Verify that all models generate predictions with shape (1370,) in {0, 1}."""
        for name, path in MODEL_PATHS.items():
            model = joblib.load(path)
            if name == "SVM_RBF":
                preds = model.predict(self.X_test_raw)
            else:
                preds = model.predict(self.X_test_scaled)

            self.assertEqual(preds.shape, (1370,), f"{name} prediction shape mismatch")
            unique_vals = set(np.unique(preds))
            self.assertTrue(unique_vals.issubset({0, 1}), f"{name} generated invalid labels: {unique_vals}")

    def test_04_generated_output_files_exist(self):
        """Verify existence of all generated summary tables, metrics, and figures."""
        expected_files = [
            os.path.join(DIR_FINAL, "comparative_summary_table.csv"),
            os.path.join(DIR_FINAL, "comparative_summary_metrics.json"),
            os.path.join(DIR_FINAL, "harmonized_latency_benchmarks.json"),
            os.path.join(DIR_FINAL, "comparison_config.json"),
            os.path.join(DIR_FINAL, "executive_summary.txt"),
            os.path.join(DIR_FINAL, "reports", "comparative_summary_table.csv"),
            os.path.join(DIR_FINAL, "reports", "executive_summary.txt"),
            os.path.join(DIR_FINAL, "metrics", "comparative_summary_metrics.json"),
            os.path.join(DIR_FINAL, "config", "comparison_config.json"),
            os.path.join(DIR_FINAL, "benchmarks", "harmonized_latency_benchmarks.json"),
            os.path.join(DIR_FINAL, "figures", "comparative_confusion_matrices.png"),
            os.path.join(DIR_FINAL, "figures", "comparative_roc_curves.png"),
            os.path.join(DIR_FINAL, "figures", "comparative_pr_curves.png"),
            os.path.join(DIR_FINAL, "figures", "comparative_metrics_barchart.png"),
            os.path.join(DIR_FINAL, "figures", "comparative_latency_barchart.png"),
            os.path.join(DIR_FINAL, "figures", "comparative_fpr_vs_fnr.png"),
            os.path.join(DIR_FINAL, "figures", "comparative_model_size.png"),
            os.path.join(DIR_FINAL, "figures", "fig1_comparative_confusion_matrices.png"),
            os.path.join(DIR_FINAL, "figures", "fig2_roc_curves_comparison.png"),
            os.path.join(DIR_FINAL, "figures", "fig3_pr_curves_comparison.png"),
            os.path.join(DIR_FINAL, "figures", "fig4_metrics_radar_bar_comparison.png"),
            os.path.join(DIR_FINAL, "figures", "fig5_latency_throughput_comparison.png"),
            os.path.join(DIR_FINAL, "figures", "fig6_healthy_fpr_vs_damaged_fnr.png"),
            os.path.join(DIR_FINAL, "figures", "fig7_model_size_comparison.png")
        ]
        for fpath in expected_files:
            self.assertTrue(os.path.exists(fpath), f"Required output file missing: {fpath}")

    def test_05_comparative_summary_table_schema(self):
        """Verify comparative_summary_table.csv has all models and required columns."""
        csv_path = os.path.join(DIR_FINAL, "comparative_summary_table.csv")
        self.assertTrue(os.path.exists(csv_path))
        df = pd.read_csv(csv_path)

        required_cols = [
            "Model", "Role", "Accuracy", "Macro_Precision",
            "Macro_Recall", "Macro_F1", "Healthy_Precision",
            "Healthy_Recall_TNR", "Damaged_Precision",
            "Damaged_Recall_TPR", "Healthy_FPR",
            "Damaged_FNR", "ROC_AUC", "PR_AUC"
        ]
        for col in required_cols:
            self.assertIn(col, df.columns, f"Missing column: {col}")

        # Check all 4 models present
        model_names = set(df["Model"].values)
        expected_models = {
            "RandomForest_ClassBalanced", "SVM_RBF", "XGBoost", "RandomForest_RunBalanced"
        }
        self.assertEqual(model_names, expected_models)

    def test_06_summary_metrics_numeric_bounds(self):
        """Verify metric values are mathematically valid."""
        json_path = os.path.join(DIR_FINAL, "comparative_summary_metrics.json")
        self.assertTrue(os.path.exists(json_path))
        with open(json_path, "r", encoding="utf-8") as f:
            full_json = json.load(f)

        metrics_dict = full_json["models"]
        for model_name, m in metrics_dict.items():
            self.assertGreaterEqual(m["accuracy"], 0.0)
            self.assertLessEqual(m["accuracy"], 1.0)
            self.assertGreaterEqual(m["macro_f1"], 0.0)
            self.assertLessEqual(m["macro_f1"], 1.0)
            self.assertGreaterEqual(m["roc_auc"], 0.0)
            self.assertLessEqual(m["roc_auc"], 1.0)
            self.assertGreaterEqual(m["pr_auc"], 0.0)
            self.assertLessEqual(m["pr_auc"], 1.0)
            self.assertGreaterEqual(m["false_positive_rate"], 0.0)
            self.assertLessEqual(m["false_positive_rate"], 1.0)
            self.assertGreaterEqual(m["false_negative_rate"], 0.0)
            self.assertLessEqual(m["false_negative_rate"], 1.0)

            # Confusion matrix sum must equal 1,370
            cm = m["confusion_matrix"]
            cm_sum = cm["TN"] + cm["FP"] + cm["FN"] + cm["TP"]
            self.assertEqual(cm_sum, 1370)
            self.assertEqual(cm["TN"] + cm["FP"], 313)
            self.assertEqual(cm["FN"] + cm["TP"], 1057)

    def test_07_latency_benchmarks_validity(self):
        """Verify harmonized_latency_benchmarks.json contains valid timings."""
        bench_path = os.path.join(DIR_FINAL, "harmonized_latency_benchmarks.json")
        self.assertTrue(os.path.exists(bench_path))
        with open(bench_path, "r", encoding="utf-8") as f:
            bench_dict = json.load(f)

        for model_name, b in bench_dict.items():
            self.assertGreater(b["model_size_mb"], 0.0)
            single_p = b["single_window_latency_ms"]["full_pipeline"]
            self.assertGreater(single_p["mean"], 0.0)
            self.assertGreater(single_p["median"], 0.0)

            batch_p = b["batch_latency_ms"]["full_pipeline"]
            self.assertGreater(batch_p["total_mean"], 0.0)

    def test_08_repeatability_and_determinism(self):
        """Verify that predictions generated across runs are 100% bitwise identical."""
        for name, path in MODEL_PATHS.items():
            model = joblib.load(path)
            if name == "SVM_RBF":
                p1 = model.predict(self.X_test_raw)
                p2 = model.predict(self.X_test_raw)
            else:
                p1 = model.predict(self.X_test_scaled)
                p2 = model.predict(self.X_test_scaled)

            np.testing.assert_array_equal(p1, p2, err_msg=f"{name} predictions are not deterministic!")


if __name__ == "__main__":
    unittest.main()
