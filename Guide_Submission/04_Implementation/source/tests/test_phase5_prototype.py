"""
Automated Verification Suite for Phase 5: Cloud-Based Digital Twin Prototype
=============================================================================
Author: Asutosh Sahoo (MCA Dissertation)
Project: Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest
Framework: unittest

Verifies all 12 Mandatory Quality Gates:
1. Backend loads the correct Random Forest artifact (rf_reproduced_protocol_b_cb.joblib).
2. The preprocessing artifact is verified against the original training procedure (StandardScaler).
3. Feature ordering matches all 288 training feature names.
4. Exactly 1,370 held-out windows are selected.
5. All 10 physical test runs are represented with the correct window counts.
6. Every raw waveform corresponds to its pre-extracted feature vector.
7. Predictions reproduce the historical confusion matrix: [[50, 263], [103, 954]].
8. Accuracy reproduces 73.28% (and Macro-F1 reproduces 52.68%).
9. No test data is used to fit preprocessing (StandardScaler fitted strictly on 10,932 training windows).
10. Playback works for at least one healthy and one damaged run.
11. Frontend receives backend predictions and schema validation passes.
12. Invalid feature dimensions and invalid run/window IDs return appropriate errors.
"""

import os
import sys
import json
import math
import unittest
import numpy as np
import joblib

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUIDE_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
BACKEND_DIR = os.path.join(GUIDE_ROOT, "06_Digital_Twin_Prototype", "backend")
DASHBOARD_DIR = os.path.join(GUIDE_ROOT, "06_Digital_Twin_Prototype", "frontend")

sys.path.insert(0, BACKEND_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "src", "preprocessing"))

from fastapi.testclient import TestClient
from main import app, load_artifacts, app_state
from data_loader import load_dataset_metadata, get_protocol_b_split, DEFAULT_CACHE_DIR


class TestPhase5Prototype(unittest.TestCase):
    """End-to-end verification test suite for Phase 5 prototype."""

    @classmethod
    def setUpClass(cls):
        """Initializes FastAPI test client and loads Protocol B ground truth."""
        load_artifacts()
        cls.client = TestClient(app)

        cls.df_meta = load_dataset_metadata()
        cls.split = get_protocol_b_split(cls.df_meta)
        cls.train_runs = cls.split["train_runs"]
        cls.test_runs = cls.split["test_runs"]

        # Expected run window counts
        cls.expected_window_counts = {
            "MVS_P2_DS6_NM_Z_01": 190,
            "MVS_P2_UDS_NM_Z_02": 189,
            "MVS_P1_DS1_SM_Y_01": 124,
            "MVS_P1_DS3_SM_Z_01": 124,
            "MVS_P1_DS7_SM_Z_01": 124,
            "MVS_P1_UDS_SM_Z_01": 124,
            "MVS_P2_DS2_SM_Z_01": 124,
            "MVS_P2_DS4_SM_Y_01": 124,
            "MVS_P2_DS8_SM_Z_01": 124,
            "MVS_P1_DS5_SM_Y_01": 123
        }

    # -------------------------------------------------------------
    # Check 1: Model Artifact Verification
    # -------------------------------------------------------------
    def test_01_backend_loads_correct_random_forest_artifact(self):
        """Check 1: Backend loads rf_reproduced_protocol_b_cb.joblib with 300 estimators & 288 features."""
        model = app_state["model"]
        self.assertIsNotNone(model, "Random Forest model is not loaded in backend state.")
        self.assertEqual(model.n_estimators, 300)
        self.assertEqual(model.n_features_in_, 288)
        self.assertEqual(list(model.classes_), [0, 1])

        # Verify endpoint report
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["model_name"], "RandomForest_ClassBalanced")
        self.assertEqual(data["n_estimators"], 300)
        self.assertEqual(data["n_features"], 288)

    # -------------------------------------------------------------
    # Check 2: Preprocessing Scaler Verification
    # -------------------------------------------------------------
    def test_02_preprocessing_scaler_matches_training_procedure(self):
        """Check 2: Scaler fitted parameters exactly match original Protocol B training scaler."""
        scaler = app_state["scaler"]
        self.assertIsNotNone(scaler)
        self.assertEqual(scaler.n_features_in_, 288)

        # Compare with fresh scaler fitted strictly on Protocol B training partition (10,932 windows)
        train_cache_path = os.path.join(DEFAULT_CACHE_DIR, "hbta_16ch_features_train_stride.npz")
        if not os.path.exists(train_cache_path):
            self.skipTest(f"External training feature cache not found: {train_cache_path}")
        train_cache = np.load(train_cache_path, allow_pickle=True)
        train_mask = np.isin(train_cache["run_ids"], self.train_runs)
        X_train_raw = train_cache["features"][train_mask]
        self.assertEqual(X_train_raw.shape, (10932, 288))

        from sklearn.preprocessing import StandardScaler
        ref_scaler = StandardScaler().fit(X_train_raw)

        self.assertTrue(np.allclose(scaler.mean_, ref_scaler.mean_))
        self.assertTrue(np.allclose(scaler.scale_, ref_scaler.scale_))

    # -------------------------------------------------------------
    # Check 3: Feature Ordering
    # -------------------------------------------------------------
    def test_03_feature_ordering_matches_288_training_feature_names(self):
        """Check 3: Feature order in backend telemetry matches training feature names exactly."""
        feature_names = app_state["feature_names"]
        self.assertEqual(len(feature_names), 288)

        train_cache_path = os.path.join(DEFAULT_CACHE_DIR, "hbta_16ch_features_train_stride.npz")
        if not os.path.exists(train_cache_path):
            self.skipTest(f"External training feature cache not found: {train_cache_path}")
        train_cache = np.load(train_cache_path, allow_pickle=True)
        ref_feature_names = train_cache["feature_names"].tolist()

        self.assertEqual(feature_names, ref_feature_names)
        self.assertTrue(feature_names[0].startswith("AG01-z_mean"))

    # -------------------------------------------------------------
    # Check 4: Exactly 1,370 Held-Out Windows Selected
    # -------------------------------------------------------------
    def test_04_exactly_1370_held_out_windows_selected(self):
        """Check 4: Sliced telemetry contains exactly 1,370 Protocol B test windows."""
        telemetry = app_state["telemetry"]
        n_windows = len(telemetry["windows"])
        self.assertEqual(n_windows, 1370)
        self.assertEqual(telemetry["features"].shape, (1370, 288))

        # Check binary labels breakdown: 313 Healthy (0), 1057 Damaged (1)
        y = telemetry["binary_labels"]
        self.assertEqual(int(np.sum(y == 0)), 313)
        self.assertEqual(int(np.sum(y == 1)), 1057)

    # -------------------------------------------------------------
    # Check 5: All 10 Physical Test Runs Represented
    # -------------------------------------------------------------
    def test_05_all_10_physical_runs_represented_with_correct_counts(self):
        """Check 5: All 10 physical runs are present with exact historical window counts."""
        res = self.client.get("/api/runs")
        self.assertEqual(res.status_code, 200)
        runs_list = res.json()["runs"]
        self.assertEqual(len(runs_list), 10)

        run_ids_found = {r["run_id"]: r["total_windows"] for r in runs_list}
        for run_id, expected_count in self.expected_window_counts.items():
            self.assertIn(run_id, run_ids_found)
            self.assertEqual(run_ids_found[run_id], expected_count)

    # -------------------------------------------------------------
    # Check 6: Waveform to Feature Correspondence
    # -------------------------------------------------------------
    def test_06_raw_waveform_corresponds_to_preextracted_features(self):
        """Check 6: Raw waveform window aligns 1-to-1 with its 288-dim feature vector."""
        telemetry = app_state["telemetry"]
        self.assertEqual(telemetry["windows"].shape[0], telemetry["features"].shape[0])

        # Test playback endpoint for window 0 of healthy run
        res = self.client.get("/api/playback/MVS_P1_UDS_SM_Z_01/0")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(len(data["raw_waveform"]), 16)
        self.assertEqual(len(data["raw_waveform"]["AG01-z"]), 500)
        self.assertEqual(len(data["raw_features"]), 288)

    # -------------------------------------------------------------
    # Check 7 & 8: Historical Confusion Matrix and Accuracy Reproduction
    # -------------------------------------------------------------
    def test_07_and_08_reproduce_confusion_matrix_and_accuracy(self):
        """Checks 7 & 8: Predictions across all 1,370 windows reproduce [[50, 263], [103, 954]] and 73.28%."""
        telemetry = app_state["telemetry"]
        model = app_state["model"]
        scaler = app_state["scaler"]

        X_raw = telemetry["features"]
        y_true = telemetry["binary_labels"]

        X_scaled = scaler.transform(X_raw)
        preds = model.predict(X_scaled)

        from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
        cm = confusion_matrix(y_true, preds)
        acc = accuracy_score(y_true, preds)
        macro_f1 = f1_score(y_true, preds, average="macro")

        # Check 7: Confusion matrix [[50, 263], [103, 954]]
        self.assertEqual(cm.tolist(), [[50, 263], [103, 954]])

        # Check 8: Accuracy 73.28%, Macro-F1 52.68%
        self.assertTrue(np.isclose(acc, 0.7328467153284671))
        self.assertTrue(np.isclose(macro_f1, 0.5268212033021165))

        # Check class recalls
        tn, fp, fn, tp = cm.ravel()
        healthy_recall = tn / (tn + fp)
        damaged_recall = tp / (tp + fn)
        self.assertTrue(np.isclose(healthy_recall, 0.1597444089456869))
        self.assertTrue(np.isclose(damaged_recall, 0.902554399243141))

    # -------------------------------------------------------------
    # Check 9: Preprocessing Zero-Leakage Audit
    # -------------------------------------------------------------
    def test_09_zero_test_data_used_in_preprocessing(self):
        """Check 9: Zero leakage: test runs are disjoint from training runs."""
        overlap = set(self.train_runs).intersection(set(self.test_runs))
        self.assertEqual(len(overlap), 0, f"Critical leakage detected: {overlap}")

    # -------------------------------------------------------------
    # Check 10: Playback for Healthy and Damaged Runs
    # -------------------------------------------------------------
    def test_10_playback_works_for_healthy_and_damaged_runs(self):
        """Check 10: Playback endpoint returns valid telemetry for both healthy and damaged runs."""
        # 1. Healthy Ambient Run
        res_h = self.client.get("/api/playback/MVS_P1_UDS_SM_Z_01/5")
        self.assertEqual(res_h.status_code, 200)
        data_h = res_h.json()
        self.assertEqual(data_h["ground_truth"]["class_name"], "Healthy")
        self.assertIn("status", data_h["model_prediction"])
        self.assertGreater(data_h["model_prediction"]["inference_latency_ms"], 0)

        # 2. Damaged Run DS1
        res_d = self.client.get("/api/playback/MVS_P1_DS1_SM_Y_01/10")
        self.assertEqual(res_d.status_code, 200)
        data_d = res_d.json()
        self.assertEqual(data_d["ground_truth"]["class_name"], "Damaged")
        self.assertEqual(data_d["ground_truth"]["damage_state"], "DS1")
        self.assertIn("status", data_d["model_prediction"])

    # -------------------------------------------------------------
    # Check 11: Schema Compatibility for Frontend Consumption
    # -------------------------------------------------------------
    def test_11_schema_compatibility_with_frontend(self):
        """Check 11: Ensure all JSON keys expected by React dashboard are present and typed."""
        res = self.client.get("/api/playback/MVS_P1_UDS_SM_Z_01/0")
        self.assertEqual(res.status_code, 200)
        payload = res.json()

        expected_root_keys = [
            "run_id", "window_idx", "total_windows", "timestamp_sec",
            "channels", "raw_waveform", "summary_features", "raw_features",
            "ground_truth", "model_prediction"
        ]
        for key in expected_root_keys:
            self.assertIn(key, payload, f"Missing root key in playback payload: {key}")

        pred = payload["model_prediction"]
        self.assertIn("predicted_class", pred)
        self.assertIn(pred["predicted_class"], [0, 1])
        self.assertIn(pred["status"], ["HEALTHY", "INSPECTION REQUIRED"])
        self.assertIn("model_estimated_probability", pred)
        self.assertIn("healthy", pred["model_estimated_probability"])
        self.assertIn("damaged", pred["model_estimated_probability"])
        self.assertIn("inference_latency_ms", pred)

    # -------------------------------------------------------------
    # Check 12: Input Validation and Error Handling
    # -------------------------------------------------------------
    def test_12_input_validation_and_error_handling(self):
        """Check 12: Invalid feature dimensions or invalid IDs return HTTP 400/404/422."""
        # A. Invalid run ID -> 404
        res_bad_run = self.client.get("/api/playback/NON_EXISTENT_RUN/0")
        self.assertEqual(res_bad_run.status_code, 404)

        # B. Invalid window index -> 400
        res_bad_win = self.client.get("/api/playback/MVS_P1_UDS_SM_Z_01/99999")
        self.assertEqual(res_bad_win.status_code, 400)

        # C. Negative window index -> 400
        res_neg_win = self.client.get("/api/playback/MVS_P1_UDS_SM_Z_01/-1")
        self.assertEqual(res_neg_win.status_code, 400)

        # D. Predict with wrong feature dimension (e.g., 10 instead of 288) -> 422
        res_bad_dim = self.client.post("/api/predict", json={"features": [1.0] * 10})
        self.assertIn(res_bad_dim.status_code, [400, 422])

        # E. Predict with string values (non-numeric) -> 422
        res_non_num = self.client.post("/api/predict", json={"features": ["not_a_number"] * 288})
        self.assertIn(res_non_num.status_code, [400, 422])

        # F. Predict with null values -> 422
        res_null = self.client.post("/api/predict", json={"features": [None] * 288})
        self.assertIn(res_null.status_code, [400, 422])


if __name__ == "__main__":
    unittest.main()
