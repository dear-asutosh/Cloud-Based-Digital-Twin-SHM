"""
FastAPI Backend for Cloud-Based Digital Twin Prototype (HBTA SHM)
================================================================
Academic Project: Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest
Author: Asutosh Sahoo (MCA Dissertation)

Core Functions:
1. Serves pre-trained Random Forest model (ClassBalanced, 300 trees, 288 features).
2. Uses verified StandardScaler fitted on Protocol B training partition (10,932 windows).
3. Provides recorded-window simulated telemetry playback from Protocol B held-out test data (1,370 windows).
4. Exposes REST API endpoints for health, runs, window telemetry, single-sample prediction, and metrics.
"""

import os
import sys
import time
import math
import joblib
import numpy as np
from contextlib import asynccontextmanager
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

# Paths
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BACKEND_DIR, "..", ".."))

MODEL_PATH = os.path.join(
    PROJECT_ROOT, "results", "phase2_rf_baseline", "models", "rf_reproduced_protocol_b_cb.joblib"
)
SCALER_PATH = os.path.join(BACKEND_DIR, "scaler_protocol_b.joblib")
TELEMETRY_PATH = os.path.join(BACKEND_DIR, "protocol_b_test_telemetry.npz")

# Sensor channels in deterministic order (16 channels)
CHANNEL_NAMES = [
    "AG01-y", "AG01-z", "AG03-z", "AG04-z",
    "AG05-y", "AG05-z", "AG06-z", "AG07-y",
    "AG07-z", "AG11-z", "AG12-z", "AG13-z",
    "AG14-y", "AG14-z", "AG15-z", "AG17-z"
]

# Global application state
app_state: Dict[str, Any] = {
    "model": None,
    "scaler": None,
    "telemetry": None,
    "runs_metadata": {},
    "run_index_map": {},
    "feature_names": [],
    "model_loaded": False
}


def load_artifacts():
    """Loads and verifies model, scaler, and telemetry dataset on startup."""
    print("=" * 65)
    print("FASTAPI BACKEND: LOADING RESEARCH ARTIFACTS...")
    print("=" * 65)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Missing Random Forest model artifact: {MODEL_PATH}")
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(f"Missing StandardScaler artifact: {SCALER_PATH}")
    if not os.path.exists(TELEMETRY_PATH):
        raise FileNotFoundError(f"Missing telemetry dataset artifact: {TELEMETRY_PATH}")

    # 1. Load Random Forest
    rf_model = joblib.load(MODEL_PATH)
    app_state["model"] = rf_model
    print(f"Loaded Random Forest model from: {MODEL_PATH}")
    print(f"  Estimators: {rf_model.n_estimators}, Features: {rf_model.n_features_in_}, Classes: {rf_model.classes_}")

    # 2. Load Preprocessing StandardScaler
    scaler = joblib.load(SCALER_PATH)
    app_state["scaler"] = scaler
    print(f"Loaded StandardScaler from: {SCALER_PATH}")
    print(f"  Fitted on {scaler.n_features_in_} features (Training partition)")

    # 3. Load Telemetry Data Slice (1,370 windows)
    telemetry = np.load(TELEMETRY_PATH, allow_pickle=True)
    app_state["telemetry"] = telemetry
    app_state["feature_names"] = telemetry["feature_names"].tolist()

    n_windows = len(telemetry["windows"])
    assert n_windows == 1370, f"Expected 1,370 windows, found {n_windows}"
    assert telemetry["features"].shape == (1370, 288), f"Unexpected features shape {telemetry['features'].shape}"
    assert telemetry["windows"].shape == (1370, 16, 500), f"Unexpected windows shape {telemetry['windows'].shape}"

    # Build run mapping and metadata index
    unique_runs = np.unique(telemetry["run_ids"]).tolist()
    app_state["run_index_map"] = {}
    app_state["runs_metadata"] = {}

    for run_id in unique_runs:
        mask = (telemetry["run_ids"] == run_id)
        indices = np.where(mask)[0].tolist()
        app_state["run_index_map"][run_id] = indices

        sample_idx = indices[0]
        ds = str(telemetry["damage_states"][sample_idx])
        y_true = int(telemetry["binary_labels"][sample_idx])
        tp = str(telemetry["train_passing"][sample_idx])
        pos = str(telemetry["mvs_positions"][sample_idx])
        mode = str(telemetry["mvs_modes"][sample_idx])

        # Meaningful category tag
        if y_true == 0:
            category = "Healthy Dynamic (Train Passing)" if tp == "Yes" else "Healthy Ambient/Quiet Baseline"
        else:
            category = f"Damage State {ds} ({'Train Operational' if tp == 'Yes' else 'Standard excitation'})"

        app_state["runs_metadata"][run_id] = {
            "run_id": run_id,
            "damage_state": ds,
            "ground_truth_label": y_true,
            "ground_truth_class": "Healthy" if y_true == 0 else "Damaged",
            "train_passing": tp,
            "mvs_position": pos,
            "mvs_mode": mode,
            "total_windows": len(indices),
            "duration_sec": len(indices) * 5.0,
            "category": category
        }

    app_state["model_loaded"] = True
    print(f"Loaded Protocol B telemetry: {n_windows} windows across {len(unique_runs)} physical runs.")
    print("Startup artifact verification: COMPLETE & OPERATIONAL.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown."""
    load_artifacts()
    yield
    print("FASTAPI BACKEND: SHUTTING DOWN...")


# FastAPI Application instance
app = FastAPI(
    title="Cloud-Based Digital Twin SHM Prototype API",
    description="Backend microservice serving Random Forest model and recorded HBTA telemetry for SHM digital twinning.",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for frontend applications (Vite default :5173, etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic Schemas
class PredictRequest(BaseModel):
    features: List[float] = Field(..., description="288-dimensional raw statistical and spectral feature vector.")
    run_id: Optional[str] = Field(None, description="Optional run identifier for tracking context.")
    window_idx: Optional[int] = Field(None, description="Optional window sequence index.")

    @field_validator("features")
    @classmethod
    def validate_features(cls, v: List[float]) -> List[float]:
        if len(v) != 288:
            raise ValueError(f"Feature vector must contain exactly 288 dimensions (received {len(v)}).")
        for idx, val in enumerate(v):
            if val is None or math.isnan(val) or math.isinf(val):
                raise ValueError(f"Feature vector contains invalid non-finite value at index {idx}: {val}")
        return v


# -------------------------------------------------------------
# REST API Endpoints
# -------------------------------------------------------------

@app.get("/api/health", summary="Backend Service Health Check")
def get_health() -> Dict[str, Any]:
    """Returns runtime health status, model parameters, and partition information."""
    if not app_state["model_loaded"]:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")

    return {
        "status": "healthy",
        "service": "Cloud-Based Digital Twin SHM Backend",
        "model_name": "RandomForest_ClassBalanced",
        "n_estimators": app_state["model"].n_estimators,
        "n_features": app_state["model"].n_features_in_,
        "classes": [int(c) for c in app_state["model"].classes_],
        "preprocessing": "StandardScaler (fitted strictly on Protocol B 40 training runs)",
        "protocol": "Protocol B Locked Partition (10 Held-out Test Runs)",
        "test_windows_loaded": len(app_state["telemetry"]["windows"]),
        "channels": CHANNEL_NAMES,
        "timestamp_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    }


@app.get("/api/runs", summary="List Available Protocol B Test Runs")
def list_runs() -> Dict[str, Any]:
    """Returns summary metadata for all 10 held-out physical test runs."""
    if not app_state["model_loaded"]:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")

    runs_list = list(app_state["runs_metadata"].values())
    # Sort with healthy first, then DS1..DS8
    runs_list.sort(key=lambda x: (x["ground_truth_label"], x["damage_state"], x["run_id"]))

    return {
        "total_runs": len(runs_list),
        "protocol": "Protocol B Held-Out Evaluation",
        "runs": runs_list
    }


@app.get("/api/runs/{run_id}/windows", summary="Get Metadata for All Windows of a Run")
def get_run_windows(run_id: str) -> Dict[str, Any]:
    """Returns window indices and overall summary for a given physical test run."""
    if run_id not in app_state["runs_metadata"]:
        raise HTTPException(status_code=404, detail=f"Run ID '{run_id}' not found in Protocol B test set.")

    meta = app_state["runs_metadata"][run_id]
    indices = app_state["run_index_map"][run_id]

    return {
        "run_id": run_id,
        "metadata": meta,
        "total_windows": len(indices),
        "window_indices": list(range(len(indices))),
        "window_duration_sec": 5.0,
        "sampling_rate_hz": 100.0
    }


@app.get("/api/playback/{run_id}/{window_idx}", summary="Recorded Telemetry Playback for a Specific Window")
def get_playback_window(run_id: str, window_idx: int) -> Dict[str, Any]:
    """
    Returns recorded vibration waveforms and pre-extracted features for a single window,
    alongside the model inference prediction and ground-truth label.
    """
    if run_id not in app_state["runs_metadata"]:
        raise HTTPException(status_code=404, detail=f"Run ID '{run_id}' not found.")

    indices = app_state["run_index_map"][run_id]
    if window_idx < 0 or window_idx >= len(indices):
        raise HTTPException(
            status_code=400,
            detail=f"Window index {window_idx} out of range [0, {len(indices) - 1}] for run '{run_id}'."
        )

    global_idx = indices[window_idx]
    telemetry = app_state["telemetry"]
    rf_model = app_state["model"]
    scaler = app_state["scaler"]

    # 1. Retrieve pre-extracted raw feature vector (288 dimensions)
    feat_raw = telemetry["features"][global_idx]
    y_true = int(telemetry["binary_labels"][global_idx])
    damage_state = str(telemetry["damage_states"][global_idx])
    train_passing = str(telemetry["train_passing"][global_idx])

    # 2. Retrieve 16-channel raw vibration waveform: shape (16, 500)
    wave_matrix = telemetry["windows"][global_idx]  # float64
    waveform_dict = {}
    for ch_idx, ch_name in enumerate(CHANNEL_NAMES):
        # Round slightly to 4 decimals for clean and compact JSON payload
        waveform_dict[ch_name] = [round(float(v), 5) for v in wave_matrix[ch_idx]]

    # 3. Model Inference Execution with Latency Timing
    t0 = time.perf_counter()
    feat_scaled = scaler.transform(feat_raw.reshape(1, -1))
    pred_class = int(rf_model.predict(feat_scaled)[0])
    probs = rf_model.predict_proba(feat_scaled)[0]
    dt_ms = (time.perf_counter() - t0) * 1000.0

    prob_healthy = float(probs[0])
    prob_damaged = float(probs[1])

    # Human-readable status tag (disclaimer: model prediction, not safety certification)
    status_label = "HEALTHY" if pred_class == 0 else "INSPECTION REQUIRED"
    is_correct = bool(pred_class == y_true)

    # 4. Extract summary features for convenient dashboard cards (RMS, Kurtosis, Peak)
    # Channel AG01-z is index 1, AG05-z is index 5
    summary_features = {
        "AG01_z_rms": round(float(feat_raw[2]), 4),
        "AG01_z_kurtosis": round(float(feat_raw[5]), 3),
        "AG05_z_rms": round(float(feat_raw[5 * 18 + 2]), 4),
        "AG05_z_kurtosis": round(float(feat_raw[5 * 18 + 5]), 3),
    }

    return {
        "run_id": run_id,
        "window_idx": window_idx,
        "total_windows": len(indices),
        "global_dataset_idx": global_idx,
        "timestamp_sec": round(window_idx * 5.0, 1),
        "window_duration_sec": 5.0,
        "sampling_rate_hz": 100.0,
        "channels": CHANNEL_NAMES,
        "raw_waveform": waveform_dict,
        "summary_features": summary_features,
        "raw_features": [round(float(x), 6) for x in feat_raw],
        "ground_truth": {
            "binary_label": y_true,
            "class_name": "Healthy" if y_true == 0 else "Damaged",
            "damage_state": damage_state,
            "train_passing": train_passing
        },
        "model_prediction": {
            "predicted_class": pred_class,
            "status": status_label,
            "model_estimated_probability": {
                "healthy": round(prob_healthy, 4),
                "damaged": round(prob_damaged, 4)
            },
            "confidence": round(max(prob_healthy, prob_damaged), 4),
            "inference_latency_ms": round(dt_ms, 3),
            "is_correct": is_correct
        }
    }


@app.post("/api/predict", summary="Predict Structural Health from 288-Feature Input")
def predict_features(request: PredictRequest) -> Dict[str, Any]:
    """
    Standardizes incoming 288-dimensional feature vector and produces
    damage classification with model-estimated probabilities and latency.
    """
    if not app_state["model_loaded"]:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")

    rf_model = app_state["model"]
    scaler = app_state["scaler"]

    x_raw = np.array(request.features, dtype=np.float64).reshape(1, -1)

    t0 = time.perf_counter()
    x_scaled = scaler.transform(x_raw)
    pred_class = int(rf_model.predict(x_scaled)[0])
    probs = rf_model.predict_proba(x_scaled)[0]
    dt_ms = (time.perf_counter() - t0) * 1000.0

    prob_healthy = float(probs[0])
    prob_damaged = float(probs[1])
    status_label = "HEALTHY" if pred_class == 0 else "INSPECTION REQUIRED"

    return {
        "predicted_class": pred_class,
        "status": status_label,
        "model_estimated_probability": {
            "healthy": round(prob_healthy, 4),
            "damaged": round(prob_damaged, 4)
        },
        "confidence": round(max(prob_healthy, prob_damaged), 4),
        "inference_latency_ms": round(dt_ms, 3),
        "run_id": request.run_id,
        "window_idx": request.window_idx,
        "disclaimer": "Model-derived operational indicator for research prototyping; not a definitive structural safety assessment."
    }


@app.get("/api/metrics", summary="Get Historical Protocol B Benchmark Metrics")
def get_metrics() -> Dict[str, Any]:
    """Returns verified historical Protocol B baseline and comparative benchmark results."""
    return {
        "protocol": "Protocol B (Locked 40-Run Train / 10-Run Test Partition)",
        "primary_model": "Random Forest (ClassBalanced)",
        "window_level_metrics": {
            "accuracy": 0.7328467153284671,
            "accuracy_pct": 73.28,
            "macro_f1": 0.5268212033021165,
            "macro_f1_pct": 52.68,
            "healthy_recall": 0.1597444089456869,
            "healthy_recall_pct": 15.97,
            "damaged_recall": 0.902554399243141,
            "damaged_recall_pct": 90.26,
            "false_positive_rate": 0.8402555910543131,
            "false_negative_rate": 0.09744560075685904,
            "confusion_matrix": {
                "TN": 50,
                "FP": 263,
                "FN": 103,
                "TP": 954,
                "matrix": [[50, 263], [103, 954]]
            },
            "total_test_windows": 1370,
            "healthy_support": 313,
            "damaged_support": 1057
        },
        "run_level_metrics": {
            "accuracy": 0.70,
            "accuracy_pct": 70.0,
            "correct_runs": 7,
            "total_runs": 10,
            "majority_vote_rule": "argmax(sum(window_predictions))"
        },
        "computational_benchmarks": {
            "single_sample_inference_latency_ms": 1.48,
            "feature_dimension": 288,
            "model_size_mb": 38.7
        }
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)

