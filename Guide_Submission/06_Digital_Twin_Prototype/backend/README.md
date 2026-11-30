# Digital Twin Backend Microservice (FastAPI)

**Framework:** FastAPI 0.110+ / Python 3.10+  
**Server:** Uvicorn ASGI  
**Port:** 8000  

---

## 1. Responsibilities

The backend service performs the following functions:
1. Loads the primary research classifier `results/phase2_rf_baseline/models/rf_reproduced_protocol_b_cb.joblib` (Random Forest ClassBalanced, 300 estimators).
2. Loads the verified `StandardScaler` (`scaler_protocol_b.joblib`) fitted strictly on the 40 Protocol B training runs ($10,932 \times 288$ matrix).
3. Ingests and indexes the 1,370 held-out Protocol B test windows (`protocol_b_test_telemetry.npz`).
4. Serves REST API endpoints for simulated telemetry playback, real-time feature prediction, run listing, and historical benchmark metrics.

---

## 2. API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Backend and model operational status |
| `GET` | `/api/runs` | Metadata for all 10 held-out Protocol B test runs |
| `GET` | `/api/runs/{run_id}/windows` | Total window count and indices for a specific physical run |
| `GET` | `/api/playback/{run_id}/{window_idx}` | Ingests 5.0s window: returns 16-channel waveforms, features, prediction, and ground truth |
| `POST` | `/api/predict` | Accepts 288-dimensional raw feature vector; standardizes and classifies |
| `GET` | `/api/metrics` | Serves static verified Protocol B baseline benchmark metrics |

---

## 3. Execution

```bash
# Install dependencies
pip install -r requirements.txt

# Start backend server
python main.py
# Or with uvicorn:
uvicorn main:app --host 127.0.0.1 --port 8000
```

