# Cloud-Based Digital Twin Prototype (HBTA SHM)

A two-tier decoupled web application demonstrating real-time recorded-window telemetry playback and Random Forest structural damage inference across the 10 held-out Protocol B physical test runs (1,370 windows).

---

## 1. Architecture & Components

* **Backend (`backend/`):**
  * `main.py`: FastAPI REST microservice exposing `/api/health`, `/api/runs`, `/api/playback/{run_id}/{window_idx}`, `/api/predict`, and `/api/metrics`.
  * `models/rf_reproduced_protocol_b_cb.joblib`: Locked Class-Balanced Random Forest model (300 trees, 288 features).
  * `scaler_protocol_b.joblib`: `StandardScaler` fitted strictly on the 40 training runs (10,932 windows).
  * `protocol_b_test_telemetry.npz`: Sliced 1,370 held-out test windows (16 raw channels + 288 features).
* **Frontend (`frontend/`):**
  * Vite + React 18 + Tailwind CSS single-page dashboard (`src/App.jsx` and `src/components/`).
  * Features an interactive 10-run selector, playback controls (Play/Pause/Step/0.5x–5.0x speed), HTML5 Canvas 16-channel waveform plotter, live Random Forest verdict panel, cumulative majority-voting run diagnosis, and benchmark comparison modal.

---

## 2. Running the Prototype

### Step 1: Start the FastAPI Backend
```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```
* API Base URL: `http://127.0.0.1:8000`
* Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`

### Step 2: Start the React Frontend Dashboard
```bash
cd frontend
npm install
npm run dev
```
* Dashboard URL: `http://127.0.0.1:5173`

---

## 3. Prototype Scope Boundary & Latency Notes

* **Telemetry Replay vs. Live IoT:** The prototype streams pre-recorded, held-out Protocol B test windows rather than live field sensor hardware.
* **Latency Scope & Benchmark Reconciliation:**
  * **Live Per-Request Timing (`/api/playback`, `/api/predict`):** Dynamically times `scaler.transform` + `rf_model.predict` + `rf_model.predict_proba` in memory (`inference_latency_ms`), excluding raw 16-channel signal buffering, 288-feature extraction, HTTP network transit, and browser rendering.
  * **Static `/api/metrics` Figure (`1.48 ms`) vs. Harmonized Benchmark (`35.47 ms`):** `main.py` (`/api/metrics`) reports `1.48 ms` (a static figure from the Phase 5 prototype benchmark, alongside `1.42 ± 0.18 ms` in `Phase5_Prototype_Implementation_Report.md`), whereas `harmonized_latency_benchmarks.json` reports `35.47 ms` median pipeline latency (`35.38 ms` model-only) across 500 single-window trials in `train_comparative.py` (where multi-threaded `n_jobs=-1` tree evaluation incurs per-call parallel dispatch overhead on single-sample inputs). Both are substantially faster than the `5,000 ms` (`5.0 s`) physical window arrival interval.

