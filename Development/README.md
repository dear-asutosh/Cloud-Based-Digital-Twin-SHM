# Phase 5: Cloud-Based Digital Twin Prototype for Structural Health Monitoring

**Project:** Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest  
**Academic Degree:** Master of Computer Applications (MCA 3rd Semester)  
**Candidate:** Asutosh Sahoo (Regd. No. 25240005)  
**Supervisor:** Dr. Subasish Mohapatra  

---

## 1. Executive Summary

This directory contains the operational, interactive cloud-based digital twin software prototype developed for the dissertation. The system provides an explainable, data-driven software representation of the Hell Bridge Test Arena (HBTA) benchmark structure.

It comprises:
1. **FastAPI Microservice Backend (`Development/backend/`):**
   - Serves the locked Random Forest model artifact (`results/phase2_rf_baseline/models/rf_reproduced_protocol_b_cb.joblib`).
   - Uses the verified `StandardScaler` fitted strictly on the 40 Protocol B training runs (10,932 windows).
   - Serves simulated telemetry playback across all 10 Protocol B held-out physical test runs (1,370 windows).
   - High-throughput, sub-2ms inference latency.
2. **React Monitoring Dashboard (`Development/dashboard/`):**
   - Modern single-page application built with Vite, React, and Tailwind CSS.
   - Interactive physical run selector for all 10 Protocol B test runs (ambient quiet, operational train crossings, DS1–DS8).
   - Telemetry playback engine with Play, Pause, Step, Scrubber, and variable speed (0.5x to 5.0x).
   - Real-time 16-channel vibration waveform visualizer (HTML5 Canvas).
   - Live Random Forest health verdict (`HEALTHY` vs `INSPECTION REQUIRED`) with confidence scores.
   - Visual research ground-truth audit distinguishing window-level operational false alarms from true anomalies.
   - Cumulative majority-voting run diagnosis.

---

## 2. Quick Start Instructions

### Prerequisites
- Python 3.10+ (with `fastapi`, `uvicorn`, `numpy`, `scikit-learn`, `joblib`, `pydantic`).
- Node.js 18+ and `npm`.

### Step 1: Start the FastAPI Backend Microservice
```bash
# Terminal 1: Backend
cd Development/backend
python main.py
# Or using uvicorn directly:
uvicorn main:app --host 127.0.0.1 --port 8000
```
- API Base URL: `http://127.0.0.1:8000`
- Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`

### Step 2: Start the React Frontend Dashboard
```bash
# Terminal 2: Dashboard
cd Development/dashboard
npm run dev
```
- Dashboard URL: `http://127.0.0.1:5173`

---

## 3. Directory Layout

```
Development/
├── README.md                      # Prototype master guide
├── backend/                       # FastAPI microservice
│   ├── main.py                    # Application entrypoint & REST endpoints
│   ├── requirements.txt           # Backend Python dependencies
│   ├── scaler_protocol_b.joblib   # Verified training StandardScaler
│   ├── protocol_b_test_telemetry.npz # Sliced 1,370 Protocol B test windows
│   └── README.md                  # Backend technical documentation
└── dashboard/                     # React Single-Page Application
    ├── package.json               # NPM configuration & dependencies
    ├── vite.config.js             # Vite development & proxy configuration
    ├── tailwind.config.js         # Tailwind CSS styling design system
    ├── index.html                 # HTML shell
    ├── src/
    │   ├── main.jsx               # React DOM bootstrap
    │   ├── App.jsx                # Core dashboard layout & state management
    │   ├── index.css              # Custom styling & font declarations
    │   └── components/
    │       ├── Header.jsx         # System status & quick metrics
    │       ├── RunSelector.jsx    # 10 Protocol B physical run selector
    │       ├── PlaybackControls.jsx # Telemetry player controls & speed slider
    │       ├── WaveformChart.jsx  # HTML5 Canvas 16-ch vibration trace
    │       ├── PredictionPanel.jsx# Live RF verdict, probabilities & ground-truth audit
    │       ├── CumulativeStats.jsx# Streaming run diagnosis & majority-voting
    │       └── BenchmarkModal.jsx # Verified historical research metrics dialog
    └── README.md                  # Dashboard technical documentation
```

---

## 4. Verification & Testing

To execute the automated end-to-end verification test suite:

```bash
python tests/test_phase5_prototype.py
```

All 12 mandatory quality gates are verified automatically:
1. Random Forest artifact integrity (300 estimators, 288 features).
2. StandardScaler parameter equivalence ($10,932 \times 288$ training partition).
3. 288 feature order invariance.
4. Selection of exactly 1,370 Protocol B held-out windows.
5. Exact window counts across all 10 physical runs.
6. 1:1 waveform to feature correspondence.
7. Exact confusion matrix reproduction: `[[50, 263], [103, 954]]`.
8. Window accuracy reproduction: `73.28%` (Macro-F1: `52.68%`).
9. Preprocessing zero-leakage audit.
10. Playback verified for healthy and damaged runs.
11. Frontend API schema compatibility.
12. Robust HTTP 400/404/422 input validation.

