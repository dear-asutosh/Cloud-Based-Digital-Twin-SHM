# Deliverable D: Cloud-Based Digital Twin Prototype Scope

**Project Title:** Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest  
**Student:** Asutosh Sahoo (MCA 3rd Semester, Regd. No. 25240005)  
**Project Guide:** Dr. Subasish Mohapatra  
**Date:** November 13, 2026  
**Auditor Role:** Senior Software Development Mentor & Research Auditor  

---

## 1. Context and Academic Clarification

The approved dissertation title is:  
**"Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest."**

In academic civil and software engineering, it is essential to be completely honest about what constitutes a **Digital Twin**:
- A **Full Industrial Digital Twin** implies a bidirectional, continuous multi-physics simulation (e.g., live 3D finite-element stress modeling coupled with real-time IoT sensors and physical actuators). Claiming that an MCA dissertation has implemented a complete 3D industrial Digital Twin would be scientifically indefensible.
- An **Explainable Data-Driven Digital Twin Prototype** implements the computational and visualization core: it ingests physical vibration sensor measurements, extracts structural features, performs automated machine-learning damage classification, and serves the real-time operational status to a cloud dashboard.

---

## 2. Current Repository State Audit

### What Currently Exists
1. **Data Ingestion & Signal Conditioning:** `src/preprocessing/signal_preprocessing.py` and `feature_extraction.py` can process any incoming vibration recording into standard 288-dimensional feature vectors.
2. **Offline ML Inference Engine:** `src/models/random_forest.py` trains and serializes the primary classifier (`joblib`).
3. **Static Visualization:** `src/dataset_analysis/exploratory_analysis.py` generates static PNG plots of sensor layouts, time series, and spectral densities.

### What Is Currently Only Scaffolding
- `Development/backend/` contains only `.gitkeep`.
- `Development/dashboard/` contains only `.gitkeep`.
- No active network servers, REST APIs, or frontend web pages are currently running.

### What Remains Unimplemented
- Live or batch REST API model serving.
- Interactive browser-based dashboard interface.

---

## 3. Recommended Minimum Realistic Implementation

To satisfy the title's promise of **"Cloud-Based Analysis and Visualization"** without introducing unnecessary complexity, the following lightweight 2-tier prototype is recommended:

```
[ Field Sensor Vibration Data / Test Run ]
                    │
                    ▼ (5.0s Window, 288 Features)
     +------------------------------+
     |  FastAPI / Flask Microservice|  <-- Located in Development/backend/
     |  • Loads random_forest.joblib|
     |  • Endpoints:                |
     |    - POST /predict           |
     |    - GET  /health            |
     |    - GET  /metrics           |
     +--------------+---------------+
                    │ (JSON Response: Status, Confidence, Latency)
                    ▼
     +------------------------------+
     |  Lightweight Web Dashboard   |  <-- Located in Development/dashboard/
     |  • Bridge status indicator   |
     |    (GREEN: Normal, RED: Alert)
     |  • Live sensor RMS & Kurtosis|
     |  • Model performance table   |
     +------------------------------+
```

### Component 1: Python Model Serving API (`Development/backend/app.py`)
- **Technology:** FastAPI or Flask (single lightweight script, <100 lines of code).
- **Functionality:**
  1. On startup, loads the trained `random_forest_model.joblib`.
  2. Exposes endpoint `POST /predict`:
     - Accepts JSON payload containing a 288-feature vector (or simulated incoming 5-second sensor window).
     - Calls `model.predict()` and `model.predict_proba()`.
     - Returns JSON:
       ```json
       {
         "timestamp": "2026-11-13T12:00:00Z",
         "structural_status": "HEALTHY",
         "damage_probability": 0.012,
         "confidence": 0.988,
         "inference_latency_ms": 1.42,
         "alert_triggered": false
       }
       ```
  3. Exposes endpoint `GET /metrics`:
     - Returns comparative benchmark results (Accuracy, Macro-F1, Precision, Recall, Latency for Random Forest, SVM, and XGBoost).

### Component 2: Lightweight Monitoring Dashboard (`Development/dashboard/`)
- **Technology Options:**
  - *Option A (Recommended):* Single HTML/JavaScript page (`index.html`) using Chart.js or Tailwind CSS. No complex build tools (no npm/Webpack required).
  - *Option B:* Streamlit dashboard (`app_streamlit.py`). Single Python file providing interactive widgets, sliders to simulate sensor inputs, and live health status cards.
- **Visual Features:**
  1. **Bridge Health Status Banner:** Clear visual indicator (Green = "Structural State: Normal", Red = "Alert: Structural Damage Detected!").
  2. **Sensor Telemetry Cards:** Live display of vertical RMS, Kurtosis, and Dominant Natural Frequency.
  3. **Comparative Model Table:** Live table comparing Random Forest, SVM, and XGBoost accuracy and latency.

---

## 4. What Is Explicitly Excluded (To Protect Project Scope)

1. **No 3D WebGL / Three.js Mesh Modeling:** Displaying a rotating 3D CAD bridge model is outside the scope of an MCA machine learning dissertation and adds unnecessary software maintenance overhead. A 2D structural schematic is fully sufficient.
2. **No Physical Microcontroller Wiring:** Sensor data is streamed from the benchmark dataset rather than physical breadboards.
3. **No Distributed Infrastructure:** No Kubernetes, Docker Swarm, or Apache Kafka. A single REST API is clean, robust, and easy to run locally or deploy to free cloud tiers (e.g., Render, Railway, or Streamlit Cloud).

---

## 5. Implementation Roadmap for the Prototype

- **Timing:** Implement this prototype **AFTER** the comparative machine learning benchmark (RF, SVM, XGBoost) is completed in `src/`.
- **Effort:** 1 to 2 days of software development.
- **Academic Value:** Provides an impressive, tangible visual demonstration for your project guide and examiners, proving that your machine learning model can be deployed in a real-world cloud architecture.

