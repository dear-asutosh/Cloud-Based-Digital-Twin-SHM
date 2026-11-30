# Execution Instructions

## 1. Python Environment Setup (ML Pipeline & Tests)

Requires **Python 3.10+**.

```bash
cd 04_Implementation
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Note on Raw Dataset & Feature Caches:** The raw 2.34 GB HDF5 file (`data_100Hz.h5`) and the 1.24 GB precomputed feature caches (`hbta_16ch_features_train_stride.npz`, `hbta_16ch_features_test_stride.npz`) are excluded from this repository due to GitHub file-size limits. Re-running full training (`src/train_comparative.py`, `src/run_phase2_rf_baseline.py`, `src/models/validate_svm.py`, `src/models/validate_xgboost.py`) requires placing them in `Guide_Submission/data/` (`data/data_100Hz.h5`, `data/processed/*.npz`) or setting `HBTA_DATA_PATH` and `HBTA_CACHE_DIR`. New outputs are written to `04_Implementation/outputs/` so frozen `05_Experimental_Results/` artifacts are never overwritten.
>
> **No-Retraining Evaluation:** All pre-computed experimental metrics, figures, and the self-contained Digital Twin prototype (using the saved Random Forest model, `StandardScaler`, and 1,370-window held-out test telemetry) are included and ready to run without `data_100Hz.h5`.

---

## 2. Running the Digital Twin Prototype (Recommended)

See [`06_Digital_Twin_Prototype/README.md`](../06_Digital_Twin_Prototype/README.md) for full instructions. In summary:

### Terminal 1 — FastAPI Backend
```bash
cd 06_Digital_Twin_Prototype/backend
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```
* Swagger API Docs: `http://127.0.0.1:8000/docs`

### Terminal 2 — React Frontend Dashboard
```bash
cd 06_Digital_Twin_Prototype/frontend
npm install
npm run dev
```
* Dashboard URL: `http://127.0.0.1:5173`

---

## 3. Running Unit Tests

From `04_Implementation/source/`:
```bash
python -m unittest discover -s tests -v
```

*(Tests that require the excluded 1.24 GB `.npz` feature caches or `04_Implementation/outputs/` trained models automatically skip when those external artifacts are not present.)*

