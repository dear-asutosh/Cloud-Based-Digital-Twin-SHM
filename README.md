# Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest

**Degree:** Master of Computer Applications (MCA) — 3rd Semester Dissertation  
**Author:** Asutosh Sahoo (Regd. No. 25240005)  
**Project Guide:** Dr. Subasish Mohapatra  
**Institution:** Department of Computer Applications  
**Academic Reference Context:** "Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning" by Hung V. Dang, Mallik Tatipamula, and Huan X. Nguyen (*IEEE Transactions on Industrial Informatics*, 2022)  

---

## 1. Research Overview

Structural Health Monitoring (SHM) is critical for ensuring the safety, reliability, and serviceability of civil infrastructure such as railway and highway bridges. Digital Twin concepts, combined with cloud computing, enable continuous structural assessment through physical vibration measurements, feature engineering, and data-driven intelligence.

While deep learning architectures (e.g., 1D-CNNs, LSTMs) have received recent academic attention, real-world civil engineering deployments face strict constraints in computational efficiency, physical explainability, and hardware overhead. This dissertation investigates the capability of **conventional, interpretable machine learning algorithms**, centered on **Random Forest**, to perform binary structural damage detection using experimental vibration data and 288 domain-engineered statistical and spectral features.

### Research Objectives
1. **Vibration Signal Conditioning:** Preprocess multi-channel bridge acceleration signals (zero-phase 4th-order Butterworth bandpass filtering, 1.0 s transient edge trimming, and 5.0 s temporal window segmentation).
2. **Domain Feature Engineering:** Extract 18 statistical time-domain moments and frequency-domain spectral features across 16 triaxial accelerometer channels (288 features per window).
3. **Primary Model Investigation (Random Forest):** Rigorously evaluate the primary model under two distinct weighting strategies:
   - `RandomForest_ClassBalanced`: Standard inverse class frequency weighting.
   - `RandomForest_RunBalanced`: Run-and-class sample weighting to neutralize physical test run duration disparities.
4. **Comparative Machine Learning Study:** Benchmark the primary Random Forest model against two selected traditional classifiers under identical conditions:
   - **Support Vector Machine (SVM):** Maximum-margin separator with Radial Basis Function (RBF) kernel and strict out-of-sample standardization.
   - **XGBoost Classifier:** Gradient boosted decision tree ensemble with group-isolated early stopping.
5. **Operational Confounder & False-Alarm Audit:** Analyze false-positive vulnerabilities on healthy structures under quiet ambient conditions versus heavy operational train crossings.
6. **Feature Importance & Structural Physics:** Analyze Random Forest Gini feature importances across sensor channels and spectral feature categories to interpret damage mechanics.
7. **Computational Efficiency & Cloud Digital Twin Feasibility:** Benchmark training time, deserialization speed, single-window latency, and batch inference throughput to verify suitability for a lightweight cloud digital twin.

---

## 2. Experimental Benchmark Dataset

- **Test Structure:** Hell Bridge Test Arena (HBTA), Norway — a full-scale 35-meter steel railway truss bridge.
- **Data Source:** `Dataset/data_100Hz.h5` (2.34 GB experimental vibration benchmark).
- **Physical Runs:** 50 full-scale test runs under ambient and operational excitation:
  - **10 Undamaged / Healthy Runs (UDS):** Ambient quiet periods and live train-crossing events.
  - **40 Damaged Runs (DS1 to DS8):** 8 progressively severe artificial damage states (mass additions, bolt removals, and beam cuts).
- **Sensor Setup:** 16 accelerometer channels (12 vertical $z$-axis, 4 transverse $y$-axis).
- **Locked Evaluation Protocol (Protocol B):**
  - **Training Partition (40 Runs):** 8 healthy runs, 32 damaged runs ($10,932$ windows at 50% overlap).
  - **Independent Test Partition (10 Held-Out Runs):** 2 healthy runs, 8 damaged runs ($1,370$ non-overlapping windows).
  - **Zero Leakage:** Complete run-level isolation ($\text{Train Runs} \cap \text{Test Runs} = \emptyset$). No test-set hyperparameter tuning.

---

## 3. Final Model Scope & Exclusions

Following a formal research-scope review, the experimental scope has been finalized around three traditional Machine Learning algorithms:

| Algorithm | Category | Role in Research | Implementation Details |
| :--- | :--- | :--- | :--- |
| **Random Forest (RF)** | Ensemble (Bagging) | **Primary Research Model** | 300 Trees, `max_features='sqrt'`, Gini impurity. Evaluated with both Class-Balanced and Run-Balanced weighting. Verified in Phase 2. |
| **Support Vector Machine (SVM)** | Maximum-Margin Separator | Comparative Model 1 | RBF kernel ($C=1.0$, $\gamma=\text{'scale'}$), `StandardScaler` fitted strictly on training partition. |
| **XGBoost (XGB)** | Ensemble (Boosting) | Comparative Model 2 | Gradient boosted decision trees, group-isolated validation early stopping. |

### Explicitly Excluded Models
- **1D Convolutional Neural Network (1D-CNN):** Excluded from the research scope and repository. The focus is strictly on conventional, interpretable machine learning models centered on Random Forest.
- **K-Nearest Neighbors (KNN):** Excluded due to prohibitive $O(N \cdot D)$ inference latency ($>10,900$ reference vectors) that violates real-time cloud digital twin streaming requirements.

### Reference Paper Treatment
The foundational paper by Hung V. Dang, Mallik Tatipamula, and Huan X. Nguyen ("Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning", *IEEE Transactions on Industrial Informatics*, 2022) is retained in the literature review as academic context. However:
- We are not reproducing its 1D-CNN architecture.
- We are not attempting to match its reported 92% laboratory/Nam-O bridge accuracy on the full-scale Hell Bridge dataset.
- We do not claim direct performance superiority over its results.
- The reference paper serves as literature background, not an implementation requirement.

---

## 4. Repository Structure

```
Cloud-Based-Digital-Twin-SHM/
├── README.md                          # Project overview and research summary
├── requirements.txt                   # Verified Python dependencies
├── info.md                            # Directory organization map
├── References.md                      # Academic bibliography and literature notes
│
├── Documents/                         # Official university documents
│   ├── Abstract.pdf                   # Approved MCA dissertation abstract
│   └── abstract.odt                   # Source abstract document
│
├── Research/                          # Literature foundation
│   ├── Cloud-Based_Digital_Twinning_for_Structural_Health_Monitoring_Using_Deep_Learning.pdf
│   └── Survey_2026_ASahoo.pdf
│
├── Dataset/                           # Raw experimental benchmark
│   └── data_100Hz.h5                  # Full-scale HBTA vibration dataset (2.34 GB)
│
├── src/                               # Clean, modular source code
│   ├── dataset_analysis/              # HDF5 inspection and dataset profiling
│   │   ├── inspect_hdf5.py
│   │   ├── dataset_profile.py
│   │   └── exploratory_analysis.py
│   ├── preprocessing/                 # Signal conditioning and feature extraction
│   │   ├── signal_preprocessing.py    # Butterworth bandpass filter & windowing
│   │   ├── feature_extraction.py      # 18 statistical & spectral features per channel
│   │   └── data_loader.py             # Feature cache & Protocol B split builder
│   ├── models/                        # Machine learning implementations
│   │   ├── random_forest.py           # Primary Model (Verified Baseline)
│   │   ├── xgboost_model.py           # Comparative Model 2
│   │   └── svm_model.py               # Comparative Model 1 (Phase 3 implementation)
│   └── evaluation/                    # Standardized performance metrics
│       └── metrics.py                 # Accuracy, Precision, Recall, F1, Latency
│
├── results/                           # Experimental outputs and visualizations
│   ├── features/                      # Verified 288-feature caches (.npz)
│   ├── metrics/                       # Run metadata and summary tables
│   ├── figures/                       # Dataset & signal analysis figures
│   ├── models/                        # Historical model checkpoints
│   └── phase2_rf_baseline/            # LOCKED Phase 2 Random Forest baseline outputs
│       ├── metrics/                   # JSON results, summary CSVs, feature importance CSVs
│       ├── figures/                   # Confusion matrices, importance plots, latency charts
│       ├── models/                    # Verified reproduced RF checkpoints (.joblib)
│       └── config/                    # Experiment configuration & execution metadata
│
├── docs/                              # Technical guides and viva documentation
│   ├── 01_repository_audit_report.md
│   ├── 02_final_research_scope.md
│   ├── 03_dataset_readiness_report.md
│   ├── 04_methodology_roadmap.md
│   ├── 05_learning_and_viva_notes.md
│   ├── 06_project_readiness_checklist.md
│   └── 11_cloud_prototype_scope.md
│
├── Development/                       # Lightweight prototype scaffolding
│   ├── backend/                       # Python API serving (FastAPI/Flask)
│   └── dashboard/                     # Web dashboard interface
│
├── Reports/                           # Progress submissions for project guide
│
└── archive/                           # Safely preserved historical explorations
    ├── unsupervised_phase6/           # Isolation Forest & One-Class SVM
    └── semi_supervised_phase7/        # Self-training scripts & reports
```

---

## 5. Setup and Execution

### Environment Setup
```bash
# Clone repository and enter directory
cd Cloud-Based-Digital-Twin-SHM

# Activate configured Python virtual environment
source /home/dear_asutosh/jupyter-env/bin/activate

# Or install dependencies in a fresh virtualenv
pip install -r requirements.txt
```

### Running Phase 2 Random Forest Baseline Verification
```bash
# Execute standalone Random Forest baseline verification on Protocol B
python ML_Experiments/supervised/run_phase2_rf_baseline.py
```

All Phase 2 results, confusion matrices, latency measurements, and figures are automatically saved to `results/phase2_rf_baseline/`.

---

## 6. Citation & Academic Integrity

- **Dang, H. V., Tatipamula, M., & Nguyen, H. X. (2022).** "Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning." *IEEE Transactions on Industrial Informatics*, 18(6), 3820-3830.
- **Svendsen, M. et al. (2022).** "A Data-Based Structural Health Monitoring Approach for Damage Detection in Steel Bridges Using Experimental Data." *Experimental Mechanics / HBTA Benchmark*.
