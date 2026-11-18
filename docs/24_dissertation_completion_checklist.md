# Practical Dissertation Completion Checklist

**Project Title:** Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest  
**Academic Degree:** Master of Computer Applications (MCA 3rd Semester, Regd. No. 25240005)  
**Author:** Asutosh Sahoo  
**Supervisor / Guide:** Dr. Subasish Mohapatra  
**Institution:** Department of Computer Science and Applications, OUTR Bhubaneswar  
**Date:** November 16, 2026  
**Status:** **READY FOR MANUSCRIPT COMPILATION & SUBMISSION**  

---

## 1. Master Chapter-by-Chapter Manuscript Checklist

### Chapter 1: Introduction & Research Problem
- [ ] **1.1 Background & Motivation:** Aging railway bridges, structural fatigue, limitations of visual inspection.
- [ ] **1.2 Structural Health Monitoring (SHM) Paradigms:** Physics-based (FEA) vs. data-driven (vibration-based).
- [ ] **1.3 Problem Statement & Research Gap:** Temporal data leakage in benchmark evaluations and black-box AI opacity in civil infrastructure.
- [ ] **1.4 Research Objectives & Scope:** Development of an explainable, cloud-based data-driven digital twin prototype using Random Forest on full-scale bridge data.
- [ ] **1.5 Academic Degree Framing:** Clear distinction between MCA computational prototype vs. industrial cyber-physical multi-physics systems.
- [ ] **1.6 Key Research Contributions:** Non-leaking Protocol B benchmark, DS4 joint-stiffening anomaly, transverse sensor primacy ($Y$-axis), and real-time cloud architecture.
- [ ] **1.7 Dissertation Organization:** Overview of subsequent chapters.

### Chapter 2: Literature Review & Theoretical Framework
- [ ] **2.1 Civil Infrastructure Monitoring:** Sensor types (piezoelectric accelerometers, strain gauges), vibration excitation methods (ambient, sine-sweep).
- [ ] **2.2 Machine Learning in Vibration Anomaly Detection:** Tree ensembles (Random Forest, XGBoost), Support Vector Machines, Deep Learning (1D-CNN), and nearest-neighbor methods.
- [ ] **2.3 The Data Leakage Problem in Time-Series:** Autocorrelation between adjacent windows, random vs. run-disjoint cross-validation protocols.
- [ ] **2.4 Explainable Artificial Intelligence (XAI) in SHM:** Gini impurity importance, TreeSHAP, Permutation Feature Importance.
- [ ] **2.5 Digital Twin Architecture:** Definitions (Grieves), digital models vs. digital shadows vs. digital twins, cloud microservices and WebSockets/REST.

### Chapter 3: Dataset Profiling & Preprocessing Methodology
- [ ] **3.1 HBTA Full-Scale Railway Bridge Dataset:** 50 physical runs, 2.34 GB HDF5 file, excitation modes (sine-sweep, ambient, train crossing).
- [ ] **3.2 Instrumentation & Sensor Layout:** 16 accelerometer channels (12 vertical $Z$-axis, 4 transverse $Y$-axis).
- [ ] **3.3 Signal Conditioning Pipeline:** 4th-order Butterworth bandpass filter ($0.5\text{--}40\text{ Hz}$), $1.0\text{ s}$ transient trim, $5.0\text{ s}$ windowing ($500$ points at $100\text{ Hz}$).
- [ ] **3.4 288-Dimensional Feature Extraction:** Mathematical formulations of 10 time-domain statistical moments and 8 frequency-domain spectral parameters per channel.
- [ ] **3.5 Partitioning Protocols:**
  - *Protocol A (Naive Split):* Random 80/20 window split ($>95\%$ accuracy; flawed due to autocorrelation leakage).
  - *Protocol B (Strict Disjoint Split):* 40 physical training runs ($10,932$ windows) vs. 10 held-out physical test runs ($1,370$ windows).
- [ ] **3.6 Data Leakage Prevention:** `StandardScaler` fitted strictly on the $10,932$ training windows with zero test data exposure.

### Chapter 4: Comparative Machine Learning Experiments
- [ ] **4.1 Model Architectural Specifications:**
  - *Random Forest:* 300 estimators, balanced class weights, max features = sqrt.
  - *Support Vector Machine (SVM):* RBF kernel, $C=10.0$, `gamma='scale'`, balanced weights.
  - *XGBoost:* Histogram gradient boosting, unweighted binary cross-entropy.
- [ ] **4.2 Standardized Evaluation Metrics:** Definitions of Accuracy, Macro-Precision, Macro-Recall, Macro-F1, Weighted-F1, Specificity, FPR, Sensitivity, FNR, ROC-AUC, and PR-AUC.
- [ ] **4.3 Comparative Results Analysis:**
  - Master comparison table across RF ($73.28\%$), SVM ($61.97\%$), and XGBoost ($78.61\%$).
  - Discussion of Macro-F1 parity ($52.68\%\text{--}54.94\%$) proving convergence on feature boundaries.
  - Explanation of the Accuracy Paradox (prevalence skew of $77.2\%$ damaged test samples).
- [ ] **4.4 Computational Resource & Latency Benchmarks:**
  - Model serialization sizes (RF $38.7\text{ MB}$, SVM $18.1\text{ MB}$, XGBoost $0.17\text{ MB}$).
  - In-memory single-sample latencies (RF $\sim 35\text{ ms}$, SVM $1.49\text{ ms}$, XGBoost $0.21\text{ ms}$).
  - Real-time feasibility analysis within the $5,000\text{ ms}$ window arrival budget.

### Chapter 5: Research Interpretation & Physical-Structural Findings
- [ ] **5.1 Physical-Run Error Dissection:** Analysis of individual test runs and identification of run-level volatility.
- [ ] **5.2 The DS4 Clamped Bearing Anomaly:** Physical explanation of artificial joint stiffening suppressing lateral vibrations below intact baseline ($60.19\%$ of RF misses).
- [ ] **5.3 Operational Confounders:** Analysis of heavy train traffic (`MVS_P2_UDS_NM_Z_02`) inducing false alarms ($93.65\%$ window FPR).
- [ ] **5.4 Structural Severity Gradient:** Sensitivity comparison between local deck damage ($17.94\%$ miss rate) vs. primary truss severance ($2.50\%$ miss rate).
- [ ] **5.5 Tri-Method Explainability:** Gini, SHAP, and Permutation importance confirming Transverse ($Y$-axis) channel dominance ($36.6\%$) and spectral feature primacy ($45.9\%$).
- [ ] **5.6 SVM RKHS Margin Geometry:** Resolution of the ranking paradox (ROC-AUC $0.5848$ via $+0.256$ continuous margin separation).

### Chapter 6: Cloud-Based Digital Twin Prototype
- [ ] **6.1 System Architecture:** Two-tier decoupled design (FastAPI microservice backend and Vite/React web dashboard).
- [ ] **6.2 REST API Specification:** Endpoints for `/api/health`, `/api/runs`, `/api/playback`, `/api/predict`, and `/api/metrics`.
- [ ] **6.3 Interactive Dashboard Design:** 60 FPS HTML5 Canvas waveform visualization, telemetry cards, and isolated ground-truth audit panels.
- [ ] **6.4 Streaming Run Aggregation & Majority-Voting:** Empirical evaluation showing $70.0\%$ run accuracy (7 damaged correct, 2 healthy misclassified, 1 tie).
- [ ] **6.5 Automated Quality Assurance:** 12 quality gates validated across 11 test methods in `tests/test_phase5_prototype.py`.

### Chapter 7: Limitations, Future Work & Conclusions
- [ ] **7.1 Threats to Validity:** Small held-out run count ($N=1$ per damage state) and confounded baseline runs.
- [ ] **7.2 Prototype Boundaries:** Replay engine vs. physical IoT DAQ; absence of 3D FEA multi-physics simulation.
- [ ] **7.3 Future Research Directions:** Physics-informed neural networks (PINNs), edge MCU deployment, multi-modal acoustic sensing, and Bayesian evidence accumulation.
- [ ] **7.4 Concluding Summary:** Synthesis of research findings and prototype verification.

### References & Appendices
- [ ] **References:** Complete bibliography formatted in IEEE or Harvard style.
- [ ] **Appendix A:** Feature extraction mathematical formulations.
- [ ] **Appendix B:** Source code listings and test suite scripts.

---

## 2. Practical Artifact Verification Checklist

| Artifact Category | File Path / Location | Verified Content | Status |
| :--- | :--- | :--- | :---: |
| **Primary Model** | `results/phase2_rf_baseline/models/rf_reproduced_protocol_b_cb.joblib` | 300 estimators, 288 features, 40.58 MB | [x] Verified |
| **Preprocessing Scaler** | `Development/backend/scaler_protocol_b.joblib` | Fitted strictly on 10,932 training windows | [x] Verified |
| **Telemetry Slice** | `Development/backend/protocol_b_test_telemetry.npz` | 1,370 windows, 16 raw channels, 288 features | [x] Verified |
| **Backend Service** | `Development/backend/main.py` | FastAPI app with 6 operational REST endpoints | [x] Verified |
| **Frontend Dashboard** | `Development/dashboard/src/App.jsx` | Vite + React 18 dashboard, Canvas wave plotter | [x] Verified |
| **Automated Test Suite** | `tests/test_phase5_prototype.py` | 11 unit test methods validating 12 quality gates | [x] Verified |
| **Comparative CSV** | `results/phase3_comparative/final_comparison/comparative_summary_table.csv` | Full-precision metrics for RF, SVM, XGBoost | [x] Verified |
| **Master Audit Report** | `docs/23_phase6_final_validation_report.md` | Consolidated Phase 1–6 audit & empirical proofs | [x] Verified |

---

## 3. Pre-Submission Manuscript Formatting Checklist

- [ ] **Title Page:** Approved title, MCA degree, Registration No. (25240005), guide name (Dr. Subasish Mohapatra), department, institution.
- [ ] **Certificates & Declaration:** Guide's certificate, student's declaration, plagiarism clearance certificate.
- [ ] **Abstract:** Approved abstract (exact match to `Documents/Abstract.pdf`).
- [ ] **List of Figures & Tables:** Accurate figure captions and table numbering matching text references.
- [ ] **Mathematical Equations:** Standardized notation ($f_s = 100\text{ Hz}$, $N=1,370$, $\tau=0.5$, $\hat{y} \in \{0, 1\}$).
- [ ] **Units & Terminology:** Consistent use of units ($\text{Hz}$, $\text{ms}$, $\text{s}$, $\text{MB}$).
- [ ] **No Unsubstantiated Claims:** Strictly state that majority voting does not eliminate false alarms on healthy runs without threshold calibration.
