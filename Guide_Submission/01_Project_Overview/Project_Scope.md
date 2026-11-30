# Project Scope and Boundaries

**Research Title:** Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest  
**Author:** Asutosh Sahoo (MCA, Regd. No. 25240005)  
**Project Guide:** Dr. Subasish Mohapatra  
**Institution:** Department of Computer Science and Applications, Odisha University of Technology and Research (OUTR), Bhubaneswar  

---

## 1. Executive Scope Statement

This dissertation investigates **conventional, physically explainable machine learning**, centered on **Random Forest**, for vibration-based Structural Health Monitoring (SHM) and binary damage detection in civil infrastructure, paired with a lightweight cloud-ready software prototype.

Following Phase 2 baseline verification, the experimental scope was formally locked around a **three-model traditional machine learning study** evaluated under a strict run-disjoint partition (**Protocol B**):

1. **Primary Research Model:** Random Forest Classifier (`ClassBalanced` and `RunBalanced` weighting schemes).
2. **Comparative Model 1:** Support Vector Machine (SVM) with Radial Basis Function (RBF) kernel.
3. **Comparative Model 2:** XGBoost Classifier (Gradient Boosted Decision Trees).

---

## 2. Included vs. Excluded Scope

| Component | Scope Status | Rationale |
| :--- | :---: | :--- |
| **Vibration Signal Conditioning** | Included (Completed) | Zero-phase 4th-order Butterworth bandpass (0.5–40 Hz), 1.0 s trim, 5.0 s windowing. |
| **288-D Domain Feature Engineering** | Included (Completed) | 18 statistical & spectral features across 16 accelerometer channels. |
| **Random Forest (Primary Model)** | Included (Completed) | Interpretable tree ensemble with Gini, SHAP, and Permutation explainability. |
| **SVM (RBF) & XGBoost (Comparators)** | Included (Completed) | Traditional tabular comparators under identical Protocol B evaluation. |
| **Cloud-Based Digital Twin Prototype** | Included (Completed) | Decoupled FastAPI microservice + Vite/React dashboard for recorded-window telemetry replay. |
| **1D-CNN Deep Learning** | Excluded | High computational overhead and black-box decision mechanism; Dang et al. (2022) retained as literature context only. |
| **K-Nearest Neighbors (KNN)** | Excluded | Prohibitive $O(N \cdot D)$ inference latency across 10,932 training vectors for real-time streaming. |
| **Unsupervised / Semi-Supervised Explorations** | Archived / Excluded | Earlier exploratory phases (`Isolation Forest`, `One-Class SVM`, `Self-Training`) were archived outside the final locked scope. |
| **3D CAD / Finite-Element Simulation & Live IoT DAQ** | Out of Scope | Outside the MCA computational prototype boundary; prototype uses held-out recorded telemetry replay. |

---

## 3. Reference Paper Framing

The foundational reference paper by **Dang, Tatipamula, and Nguyen (2022)** (*"Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning"*, IEEE TII) is used strictly as academic literature context. This dissertation does **not** replicate its 1D-CNN architecture, does **not** target its 92% laboratory/Nam-O bridge accuracy on the full-scale Hell Bridge dataset, and makes **no** claim of empirical superiority over its deep learning results.

