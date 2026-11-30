# Literature Review

## 1. Overview

Vibration-based Structural Health Monitoring (SHM) assesses the integrity of civil infrastructure by analyzing dynamic acceleration responses under ambient or operational excitation. Integrating SHM with **Digital Twin** architectures enables continuous condition assessment, anomaly alerting, and historical traceability.

---

## 2. Key Literature Foundations

### 2.1 Cloud-Based Digital Twinning for SHM
* **Dang, H. V., Tatipamula, M., & Nguyen, H. X. (2022).** *"Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning,"* *IEEE Transactions on Industrial Informatics*, 18(6), 3820–3830.
  * Demonstrates a cloud-based digital-twin SHM framework combining physical measurements, structural modeling, and 1D-CNN deep learning (~92% accuracy in its case study).
  * **Relevance to this dissertation:** Establishes the cloud digital-twin architectural context. Our work shifts focus from black-box deep learning to interpretable conventional ML (Random Forest) on full-scale bridge data.

### 2.2 Hell Bridge Test Arena (HBTA) Benchmark
* **Svendsen, M. N., Frøseth, G. T., Øiseth, O., & Rønnquist, A. (2022).** *"A Data-Based Structural Health Monitoring Approach for Damage Detection in Steel Bridges Using Experimental Data,"* *Journal of Civil Structural Health Monitoring / Experimental Mechanics*.
  * Introduces the full-scale 35-meter steel railway truss bridge benchmark (HBTA, Norway) with undamaged baseline conditions and 8 imposed damage states (DS1–DS8).
  * Compares supervised classifiers on statistical time-series features against unsupervised Mahalanobis-distance novelty detection.
  * **Relevance to this dissertation:** Provides the primary experimental dataset (`data_100Hz.h5`) and demonstrates the need for realistic, leakage-free evaluation across physical test runs.

### 2.3 Unsupervised & Novelty-Based Bridge SHM
* **Giglioni, V., et al. (2022).** *"Deep Neural Networks for Unsupervised Damage Detection on the Z24 Bridge."* — Explores autoencoder reconstruction-based anomaly scoring on Z24 benchmark data.
* **Eltouny, K., et al. (2023).** *"Unsupervised Learning Methods for Data-Driven Vibration-Based Structural Health Monitoring: A Review."* — Surveys novelty detection, one-class learning, and autoencoders, highlighting threshold selection, drift, and operational variability as major obstacles to field deployment.
* **Abdrabo, M. (2024).** *"Application of Online Anomaly Detection Using One-Class Classification to the Z24 Bridge."* — Evaluates online one-class classification and XGBoost feature selection under distribution drift.
* **Impraimakis, M., & Palkanoglou, E. (2025).** *"A Generative Adversarial Network Optimization Method for Damage Detection and Digital Twinning by Deep AI Fault Learning: Z24 Bridge SHM Benchmark Validation."* — Combines conditional GANs with PCA/SVM for digital-twin fault learning.

### 2.4 Environmental & Operational Variability
* **Sinden, R., & Jiménez-Rios, A. (2026).** *"Synthetic Data Generation for the Prototyping of Bridge Damage Detection Algorithms."* — Demonstrates via calibrated finite-element S101 bridge simulations that thermal and operational variations can induce frequency shifts larger than minor structural damage.

---

## 3. Identified Research Gaps Addressed

1. **Temporal Data Leakage in Benchmark Splits:** Random window-level splitting (`Protocol A`) leaks autocorrelated adjacent windows between train and test sets, inflating accuracy above 95%. A strict physical run-disjoint split (`Protocol B`) is required to measure true out-of-distribution generalization.
2. **Operational Confounder Sensitivity:** Live train crossings and excitation shifts amplify vibration energy in healthy bridges, triggering high false-alarm rates that must be audited separately from aggregate accuracy.
3. **Explainability & Edge/Cloud Feasibility:** Civil engineers require physically interpretable feature attributions (sensor axes and spectral bands) and low-latency inference suitable for lightweight cloud microservices.

