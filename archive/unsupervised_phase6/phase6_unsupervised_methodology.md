# Phase 6 Methodology: Unsupervised Structural Anomaly Detection

**Project:** Label-Efficient and Robust Machine Learning-Based Structural Damage Detection Using Experimental Bridge Vibration Data  
**Dataset:** Hell Bridge Test Arena (HBTA) Experimental Benchmark (`Dataset/data_100Hz.h5`)  
**Author:** MCA Dissertation Research  
**Document Version:** 1.0 (Formal Research Protocol)

---

## 1. Executive Summary & Research Motivation

In Phase 5, supervised machine learning models (Random Forest, XGBoost, and 1D-CNN) exhibited a catastrophic false-alarm vulnerability when evaluated under strict group-isolated physical-run partitioning:
- **Random Forest:** Window-level FPR = 84.03%, Run-level FPR = 100.0% (Protocol B).
- **1D-CNN:** Window-level FPR = 98.40%, Run-level FPR = 100.0% (Protocol B).
- **XGBoost:** Window-level FPR = 55.27%, Run-level FPR = 50.0% (Protocol B).

Supervised binary classifiers trained on vibration signals that contain heavy dynamic traffic excitation (train passages) fundamentally conflate operational kinetic energy surges with structural damage. When a healthy bridge experiences train-induced vibration, supervised models classify the measurement as damaged with near certainty.

**Research Objective B** investigates whether **unsupervised structural anomaly detection**, trained *exclusively* on baseline healthy bridge vibration data (`UDS`), can establish a representative boundary of normal structural dynamics, thereby mitigating the false-alarm catastrophe while detecting structural damage without requiring labelled damaged training data.

---

## 2. Mathematical Formulations of Anomaly Detection Models

### 2.1 Isolation Forest

Isolation Forest (Liu, Ting & Zhou, 2008) operates on the principle that anomalies are "few and different", making them susceptible to rapid isolation under recursive random axis-aligned partitioning.

Given a dataset of healthy feature vectors $\mathbf{X} = \{\mathbf{x}_1, \dots, \mathbf{x}_n\} \subset \mathbb{R}^{d}$ where $d = 288$:
1. An isolation tree ($iTree$) is constructed by recursively subsampling $\psi = 256$ instances and randomly selecting a feature $q \in \{1, \dots, d\}$ and a split point $p \in [\min(\mathbf{x}_{\cdot, q}), \max(\mathbf{x}_{\cdot, q})]$ until either:
   - The tree reaches a maximum height limit $h_{\max} = \lceil \log_2(\psi) \rceil = 8$,
   - $|X| \le 1$, or
   - All data points have identical values.
2. The path length $h(\mathbf{x})$ is the number of edges traversed from the root node to a terminating leaf node.
3. The average path length for a sample size of $\psi$ is analytically given by:
   $$c(\psi) = 2 \left( \ln(\psi - 1) + 0.5772156649 \right) - \frac{2(\psi - 1)}{\psi}$$
4. The anomaly score across an ensemble of $n_{\text{trees}} = 200$ isolation trees is computed as:
   $$s(\mathbf{x}, \psi) = 2^{-\frac{\mathbb{E}[h(\mathbf{x})]}{c(\psi)}}$$
   where $\mathbb{E}[h(\mathbf{x})]$ is the expected path length across all trees.

In standard implementations (e.g. Scikit-Learn), the raw decision function is centered around 0.5:
$$\text{decision\_function}(\mathbf{x}) = 0.5 - s(\mathbf{x}, \psi)$$
In this work, we define the continuous anomaly score $S(\mathbf{x})$ such that higher values strictly correspond to higher anomaly likelihood:
$$S(\mathbf{x}) = -\text{decision\_function}(\mathbf{x})$$

### 2.2 One-Class Support Vector Machine (OC-SVM)

One-Class SVM (Schölkopf et al., 2001) maps healthy input feature vectors into a high-dimensional reproducing kernel Hilbert space (RKHS) $\mathcal{H}$ via a non-linear mapping $\Phi: \mathbb{R}^d \to \mathcal{H}$ and seeks a separating hyperplane that maximizes the margin separating the healthy data from the coordinate origin.

The primal quadratic optimization problem is formulated as:
$$\min_{\mathbf{w}, \boldsymbol{\xi}, \rho} \frac{1}{2} \|\mathbf{w}\|^2 + \frac{1}{\nu n} \sum_{i=1}^n \xi_i - \rho$$
subject to:
$$\langle \mathbf{w}, \Phi(\mathbf{x}_i) \rangle \ge \rho - \xi_i, \quad \xi_i \ge 0, \quad \forall i \in \{1, \dots, n\}$$
where:
- $\mathbf{w} \in \mathcal{H}$ is the normal vector to the separating hyperplane.
- $\rho \in \mathbb{R}$ is the hyperplane offset from the origin.
- $\xi_i \ge 0$ are slack variables penalizing healthy training observations falling on the non-healthy side.
- $\nu \in (0, 1]$ is a regularization parameter that represents an upper bound on the fraction of training outliers and a lower bound on the fraction of support vectors.

Using the dual formulation with an **RBF kernel** $k(\mathbf{x}_i, \mathbf{x}_j) = \exp(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|^2)$, where $\gamma = \frac{1}{d \cdot \sigma_X^2}$ (`gamma='scale'`):
$$\min_{\boldsymbol{\alpha}} \frac{1}{2} \sum_{i=1}^n \sum_{j=1}^n \alpha_i \alpha_j k(\mathbf{x}_i, \mathbf{x}_j)$$
subject to:
$$0 \le \alpha_i \le \frac{1}{\nu n}, \quad \sum_{i=1}^n \alpha_i = 1$$
The continuous decision function for a test sample $\mathbf{x}$ is:
$$f(\mathbf{x}) = \sum_{i \in \text{SV}} \alpha_i k(\mathbf{x}_i, \mathbf{x}) - \rho$$
We define the continuous anomaly score as:
$$S(\mathbf{x}) = -f(\mathbf{x}) = \rho - \sum_{i \in \text{SV}} \alpha_i k(\mathbf{x}_i, \mathbf{x})$$
Samples located further outside the healthy support boundary receive increasingly positive anomaly scores $S(\mathbf{x}) > 0$.

---

## 3. Leakage-Proof Data Partitioning Strategy

To prevent subtle statistical leakage, the unsupervised training pipeline adheres to strict constraints:

```
HBTA Experimental Dataset (50 Physical Runs)
│
├── Protocol B Benchmark (Fixed Held-Out Test Set)
│   ├── Training Pool (40 Runs: 8 Healthy UDS, 32 Damaged DS1-DS8)
│   │   ├── Healthy Training Runs (6 Runs, Fit Set):
│   │   │   - Used exclusively to fit StandardScaler and Anomaly Detectors
│   │   │   - 1,612 windows (train stride: 50% overlap)
│   │   │
│   │   └── Healthy Validation Runs (2 Runs, Calibration Set):
│   │       - MVS_P1_UDS_SM_Y_02 & MVS_P2_UDS_SM_Y_02
│   │       - Used strictly to calibrate decision threshold θ*
│   │       - 246 windows (test stride: 0% non-overlapping)
│   │
│   └── Held-Out Benchmark Test Set (10 Runs: 2 Healthy UDS, 8 Damaged DS1-DS8)
│       - Completely untouched during training, scaling, and threshold calibration
│       - 1,370 non-overlapping windows (313 Healthy, 1,057 Damaged)
│
└── Protocol A: 5-Fold Stratified Group Cross-Validation
    - 5 Folds across all 50 physical runs
    - Each fold: 10 test runs (2 Healthy, 8 Damaged) and 40 training runs (8 Healthy, 32 Damaged)
    - In each fold: 8 Healthy training runs split into 6 Fit Runs and 2 Calibration Runs
    - StandardScaler fitted strictly on the 6 healthy fit runs in each fold
```

### Critical Leakage Safeguards
1. **Scaler Isolation:** `StandardScaler` is fitted *strictly* on `healthy_train_runs`. Healthy validation runs and test runs are transformed using these parameters. No damaged signals are ever seen by the scaler.
2. **Threshold Isolation:** The anomaly threshold $\theta^*$ is calibrated using healthy validation runs *only*. The test benchmark labels and damaged runs are never inspected during calibration.
3. **Run-Level Isolation:** All windows belonging to the same physical test run reside in the same partition.

---

## 4. Anomaly Decision Threshold Calibration

### 4.1 Nominal 5% FPR Formulation

In structural health monitoring, civil infrastructure operators require bounded false-alarm rates to prevent unwarranted bridge closures or costly emergency inspections. 

Given healthy validation anomaly scores $\mathcal{S}_{\text{val}} = \{S(\mathbf{x}_i) \mid \mathbf{x}_i \in \mathcal{D}_{\text{val}}^{\text{healthy}}\}$, the calibrated threshold $\theta^*$ for a nominal target false-positive rate $\alpha_{\text{target}} = 0.05$ (5%) is defined as the $(1 - \alpha_{\text{target}})$-quantile:
$$\theta^* = Q_{1 - \alpha_{\text{target}}}(\mathcal{S}_{\text{val}}) = \inf \left\{ s \in \mathbb{R} \mid \hat{F}_{\text{val}}(s) \ge 0.95 \right\}$$
where $\hat{F}_{\text{val}}(s) = \frac{1}{N_{\text{val}}} \sum_{i=1}^{N_{\text{val}}} \mathbb{I}(S(\mathbf{x}_i) \le s)$ is the empirical cumulative distribution function.

A test window is classified as damaged (anomalous) if:
$$\hat{y}(\mathbf{x}) = \begin{cases} 1 & \text{if } S(\mathbf{x}) > \theta^* \\ 0 & \text{if } S(\mathbf{x}) \le \theta^* \end{cases}$$

### 4.2 Threshold Uncertainty and Limitations of Two Calibration Runs

In accordance with our scientific audit, we explicitly document the statistical limitation of calibrating $\theta^*$ on two healthy runs ($N_{\text{val}} = 246$ windows):
- **Degrees of Freedom:** Two physical test runs provide finite representation of operational and environmental variance. If both validation runs feature sine-sweep excitation under quiet conditions, unobserved traffic dynamics may alter the test distribution.
- **Empirical Validation vs. Guarantee:** A 95th-percentile cut on 246 validation windows provides an empirical validation FPR of $5.28\% \approx 5.0\%$. However, this cannot provide an asymptotic statistical guarantee that generalization FPR on unseen physical runs will be exactly $5.0\%$. We report both the validation FPR and the generalization FPR on independent test runs.

---

## 5. Dual Evaluation Protocols & Metrics

### 5.1 Protocol B (Dedicated Independent Benchmark)
- **Training Set:** 6 healthy fit runs (1,612 windows @ 50% overlap).
- **Validation Set:** 2 healthy calibration runs (246 windows @ 0% overlap).
- **Test Set:** 10 held-out runs (1,370 windows @ 0% overlap: 313 healthy, 1,057 damaged).
- Positive class prevalence: $1,057 / 1,370 = 77.15\%$.

### 5.2 Protocol A (5-Fold Stratified Group Cross-Validation)
- 5 folds evaluated across all 50 physical runs.
- Stratified by 3-class damage severity (`UDS`, `Local`, `Global`) grouped by `test_id`.
- Metrics aggregated across folds as $\text{Mean} \pm \text{Std}$.

### 5.3 Evaluated Subgroups
1. **Window-Level vs. Run-Level Metrics:** Run-level classification uses majority voting: a physical run is classified as anomalous if $> 50\%$ of its constituent windows are predicted anomalous ($\bar{\hat{y}}_{\text{run}} > 0.5$).
2. **Structural Severity Breakdown:**
   - *Local Damage (DS1–DS4):* Minor stiffness reductions in secondary deck connections (stringer-to-floor-beam bolts and cross-beam flange cuts).
   - *Global Damage (DS5–DS8):* Major structural modifications to primary lateral wind bracings and truss wall joints.
3. **Objective D Operational Traffic Breakdown:**
   - Healthy Quiet ($N=124$) vs. Healthy Train-Crossing ($N=189$).
   - Damaged Quiet ($N=561$) vs. Damaged Train-Crossing ($N=496$).
4. **Excitation Mode Generalization:**
   - Sine-Sweep excitation vs. White Noise random excitation.

