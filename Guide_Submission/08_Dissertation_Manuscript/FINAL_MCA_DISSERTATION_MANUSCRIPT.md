<!--
================================================================================
EDITABLE DRAFT MANUSCRIPT — FORMATTING PENDING
University-prescribed dissertation template and formatting rules (margins, font
family/size, line spacing, citation style, binding/cover layout) were not found
in the repository. This manuscript is prepared in clean, editable Markdown
pending university formatting guidelines and Project Guide approvals.
Do NOT generate a final submission-ready PDF until unresolved items are closed.
================================================================================
-->

# CLOUD-BASED DIGITAL TWINNING FOR STRUCTURAL HEALTH MONITORING USING RANDOM FOREST

> **[FORMATTING STATUS: PENDING]** — *Prepared in editable Markdown draft format. Final typography, page layout, margins, and citation formatting await the official university dissertation template/guidelines from Odisha University of Technology and Research (OUTR), Bhubaneswar.*

---

## FRONT MATTER

### Title Page (Draft Placeholder)

**CLOUD-BASED DIGITAL TWINNING FOR STRUCTURAL HEALTH MONITORING USING RANDOM FOREST**

*A Dissertation Submitted in Partial Fulfillment of the Requirements for the Degree of*  
**Master of Computer Applications (MCA) — 3rd Semester**

Submitted by  
**Asutosh Sahoo**  
Registration No.: `25240005`

Under the Guidance of  
**Dr. Subasish Mohapatra**  
Project Guide

**Department of Computer Science and Applications**  
**Odisha University of Technology and Research (OUTR), Bhubaneswar**  
**[MONTH, YEAR — PENDING SUBMISSION DATE]**

---

### Certificate (Placeholder)

> **[PLACEHOLDER — INSTITUTIONAL CERTIFICATE]**  
> *Insert the official university-prescribed Certificate format here.*  
>  
> This is to certify that the dissertation entitled **"Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest"** submitted by **Asutosh Sahoo** (Registration No. `25240005`) to the Department of Computer Science and Applications, Odisha University of Technology and Research (OUTR), Bhubaneswar, in partial fulfillment of the requirements for the award of the degree of **Master of Computer Applications (MCA)** is a bonafide record of research work carried out by him under my supervision and guidance.  
>  
> - **Project Guide:** Dr. Subasish Mohapatra *(Signature & Date Pending)*  
> - **Head of Department:** *[Name, Signature & Date Pending]*  
> - **External Examiner:** *[Name, Signature & Date Pending]*  

---

### Declaration (Placeholder)

> **[PLACEHOLDER — CANDIDATE DECLARATION]**  
> *Insert the official university-prescribed Declaration wording here.*  
>  
> I, **Asutosh Sahoo** (Registration No. `25240005`), hereby declare that the dissertation work entitled **"Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest"** is an authentic record of my original work carried out at the Department of Computer Science and Applications, Odisha University of Technology and Research (OUTR), Bhubaneswar, under the supervision of **Dr. Subasish Mohapatra**. The experimental results and software artifacts reported herein have not been submitted to any other university or institution for the award of any degree or diploma.  
>  
> - **Candidate Signature:** *[Pending]*  
> - **Date & Place:** *[Pending]*  

---

### Acknowledgement (Placeholder)

> **[PLACEHOLDER — ACKNOWLEDGEMENT]**  
> *To be drafted and finalized by the author (Asutosh Sahoo). Do not fabricate personal acknowledgements.*  
>  
> Suggested entities to acknowledge upon author review:  
> - Project Guide: **Dr. Subasish Mohapatra**, Department of Computer Science and Applications, OUTR, Bhubaneswar.  
> - Head of Department and Faculty Members, Department of Computer Science and Applications, OUTR, Bhubaneswar.  
> - Authors and maintainers of the **Hell Bridge Test Arena (HBTA)** experimental benchmark dataset (Svendsen et al., 2022).  
> - Family and peers.  

---

### Abstract

> **[PRESERVATION NOTE]:** *The text below is preserved verbatim from the approved [`01_Project_Overview/Abstract.pdf`](../01_Project_Overview/Abstract.pdf). As documented in [`01_Project_Overview/PROPOSED_ABSTRACT_CORRECTIONS.md`](../01_Project_Overview/PROPOSED_ABSTRACT_CORRECTIONS.md), a proposed minor revision regarding the exclusion of K-Nearest Neighbors (KNN) awaits formal approval from the Project Guide before any modification to the approved abstract.*

Structural Health Monitoring (SHM) plays a crucial role in ensuring the safety, reliability, and durability of civil infrastructure, including bridges and buildings. Digital Twin technology, combined with cloud computing, enables continuous monitoring of physical structures through the integration of sensor data, digital representations, and computational analysis. However, accurately identifying structural damage remains challenging due to the limited availability of real-world damage data and the need for reliable and computationally efficient detection methods.

This research proposes a cloud-based Digital Twin framework for structural health monitoring using conventional machine-learning algorithms. The proposed approach investigates Random Forest for structural damage detection using vibration data and extracted statistical and frequency-domain features. Finite Element Modeling (FEM) may be used to generate simulated structural responses under different damage conditions, depending on data availability. The framework aims to integrate vibration data processing, machine-learning-based damage classification, cloud-based analysis, and visualization of structural conditions. To assess the effectiveness of the proposed approach, Random Forest will be compared with other conventional machine-learning algorithms, including Support Vector Machine (SVM), K-Nearest Neighbors (KNN), and XGBoost.

The evaluated models will be compared using accuracy, precision, recall, macro-F1 score, and computational efficiency under a consistent experimental setup. The study aims to identify the strengths and limitations of these algorithms and determine their suitability for cloud-based structural health monitoring. The findings are expected to provide insights into the application of conventional machine learning for reliable structural damage detection within a Digital Twin framework.

**Keywords:** Structural Health Monitoring, Digital Twin, Cloud Computing, Conventional Machine Learning, Random Forest, Vibration Analysis, Finite Element Modeling, Structural Damage Detection.

---

### Table of Contents (Placeholder)

> **[PLACEHOLDER — AUTO-GENERATED TOC]** *(Page numbers to be populated once compiled into the university's final document template.)*

- Front Matter (Title Page, Certificate, Declaration, Acknowledgement, Abstract, List of Figures, List of Tables)
- Chapter 1: Introduction
- Chapter 2: Literature Review
- Chapter 3: Problem Statement and Research Objectives
- Chapter 4: Dataset and Research Methodology
- Chapter 5: System Design and Implementation
- Chapter 6: Experimental Results, Analysis and Discussion
- Chapter 7: Conclusion, Limitations and Future Work
- References
- Appendix A: Experimental Configurations and Mathematical Feature Formulations
- Appendix B: Additional Metrics, Per-Run Breakdown, and Confusion Matrices
- Appendix C: System Architecture and Data Flow
- Appendix D: API Specifications and Digital Twin Prototype Details
- Appendix E: Implementation Screenshots and Figure Index

---

### List of Figures (Verified Repository Figures)

| Figure No. | Description | Source File |
| :---: | :--- | :--- |
| Figure 4.1 | Dataset class and condition distributions | [`fig1_dataset_distributions.png`](../05_Experimental_Results/Figures/dataset_and_signals/fig1_dataset_distributions.png) |
| Figure 4.2 | Time-domain and spectral signal comparison | [`fig2_time_and_spectral_comparison.png`](../05_Experimental_Results/Figures/dataset_and_signals/fig2_time_and_spectral_comparison.png) |
| Figure 4.3 | Acceleration amplitude distributions | [`fig3_amplitude_distributions.png`](../05_Experimental_Results/Figures/dataset_and_signals/fig3_amplitude_distributions.png) |
| Figure 4.4 | Spatial layout of the 16 selected accelerometer channels | [`fig5_sensor_spatial_layout.png`](../05_Experimental_Results/Figures/dataset_and_signals/fig5_sensor_spatial_layout.png) |
| Figure 4.5 | Protocol A cross-validation comparison (illustrating leakage) | [`fig8_protocol_a_cv_comparison.png`](../05_Experimental_Results/Figures/dataset_and_signals/fig8_protocol_a_cv_comparison.png) |
| Figure 6.1 | Random Forest baseline confusion matrices | [`rf_confusion_matrices.png`](../05_Experimental_Results/Figures/phase2_rf_baseline/rf_confusion_matrices.png) |
| Figure 6.2 | Comparative confusion matrices (RF, SVM, XGBoost) | [`fig1_comparative_confusion_matrices.png`](../05_Experimental_Results/Figures/phase3_comparative/fig1_comparative_confusion_matrices.png) |
| Figure 6.3 | ROC curves comparison across models | [`fig2_roc_curves_comparison.png`](../05_Experimental_Results/Figures/phase3_comparative/fig2_roc_curves_comparison.png) |
| Figure 6.4 | Precision-Recall curves comparison across models | [`fig3_pr_curves_comparison.png`](../05_Experimental_Results/Figures/phase3_comparative/fig3_pr_curves_comparison.png) |
| Figure 6.5 | Latency and throughput comparison | [`fig5_latency_throughput_comparison.png`](../05_Experimental_Results/Figures/phase3_comparative/fig5_latency_throughput_comparison.png) |
| Figure 6.6 | Model serialized size comparison | [`fig7_model_size_comparison.png`](../05_Experimental_Results/Figures/phase3_comparative/fig7_model_size_comparison.png) |
| Figure 6.7 | Per-run error analysis across the 10 held-out test runs | [`figure_14_per_run_error_analysis.png`](../05_Experimental_Results/Figures/phase4_interpretation/figure_14_per_run_error_analysis.png) |
| Figure 6.8 | Operational condition error comparison | [`figure_15_operational_condition_error_comparison.png`](../05_Experimental_Results/Figures/phase4_interpretation/figure_15_operational_condition_error_comparison.png) |
| Figure 6.9 | Damage state recall comparison (`DS1–DS8`) | [`figure_16_damage_state_recall_comparison.png`](../05_Experimental_Results/Figures/phase4_interpretation/figure_16_damage_state_recall_comparison.png) |
| Figure 6.10 | Gini feature and sensor importance breakdown | [`figure_18_gini_feature_and_sensor_importance.png`](../05_Experimental_Results/Figures/phase4_interpretation/figure_18_gini_feature_and_sensor_importance.png) |
| Figure 6.11 | TreeSHAP global summary and feature distributions | [`figure_19_shap_global_summary_and_distributions.png`](../05_Experimental_Results/Figures/phase4_interpretation/figure_19_shap_global_summary_and_distributions.png) |
| Figure 6.12 | Permutation vs. Gini importance comparison | [`figure_20_pfi_vs_gini_method_comparison.png`](../05_Experimental_Results/Figures/phase4_interpretation/figure_20_pfi_vs_gini_method_comparison.png) |
| Figure 6.13 | DS4 false-negative SHAP explanations | [`figure_21_ds4_false_negative_shap_explanations.png`](../05_Experimental_Results/Figures/phase4_interpretation/figure_21_ds4_false_negative_shap_explanations.png) |
| Figure 6.14 | SVM RKHS decision score distributions | [`figure_22_svm_decision_score_distributions.png`](../05_Experimental_Results/Figures/phase4_interpretation/figure_22_svm_decision_score_distributions.png) |
| Figure 6.15 | Optimized RF vs. Baseline confusion matrix | [`confusion_matrix.png`](../05_Experimental_Results/phase5_rf_optimization/confusion_matrix.png) |

*(Note: Live UI screenshots of the Digital Twin dashboard are pending capture by the author; see Appendix E.)*

---

### List of Tables (Summary)

| Table No. | Description |
| :---: | :--- |
| Table 1.1 | Included vs. Excluded Dissertation Scope |
| Table 4.1 | HBTA Instrumentation and Recording Specifications |
| Table 4.2 | Selected 16 Accelerometer Channels and Axis Orientation |
| Table 4.3 | 18 Domain-Engineered Features per Channel (288 Total) |
| Table 4.4 | Locked Protocol B Train/Test Partition |
| Table 4.5 | Model Hyperparameter Configurations |
| Table 5.1 | FastAPI Backend REST API Endpoints |
| Table 5.2 | End-to-End Prototype Quality Gate Verification (`11` tests / `12` gates) |
| Table 6.1 | Master Comparative Classification & Efficiency Matrix ($N = 1,370$) |
| Table 6.2 | Per-Run Window Error and Majority-Vote Outcomes (10 Held-Out Runs) |
| Table 6.3 | Operational Condition and Severity Tier Performance Breakdown |
| Table 6.4 | Tri-Method Top Consensus Features and Channel/Type Gini Importance |
| Table 6.5 | Supplementary RF Hyperparameter Optimization & Dataset Adjustment Ablation |
| Table 6.6 | Complete Telemetry Pipeline Latency Breakdown |

---

## CHAPTER 1: INTRODUCTION

### 1.1 Background and Motivation

Civil transport infrastructure—particularly steel railway truss bridges—is subjected to continuous cyclic loading, environmental exposure, and structural aging. Structural Health Monitoring (SHM) addresses the limitations of periodic manual visual inspections by deploying sensor networks to record dynamic structural responses and detect incipient damage before catastrophic failure occurs. Among SHM modalities, vibration-based monitoring is widely adopted because structural damage alters stiffness, mass, and damping characteristics, which manifest as measurable shifts in acceleration time series and modal spectral properties.

Integrating vibration-based SHM with **Cloud-Based Digital Twin** architectures enables continuous condition assessment, centralized telemetry ingestion, automated anomaly alerting, and historical traceability. While deep learning architectures such as one-dimensional Convolutional Neural Networks (1D-CNNs) have been explored in recent SHM literature (e.g., Dang et al., 2022), practical engineering deployments often demand **physical interpretability**, **low computational overhead**, and **rigorous leakage-free validation** on full-scale experimental data. Conventional tabular machine learning algorithms—specifically **Random Forest**—offer an attractive balance between non-linear modeling capacity, variance reduction via bagging, and transparent feature attribution.

### 1.2 Academic Scope and Digital Twinning Framing

To maintain scientific precision within a Master of Computer Applications (MCA) dissertation, this work explicitly distinguishes between an industrial multi-physics Digital Twin and a **data-driven computational Digital Twin prototype**:

* A full industrial Digital Twin implies continuous, bidirectional cyber-physical coupling, live field IoT actuators, and real-time 3D finite-element stress redistribution.
* This dissertation implements the **computational, analytical, and monitoring core**: a decoupled cloud-ready microservice architecture (FastAPI + React) that ingests multi-channel physical vibration records from the **Hell Bridge Test Arena (HBTA)**, extracts a standardized 288-dimensional statistical and spectral feature representation, executes leakage-free Random Forest damage inference, and streams live health verdicts and cumulative run diagnostics to an interactive web dashboard.

Table 1.1 summarizes the finalized research scope established in [`01_Project_Overview/Project_Scope.md`](../01_Project_Overview/Project_Scope.md).

| Component | Scope Status | Rationale |
| :--- | :---: | :--- |
| **Vibration Signal Conditioning** | Implemented | Zero-phase 4th-order Butterworth bandpass filter, $1.0\text{ s}$ edge trim, $5.0\text{ s}$ windowing. |
| **288-D Domain Feature Engineering** | Implemented | 18 statistical, waveform, and spectral features across 16 accelerometer channels. |
| **Random Forest (Primary Model)** | Implemented | Interpretable tree ensemble (`ClassBalanced` & `RunBalanced`) with Gini, SHAP, and Permutation XAI. |
| **SVM (RBF) & XGBoost (Comparators)** | Implemented | Traditional tabular comparators evaluated under identical Protocol B conditions. |
| **Cloud-Based Digital Twin Prototype** | Implemented | Decoupled FastAPI microservice + Vite/React dashboard for recorded-window telemetry replay. |
| **1D-CNN Deep Learning** | Excluded | High computational overhead and black-box opacity; Dang et al. (2022) retained as literature context only. |
| **K-Nearest Neighbors (KNN)** | Excluded | Prohibitive $O(N \cdot D)$ inference latency across $10,932$ training vectors for real-time streaming. |
| **3D CAD / Finite-Element Simulation & Live IoT DAQ** | Out of Scope | Outside the MCA computational prototype boundary; prototype uses held-out recorded telemetry replay. |

*(Note: The approved abstract in `Abstract.pdf` also mentions KNN and conditional FEM; the formal exclusion of KNN is documented in `PROPOSED_ABSTRACT_CORRECTIONS.md` for guide sign-off.)*

### 1.3 Summary of Contributions

This dissertation makes four primary contributions:
1. **Leakage-Free Full-Scale Benchmark (Protocol B):** Demonstrates that random window-level splitting (Protocol A) inflates accuracy above $95\%$ via temporal autocorrelation leakage, and establishes a strict physical run-disjoint split (Protocol B: 40 training runs, 10 held-out test runs) with training-only feature standardization.
2. **Comparative Evaluation & Supplementary Ablations:** Benchmarks `RandomForest_ClassBalanced` against `SVM_RBF`, `XGBoost`, and `RandomForest_RunBalanced` on classification, false-alarm, and efficiency metrics, supplemented by training-only hyperparameter optimization and confounder-matched undersampling ablations.
3. **Physical-Structural Error & XAI Dissection:** Identifies the **Damage State 4 (DS4) clamped expansion bearing anomaly** ($60.19\%$ of RF false negatives), quantifies operational train-crossing false alarms, and establishes **transverse ($Y$-axis) and spectral feature primacy** via tri-method explainability (Gini, TreeSHAP, Permutation).
4. **Verified Digital Twin Software Prototype:** Delivers a two-tier FastAPI + React web prototype reproducing locked Protocol B test metrics with $0.0000\%$ discrepancy across 12 automated quality gates.

### 1.4 Organization of the Dissertation

The remainder of this dissertation is organized as follows: **Chapter 2** reviews foundational literature on SHM, Digital Twins, machine learning, and data leakage. **Chapter 3** formalizes the problem statement and research objectives. **Chapter 4** details the HBTA dataset, signal preprocessing, 288-feature extraction, and Protocol B methodology. **Chapter 5** presents the system design and implementation of the Digital Twin prototype. **Chapter 6** reports and analyzes all experimental results, XAI findings, and supplementary ablations. **Chapter 7** concludes with key takeaways, limitations, and future research directions.

---

## CHAPTER 2: LITERATURE REVIEW

### 2.1 Vibration-Based Structural Health Monitoring (SHM)

Vibration-based SHM assesses civil infrastructure integrity by analyzing dynamic acceleration responses under ambient or operational excitation. Traditional physics-based approaches rely on Finite Element Model (FEM) updating to match measured modal parameters, whereas modern data-driven approaches extract statistical and frequency-domain indicators directly from sensor time series to classify structural states.

### 2.2 Cloud-Based Digital Twinning for SHM

**Dang, Tatipamula, and Nguyen (2022)** (*IEEE Transactions on Industrial Informatics*) presented a cloud-based Digital Twin framework for SHM combining physical sensor measurements, structural modeling, and 1D-CNN deep learning, reporting approximately $92\%$ accuracy in their case study. Their work establishes the architectural paradigm of coupling cloud compute with structural monitoring. However, deep neural networks act as black boxes and require substantial labeled data, motivating the present dissertation's shift toward **interpretable conventional machine learning (Random Forest)** on full-scale bridge telemetry.

### 2.3 Hell Bridge Test Arena (HBTA) Benchmark

**Svendsen et al. (2022)** introduced the full-scale 35-meter steel railway truss bridge benchmark at the Hell Bridge Test Arena (HBTA) in Norway, encompassing undamaged baseline states and eight imposed damage states (`DS1–DS8`). Their study extracted statistical time-series features (including autoregressive coefficients) and compared supervised classifiers against unsupervised Mahalanobis-distance novelty detection. Critically, Svendsen et al. noted that access to labeled examples of both healthy and damaged conditions is optimistic for operational bridges, underscoring the need for realistic, leakage-free evaluation across independent physical test runs.

### 2.4 Unsupervised, Novelty-Based, and Synthetic Bridge SHM

Several recent studies highlight the challenges of label scarcity and operational variability in bridge SHM:
* **Giglioni et al. (2022)** investigated unsupervised multilayer-perceptron and convolutional autoencoders on the Z24 Bridge benchmark using reconstruction-based anomaly scores.
* **Eltouny et al. (2023)** reviewed unsupervised vibration-based SHM methods (novelty detection, one-class learning, autoencoders) and identified threshold selection, distribution drift, noise, and environmental variability as primary obstacles to field deployment.
* **Abdrabo (2024)** evaluated online one-class anomaly detection (elliptic envelope, incremental one-class SVM, local outlier factor, half-space trees) with XGBoost feature selection on short-term Z24 Bridge data under distribution drift.
* **Impraimakis and Palkanoglou (2025)** proposed a conditional Generative Adversarial Network (GAN) combined with PCA and SVM for digital-twin fault learning on the Z24 benchmark.
* **Sinden and Jiménez-Rios (2026)** generated synthetic modal-frequency datasets for the S101 bridge using a calibrated finite-element model with stochastic climate variations, demonstrating that **thermal and operational effects can induce frequency shifts larger than minor structural damage**.

### 2.5 Research Gaps Addressed

Synthesizing the reviewed literature reveals three critical gaps addressed by this dissertation:
1. **Temporal Data Leakage in Benchmark Splits:** Random window-level splitting (`Protocol A`) leaks autocorrelated adjacent windows from the same physical recording between training and test sets, inflating accuracy above $95\%$. A strict physical run-disjoint split (`Protocol B`) is required to measure true out-of-distribution generalization.
2. **Operational Confounder Sensitivity:** Live train crossings and excitation shifts amplify vibration energy in healthy bridges, triggering false alarms that must be audited separately from prevalence-skewed global accuracy.
3. **Explainability and Microservice Feasibility:** Civil engineers require physically interpretable attributions (identifying which sensor axes and spectral bands drive damage predictions) alongside low-latency inference suitable for lightweight cloud microservices.

---

## CHAPTER 3: PROBLEM STATEMENT AND RESEARCH OBJECTIVES

### 3.1 Problem Statement

Deploying machine learning for vibration-based SHM within a Cloud-Based Digital Twin faces three interconnected challenges:
1. **Temporal Data Leakage:** In continuous vibration benchmarks, adjacent 5-second windows from the same physical test run share near-identical excitation and environmental signatures. Random train/test splitting masks generalization failure and yields artificially inflated accuracy.
2. **Operational Confounders and False Alarms:** Dynamic operational loads (such as live train crossings) elevate broadband acceleration energy in undamaged bridges, causing classifiers trained on imbalanced datasets to trigger excessive false alarms on healthy structures.
3. **Black-Box Opacity:** Deep learning models provide limited physical insight into *why* a structural alert is raised, hindering adoption by bridge engineers who require sensor-level and spectral-band transparency.

### 3.2 Research Objectives

To address these challenges, this dissertation pursues five concrete objectives:
1. **Signal Conditioning and 288-D Feature Engineering:** Condition 16-channel bridge acceleration signals via zero-phase Butterworth bandpass filtering, transient edge trimming, and 5.0-second windowing, and extract 288 domain-engineered statistical, waveform, and spectral features.
2. **Leakage-Free Primary Model Evaluation:** Evaluate **Random Forest** (`ClassBalanced` and `RunBalanced` weighting schemes) under a strict physical run-disjoint partition (**Protocol B**) with training-only feature standardization.
3. **Comparative Benchmarking:** Benchmark Random Forest against **SVM (RBF)** and **XGBoost** across global accuracy, Macro-F1, class-wise recall/FPR/FNR, ROC-AUC, PR-AUC, serialized model size, and single-window inference latency, supplemented by training-only RF optimization and dataset-adjustment ablations.
4. **Physical-Structural Error and XAI Dissection:** Audit per-run errors, operational confounders, structural severity gradients (`DS1–DS4` vs. `DS5–DS8`), and tri-method feature explainability (Gini Impurity, TreeSHAP, Permutation Feature Importance), alongside SVM RKHS margin geometry.
5. **Cloud-Based Digital Twin Prototype:** Design, implement, and verify a decoupled two-tier **FastAPI + React** Digital Twin prototype for recorded-window telemetry playback, real-time inference, and cumulative run diagnostics.

---

## CHAPTER 4: DATASET AND RESEARCH METHODOLOGY

### 4.1 Hell Bridge Test Arena (HBTA) Dataset

The experimental benchmark is the **Hell Bridge Test Arena (HBTA)** dataset (`Dataset/data_100Hz.h5`, HDF5 format, $\sim 2.34\text{ GB}$ / $2,576,980,480$ bytes), recorded on a decommissioned full-scale 35-meter steel riveted railway truss bridge in Hell, Trøndelag, Norway (Svendsen et al., 2022). Table 4.1 summarizes the dataset specifications verified from [`dataset_summary.json`](../05_Experimental_Results/Evaluation_Metrics/dataset_summary.json).

| Attribute | Specification |
| :--- | :--- |
| **Structure** | Hell Bridge Test Arena (HBTA) — 35 m steel riveted truss bridge |
| **Total Physical Runs** | 50 full-scale experimental test runs (`UDS`: 10; `DS1–DS8`: 5 each) |
| **Total Duration** | $38,187.6\text{ seconds}$ ($\sim 10.6\text{ hours}$ of multi-channel time series) |
| **Sampling Frequency ($f_s$)** | $100.0\text{ Hz}$ (resampled from $400\text{ Hz}$; Nyquist $= 50.0\text{ Hz}$) |
| **Active Channels Selected** | 16 accelerometer channels: 12 vertical ($z$-axis) + 4 transverse ($y$-axis) |
| **Excitation Modes** | 40 Sine-Sweep (`SM`) runs; 10 Broadband Noise (`NM`) runs |
| **Shaker Positions** | 20 Position P1 (mid-span); 30 Position P2 (quarter-span) |
| **Window Length** | $5.0\text{ seconds}$ ($500\text{ samples}$ per window at $100\text{ Hz}$) |

The 16 selected accelerometer channels (Table 4.2) provide spatial coverage across the north and south bridge walls at deck and top-girder levels.

| Axis | Count | Channel Identifiers |
| :--- | :---: | :--- |
| **Vertical ($Z$-axis)** | 12 | `AG01-z`, `AG03-z`, `AG04-z`, `AG05-z`, `AG06-z`, `AG07-z`, `AG11-z`, `AG12-z`, `AG13-z`, `AG14-z`, `AG15-z`, `AG17-z` |
| **Transverse ($Y$-axis)** | 4 | `AG01-y`, `AG05-y`, `AG07-y`, `AG14-y` |

For binary damage detection:
* **Class 0 — Undamaged / Healthy (`UDS`, 10 runs):** Includes quiet sine-sweep baseline runs (`SM`) and dynamic ambient + live train-crossing runs (`NM`).
* **Class 1 — Damaged (`DS1–DS8`, 40 runs):** Eight progressively severe artificial damage states spanning local secondary deck/cross-beam alterations (`DS1–DS3`), clamped expansion bearing (`DS4`), and primary truss diagonal/chord severance and pier settlement (`DS5–DS8`).

### 4.2 Signal Conditioning Pipeline

Implemented in [`signal_preprocessing.py`](../04_Implementation/source/src/preprocessing/signal_preprocessing.py), raw multi-channel signals undergo three deterministic steps:
1. **Zero-Phase Bandpass Filtering:** A 4th-order digital Butterworth bandpass filter applied via `scipy.signal.sosfiltfilt` removes DC offset, thermal drift, and high-frequency aliasing noise.
   * *Implementation Note:* While early summary documents mention $0.5\text{–}40.0\text{ Hz}$, the actual implementation in `signal_preprocessing.py` and `data_loader.py` uses `lowcut=0.5 Hz` and `highcut=45.0 Hz` (`order=4`). All cached feature matrices and experimental results correspond to the $0.5\text{–}45.0\text{ Hz}$ pipeline.
2. **Transient Edge Trimming:** $1.0\text{ second}$ ($100\text{ samples}$) is trimmed from both the start and end of each physical run to eliminate filter boundary transients.
3. **Temporal Window Segmentation:** Each run is segmented into $5.0\text{-second}$ windows ($500\text{ samples} \times 16\text{ channels}$) without ever spanning across physical run boundaries:
   * **Training runs:** $50\%$ overlap stride ($2.5\text{ s}$ step, $250\text{ samples}$).
   * **Held-out test runs:** $0\%$ overlap ($5.0\text{ s}$ step, $500\text{ samples}$).

### 4.3 288-Dimensional Domain Feature Engineering

Implemented in [`feature_extraction.py`](../04_Implementation/source/src/preprocessing/feature_extraction.py), **18 domain-engineered features** are extracted per channel ($18 \times 16 = 288$ features per window), with $\epsilon = 10^{-12}$ numerical stability guards (Table 4.3). Full mathematical definitions are provided in Appendix A.

| Category | Count / Ch | Features |
| :--- | :---: | :--- |
| **Time-Domain Statistical Moments** | 8 | Mean ($\mu$), Standard Deviation ($\sigma$), RMS, Variance ($\sigma^2$), Skewness, Excess Kurtosis, Peak Amplitude ($\max|x|$), Peak-to-Peak Range |
| **Waveform & Impulse Indicators** | 4 | Crest Factor, Shape Factor, Impulse Factor, Clearance Factor |
| **Frequency-Domain Spectral (PSD)** | 6 | Dominant Frequency, Spectral Centroid, Spectral Spread, Total Spectral Energy, Band Energy Ratio ($[0,10\text{ Hz}]$ vs. $(10,30\text{ Hz}]$), Spectral Entropy |

### 4.4 Locked Protocol B Partition and Zero-Leakage Scaling

To eliminate temporal autocorrelation leakage observed under random window-level splitting (**Protocol A**), all experiments enforce **Protocol B** (strict physical run-disjoint partitioning), summarized in Table 4.4.

| Partition | Physical Runs | Window Stride | Total Windows | Healthy (Class 0) | Damaged (Class 1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Training** | 40 (`8` UDS, `32` DS1–DS8) | 50% overlap ($2.5\text{ s}$) | **10,932** | 2,104 (19.25%) | 8,828 (80.75%) |
| **Held-Out Test** | 10 (`2` UDS, `8` DS1–DS8) | 0% overlap ($5.0\text{ s}$) | **1,370** | 313 (22.85%) | 1,057 (77.15%) |

* **Zero Run Overlap:** $\text{Train Runs} \cap \text{Test Runs} = \emptyset$.
* **Leakage-Free Standardization:** `StandardScaler` (`scikit-learn`) is fitted **exclusively** on the $10,932$ training windows (`scaler_protocol_b.joblib`) and applied to transform the $1,370$ test windows.

### 4.5 Model Configurations and Evaluation Framework

All models are evaluated identically via [`src/evaluation/metrics.py`](../04_Implementation/source/src/evaluation/metrics.py) and [`src/train_comparative.py`](../04_Implementation/source/src/train_comparative.py). Table 4.5 lists the exact model configurations verified from the source code.

| Model | Role | Key Hyperparameters |
| :--- | :--- | :--- |
| **`RandomForest_ClassBalanced`** | **Primary Research Model** | `n_estimators=300`, `max_depth=None`, `min_samples_leaf=1`, `max_features='sqrt'`, `class_weight='balanced'`, plus `class_balanced` sample weights, `random_state=42`. |
| **`RandomForest_RunBalanced`** | Supplementary Baseline | Same tree architecture, with sample weights inversely proportional to class frequency and physical run window count. |
| **`SVM_RBF`** | Comparative Model 1 | `Pipeline([('scaler', StandardScaler()), ('svm', SVC(C=1.0, kernel='rbf', gamma='scale', class_weight='balanced', random_state=42))])`. |
| **`XGBoost`** | Comparative Model 2 | `XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0, tree_method='hist', scale_pos_weight=None, random_state=42)`. |

**Class-Weighting Asymmetry Note:** As documented in [`MODEL_COMPARISON_METHODOLOGY_NOTES.md`](../05_Experimental_Results/MODEL_COMPARISON_METHODOLOGY_NOTES.md), `RandomForest_ClassBalanced` and `SVM_RBF` explicitly upweight the minority Healthy class, whereas `XGBoost` trains unweighted (`scale_pos_weight=None`). This asymmetry is explicitly accounted for when interpreting Accuracy, Healthy Recall, and False Positive Rate.

**Supplementary Phase 5 Studies:** To test whether tuning or training-set balancing could reduce Healthy FPR without altering Protocol B, two training-only studies were conducted using 5-fold `StratifiedGroupKFold` on the 40 training runs: (1) `RandomizedSearchCV` (40 candidates, 200 fits) and (2) a training-only dataset adjustment ablation (1:1 random undersampling, confounder-matched undersampling across $4,208$ windows, SMOTE 1:1 oversampling, and CV out-of-fold threshold calibration at `th = 0.41`).

---

## CHAPTER 5: SYSTEM DESIGN AND IMPLEMENTATION

### 5.1 Decoupled Two-Tier Digital Twin Architecture

The implemented Cloud-Based Digital Twin prototype (`06_Digital_Twin_Prototype/`) adopts a clean, decoupled two-tier microservice architecture separating machine-learning inference from client-side visualization:

```text
┌────────────────────────────────────────────────────────────────────────┐
│  HBTA Physical Sensor Recordings (Protocol B Held-Out Test Cache)      │
│  • 10 Independent Test Runs | 1,370 Windows | 16 Sensors × 500 Samples │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ Recorded-Window Telemetry Replay
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│  Tier 1: FastAPI Model Serving Microservice (backend/main.py)          │
│  • Primary Model: rf_reproduced_protocol_b_cb.joblib (300 Estimators)  │
│  • Preprocessing: scaler_protocol_b.joblib (40 Training Runs Only)     │
│  • Ingests 288-dim feature vectors; computes class probabilities       │
│  • REST Endpoints: /api/health, /api/runs, /api/playback, /api/predict │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ JSON REST API (CORS Enabled)
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│  Tier 2: React Interactive Monitoring Dashboard (frontend/)            │
│  • Vite + React 18 + Tailwind CSS 3 (Hardware-accelerated Canvas)      │
│  • Playback Engine (Play, Pause, Step, 0.5x–5.0x Variable Speed)       │
│  • Live 16-Channel Waveform Plotter & Prediction Verdict Panel         │
│  • Research Ground-Truth Audit Card (TN, TP, False Alarm, Missed)      │
│  • Streaming Cumulative Majority-Vote Run Diagnosis & Benchmark Modal  │
└────────────────────────────────────────────────────────────────────────┘
```

### 5.2 Backend Microservice and Artifact Contracts

The backend is implemented in Python using **FastAPI**, **Uvicorn**, **Pydantic**, **scikit-learn**, and **joblib** (`06_Digital_Twin_Prototype/backend/main.py`):

* **Locked Model Artifact:** `models/rf_reproduced_protocol_b_cb.joblib` ($40.58\text{ MB}$ with header; $38.71\text{ MB}$ benchmarked in Phase 3), containing `RandomForestClassifier` (`n_estimators=300`, `max_features='sqrt'`, `random_state=42`, 288 input features, classes `[0, 1]`).
* **Training-Only Scaler:** `scaler_protocol_b.joblib`, fitted exclusively on the $10,932$ Protocol B training windows ($\max|\Delta\mu| = 0.0$, $\max|\Delta\sigma| = 0.0$ against Phase 2/3 training scalers).
* **Held-Out Telemetry Cache:** `protocol_b_test_telemetry.npz`, storing all $1,370$ held-out test windows (`(1370, 16, 500)` raw acceleration waveforms and `(1370, 288)` pre-extracted feature vectors) alongside `run_ids`, `binary_labels`, `damage_states`, `train_passing`, and `feature_names`.

Table 5.1 summarizes the implemented REST API endpoints.

| Method | Endpoint | Input / Parameters | Output / Responsibility |
| :---: | :--- | :--- | :--- |
| `GET` | `/api/health` | None | Service health status, model parameters, feature count (288), timestamp. |
| `GET` | `/api/runs` | None | Metadata for all 10 held-out Protocol B test runs. |
| `GET` | `/api/runs/{run_id}/windows` | `run_id: str` | Window count, duration, and indices for the requested physical run. |
| `GET` | `/api/playback/{run_id}/{window_idx}` | `run_id: str`, `window_idx: int` | 16-channel raw waveforms, 288 features, live RF prediction, and ground-truth audit metadata. |
| `POST` | `/api/predict` | `{"features": [288 floats]}` | Validates 288-D vector, applies `StandardScaler`, returns prediction, probabilities, and latency. |
| `GET` | `/api/metrics` | None | Verified historical Protocol B benchmark metrics. |

Predictions map $\hat{y} = 0$ to `HEALTHY` and $\hat{y} = 1$ to `INSPECTION REQUIRED`. Every API response includes an explicit academic disclaimer stating that outputs are data-driven indicators for dissertation prototyping rather than structural engineering safety certifications.

### 5.3 Frontend Monitoring Dashboard

The frontend (`06_Digital_Twin_Prototype/frontend/`) is built with **React 18**, **Vite**, and **Tailwind CSS**, comprising seven modular UI components:
1. `Header.jsx`: Displays live backend connectivity status, per-window inference latency, and a trigger for the benchmark modal.
2. `RunSelector.jsx`: Enables selection across all 10 held-out Protocol B runs (`MVS_P1_UDS_SM_Z_01`, `MVS_P2_UDS_NM_Z_02`, and `DS1–DS8`).
3. `PlaybackControls.jsx`: Provides Play/Pause, Step Forward/Backward, Reset, timeline scrubbing, and variable playback speeds ($0.5\times, 1.0\times, 2.0\times, 5.0\times$).
4. `WaveformChart.jsx`: Hardware-accelerated HTML5 Canvas plotting 500-sample waveforms across 16 channels with location presets (Mid-Span, Pier South, Pier North, Transverse).
5. `PredictionPanel.jsx`: Displays the live RF verdict, class probability bars, inference latency, and an isolated ground-truth audit card (TN, TP, False Alarm, Missed Detection).
6. `CumulativeStats.jsx`: Aggregates streaming window verdicts across a run and computes a run-level majority-vote diagnosis.
7. `BenchmarkModal.jsx`: Presents Protocol B methodology details and frozen comparative metrics.

### 5.4 Automated Verification and Quality Gates

The prototype was verified end-to-end via `tests/test_phase5_prototype.py` (11 `unittest` methods validating 12 quality gates) and a production frontend build (`npm run build`), as documented in [`Final_Validation_Report.md`](../07_Project_Status/Final_Validation_Report.md). All 11 test cases passed in $6.850\text{ s}$ (`test_07_and_08_reproduce_confusion_matrix_and_accuracy` consolidates Gates 7 and 8), reproducing the exact historical confusion matrix `[[50, 263], [103, 954]]`, $73.2847\%$ accuracy ($1,004/1,370$), and $52.6821\%$ Macro-F1 with $0.0000\%$ discrepancy (Table 5.2).

| Gate # | Verification Objective | Test Method | Status |
| :---: | :--- | :--- | :---: |
| 1 | Model artifact integrity & parameter match | `test_01_backend_loads_correct_random_forest_artifact` | **PASSED** |
| 2 | `StandardScaler` matches training procedure | `test_02_preprocessing_scaler_matches_training_procedure` | **PASSED** |
| 3 | Feature ordering matches 288 training names | `test_03_feature_ordering_matches_288_training_feature_names` | **PASSED** |
| 4 | Exactly 1,370 held-out test windows selected | `test_04_exactly_1370_held_out_windows_selected` | **PASSED** |
| 5 | All 10 physical runs represented accurately | `test_05_all_10_physical_runs_represented_with_correct_counts` | **PASSED** |
| 6 | Raw waveform corresponds to pre-extracted features | `test_06_raw_waveform_corresponds_to_preextracted_features` | **PASSED** |
| 7–8 | Confusion matrix `[[50, 263], [103, 954]]` & metrics match | `test_07_and_08_reproduce_confusion_matrix_and_accuracy` | **PASSED** |
| 9 | Zero test data used in preprocessing fitting | `test_09_zero_test_data_used_in_preprocessing` | **PASSED** |
| 10 | Playback works for healthy and damaged runs | `test_10_playback_works_for_healthy_and_damaged_runs` | **PASSED** |
| 11 | Frontend schema compatibility & contract | `test_11_schema_compatibility_with_frontend` | **PASSED** |
| 12 | Input validation & dimension guards | `test_12_input_validation_and_error_handling` | **PASSED** |

---

## CHAPTER 6: EXPERIMENTAL RESULTS, ANALYSIS AND DISCUSSION

### 6.1 Comparative Classification and Efficiency Results (Protocol B)

All models were evaluated on the locked Protocol B held-out test partition ($N = 1,370$ non-overlapping windows across 10 physical runs: $313$ Healthy [$22.85\%$], $1,057$ Damaged [$77.15\%$]). Table 6.1 presents the master comparative matrix from [`comparative_summary_table.csv`](../05_Experimental_Results/Evaluation_Metrics/phase3_comparative/comparative_summary_table.csv).

| Metric | `RandomForest_ClassBalanced` *(Primary)* | `SVM_RBF` *(Comp 1)* | `XGBoost` *(Comp 2)* | `RandomForest_RunBalanced` *(Supp)* |
| :--- | :---: | :---: | :---: | :---: |
| **Global Accuracy** | 73.28% | 61.97% | **78.61%** | 72.92% |
| **Macro-Precision** | 55.53% | 54.06% | **72.44%** | 54.08% |
| **Macro-Recall** | 53.11% | 55.23% | **55.67%** | 52.20% |
| **Macro-F1** | 52.68% | 53.63% | **54.94%** | 51.45% |
| **Weighted-F1** | 69.64% | 64.31% | **72.68%** | 68.98% |
| **Healthy Recall (TNR)** | 15.97% (`50/313`) | **42.81%** (`134/313`) | 13.42% (`42/313`) | 14.06% (`44/313`) |
| **Healthy FPR (False Alarm)** | 84.03% (`263/313`) | **57.19%** (`179/313`) | 86.58% (`271/313`) | 85.94% (`269/313`) |
| **Damaged Recall (TPR)** | 90.26% (`954/1,057`) | 67.64% (`715/1,057`) | **97.92%** (`1,035/1,057`) | 90.35% (`955/1,057`) |
| **Damaged FNR (Miss Rate)** | 9.74% (`103/1,057`) | 32.36% (`342/1,057`) | **2.08%** (`22/1,057`) | 9.65% (`102/1,057`) |
| **ROC-AUC** | 0.4521 | **0.5848** | 0.5216 | 0.4507 |
| **PR-AUC** | 0.7622 | **0.8196** | 0.7889 | 0.7599 |
| **Serialized Model Size** | 38.71 MB | 18.10 MB | **0.17 MB** | 39.66 MB |
| **Pipeline Latency (Median)** | 35.47 ms | 1.71 ms | **0.36 ms** | 35.48 ms |

### 6.2 Macro-F1 Parity, Accuracy Paradox, and Class-Weighting Effects

Three key observations emerge from Table 6.1:
1. **Macro-F1 Parity:** Despite distinct algorithmic paradigms (bagging, kernel margin, gradient boosting), `RandomForest_ClassBalanced` ($52.68\%$), `SVM_RBF` ($53.63\%$), and `XGBoost` ($54.94\%$) converge within a narrow $2.26$ percentage-point Macro-F1 band, indicating a shared discriminative boundary on the 288-D global/spectral feature space under cross-run shift.
2. **The Accuracy Paradox:** Global accuracy is inflated by the $77.15\%$ damaged test prevalence. Tree ensembles predict `Damaged` aggressively ($88.8\%$ of test windows for RF, $95.3\%$ for XGBoost), yielding high Damaged Recall ($90.26\%$–$97.92\%$) alongside severe Healthy FPR ($84.03\%$–$86.58\%$). As noted in Section 4.5, XGBoost's unweighted training (`scale_pos_weight=None`) amplifies this majority-class preference, whereas SVM's `class_weight='balanced'` shifts the boundary toward Healthy, achieving the highest Healthy TNR ($42.81\%$) and ROC-AUC ($0.5848$).
3. **Leakage Paradox (Protocol A vs. Protocol B):** Whereas random window-level splitting (Protocol A) inflates accuracy above $95\%$ due to temporal autocorrelation across adjacent 5-second windows, Protocol B reveals true out-of-distribution generalization ($73.28\%$ RF).

### 6.3 Physical-Run Error Dissection and the DS4 Clamped-Bearing Anomaly

Table 6.2 details window-level predictions and run-level majority-vote outcomes for `RandomForest_ClassBalanced` across all 10 held-out runs (verified from [`per_run_error_metrics.csv`](../05_Experimental_Results/Evaluation_Metrics/phase4_interpretation/task_4_1/per_run_error_metrics.csv) and [`Final_Validation_Report.md`](../07_Project_Status/Final_Validation_Report.md)).

| Run Identifier | True State | Operational Context | $N$ | Pred Healthy | Pred Damaged | Window Acc. | Majority Verdict |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `MVS_P1_UDS_SM_Z_01` | Healthy | Quiet Sine-Sweep P1 | 124 | 38 | **86** | 30.65% | **Damaged (FP)** |
| `MVS_P2_UDS_NM_Z_02` | Healthy | Ambient + Train Crossing P2 | 189 | 12 | **177** | 6.35% | **Damaged (FP)** |
| `MVS_P1_DS1_SM_Y_01` | Damaged | Local Cross-Beam Unbolting | 124 | 16 | **108** | 87.10% | Damaged (TP) |
| `MVS_P2_DS2_SM_Z_01` | Damaged | Stringer Joint Disconnection | 124 | 1 | **123** | 99.19% | Damaged (TP) |
| `MVS_P1_DS3_SM_Z_01` | Damaged | Local Stringer Unbolting | 124 | 10 | **114** | 91.94% | Damaged (TP) |
| `MVS_P2_DS4_SM_Y_01` | Damaged | Clamped Expansion Bearing | 124 | 62 | 62 | 50.00% | **Tie $\rightarrow$ Healthy (FN)** |
| `MVS_P1_DS5_SM_Y_01` | Damaged | Primary Diagonal Severance | 123 | 1 | **122** | 99.19% | Damaged (TP) |
| `MVS_P2_DS6_NM_Z_01` | Damaged | Primary Diagonal + Train Traffic | 190 | 5 | **185** | 97.37% | Damaged (TP) |
| `MVS_P1_DS7_SM_Z_01` | Damaged | Complete Chord Severance | 124 | 0 | **124** | 100.00% | Damaged (TP) |
| `MVS_P2_DS8_SM_Z_01` | Damaged | Pier Settlement Anomaly | 124 | 8 | **116** | 93.55% | Damaged (TP) |

* **DS4 Clamped-Bearing Anomaly:** Run `MVS_P2_DS4_SM_Y_01` accounts for **$60.19\%$ of RF false negatives** ($62/103$) and **$72.73\%$ of XGBoost false negatives** ($16/22$). Clamping the expansion bearing stiffened the joint, suppressing lateral vibration energy below intact baseline levels and causing models to misclassify it as healthy.
* **Run-Level Majority Voting Finding:** Uncalibrated majority voting ($\tau = 0.5$) achieves **$70.0\%$ run accuracy** ($7/10$ runs): 7 damaged runs are correctly flagged, DS4 ties at $62$ vs. $62$ (resolving to Healthy), and **both** healthy runs are false-alarmed. Thus, simple majority voting does not suppress operational false alarms.

### 6.4 Operational Confounders and Structural Severity Hierarchy

Table 6.3 summarizes performance across operational traffic conditions and structural damage severity tiers (verified from [`operational_condition_metrics.csv`](../05_Experimental_Results/Evaluation_Metrics/phase4_interpretation/task_4_2/operational_condition_metrics.csv) and [`severity_tier_metrics.csv`](../05_Experimental_Results/Evaluation_Metrics/phase4_interpretation/task_4_2/severity_tier_metrics.csv)).

| Slice / Condition | RF (`ClassBalanced`) | SVM (`RBF`) | XGBoost |
| :--- | :---: | :---: | :---: |
| **Quiet Healthy (`MVS_P1_UDS_SM_Z_01`) FPR** | 69.35% (`86/124`) | **24.19%** (`30/124`) | 72.58% (`90/124`) |
| **Train-Crossing Healthy (`MVS_P2_UDS_NM_Z_02`) FPR** | 93.65% (`177/189`) | **78.84%** (`149/189`) | 95.77% (`181/189`) |
| **Local Damage (`DS1–DS4`, $N=496$) FNR** | 17.94% (`89/496`) | 40.12% (`199/496`) | **3.43%** (`17/496`) |
| **Global Primary Truss (`DS5–DS8`, $N=561$) FNR** | 2.50% (`14/561`) | 25.49% (`143/561`) | **0.89%** (`5/561`) |

* **Operational Confounder Impact:** Live train crossing elevates RF Healthy FPR from $69.35\%$ to $93.65\%$ (note that the two healthy test runs also co-vary in excitation mode and shaker position).
* **Severity Gradient:** RF miss rate drops by **$>7.2\times$** from local secondary deck damage (`DS1–DS4`: $17.94\%$ FNR) to primary truss severance (`DS5–DS8`: $2.50\%$ FNR).

### 6.5 Tri-Method Explainability and SVM RKHS Margin Geometry

Tri-method feature attribution (Gini Impurity, TreeSHAP, and Permutation Feature Importance) across the 288 features reveals strong physical alignment:
* **Transverse ($Y$-Axis) Primacy:** Although transverse sensors represent $25\%$ of channels ($4/16$), they command **$36.60\%$ of total Gini importance** (`AG01-y`: $12.91\%$, `AG07-y`: $10.35\%$, `AG05-y`: $7.72\%$, `AG14-y`: $5.63\%$) and occupy 5 of the top 6 cross-method consensus ranks, led by `AG05-y_spectral_spread` (Consensus Rank 1: Gini Rank 4, SHAP Rank 2, PFI Macro-F1 Rank 3).
* **Spectral Feature Primacy:** The 6 frequency-domain spectral feature types account for **$45.93\%$ of total Gini reliance** (`spectral_spread` $11.50\%$, `spectral_centroid` $8.78\%$, `spectral_entropy` $8.51\%$, `band_energy_ratio` $8.18\%$, `total_energy` $5.31\%$, `dominant_freq` $3.65\%$).
* **SVM RKHS Margin Geometry:** `SVM_RBF` relies on $8,162$ support vectors ($74.66\%$ of $10,932$ training windows). Its continuous decision scores average $+0.3382$ on Damaged windows versus $+0.0824$ on Healthy windows (a $+0.256$ mean margin gap), explaining its superior threshold-free ranking (ROC-AUC $= 0.5848$, PR-AUC $= 0.8196$).

### 6.6 Supplementary Phase 5 RF Optimization and Dataset Adjustment Ablation

To verify whether hyperparameter tuning or training-set balancing could resolve RF's $84.03\%$ Healthy FPR without altering Protocol B, two training-only studies were executed using 5-fold `StratifiedGroupKFold` on the 40 training runs and evaluated once on the $1,370$ held-out test windows (Table 6.5; [`comparison_with_baseline.md`](../05_Experimental_Results/phase5_rf_optimization/comparison_with_baseline.md)).

| Configuration | Accuracy | Macro-F1 | Healthy Recall (TNR) | Damaged Recall (TPR) | Healthy FPR | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original RF Baseline (`ClassBalanced`)** | **73.28%** | 52.68% | 15.97% | **90.26%** | 84.03% | **0.4521** |
| **Optimized RF (`RandomizedSearchCV`)** | 73.21% | **52.79%** | 16.29% | 90.07% | 83.71% | 0.4484 |
| **Confounder-Matched Undersampling (`th=0.50`)** | 55.26% | 46.84% | **33.87%** | 61.59% | **66.13%** | 0.4284 |
| **Confounder-Matched + OOF `th=0.41`** | 67.81% | 52.19% | 23.32% | 80.98% | 76.68% | 0.4284 |

* **Hyperparameter Optimization:** `RandomizedSearchCV` (40 candidates, 200 fits; best CV Macro-F1 $= 48.25\% \pm 6.16\%$) yielded a negligible $+0.11\text{ pp}$ test Macro-F1 change (`73.21%` accuracy, `16.29%` Healthy TNR).
* **Dataset Adjustment Ablation:** Confounder-matched undersampling ($4,208$ balanced `quiet`/`train_passing` windows) doubled test Healthy TNR to $33.87\%$ (`th=0.50`), but reduced Damaged Recall from $90.26\%$ to $61.59\%$ ($406$ missed damaged windows vs. $103$). Because missing $38.4\%$ of damaged windows poses an unacceptable structural safety risk, the **original `RandomForest_ClassBalanced` model is retained** as the primary Digital Twin model.

### 6.7 Telemetry Pipeline Latency and Real-Time Feasibility

Table 6.6 reconciles the in-memory prototype timing (`1.42 ± 0.18 ms` / `1.48 ms` static `/api/metrics`) with the harmonized multi-threaded benchmark (`35.47 ms` median pipeline latency in `harmonized_latency_benchmarks.json`), as audited in [`Final_Validation_Report.md`](../07_Project_Status/Final_Validation_Report.md).

| Pipeline Stage | Operation | Measured Execution Time |
| :--- | :--- | :---: |
| 1. Signal Buffering | 16 channels $\times 100\text{ Hz} \times 5.0\text{ s}$ | $5,000\text{ ms}$ (physical arrival interval) |
| 2. Preprocessing & Features | Butterworth bandpass + 288-D extraction | $12.5\text{–}24.8\text{ ms}$ |
| 3. In-Memory ML Inference | `StandardScaler` + RF (300 trees) | $35.47\text{ ms}$ (multi-threaded median) / $\sim 175\text{ ms}$ (single-thread) |
| 4. Network & Serialization | JSON payload + local HTTP round-trip | $3\text{–}7\text{ ms}$ |
| 5. Dashboard Rendering | 60 FPS HTML5 Canvas redraw | $\sim 16.6\text{ ms}$ |

Total end-to-end computation consumes $< 250\text{ ms}$ per $5,000\text{ ms}$ window arrival interval, leaving a **$> 95\%$ computational idle margin** for real-time streaming.

---

## CHAPTER 7: CONCLUSION, LIMITATIONS AND FUTURE WORK

### 7.1 Conclusion

This dissertation investigated conventional, physically explainable machine learning—centered on **Random Forest**—for vibration-based Structural Health Monitoring within a Cloud-Based Digital Twin prototype on the full-scale **Hell Bridge Test Arena (HBTA)** dataset. Enforcing the run-disjoint **Protocol B** partition exposed the temporal data leakage inherent in random window-level splits, establishing an honest out-of-distribution benchmark ($73.28\%$ accuracy, $52.68\%$ Macro-F1, $90.26\%$ Damaged Recall for `RandomForest_ClassBalanced`). Comparative evaluation against `SVM_RBF` and `XGBoost` revealed Macro-F1 parity ($52.68\%$–$54.94\%$) across algorithms, while Phase 4 error dissection and tri-method XAI uncovered the DS4 clamped-bearing stiffness anomaly, quantified operational train-crossing false alarms, and demonstrated the primacy of transverse ($Y$-axis) and spectral features. Finally, the decoupled FastAPI + React Digital Twin prototype was implemented and verified across 12 automated quality gates with $0.0000\%$ metric discrepancy.

### 7.2 Limitations

To preserve academic rigor, the following limitations are explicitly acknowledged:
1. **Single Held-Out Run per Condition:** The Protocol B test set contains $N = 1$ physical run per structural state, and operational mode (`train_passing`), excitation (`mvs_mode`), and shaker position (`mvs_position`) are confounded across the two healthy test runs.
2. **High Healthy False-Alarm Rate:** Both `RandomForest_ClassBalanced` ($84.03\%$ window FPR) and uncalibrated run-level majority voting ($100\%$ run FPR across the 2 healthy test runs) trigger false alarms under operational distribution shifts.
3. **Training-Only Balancing Trade-Off:** As shown in Section 6.6, confounder-matched undersampling improves Healthy TNR only at the expense of severe Damaged Recall loss ($90.26\% \rightarrow 61.59\%$).
4. **Prototype Scope Boundaries:** The Digital Twin prototype performs recorded-window telemetry replay rather than live IoT DAQ hardware acquisition, and does not include 3D CAD rendering or finite-element stress simulation.
5. **Abstract Scope Alignment:** The approved abstract (`Abstract.pdf`) lists KNN as a comparator; KNN was formally excluded due to $O(N \cdot D)$ inference latency, and a proposed wording update awaits Project Guide approval.

### 7.3 Future Work (Proposed Extensions)

The following directions are proposed as **future work** beyond the current implemented scope:
1. **Operational-Mode Gating and Calibrated Evidence Accumulation:** Integrating a dedicated train-passage detector or Bayesian temporal evidence accumulation to suppress operational false alarms on healthy structures without sacrificing damage sensitivity.
2. **Live IoT DAQ and Cloud Deployment:** Connecting the FastAPI microservice to live edge accelerometer streams (e.g., MQTT/OPC-UA) and deploying containerized services to cloud infrastructure.
3. **Physics-Informed and Cross-Bridge Generalization:** Exploring physics-informed features or domain adaptation across multiple bridge structures (e.g., Z24, S101) to overcome single-structure overfitting.

---

## REFERENCES

> **[CITATION VERIFICATION NOTE]:** *All references below are compiled strictly from [`02_Literature_Review/Literature_Review.md`](../02_Literature_Review/Literature_Review.md) and [`02_Literature_Review/References.md`](../02_Literature_Review/References.md). Missing bibliographic fields (e.g., volume, issue, page numbers, full author lists) and minor author-initial discrepancies between source notes are explicitly marked `[INCOMPLETE — REVIEW REQUIRED]` for author verification prior to final submission. No bibliographic metadata has been fabricated.*

1. **Dang, H. V., Tatipamula, M., & Nguyen, H. X. (2022).** Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning. *IEEE Transactions on Industrial Informatics*, 18(6), 3820–3830. DOI: `https://doi.org/10.1109/TII.2021.3115119` *(Note: `References.md` lists year as `2021/2022`; `Literature_Review.md` lists `2022`, vol. `18(6)`, pp. `3820–3830`.)*

2. **Svendsen, M. N. / B. T., Frøseth, G. T., Øiseth, O., & Rønnquist, A. (2022).** A Data-Based Structural Health Monitoring Approach for Damage Detection in Steel Bridges Using Experimental Data. *Journal of Civil Structural Health Monitoring*. DOI: `https://doi.org/10.1007/s13349-021-00530-8` **`[INCOMPLETE — REVIEW REQUIRED: Verify first author initials (M. N. in Literature_Review.md vs. B. T. in References.md), journal name, volume, issue, and page numbers.]`**

3. **Giglioni, V., et al. (2022).** Deep Neural Networks for Unsupervised Damage Detection on the Z24 Bridge. Source URL in `References.md`: `https://www.scipedia.com/wd/images/1/18/Draft_Sanchez_Pinedo_9774902651344_paper.pdf` **`[INCOMPLETE — REVIEW REQUIRED: Missing full author list, publication venue/conference/journal, volume, and page numbers.]`**

4. **Eltouny, K., et al. (2023).** Unsupervised Learning Methods for Data-Driven Vibration-Based Structural Health Monitoring: A Review. *Sensors*. DOI: `https://doi.org/10.3390/s23063290` **`[INCOMPLETE — REVIEW REQUIRED: Missing full author list, volume (23), issue (6), and article/page number (3290) confirmation.]`**

5. **Abdrabo, M. / F. (2024).** Application of Online Anomaly Detection Using One-Class Classification to the Z24 Bridge. *Sensors*. DOI: `https://doi.org/10.3390/s24237866` **`[INCOMPLETE — REVIEW REQUIRED: Verify author initial (M. in Literature_Review.md vs. F. in References.md), volume, issue, and article/page numbers.]`**

6. **Impraimakis, M., & Palkanoglou, E. / A. (2025).** A Generative Adversarial Network Optimization Method for Damage Detection and Digital Twinning by Deep AI Fault Learning: Z24 Bridge Structural Health Monitoring Benchmark Validation. *Structural and Multidisciplinary Optimization*. DOI: `https://doi.org/10.1007/s00158-025-04162-0` **`[INCOMPLETE — REVIEW REQUIRED: Verify second author initial (E. in Literature_Review.md vs. A. in References.md), volume, issue, and page numbers.]`**

7. **Sinden, R. / K., & Jiménez-Rios, A. (2026).** Synthetic Data Generation for the Prototyping of Bridge Damage Detection Algorithms. University of Bath Research Record: `https://researchportal.bath.ac.uk/en/publications/synthetic-data-generation-for-the-prototyping-of-bridge-damage-de/` **`[INCOMPLETE — REVIEW REQUIRED: Verify first author initial (R. in Literature_Review.md vs. K. in References.md) and formal publication venue/DOI if published.]`**

*(Note: `Final_Validation_Report.md` also suggests citing foundational algorithm/SHM references such as Breiman (2001) for Random Forest, Chen & Guestrin (2016) for XGBoost, and Farrar & Worden (2012) for SHM; these are listed in `UNRESOLVED_ITEMS.md` for optional addition by the author with verified bibliographic details.)*

---

## APPENDICES

### Appendix A: Experimental Configurations and Mathematical Feature Formulations

#### A.1 Signal Conditioning & Feature Extraction Configuration
* **Sampling Frequency ($f_s$):** $100.0\text{ Hz}$
* **Bandpass Filter:** 4th-order zero-phase Butterworth (`scipy.signal.sosfiltfilt`), `lowcut=0.5 Hz`, `highcut=45.0 Hz` (implementation default in `signal_preprocessing.py` and `data_loader.py`).
* **Edge Trim:** $1.0\text{ s}$ ($100$ samples) removed from start and end of each physical run.
* **Windowing:** $5.0\text{ s}$ ($500$ samples); Training stride $= 250$ ($50\%$ overlap); Test stride $= 500$ ($0\%$ overlap).
* **Numerical Guard:** $\epsilon = 10^{-12}$.

#### A.2 Mathematical Formulations of the 18 Features per Channel
For a single-channel discrete acceleration window $x = \{x_1, x_2, \dots, x_N\}$ with $N = 500$ samples:

1. **Mean:** $\mu = \frac{1}{N}\sum_{i=1}^{N} x_i$
2. **Variance:** $\sigma^2 = \frac{1}{N}\sum_{i=1}^{N} (x_i - \mu)^2$
3. **Standard Deviation:** $\sigma = \sqrt{\max(0, \sigma^2)}$
4. **Root Mean Square (RMS):** $\text{RMS} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} x_i^2}$
5. **Skewness:** $\gamma_1 = \frac{\frac{1}{N}\sum_{i=1}^{N}(x_i - \mu)^3}{(\sigma^2 + \epsilon)^{3/2}}$
6. **Excess Kurtosis:** $\gamma_2 = \frac{\frac{1}{N}\sum_{i=1}^{N}(x_i - \mu)^4}{(\sigma^2)^2 + \epsilon} - 3$
7. **Peak Amplitude:** $x_{\text{peak}} = \max_i |x_i|$
8. **Peak-to-Peak Range:** $x_{\text{p2p}} = \max_i x_i - \min_i x_i$
9. **Crest Factor:** $\text{CF} = \frac{x_{\text{peak}}}{\text{RMS} + \epsilon}$
10. **Shape Factor:** $\text{SF} = \frac{\text{RMS}}{\frac{1}{N}\sum_{i=1}^{N}|x_i| + \epsilon}$
11. **Impulse Factor:** $\text{IF} = \frac{x_{\text{peak}}}{\frac{1}{N}\sum_{i=1}^{N}|x_i| + \epsilon}$
12. **Clearance Factor:** $\text{CLF} = \frac{x_{\text{peak}}}{\left(\frac{1}{N}\sum_{i=1}^{N}\sqrt{|x_i|}\right)^2 + \epsilon}$

For the single-sided Power Spectral Density $P(f_k) = \frac{|X(f_k)|^2}{N}$ via real FFT (`np.fft.rfft`), total energy $E_{\text{tot}} = \sum_k P(f_k)$, and normalized spectrum $p_k = \frac{P(f_k)}{E_{\text{tot}} + \epsilon}$:

13. **Dominant Frequency:** $f_{\text{dom}} = f_{\arg\max_k P(f_k)}$
14. **Spectral Centroid:** $f_c = \sum_k f_k \, p_k$
15. **Spectral Spread:** $\sigma_f = \sqrt{\max\!\left(0, \sum_k (f_k - f_c)^2 \, p_k\right)}$
16. **Total Spectral Energy:** $E_{\text{tot}} = \sum_k P(f_k)$
17. **Band Energy Ratio:** $\text{BER} = \frac{\sum_{0 \le f_k \le 10\text{ Hz}} P(f_k)}{\sum_{10 < f_k \le 30\text{ Hz}} P(f_k) + \epsilon}$
18. **Spectral Entropy:** $H_f = -\sum_k p_k \ln(p_k + \epsilon)$

---

### Appendix B: Additional Metrics, Per-Run Breakdown, and Confusion Matrices

#### B.1 Held-Out Test Confusion Matrices ($N = 1,370$ Windows)
Format: `[[TN, FP], [FN, TP]]` (Healthy $= 0$, Damaged $= 1$):
* **`RandomForest_ClassBalanced` (Primary):** `[[50, 263], [103, 954]]`
* **`SVM_RBF` (Comparator 1):** `[[134, 179], [342, 715]]`
* **`XGBoost` (Comparator 2):** `[[42, 271], [22, 1035]]`
* **`RandomForest_RunBalanced` (Supplementary):** `[[44, 269], [102, 955]]`
* **Optimized RF (`RandomizedSearchCV`):** `[[51, 262], [105, 952]]`
* **Confounder-Matched Undersampling (`th=0.50`):** `[[106, 207], [406, 651]]`
* **Confounder-Matched Undersampling (`OOF th=0.41`):** `[[73, 240], [201, 856]]`

#### B.2 5-Fold Grouped CV Results for Optimized RF (`StratifiedGroupKFold`, 40 Training Runs)
Best candidate (`n_estimators=300`, `max_depth=None`, `min_samples_split=5`, `min_samples_leaf=1`, `max_features='sqrt'`, `class_weight='balanced'`):
* **Macro-F1:** $48.25\% \pm 6.16\%$ (Folds: $58.57\%, 43.18\%, 45.67\%, 51.75\%, 42.06\%$)
* **Accuracy:** $74.69\% \pm 5.10\%$
* **Healthy Recall (TNR):** $9.95\% \pm 10.28\%$ ($0.41\%$ to $29.44\%$)
* **Damaged Recall (TPR):** $90.69\% \pm 6.20\%$
* **ROC-AUC:** $0.5039 \pm 0.1705$

---

### Appendix C: System Architecture and Data Flow

The end-to-end repository and runtime architecture is organized into modular components:
* **Data & Preprocessing:** [`04_Implementation/source/src/preprocessing/`](../04_Implementation/source/src/preprocessing/) (`signal_preprocessing.py`, `feature_extraction.py`, `data_loader.py`).
* **Models & Evaluation:** [`04_Implementation/source/src/models/`](../04_Implementation/source/src/models/) (`random_forest.py`, `svm_model.py`, `xgboost_model.py`, `validate_svm.py`, `validate_xgboost.py`) and [`04_Implementation/source/src/evaluation/metrics.py`](../04_Implementation/source/src/evaluation/metrics.py).
* **Prototype Backend:** [`06_Digital_Twin_Prototype/backend/main.py`](../06_Digital_Twin_Prototype/backend/main.py) serving `rf_reproduced_protocol_b_cb.joblib`, `scaler_protocol_b.joblib`, and `protocol_b_test_telemetry.npz`.
* **Prototype Frontend:** [`06_Digital_Twin_Prototype/frontend/src/`](../06_Digital_Twin_Prototype/frontend/src/) (`App.jsx` and 7 components).

---

### Appendix D: API Specifications and Digital Twin Prototype Details

* **Backend Launch:** `uvicorn main:app --host 127.0.0.1 --port 8000` (OpenAPI docs at `http://127.0.0.1:8000/docs`).
* **Frontend Launch:** `npm run dev` (Dashboard at `http://127.0.0.1:5173`; production build verified via `npm run build` in $3.40\text{ s}$).
* **Technology Stack:** Python 3.10+, FastAPI, Uvicorn, Pydantic, NumPy, SciPy, scikit-learn, XGBoost, joblib, React 18, Vite, Tailwind CSS, HTML5 Canvas.

---

### Appendix E: Implementation Screenshots and Figure Index

* **Digital Twin UI Screenshots:** `[PENDING AUTHOR CAPTURE]` — No live browser screenshots of the React dashboard (`http://127.0.0.1:5173`) are currently stored in `Guide_Submission/`. The author should capture screenshots of (1) the main waveform & prediction dashboard, (2) a healthy vs. damaged run playback state, and (3) the Benchmark Modal for inclusion in the final bound thesis.
* **Verified Experimental Figures:** All 38 experimental PNG figures are preserved in [`05_Experimental_Results/Figures/`](../05_Experimental_Results/Figures/) (`dataset_and_signals/`, `phase2_rf_baseline/`, `phase3_comparative/`, `phase4_interpretation/`) and [`05_Experimental_Results/phase5_rf_optimization/confusion_matrix.png`](../05_Experimental_Results/phase5_rf_optimization/confusion_matrix.png).
