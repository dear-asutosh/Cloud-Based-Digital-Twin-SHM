## Purpose of this note

This note records the literature and dataset reasoning behind the proposed dissertation direction. The aim is to move beyond a basic comparison of machine-learning algorithms and identify a practical research question that can be tested with public bridge-monitoring data.

The current implementation boundary is Python for data preparation and machine learning, with a React dashboard for presenting results. A full 3D digital twin, finite-element model development, Spring Boot backend, and physical IoT deployment are outside the current scope.

## 1. Research gaps considered

### A. Limited labelled damage data

In real bridge monitoring, healthy measurements are much easier to collect than measurements from known damaged conditions. Damage cases are rare, and repairs may happen soon after a defect is identified. This makes a fully supervised model trained on many examples of every damage type less representative of practical deployment.

**Why this gap matters:** We can systematically reduce the amount of labelled damage data available during training and measure how model performance changes. We can then test whether semi-supervised learning or self-training helps recover performance.

**Why it is achievable:** The Hell Bridge dataset has labelled structural states. We can simulate label scarcity by hiding a controlled proportion of training labels while keeping the test set untouched.

### B. Environmental and operational variability

Temperature, loading, excitation and other operating conditions can change vibration characteristics even when a bridge is undamaged. A detector may mistake these normal changes for damage.

**Why this gap matters:** A useful SHM system must distinguish structural changes from normal variability and keep false alarms low.

**Feasibility:** This is attractive, but the Hell Bridge dataset may not contain enough environmental metadata for a strong environmental-compensation study. The dataset's metadata must be inspected before selecting this as the main question.

### C. Cross-structure generalisation

A model trained on one bridge may not work well on another because structural properties, sensor layouts and excitation conditions differ.

**Why this gap matters:** Real deployment should not assume that a model trained on one structure transfers directly to another.

**Feasibility:** This is a valuable but more ambitious direction. It requires compatible datasets and careful handling of different sensor layouts and measurement formats.

### D. Model interpretability and uncertainty

A monitoring system should provide more than a damage label. It should help explain which features influenced a prediction and whether the model is uncertain.

**Why this gap matters:** This can make model outputs more useful to an engineer and help identify unreliable predictions.

**Feasibility:** Feature importance or SHAP can be added to the main experiment. Calibration or conformal prediction could be a later extension, rather than the central contribution.

### E. Leakage-resistant evaluation

Many vibration datasets contain repeated measurements or windows from the same experiment. If closely related windows appear in both training and test data, reported accuracy can be overly optimistic.

**Why this gap matters:** A credible experiment should split data by independent test, acquisition session or event wherever the dataset supports it, rather than randomly splitting highly related windows.

**Feasibility:** This should be part of the methodology regardless of the selected research gap.

## 2. Relevant literature

### 2.1 Dang, Tatipamula and Nguyen — 2021/2022

**Paper:** *Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning*.

**Dataset / method:** The paper presents a cloud-based digital-twin SHM framework, combining physical measurements, structural modelling and deep learning. The reference work reports approximately 92% accuracy in its damage-detection case study.

**What it contributes:** It demonstrates how cloud infrastructure and deep learning can be integrated for structural monitoring.

**Gap addressed:** Integration of structural measurements, a digital-twin framework and deep-learning-based damage detection.

**What remains relevant to our work:** Label availability, generalisation and the practical use of unsupervised or semi-supervised methods remain important challenges. Our project will focus on the ML evaluation rather than recreating its full digital-twin architecture.

IEEE paper / DOI

### 2.2 Svendsen et al. — 2022

**Paper:** *A Data-Based Structural Health Monitoring Approach for Damage Detection in Steel Bridges Using Experimental Data*.

**Dataset:** Hell Bridge Test Arena, a full-scale steel bridge test structure. The paper describes 10 structural conditions (two baseline conditions and eight damage states), 800 tests and 75 acceleration measurement channels. The sensors were sampled at 400 Hz and processed/resampled for analysis.

**Method:** Statistical time-series features, including autoregressive coefficients, were used with supervised machine-learning classifiers. The paper also compared supervised approaches with an unsupervised Mahalanobis-distance novelty detector.

**Key finding / contribution:** It provides experimental bridge data and compares the detectability of different imposed damage conditions using multiple learning approaches.

**Gap addressed:** It establishes a real experimental-data benchmark and directly compares supervised and unsupervised detection.

**What remains open for our proposed study:** The authors note that having labelled examples of both healthy and damaged conditions is an optimistic situation for operational bridges. The work is based on one test structure, so transfer to other bridges is not established. The paper gives us a strong baseline, but it also means that simply comparing supervised and unsupervised models on Hell Bridge would not be new.

Springer paper / DOI

### 2.3 Giglioni et al. — 2022

**Paper:** *Deep Neural Networks for Unsupervised Damage Detection on the Z24 Bridge*.

**Dataset:** Z24 Bridge, Switzerland, with long-term vibration-monitoring measurements and damage scenarios.

**Method:** Unsupervised autoencoder approaches, including multilayer-perceptron and convolutional autoencoders, trained on healthy data and evaluated using reconstruction-based anomaly scores.

**Key finding / contribution:** Demonstrates that autoencoder reconstruction behaviour can be used to identify abnormal structural states in the Z24 benchmark.

**Gap addressed:** Damage detection without requiring labelled damaged-state examples during training.

**What remains open:** The study focuses on Z24 and does not by itself establish transfer to other structures or solve the broader issue of environmental and operational drift.

Paper record / PDF

### 2.4 Eltouny et al. — 2023

**Paper:** *Unsupervised Learning Methods for Data-Driven Vibration-Based Structural Health Monitoring: A Review*.

**Dataset:** A review of multiple SHM studies and benchmark structures, including Z24 and other vibration-based datasets.

**Method:** Reviews novelty detection, one-class learning, autoencoders and other unsupervised vibration-based SHM approaches.

**Key finding / contribution:** Explains why unsupervised methods are attractive when only healthy-state data are available and surveys their use in SHM.

**Gap addressed:** Consolidates the state of unsupervised vibration-based SHM and identifies practical obstacles to field deployment.

**What remains open:** Threshold selection, drift, noise, environmental variability and validation under real operational conditions remain significant problems. This paper is a reminder that “use an autoencoder because labels are scarce” is not, by itself, a new gap.

Paper / DOI

### 2.5 Abdrabo — 2024

**Paper:** *Application of Online Anomaly Detection Using One-Class Classification to the Z24 Bridge*.

**Dataset:** Short-term Z24 Bridge monitoring data.

**Method:** Online one-class anomaly-detection approaches, including elliptic envelope, incremental one-class SVM, local outlier factor and half-space trees; XGBoost was used for feature selection, with an entropy-based approach to handle drift.

**Key finding / contribution:** Investigates online one-class anomaly detection and the effect of changing data distributions, and identifies a limited set of useful features.

**Gap addressed:** Online novelty detection and adaptation to drift in the Z24 monitoring setting.

**What remains open:** The evaluation is still focused on Z24; it does not establish cross-bridge generalisation. It also means that a basic one-class classifier on Z24 is already an explored direction.

Paper / DOI

### 2.6 Impraimakis and Palkanoglou — 2025

**Paper:** *A Generative Adversarial Network Optimization Method for Damage Detection and Digital Twinning by Deep AI Fault Learning: Z24 Bridge Structural Health Monitoring Benchmark Validation*.

**Dataset:** Z24 Bridge benchmark.

**Method:** Conditional generative adversarial network framework, with signal comparison and classification components including PCA and SVM.

**Key finding / contribution:** Proposes an unsupervised GAN-based approach for damage detection and digital-twin-related damage-state assessment without requiring prior health-state labels in the conventional supervised sense.

**Gap addressed:** Attempts to address limited prior fault information and uncertain damage states in AI-based digital-twin workflows.

**What remains open:** The method is comparatively complex and has been validated on the Z24 benchmark. Its transferability and practicality on other bridge datasets remain questions for further investigation.

Springer paper / DOI

### 2.7 Sinden and Jiménez-Rios — 2026

**Paper:** *Synthetic Data Generation for the Prototyping of Bridge Damage Detection Algorithms*.

**Dataset:** A synthetic S101 bridge dataset generated using a calibrated finite-element model, with stochastic material and environmental variations derived from a long climate record.

**Method:** Finite-element-based synthetic modal-frequency generation, with baseline machine-learning demonstrations including an MLP and k-means.

**Key finding / contribution:** The generated data show that thermal effects can cause frequency shifts larger than those associated with minor damage. The work releases a dataset intended to support SHM algorithm development under environmental and structural uncertainty.

**Gap addressed:** Lack of diverse labelled bridge damage data and the need to account for environmental variability.

**What remains open:** The dataset is synthetic, so its findings must be validated against experimental or operational bridge data. The reported baseline results should not be treated as evidence that the same performance will hold on real measurements.

University of Bath research record

## 3. Dataset comparison and selection

### Hell Bridge Test Arena — preferred primary dataset

**Why it is a strong fit:**

- Experimental measurements from a full-scale steel bridge test structure.
- Known undamaged and imposed damaged conditions.
- Multiple acceleration channels and repeated tests.
- Supports multi-class damage classification and controlled label-scarcity experiments.
- Allows a useful comparison with the published work of Svendsen et al.

**Limitations to acknowledge:**

- It is a controlled test arena, not a continuously monitored operational bridge.
- Its damage labels are available, which makes it suitable for simulating label scarcity but does not remove the need for careful experimental design.
- Environmental variability and cross-bridge generalisation may not be adequately supported by this dataset alone.

### Z24 Bridge — useful benchmark, but not the first choice

**Why it is useful:** It has long-term monitoring records, environmental information and well-known damage scenarios. It is widely used in vibration-based SHM research.

**Why it is not our first choice:** Many unsupervised and one-class approaches have already been evaluated on Z24, including autoencoders, online anomaly detection and recent GAN-based approaches. A straightforward repetition of these methods would offer limited novelty.

### Vänersborg Bridge — promising but demanding

**Dataset:** The public dataset contains 64 bridge-opening events with acceleration, strain, inclination and weather measurements, including data before and after a verified fracture.

**Why it is interesting:** It offers operational measurements and environmental context, making it useful for novelty detection and robustness analysis.

**Why it may not be our primary dataset:** The raw dataset is very large (reported at approximately 2.2 TB) and has more complex data handling requirements. It may be beyond our immediate processing and project timeline.

Zenodo dataset record

## 4. Recommended research gap

### Proposed working title

**A Label-Efficient Machine Learning Approach for Structural Damage Detection Using Experimental Bridge Vibration Data**

### Research question

Can damage-detection performance be maintained when only a limited proportion of labelled damaged-state measurements is available, by using semi-supervised learning alongside conventional supervised baselines?

### Why this is the recommended direction

The Hell Bridge study already compares supervised and unsupervised methods, so we should not claim that this comparison itself is new. The more focused opportunity is to quantify the relationship between the amount of labelled damage data and model performance, and to test whether a semi-supervised strategy improves performance when labels are restricted.

This gives the project a measurable research question rather than a generic “which algorithm has the highest accuracy?” exercise.

### Proposed experimental design

1. Inspect the Hell Bridge dataset files, measurement structure, condition labels and test identifiers.
2. Preprocess the vibration signals and extract suitable statistical and frequency/time-series features.
3. Establish supervised baselines, initially Random Forest and SVM; add XGBoost if the data and time permit.
4. Create label-availability settings such as 100%, 50%, 20% and 10% of the eligible training labels.
5. Test a practical semi-supervised baseline such as self-training or label propagation. Keep the test labels completely separate from training and pseudo-labelling.
6. Compare results using accuracy, macro-F1, per-class recall, confusion matrices and false-alarm rates for the healthy-versus-damaged task.
7. Repeat the experiments with several random seeds and split by independent test/session wherever possible to reduce leakage.
8. Use feature importance or SHAP to explain the model's predictions.
9. Present the monitoring results in a React dashboard connected to a Python ML service.

The exact semi-supervised method and split strategy must be chosen after inspecting the dataset. If the test identifiers do not support a defensible session-based split, that limitation must be recorded and an alternative grouped evaluation designed.

## 5. What would count as our contribution?

The contribution would be a controlled experimental analysis of **how much labelled damage data is needed** for reliable bridge damage classification, and whether semi-supervised learning can reduce that requirement on an experimental bridge dataset.

The study should report:

- Performance at different labelled-data proportions.
- Whether semi-supervised learning improves on supervised baselines.
- Which damage classes remain difficult under label scarcity.
- False-alarm and missed-detection behaviour.
- The effect of a leakage-resistant data split.
- Model interpretability and computational cost as supporting analyses.

This contribution should be described as a focused, dataset-based evaluation unless the final literature review confirms that the precise experimental protocol has not already been studied. We should not claim that semi-supervised learning in bridge SHM is unexplored.

## 6. Scope and implementation boundary

- **Machine learning and signal processing:** Python, NumPy, SciPy, pandas and scikit-learn; XGBoost or a small neural model only if needed.
- **Dashboard:** React for visualising uploaded/processed vibration data, predicted condition, confidence or anomaly score, and model-performance summaries.
- **Out of scope:** 3D modelling, full digital-twin construction, finite-element simulation, Spring Boot and physical sensor deployment.

## 7. Immediate validation tasks

- [ ]  Download the Hell Bridge dataset and inspect the folder/file structure.
- [ ]  Verify the exact number of files, labels, sensor channels and independent test identifiers.
- [ ]  Confirm whether the published 800 tests can be reproduced from the available files.
- [ ]  Check whether each test contains raw time-series data or precomputed features.
- [ ]  Build a grouped train/test split before creating overlapping windows.
- [ ]  Run one supervised baseline to verify that the complete pipeline works.
- [ ]  Only then lock the semi-supervised strategy and final research question.

## References

1. Dang, H. V., Tatipamula, M., & Nguyen, H. X. (2021/2022). *Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning*. IEEE Transactions on Industrial Informatics. https://doi.org/10.1109/TII.2021.3115119
2. Svendsen, B. T., et al. (2022). *A Data-Based Structural Health Monitoring Approach for Damage Detection in Steel Bridges Using Experimental Data*. Journal of Civil Structural Health Monitoring. https://doi.org/10.1007/s13349-021-00530-8
3. Giglioni, et al. (2022). *Deep Neural Networks for Unsupervised Damage Detection on the Z24 Bridge*. Paper draft / PDF: https://www.scipedia.com/wd/images/1/18/Draft_Sanchez_Pinedo_9774902651344_paper.pdf
4. Eltouny, K., et al. (2023). *Unsupervised Learning Methods for Data-Driven Vibration-Based Structural Health Monitoring: A Review*. Sensors. https://doi.org/10.3390/s23063290
5. Abdrabo, F. (2024). *Application of Online Anomaly Detection Using One-Class Classification to the Z24 Bridge*. Sensors. https://doi.org/10.3390/s24237866
6. Impraimakis, M., & Palkanoglou, A. (2025). *A Generative Adversarial Network Optimization Method for Damage Detection and Digital Twinning by Deep AI Fault Learning: Z24 Bridge Structural Health Monitoring Benchmark Validation*. Structural and Multidisciplinary Optimization. https://doi.org/10.1007/s00158-025-04162-0
7. Sinden, K., & Jiménez-Rios, A. (2026). *Synthetic Data Generation for the Prototyping of Bridge Damage Detection Algorithms*. University of Bath research record: https://researchportal.bath.ac.uk/en/publications/synthetic-data-generation-for-the-prototyping-of-bridge-damage-de/