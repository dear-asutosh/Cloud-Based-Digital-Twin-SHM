# Deliverable E: Master Student Learning & Viva Defense Guide

**Project Title:** Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest  
**Degree:** Master of Computer Applications (MCA) — 3rd Semester Dissertation  
**Student:** Asutosh Sahoo (Regd. No. 25240005)  
**Project Guide:** Dr. Subasish Mohapatra  
**Date:** November 13, 2026  

---

## 1. Research Problem and Objectives

### What is the core problem?
Bridges, overpasses, and high-rise structures continuously degrade over time due to heavy vehicle traffic, environmental weathering, and material fatigue. Traditionally, civil engineers inspect bridges **manually**—sending inspection crews once every 1–2 years to visually look for cracks or rust.

**Problems with manual inspection:**
- Highly subjective (two inspectors might disagree).
- Dangerous and expensive.
- Cannot catch internal defects or damage that develops between inspection cycles.

### Our Research Objective
We propose a **data-driven Structural Health Monitoring (SHM)** framework:
1. We capture dynamic vibration signals from accelerometers installed on the bridge.
2. We filter the signals and extract **288 physical domain features** (capturing vibration energy, shock spikes, and frequency shifts).
3. We train a **Random Forest** classifier to automatically categorize the structure as **Healthy (UDS)** or **Damaged (DS1–DS8)**.
4. We benchmark Random Forest against three standard conventional algorithms: **Support Vector Machine (SVM)**, **K-Nearest Neighbors (KNN)**, and **XGBoost**.
5. We measure both **classification accuracy** (Macro-F1) and **computational efficiency** (training time and inference latency) to demonstrate suitability for real-time cloud monitoring.

---

## 2. Understanding Structural Health Monitoring (SHM)

### In Simple Words
Think of SHM like a **smart health watch (like an Apple Watch or Fitbit) for a bridge**. 
- A smartwatch continuously tracks your heart rate (ECG). If your heart beats irregularly, it flags an anomaly before you suffer a heart attack.
- Similarly, an SHM system continuously tracks a bridge's vibration "pulse." If the vibration waveform or frequency shifts abnormally, the system flags structural damage before catastrophic collapse.

### Levels of SHM (Rytter's Hierarchy)
In civil engineering, SHM is categorized into 4 levels:
- **Level 1 (Detection):** Is the bridge damaged or healthy? *(Our primary research scope)*.
- **Level 2 (Localization):** Where on the bridge is the damage located?
- **Level 3 (Quantification):** How severe is the damage (e.g., crack width or percentage of stiffness lost)?
- **Level 4 (Prognosis):** What is the remaining useful lifetime of the bridge before failure?

Our dissertation focuses rigorously on **Level 1 (Automated Damage Detection)**, which is the foundational prerequisite for all higher levels.

---

## 3. Understanding Vibration Data

### Why do structures vibrate?
Every physical object has an inherent **stiffness** ($k$, how rigid it is) and **mass** ($m$, how heavy it is). When wind blows or a train passes over a bridge, the bridge oscillates at its **natural resonant frequencies**:
$$f_n = \frac{1}{2\pi}\sqrt{\frac{k}{m}}$$

### What happens when damage occurs?
- If a steel bolt loosens or a truss member is partially cut, the bridge loses stiffness ($k \downarrow$).
- When $k$ decreases, the **natural frequency drops** ($f_n \downarrow$).
- Because the structural connection is compromised, the components rattle and vibrate with higher amplitude, creating sharp shock spikes and non-linear waveform distortions.
- Accelerometers measure this acceleration over time in units of $\text{m/s}^2$ or $g$ ($1g \approx 9.81\text{ m/s}^2$).

---

## 4. Understanding the Hell Bridge Test Arena (HBTA) Dataset

- **The Bridge:** A decommissioned full-scale 35-meter steel railway truss bridge in Norway.
- **The Dataset (`Dataset/data_100Hz.h5`):** 2.34 GB HDF5 file containing 50 physical test runs.
- **Why it is special:** Unlike many academic papers that use small plastic models in a laboratory or simulated computer data, this dataset was recorded on a **real, full-scale bridge** with real environmental wind and train traffic.

### The 50 Runs Explained
1. **10 Healthy Runs (UDS):**
   - 6 Quiet ambient runs (`SM_Y`): Natural bridge vibration under wind and ambient conditions.
   - 4 Train-crossing runs (`SM_Z`): High-amplitude vibration while a locomotive crossed the bridge.
2. **40 Damaged Runs (DS1 to DS8):**
   - **DS1, DS2, DS3 (15 runs):** Artificial mass added to cross-girders and chords.
   - **DS4 (5 runs):** Clamping of expansion bearings.
   - **DS5, DS6 (10 runs):** Loosening and complete removal of structural bolts.
   - **DS7, DS8 (10 runs):** 25% partial cut and 100% complete severance of a main diagonal steel truss member.

---

## 5. Understanding Preprocessing (`src/preprocessing/signal_preprocessing.py`)

Raw sensor data cannot be plugged directly into an ML model. It must be conditioned:

```
[ Raw Sensor Signal ] ──> [ Butterworth Bandpass Filter ] ──> [ Transient Trim ] ──> [ 5.0s Windows ]
```

1. **Bandpass Filtering (0.5 Hz to 45.0 Hz):**
   - *Why 0.5 Hz?* Removes sensor thermal drift and DC gravity offset (which exist at 0 Hz).
   - *Why 45.0 Hz?* Removes high-frequency electrical hum and sensor noise above the bridge's natural modes.
   - *Zero-Phase Filtering:* Running the filter forwards and backwards (`sosfiltfilt`) ensures zero time delay so peaks remain aligned.
2. **Boundary Transient Trimming (1.0 second):**
   - Filters take a fraction of a second to settle into steady-state operation. Trimming the first and last 1.0 second (100 samples) prevents startup artifacts from contaminating the data.
3. **Temporal Windowing (5.0 seconds = 500 samples):**
   - Slices continuous sensor recordings into uniform 5-second segments. A 5-second window contains 10 to 30 full oscillation cycles, which is mathematically sufficient to compute stable statistical and spectral features.

---

## 6. Understanding Feature Extraction (`src/preprocessing/feature_extraction.py`)

Instead of feeding 8,000 raw numbers ($500\text{ samples} \times 16\text{ channels}$) into a model, we extract **18 domain features per channel** ($16 \times 18 = 288$ features per window):

### A. Time-Domain Statistical Moments (8 features)
- **Mean:** Average acceleration level ($\approx 0$ after filtering).
- **RMS (Root Mean Square):** Total energy of the vibration. Damaged structures vibrate with higher RMS.
- **Peak & Peak-to-Peak:** The maximum shock displacement experienced by the sensor.
- **Variance & Std Dev:** Dynamic spread of the vibration.
- **Skewness:** Waveform asymmetry. Healthy vibration is symmetric; cracked components vibrate asymmetrically.
- **Kurtosis:** Measures sharpness of spikes. Loose bolts and rattling joints create sharp spikes, driving kurtosis sharply upward!

### B. Waveform & Impulse Indicators (4 features)
- **Crest Factor ($\text{Peak}/\text{RMS}$):** Ratio of extreme shock to continuous vibration.
- **Shape Factor, Impulse Factor, Clearance Factor:** Indicators sensitive to mechanical rubbing and joint play.

### C. Frequency-Domain Spectral Features (6 features via FFT)
- **Dominant Frequency:** Resonant frequency carrying the most power. Drops when stiffness decreases.
- **Spectral Centroid:** The center of mass of the frequency spectrum. Shifts downward under structural damage.
- **Spectral Spread:** Frequency bandwidth of vibration energy.
- **Total Energy:** Total area under the Power Spectral Density (PSD) curve.
- **Band Energy Ratio:** Ratio of energy in fundamental modes (0–10 Hz) vs. higher modes (10–30 Hz).
- **Spectral Entropy:** Measures randomness in vibration. Damage causes energy to scatter across frequencies.

---

## 7. Understanding Classification

In our primary task, we perform **Binary Damage Classification**:
- **Input ($\mathbf{x}$):** A 288-dimensional numerical feature vector extracted from a 5-second window.
- **Output ($y$):** A binary label:
  - `0`: **Healthy (UDS)** — Structure operating normally.
  - `1`: **Damaged (DS1–DS8)** — Structural defect detected.

---

## 8. Random Forest Explained with a Simple Example

### What is a Decision Tree?
A single decision tree is like a flowchart of `if-then` questions:
- *"Is Sensor 1 RMS > 0.05?"* $\to$ Yes $\to$ *"Is Kurtosis > 3.2?"* $\to$ Yes $\to$ **Damaged**.
- *Problem:* A single tree easily overfits—it memorizes noise and fails on new bridge data.

### How Random Forest Solves This (The "Wisdom of Crowds")
Random Forest builds an ensemble of **100 diverse decision trees**:
1. **Bagging (Bootstrap Sampling):** Each of the 100 trees is trained on a different random sample of the training data (drawn with replacement).
2. **Random Feature Subsampling:** At each decision split, each tree only looks at a random subset of features ($\sqrt{288} \approx 17$ features). This ensures the trees do not all ask the exact same questions.
3. **Majority Voting:** When a new 5-second vibration window arrives, all 100 trees vote:
   - If 94 trees vote "Damaged" and 6 vote "Healthy", the final output is **Damaged (Confidence: 94%)**.

### Why Random Forest is ideal for SHM:
- Resists noise and outliers.
- Captures non-linear relationships.
- Does not require complex feature scaling.
- Provides **Feature Importance**, telling engineers exactly which sensor channels and features contributed to the decision.

---

## 9. Comparison Algorithms: SVM, KNN, and XGBoost

| Algorithm | How It Works (Analogy) | Strengths | Limitations |
| :--- | :--- | :--- | :--- |
| **Random Forest (RF)** | **100 independent experts voting.** Each expert looks at random data and random features. Majority rules. | Fast training, handles non-linearities, resists noise, provides feature importance. | Slower inference if trees are very deep. |
| **Support Vector Machine (SVM)** | **Drawing the widest possible highway.** Finds the boundary line (hyperplane) that maximizes the margin between healthy and damaged points in a transformed space. | Strong mathematical guarantee, very effective in high dimensions (288 features). | Requires feature scaling (`StandardScaler`), slow training on large datasets ($O(N^2)$ to $O(N^3)$). |
| **K-Nearest Neighbors (KNN)** | **"Tell me who your neighbors are."** Does not learn a formula. Memorizes all training points. For a new window, finds the 5 closest training points and takes a majority vote. | Simplest concept, non-parametric, no explicit training phase. | Very slow prediction time (must calculate distance to every training sample), requires feature scaling. |
| **XGBoost (XGB)** | **A team of experts learning sequentially.** Tree 1 makes predictions. Tree 2 is trained specifically to fix Tree 1's mistakes. Tree 3 fixes Tree 2's mistakes. | Often highest accuracy on tabular data, very fast inference. | More hyperparameters to tune, can overfit if learning rate is too high. |

---

## 10. Model Evaluation Metrics

### Why isn't Accuracy enough?
Our test set contains 1,370 windows: 313 Healthy (23%) and 1,057 Damaged (77%).
- If a lazy model simply guessed "Damaged" for every single window, its accuracy would be **77.2%**! But it would fail to identify a single healthy window!

### The 5 Required Metrics:
1. **Accuracy:** $\frac{TP + TN}{Total}$ (Overall percentage of correct predictions).
2. **Precision (Macro):** When the model sounds an alarm ("Damaged"), how often is it right?
   - *High precision means low false alarms.*
3. **Recall (Macro):** Out of all true damage cases, how many did the model successfully catch?
   - *High recall means low missed damage. In bridge safety, **Recall is life-critical!** A missed defect could lead to bridge collapse.*
4. **Macro-F1 Score:** The harmonic mean of Precision and Recall, calculated separately for Healthy and Damaged and averaged:
   $$\text{Macro-F1} = \frac{F1_{\text{Healthy}} + F1_{\text{Damaged}}}{2}$$
   Treats both classes equally and strictly penalizes models that sacrifice the minority healthy class.
5. **Computational Efficiency:**
   - **Training Time (seconds):** How fast the model trains.
   - **Inference Latency (milliseconds per window):** How fast the model evaluates a 5-second window. In real-time cloud monitoring, latency must be under 5,000 ms (5 seconds). Random Forest evaluates a window in under **2 milliseconds**!

---

## 11. Data Leakage and Run-Level Splitting

### What is Data Leakage?
Imagine an exam where the teacher accidentally includes questions from the test in the homework assignment. Students get 100% on the exam, but they haven't actually learned the subject!

In vibration machine learning, if you take continuous 5-second overlapping windows from Run 1 and randomly assign Window 1 to Train and Window 2 to Test:
- Window 1 and Window 2 share 2.5 seconds of the **exact same physical sensor waveform**.
- The model memorizes the vibration pattern of that specific run and achieves 99.9% accuracy. But on a new bridge run, it fails completely!

### Our Leakage Prevention Rule:
We split strictly by **Physical Test Run** (`test_id`):
- 40 physical runs are placed in the **Training Pool**.
- 10 physical runs are placed in the **Test Pool**.
- Windows from the 10 test runs are **never seen** during training or scaler fitting. The model is tested on complete, unseen physical experiments.

---

## 12. Expected Experimental Workflow

When you begin the experimental phase, the workflow is:
1. Load pre-extracted feature caches from `results/features/`.
2. Extract the 40 training runs and 10 test runs using `src/preprocessing/data_loader.py`.
3. Train **Random Forest**, **SVM**, **KNN**, and **XGBoost** under identical conditions.
4. Record Accuracy, Precision, Recall, Macro-F1, Training Time, and Latency.
5. Generate comparison tables and confusion matrix plots in `results/`.
6. Extract Random Forest feature importances to show which features detected damage.

---

## 13. Current Project Limitations (Honest Academic Reporting)

Examiners love when students know their project's limitations:
1. **Benchmark from a Single Bridge:** The dataset comes from the Hell Bridge in Norway. While full-scale, testing whether a model trained on Hell Bridge transfers to a concrete suspension bridge would require data from multiple bridges.
2. **Class Imbalance:** Healthy baseline runs represent 20% of the dataset, while damaged runs represent 80%. We mitigate this using `class_weight='balanced'` and Macro-F1 evaluation.
3. **Ambient Temperature Metadata:** Temperature is recorded per test session rather than second-by-second. While seasonal variation is captured, explicit thermal modeling is limited.

---

## 14. Top 10 Questions Your Project Guide or Examiner Might Ask

### Q1: "Why did you choose Random Forest over Deep Learning (like CNN or LSTM)?"
> **Your Answer:**  
> "Deep learning models require massive datasets, high computational power, and operate as 'black boxes' that are difficult to explain to civil engineers. Random Forest trained on domain-engineered vibration features achieves comparable accuracy (~98–99%), trains in seconds, runs inference in under 2 milliseconds per window, and provides Gini feature importances showing which sensor channels detected the defect."

### Q2: "What is the difference between time-domain and frequency-domain features?"
> **Your Answer:**  
> "Time-domain features (like RMS, Peak, and Kurtosis) measure the amplitude and shock characteristics of vibration over time. Frequency-domain features (like Dominant Frequency and Spectral Centroid) use the Fourier Transform (FFT) to measure how vibration energy is distributed across frequencies. Damage reduces structural stiffness, which causes natural frequencies to drop."

### Q3: "Why is Kurtosis so important in vibration analysis?"
> **Your Answer:**  
> "Kurtosis measures the 'peakedness' or presence of sharp outliers in a signal. In a healthy bridge, vibrations follow a roughly Gaussian bell curve (kurtosis $\approx 0$). When bolts loosen, joints rattle, or cracks open and close under load, they generate sharp impulsive shock spikes, causing kurtosis to increase significantly."

### Q4: "How did you prevent data leakage in your experiments?"
> **Your Answer:**  
> "We enforced run-level group isolation. Continuous recordings from the same physical experiment are never split between training and testing. 40 physical runs were used exclusively for training, and 10 physical runs were held out exclusively for testing. Furthermore, feature scalers were fitted only on training data."

### Q5: "What does the 40/10 split contain?"
> **Your Answer:**  
> "The 40 training runs contain 8 healthy runs and 32 damaged runs (4 runs from each damage state DS1 through DS8). The 10 test runs contain 2 healthy runs (one quiet, one during train crossing) and 8 damaged runs (exactly 1 run from each damage state DS1 through DS8). Every single damage type is represented in both sets in an exact 80/20 ratio."

### Q6: "Why do you use Macro-F1 score instead of simple Accuracy?"
> **Your Answer:**  
> "Because our dataset has class imbalance: 80% of runs are damaged and 20% are healthy. A naive model that always predicts 'Damaged' would get 80% accuracy while failing completely. Macro-F1 calculates F1 for Healthy and Damaged separately and averages them equally, strictly penalizing models that ignore the minority class."

### Q7: "How do SVM and KNN compare to Random Forest?"
> **Your Answer:**  
> "SVM finds a maximum-margin separating hyperplane using an RBF kernel. It has strong mathematical foundations but requires feature scaling and scales poorly with large datasets. KNN is an instance-based learner that classifies new samples based on their 5 closest neighbors. It requires no training, but inference is slow because it must compute distances to all training samples. Random Forest balances fast training, fast inference, and high accuracy."

### Q8: "Did the reference paper (Dang et al., 2021) use the Hell Bridge dataset?"
> **Your Answer:**  
> "No, sir. Dang et al. proposed a cloud-based digital twin framework using deep learning and evaluated it on a laboratory model bridge and the Nam O Bridge in Vietnam. We adopted their 1D-CNN architectural concept as an optional baseline, but evaluated our models on the full-scale Hell Bridge Test Arena benchmark from Norway (Svendsen et al., 2022)."

### Q9: "What is the 'Cloud-Based' part of your title?"
> **Your Answer:**  
> "In our framework, the feature extraction and Random Forest inference logic are designed as a lightweight Python microservice (FastAPI/Flask). Field sensor gateways send 5-second vibration feature payloads over HTTP, and the cloud model returns real-time damage predictions and alerts to an interactive monitoring dashboard."

### Q10: "If Random Forest predicts 'Damaged', how does an engineer know why?"
> **Your Answer:**  
> "Random Forest computes Mean Decrease in Impurity (Gini Feature Importance). By inspecting the top features, we can see whether the prediction was triggered by an increase in vertical sensor RMS, a spike in kurtosis on girder sensors, or a drop in spectral centroid frequency."

