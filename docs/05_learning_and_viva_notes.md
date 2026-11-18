# Deliverable E: Learning and Viva Preparation Notes (Revised Scope)

**Project Title:** Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest  
**Student:** Asutosh Sahoo (MCA 3rd Semester, Regd. No. 25240005)  
**Project Guide:** Dr. Subasish Mohapatra  
**Status:** **REVISED FOR THREE-MODEL TRADITIONAL ML STUDY**  
**Revision Date:** November 14, 2026  

> [!TIP]
> **Purpose of This Document:** This guide is written in plain, beginner-friendly software engineering language. As an MCA student presenting your dissertation, use these notes to confidently explain the motivation, physics, signal processing, machine learning theory, and evaluation methodology to your project guide and viva examiners.

---

## 1. The Research Problem (In Simple Words)

### Question: What is your dissertation about?
**Answer:**  
"My dissertation is about **Structural Health Monitoring (SHM)** for civil infrastructure—specifically, detecting whether a bridge is healthy or damaged using vibration sensor data and machine learning.

Instead of relying on slow, dangerous, and expensive manual visual inspections, we attach accelerometer sensors to the bridge to measure vibrations continuously. We extract mathematical and frequency features from these vibration signals and feed them into a **Random Forest** machine learning classifier to automatically detect damage. We evaluate Random Forest under two sample-weighting strategies and benchmark it against two established traditional algorithms—**Support Vector Machine (SVM with RBF kernel)** and **XGBoost (Gradient Boosted Decision Trees)**—in terms of damage sensitivity, false-alarm rates, and computational speed for a cloud-based monitoring setup."

### Question: Why do you call it a "Digital Twin"?
**Answer:**  
"A Digital Twin is a digital representation of a physical asset (in our case, a bridge) that receives sensor data to track its operational health. In our research, the 'Digital Twin' is data-driven: incoming vibration measurements are processed into statistical and spectral features, evaluated by our trained machine learning model, and used to update the digital condition of the bridge (Healthy vs. Damaged) on a cloud monitoring interface."

---

## 2. Why Vibration Data Is Used

### Question: Why do vibrations tell us if a bridge is damaged?
**Answer:**  
"Every physical structure vibrates when excited by wind, traffic, or trains—much like a guitar string. A healthy bridge has a specific stiffness ($k$) and mass ($m$), which gives it characteristic **natural frequencies** and vibration shapes:
$$f_n = \frac{1}{2\pi}\sqrt{\frac{k}{m}}$$
When structural damage occurs (for example, a bolt loosens, a steel beam is cut, or fatigue cracks develop), the local **stiffness of the bridge drops**. 

When stiffness drops:
1. Natural frequencies shift downward.
2. Vibration amplitude increases.
3. Sudden shocks, rattles, and waveform asymmetries appear in the sensor signals.

Accelerometers measure these changes non-destructively in units of acceleration ($\text{m/s}^2$) without drilling or damaging the bridge."

---

## 3. What Preprocessing Means

### Question: Why can't you feed raw accelerometer data directly into machine learning?
**Answer:**  
"Raw accelerometer data from field sensors is noisy and high-dimensional. For example, 16 sensors recording at 100 Hz produce 1,600 numbers every second. Raw signals also suffer from:
- **DC Offset / Sensor Drift:** Gravity or sensor bias adds a non-zero baseline.
- **High-Frequency Electrical Noise:** Cable interference or sensor noise.
- **Filter Edge Transients:** Numerical filters create artificial spikes at the very beginning and end of a recording.

Our preprocessing pipeline in `src/preprocessing/signal_preprocessing.py` performs three steps:
1. **Butterworth Bandpass Filter (0.5 Hz – 40.0 Hz):**
   - Eliminates DC drift below 0.5 Hz.
   - Eliminates high-frequency noise above 40.0 Hz (since structural bridge modes are below 40 Hz).
   - Zero-phase filtering (`sosfiltfilt`) ensures no time delay or phase distortion is introduced.
2. **Boundary Transient Trimming (1.0 second):**
   - Cuts off the first and last 100 samples (1.0 s) where filter startup spikes occur.
3. **Sliding Window Segmentation (5.0 seconds = 500 samples):**
   - Divides continuous recordings into uniform 5-second segments, each containing enough cycles to accurately calculate frequency and statistical moments."

---

## 4. What the 288 Extracted Features Represent (Physical Meaning)

### Question: What features do you extract from each window?
**Answer:**  
"For each 5-second window across each of the 16 accelerometer channels, we calculate **18 domain features** ($16 \times 18 = 288$ features total). These fall into three physical categories:

#### A. Statistical Time-Domain Moments (8 features)
1. **Mean ($\mu$):** Average value (near 0 after bandpass filtering).
2. **Standard Deviation ($\sigma$) & Variance ($\sigma^2$):** Spread of vibration energy around the mean.
3. **Root Mean Square (RMS):** Overall power and intensity of vibration. Damage often increases RMS.
4. **Peak Amplitude & Peak-to-Peak Range:** Maximum shock displacement experienced by the sensor.
5. **Skewness:** Measures if the vibration waveform is symmetric. Damaged components often vibrate asymmetrically.
6. **Excess Kurtosis:** Measures the 'peakedness' or presence of sharp outlier spikes. When bolts loosen or joints rattle, kurtosis increases dramatically!

#### B. Impulse and Waveform Shape Indicators (4 features)
7. **Crest Factor ($\text{Peak}/\text{RMS}$):** Indicates whether vibrations are smooth or contain sudden impacts.
8. **Shape Factor ($\text{RMS} / \text{Mean}(|x|)$):** Measures waveform distortion.
9. **Impulse Factor ($\text{Peak} / \text{Mean}(|x|)$):** Sensitive to isolated structural shocks.
10. **Clearance Factor:** Sensitive to mechanical rubbing or loosened structural connections.

#### C. Frequency-Domain Spectral Indicators (6 features via FFT / Welch PSD)
11. **Dominant Peak Frequency:** The frequency carrying the highest vibration energy (fundamental resonance).
12. **Spectral Centroid:** The 'center of mass' of the frequency spectrum. When damage reduces bridge stiffness, the spectral centroid shifts toward lower frequencies.
13. **Spectral Spread:** Bandwidth of the vibration energy across frequencies.
14. **Total Spectral Energy:** Total area under the Power Spectral Density (PSD) curve.
15. **Band Energy Ratio (0.5–15 Hz vs. Total):** Ratio of energy in fundamental modes compared to total spectral energy.
16. **Spectral Entropy:** Measures how uniform or disorderly the vibration energy is across frequencies."

---

## 5. How Random Forest Works (Primary Research Model)

### Question: How does Random Forest work, and why is it your primary model?
**Answer:**  
"A single Decision Tree makes decisions through a sequence of `if-then` rules (e.g., *'If RMS > 0.05 and Spectral Centroid < 12 Hz, then Damaged'*). However, a single tree easily memorizes training noise and overfits.

**Random Forest** solves this by building an ensemble of 300 decorrelated decision trees using two key principles:
1. **Bootstrap Aggregation (Bagging):** Each tree is trained on a bootstrap sample drawn with replacement from the 10,932 training windows. Mathematically, approximately $63.2\%$ of unique samples are selected per tree, while $36.8\%$ remain Out-of-Bag (OOB).
2. **Random Feature Subsampling:** At each node split, only a random subset of features ($m = \lfloor \sqrt{288} \rfloor = 17$ features) is considered. This prevents a few dominant features from dictating every tree.
3. **Probability Averaging & Majority Voting:** The trees output individual probability estimates which are averaged to produce window-level predictions, and aggregated via majority voting across entire physical runs.

**Weighting Strategies Investigated:**
- `RandomForest_ClassBalanced`: Inversely weights classes based on global window frequency.
- `RandomForest_RunBalanced`: Inversely weights each sample by both class prevalence and physical run duration, ensuring each physical test run contributes equal aggregate weight."

---

## 6. How the Comparison Models Differ (RF, SVM, XGBoost)

### Question: Explain the differences between Random Forest, SVM, and XGBoost.

| Model | Core Concept | How It Makes Decisions | Advantages for SHM | Considerations / Limitations |
| :--- | :--- | :--- | :--- | :--- |
| **Random Forest (RF)** | Ensemble Bagging | 300 parallel, independent trees vote. Probabilities averaged. | Fast parallel training ($3.7\text{ s}$), handles non-linear interactions, provides Gini feature importance. | Vulnerable to false alarms on healthy windows during heavy train crossings ($>84\%\text{ FPR}$). |
| **Support Vector Machine (SVM)** | Maximum Margin Hyperplane | Finds the optimal decision boundary that maximizes the geometric margin between classes in kernel space. | Strong mathematical foundation, effective in high-dimensional tabular spaces (288 features), robust against outlier noise. | Requires careful feature standardization (`StandardScaler`), slower training scaling with large datasets. |
| **XGBoost (XGB)** | Ensemble Gradient Boosting | Builds trees sequentially. Each new tree fits the pseudo-residuals (negative gradient) of the previous ensemble. | Often achieves superior decision boundary sharpness on tabular benchmarks, fast inference. | Requires group-isolated early stopping to avoid memorizing run-specific noise. |

> [!NOTE]
> **Why K-Nearest Neighbors (KNN) was excluded:**  
> KNN is an instance-based lazy learner that does not learn an explicit model. At prediction time, it must calculate Euclidean distances across all 10,932 288-dimensional training vectors ($O(N \cdot D)$ complexity). For a real-time cloud digital twin ingesting continuous sensor windows, this latency overhead is computationally impractical compared to tree-based or kernel inference.
>
> **Why 1D-CNN was excluded from the final comparative study:**  
> Deep learning models like 1D-CNN require orders of magnitude more parameters and computation, are black boxes without straightforward physical explainability, and do not inherently outperform traditional models on tabular domain features. The reference implementation is safely preserved in `src/models/cnn_1d.py` as academic background.

---

## 7. How Model Evaluation Works

### Question: What metrics do you use, and why isn't Accuracy enough?
**Answer:**  
"In our Protocol B test set, damaged windows outnumber healthy windows ($1,057$ damaged vs. $313$ healthy windows, a $77.15\%$ prevalence). If a naive model simply guessed 'Damaged' for every single window, it would achieve $77.15\%$ accuracy while having zero diagnostic capability!

In Phase 2, our Random Forest baseline achieved **$72.92\%$ accuracy**, which sounds acceptable in isolation. However:
- Its **False Positive Rate (FPR)** on healthy windows was **$85.94\%$** (misclassifying 269 out of 313 healthy windows).
- During live train crossings, its FPR spiked to **$93.65\%$**.
- Its **Macro-F1 Score** was only **$51.45\%$**, scarcely better than a random guess on balanced conditions.
- Its **ROC-AUC** was **$0.4507$** (below random chance $0.5000$).

This proves that **Accuracy alone is dangerously misleading** in structural health monitoring. We must evaluate:
1. **Accuracy:** Overall proportion of correct predictions.
2. **Macro Precision:** Purity of alerts across both classes without majority class bias.
3. **Macro Recall:** Sensitivity to structural defects (catching true damage).
4. **Macro-F1 Score:** The harmonic mean of precision and recall averaged across classes.
5. **False Positive Rate (FPR):** $\frac{\text{FP}}{\text{TN} + \text{FP}}$ (false alarm rate on undamaged structures).
6. **False Negative Rate (FNR):** $\frac{\text{FN}}{\text{TP} + \text{FN}}$ (rate of missed structural damage).
7. **Computational Latency:** Wall-clock training time, loading time, single-window latency, and batch throughput."

---

## 8. Viva Defense Questions and Answers

### Q1: Why did you adopt Protocol B rather than a simple random train/test split?
> **Answer:** "A random window-level train/test split introduces catastrophic run-level data leakage. In structural health monitoring, consecutive temporal windows within the same physical test run share identical excitation regimes, ambient temperatures, and sensor calibration states. Splitting at the window level allows the model to memorize the specific excitation fingerprint of a run rather than learning genuine structural damage mechanics. Protocol B strictly isolates entire physical test sessions: 40 runs are reserved strictly for training and 10 held-out runs are reserved for testing, ensuring the model is evaluated on completely unseen structural events."

### Q2: Why are transverse (Y-axis) accelerometers so important for damage detection?
> **Answer:** "Although vertical (Z-axis) vibration is the primary mode of bridge deflection under self-weight and traffic, structural damage in truss bridges—such as cross-beam bolt loosening, girder cracking, and bearing settlement—introduces structural asymmetry. This asymmetry induces lateral-torsional coupling, causing distinct torsional and transverse vibration signatures that are absent in symmetric healthy states. The 4 transverse channels (`AG01-y`, `AG05-y`, `AG07-y`, `AG14-y`) account for $34.83\%$ of total importance in our Random Forest baseline, confirming that lateral vibration is a key indicator of structural integrity."

### Q3: How does a train crossing act as an operational confounder?
> **Answer:** "Live train crossings induce dynamic wheel-impact loads and track irregularities that elevate vibration amplitude and broaden frequency spectra. Because Random Forest relies heavily on energy, amplitude, and spectral spread features, it misinterprets train-induced dynamic amplification as structural damage. In our Phase 2 audit, the False Positive Rate on healthy windows jumped from $74.19\%$ under quiet conditions to $93.65\%$ during train crossings, confirming that the baseline is vulnerable to operational confounders."

### Q4: Can this model run in real-time in a cloud-based digital twin?
> **Answer:** "Yes, computationally it is fast. Our single-window inference latency is $38.30\text{ ms}$, and batch latency is $32.0\text{ microseconds}$ per window. With an artifact size of $39.66\text{ MB}$, the model can easily be deployed in a cloud microservice. Since sensor windows arrive every $5.0\text{ seconds}$, single-window inference consumes less than $1\%$ of the acquisition interval."
