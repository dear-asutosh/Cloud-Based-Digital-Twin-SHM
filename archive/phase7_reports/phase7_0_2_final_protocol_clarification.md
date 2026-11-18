# Phase 7.0.2: Final Pseudo-Labeling Protocol Clarification

**Project:** Label-Efficient and Operationally Robust Machine Learning for Structural Health Monitoring Using Experimental Bridge Vibration Data  
**Dataset:** Hell Bridge Test Arena (HBTA) Experimental Benchmark (`Dataset/data_100Hz.h5`)  
**Reference Paper:** "Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning" by Hung V. Dang et al. (IEEE TII, 2021)  
**Author:** MCA Dissertation Research  
**Document Version:** 1.0 (Final Pseudo-Labeling Protocol Clarification & Execution Sign-Off Gate)  
**Date:** November 12, 2026  

---

## 1. Executive Summary & Scope of Clarifications

Following the approval of the overall experimental design in `phase7_0_experimental_design.md` and `phase7_0_1_experimental_design_corrections.md`, this document resolves the final five implementation ambiguities before commencing Phase 7.1 model development.

### 1.1 Preserved Architecture & Invariant Foundations
The structural foundations established across previous phases remain strictly frozen:
- **Partitions:** Protocol B (fixed 40-run training pool / 10-run held-out benchmark) and Protocol A (5-fold stratified group cross-validation) remain unmodified.
- **Validation Pool ($V$):** Exactly 4 physical runs (2 Healthy, 2 Damaged) reserved exclusively from the training pool in Protocol B, and 4 physical runs derived fold-internally in Protocol A.
- **Label Budgets:** $K \in \{1, 2, 4\}$ labelled runs per class, with mathematical proof that $K = 4$ is the upper feasible bound on the HBTA benchmark.
- **Base Models:** Random Forest (200 trees, balanced subsample) and XGBoost (`tree_method='hist'`).
- **Statistical Terminology:** 25 repeated fold-and-seed evaluation iterations ($5\text{ folds} \times 5\text{ seeds}$), reflecting sensitivity to labelled-run sampling across the 50 physical runs.

### 1.2 Addressed Ambiguities
This addendum provides definitive, unambiguous specifications for:
1. **Calibration vs. Diagnostics vs. Thresholding:** Separating Brier score diagnostics from calibrator fitting and confidence threshold selection, with strict data isolation.
2. **Conservative Class Intake Fallback:** Explicit algorithmic responses to zero-admission, single-class intake, and class-cap exhaustion.
3. **Exact Run-Consensus Window Admission:** Explicit rules specifying that only high-confidence windows enter retraining while ambiguous windows remain unlabelled, maintaining strict physical run identity.
4. **Run-Balanced Weighting Formula:** Term-by-term mathematical formulation guaranteeing duration-invariance and class balance across both labelled and pseudo-labelled windows.
5. **Standardized Notation:** Adopting $c_{\text{pseudo}}$ and $c_{\text{low}}$ to eliminate notation collision with Phase 6 operational thresholds ($\theta, \tau$).

---

## 2. Clarification 1: Probability Calibration, Calibrator Fitting, and Threshold Selection

### 2.1 The Validation Pool Constraint
In Protocol B, the reserved validation pool $V$ contains exactly **four physical runs**:
- 2 Healthy runs: `MVS_P1_UDS_SM_Y_02` (Quiet) and `MVS_P2_UDS_SM_Y_02` (Train Active).
- 2 Damaged runs: `MVS_P1_DS1_SM_Z_01` (DS1 Local, Train Active) and `MVS_P2_DS5_SM_Z_01` (DS5 Global, Quiet).

Together, these four runs yield approximately 560 temporal windows. While sufficient for threshold sensitivity analysis and diagnostic monitoring, a four-run sample from a single experimental bridge benchmark cannot support claims of generalizable, calibrated posterior probabilities.

### 2.2 Formal Separation of Operations

To prevent circular reasoning, overfitting, and invalid statistical claims, three distinct procedures are formally disentangled:

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    PROCEDURAL SEPARATION OF SCORING OPERATIONS                  │
├─────────────────────────┬─────────────────────────────┬─────────────────────────┤
│ 1. Calibration          │ 2. Calibrator Fitting       │ 3. Confidence Threshold │
│    Diagnostics          │    (Platt / Isotonic)       │    Selection            │
├─────────────────────────┼─────────────────────────────┼─────────────────────────┤
│ • Evaluates raw model   │ • Fits a monotonic mapping  │ • Sets binary cutoffs   │
│   probabilities against │   function to raw scores.   │   c_pseudo and c_low    │
│   validation labels.    │ • Prohibited in primary     │   for self-training.    │
│ • Metrics: Brier score, │   experiment to avoid       │ • Predeclared:          │
│   reliability diagrams. │   circular data reuse.      │   c_pseudo = 0.85       │
│ • Purely diagnostic.    │ • Requires dedicated split  │   c_low = 0.15          │
│   No parameters fitted. │   if attempted in research. │ • Grid evaluated on V.  │
└─────────────────────────┴─────────────────────────────┴─────────────────────────┘
```

#### A. Probability Calibration Diagnostics (Reporting Only)
- **Role:** Purely observational validation diagnostics. Evaluates how closely the uncalibrated probability predictions $p_i = P(y_i = 1 \mid \mathbf{x}_i)$ track empirical damage frequencies on the validation pool $V$.
- **Metrics Reported:**
  1. **Brier Score:**
     $$\text{BS} = \frac{1}{N_V} \sum_{i=1}^{N_V} (p_i - y_i)^2$$
     where $y_i \in \{0, 1\}$ and $N_V$ is the total window count in $V$.
  2. **Reliability Diagram:** 10-bin histogram comparing mean predicted probability against empirical positive fraction per bin on $V$.
- **Boundary:** Diagnostic metrics on $V$ are reported for scientific transparency. They must **never be cited as proof of generalizable probability calibration** on unseen operational bridge structures.

#### B. Probability Calibrator Fitting (Prohibited in Primary Experiment)
- **Policy:** **Do NOT fit Platt scaling (logistic sigmoid) or isotonic regression** on the 4-run validation pool $V$ for the primary self-training experiment.
- **Scientific Rationale:** Fitting a calibrator on four runs and subsequently tuning confidence thresholds on the same four runs constitutes severe circular data reuse ("double dipping"). Furthermore, with only two runs per class, parametric or non-parametric calibrators risk severe over-fitting to the specific operational excitations of those four runs.
- **Data Separation Requirement for Optional Calibration:** If probability calibration is explored as an auxiliary research experiment, it strictly requires a dedicated **three-way split** of the non-test data:
  $$\mathcal{D}_{\text{train\_pool}} = \mathcal{D}_{\text{train}} \cup \mathcal{D}_{\text{calib}} \cup \mathcal{D}_{\text{val}}$$
  where $\mathcal{D}_{\text{calib}} \cap \mathcal{D}_{\text{val}} = \emptyset$. Because the HBTA benchmark contains only 40 training runs (with only 8 healthy runs total), carving out an independent calibration pool would deplete the already scarce healthy runs required for training and validation. Therefore, uncalibrated base model probabilities with conservative thresholding are adopted for the primary benchmark.

#### C. Pseudo-Label Confidence Threshold Selection ($c_{\text{pseudo}}$)
- **Primary Experiment Values:**
  - High-confidence damage threshold: **$c_{\text{pseudo}} = 0.85$**.
  - High-confidence healthy threshold: **$c_{\text{low}} = 1.0 - c_{\text{pseudo}} = 0.15$**.
- **Threshold Sensitivity Grid (Validation Ablation):**
  $$\mathcal{G}_c = \{0.75, 0.80, 0.85, 0.90\}$$
  with corresponding $c_{\text{low}} \in \{0.25, 0.20, 0.15, 0.10\}$.
- **Selection Rule on $V$:** The threshold grid is evaluated on validation pool $V$ to assess sensitivity. The predeclared threshold $c_{\text{pseudo}} = 0.85$ serves as the default benchmark rule, preventing post-hoc optimization.
- **Leakage Prohibition:** **Held-out test runs ($T$ in Protocol B, $T_k$ in Protocol A) must NEVER be accessed** for calibration diagnostics, calibrator fitting, threshold selection, or self-training stopping decisions.

---

## 3. Clarification 2: Pseudo-Label Class Intake Fallback & Imbalance Guardrails

### 3.1 The Class Intake Constraint
In the active unlabelled pool $U$, damaged runs outnumber healthy runs by approximately 5:1 (e.g., at Budget $K=2$, $U$ contains 28 damaged runs and 4 healthy runs). To prevent self-training from degenerating into a confirmation-biased damage detector, the class intake ratio is constrained:
$$N_{\text{pseudo}}^{\text{damaged}} \le \lambda_{\text{cap}} \cdot N_{\text{pseudo}}^{\text{healthy}}, \quad \text{with } \lambda_{\text{cap}} = 2.0$$
and symmetrically:
$$N_{\text{pseudo}}^{\text{healthy}} \le \lambda_{\text{cap}} \cdot N_{\text{pseudo}}^{\text{damaged}}$$

### 3.2 Exhaustive Fallback Behaviour Specification

The algorithm's deterministic behaviour under edge cases is defined as follows:

| Intake Scenario | Observation | Algorithmic Action | Fallback State |
| :--- | :--- | :--- | :--- |
| **Scenario A: Zero Healthy Intake** | $N_{\text{cand\_heal}} = 0$ ($N_{\text{cand\_dam}} \ge 1$) | Applying cap: $N_{\text{pseudo}}^{\text{damaged}} \le 2.0 \times 0 = 0$. Admitting damaged windows alone would bias the model toward damage. | **Admit 0 windows.** Skip self-training update; retain $\mathcal{D}_t = \mathcal{D}_{t-1}$. Terminate if stagnation repeats. |
| **Scenario B: Zero Damaged Intake** | $N_{\text{cand\_dam}} = 0$ ($N_{\text{cand\_heal}} \ge 1$) | Applying symmetric cap: $N_{\text{pseudo}}^{\text{healthy}} \le 2.0 \times 0 = 0$. Admitting healthy windows alone would bias the model toward healthy. | **Admit 0 windows.** Skip self-training update; retain $\mathcal{D}_t = \mathcal{D}_{t-1}$. Terminate if stagnation repeats. |
| **Scenario C: Single-Class Dominance** | Candidate pseudo-labels exist for only one class | Safe class-balanced intake is impossible without inducing runaway confirmation bias. | **Conservative Fallback:** Zero pseudo-labels admitted. Do not manufacture synthetic labels. Do not relax $c_{\text{pseudo}}$. |
| **Scenario D: Damaged Intake Exceeds Cap** | $N_{\text{cand\_dam}} > 2.0 \cdot N_{\text{cand\_heal}} > 0$ | High-confidence candidates exist for both classes, but damaged candidates exceed the allowed intake ratio. | **Rank & Truncate:** Sort candidate damaged windows by confidence margin $(p_{i,j} - c_{\text{pseudo}})$. Admit top $2.0 \cdot N_{\text{pseudo}}^{\text{healthy}}$ windows. Remaining candidates stay in $U$. |
| **Scenario E: Healthy Intake Exceeds Cap** | $N_{\text{cand\_heal}} > 2.0 \cdot N_{\text{cand\_dam}} > 0$ | High-confidence candidates exist for both classes, but healthy candidates exceed the allowed intake ratio. | **Rank & Truncate:** Sort candidate healthy windows by confidence margin $(c_{\text{low}} - p_{i,j})$. Admit top $2.0 \cdot N_{\text{pseudo}}^{\text{damaged}}$ windows. Remaining candidates stay in $U$. |

### 3.3 Conservative Safeguard Principles
1. **No Synthetic Label Manufacturing:** If zero candidates pass the confidence threshold for a class, the algorithm must never synthesize or randomly impute pseudo-labels.
2. **No Dynamic Threshold Relaxation:** The confidence thresholds $c_{\text{pseudo}}$ and $c_{\text{low}}$ remain strictly fixed. The algorithm must never lower $c_{\text{pseudo}}$ (e.g., from 0.85 to 0.70) simply to force sample intake.
3. **Graceful Early Termination:** If an iteration results in zero admitted windows ($|S_t| = 0$), the self-training loop terminates immediately, returning the model trained on $\mathcal{D}_{t-1}$.
4. **Diagnostic Intake Logging:** Every iteration records:
   - `iteration`: Integer self-training step $t$.
   - `n_cand_healthy`, `n_cand_damaged`: Raw candidate counts passing thresholds.
   - `n_admitted_healthy`, `n_admitted_damaged`: Final counts after intake capping.
   - `effective_intake_ratio`: $N_{\text{admitted}}^{\text{damaged}} / \max(1, N_{\text{admitted}}^{\text{healthy}})$.
   - `per_run_breakdown`: List of run IDs contributing admitted windows.

---

## 4. Clarification 3: Exact Run-Consensus Admission Behaviour

### 4.1 Two-Stage Decision Pipeline
In the HBTA benchmark, physical damage states are run-level physical truths: a bridge does not switch between healthy and damaged states mid-run. However, local sensor noise, train passages, and excitation transients can cause individual windows within a damaged run to look temporarily healthy, or vice versa.

To prevent physically incoherent training data while preserving sample-level quality, a strict **Two-Stage Decision Pipeline** governs pseudo-label admission:

```
[ Active Unlabelled Run r_i in U ]
                │
                ▼
  STAGE 1: RUN-LEVEL CONSENSUS CHECK
  • Evaluate window-level probabilities: p_{i,j} = P(y=1 | x_{i,j})
  • Compute high-confidence fractions:
      f_dam(r_i)  = Fraction of windows with p_{i,j} >= c_pseudo
      f_heal(r_i) = Fraction of windows with p_{i,j} <= c_low
                │
         ┌──────┴──────┐
         ▼             ▼
   [ f_dam >= 0.50     [ f_heal >= 0.50       [ All Other Runs ]
     and f_heal < 0.05 ] and f_dam < 0.05 ]          │
         │             │                             ▼
         ▼             ▼                      REJECTED AS AMBIGUOUS
   QUALIFIES AS        QUALIFIES AS           (All windows remain
   DAMAGED RUN         HEALTHY RUN             unlabelled in U)
         │             │
         └──────┬──────┘
                ▼
  STAGE 2: WINDOW-LEVEL SELECTIVE ADMISSION
  • From Damaged-Consensus Run:
      ADMIT ONLY windows where p_{i,j} >= c_pseudo (y_pseudo = 1)
      REJECT windows where p_{i,j} < c_pseudo (remain unlabelled)
  • From Healthy-Consensus Run:
      ADMIT ONLY windows where p_{i,j} <= c_low (y_pseudo = 0)
      REJECT windows where p_{i,j} > c_low (remain unlabelled)
  • NEVER admit contradictory or low-confidence windows!
```

### 4.2 Explicit Admission Rules
1. **Single Class Identity per Physical Run:**
   - A qualified physical run $r_i$ receives exactly one consensus label: $\hat{Y}(r_i) \in \{0, 1\}$.
   - No run may ever be assigned split or conflicting pseudo-classes.
2. **Selective Window Admission:**
   - Passing run-level consensus **does NOT automatically admit all windows of that run**.
   - **Only high-confidence windows are admitted into the augmented training set $\mathcal{D}_t$:**
     $$\mathcal{S}_t(r_i) = \begin{cases}
     \{(\mathbf{x}_{i,j}, 1) \mid p_{i,j} \ge c_{\text{pseudo}}\}, & \text{if } \hat{Y}(r_i) = 1 \\
     \{(\mathbf{x}_{i,j}, 0) \mid p_{i,j} \le c_{\text{low}}\}, & \text{if } \hat{Y}(r_i) = 0
     \end{cases}$$
3. **Ambiguous Windows Remain Unlabelled:**
   - Any window with intermediate confidence ($c_{\text{low}} < p_{i,j} < c_{\text{pseudo}}$) is **excluded from retraining**. It remains in the unlabelled pool $U$ and carries zero weight in model fitting.
4. **Contradictory Windows Strictly Discarded:**
   - If a damaged-consensus run contains a transient window with $p_{i,j} \le c_{\text{low}}$, that window is **strictly forbidden from entering $\mathcal{D}_t$ as healthy**. It is discarded as a transient anomaly.
5. **Detailed Run Admission Logging:**
   - For every physical run in $U$, the logger outputs:
     `run_id`, `consensus_class`, `n_total_windows`, `n_high_conf_windows`, `n_admitted_windows`, `accepted_proportion`, `consensus_status` (`ADMITTED`, `REJECTED_AMBIGUOUS`, `REJECTED_CONTRADICTORY`, `TRUNCATED_BY_CAP`).

### 4.3 Data Access Boundary: Runtime Blindness vs. Post-Hoc Audit
- **Runtime Algorithmic Blindness:** The self-training loop, consensus filter, intake capper, and sample weight calculator have **zero access to true structural condition labels ($y^{\text{true}}$) of unlabelled runs**. True labels are completely masked in the runtime environment.
- **Post-Hoc Research Audit Only:** In a completely separate evaluation module executed **after training is finalized**, pseudo-label purity is computed exclusively for thesis reporting:
  $$\text{Purity}_t = \frac{\sum_{k \in \mathcal{S}_t} \mathbb{I}(\hat{y}_k = y_k^{\text{true}})}{|\mathcal{S}_t|}$$
  This separation guarantees that ground-truth labels never influence pseudo-label admission or model convergence.

---

## 5. Clarification 4: Explicit Run-Balanced Sample Weighting Formula

### 5.1 Motivation & Design Objectives
The Hell Bridge Test Arena contains physical runs of unequal temporal duration:
- Minimum run duration: 122 windows (approx. 122 seconds).
- Maximum run duration: 190 windows (approx. 190 seconds).
- Mean run duration: 154.8 windows.

Without sample weighting, longer runs exert up to 55.7% greater influence on decision-tree split criteria (Gini impurity or gradient reduction) than shorter runs, solely due to acquisition duration. Furthermore, class imbalance between healthy and damaged runs would skew the loss surface.

### 5.2 Mathematical Formulation
Let $\mathcal{D}_t = \mathcal{L} \cup \mathcal{S}_t$ be the complete training set at iteration $t$, containing both original labelled samples and admitted pseudo-labelled samples.

#### Definition of Terms:
- $N_t = |\mathcal{D}_t|$: Total number of active training windows in $\mathcal{D}_t$.
- $\mathcal{R}_t$: Set of distinct physical runs represented in $\mathcal{D}_t$.
- $\mathcal{R}_t^{(c)} = \{r \in \mathcal{R}_t \mid \text{class}(r) = c\}$: Set of physical runs assigned to class $c \in \{0, 1\}$ (where class is ground truth for $r \in \mathcal{L}$, and consensus pseudo-label for $r \in \mathcal{S}_t$).
- $R_t^{(c)} = |\mathcal{R}_t^{(c)}|$: Total number of represented physical runs in class $c$.
- $N_r$: Number of active training windows contributed by physical run $r$ in $\mathcal{D}_t$ (for $r \in \mathcal{L}$, $N_r$ is the full run window count; for $r \in \mathcal{S}_t$, $N_r$ is the count of admitted high-confidence windows).

#### Sample Weight Formula:
For window $j \in \{1, \dots, N_r\}$ belonging to physical run $r$ of class $c \in \{0, 1\}$:
$$w(r, j) = \frac{N_t}{2 \cdot R_t^{(c)} \cdot N_r}$$

### 5.3 Mathematical Proof of Properties

#### Property 1: Run Duration Invariance
The aggregate weight allocated to any physical run $r \in \mathcal{R}_t^{(c)}$ is:
$$W(r) = \sum_{j=1}^{N_r} w(r, j) = \sum_{j=1}^{N_r} \frac{N_t}{2 \cdot R_t^{(c)} \cdot N_r} = N_r \times \frac{N_t}{2 \cdot R_t^{(c)} \cdot N_r} = \frac{N_t}{2 \cdot R_t^{(c)}}$$
Notice that $W(r)$ depends **only on the total run count $R_t^{(c)}$ in that class, and is strictly independent of the window count $N_r$**. A 190-window run and a 122-window run receive the exact same total weight.

#### Property 2: Class Balance Invariance
The aggregate weight allocated to class $c \in \{0, 1\}$ across all its constituent runs is:
$$W_{\text{class}}(c) = \sum_{r \in \mathcal{R}_t^{(c)}} W(r) = \sum_{r \in \mathcal{R}_t^{(c)}} \frac{N_t}{2 \cdot R_t^{(c)}} = R_t^{(c)} \times \frac{N_t}{2 \cdot R_t^{(c)}} = \frac{N_t}{2}$$
Both the Healthy class ($c=0$) and Damaged class ($c=1$) receive exactly $50.0\%$ of the total aggregate weight, guaranteeing strict class balance during tree construction.

#### Property 3: Global Normalization
The sum of all sample weights across the entire active training set is:
$$\sum_{(r, j) \in \mathcal{D}_t} w(r, j) = W_{\text{class}}(0) + W_{\text{class}}(1) = \frac{N_t}{2} + \frac{N_t}{2} = N_t$$
The mean sample weight is exactly $\bar{w} = \frac{N_t}{N_t} = 1.0$, preserving standard gradient step scales.

#### Property 4: Seamless Pseudo-Label Integration
When high-confidence pseudo-labelled windows enter from an admitted run $r^* \in \mathcal{S}_t$, $N_{r^*}$ is set to the number of admitted windows from that run, and $R_t^{(c)}$ increments by 1. The formula automatically re-balances the entire pool without requiring ad-hoc scaling constants.

### 5.4 Library Implementation Verification
Both base estimator libraries have been audited and verified to support this weighting scheme natively:
1. **Random Forest (`sklearn.ensemble.RandomForestClassifier`):**
   - The `.fit(X, y, sample_weight=w)` method natively accepts floating-point sample weights.
   - Sample weights directly rescale bootstrap sampling probabilities and Gini split gain calculations.
2. **XGBoost (`xgboost.XGBClassifier` with `tree_method='hist'`):**
   - The `.fit(X, y, sample_weight=w)` method natively accepts floating-point sample weights.
   - Sample weights directly rescale sample gradient $g_i$ and hessian $h_i$ contributions in histogram bin accumulation, exactly preserving the desired loss balance.

---

## 6. Clarification 5: Disambiguated Standardized Notation

To eliminate mathematical ambiguity between Phase 6 unsupervised anomaly detection and Phase 7 semi-supervised classification, the project notation is formally codified:

| Symbol | Mathematical Domain | Operational Meaning | Phase Applied | Example Value |
| :--- | :--- | :--- | :---: | :---: |
| **$c_{\text{pseudo}}$** | $[0.5, 1.0]$ | Pseudo-label upper confidence threshold (admit damaged if $p \ge c_{\text{pseudo}}$) | Phase 7 | $0.85$ (grid: $0.75\text{--}0.90$) |
| **$c_{\text{low}}$** | $[0.0, 0.5]$ | Pseudo-label lower confidence threshold (admit healthy if $p \le c_{\text{low}}$) | Phase 7 | $0.15$ ($1.0 - c_{\text{pseudo}}$) |
| **$\lambda_{\text{cap}}$** | $\mathbb{R}^+$ | Maximum class intake ratio ($N_{\text{dam}} \le \lambda_{\text{cap}} N_{\text{heal}}$) | Phase 7 | $2.0$ |
| **$\theta$** | $\mathbb{R}$ | Window-level anomaly score threshold | Phase 6 | Model-specific decision cutoff |
| **$\tau$** | $[0.0, 1.0]$ | Run-level operational alarm threshold (% anomalous windows required to trigger alarm) | Phase 6 | $10.0\%$ (exploratory) |
| **$\tau^*$** | $[0.0, 1.0]$ | Validation-derived run-level alarm threshold | Phase 6 | $7.0\%$ (Protocol B specific) |
| **$K$** | $\mathbb{N}$ | Labelled budget (physical runs per class) | Phase 7 | $K \in \{1, 2, 4\}$ |
| **$R_t^{(c)}$** | $\mathbb{N}$ | Number of active physical runs representing class $c$ at iteration $t$ | Phase 7 | Run count per class |
| **$N_r$** | $\mathbb{N}$ | Number of active windows from physical run $r$ in training set $\mathcal{D}_t$ | Phase 5, 7 | $122 \le N_r \le 190$ |
| **$w(r, j)$** | $\mathbb{R}^+$ | Sample weight for window $j$ of physical run $r$ | Phase 5, 7 | $\frac{N_t}{2 R_t^{(c)} N_r}$ |

---

## 7. Compliance Verification & Sign-Off Gate

In accordance with execution instructions:
- **No models have been trained or retrained.**
- **No pseudo-labelling routines have been executed.**
- **The underlying dataset (`Dataset/data_100Hz.h5`) and feature caches remain untouched.**
- **All Phase 5 and Phase 6 metrics, tables, and serialized models remain unmodified.**
- **Phase 7.1 implementation is held until review and approval.**

This completes Phase 7.0.2. All five implementation ambiguities are fully resolved with rigorous mathematical proofs, fallback algorithms, and explicit data separation boundaries.

