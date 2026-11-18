# Phase 7.0.1: Semi-Supervised Learning — Experimental Design Corrections

**Project:** Label-Efficient and Operationally Robust Machine Learning for Structural Health Monitoring Using Experimental Bridge Vibration Data  
**Dataset:** Hell Bridge Test Arena (HBTA) Experimental Benchmark (`Dataset/data_100Hz.h5`)  
**Reference Paper:** "Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning" by Hung V. Dang et al. (IEEE TII, 2021)  
**Author:** MCA Dissertation Research  
**Document Version:** 1.0 (Formal Experimental Design Corrections & Final Audit Gate)

---

## 1. Executive Summary & Scope of Corrections

Following the critical review of `phase7_0_experimental_design.md`, this addendum resolves four essential methodological and statistical requirements prior to Phase 7.1 implementation:

1. **Explicit Validation Pool Allocation:** Formally partitions the 40-run training pool into an explicit, disjoint **Validation Pool ($V$)**, a **Labelled Pool ($L$)**, and an **Unlabelled Pool ($U$)**. Identifies the exact physical runs reserved for training-only validation in Protocol B, establishes balanced class representation, proves the feasibility limits of labelled budgets after reserving $V$, and defines the fold-internal validation allocation for Protocol A.
2. **Pseudo-Label Confidence Thresholds & Calibration:** Outlines probability calibration evaluation (Brier score and reliability diagrams), defines a pre-declared threshold sensitivity grid ($\tau \in \{0.75, 0.80, 0.85, 0.90\}$), specifies class-imbalance intake controls to prevent pseudo-damaged label flooding, and formalizes run-by-run pseudo-label tracking.
3. **Run-Aware Pseudo-Labelling Mechanics:** Establishes run-consistency filtering and run-balanced sample weighting to ensure that overlapping windows from long runs do not dominate retraining, while strictly preserving physical run-level integrity.
4. **Statistical Reporting Rigour:** Corrects the characterization of Protocol A's 25 evaluations ($5\text{ folds} \times 5\text{ seeds}$), explicitly reporting them as **repeated fold-and-seed evaluation iterations** across the 50 physical runs of the HBTA benchmark rather than independent physical experiments.

---

## 2. Methodological Correction 1: Explicit Training-Validation Allocation & Partition Architecture

### 2.1 The Need for an Independent Validation Pool
In semi-supervised learning, model selection, confidence threshold tuning ($\tau_{\text{pseudo}}$), and early stopping of self-training iterations must never touch the held-out test set. Simultaneously, validation runs must be excluded from the unlabelled training pool $U$ to prevent models from pseudo-labelling their own validation evaluation data.

Therefore, the 40-run training pool must be explicitly partitioned into:
$$\mathcal{D}_{\text{train\_pool}} = \mathcal{V} \cup \mathcal{L} \cup \mathcal{U}$$
where $\mathcal{V} \cap \mathcal{L} = \emptyset$, $\mathcal{V} \cap \mathcal{U} = \emptyset$, and $\mathcal{L} \cap \mathcal{U} = \emptyset$.

### 2.2 Protocol B Explicit Validation Pool Allocation
To preserve methodological continuity with Phase 5 and Phase 6 while providing balanced validation for binary classification:
- **Validation Pool Size:** Exactly **4 physical runs (10.0% of training pool)**.
- **Healthy Validation Runs (2 Runs):**
  - `MVS_P1_UDS_SM_Y_02` (Sine Sweep, Position P1, Quiet).
  - `MVS_P2_UDS_SM_Y_02` (Sine Sweep, Position P2, Train Active).
  *(Reuses the exact Phase 6 healthy calibration runs, ensuring direct continuity).*
- **Damaged Validation Runs (2 Runs):**
  - `MVS_P1_DS1_SM_Z_01` (DS1 Local Damage: Stringer cut, Position P1, Train Active).
  - `MVS_P2_DS5_SM_Z_01` (DS5 Global Damage: Wind bracing removed, Position P2, Quiet).
  *(Provides balanced representation of Local vs. Global structural damage and Quiet vs. Train traffic).*

### 2.3 Feasible Labelled-Run Budgets After Validation Allocation
After reserving the 4 validation runs from the 40-run training pool, the **remaining active training pool contains exactly 36 physical runs**:
- **Active Healthy Runs:** $8 - 2 = \mathbf{6\text{ runs}}$.
- **Active Damaged Runs:** $32 - 2 = \mathbf{30\text{ runs}}$ (15 Local, 15 Global).

The table below proves the mathematical feasibility of candidate labelled budgets ($K$ runs per class) allocated from this 36-run active pool:

| Budget Level | Labelled Pool ($L$) | Active Unlabelled Pool ($U$) | Reserved Validation Pool ($V$) | Held-Out Test Benchmark ($T$) | Total Dataset Runs | Feasibility Assessment |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Budget 1: Minimal** ($K=1$) | 1 H + 1 D = **2 runs** (5.5%) | 5 H + 29 D = **34 runs** (94.5%) | 2 H + 2 D = **4 runs** | 2 H + 8 D = **10 runs** | **50 runs** | **Highly Feasible.** Extreme label scarcity. Damaged run sampled across seeds. |
| **Budget 2: Low** ($K=2$) | 2 H + 2 D = **4 runs** (11.1%) | 4 H + 28 D = **32 runs** (88.9%) | 2 H + 2 D = **4 runs** | 2 H + 8 D = **10 runs** | **50 runs** | **Primary Recommended Budget.** 1 Local + 1 Global damaged run. |
| **Budget 3: Moderate** ($K=4$) | 4 H + 4 D = **8 runs** (22.2%) | 2 H + 26 D = **28 runs** (77.8%) | 2 H + 2 D = **4 runs** | 2 H + 8 D = **10 runs** | **50 runs** | **Upper Feasible Boundary.** 4 healthy runs leaves 2 unlabelled healthy runs ($U_{\text{healthy}} = 2$). |
| **Budget 4: Infeasible** ($K=6$) | 6 H + 6 D = 12 runs | 0 H + 24 D = 24 runs | 2 H + 2 D = 4 runs | 2 H + 8 D = 10 runs | 50 runs | **MATHEMATICALLY INFEASIBLE.** All 6 active healthy runs labelled $\to \mathbf{\|U_{\text{healthy}}\| = 0}$. Unlabelled pool contains zero healthy runs. |

> [!IMPORTANT]
> **Mathematical Ceiling:** Because the active pool contains exactly 6 healthy runs, **$K = 4$ runs per class is the exact maximum balanced labelled budget possible**. Any budget $K \ge 6$ completely depletes the unlabelled healthy pool, making semi-supervised learning on healthy vibration impossible.

### 2.4 Protocol A Fold-Internal Validation Allocation
In Protocol A, the same principle is applied **strictly fold-internally**:
- In each fold $k \in \{1, 2, 3, 4, 5\}$, the 40 training-pool runs are split into:
  - Validation Pool $V_k$: 2 Healthy + 2 Damaged runs, selected deterministically using `seed = 42 + k`.
  - Active Training Pool: 36 runs (6 Healthy, 30 Damaged).
  - From these 36 runs, for each budget $K \in \{1, 2, 4\}$ and seed $s \in \{42, 101, 202, 303, 404\}$:
    - Labelled Pool $L_{k, s}$: $K$ Healthy + $K$ Damaged runs.
    - Unlabelled Pool $U_{k, s}$: $(6 - K)$ Healthy + $(30 - K)$ Damaged runs.
- **Leakage Prevention:** $V_k$ is completely excluded from $U_{k, s}$, from pseudo-labelling iterations, and from final model fitting. The 10 test runs of fold $k$ remain untouched. Protocol B's validation runs and thresholds are **never reused in Protocol A**.

### 2.5 Partition Flow Diagram

```
                              HBTA BENCHMARK (50 PHYSICAL RUNS)
                                              │
              ┌───────────────────────────────┴───────────────────────────────┐
              ▼                                                               ▼
   PROTOCOL B BENCHMARK (Fixed Split)                         PROTOCOL A (5-Fold Stratified Group CV)
   ├── Held-Out Test Set T: 10 Runs (2 H, 8 D)                ├── Per Fold Test Set T_k: 10 Runs (2 H, 8 D)
   └── Training Pool: 40 Runs (8 H, 32 D)                     └── Per Fold Training Pool: 40 Runs (8 H, 32 D)
       │                                                          │
       ├── Reserved Validation V: 4 Runs (2 H, 2 D)               ├── Fold Validation V_k: 4 Runs (2 H, 2 D)
       │   (Excluded from training & pseudo-labelling)            │   (Derived fold-internally with seed 42+k)
       │                                                          │
       └── Active Pool: 36 Runs (6 H, 30 D)                       └── Active Pool: 36 Runs (6 H, 30 D)
           │                                                          │
           ├── Labelled Pool L: K Healthy + K Damaged                 ├── Labelled Pool L_k: K Healthy + K Damaged
           └── Unlabelled Pool U: (6-K) H + (30-K) D                  └── Unlabelled Pool U_k: (6-K) H + (30-K) D
```

---

## 3. Methodological Correction 2: Pseudo-Label Confidence Thresholds & Imbalance Control

### 3.1 Probability Calibration Assessment
Before applying confidence thresholding to predicted probabilities $P(y = 1 \mid \mathbf{x})$, the probability calibration of the base classifiers (Random Forest and XGBoost) will be evaluated on the reserved validation pool $V$:
- **Brier Score:** $\text{BS} = \frac{1}{N_V} \sum_{i=1}^{N_V} (p_i - y_i)^2$.
- **Reliability Diagrams:** Comparing predicted probability deciles against empirical damage fraction on $V$.
- **Post-Hoc Probability Calibration:** If base classifiers exhibit uncalibrated probabilities (e.g. over-confident tree voting), we evaluate fitting **Platt Scaling (logistic sigmoid)** or **Isotonic Regression** strictly on the validation pool $V$ prior to thresholding.

### 3.2 Pre-Declared Threshold Sensitivity Grid
Rather than presenting $\tau_{\text{pseudo}} = 0.85$ as an unvalidated absolute, we pre-declare a discrete sensitivity grid:
$$\tau_{\text{pseudo}} \in \{0.75, 0.80, 0.85, 0.90\}$$
with symmetric lower thresholds:
$$\tau_{\text{low}} = 1.0 - \tau_{\text{pseudo}} \in \{0.25, 0.20, 0.15, 0.10\}$$
- **Selection Criterion:** On the training-only validation pool $V$, the threshold that maximizes validation Macro F1 while maintaining validation false-positive rate $\le 10\%$ will be identified.
- **Ablation Reporting:** The primary benchmark will use the pre-specified conservative default $\tau_{\text{pseudo}} = 0.85$, and the sensitivity grid will be reported as an explicit ablation table.

### 3.3 Class Imbalance Control in the Pseudo-Label Pool
Because damaged runs outnumber healthy runs by 5:1 in the active unlabelled pool (e.g. 28 damaged vs. 4 healthy runs at Budget 2), unlabelled damaged windows could disproportionately flood the augmented training set, causing confirmation bias and inflating false alarms.

To prevent this pathology, two intake safeguards are enforced:
1. **Intake Ratio Capping:** In any self-training iteration $t$, the number of accepted pseudo-damaged windows is capped relative to accepted pseudo-healthy windows:
   $$N_{\text{pseudo}}^{\text{damaged}} \le \lambda_{\text{cap}} \cdot N_{\text{pseudo}}^{\text{healthy}}$$
   where $\lambda_{\text{cap}} = 2.0$ prevents runaway damage accumulation.
2. **Confidence Asymmetry:** If validation reliability diagrams show higher false-alarm propensity on healthy vibration, asymmetric thresholds are permitted on $V$ (e.g. requiring stricter confidence $\tau_{\text{damaged}} = 0.90$ for damage intake while admitting healthy windows at $\tau_{\text{healthy}} = 0.15$).

### 3.4 Pseudo-Label Logging & Tracking Protocol
In every self-training iteration $t$, the algorithm will log to a diagnostics CSV:
- Number of candidate windows evaluated in $U$.
- Number of accepted pseudo-healthy windows ($N_{\text{pseudo}}^{(0)}$) and pseudo-damaged windows ($N_{\text{pseudo}}^{(1)}$).
- Run-by-run breakdown: physical run ID, ground-truth label (masked during training, inspected post-hoc for research auditing), fraction of windows accepted, and **Pseudo-Label Purity**:
  $$\text{Purity}_t = \frac{\sum_{j \in S_t} \mathbb{I}(\hat{y}_j = y_j^{\text{true}})}{|S_t|}$$

---

## 4. Methodological Correction 3: Run-Aware Pseudo-Labelling Mechanics

### 4.1 Window-Level vs. Run-Level Pseudo-Labelling
In the HBTA benchmark, a physical bridge run is in a single structural state for its entire duration. To avoid physically contradictory assignments (where some windows of a run are labelled healthy and others damaged), we adopt **Window-Level Scoring with Run-Level Consensus Filtering**:

1. **Individual Scoring:** Base model $f_\theta$ generates window-level probabilities $p_{i, j} = P(y=1 \mid \mathbf{x}_{i, j})$ for window $j$ of physical run $r_i \in U$.
2. **Run-Level Consensus Check:** For each run $r_i \in U$:
   - Let $f_{\text{dam}}(r_i) = \frac{1}{N_{r_i}} \sum_{j} \mathbb{I}(p_{i, j} \ge \tau_{\text{pseudo}})$.
   - Let $f_{\text{heal}}(r_i) = \frac{1}{N_{r_i}} \sum_{j} \mathbb{I}(p_{i, j} \le \tau_{\text{low}})$.
   - **Consensus Rule:** If $f_{\text{dam}}(r_i) \ge 0.50$ and $f_{\text{heal}}(r_i) < 0.05$, the high-confidence damaged windows of run $r_i$ are admitted as pseudo-damaged. If $f_{\text{heal}}(r_i) \ge 0.50$ and $f_{\text{dam}}(r_i) < 0.05$, the high-confidence healthy windows are admitted as pseudo-healthy.
   - **Ambiguous Runs:** If a run exhibits mixed or low-confidence predictions ($f_{\text{dam}} < 0.50$ and $f_{\text{heal}} < 0.50$), all its windows remain in $U$ for future iterations.

### 4.2 Run-Balanced Sample Weighting During Retraining
To prevent long experimental runs (up to 190 windows) from exerting greater influence on decision-tree split criteria than shorter runs (122 windows), **run-and-class balanced sample weighting** is applied during all model retraining:
$$w_{i, j} = \frac{1}{N_{\text{class}}(y_{i, j}) \cdot N_{\text{run}}(r_i)}$$
normalized such that $\sum w_{i, j} = N_{\text{total\_samples}}$. This ensures every physical run exerts equal aggregate weight, regardless of duration or window count.

---

## 5. Methodological Correction 4: Rigorous Statistical Terminology & Multi-Level Reporting

### 5.1 Clarification of Repeated Evaluation Terminology
> [!CAUTION]
> **Statistical Independence Correction:** Evaluating 5 cross-validation folds across 5 random seeds produces **25 repeated fold-and-seed evaluation iterations**, NOT 25 independent physical experiments. All iterations operate on the same 50 physical runs of the Hell Bridge Test Arena.

Repeating across 5 seeds evaluates the sensitivity of the model to the **random selection of the labelled physical runs ($L$)** from the training pool.

### 5.2 Multi-Level Reporting Protocol
To provide scientific transparency without obscuring fold-to-fold or seed-to-seed variability, metrics will be reported at three complementary levels:
1. **Grand Summary ($\text{Mean} \pm \text{Std}$):** Aggregated across all 25 fold-and-seed iterations per budget.
2. **Fold-Level Aggregates ($N = 5$ Folds):** Averaging across the 5 seeds for each fold, isolating operational generalisation across physical test runs.
3. **Seed-Level Aggregates ($N = 5$ Seeds):** Averaging across the 5 folds for each seed, isolating sensitivity to labelled-run allocation.
4. **Physical Run Counts:** Every run-level rate will explicitly report the underlying integer counts ($N_{\text{healthy\_runs}}, N_{\text{damaged\_runs}}$).

---

## 6. Revised Master Experiment Matrix

The revised experiment matrix incorporating explicit validation pools, feasible budgets, pre-declared threshold grids, and multi-seed evaluations is presented below:

| Experiment Code | Model Architecture | Labelled Budget ($K$) | Active Unlabelled Pool ($U$) | Validation Pool ($V$) | Test Benchmark ($T$) | Confidence Threshold Grid ($\tau_{\text{pseudo}}$) | Evaluated Seeds | Total Evaluations |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EXP-B-SUP** | RF & XGBoost (Limited Sup) | $K \in \{1, 2, 4\}$ | None (Discarded) | 4 Runs (2 H, 2 D) | Protocol B (10 Runs) | N/A (Supervised) | `[42, 101, 202, 303, 404]` | $2 \times 3 \times 5 = \mathbf{30}$ |
| **EXP-B-SSL** | RF & XGBoost (Self-Training)| $K \in \{1, 2, 4\}$ | 34, 32, 28 Runs | 4 Runs (2 H, 2 D) | Protocol B (10 Runs) | Grid on $V$: $\{0.75, 0.80, 0.85, 0.90\}$ | `[42, 101, 202, 303, 404]` | $2 \times 3 \times 5 = \mathbf{30}$ |
| **EXP-A-SUP** | RF & XGBoost (Limited Sup) | $K \in \{1, 2, 4\}$ | None (Discarded) | Fold-Internal (4 Runs)| Protocol A Folds 1–5 | N/A (Supervised) | `[42, 101, 202, 303, 404]` | $2 \times 3 \times 25 = \mathbf{150}$ |
| **EXP-A-SSL** | RF & XGBoost (Self-Training)| $K \in \{1, 2, 4\}$ | 34, 32, 28 Runs | Fold-Internal (4 Runs)| Protocol A Folds 1–5 | $\tau^*_k$ derived fold-internally | `[42, 101, 202, 303, 404]` | $2 \times 3 \times 25 = \mathbf{150}$ |
| **BENCH-REF** | Phase 5 Supervised & Phase 6 Unsupervised Checkpoints | Full / Zero | Existing Baselines | Existing Splits | Protocol B & Protocol A | Reference Benchmarks | Fixed Checkpoints | Reference Comparisons |

---

## 7. Compliance Verification & Sign-Off Gate

In accordance with execution restrictions:
- **No models have been trained.**
- **No pseudo-labelling or feature recalculations have been performed.**
- **All existing Phase 5 and Phase 6 results, tables, and serialized checkpoints remain unaltered.**
- **HDF5 and cached feature files remain untouched.**
- **Phase 7.1 implementation is held until review and approval.**

This completes Phase 7.0.1. All four methodological issues have been resolved with formal mathematical proofs, leakage safeguards, and clear terminology.

