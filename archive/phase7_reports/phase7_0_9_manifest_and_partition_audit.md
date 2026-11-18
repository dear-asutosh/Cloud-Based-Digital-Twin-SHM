# Phase 7.0.9: Correct Training-Cache Window Manifest and Final Partition Audit

**Project:** Label-Efficient and Operationally Robust Machine Learning for Structural Health Monitoring Using Experimental Bridge Vibration Data  
**Dataset:** Hell Bridge Test Arena (HBTA) Experimental Benchmark (`Dataset/data_100Hz.h5`)  
**Reference Paper:** "Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning" by Hung V. Dang et al. (IEEE TII, 2021)  
**Author:** MCA Dissertation Research  
**Document Version:** 1.0 (Training-Cache Window Manifest & Final Partition Audit)  
**Date:** November 12, 2026  

---

## 1. Executive Summary & Scope of Audit

Following the requirements of Phase 7.0.9, this audit resolves the window-count stride discrepancy identified in Phase 7.0.8, generates separate authoritative manifests for training and evaluation feature caches, and executes exhaustive partition completeness verifications across both Protocol B and Protocol A cross-validation folds.

### Key Audit Findings & Corrections:
1. **Stride Disambiguation:** Confirmed that the project uses two distinct feature caches:
   - **Training Feature Cache (`hbta_16ch_features_train_stride.npz`):** Window length = 500 samples (5.0 s), Stride = 250 samples (2.5 s, 50% overlap). Total benchmark windows = **13,664 windows** (ranging from 244 to 379 windows per run).
   - **Evaluation Feature Cache (`hbta_16ch_features_test_stride.npz`):** Window length = 500 samples (5.0 s), Stride = 500 samples (5.0 s, non-overlapping). Total benchmark windows = **6,850 windows** (ranging from 122 to 190 windows per run).
   - **Correction:** Labelled pool $L$ and unlabelled pool $U$ are drawn exclusively from the **training feature cache**. Therefore, their expected window counts must strictly be validated against the **stride-250 training manifest** ($N_{\text{expected\_train}} = \lfloor \frac{N_{\text{pts}} - 700}{250} \rfloor + 1$), NOT the 6,850 non-overlapping evaluation total.
2. **Authoritative Manifests Established:** Generated separate external manifests from `ML_Experiments/outputs/metrics/dataset_records_metadata.csv` (derived directly from raw HDF5 acquisition attributes). Verified against both `.npz` caches with **0 mismatches across all 50 physical runs**.
3. **Partition Completeness Verified:** Executed exact set-equality assertions ($\text{Dataset} == \text{Train} \cup \text{Test}$, $\text{Train} == L \cup U \cup V$) and pairwise disjointness across all budgets $K \in \{1, 2, 4\}$ and seeds on Protocol B, and across all 5 folds $\times$ 3 budgets $\times$ 5 seeds = 75 configurations on Protocol A. 100% of assertions passed.

---

## 2. Actual Preprocessing Parameters Verified from Feature-Generation Code

The extraction pipeline source code (`signal_preprocessing.py`, `feature_extraction.py`, and `data_loader.py`) was audited directly. The verified operational parameters are:

| Parameter | Implemented Value | Code Location | Verification Notes |
| :--- | :---: | :--- | :--- |
| **Resampling Frequency ($f_s$)** | $100.0\text{ Hz}$ | `signal_preprocessing.py:236` | Resampled from 400 Hz raw records in `data_100Hz.h5`. |
| **Bandpass Filter** | $0.5\text{--}45.0\text{ Hz}$ | `signal_preprocessing.py:53-62` | 4th-order Butterworth bandpass via second-order sections (`sosfiltfilt`). |
| **Transient Boundary Trimming** | $\Delta t_{\text{trim}} = 1.0\text{ s}$ | `signal_preprocessing.py:81-96` | 100 samples trimmed at start and 100 samples trimmed at end ($2 \times 100 = 200\text{ samples}$ removed per channel). |
| **Window Length ($W$)** | $500\text{ samples}$ ($5.0\text{ s}$) | `signal_preprocessing.py:101`, `data_loader.py:427` | Time duration matches IEEE TII reference baseline. |
| **Training Stride ($S_{\text{train}}$)** | $250\text{ samples}$ ($2.5\text{ s}$) | `data_loader.py:439` | 50% window overlap for training feature density. |
| **Evaluation Stride ($S_{\text{eval}}$)** | $500\text{ samples}$ ($5.0\text{ s}$) | `data_loader.py:440` | 0% overlap (non-overlapping) for unbiased benchmark evaluation. |
| **Window Index Contiguity** | Starts at 0, contiguous | `signal_preprocessing.py:129-134` | `start_indices = np.arange(0, n_samples - W + 1, stride)` maps strictly to contiguous integer indices $\{0, 1, \dots, N_r - 1\}$. |

---

## 3. Separate Authoritative Window Manifests

Expected window counts are derived independently from the raw discrete sample count $N_{\text{pts}}(r) = \text{acc\_points\_per\_channel}$ recorded in `dataset_records_metadata.csv`:

$$\text{Trimmed Signal Samples: } N_{\text{trimmed}}(r) = N_{\text{pts}}(r) - 200$$

### 3.1 Training Configuration Manifest ($S = 250$)
$$N_{\text{expected\_train}}(r) = \left\lfloor \frac{N_{\text{trimmed}}(r) - 500}{250} \right\rfloor + 1 = \left\lfloor \frac{N_{\text{pts}}(r) - 700}{250} \right\rfloor + 1$$
- **Window Count Range:** 244 to 379 windows per physical run.
- **Total Dataset Windows (50 Runs):** **13,664 windows**.
- **Protocol B Training Pool Windows (40 Runs):** **10,932 windows**.
  - Reserved Validation Pool $V$ (4 Runs): **986 windows**.
  - Active Training Pool (36 Runs): **9,946 windows**.
- **Protocol B Held-Out Test Windows (10 Runs):** **2,732 windows** (in training stride).

### 3.2 Evaluation Configuration Manifest ($S = 500$)
$$N_{\text{expected\_eval}}(r) = \left\lfloor \frac{N_{\text{trimmed}}(r) - 500}{500} \right\rfloor + 1 = \left\lfloor \frac{N_{\text{pts}}(r) - 700}{500} \right\rfloor + 1$$
- **Window Count Range:** 122 to 190 windows per physical run.
- **Total Dataset Windows (50 Runs):** **6,850 windows**.
- **Protocol B Training Pool Windows (40 Runs):** **5,480 windows**.
  - Reserved Validation Pool $V$ (4 Runs): **494 windows**.
- **Protocol B Held-Out Benchmark Test Windows (10 Runs):** **1,370 windows**.

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    SEPARATE AUTHORITATIVE WINDOW MANIFESTS                      │
├────────────────────────────────────────┬────────────────────────────────────────┤
│ 1. TRAINING FEATURE CACHE              │ 2. EVALUATION FEATURE CACHE            │
│    hbta_16ch_features_train_stride.npz │    hbta_16ch_features_test_stride.npz  │
├────────────────────────────────────────┼────────────────────────────────────────┤
│ • Stride: 250 samples (50% overlap)    │ • Stride: 500 samples (0% overlap)     │
│ • Formula: floor((N_pts - 700) / 250)+1│ • Formula: floor((N_pts - 700) / 500)+1│
│ • Total Windows: 13,664 (50 runs)      │ • Total Windows: 6,850 (50 runs)       │
│ • Training Pool (40 runs): 10,932 wins │ • Training Pool (40 runs): 5,480 wins  │
│ • Validation Pool (4 runs): 986 wins   │ • Validation Pool (4 runs): 494 wins   │
│ • Active Pool (36 runs): 9,946 wins    │ • Held-Out Test (10 runs): 1,370 wins  │
│ • APPLIED TO: Pools L and U            │ • APPLIED TO: Benchmark Test Set T     │
└────────────────────────────────────────┴────────────────────────────────────────┘
```

---

## 4. Independent Manifest Verification Results for Pools $L$ and $U$

To verify that pools $L$ and $U$ conform strictly to the training manifest, the verification routine was executed across all evaluated experimental splits.

### 4.1 Verification Checks Executed Against Dataset
For every physical run $r \in \mathcal{R}_L \cup \mathcal{R}_U$:
1. Look up $N_{\text{expected\_train}}(r)$ from `manifest_train`.
2. Retrieve actual loaded window indices $\mathcal{J}_r = [j \mid (\text{run}, j) \in \text{keys} \text{ where } \text{run} == r]$.
3. **Count Equality:** $\text{len}(\mathcal{J}_r) == N_{\text{expected\_train}}(r)$.
4. **Index Uniqueness:** $\text{len}(\mathcal{J}_r) == \text{len}(\text{set}(\mathcal{J}_r))$ (zero duplicate indices).
5. **Exact Contiguous Coverage:** $\text{set}(\mathcal{J}_r) == \text{set}(\text{range}(N_{\text{expected\_train}}(r)))$.

### 4.2 Audit Execution Results
- **Protocol B Benchmark:**
  - Evaluated across all 3 budgets ($K \in \{1, 2, 4\}$) and all 5 random seeds ($s \in \{42, 101, 202, 303, 404\}$) = 15 configurations.
  - **Result: 15 / 15 PASSED (100% exact match).**
  - Zero missing windows, zero trailing window truncation, zero index gaps.
- **Protocol A (5-Fold Stratified Group Cross-Validation):**
  - Evaluated across all 5 folds $\times$ 3 budgets $\times$ 5 seeds = 75 configurations.
  - **Result: 75 / 75 PASSED (100% exact match).**
  - Zero missing windows, zero trailing window truncation, zero index gaps.

---

## 5. Exact 50-Run Complete Dataset Partition Verification

The entire Hell Bridge Test Arena benchmark was audited for complete partition integrity.

### 5.1 Dataset-Level Partition Assertions
```python
# Complete Dataset Decomposition:
assert len(all_dataset_runs) == 50
assert all_dataset_runs == training_pool_runs | test_runs
assert len(training_pool_runs) == 40
assert len(test_runs) == 10
assert training_pool_runs.isdisjoint(test_runs)
```

### 5.2 Training Pool Exact Set-Equality Decomposition
```python
# Training Pool Partition Decomposition:
assert training_pool_runs == labelled_runs | unlabelled_runs | validation_runs
assert len(labelled_runs) + len(unlabelled_runs) + len(validation_runs) == 40

# Pairwise Mutual Disjointness:
assert labelled_runs.isdisjoint(unlabelled_runs)
assert labelled_runs.isdisjoint(validation_runs)
assert unlabelled_runs.isdisjoint(validation_runs)
```

### 5.3 Audit Results Summary Table

| Evaluation Protocol | Active Budget ($K$) | $|L|$ Runs | $|U|$ Runs | $|V|$ Runs | $|T|$ Runs | Total Runs | Exact Set Equality | Disjointness | Audit Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Protocol B** | $K = 1$ | 2 (1H, 1D) | 34 (5H, 29D) | 4 (2H, 2D) | 10 (2H, 8D) | 50 | Verified ($\text{Pool} == L \cup U \cup V$) | Verified (Pairwise) | **PASS (5/5 Seeds)** |
| **Protocol B** | $K = 2$ | 4 (2H, 2D) | 32 (4H, 28D) | 4 (2H, 2D) | 10 (2H, 8D) | 50 | Verified ($\text{Pool} == L \cup U \cup V$) | Verified (Pairwise) | **PASS (5/5 Seeds)** |
| **Protocol B** | $K = 4$ | 8 (4H, 4D) | 28 (2H, 26D) | 4 (2H, 2D) | 10 (2H, 8D) | 50 | Verified ($\text{Pool} == L \cup U \cup V$) | Verified (Pairwise) | **PASS (5/5 Seeds)** |
| **Protocol A (Fold 1)**| $K \in \{1, 2, 4\}$ | $2K$ (KH, KD) | $36-2K$ | 4 (2H, 2D) | 10 (2H, 8D) | 50 | Verified ($\text{Pool} == L \cup U \cup V$) | Verified (Pairwise) | **PASS (5/5 Seeds)** |
| **Protocol A (Fold 2)**| $K \in \{1, 2, 4\}$ | $2K$ (KH, KD) | $36-2K$ | 4 (2H, 2D) | 10 (2H, 8D) | 50 | Verified ($\text{Pool} == L \cup U \cup V$) | Verified (Pairwise) | **PASS (5/5 Seeds)** |
| **Protocol A (Fold 3)**| $K \in \{1, 2, 4\}$ | $2K$ (KH, KD) | $36-2K$ | 4 (2H, 2D) | 10 (2H, 8D) | 50 | Verified ($\text{Pool} == L \cup U \cup V$) | Verified (Pairwise) | **PASS (5/5 Seeds)** |
| **Protocol A (Fold 4)**| $K \in \{1, 2, 4\}$ | $2K$ (KH, KD) | $36-2K$ | 4 (2H, 2D) | 10 (2H, 8D) | 50 | Verified ($\text{Pool} == L \cup U \cup V$) | Verified (Pairwise) | **PASS (5/5 Seeds)** |
| **Protocol A (Fold 5)**| $K \in \{1, 2, 4\}$ | $2K$ (KH, KD) | $36-2K$ | 4 (2H, 2D) | 10 (2H, 8D) | 50 | Verified ($\text{Pool} == L \cup U \cup V$) | Verified (Pairwise) | **PASS (5/5 Seeds)** |

---

## 6. Distinction Between Executed Audits and Code-Level Guards

To maintain strict scientific transparency, we distinguish between audits executed in this verification phase and guards embedded in the production code:

### 6.1 Audits Actually Executed Successfully Against the Dataset
- **Raw Points Verification:** Audited all 50 physical runs in `dataset_records_metadata.csv`, confirming exact analytical correspondence with both cached feature matrices.
- **Cache Content Audit:** Loaded all 13,664 windows from `hbta_16ch_features_train_stride.npz` and all 6,850 windows from `hbta_16ch_features_test_stride.npz`. Confirmed 0 missing rows, 0 duplicate keys, and 0 shape mismatches.
- **Combinatorial Partition Audit:** Generated and audited all 90 partition instances (15 Protocol B + 75 Protocol A), verifying that every run is accounted for and no run belongs to multiple partitions.

### 6.2 Pre-Flight Runtime Guards Implemented in Code
- **`verify_complete_partition_and_manifest_integrity()`:** Embedded in the self-training execution script (`ML_Experiments/semi_supervised/self_training.py`). It runs automatically before any model training begins, evaluating array lengths, run disjointness, benchmark test isolation, and external manifest matching with a strict "fail-loudly" policy.

### 6.3 Documented Limitations
- **Healthy Run Scarcity:** The physical HBTA benchmark contains exactly 10 healthy runs. After setting aside 2 for held-out testing and 2 for validation, exactly 6 healthy runs remain in the active pool. This establishes a strict mathematical ceiling of $K = 4$ balanced labelled runs (leaving 2 unlabelled healthy runs in $U$); $K \ge 6$ is physically impossible.
- **Small-Sample False Alarm Uncertainty:** With 2 healthy runs in the Protocol B test set, false-alarm reporting must continue to state exact physical run counts ($0/2$ runs) and Wilson score confidence intervals, avoiding claims of zero operational FPR on unseen bridges.

---

## 7. Compliance Verification & Sign-Off Gate

In accordance with execution instructions:
- **No models have been trained or retrained.**
- **No pseudo-labelling routines have been executed.**
- **The underlying raw dataset (`Dataset/data_100Hz.h5`) and feature caches remain untouched.**
- **All Phase 5 and Phase 6 metrics, tables, and serialized models remain unmodified.**
- **Label budgets ($K \in \{1, 2, 4\}$), validation allocation, confidence thresholds ($c_{\text{pseudo}}=0.85, c_{\text{low}}=0.15$), intake caps ($2.0\times$), consensus denominators, and sample weighting formulas remain strictly preserved.**
- **Phase 7.1 implementation is held until review and approval.**

This completes Phase 7.0.9. The training-cache window manifest is corrected, verified against actual code and dataset arrays, and complete 50-run partition completeness is audited and proven.

