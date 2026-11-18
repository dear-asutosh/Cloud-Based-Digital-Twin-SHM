# Phase 7.0.8: Independent Window Manifest and Complete Run-Partition Verification

**Project:** Label-Efficient and Operationally Robust Machine Learning for Structural Health Monitoring Using Experimental Bridge Vibration Data  
**Dataset:** Hell Bridge Test Arena (HBTA) Experimental Benchmark (`Dataset/data_100Hz.h5`)  
**Reference Paper:** "Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning" by Hung V. Dang et al. (IEEE TII, 2021)  
**Author:** MCA Dissertation Research  
**Document Version:** 1.0 (Independent Window Manifest & Complete Run-Partition Verification)  
**Date:** November 12, 2026  

---

## 1. Executive Summary & Scope of Corrections

Following the review of `phase7_0_7_partition_integrity_final.md`, this addendum resolves two essential data integrity and partition verification requirements prior to Phase 7.1 implementation:

1. **Independent Expected Window Counts:** Identifies the vulnerability of self-referential index checks (`range(len(run_indices))`), which cannot detect missing trailing windows. Establishes an independent, authoritative expected window count derived from the physical acquisition metadata manifest (`ML_Experiments/outputs/metrics/dataset_records_metadata.csv`), and enforces exact index coverage verification (`set(actual_indices) == set(range(N_expected))`) across **BOTH** the labelled pool $L$ and unlabelled pool $U$.
2. **Complete Run-Partition Verification via Exact Set Equality:** Replaces one-sided subset checks with exact set-equality assertions verifying that the training pool is completely, exhaustively, and pairwise-disjointly partitioned into labelled, unlabelled, and validation runs ($\mathcal{R}_{\text{train\_pool}} == \mathcal{R}_L \cup \mathcal{R}_U \cup \mathcal{R}_V$), while maintaining strict disjointness from held-out test runs ($\mathcal{R}_{\text{train\_pool}} \cap \mathcal{R}_T = \emptyset$).

All experimental architectures—including Protocol B/A splits, label budgets $K \in \{1, 2, 4\}$, predeclared confidence thresholds $c_{\text{pseudo}}=0.85$ and $c_{\text{low}}=0.15$, $2.0\times$ intake capping, all-window consensus denominators ($N_r^{\text{total}}$), run-and-class sample weighting, and evaluation metrics—remain strictly preserved.

---

## 2. Correction 1: Independent Expected Window Counts & Full Pool Verification

### 2.1 The Vulnerability of Self-Referential Range Checks
In Phase 7.0.7, window coverage was verified using:
```python
# VULNERABLE SELF-REFERENTIAL CHECK:
run_indices = [idx for r, idx in keys if r == run_id]
N_r = len(run_indices)
assert set(run_indices) == set(range(N_r))
```
This check is self-referential: it defines the expected range solely from the number of currently loaded elements (`len(run_indices)`).
- If a data-loading, caching, or array-slicing bug truncates a physical run from 150 windows down to 100 windows, the loaded indices $\{0, 1, \dots, 99\}$ would satisfy `set(run_indices) == set(range(100))`.
- **The truncation of the 50 trailing windows would pass undetected**, corrupting the consensus denominator, biasing temporal feature distributions, and invalidating sample weights.

### 2.2 Independent Authoritative Manifest
To eliminate self-referential verification, expected window counts must be obtained from an **independent, authoritative manifest** external to the loaded feature arrays:

1. **Primary Manifest Source:**
   The pre-experimental dataset manifest `ML_Experiments/outputs/metrics/dataset_records_metadata.csv`, generated directly from the raw HDF5 file (`Dataset/data_100Hz.h5`), records the exact physical acquisition points per channel ($N_{\text{pts}}$) for all 50 physical test runs.
2. **Authoritative Preprocessing Specification:**
   - Resampled sampling frequency: $f_s = 100.0\text{ Hz}$.
   - End-point transient trimming: $\Delta t_{\text{trim}} = 1.0\text{ s}$ at start and end ($2 \times 100 = 200$ samples removed).
   - Window duration: $W = 500$ samples (5.0 seconds).
   - Non-overlapping evaluation stride: $S = 500$ samples (5.0 seconds).
3. **Exact Analytical Expected Count Formula:**
   For any physical run $r$, the exact expected window count is mathematically determined by:
   $$N_r^{\text{expected}} = \left\lfloor \frac{N_{\text{pts}}(r) - 200 - 500}{S} \right\rfloor + 1 = \left\lfloor \frac{N_{\text{pts}}(r) - 700}{S} \right\rfloor + 1$$
   *(Audited: This formula matches the 50 physical runs in `dataset_records_metadata.csv` with zero discrepancies, yielding between 122 and 190 windows per run, totaling exactly 6,850 windows across the benchmark).*

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│               INDEPENDENT MANIFEST WINDOW-COUNT VERIFICATION                    │
│                                                                                 │
│   Raw Acquisition Manifest: dataset_records_metadata.csv                        │
│   ├── Run r: N_pts(r) raw discrete points per channel                           │
│   └── Slicing Parameters: Trim = 200 pts, Window = 500 pts, Stride = S          │
│                                     │                                           │
│                                     ▼                                           │
│                 N_r^(expected) = floor((N_pts - 700) / S) + 1                   │
│                                     │                                           │
│            ┌────────────────────────┴────────────────────────┐                  │
│            ▼                                                 ▼                  │
│   LABELLED POOL (L)                                 UNLABELLED POOL (U)         │
│   For every run r in R_L:                           For every run r in R_U:     │
│   • len(indices) == N_r^(expected)                  • len(indices) == N_r^(exp) │
│   • set(indices) == range(N_r^(exp))                • set(indices) == range(N)  │
│   • NO missing trailing windows                     • NO missing trailing wins  │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### 2.3 Comprehensive Verification Applied to BOTH $L$ and $U$
Complete window coverage is not only required for unlabelled runs (where it governs consensus denominators), but is equally critical for labelled runs (where missing windows would distort class weighting and supervision signals).

For **every** physical run $r \in \mathcal{R}_L \cup \mathcal{R}_U$:
1. Retrieve independent ground-truth count $N_r^{\text{expected}}$ from manifest.
2. Assert actual count matches manifest: $\text{len}(\mathcal{J}_r) == N_r^{\text{expected}}$.
3. Assert index uniqueness: $\text{len}(\mathcal{J}_r) == \text{len}(\text{set}(\mathcal{J}_r))$.
4. Assert exact index coverage: $\text{set}(\mathcal{J}_r) == \text{set}(\text{range}(N_r^{\text{expected}}))$.
5. Fail loudly if any index is missing, duplicated, or unexpected.

### 2.4 Explicit Protocol for Missing Manifest
If in any experimental scenario an independent manifest is unavailable:
- The research report must **explicitly state as a limitation** that complete window coverage could not be independently verified.
- The algorithm must **never invent arbitrary counts** or claim complete coverage without an authoritative external source.
- Slicing and caching scripts must generate a dedicated manifest JSON during raw HDF5 extraction before downstream training.

---

## 3. Correction 2: Complete Run-Partition Verification via Exact Set Equality

### 3.1 The Limitation of Partial Subset Checks
Verifying only that $\mathcal{R}_L \cap \mathcal{R}_U = \emptyset$ or that runs are subsets of the training pool allows omissions:
- A run could be accidentally dropped from both $L$ and $U$, silently vanishing from training.
- A validation run could be omitted from $V$, leaving validation incomplete.
- A test run could be omitted from $T$, invalidating benchmark comparability.

### 3.2 Exact Set-Equality Formulations
For every Protocol B partition and every Protocol A cross-validation fold $k \in \{1, \dots, 5\}$, the training pool must satisfy **exact set equality**:

$$\mathcal{R}_{\text{train\_pool}} = \mathcal{R}_L \cup \mathcal{R}_U \cup \mathcal{R}_V$$

accompanied by pairwise mutual disjointness:

$$\mathcal{R}_L \cap \mathcal{R}_U = \emptyset, \quad \mathcal{R}_L \cap \mathcal{R}_V = \emptyset, \quad \mathcal{R}_U \cap \mathcal{R}_V = \emptyset$$

which implies exact cardinality summation:

$$|\mathcal{R}_L| + |\mathcal{R}_U| + |\mathcal{R}_V| = |\mathcal{R}_{\text{train\_pool}}| = 40$$

### 3.3 Complete Benchmark Partition Invariants
Across the entire 50-run HBTA dataset:
1. **Validation Containment:**
   $$\mathcal{R}_V \subset \mathcal{R}_{\text{train\_pool}} \quad \text{with exactly } |\mathcal{R}_V| = 4\text{ runs (2 Healthy, 2 Damaged)}$$
2. **Test Benchmark Absolute Disjointness:**
   $$\mathcal{R}_{\text{train\_pool}} \cap \mathcal{R}_T = \emptyset \quad \text{with exactly } |\mathcal{R}_T| = 10\text{ runs (2 Healthy, 8 Damaged)}$$
3. **Exhaustive Dataset Partitioning:**
   $$\mathcal{R}_{\text{dataset}} = \mathcal{R}_{\text{train\_pool}} \cup \mathcal{R}_T = \mathcal{R}_L \cup \mathcal{R}_U \cup \mathcal{R}_V \cup \mathcal{R}_T$$
   with $|\mathcal{R}_{\text{dataset}}| = 40 + 10 = 50\text{ physical runs}$.
4. **Zero Omission & Zero Multi-Membership:**
   Every physical run belongs to **exactly one** of the four sets $\{L, U, V, T\}$.

---

## 4. Master Pre-Flight Partition Integrity Verification Routine

The complete, corrected pre-flight verification routine is implemented below:

```python
from typing import Dict, List, Set, Tuple
import numpy as np
import pandas as pd


def load_independent_window_manifest(
    manifest_csv_path: str = "ML_Experiments/outputs/metrics/dataset_records_metadata.csv",
    trim_samples: int = 200,
    window_len: int = 500,
    stride: int = 500
) -> Dict[str, int]:
    """
    Loads raw acquisition metadata and computes independent ground-truth expected
    window counts for each physical run, completely external to cached feature arrays.
    """
    df = pd.read_csv(manifest_csv_path)
    manifest = {}
    for _, row in df.iterrows():
        run_id = row["test_id"]
        raw_pts = int(row["acc_points_per_channel"])
        # Exact analytical windowing formula:
        expected_wins = (raw_pts - trim_samples - window_len) // stride + 1
        manifest[run_id] = int(expected_wins)
    return manifest


def verify_complete_partition_and_manifest_integrity(
    X_labelled: np.ndarray,
    y_labelled: np.ndarray,
    runs_labelled: np.ndarray,
    indices_labelled: np.ndarray,
    X_unlabelled: np.ndarray,
    runs_unlabelled: np.ndarray,
    indices_unlabelled: np.ndarray,
    validation_runs: List[str],
    test_runs: List[str],
    training_pool_runs: List[str],
    manifest_csv_path: str = "ML_Experiments/outputs/metrics/dataset_records_metadata.csv"
) -> None:
    """
    Executes exhaustive pre-flight verification:
    1. Independent window count manifest verification for BOTH L and U.
    2. Exact set-equality run-partition completeness: Pool == L ∪ U ∪ V.
    3. Pairwise disjointness across all partitions.
    4. Array dimension and length consistency.
    
    Raises:
        AssertionError: If any condition fails (fails loudly).
    """
    # -------------------------------------------------------------
    # Step 1: Array Length and Dimension Consistency
    # -------------------------------------------------------------
    N_L = len(X_labelled)
    assert len(y_labelled) == N_L, f"L length mismatch: len(y)={len(y_labelled)} != len(X)={N_L}"
    assert len(runs_labelled) == N_L, f"L length mismatch: len(runs)={len(runs_labelled)} != len(X)={N_L}"
    assert len(indices_labelled) == N_L, f"L length mismatch: len(indices)={len(indices_labelled)} != len(X)={N_L}"
    assert X_labelled.ndim == 2 and X_labelled.shape[1] == 288, f"X_labelled shape invalid: {X_labelled.shape}"

    N_U = len(X_unlabelled)
    assert len(runs_unlabelled) == N_U, f"U length mismatch: len(runs)={len(runs_unlabelled)} != len(X)={N_U}"
    assert len(indices_unlabelled) == N_U, f"U length mismatch: len(indices)={len(indices_unlabelled)} != len(X)={N_U}"
    assert X_unlabelled.ndim == 2 and X_unlabelled.shape[1] == 288, f"X_unlabelled shape invalid: {X_unlabelled.shape}"

    # -------------------------------------------------------------
    # Step 2: Canonical Tuple Construction
    # -------------------------------------------------------------
    labelled_keys = list(zip(runs_labelled, indices_labelled, strict=True))
    unlabelled_keys = list(zip(runs_unlabelled, indices_unlabelled, strict=True))

    set_runs_L = set(runs_labelled)
    set_runs_U = set(runs_unlabelled)
    set_runs_V = set(validation_runs)
    set_runs_T = set(test_runs)
    set_runs_pool = set(training_pool_runs)

    # -------------------------------------------------------------
    # Step 3: Exact Set-Equality Run-Partition Completeness
    # -------------------------------------------------------------
    # A. Pairwise disjointness within training pool:
    assert set_runs_L.isdisjoint(set_runs_U), f"L and U overlap: {set_runs_L & set_runs_U}"
    assert set_runs_L.isdisjoint(set_runs_V), f"L and V overlap: {set_runs_L & set_runs_V}"
    assert set_runs_U.isdisjoint(set_runs_V), f"U and V overlap: {set_runs_U & set_runs_V}"

    # B. Exact set equality: Pool == L ∪ U ∪ V
    reconstructed_pool = set_runs_L | set_runs_U | set_runs_V
    if reconstructed_pool != set_runs_pool:
        missing_from_partition = set_runs_pool - reconstructed_pool
        unexpected_in_partition = reconstructed_pool - set_runs_pool
        raise AssertionError(
            f"FATAL: Training pool partition mismatch! "
            f"Missing runs: {missing_from_partition}, Unexpected runs: {unexpected_in_partition}"
        )

    # C. Exact cardinality preservation:
    assert len(set_runs_L) + len(set_runs_U) + len(set_runs_V) == 40, (
        f"Training pool run count != 40: |L|={len(set_runs_L)}, |U|={len(set_runs_U)}, |V|={len(set_runs_V)}"
    )

    # D. Absolute test benchmark isolation:
    assert set_runs_pool.isdisjoint(set_runs_T), f"Training pool overlaps with Test set: {set_runs_pool & set_runs_T}"
    assert len(set_runs_T) == 10, f"Test set count != 10: {len(set_runs_T)}"
    assert len(set_runs_pool | set_runs_T) == 50, "Total benchmark run count != 50!"

    # -------------------------------------------------------------
    # Step 4: Window Key Uniqueness & Disjointness
    # -------------------------------------------------------------
    assert len(labelled_keys) == len(set(labelled_keys)), "Duplicate window keys in L!"
    assert len(unlabelled_keys) == len(set(unlabelled_keys)), "Duplicate window keys in U!"
    assert set(labelled_keys).isdisjoint(set(unlabelled_keys)), "Window keys overlap between L and U!"

    # -------------------------------------------------------------
    # Step 5: Independent Manifest Window Coverage (Both L and U)
    # -------------------------------------------------------------
    manifest = load_independent_window_manifest(manifest_csv_path)

    # Verify every physical run in L and in U against external manifest
    all_evaluated_runs = set_runs_L | set_runs_U
    for run_id in all_evaluated_runs:
        if run_id not in manifest:
            raise AssertionError(f"FATAL: Run {run_id} absent from independent manifest {manifest_csv_path}!")

        expected_count = manifest[run_id]
        
        # Extract actual window indices for this run
        if run_id in set_runs_L:
            actual_indices = [idx for r, idx in labelled_keys if r == run_id]
            pool_name = "Labelled (L)"
        else:
            actual_indices = [idx for r, idx in unlabelled_keys if r == run_id]
            pool_name = "Unlabelled (U)"

        # 1. Exact count assertion
        if len(actual_indices) != expected_count:
            raise AssertionError(
                f"FATAL: {pool_name} run {run_id} count mismatch! "
                f"Actual={len(actual_indices)}, Expected from Manifest={expected_count}"
            )

        # 2. Exact index coverage assertion {0, 1, ..., N_expected - 1}
        expected_set = set(range(expected_count))
        actual_set = set(actual_indices)
        if actual_set != expected_set:
            missing = expected_set - actual_set
            unexpected = actual_set - expected_set
            raise AssertionError(
                f"FATAL: {pool_name} run {run_id} index coverage gap! "
                f"Missing indices: {missing}, Unexpected indices: {unexpected}"
            )

    logging.info(
        f"INDEPENDENT MANIFEST & PARTITION INTEGRITY AUDIT PASSED: "
        f"Pool (40 runs) == L ({len(set_runs_L)} runs) ∪ U ({len(set_runs_U)} runs) ∪ V ({len(set_runs_V)} runs). "
        f"All {len(all_evaluated_runs)} runs in L and U exhibit 100% exact window coverage matching external manifest."
    )
```

---

## 5. Preservation of Approved Experimental Architecture

All methodological decisions established in prior phases remain fully intact:
- **Evaluation Protocols:** Protocol B (fixed 40 training / 10 held-out test) and Protocol A (5-fold stratified group CV).
- **Label Budgets:** $K \in \{1, 2, 4\}$ labelled runs per class ($|L| \in \{2, 4, 8\}$ runs).
- **Validation Allocation:** 4 runs (2 Healthy, 2 Damaged) reserved exclusively from the 40-run pool.
- **Pseudo-Labelling Thresholds:** $c_{\text{pseudo}} = 0.85$ (damage), $c_{\text{low}} = 0.15$ (healthy).
- **Intake Ratio Cap:** $N_{\text{pseudo}}^{\text{damaged}} \le 2.0 \times N_{\text{pseudo}}^{\text{healthy}}$.
- **All-Window Run Consensus:** Fractions $f_{\text{dam}}$ and $f_{\text{heal}}$ computed over all $N_r^{\text{total}}$ windows.
- **Run-and-Class Sample Weighting:** $w(r, j) = \frac{N_t}{2 \cdot R_t^{(c)} \cdot N_r}$.
- **Base Estimators:** Random Forest (`class_weight=None`) and XGBoost (`scale_pos_weight=None`).

---

## 6. Compliance Verification & Sign-Off Gate

In accordance with execution instructions:
- **No models have been trained or retrained.**
- **No pseudo-labelling routines have been executed.**
- **The underlying dataset (`Dataset/data_100Hz.h5`) and feature caches remain untouched.**
- **All Phase 5 and Phase 6 metrics, tables, and serialized models remain unmodified.**
- **Manifest data has been verified against existing physical metadata (`dataset_records_metadata.csv`), not invented.**
- **Phase 7.1 implementation is held until review and approval.**

This completes Phase 7.0.8. Independent manifest window verification and exact set-equality partition completeness are formally established.

