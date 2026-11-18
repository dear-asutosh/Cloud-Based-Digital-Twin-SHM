# Phase 7.0.7: Physical-Run Partition Integrity and Window Coverage

**Project:** Label-Efficient and Operationally Robust Machine Learning for Structural Health Monitoring Using Experimental Bridge Vibration Data  
**Dataset:** Hell Bridge Test Arena (HBTA) Experimental Benchmark (`Dataset/data_100Hz.h5`)  
**Reference Paper:** "Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning" by Hung V. Dang et al. (IEEE TII, 2021)  
**Author:** MCA Dissertation Research  
**Document Version:** 1.0 (Physical-Run Partition Integrity & Window Coverage Final Safeguards)  
**Date:** November 12, 2026  

---

## 1. Executive Summary & Scope of Safeguards

Following the completion of `phase7_0_6_consensus_and_split_integrity.md`, this addendum codifies three final data-engineering and runtime integrity assertions required before commencing Phase 7.1 model development:

1. **Physical-Run-Level Disjointness:** Formulates strict run-level disjointness between labelled pool $L$ and unlabelled pool $U$ (`set(labelled_runs).isdisjoint(set(unlabelled_runs))`), guaranteeing that entire physical bridge experiments are assigned atomically to either $L$ or $U$, with zero window-sharing across pools.
2. **Strict Array-Length & Dimension Consistency:** Mandates explicit pre-flight length and shape checks across all feature arrays, label vectors, run ID lists, and window index sequences, completely eliminating the hazard of silent truncation by Python's `zip()`.
3. **Complete Physical-Run Window Coverage:** Enforces contiguous window index verification for every physical run in $U$, asserting that window indices form the exact, complete sequence $\{0, 1, \dots, N_r - 1\}$ without missing, duplicated, or silently dropped windows.

All foundational experimental protocols—including Protocol B (40 training / 10 held-out test), Protocol A (5-fold stratified group CV), label budgets $K \in \{1, 2, 4\}$, predeclared thresholds $c_{\text{pseudo}}=0.85$ and $c_{\text{low}}=0.15$, $2.0\times$ intake capping, all-window consensus denominators ($N_r^{\text{total}}$), and run-and-class sample weighting—remain invariant.

---

## 2. Safeguard 1: Physical-Run-Level Partition Disjointness

### 2.1 The Requirement for Whole-Run Allocation
In structural health monitoring of the Hell Bridge Test Arena, vibration signals are acquired during continuous physical experimental runs under a constant structural condition (Undamaged UDS or Damage States DS1–DS8).

Window-level key disjointness alone ($\text{keys}_L \cap \text{keys}_U = \emptyset$) is insufficient to guarantee physical separation: an errant slicing routine could allocate early windows of physical run $r$ into $L$ and later windows into $U$. While window keys would remain technically disjoint, this would constitute severe temporal autocorrelation leakage, as the model would be supervised on vibration dynamics from the exact same bridge test run it is attempting to pseudo-label.

### 2.2 Physical-Run Disjointness Assertion
To guarantee whole-run allocation, the physical run identifiers of labelled pool $L$ and unlabelled pool $U$ must be strictly disjoint:

$$\mathcal{R}_L \cap \mathcal{R}_U = \emptyset \iff \text{set}(\text{labelled\_runs}).\text{isdisjoint}(\text{set}(\text{unlabelled\_runs})) == \text{True}$$

When combined with the reserved validation pool $\mathcal{R}_V$ and held-out test benchmark $\mathcal{R}_T$, the four run sets form a pairwise mutually disjoint partition of the HBTA experimental dataset:

$$\begin{cases}
\mathcal{R}_L \cap \mathcal{R}_U = \emptyset \\
\mathcal{R}_L \cap \mathcal{R}_V = \emptyset \\
\mathcal{R}_U \cap \mathcal{R}_V = \emptyset \\
(\mathcal{R}_L \cup \mathcal{R}_U \cup \mathcal{R}_V) \cap \mathcal{R}_T = \emptyset
\end{cases}$$

#### Failure Policy:
If any physical run appears in both $\mathcal{R}_L$ and $\mathcal{R}_U$, the verification routine immediately raises a fatal `AssertionError`, halting execution before model training begins.

---

## 3. Safeguard 2: Array-Length & Dimension Consistency

### 3.1 The Silent Truncation Hazard of Python `zip()`
In Python, the standard `zip(a, b, c)` function terminates when the shortest input iterable is exhausted. If an upstream indexing bug causes `runs_labelled` or `indices_labelled` to have fewer elements than `X_labelled`:
- Standard `zip()` silently drops the trailing elements without error.
- Tuple pairs become misaligned, associating features with the wrong physical run or window index.
- Validation checks operating on the zipped output fail to detect the dropped samples.

### 3.2 Explicit Pre-Flight Length & Shape Assertions
Before any pairing, zipping, or key construction is performed, array lengths and feature dimensions are explicitly verified:

#### A. Labelled Pool Array Assertions:
```python
N_L = len(X_labelled)
assert len(y_labelled) == N_L, f"Length mismatch: len(y_labelled)={len(y_labelled)} != len(X_labelled)={N_L}"
assert len(runs_labelled) == N_L, f"Length mismatch: len(runs_labelled)={len(runs_labelled)} != len(X_labelled)={N_L}"
assert len(indices_labelled) == N_L, f"Length mismatch: len(indices_labelled)={len(indices_labelled)} != len(X_labelled)={N_L}"
assert X_labelled.ndim == 2, f"Dimension error: X_labelled.ndim={X_labelled.ndim} != 2"
assert X_labelled.shape[1] == 288, f"Feature count error: X_labelled.shape[1]={X_labelled.shape[1]} != 288"
```

#### B. Unlabelled Pool Array Assertions:
```python
N_U = len(X_unlabelled)
assert len(runs_unlabelled) == N_U, f"Length mismatch: len(runs_unlabelled)={len(runs_unlabelled)} != len(X_unlabelled)={N_U}"
assert len(indices_unlabelled) == N_U, f"Length mismatch: len(indices_unlabelled)={len(indices_unlabelled)} != len(X_unlabelled)={N_U}"
assert X_unlabelled.ndim == 2, f"Dimension error: X_unlabelled.ndim={X_unlabelled.ndim} != 2"
assert X_unlabelled.shape[1] == 288, f"Feature count error: X_unlabelled.shape[1]={X_unlabelled.shape[1]} != 288"
```

#### C. Strict Tuple Construction:
Once lengths are verified, tuple construction uses `zip(..., strict=True)` (Python 3.10+) as a secondary programmatic defense:
```python
labelled_keys = list(zip(runs_labelled, indices_labelled, strict=True))
unlabelled_keys = list(zip(runs_unlabelled, indices_unlabelled, strict=True))
```

---

## 4. Safeguard 3: Complete Physical-Run Window Coverage

### 4.1 Motivation & Consensus Denominator Reliability
In Phase 7.0.6, run-level consensus was defined strictly across **ALL** $N_r^{\text{total}}$ windows of physical run $r$:
$$f_{\text{dam}}(r) = \frac{1}{N_r^{\text{total}}} \sum_{j=0}^{N_r^{\text{total}}-1} \mathbb{I}(p_{r, j} \ge c_{\text{pseudo}})$$

For this denominator to remain mathematically exact and physically meaningful:
- Every physical run allocated to the unlabelled pool must be present in its entirety.
- No windows may be dropped, skipped, duplicated, or filled with placeholder values.
- The window index sequence for run $r$ must form the complete, contiguous set of integers $\{0, 1, \dots, N_r - 1\}$.

### 4.2 Exact Window Index Coverage Verification
For every physical run $r \in \mathcal{R}_U$, the verification engine inspects its assigned window indices:

1. Let $\mathcal{J}_r = [j \mid (\text{run}, j) \in \text{unlabelled\_keys} \text{ where } \text{run} == r]$.
2. Let $N_r = \text{len}(\mathcal{J}_r)$.
3. **No Duplicate Windows within Run:**
   $$\text{len}(\mathcal{J}_r) == \text{len}(\text{set}(\mathcal{J}_r))$$
4. **Contiguous Index Coverage:**
   The set of indices must be identical to the contiguous range $\{0, 1, \dots, N_r - 1\}$:
   $$\text{set}(\mathcal{J}_r) == \text{set}(\text{range}(N_r))$$
5. **Physical Window Count Bound:**
   The total window count $N_r$ must conform to the physical benchmark range established in the dataset profile:
   $$122 \le N_r \le 190$$

```python
for run_id in set(runs_unlabelled):
    run_indices = [idx for r, idx in unlabelled_keys if r == run_id]
    N_r = len(run_indices)
    
    # Check 1: Zero duplicate indices within run
    if len(run_indices) != len(set(run_indices)):
        raise AssertionError(f"FATAL: Physical run {run_id} contains duplicate window indices!")
        
    # Check 2: Exact contiguous integer sequence {0, 1, ..., N_r - 1}
    expected_indices = set(range(N_r))
    actual_indices = set(run_indices)
    if actual_indices != expected_indices:
        missing = expected_indices - actual_indices
        unexpected = actual_indices - expected_indices
        raise AssertionError(
            f"FATAL: Physical run {run_id} window coverage incomplete! "
            f"Missing indices: {missing}, Unexpected indices: {unexpected}"
        )
        
    # Check 3: Conformance to HBTA physical run length bounds
    if not (122 <= N_r <= 190):
        raise AssertionError(
            f"FATAL: Physical run {run_id} has {N_r} windows, outside expected HBTA range [122, 190]!"
        )
```

### 4.3 Prohibition of Silent Remediation
The data loader is strictly prohibited from silently filling missing windows, dropping incomplete runs, or deduplicating corrupted arrays. Any coverage gap must immediately raise an exception.

---

## 5. Master Pre-Flight Partition Integrity Verification Function

The unified pre-flight verification function synthesizing all safeguards is specified below:

```python
def verify_preflight_partition_integrity(
    X_labelled: np.ndarray,
    y_labelled: np.ndarray,
    runs_labelled: np.ndarray,
    indices_labelled: np.ndarray,
    X_unlabelled: np.ndarray,
    runs_unlabelled: np.ndarray,
    indices_unlabelled: np.ndarray,
    validation_runs: List[str],
    test_runs: List[str],
    training_pool_runs: List[str]
) -> None:
    """
    Executes exhaustive pre-flight integrity verification before self-training:
    1. Array lengths and feature dimensions (prevents silent zip truncation).
    2. Physical-run-level disjointness between L and U.
    3. Benchmark isolation: V and T absent from both L and U.
    4. Canonical window key uniqueness within L and within U.
    5. Complete contiguous window coverage {0, 1, ..., N-1} for every run in U.
    
    Raises:
        AssertionError: If any condition is violated (fails loudly).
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
    # Step 2: Canonical Tuple Construction (Strict Pairing)
    # -------------------------------------------------------------
    labelled_keys = list(zip(runs_labelled, indices_labelled, strict=True))
    unlabelled_keys = list(zip(runs_unlabelled, indices_unlabelled, strict=True))

    set_L = set(labelled_keys)
    set_U = set(unlabelled_keys)
    set_runs_L = set(runs_labelled)
    set_runs_U = set(runs_unlabelled)
    set_runs_V = set(validation_runs)
    set_runs_T = set(test_runs)
    set_runs_pool = set(training_pool_runs)

    # -------------------------------------------------------------
    # Step 3: Physical-Run-Level Disjointness & Isolation
    # -------------------------------------------------------------
    if not set_runs_L.isdisjoint(set_runs_U):
        overlap = set_runs_L.intersection(set_runs_U)
        raise AssertionError(f"FATAL: Physical run split violation! Runs present in both L and U: {overlap}")

    invalid_L = set_runs_L - set_runs_pool
    invalid_U = set_runs_U - set_runs_pool
    if invalid_L or invalid_U:
        raise AssertionError(f"FATAL: Runs outside permitted training pool! L invalid: {invalid_L}, U invalid: {invalid_U}")

    forbidden_runs = set_runs_V.union(set_runs_T)
    if not set_runs_L.isdisjoint(forbidden_runs):
        raise AssertionError(f"FATAL: L contains validation/test runs: {set_runs_L.intersection(forbidden_runs)}")
    if not set_runs_U.isdisjoint(forbidden_runs):
        raise AssertionError(f"FATAL: U contains validation/test runs: {set_runs_U.intersection(forbidden_runs)}")

    # -------------------------------------------------------------
    # Step 4: Window Key Uniqueness & Disjointness
    # -------------------------------------------------------------
    if len(labelled_keys) != len(set_L):
        raise AssertionError(f"FATAL: Labelled pool L contains {len(labelled_keys) - len(set_L)} duplicate window keys!")
    if len(unlabelled_keys) != len(set_U):
        raise AssertionError(f"FATAL: Unlabelled pool U contains {len(unlabelled_keys) - len(set_U)} duplicate window keys!")
    if not set_L.isdisjoint(set_U):
        raise AssertionError(f"FATAL: Window key overlap between L and U: {set_L.intersection(set_U)}")

    # -------------------------------------------------------------
    # Step 5: Complete Contiguous Window Coverage per Physical Run in U
    # -------------------------------------------------------------
    for run_id in set_runs_U:
        run_indices = [idx for r, idx in unlabelled_keys if r == run_id]
        N_r = len(run_indices)
        if len(run_indices) != len(set(run_indices)):
            raise AssertionError(f"FATAL: Run {run_id} has duplicate window indices!")
        if set(run_indices) != set(range(N_r)):
            missing = set(range(N_r)) - set(run_indices)
            raise AssertionError(f"FATAL: Run {run_id} missing window indices: {missing}")
        if not (122 <= N_r <= 190):
            raise AssertionError(f"FATAL: Run {run_id} window count {N_r} outside HBTA bounds [122, 190]!")

    logging.info(
        f"PRE-FLIGHT INTEGRITY AUDIT PASSED: "
        f"|L|={len(set_L)} windows across {len(set_runs_L)} runs; "
        f"|U|={len(set_U)} windows across {len(set_runs_U)} runs. "
        f"Strict physical-run disjointness and full window coverage verified."
    )
```

---

## 6. Compliance Verification & Sign-Off Gate

In accordance with execution instructions:
- **No models have been trained or retrained.**
- **No pseudo-labelling routines have been executed.**
- **The underlying dataset (`Dataset/data_100Hz.h5`) and feature caches remain untouched.**
- **All Phase 5 and Phase 6 metrics, tables, and serialized models remain unmodified.**
- **Label budgets ($K \in \{1, 2, 4\}$), validation pool ($V$), confidence thresholds ($c_{\text{pseudo}}=0.85, c_{\text{low}}=0.15$), intake caps ($2.0\times$), consensus denominators, and evaluation protocols remain strictly unchanged.**
- **Phase 7.1 implementation is held until review and approval.**

This completes Phase 7.0.7. All physical-run disjointness checks, array consistency assertions, and window coverage rules are formally codified.

