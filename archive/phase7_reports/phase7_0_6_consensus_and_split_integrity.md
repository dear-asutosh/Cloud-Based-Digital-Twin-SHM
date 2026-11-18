# Phase 7.0.6: Run Consensus and Initial Dataset Uniqueness Safeguards

**Project:** Label-Efficient and Operationally Robust Machine Learning for Structural Health Monitoring Using Experimental Bridge Vibration Data  
**Dataset:** Hell Bridge Test Arena (HBTA) Experimental Benchmark (`Dataset/data_100Hz.h5`)  
**Reference Paper:** "Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning" by Hung V. Dang et al. (IEEE TII, 2021)  
**Author:** MCA Dissertation Research  
**Document Version:** 1.0 (Run Consensus and Initial Dataset Uniqueness Safeguards)  
**Date:** November 12, 2026  

---

## 1. Executive Summary & Scope of Safeguards

Following the completion of `phase7_0_5_runtime_integrity_clarifications.md`, this addendum resolves two critical implementation integrity requirements prior to Phase 7.1 model development:

1. **Preservation of the Original Run-Consensus Denominator:** Re-affirms that run-level consensus qualification for unregistered runs must evaluate the fraction of **ALL** physical windows in that run ($N_r^{\text{total}}$), strictly distinguishing run-level consensus qualification from subsequent window-level admission filtering. For registered runs, their immutable class identity is preserved, and only unadmitted windows are evaluated for admission under the locked class.
2. **Initial Partition Integrity & Uniqueness Assertions:** Defines explicit, pre-flight set-theoretic validation assertions ensuring zero duplicate `(run_id, window_idx)` keys within labelled pool $L$, zero duplicate keys within unlabelled pool $U$, exact disjointness ($L \cap U = \emptyset$), complete containment in the training pool, and absolute absence of validation ($V$) and test ($T$) runs from both $L$ and $U$, with a strict "fail loudly" policy.

All foundational experimental parameters—including Protocol B/A splits, label budgets $K \in \{1, 2, 4\}$, predeclared thresholds $c_{\text{pseudo}}=0.85$ and $c_{\text{low}}=0.15$, $2.0\times$ intake capping, run-and-class sample weighting, and post-hoc validation diagnostics—remain frozen and unmodified.

---

## 2. Safeguard 1: Preservation of the Original Run-Consensus Denominator

### 2.1 The Two Distinct Decision Levels
A core strength of the Phase 7.0.2 protocol is the separation between physical run integrity and local window-level confidence. To prevent algorithmic drift, these two levels must remain strictly distinct:

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│              STAGE 1: RUN-LEVEL CONSENSUS QUALIFICATION (UNREGISTERED RUNS)     │
│                                                                                 │
│   • Evaluates whether an unregistered physical run exhibits coherent behavior.  │
│   • DENOMINATOR: ALWAYS N_r^(total) (Total windows in the physical run).        │
│   • DAMAGED: f_dam >= 0.50 AND f_heal < 0.05                                    │
│   • HEALTHY: f_heal >= 0.50 AND f_dam < 0.05                                    │
│   • OUTCOME: Qualifies run and locks its immutable pseudo_class in registry.   │
└────────────────────────────────────────┬────────────────────────────────────────┘
                                         │
                                         ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│               STAGE 2: WINDOW-LEVEL ADMISSION FILTERING (ADMISSION BATCH)       │
│                                                                                 │
│   • Selects which individual windows enter the augmented training set D_t.      │
│   • CRITERION: Admit ONLY windows matching locked pseudo_class above threshold. │
│   • REJECT CONTRADICTORY: Windows predicting opposite class strictly discarded. │
│   • AMBIGUOUS: Intermediate windows remain unlabelled in U.                    │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 Mathematical Definition of Run-Level Consensus

For any unregistered physical run $r_i \in U$, let $N_{r_i}^{\text{total}}$ be the total count of physical windows comprising that run in the HBTA benchmark ($122 \le N_{r_i}^{\text{total}} \le 190$).

At self-training iteration $t$, the base estimator produces predicted probabilities $p_{i,j}^{(t)} = P(y = 1 \mid \mathbf{x}_{i,j})$ for all $j \in \{0, 1, \dots, N_{r_i}^{\text{total}} - 1\}$.

The consensus fractions are strictly computed across **ALL** windows of the physical run:
$$f_{\text{dam}}(r_i) = \frac{1}{N_{r_i}^{\text{total}}} \sum_{j=0}^{N_{r_i}^{\text{total}}-1} \mathbb{I}(p_{i,j}^{(t)} \ge c_{\text{pseudo}})$$
$$f_{\text{heal}}(r_i) = \frac{1}{N_{r_i}^{\text{total}}} \sum_{j=0}^{N_{r_i}^{\text{total}}-1} \mathbb{I}(p_{i,j}^{(t)} \le c_{\text{low}})$$
where $c_{\text{pseudo}} = 0.85$ and $c_{\text{low}} = 0.15$.

#### Consensus Qualification Conditions:
- **Damaged Run Consensus:**
  $$f_{\text{dam}}(r_i) \ge 0.50 \quad \land \quad f_{\text{heal}}(r_i) < 0.05$$
  When satisfied, run $r_i$ is admitted to the registry with immutable class $\hat{Y}(r_i) = 1$.
- **Healthy Run Consensus:**
  $$f_{\text{heal}}(r_i) \ge 0.50 \quad \land \quad f_{\text{dam}}(r_i) < 0.05$$
  When satisfied, run $r_i$ is admitted to the registry with immutable class $\hat{Y}(r_i) = 0$.
- **Ambiguous / Unqualified:**
  If neither condition is met, run $r_i$ remains unregistered in $U$. None of its windows are admitted in iteration $t$.

> [!IMPORTANT]
> **Denominator Invariance:** The denominator for run-level consensus is **strictly the total window count $N_{r_i}^{\text{total}}$ of the physical run**. It must **never** be calculated over only the unadmitted windows. Computing consensus over a shrinking subset of unadmitted windows would distort the fraction, penalize partially admitted runs, and violate physical consensus definitions.

### 2.3 Window-Level Admission Filtering for Registered Runs
Once a physical run $r_i$ is registered in `RunPseudoLabelRegistry`:
1. **Immutable Class Identity:** Its pseudo-class $\hat{Y}(r_i)$ is permanently locked. It does **not** undergo Stage 1 consensus qualification again in subsequent iterations.
2. **Selective Evaluation of Unadmitted Windows:**
   Only the windows not yet present in the training set are evaluated for additional admission:
   $$\mathcal{U}_{\text{eligible}}^{(t)}(r_i) = \{j \in \{0, \dots, N_{r_i}^{\text{total}}-1\} \mid j \notin \text{admitted\_window\_indices}(r_i)\}$$
3. **Threshold-Gated Admission Under Locked Class:**
   - If $\hat{Y}(r_i) = 1$ (Damaged): admit window $j$ if and only if $p_{i,j}^{(t)} \ge c_{\text{pseudo}} = 0.85$.
   - If $\hat{Y}(r_i) = 0$ (Healthy): admit window $j$ if and only if $p_{i,j}^{(t)} \le c_{\text{low}} = 0.15$.
4. **Strict Prohibition of Contradictory Window Admission:**
   - If a registered damaged run ($\hat{Y}=1$) contains an unadmitted window with $p_{i,j}^{(t)} \le c_{\text{low}}$, that window is **strictly rejected as a contradictory transient**. It can **never** receive the healthy label ($0$).
   - If a registered healthy run ($\hat{Y}=0$) contains an unadmitted window with $p_{i,j}^{(t)} \ge c_{\text{pseudo}}$, that window is **strictly rejected as a contradictory transient**. It can **never** receive the damaged label ($1$).
5. **Ambiguous Windows Remain Unlabelled:**
   Windows with intermediate confidence ($c_{\text{low}} < p_{i,j}^{(t)} < c_{\text{pseudo}}$) remain in $U$ and carry zero sample weight in model fitting.

---

## 3. Safeguard 2: Initial Dataset Uniqueness & Partition Integrity Assertions

### 3.1 Motivation & Leakage Prevention
Before beginning any self-training iterations, the initial partitions must be verified to prevent silent data duplication, cross-split leakage, or accidental inclusion of reserved validation or held-out test runs.

Silently dropping duplicate rows or ignoring partition overlap masks fundamental experimental defects. Therefore, a strict **pre-flight verification gate** is established.

### 3.2 Canonical Window Key Definition
Every vibration window in the dataset is identified by its canonical tuple:
$$\kappa = (\text{run\_id}, \text{window\_idx})$$
where `run_id` is the string physical run name and `window_idx` is its integer temporal offset ($0 \le \text{window\_idx} < N_{\text{run}}$).

### 3.3 Mandatory Pre-Flight Assertions

The verification routine `assert_initial_partition_integrity()` evaluates the following five mathematical assertions:

```python
def assert_initial_partition_integrity(
    labelled_keys: List[Tuple[str, int]],
    unlabelled_keys: List[Tuple[str, int]],
    labelled_runs: List[str],
    unlabelled_runs: List[str],
    validation_runs: List[str],
    test_runs: List[str],
    training_pool_runs: List[str]
) -> None:
    """
    Validates canonical key uniqueness, disjointness, and strict partition isolation
    prior to self-training. Fails loudly on any violation.
    """
    set_L = set(labelled_keys)
    set_U = set(unlabelled_keys)
    set_runs_L = set(labelled_runs)
    set_runs_U = set(unlabelled_runs)
    set_runs_V = set(validation_runs)
    set_runs_T = set(test_runs)
    set_runs_pool = set(training_pool_runs)

    # Assertion 1: Uniqueness within Labelled Pool (L)
    if len(labelled_keys) != len(set_L):
        duplicates = len(labelled_keys) - len(set_L)
        raise AssertionError(f"FATAL: Labelled pool L contains {duplicates} duplicate window keys!")

    # Assertion 2: Uniqueness within Unlabelled Pool (U)
    if len(unlabelled_keys) != len(set_U):
        duplicates = len(unlabelled_keys) - len(set_U)
        raise AssertionError(f"FATAL: Unlabelled pool U contains {duplicates} duplicate window keys!")

    # Assertion 3: Disjointness between L and U (L ∩ U = ∅)
    intersection = set_L.intersection(set_U)
    if len(intersection) > 0:
        raise AssertionError(f"FATAL: Data leakage detected! L and U share {len(intersection)} overlapping keys: {list(intersection)[:5]}")

    # Assertion 4: Complete Training Pool Permissibility
    invalid_L = set_runs_L - set_runs_pool
    invalid_U = set_runs_U - set_runs_pool
    if len(invalid_L) > 0 or len(invalid_U) > 0:
        raise AssertionError(f"FATAL: Runs outside permitted training pool detected! L invalid: {invalid_L}, U invalid: {invalid_U}")

    # Assertion 5: Absolute Validation and Test Isolation
    forbidden_runs = set_runs_V.union(set_runs_T)
    contaminated_L = set_runs_L.intersection(forbidden_runs)
    contaminated_U = set_runs_U.intersection(forbidden_runs)
    if len(contaminated_L) > 0 or len(contaminated_U) > 0:
        raise AssertionError(f"FATAL: Benchmark isolation violated! L contains forbidden: {contaminated_L}, U contains forbidden: {contaminated_U}")

    logging.info("PRE-FLIGHT INTEGRITY VERIFIED: L and U are strictly unique, disjoint, and isolated from V and T.")
```

### 3.4 Explicit "Fail Loudly" Policy
- If any of the five assertions fail, the execution script **must immediately raise an `AssertionError` and terminate**.
- **No Silent Deduplication:** The algorithm is strictly forbidden from silently calling `np.unique()` or `drop_duplicates()` to mask an underlying partitioning bug. Any duplicate or overlapping sample must halt execution for investigation.

---

## 4. Consolidated Implementation Specification

The refined pseudocode incorporating denominator preservation, two-stage consensus distinction, pre-flight partition assertions, and registry uniqueness is presented below:

```python
def train_self_training_model(
    base_estimator_type: str,     # 'random_forest' or 'xgboost'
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
    c_pseudo: float = 0.85,
    c_low: float = 0.15,
    lambda_cap: float = 2.0,
    max_iter: int = 5,
    seed: int = 42
) -> Tuple[Any, RunPseudoLabelRegistry]:
    """
    Executes confidence-thresholded self-training with pre-flight partition assertions,
    all-window consensus denominator preservation, persistent pseudo-label registry,
    and run-and-class balanced sample weighting.
    """
    # 1. Pre-Flight Initial Partition Integrity Assertions (Fail Loudly)
    labelled_keys = list(zip(runs_labelled, indices_labelled))
    unlabelled_keys = list(zip(runs_unlabelled, indices_unlabelled))
    
    assert_initial_partition_integrity(
        labelled_keys=labelled_keys,
        unlabelled_keys=unlabelled_keys,
        labelled_runs=list(np.unique(runs_labelled)),
        unlabelled_runs=list(np.unique(runs_unlabelled)),
        validation_runs=validation_runs,
        test_runs=test_runs,
        training_pool_runs=training_pool_runs
    )

    # 2. Initialize Persistent Run Registry (Tracks unique window indices per run)
    registry = RunPseudoLabelRegistry()
    
    # 3. Initialize Training Pool with Original Labelled Data (L)
    current_X_train = np.copy(X_labelled)
    current_y_train = np.copy(y_labelled)
    current_runs_train = np.copy(runs_labelled)
    
    for iteration in range(1, max_iter + 1):
        # A. Compute Explicit Sample Weights (Guaranteed Single Balancing)
        weights = compute_run_and_class_sample_weights(
            y=current_y_train,
            run_ids=current_runs_train
        )
        
        # B. Instantiate Iteration Model (Strictly class_weight=None / scale_pos_weight=None)
        if base_estimator_type == "random_forest":
            iter_model = build_random_forest(
                n_estimators=200,
                max_depth=None,
                min_samples_leaf=1,
                max_features="sqrt",
                class_weight=None,       # STRICTLY None: Prevents double class balancing
                random_state=seed,
                n_jobs=-1
            )
        elif base_estimator_type == "xgboost":
            iter_model = build_xgboost(
                n_estimators=400,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                scale_pos_weight=None,   # STRICTLY None / 1.0 unscaled
                random_state=seed,
                n_jobs=-1
            )
        iter_model.fit(current_X_train, current_y_train, sample_weight=weights)
            
        # C. Predict Probabilities on ALL Windows of Unlabelled Pool
        probs_unlabelled = iter_model.predict_proba(X_unlabelled)[:, 1]
        
        # D. Two-Stage Consensus Evaluation
        # STAGE 1 (Unregistered Runs): Computes f_dam and f_heal over ALL windows (N_r_total)
        # STAGE 2 (Registered Runs): Evaluates only unadmitted windows for locked pseudo_class
        candidate_admissions = registry.evaluate_candidates(
            runs_unlabelled=runs_unlabelled,
            indices_unlabelled=indices_unlabelled,
            probs_unlabelled=probs_unlabelled,
            c_pseudo=c_pseudo,
            c_low=c_low,
            iteration=iteration
        )
        
        # E. Class Intake Capping & Conservative Fallback
        admitted_samples = apply_conservative_intake_cap(
            candidate_admissions=candidate_admissions,
            lambda_cap=lambda_cap,
            c_pseudo=c_pseudo,
            c_low=c_low
        )
        
        # F. Termination Check: Graceful Stop on Zero New Admissions
        if len(admitted_samples) == 0:
            logging.info(f"Self-training terminated at iteration {iteration} (0 new admissions).")
            break
            
        # G. Commit New Unique Admissions to Registry & Update Training Pool
        registry.commit_admissions(admitted_samples, iteration=iteration)
        
        # Assemble training pool: L + unique admitted windows (guaranteed zero duplicates)
        current_X_train, current_y_train, current_runs_train = assemble_unique_training_pool(
            X_labelled=X_labelled,
            y_labelled=y_labelled,
            runs_labelled=runs_labelled,
            registry=registry,
            X_unlabelled=X_unlabelled,
            runs_unlabelled=runs_unlabelled,
            indices_unlabelled=indices_unlabelled
        )
        
    # 4. Explicit Final Model Instantiation & Fitting on Converged Training Pool
    final_weights = compute_run_and_class_sample_weights(
        y=current_y_train,
        run_ids=current_runs_train
    )
    
    if base_estimator_type == "random_forest":
        final_model = build_random_forest(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=1,
            max_features="sqrt",
            class_weight=None,       # STRICTLY None
            random_state=seed,
            n_jobs=-1
        )
    elif base_estimator_type == "xgboost":
        final_model = build_xgboost(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            scale_pos_weight=None,   # STRICTLY None
            random_state=seed,
            n_jobs=-1
        )
        
    final_model.fit(current_X_train, current_y_train, sample_weight=final_weights)
    
    # 5. Finalize & Serialize Provenance Registry
    registry.save_provenance_log()
    return final_model, registry
```

---

## 5. Compliance Verification & Sign-Off Gate

In accordance with execution instructions:
- **No models have been trained or retrained.**
- **No pseudo-labelling routines have been executed.**
- **The underlying dataset (`Dataset/data_100Hz.h5`) and feature caches remain untouched.**
- **All Phase 5 and Phase 6 metrics, tables, and serialized models remain unmodified.**
- **Label budgets ($K \in \{1, 2, 4\}$), validation pool ($V$), confidence thresholds ($c_{\text{pseudo}}=0.85, c_{\text{low}}=0.15$), intake caps ($2.0\times$), weighting formula, and evaluation protocols remain strictly unchanged.**
- **Phase 7.1 implementation is held until review and approval.**

This completes Phase 7.0.6. All consensus denominator rules and pre-flight uniqueness assertions are formally codified.

