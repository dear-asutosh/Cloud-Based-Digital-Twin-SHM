# Phase 7.0.5: Final Runtime Integrity Clarifications

**Project:** Label-Efficient and Operationally Robust Machine Learning for Structural Health Monitoring Using Experimental Bridge Vibration Data  
**Dataset:** Hell Bridge Test Arena (HBTA) Experimental Benchmark (`Dataset/data_100Hz.h5`)  
**Reference Paper:** "Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning" by Hung V. Dang et al. (IEEE TII, 2021)  
**Author:** MCA Dissertation Research  
**Document Version:** 1.0 (Final Runtime Integrity Clarifications & Protocol Lock)  
**Date:** November 12, 2026  

---

## 1. Executive Summary & Purpose

Following the completion of `phase7_0_4_technical_corrections.md`, this addendum establishes two final runtime integrity specifications governing the execution of self-training models prior to Phase 7.1 implementation:

1. **Duplicate Pseudo-Label Admission Prevention:** Formulates exact set-theoretic window indexing to guarantee that every physical window appears at most once in the augmented training pool, prevents re-admission of previously accepted windows, ensures monotonic pseudo-label retention without cross-class reassignment, and preserves registry provenance.
2. **Strict Validation Isolation:** Completely removes `X_val` and `y_val` from the self-training algorithm's signature and runtime execution path, guaranteeing that validation pool $V$ is evaluated strictly externally as post-hoc diagnostics without influencing self-training iterations, pseudo-label admission, or stopping criteria.

All previously frozen protocol parameters—including the 40/10 Protocol B split, Protocol A 5-fold CV, label budgets $K \in \{1, 2, 4\}$, predeclared confidence thresholds $c_{\text{pseudo}}=0.85$ and $c_{\text{low}}=0.15$, $2.0\times$ intake capping, run-level consensus filtering, and run-and-class sample weighting—remain invariant.

---

## 2. Clarification 1: Duplicate Pseudo-Label Admission Prevention

### 2.1 The Risk of Sample Duplication in Iterative Self-Training
In multi-iteration self-training ($t = 1, \dots, T_{\max}$), an unlabelled run $r \in U$ that qualifies for pseudo-labelling at iteration $t$ remains under observation at iteration $t+1$. Without explicit window-level indexing:
- Windows from run $r$ that were already admitted at iteration $t$ could be re-evaluated and re-appended at iteration $t+1$.
- This sample duplication would artificially multiply the weight of admitted runs, distort the run-and-class sample weight formula:
  $$w(r, j) = \frac{N_t}{2 \cdot R_t^{(c)} \cdot N_r}$$
  and corrupt empirical evaluation by feeding identical physical vibration records multiple times into decision-tree bootstrapping and gradient calculations.

### 2.2 Set-Theoretic Unique Window Tracking
To enforce mathematical uniqueness, every physical window in the HBTA benchmark is assigned a canonical identifier `(run_id, window_idx)`, where `window_idx` $\in \{0, 1, \dots, N_r^{\text{total}} - 1\}$.

The `RunPseudoLabelRegistry` tracks admitted windows per physical run using a set data structure:
```python
class RunRegistryEntry:
    run_id: str                          # Canonical physical run identifier
    pseudo_class: int                    # 0 = Healthy, 1 = Damaged (IMMUTABLE)
    first_accepted_iteration: int        # Iteration index t when run was first admitted
    total_physical_windows: int          # Total window count in physical run (122 to 190)
    admitted_window_indices: Set[int]    # Set of unique window indices in training pool
```

### 2.3 Mathematical Invariants & Admission Rules

```
           CANDIDATE WINDOWS EVALUATED FOR RUN r_i AT ITERATION t
                                     │
                                     ▼
                      CHECK WINDOW ADMISSION STATUS
                                     │
                  ┌──────────────────┴──────────────────┐
                  ▼                                     ▼
      [ j in admitted_window_indices ]      [ j NOT in admitted_window_indices ]
                  │                                     │
                  ▼                                     ▼
        ALREADY IN TRAINING POOL             ELIGIBLE FOR EVALUATION
        • SKIPPED during candidate intake.   • Check against locked pseudo_class:
        • CANNOT be admitted again.            - Damaged: admit if p >= c_pseudo
        • Retains original pseudo_label.       - Healthy: admit if p <= c_low
        • NEVER re-weighted or cloned.         - Contradictory: strictly discarded
                                               - Ambiguous: remains unlabelled
```

1. **Global Uniqueness Invariant:**
   At every self-training iteration $t$, the augmented training set $\mathcal{D}_t = \mathcal{L} \cup \mathcal{S}_t$ contains each physical window at most once:
   $$\forall (r, j), \quad \sum_{(\mathbf{x}, y, \text{run}) \in \mathcal{D}_t} \mathbb{I}(\text{run} = r \land \text{index} = j) \le 1$$

2. **Candidate Evaluation Restricted to Unadmitted Complement:**
   At iteration $t$, candidate evaluation for physical run $r_i$ is strictly restricted to the **unadmitted complement**:
   $$\mathcal{U}_{\text{eligible}}^{(t)}(r_i) = \{j \in \{0, \dots, N_{r_i}^{\text{total}} - 1\} \mid j \notin \text{admitted\_window\_indices}(r_i)\}$$
   Windows already present in $\text{admitted\_window\_indices}(r_i)$ are completely bypassed.

3. **Label Immutability & Contradiction Prohibition:**
   - Any window admitted in an earlier iteration $t' < t$ **retains its originally assigned pseudo-label**.
   - If an admitted run was registered with pseudo-class $\hat{Y}(r_i)$, an eligible window $j \in \mathcal{U}_{\text{eligible}}^{(t)}(r_i)$ can be admitted if and only if its predicted probability confirms that specific class:
     - For $\hat{Y}(r_i) = 1$: admitted if $p_{i,j}^{(t)} \ge c_{\text{pseudo}}$.
     - For $\hat{Y}(r_i) = 0$: admitted if $p_{i,j}^{(t)} \le c_{\text{low}}$.
   - **Contradictory Rejection:** If the model predicts $p_{i,j}^{(t)} \le c_{\text{low}}$ for an unadmitted window in a damaged-registered run ($\hat{Y}=1$), that window is **strictly rejected**. It can never receive the opposite pseudo-label (0), preventing mixed-state contamination within a physical run.
   - **Ambiguous Retention:** Windows where $c_{\text{low}} < p_{i,j}^{(t)} < c_{\text{pseudo}}$ remain unlabelled in $U$.

4. **Monotonic Set Growth:**
   Upon committing admissions at iteration $t$:
   $$\text{admitted\_window\_indices}(r_i) \leftarrow \text{admitted\_window\_indices}(r_i) \cup \text{newly\_admitted\_indices}^{(t)}(r_i)$$
   Because newly admitted indices are disjoint from previously admitted indices:
   $$\text{newly\_admitted\_indices}^{(t)}(r_i) \cap \text{admitted\_window\_indices}^{(t-1)}(r_i) = \emptyset$$
   zero duplicates can ever enter the training set.

---

## 3. Clarification 2: Complete Validation Isolation

### 3.1 Motivation & Methodological Necessity
In previous drafts (Phase 7.0.3 and 7.0.4), the pseudocode signature for `train_self_training_model` included `X_val` and `y_val` as formal arguments, even though they were never accessed inside the training loop.

Including validation arrays in the self-training function signature creates ambiguity regarding data leakage, suggesting that validation loss might be used for:
- Early stopping of self-training iterations,
- Dynamic adjustment of confidence thresholds $c_{\text{pseudo}}$ or $c_{\text{low}}$,
- Class intake ratio tuning $\lambda_{\text{cap}}$, or
- Intermediate model checkpoint selection.

To maintain strict scientific hygiene, **validation data must be completely excised from the self-training execution path**.

### 3.2 Decoupled Architectural Workflow

The self-training execution is strictly decoupled into independent operational stages:

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                          STAGE 1: SELF-TRAINING ENGINE                          │
│                                                                                 │
│   Inputs: Labelled Pool (X_L, y_L, runs_L) & Unlabelled Pool (X_U, runs_U)      │
│   Execution: Iterative pseudo-labelling with predeclared c_pseudo, c_low, cap   │
│   Boundary: ZERO ACCESS to Validation Pool (V) or Test Set (T)                  │
│   Outputs: Converged Model f_final, Provenance Registry                         │
└────────────────────────────────────────┬────────────────────────────────────────┘
                                         │
                                         ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    STAGE 2: POST-HOC VALIDATION DIAGNOSTICS                     │
│                                                                                 │
│   Inputs: Converged Model f_final, Reserved Validation Pool (X_V, y_V, runs_V)  │
│   Execution: Compute Brier score, reliability diagrams, threshold sensitivity   │
│   Boundary: Diagnostics strictly observational; NO parameters tuned or updated  │
└────────────────────────────────────────┬────────────────────────────────────────┘
                                         │
                                         ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                     STAGE 3: FINAL HELD-OUT BENCHMARK TEST                      │
│                                                                                 │
│   Inputs: Converged Model f_final, Held-Out Test Benchmark (X_T, y_T, runs_T)   │
│   Execution: Compute window-level and run-level metrics (Accuracy, ROC-AUC,     │
│              Macro F1, FPR, Recall) under Protocol B / Protocol A               │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### 3.3 Strict Isolation Rules
1. **Clean Function Signature:**
   `X_val` and `y_val` are **strictly removed** from the signature of `train_self_training_model()`. The self-training engine receives exclusively:
   - `X_labelled`, `y_labelled`, `runs_labelled` (the labelled budget $L$),
   - `X_unlabelled`, `runs_unlabelled` (the active unlabelled pool $U$),
   - Fixed hyperparameters: `base_estimator_type`, `c_pseudo=0.85`, `c_low=0.15`, `lambda_cap=2.0`, `max_iter=5`, `seed=42`.
2. **Zero Runtime Influence:**
   Validation data exerts **zero influence** on:
   - Base model fitting at iteration $t$,
   - Probability prediction on $U$,
   - Run-level consensus evaluation,
   - Pseudo-label selection or admission,
   - Intake capping or fallback termination,
   - Final model fitting.
3. **Preservation of Validation Diagnostic Plan:**
   The reserved 4-run validation pool $V$ (2 Healthy: `MVS_P1_UDS_SM_Y_02`, `MVS_P2_UDS_SM_Y_02`; 2 Damaged: `MVS_P1_DS1_SM_Z_01`, `MVS_P2_DS5_SM_Z_01`) remains strictly intact. It is evaluated post-hoc to log:
   - Brier score of initial vs. converged models,
   - Reliability diagrams (predicted probability calibration),
   - Predeclared threshold sensitivity grid $\{0.75, 0.80, 0.85, 0.90\}$.

---

## 4. Final Corrected Self-Training Specification

Integrating duplicate-admission prevention and complete validation isolation, the definitive self-training algorithm is specified below:

```python
def train_self_training_model(
    base_estimator_type: str,     # 'random_forest' or 'xgboost'
    X_labelled: np.ndarray,
    y_labelled: np.ndarray,
    runs_labelled: np.ndarray,
    X_unlabelled: np.ndarray,
    runs_unlabelled: np.ndarray,
    c_pseudo: float = 0.85,
    c_low: float = 0.15,
    lambda_cap: float = 2.0,
    max_iter: int = 5,
    seed: int = 42
) -> Tuple[Any, RunPseudoLabelRegistry]:
    """
    Executes confidence-thresholded self-training with run-level consensus,
    persistent pseudo-label registry, duplicate admission prevention, and
    run-and-class balanced sample weighting.
    
    NOTE: Validation data (X_val, y_val) is strictly excluded from this signature.
    """
    # 1. Initialize Persistent Run Registry (Tracks unique window indices per run)
    registry = RunPseudoLabelRegistry()
    
    # 2. Initialize Active Training Pool with Original Labelled Data (L)
    # Every labelled window is uniquely preserved; no duplicates are introduced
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
            
        # C. Predict Probabilities on Unlabelled Active Pool
        probs_unlabelled = iter_model.predict_proba(X_unlabelled)[:, 1]
        
        # D. Two-Stage Consensus Evaluation via Persistent Registry
        # Only evaluates unadmitted windows: j not in registry.admitted_indices(r)
        candidate_admissions = registry.evaluate_unadmitted_windows(
            runs_unlabelled=runs_unlabelled,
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
            runs_unlabelled=runs_unlabelled
        )
        
    # 3. Explicit Final Model Instantiation & Fitting on Converged Training Pool
    # Guaranteed to execute even if iteration 1 terminated with zero admissions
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
    
    # 4. Finalize & Serialize Provenance Registry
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
- **Label budgets ($K \in \{1, 2, 4\}$), validation pool ($V$), confidence thresholds ($c_{\text{pseudo}}=0.85, c_{\text{low}}=0.15$), intake caps ($2.0\times$), run consensus, and evaluation protocols remain strictly unchanged.**
- **Phase 7.1 implementation is held until review and approval.**

This completes Phase 7.0.5. Both runtime integrity clarifications are formally codified.

