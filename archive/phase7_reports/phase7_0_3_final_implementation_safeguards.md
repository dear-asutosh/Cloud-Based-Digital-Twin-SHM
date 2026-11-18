# Phase 7.0.3: Final Implementation Safeguards & Provenance Registry

**Project:** Label-Efficient and Operationally Robust Machine Learning for Structural Health Monitoring Using Experimental Bridge Vibration Data  
**Dataset:** Hell Bridge Test Arena (HBTA) Experimental Benchmark (`Dataset/data_100Hz.h5`)  
**Reference Paper:** "Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning" by Hung V. Dang et al. (IEEE TII, 2021)  
**Author:** MCA Dissertation Research  
**Document Version:** 1.0 (Final Implementation Safeguards & Execution Sign-Off Gate)  
**Date:** November 12, 2026  

---

## 1. Executive Summary & Safeguard Scope

Following the approval of the Phase 7.0.2 protocol, this document formalizes the final two implementation safeguards required before beginning Phase 7.1 model development:

1. **Persistent Physical-Run Pseudo-Label Registry:** A stateful registry across self-training iterations guaranteeing that every physical run recruited into the pseudo-labelled set receives one immutable class identity, prohibiting conflicting window admissions, tracking window admission provenance, and maintaining strict runtime isolation from ground-truth labels.
2. **Elimination of Double Class Balancing & Precise Weighting Mechanics:** Strict configuration of base estimators (`class_weight=None` for Random Forest, `scale_pos_weight=None` for XGBoost) to prevent quadratic class-weighting distortions when combined with the explicit run-and-class balanced sample weights ($w(r, j) = \frac{N_t}{2 R_t^{(c)} N_r}$), accompanied by a rigorous technical correction of scikit-learn's `sample_weight` mechanism.

All foundational decisions from Phase 7.0, 7.0.1, and 7.0.2—including Protocol A/B splits, validation pool allocation ($V$), label budgets ($K \in \{1, 2, 4\}$), and 25 repeated fold-and-seed evaluation iterations—remain frozen and preserved.

---

## 2. Safeguard 1: Persistent Physical-Run Pseudo-Label Registry

### 2.1 The Need for an Iteration-Persistent Registry
In the HBTA benchmark, physical damage states are run-level physical invariants: an entire physical test run is conducted either on an undamaged bridge structure or under a specific damage state (DS1–DS8). Without an explicit, persistent registry spanning all self-training iterations $t \in \{1, \dots, T_{\max}\}$, iterative retraining risks pathological state oscillations where:
- A physical run admitted as damaged at iteration $t$ could produce transient low-confidence or healthy-leaning predictions at iteration $t+1$ due to decision boundary drift.
- Ambiguous windows left unadmitted at iteration $t$ could be erroneously admitted under the opposite class at iteration $t+1$.
- Provenance and tracking of when and why physical runs were recruited would be lost.

### 2.2 Registry Architecture & Data Schema
The self-training engine maintains a stateful `RunPseudoLabelRegistry` object. The registry is structured as an immutable dictionary indexed by physical `run_id`:

```python
class RunRegistryEntry:
    run_id: str                      # e.g., 'MVS_P1_DS1_SM_Z_02'
    pseudo_class: int                # 0 for Healthy, 1 for Damaged (IMMUTABLE)
    first_accepted_iteration: int    # Iteration t in which consensus was first attained
    total_run_windows: int           # Total windows in physical run (122 to 190)
    admitted_window_indices: Set[int]# Window indices currently admitted into training set
    history_per_iteration: List[Dict]# Admission log across iterations
```

### 2.3 Registry Rules & Invariant Guarantees

```
                     UNLABELLED RUN r_i EVALUATED AT ITERATION t
                                       │
                    ┌──────────────────┴──────────────────┐
                    ▼                                     ▼
        [ r_i ALREADY REGISTERED ]              [ r_i NOT IN REGISTRY ]
                    │                                     │
                    ▼                                     ▼
      IMMUTABLE CLASS IDENTITY c_fixed       EVALUATE RUN CONSENSUS
      • Query ONLY windows with class       • Check consensus conditions:
        prediction matching c_fixed.          - Damaged: f_dam >= 0.50 & f_heal < 0.05
      • CANNOT admit opposite class!          - Healthy: f_heal >= 0.50 & f_dam < 0.05
      • Ambiguous windows (c_low < p < c_pseudo)          │
        remain unlabelled.                   ┌────────────┴────────────┐
      • Newly confident matching windows     ▼                         ▼
        can expand admitted set for r_i.  [ QUALIFIED ]         [ AMBIGUOUS ]
                                             │                         │
                                             ▼                         ▼
                                    REGISTER RUN r_i          REJECT FOR ITERATION t
                                    • Lock pseudo_class       (Remains completely
                                    • Record iteration t       unlabelled in U)
                                    • Admit high-conf windows
```

1. **Immutable Pseudo-Class Assignment:**
   - The moment a physical run $r_i \in U$ passes run-level consensus (at iteration $t$), its assigned class $\hat{Y}(r_i) \in \{0, 1\}$ is permanently locked in the registry.
   - This assignment is **strictly immutable**: $\hat{Y}_{t'}(r_i) = \hat{Y}_t(r_i)$ for all $t' > t$.
2. **Unilateral Window Admission (No Cross-Class Pollution):**
   - A run registered as pseudo-damaged ($\hat{Y}=1$) can **never** subsequently contribute pseudo-healthy windows ($y=0$), regardless of future iteration model predictions.
   - A run registered as pseudo-healthy ($\hat{Y}=0$) can **never** subsequently contribute pseudo-damaged windows ($y=1$).
3. **Monotonic Window Retention & Selective Expansion:**
   - Windows from an admitted run that were admitted at iteration $t$ remain in the training set for future iterations unless the self-training algorithm rolls back due to non-convergence.
   - Ambiguous windows ($c_{\text{low}} < p_{i,j} < c_{\text{pseudo}}$) that were left unlabelled at iteration $t$ can only enter $\mathcal{D}_{t'}$ if their confidence increases to match the run's locked class:
     - For a registered damaged run: a previously ambiguous window enters if $p_{i,j}^{(t')} \ge c_{\text{pseudo}}$.
     - If $p_{i,j}^{(t')} \le c_{\text{low}}$, that window is **strictly rejected as a contradictory transient** and carries zero weight. It is never assigned the opposite label.
4. **Preservation of Physical Run Identifiers:**
   - Every window in $\mathcal{D}_t$ retains its parent physical `run_id` throughout all self-training iterations, enabling exact sample weight calculation and provenance tracing.

### 2.4 Strict Runtime Isolation from Ground-Truth Labels
- **Complete Runtime Blindness:** The `RunPseudoLabelRegistry` operates exclusively on `run_id`, predicted probabilities $p_{i,j}$, confidence thresholds ($c_{\text{pseudo}}, c_{\text{low}}$), and iteration index $t$.
- True condition labels ($y_i^{\text{true}}$) are strictly excluded from the registry data structure and are completely inaccessible to the runtime execution environment.
- Any attempt to query ground-truth labels during self-training constitutes an experimental violation.

### 2.5 Behaviour Upon Self-Training Termination
When self-training terminates (via convergence, reaching maximum iterations $T_{\max} = 5$, or zero admitted samples under intake capping):
1. **Registry Finalization:** The registry is serialized to an immutable diagnostic artifact (`pseudo_label_registry.json` and `pseudo_label_registry.csv`) recording:
   - `run_id`: Physical run name.
   - `assigned_pseudo_class`: Assigned binary label (0 = Healthy, 1 = Damaged).
   - `first_accepted_iteration`: Iteration when recruited.
   - `final_admitted_windows`: Total windows admitted into the final model.
   - `total_physical_windows`: Total windows present in that physical run.
   - `admission_ratio`: Fraction of windows admitted ($\frac{N_{\text{admitted}}}{N_{\text{total}}}$).
2. **Weighting Lock:** The final counts of admitted runs ($R_{\text{final}}^{(0)}, R_{\text{final}}^{(1)}$) and admitted windows ($N_r$) define the final sample weights for the converged classifier.
3. **Post-Hoc Research Provenance Audit:** In a separate offline evaluation script executed **after training and testing are fully completed**, the finalized registry is cross-referenced with ground-truth metadata to report:
   - **Run-Level Pseudo-Label Purity:** $\frac{\sum_{r \in \mathcal{R}_{\text{pseudo}}} \mathbb{I}(\hat{Y}(r) == Y^{\text{true}}(r))}{|\mathcal{R}_{\text{pseudo}}|}$.
   - **Window-Level Pseudo-Label Purity:** $\frac{\sum_{k \in \mathcal{S}_{\text{final}}} \mathbb{I}(\hat{y}_k == y_k^{\text{true}})}{|\mathcal{S}_{\text{final}}|}$.
   - Breakdown of false pseudo-labels across damage severity (DS1–DS8) and operational excitation (Quiet vs. Train).

---

## 3. Safeguard 2: Elimination of Double Class Balancing & Precise Weighting Mechanics

### 3.1 The Double Class-Balancing Pathology
The explicit sample weighting formula derived in Phase 7.0.2:
$$w(r, j) = \frac{N_t}{2 \cdot R_t^{(c)} \cdot N_r}$$
already accomplishes two simultaneous mathematical balances:
1. **Run-Duration Invariance:** Aggregate run weight $W(r) = \frac{N_t}{2 R_t^{(c)}}$ is strictly constant across runs within a class, completely eliminating window-duration bias.
2. **Exact Class Invariance:** Aggregate class weight $\sum_{r \in \mathcal{R}_t^{(c)}} W(r) = \frac{N_t}{2}$ allocates exactly $50.0\%$ weight to Healthy and $50.0\%$ weight to Damaged.

#### The Mathematical Distortion of Double Weighting:
If an estimator is also configured with internal class balancing:
- In scikit-learn, setting `class_weight='balanced'` multiplies every sample weight by an additional inverse class frequency factor:
  $$\alpha_c = \frac{N_t}{2 \cdot N_t^{(c)}}$$
  where $N_t^{(c)}$ is the total number of windows in class $c$.
- The resulting composite sample weight becomes:
  $$w_{\text{effective}}(r, j) = w(r, j) \cdot \alpha_c = \left( \frac{N_t}{2 \cdot R_t^{(c)} \cdot N_r} \right) \times \left( \frac{N_t}{2 \cdot N_t^{(c)}} \right)$$
- Summing these effective weights across all windows in class $c$ gives:
  $$W_{\text{effective}}(c) = \sum_{r \in \mathcal{R}_t^{(c)}} \sum_{j=1}^{N_r} w_{\text{effective}}(r, j) = \alpha_c \sum_{r \in \mathcal{R}_t^{(c)}} \sum_{j=1}^{N_r} w(r, j) = \alpha_c \cdot \frac{N_t}{2} = \frac{N_t^2}{4 \cdot N_t^{(c)}}$$
- **Consequence:** The aggregate class weight ratio becomes $\frac{W_{\text{effective}}(0)}{W_{\text{effective}}(1)} = \frac{N_t^{(1)}}{N_t^{(0)}}$. Applying `class_weight='balanced'` introduces an unintended layer of inverse-frequency class weighting on top of the already balanced sample weights, over-weighting the minority class by the sample ratio $N_t^{(1)} / N_t^{(0)}$ and distorting tree split criteria.

### 3.2 Estimator Configuration Requirements

To guarantee that explicit sample weights govern model training without interference, the following estimator settings are strictly enforced:

#### A. Random Forest Configuration
- **Mandatory Setting:** `class_weight=None`.
- **Prohibited Settings:** `class_weight='balanced'`, `class_weight='balanced_subsample'`, or custom class-weight dictionaries.
- **Explicit Call:**
  ```python
  rf_model = RandomForestClassifier(
      n_estimators=200,
      max_depth=None,
      min_samples_leaf=1,
      max_features="sqrt",
      class_weight=None,       # STRICTLY NONE: Prevents double class balancing
      random_state=seed,
      n_jobs=-1
  )
  rf_model.fit(X_train, y_train, sample_weight=sample_weights)
  ```

#### B. Technical Correction of scikit-learn `sample_weight` Mechanics
> [!IMPORTANT]
> **Mechanistic Correction:** In scikit-learn's `RandomForestClassifier`, passing `sample_weight` to `.fit()` does **NOT** alter the bootstrap sampling probabilities. 
> 
> - **Bootstrap Sampling:** Each tree's bootstrap sample is drawn **uniformly at random with replacement** from the index set $\{0, 1, \dots, N-1\}$ via `randint`.
> - **Tree Fitting & Split Criterion:** The `sample_weight` array is passed directly to the underlying Cython tree builder (`TreeBuilder` / `Criterion` / `Splitter`), where sample weights scale:
>   1. The weighted sample count in parent and child nodes: $N_{\text{node}} = \sum_{i \in \text{node}} w_i$.
>   2. The weighted class distribution: $W_{\text{node}}(c) = \sum_{i \in \text{node}, y_i = c} w_i$.
>   3. The Gini impurity or entropy calculation and resulting split gain.
>   4. The terminal leaf probability distributions: $\hat{p}_c = \frac{W_{\text{leaf}}(c)}{\sum_k W_{\text{leaf}}(k)}$ (weighted class mass divided by total weighted class mass in the leaf, with denominator strictly accounting for sample weights).

#### C. XGBoost Configuration Verification
- **Audit of Existing Implementation:** As verified in `ML_Experiments/supervised/xgboost_model.py`, `build_xgboost()` does not set `scale_pos_weight`. In XGBoost, `scale_pos_weight` defaults to `None` (internally evaluated as $1.0$, meaning unscaled).
- **Mandatory Setting:** `scale_pos_weight=1.0` (or `None`).
- **Prohibited Settings:** Computing `scale_pos_weight = n_neg / n_pos` when passing explicit sample weights.
- **Explicit Call:**
  ```python
  xgb_model = xgb.XGBClassifier(
      n_estimators=400,
      learning_rate=0.05,
      max_depth=6,
      subsample=0.8,
      colsample_bytree=0.8,
      reg_alpha=0.1,
      reg_lambda=1.0,
      scale_pos_weight=None,   # STRICTLY NONE / 1.0: Explicit weights handle balance
      tree_method="hist",
      random_state=seed,
      n_jobs=-1
  )
  xgb_model.fit(X_train, y_train, sample_weight=sample_weights)
  ```

### 3.3 Experiment Metadata Weighting Provenance
Every trained model checkpoint and metric log will record the following provenance fields in its metadata JSON:

```json
{
  "weighting_configuration": {
    "weight_mode": "run_and_class_balanced",
    "formula": "w(r, j) = N_t / (2 * R_t^(c) * N_r)",
    "rf_class_weight": null,
    "rf_sample_weight_active": true,
    "xgb_scale_pos_weight": null,
    "xgb_sample_weight_active": true,
    "double_balancing_guard": "VERIFIED_ACTIVE"
  }
}
```

---

## 4. Consolidated Self-Training Algorithmic Specification

The complete self-training loop integrating the persistent registry, two-stage consensus, intake fallback, and double-balancing safeguards is specified below:

```python
def train_self_training_model(
    base_estimator_type: str,     # 'random_forest' or 'xgboost'
    X_labelled: np.ndarray,
    y_labelled: np.ndarray,
    runs_labelled: np.ndarray,
    X_unlabelled: np.ndarray,
    runs_unlabelled: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    c_pseudo: float = 0.85,
    c_low: float = 0.15,
    lambda_cap: float = 2.0,
    max_iter: int = 5,
    seed: int = 42
):
    # 1. Initialize Persistent Run Registry (Runtime Blind to y_true)
    registry = RunPseudoLabelRegistry()
    
    # 2. Initialize Training Pool with Original Labelled Data
    current_X_train = np.copy(X_labelled)
    current_y_train = np.copy(y_labelled)
    current_runs_train = np.copy(runs_labelled)
    
    for iteration in range(1, max_iter + 1):
        # A. Compute Explicit Sample Weights (Guaranteed Single Balancing)
        weights = compute_run_and_class_sample_weights(
            y=current_y_train,
            run_ids=current_runs_train
        )
        
        # B. Instantiate Base Model (Strictly class_weight=None / scale_pos_weight=None)
        if base_estimator_type == "random_forest":
            model = build_random_forest(class_weight=None, random_state=seed)
            model.fit(current_X_train, current_y_train, sample_weight=weights)
        elif base_estimator_type == "xgboost":
            model = build_xgboost(scale_pos_weight=None, random_state=seed)
            model.fit(current_X_train, current_y_train, sample_weight=weights)
            
        # C. Predict Probabilities on Unlabelled Active Pool
        probs_unlabelled = model.predict_proba(X_unlabelled)[:, 1]
        
        # D. Two-Stage Consensus Evaluation via Persistent Registry
        candidate_admissions = registry.evaluate_unlabelled_runs(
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
            logging.info(f"Self-training converged or stalled at iteration {iteration}. Terminating loop.")
            break
            
        # G. Update Training Pool with Admitted High-Confidence Windows
        registry.commit_admissions(admitted_samples, iteration=iteration)
        current_X_train, current_y_train, current_runs_train = assemble_training_pool(
            X_labelled, y_labelled, runs_labelled, registry, X_unlabelled
        )
        
    # 3. Explicit Final Model Instantiation & Fitting on Converged Training Pool
    # Note: Even if iteration 1 broke with 0 admissions, current_* arrays hold the
    # original labelled set (L), guaranteeing clean instantiation and fitting.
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
            scale_pos_weight=None,   # STRICTLY None / 1.0 unscaled
            random_state=seed,
            n_jobs=-1
        )
    final_model.fit(current_X_train, current_y_train, sample_weight=final_weights)
    
    # 4. Finalize & Serialize Provenance Registry
    registry.save_provenance_log()
    return final_model, registry
```

---

## 5. Summary of Safeguards & Implementation Readiness

| Ambiguity / Hazard | Identified Risk | Formal Safeguard Adopted | Implementation Mechanism |
| :--- | :--- | :--- | :--- |
| **Physical Run State Inversion** | Run admitted as damaged in iteration $t$ produces healthy windows in iteration $t+1$. | **Persistent Physical-Run Registry:** Run receives immutable pseudo-class upon first admission. | `RunPseudoLabelRegistry` locks `pseudo_class` permanently; forbids opposite-class intake. |
| **Ambiguous Window Contamination** | Ambiguous window in admitted run erroneously assigned to opposite class. | **Unilateral Window Filtering:** Ambiguous windows remain unlabelled; contradictory windows discarded. | Strict filtering: only windows matching locked class above threshold admitted. |
| **Runtime Data Leakage** | Ground-truth labels leak into pseudo-labelling selection. | **Runtime Blindness:** Registry has zero access to ground truth. | True labels evaluated strictly in offline post-hoc analysis script. |
| **Double Class Balancing** | Combining explicit sample weights with `class_weight='balanced'` squares class weighting. | **Estimator Class Balancing Prohibition:** Explicit weights handle $100\%$ of balancing. | `class_weight=None` for RF; `scale_pos_weight=None` for XGBoost. |
| **Misunderstanding RF `sample_weight`** | Erroneously assuming `sample_weight` alters bootstrap drawing probabilities. | **Rigorous Mechanistic Attribution:** Documented that sample weights act on Cython split criteria. | Full technical documentation in Section 3.2.B. |

---

## 6. Compliance Verification & Sign-Off Gate

In accordance with execution instructions:
- **No models have been trained or retrained.**
- **No pseudo-labelling routines have been executed.**
- **The underlying dataset (`Dataset/data_100Hz.h5`) and feature caches remain untouched.**
- **All Phase 5 and Phase 6 metrics, tables, and serialized models remain unmodified.**
- **Phase 7.1 implementation is held until review and approval.**

This completes Phase 7.0.3. Both implementation safeguards have been defined with complete algorithmic specifications, mathematical proofs, and data separation boundaries.

