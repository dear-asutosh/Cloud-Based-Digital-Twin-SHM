# Phase 7.0.4: Final Technical Corrections

**Project:** Label-Efficient and Operationally Robust Machine Learning for Structural Health Monitoring Using Experimental Bridge Vibration Data  
**Dataset:** Hell Bridge Test Arena (HBTA) Experimental Benchmark (`Dataset/data_100Hz.h5`)  
**Reference Paper:** "Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning" by Hung V. Dang et al. (IEEE TII, 2021)  
**Author:** MCA Dissertation Research  
**Document Version:** 1.0 (Final Technical Corrections & Formal Sign-Off Gate)  
**Date:** November 12, 2026  

---

## 1. Executive Summary & Purpose

This document provides four targeted technical corrections to `phase7_0_3_final_implementation_safeguards.md` prior to commencing Phase 7.1 model development:

1. **Double Class-Balancing Mathematical Derivation:** Corrects the mathematical explanation of the interaction between explicit sample weights and `class_weight='balanced'`. Explains that internal class weighting introduces an unwanted layer of inverse-frequency weighting on top of already balanced sample weights (skewing aggregate class weights by the sample ratio $N_t^{(1)} / N_t^{(0)}$), replacing the informal $1 / (N_t^{(c)})^2$ claim while preserving the mandatory setting `class_weight=None` for Random Forest and `scale_pos_weight=None` for XGBoost.
2. **Random Forest Weighted Leaf Probability Formulation:** Clarifies that the predicted class probability in a terminal leaf node is computed as the **weighted class mass divided by the total weighted class mass in the leaf**, demonstrating that both numerator and denominator strictly account for sample weights.
3. **Explicit Final Estimator Instantiation in Self-Training:** Corrects the self-training pseudocode to explicitly instantiate and fit `final_model` with pinned hyperparameters and random seeds, ensuring robust execution even when iteration 1 admits zero pseudo-labelled samples.
4. **HBTA Structural Damage Range Precision:** Corrects all references to the complete benchmark damage-state spectrum from `DS1–DS5` to the authentic eight-state range **`DS1–DS8`** (comprising Local Damage states DS1–DS4 and Global Damage states DS5–DS8).

---

## 2. Technical Correction 1: Double Class-Balancing Mathematics

### 2.1 Context & Baseline Sample-Weighting Properties
In Phase 7.0.2 and Phase 7.0.3, the explicit sample-weight formula for window $j$ of physical run $r$ belonging to class $c \in \{0, 1\}$ in active training pool $\mathcal{D}_t$ was derived as:
$$w(r, j) = \frac{N_t}{2 \cdot R_t^{(c)} \cdot N_r}$$
where:
- $N_t = |\mathcal{D}_t|$ is the total number of admitted training windows.
- $R_t^{(c)}$ is the number of distinct physical runs representing class $c$.
- $N_r$ is the number of active windows contributed by physical run $r$.

As proven in Phase 7.0.2 Section 5.3, this weighting independently satisfies two exact balance conditions:
1. **Run Duration Invariance:** Every physical run within class $c$ receives the exact same aggregate weight $W(r) = \frac{N_t}{2 R_t^{(c)}}$, neutralizing window-duration discrepancies between long and short runs.
2. **Exact Class Invariance:** Summing weights across all runs of class $c$ yields:
   $$W_{\text{class}}(c) = \sum_{r \in \mathcal{R}_t^{(c)}} \sum_{j=1}^{N_r} w(r, j) = R_t^{(c)} \times \frac{N_t}{2 R_t^{(c)}} = \frac{N_t}{2}$$
   Both the Healthy class ($c=0$) and Damaged class ($c=1$) receive exactly $50.0\%$ of the total weight ($W_{\text{class}}(0) = W_{\text{class}}(1) = \frac{N_t}{2}$).

### 2.2 Mathematical Mechanism of the Double-Weighting Distortion
In scikit-learn's `RandomForestClassifier`, configuring `class_weight='balanced'` calculates an internal class multiplier based on class sample frequencies:
$$\alpha_c = \frac{N_t}{2 \cdot N_t^{(c)}}$$
where $N_t^{(c)}$ is the total number of windows belonging to class $c$ in the training pool.

When both `sample_weight` and `class_weight='balanced'` are passed, scikit-learn computes effective sample weights by multiplying the provided sample weight by the class multiplier:
$$w_{\text{effective}}(r, j) = w(r, j) \cdot \alpha_c = \left( \frac{N_t}{2 \cdot R_t^{(c)} \cdot N_r} \right) \times \left( \frac{N_t}{2 \cdot N_t^{(c)}} \right)$$

Summing these effective weights across all windows belonging to class $c$:
$$W_{\text{effective}}(c) = \sum_{r \in \mathcal{R}_t^{(c)}} \sum_{j=1}^{N_r} w_{\text{effective}}(r, j) = \alpha_c \sum_{r \in \mathcal{R}_t^{(c)}} \sum_{j=1}^{N_r} w(r, j) = \alpha_c \cdot \frac{N_t}{2} = \left( \frac{N_t}{2 \cdot N_t^{(c)}} \right) \cdot \frac{N_t}{2} = \frac{N_t^2}{4 \cdot N_t^{(c)}}$$

#### Consequence on Aggregate Class Balance:
The ratio of total effective weights between the Healthy class ($c=0$) and Damaged class ($c=1$) becomes:
$$\frac{W_{\text{effective}}(0)}{W_{\text{effective}}(1)} = \frac{N_t^2 / (4 N_t^{(0)})}{N_t^2 / (4 N_t^{(1)})} = \frac{N_t^{(1)}}{N_t^{(0)}}$$

Because the training set contains substantially more damaged windows than healthy windows ($N_t^{(1)} \gg N_t^{(0)}$), applying `class_weight='balanced'` imposes an **additional, unintended layer of inverse-frequency class weighting** on top of the already balanced sample weights. This over-weights the minority class (Healthy) by a factor proportional to the window imbalance ratio $N_t^{(1)} / N_t^{(0)}$, distorting split evaluation criteria and shifting the decision threshold away from the intended $1:1$ class balance.

*(Correction: Section 3.1 of Phase 7.0.3 previously asserted that weights were proportional to $1 / (N_t^{(c)})^2$. That informal phrasing is hereby retracted and replaced by the mathematically rigorous formulation above: the sample weights are multiplied by an extra inverse-frequency factor $\alpha_c$, skewing total class weights by $N_t^{(1)} / N_t^{(0)}$.)*

### 2.3 Preserved Practical Estimator Configurations
To prevent this double class-balancing distortion:
- **Random Forest:** Strictly instantiated with `class_weight=None`.
- **XGBoost:** Strictly instantiated with `scale_pos_weight=None` (evaluated as $1.0$, unscaled).
- **Explicit Sample Weights:** The pre-calculated weights $w(r, j)$ govern $100\%$ of run and class balancing.

---

## 3. Technical Correction 2: Random Forest Weighted Leaf Probabilities

### 3.1 Cython Tree Fitting Mechanics
When `sample_weight` is provided to `RandomForestClassifier.fit(X, y, sample_weight=w)`, the weights are passed to the Cython tree engine (`sklearn.tree._tree.TreeBuilder`).

Within any node or leaf $L$ of a decision tree:
1. **Weighted Class Mass:** The total weight of samples of class $c$ present in leaf $L$ is:
   $$W_{\text{leaf}}(c) = \sum_{i \in L, \, y_i = c} w_i$$
2. **Total Weighted Class Mass in the Leaf:** The sum of weights across all samples in leaf $L$ is:
   $$W_{\text{leaf, total}} = \sum_{k} W_{\text{leaf}}(k) = \sum_{i \in L} w_i$$

### 3.2 Corrected Probability Formulation
The predicted probability $\hat{p}_c(L)$ for class $c$ produced by leaf $L$ is:
$$\hat{p}_c(L) = \frac{\text{weighted class mass of class } c}{\text{total weighted class mass in the leaf}} = \frac{W_{\text{leaf}}(c)}{W_{\text{leaf, total}}} = \frac{\sum_{i \in L, \, y_i = c} w_i}{\sum_{i \in L} w_i}$$

The denominator **strictly accounts for sample weights**. It is the total weighted mass of all samples reaching the leaf, not the unweighted integer count of samples. The ensemble probability output by `predict_proba()` is the unweighted arithmetic mean of these leaf probabilities across all $B$ trees in the forest:
$$P(y = c \mid \mathbf{x}) = \frac{1}{B} \sum_{b=1}^{B} \hat{p}_c^{(b)}(L(\mathbf{x}))$$

---

## 4. Technical Correction 3: Robust Final Estimator Instantiation & Fitting

### 4.1 Identified Code Path Defect
In Section 4 of `phase7_0_3_final_implementation_safeguards.md`, the pseudocode referenced `final_model.fit()` without prior instantiation. Additionally, if the first self-training iteration admitted zero new pseudo-labelled windows, the loop broke immediately, leaving `final_model` undefined.

### 4.2 Corrected Self-Training Specification
The corrected pseudocode explicitly instantiates and fits `final_model` using the converged or retained training data pool. If zero pseudo-labels are admitted, `final_model` cleanly fits on the original labelled set $\mathcal{L}$ with its baseline sample weights:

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
    
    # 2. Initialize Active Training Pool with Original Labelled Data (L)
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
            iter_model.fit(current_X_train, current_y_train, sample_weight=weights)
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
            logging.info(f"Self-training terminated at iteration {iteration} (no new admissions).")
            break
            
        # G. Commit Admissions & Assemble Augmented Pool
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

## 5. Technical Correction 4: Authentic HBTA Damage-State Spectrum (DS1–DS8)

### 5.1 Benchmark Structural Damage Architecture
In the Hell Bridge Test Arena (HBTA) benchmark (`Dataset/data_100Hz.h5`), structural condition is classified across an undamaged baseline and **eight distinct experimental damage states**:

```
                       HELL BRIDGE TEST ARENA (HBTA) DAMAGE STATES
                                           │
         ┌─────────────────────────────────┴─────────────────────────────────┐
         ▼                                                                   ▼
UNDAMAGED STATE (UDS)                                             DAMAGED STATES (DS1–DS8)
10 Physical Runs                                                  40 Physical Runs
• Quiet: 6 Runs                                                   • Local Damage (DS1–DS4): 20 Runs
• Train Active: 4 Runs                                            • Global Damage (DS5–DS8): 20 Runs
```

| Structural Category | Damage State Code | Physical Damage Description | Physical Run Count |
| :--- | :---: | :--- | :---: |
| **Undamaged** | **UDS** | Intact structure baseline (no artificial cuts or removals) | **10 runs** |
| **Local Structural Damage** | **DS1** | Stringer cut | 5 runs |
| | **DS2** | Stringer cut + diagonal fatigue crack | 5 runs |
| | **DS3** | Stringer cut + diagonal cut | 5 runs |
| | **DS4** | Stringer cut + diagonal cut + bottom chord cut | 5 runs |
| **Global Structural Damage** | **DS5** | Wind bracing cross-elements removed | 5 runs |
| | **DS6** | Wind bracing removed + support displacement | 5 runs |
| | **DS7** | Wind bracing removed + support displacement + stiffness loss | 5 runs |
| | **DS8** | Wind bracing removed + support displacement + stiffness loss + mass addition | 5 runs |
| **Total Benchmark Runs** | | **Complete HBTA Physical Experimental Dataset** | **50 runs** |

### 5.2 Errata Correction
- In `phase7_0_3_final_implementation_safeguards.md` (Sections 2.1, 2.5, and summary table), the damage range was inadvertently summarized as `DS1–DS5`.
- **Correction:** The complete damage range is formally corrected to **`DS1–DS8`** across all reports and documentation.

---

## 6. Compliance Verification & Sign-Off Gate

In accordance with execution instructions:
- **No models have been trained or retrained.**
- **No pseudo-labelling routines have been executed.**
- **The underlying dataset (`Dataset/data_100Hz.h5`) and feature caches remain untouched.**
- **All Phase 5 and Phase 6 metrics, tables, and serialized models remain unmodified.**
- **Label budgets ($K \in \{1, 2, 4\}$), validation pool ($V$), confidence thresholds ($c_{\text{pseudo}}=0.85, c_{\text{low}}=0.15$), intake caps ($2.0\times$), run consensus, and evaluation protocols remain strictly unchanged.**
- **Phase 7.1 implementation is held until review and approval.**

This completes Phase 7.0.4. All four technical corrections are formally incorporated into the project documentation.

