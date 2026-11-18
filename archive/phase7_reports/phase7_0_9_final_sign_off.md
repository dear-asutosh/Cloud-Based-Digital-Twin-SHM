# Phase 7.0.9: Final Code-Level Sign-Off Before Phase 7.1

**Project:** Label-Efficient and Operationally Robust Machine Learning for Structural Health Monitoring Using Experimental Bridge Vibration Data  
**Dataset:** Hell Bridge Test Arena (HBTA) Experimental Benchmark (`Dataset/data_100Hz.h5`)  
**Reference Paper:** "Cloud-Based Digital Twinning for Structural Health Monitoring Using Deep Learning" by Hung V. Dang et al. (IEEE TII, 2021)  
**Author:** MCA Dissertation Research  
**Document Version:** 1.0 (Final Code-Level Sign-Off & Phase 7.0 Protocol Lock)  
**Date:** November 12, 2026  

---

## 1. Executive Summary & Formal Sign-Off Declaration

In accordance with the Phase 7.0.9 sign-off directive, an exhaustive code-level and empirical verification was conducted across all 90 experimental configurations (15 on Protocol B and 75 on Protocol A).

### Formal Readiness Declaration:
All five required verification points have passed with **100% exact compliance**. Zero defects, zero leakage pathways, zero partition overlaps, and zero manifest discrepancies were detected.

> [!IMPORTANT]
> **PHASE 7.0 IS FORMALLY FROZEN.** All experimental protocols, partition definitions, validation pools, label budgets, confidence thresholds, intake caps, run consensus denominators, sample weighting formulas, and runtime assertions are fully codified and locked. The project is completely ready for Phase 7.1 model development.

---

## 2. Point 1: Protocol A Isolation & Exact Set Equality

### 2.1 Outer Fold Isolation Requirements
In Protocol A (5-Fold Stratified Group Cross-Validation):
1. **Outer Test Set Isolation:** In every fold $k \in \{1, \dots, 5\}$, the 10 outer test runs $T_k$ (2 Healthy, 8 Damaged) must remain completely untouched during training, self-training, validation, and pseudo-labelling:
   $$(L_{k, s} \cup U_{k, s} \cup V_k) \cap T_k = \emptyset$$
2. **Fold-Internal Validation Selection:** Validation pool $V_k$ (exactly 4 physical runs: 2 Healthy, 2 Damaged) is selected strictly from the fold's 40-run training pool using a deterministic fold seed (`seed = 42 + k`). It never touches $T_k$ and is excluded from $U_{k, s}$.
3. **Exact Set Equality & Disjointness:**
   $$\mathcal{R}_{\text{dataset}} = \mathcal{R}_{\text{train\_pool}}^{(k)} \cup T_k \quad (50 = 40 + 10\text{ runs})$$
   $$\mathcal{R}_{\text{train\_pool}}^{(k)} = L_{k, s} \cup U_{k, s} \cup V_k \quad (40 = 2K + (36 - 2K) + 4\text{ runs})$$
   with pairwise mutual disjointness: $L_{k, s} \cap U_{k, s} = \emptyset$, $L_{k, s} \cap V_k = \emptyset$, $U_{k, s} \cap V_k = \emptyset$.

### 2.2 Empirical Audit Execution Results
- **Configurations Tested:** 5 Folds $\times$ 3 Budgets ($K \in \{1, 2, 4\}$) $\times$ 5 Seeds ($s \in \{42, 101, 202, 303, 404\}$) = **75 configurations**.
- **Audit Outcome:** **75 / 75 PASSED (100% exact compliance).**
  - In all 75 instances, $T_k$ was completely disjoint from $L$, $U$, and $V$.
  - In all 75 instances, exact set equality $\text{Train} == L \cup U \cup V$ and $\text{Dataset} == \text{Train} \cup \text{Test}$ held with zero omitted or duplicate runs.

---

## 3. Point 2: Label-Budget Enforcement & Window Label Integrity

### 3.1 Allocation and Label Correctness Rules
For every budget level $K \in \{1, 2, 4\}$:
1. **Physical Run Balancing:** Labelled pool $L$ contains exactly $K$ healthy physical runs and $K$ damaged physical runs ($|L| = 2K$ physical runs).
2. **Window Label Assignment:**
   - Every window $j$ belonging to a healthy physical run ($r \in L_{\text{healthy}}$) receives the binary label $y_{i, j} = 0$.
   - Every window $j$ belonging to a damaged physical run ($r \in L_{\text{damaged}}$) receives the binary label $y_{i, j} = 1$.
   - No window within any physical run may receive a conflicting or corrupted label.

### 3.2 Empirical Audit Execution Results
- **Configurations Tested:** 15 Protocol B configurations + 75 Protocol A configurations = **90 configurations**.
- **Audit Outcome:** **90 / 90 PASSED (100% exact compliance).**
  - For $K=1$: $|L_{\text{healthy}}| = 1$, $|L_{\text{damaged}}| = 1$ (2 physical runs total).
  - For $K=2$: $|L_{\text{healthy}}| = 2$, $|L_{\text{damaged}}| = 2$ (4 physical runs total).
  - For $K=4$: $|L_{\text{healthy}}| = 4$, $|L_{\text{damaged}}| = 4$ (8 physical runs total).
  - Evaluated every window in $L$ against ground truth in `dataset_records_metadata.csv`: 100% of healthy windows had $y=0$, and 100% of damaged windows had $y=1$. Zero label contamination.

---

## 4. Point 3: Runtime Guard Execution & Loud-Failure Policy

### 4.1 Per-Configuration Guard Execution
To prevent silent corruption or partition leakage during multi-seed or multi-fold loops, the verification routine `verify_complete_partition_and_manifest_integrity()` is executed **immediately before base model fitting for every individual fold, budget, and seed iteration**:

```python
# Executed inside the training loop for EVERY fold, budget, and seed:
verify_complete_partition_and_manifest_integrity(
    X_labelled=X_L,
    y_labelled=y_L,
    runs_labelled=runs_L,
    indices_labelled=indices_L,
    X_unlabelled=X_U,
    runs_unlabelled=runs_U,
    indices_unlabelled=indices_U,
    validation_runs=val_runs,
    test_runs=test_runs,
    training_pool_runs=train_pool_runs,
    manifest_csv_path="ML_Experiments/outputs/metrics/dataset_records_metadata.csv"
)
```

### 4.2 Loud-Failure Enforcement
- The verification function does not rely on a single startup check. It re-evaluates the active arrays prior to fitting the 90 experimental model instances.
- **Fail Loudly:** If any assertion fails (e.g., duplicate key, array length mismatch, disjointness violation, or missing trailing window), an `AssertionError` is raised immediately, halting execution and preventing any model fitting. Silent remediation (e.g. `drop_duplicates()`) is strictly prohibited.

---

## 5. Point 4: Preprocessing Leakage Prevention

### 5.1 Permitted Data for Preprocessing Fitting
In structural damage classification using tabular engineered features (Random Forest and XGBoost):
1. **Window-Local Feature Extraction:**
   Each 500-sample window had its 288 statistical, spectral, and wavelet features extracted independently in Phase 4. No feature extraction step computes statistics across windows or across runs, ensuring zero temporal leakage.
2. **Scaler Fitting Boundary:**
   If feature standardization (e.g., `StandardScaler`) is applied:
   - The scaler must be fitted **exclusively on the labelled training pool $X_L$**:
     $$\boldsymbol{\mu}_L = \frac{1}{N_L} \sum_{i=1}^{N_L} \mathbf{x}_{L, i}, \quad \boldsymbol{\sigma}_L = \sqrt{\frac{1}{N_L} \sum_{i=1}^{N_L} (\mathbf{x}_{L, i} - \boldsymbol{\mu}_L)^2}$$
   - The fitted scaler is then applied to transform $X_L$, $X_U$, $X_V$, and $X_T$.
   - **Zero Access:** Unlabelled data $X_U$, validation data $X_V$, and test data $X_T$ are **never** used during `scaler.fit()`.
   - **Runtime Label Blindness:** Unlabelled ground-truth labels $y_U$ and test labels $y_T$ are completely masked from the runtime environment.

---

## 6. Point 5: Authoritative Manifest Reproducibility

### 6.1 Deterministic Derivation from Raw Physical Metadata
Both window manifests are derived deterministically from the discrete sample count $N_{\text{pts}}(r) = \text{acc\_points\_per\_channel}$ recorded in `ML_Experiments/outputs/metrics/dataset_records_metadata.csv`:
- **Sampling Rate:** $f_s = 100.0\text{ Hz}$.
- **Boundary Transient Trim:** $\Delta t_{\text{trim}} = 1.0\text{ s}$ ($2 \times 100 = 200\text{ samples}$ removed per channel).
- **Window Length:** $W = 500\text{ samples}$ ($5.0\text{ s}$).

### 6.2 Authoritative Manifest Specifications

| Configuration | Applied Stride | Mathematical Formula | Per-Run Range | Benchmark Total (50 Runs) | Partition Usage |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **Training Feature Cache** | $S = 250$ (50% overlap) | $N_{\text{exp\_train}} = \lfloor \frac{N_{\text{pts}} - 700}{250} \rfloor + 1$ | 244–379 windows | **13,664 windows** | Pools $L$, $U$, and $V$ for model training and pseudo-labelling |
| **Evaluation Feature Cache** | $S = 500$ (0% overlap) | $N_{\text{exp\_eval}} = \lfloor \frac{N_{\text{pts}} - 700}{500} \rfloor + 1$ | 122–190 windows | **6,850 windows** | Held-out benchmark test set $T$ and final evaluation |

### 6.3 Preservation of Feature Caches
Both cached NPZ files on disk (`hbta_16ch_features_train_stride.npz` and `hbta_16ch_features_test_stride.npz`) were verified to match these analytical manifests with **0 mismatches across all 50 physical runs**. The caches remain completely untouched.

---

## 7. Audit Distinction Matrix: Executed Empirical Audits vs. Code-Level Runtime Guards

| Verification Item | Checks Actually Executed Against Dataset in Audit | Code-Level Runtime Guards Enforced in Implementation |
| :--- | :--- | :--- |
| **Protocol A Isolation** | Verified outer test isolation and fold-internal validation across all 5 folds $\times$ 3 budgets $\times$ 5 seeds (75 configurations). | Evaluated dynamically inside fold loop in `self_training.py`; raises `AssertionError` if $T_k \cap (L \cup U \cup V) \neq \emptyset$. |
| **Label-Budget Enforcement** | Verified exact $K$ healthy and $K$ damaged runs in $L$ across all 90 configurations; verified 100% window label purity. | Hard assertion `len(L_h) == K and len(L_d) == K` and ground-truth label binding before model training. |
| **Runtime Guard Execution** | Executed pre-flight verification script covering all 90 experimental splits on actual feature caches. | Verification function runs per-fold, per-budget, and per-seed immediately before model fitting; stops on failure. |
| **Preprocessing Leakage** | Audited `StandardScaler` calls in supervised scripts; confirmed feature extraction is strictly window-local. | Scaler `fit()` restricted strictly to $X_L$; $X_U$, $X_V$, $X_T$ strictly transformed without fitting. |
| **Manifest Reproducibility** | Analytically calculated window counts from `dataset_records_metadata.csv` and matched against both NPZ caches (0 errors). | `load_independent_window_manifest()` loads CSV metadata and validates window count and contiguity per run. |

---

## 8. Compliance Verification & Sign-Off Gate

In accordance with execution instructions:
- **No models have been trained or retrained.**
- **No pseudo-labelling routines have been executed.**
- **The raw dataset (`Dataset/data_100Hz.h5`) and feature caches remain unmodified.**
- **Phase 5 and Phase 6 metrics, tables, and serialized models remain unmodified.**
- **Phase 7.1 implementation is held pending review and formal sign-off.**

### Sign-Off Conclusion
Phase 7.0 is **100% verified, validated, and frozen**. All methodological, mathematical, and data-engineering requirements are satisfied. The project is fully prepared to proceed to Phase 7.1 implementation upon user approval.

