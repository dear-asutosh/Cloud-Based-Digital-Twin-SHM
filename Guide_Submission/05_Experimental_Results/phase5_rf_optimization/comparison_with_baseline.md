# Comparison: Original RF Baseline vs. Optimized RF (Protocol B Held-Out Test)

## 1. Side-by-Side Test Performance (N = 1,370 Windows, 10 Held-Out Runs)

| Metric | Original RF Baseline | Optimized RF (CV-Selected) | Difference (Opt − Base) |
|---|---:|---:|---:|
| **Accuracy** | **73.28%** | 73.21% | -0.07 pp |
| **Macro Precision** | 55.53% | **55.56%** | +0.02 pp |
| **Macro Recall** | 53.11% | **53.18%** | +0.07 pp |
| **Macro-F1** | 52.68% | **52.79%** | +0.11 pp |
| **Healthy Recall (TNR)** | 15.97% | **16.29%** | +0.32 pp |
| **Damaged Recall (TPR)** | **90.26%** | 90.07% | -0.19 pp |
| **Healthy FPR** | 84.03% | **83.71%** | -0.32 pp |
| **ROC-AUC** | **0.4521** | 0.4484 | -0.0037 |
| **Training Time (40 runs)** | **3.71 s** | 4.48 s | +0.77 s |
| **Median Single-Window Latency (RF only)** | **35.79 ms** | 35.88 ms | +0.09 ms |
| **Median Single-Window Latency (Full Pipeline)** | — | 38.65 ms | — |

### Confusion Matrices
- **Original RF Baseline**: `TN = 50, FP = 263, FN = 103, TP = 954`
- **Optimized RF**: `TN = 51, FP = 262, FN = 105, TP = 952`

*(See [confusion_matrix.png](confusion_matrix.png) for visual comparison.)*

---

## 2. Honest Scientific Assessment

1. **Did accuracy improve?** No — accuracy decreased slightly by `-0.07` percentage points (`73.28%` → `73.21%`).
2. **Did macro-F1 improve?** Marginally (`52.68%` → `52.79%`, `+0.11` pp), which is practically negligible (a net shift of 1 true negative vs. 2 false negatives across 1,370 windows).
3. **Did healthy recall improve?** Marginally (`15.97%` → `16.29%`, `+0.32` pp, i.e., `51/313` vs. `50/313` healthy windows).
4. **Did damaged recall change?** Decreased slightly (`90.26%` → `90.07%`, `-0.19` pp, i.e., `952/1,057` vs. `954/1,057`).
5. **Did false alarms decrease?** Negligibly (`84.03%` → `83.71%` Healthy FPR, `-0.32` pp). Operational confounder false alarms under train-passing conditions remained `93.65%` in both models.
6. **Did computational cost increase?** Training time increased slightly (`3.71 s` → `4.48 s`); pure RF single-window median latency is virtually identical (`35.79 ms` vs. `35.88 ms`), while the full `StandardScaler + RF` pipeline median latency is `38.65 ms`.
7. **Is the improvement meaningful or marginal?** **Marginal / negligible.** Tuning Random Forest hyperparameters (`min_samples_split=5` vs. `2`, removing compounded `sample_weight`) does not resolve the high false-positive rate (`~84%`) or near-chance ROC-AUC (`~0.45`).
8. **Is the optimized model suitable to replace the Digital Twin model?** **No.** Because the improvement is negligible (`+0.11%` Macro-F1, `-0.0037` ROC-AUC), **the original RF baseline (`RandomForest_ClassBalanced`) is retained as the primary model**, and the Digital Twin prototype remains unmodified.

---

## 3. Conclusion
This controlled experiment confirms that the Random Forest baseline's high healthy false-positive rate under Protocol B is **not** an artifact of suboptimal hyperparameters, but rather a fundamental limitation of supervised tree splits on 288-dimensional global/spectral features under cross-run operational confounders (such as train-passing vibrations).


---

## 3. Dataset Adjustment Ablation: Independent Held-Out Test Comparison ($N = 1,370$)

Evaluating **Confounder-Matched Undersampling** (trained on `4,208` balanced/confounder-matched windows from the 40 training runs) once on the 10 held-out test runs (`dataset_adjustment_ablation.json`):

| Model / Configuration | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Healthy Recall (TNR) | Damaged Recall (TPR) | Healthy FPR | ROC-AUC | Confusion Matrix (TN, FP, FN, TP) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Original RF Baseline** | **73.28%** | 55.53% | 53.11% | 52.68% | 15.97% | **90.26%** | 84.03% | **0.4521** | `(50, 263, 103, 954)` |
| **Optimized RF (Hyperparams)** | 73.21% | **55.56%** | **53.18%** | **52.79%** | 16.29% | 90.07% | 83.71% | 0.4484 | `(51, 262, 105, 952)` |
| **Confounder-Matched (th = 0.50)** | 55.26% | 48.29% | 47.73% | 46.84% | **33.87%** | 61.59% | **66.13%** | 0.4284 | `(106, 207, 406, 651)` |
| **Confounder-Matched + OOF th = 0.41** | 67.81% | 52.37% | 52.15% | 52.19% | 23.32% | 80.98% | 76.68% | 0.4284 | `(73, 240, 201, 856)` |

### Healthy-Recall vs. Damaged-Recall Trade-Off & Primary Model Decision
- **Healthy Recall Gain vs. Miss-Rate Cost**: Confounder-matched undersampling at `th = 0.50` more than doubles Healthy Recall (`15.97%` $\rightarrow$ `33.87%`, reducing Healthy FPR from `84.03%` to `66.13%`), and at `th = 0.41` raises Healthy Recall to `23.32%`. However, because cross-run ROC-AUC on the 288-D feature space remains below `0.50` (`0.4284`–`0.4521`), shifting the operating point directly sacrifices Damaged Recall (`90.26%` $\rightarrow$ `61.59%` at `th = 0.50`, increasing missed damaged windows from `103` to `406`; and `80.98%` / `201` FN at `th = 0.41`) and lowers Macro-F1 (`52.68%` $\rightarrow$ `46.84%` / `52.19%`).
- **Why Original RF Remains Primary**: In civil Structural Health Monitoring, missing `38.4%` (`th = 0.50`) or `19.0%` (`th = 0.41`) of damaged windows poses an unacceptable safety risk compared to the baseline's `9.74%` miss rate (`90.26%` Damaged Recall). Consequently, the **Original RF Baseline (`RandomForest_ClassBalanced`) remains the primary Digital Twin model**.
