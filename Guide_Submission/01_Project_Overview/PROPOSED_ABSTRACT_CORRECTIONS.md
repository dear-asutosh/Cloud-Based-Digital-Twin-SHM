# Proposed Abstract Corrections (Requires Project Guide Approval)

**Document Purpose:** Resolve the scope discrepancy between [`Abstract.pdf`](Abstract.pdf) and the finalized implementation in [`Project_Scope.md`](Project_Scope.md) without silently modifying the approved abstract.

---

## 1. Original Wording in `Abstract.pdf`

In [`01_Project_Overview/Abstract.pdf`](Abstract.pdf), the proposed comparative models are stated as:

> *"To assess the effectiveness of the proposed approach, Random Forest will be compared with other conventional machine-learning algorithms, including Support Vector Machine (SVM), K-Nearest Neighbors (KNN), and XGBoost."*

---

## 2. Assessment of the Discrepancy

1. **Explicitly Proposed vs. Optional:** Unlike Finite Element Modeling (FEM)—which the abstract explicitly frames as conditional (*"may be used... depending on data availability"*)—KNN is listed alongside SVM and XGBoost as one of the comparative algorithms.
2. **Unmet Objective Status:** Because KNN was not implemented, the comparative objective in the abstract is currently **PARTIAL** rather than fully satisfied.
3. **Justification for Exclusion:** [`Project_Scope.md`](Project_Scope.md#L32) formally documents why KNN was excluded after Phase 2:
   * KNN requires $O(N \cdot D)$ distance computations at inference time across `10,932` 288-dimensional training vectors, creating prohibitive single-window latency for real-time Digital Twin streaming compared to tree ensembles and parametric/kernel models.
   * Furthermore, the research scope was locked around three complementary model families: bagging (`Random Forest`), kernel margin (`SVM-RBF`), and gradient boosting (`XGBoost`).

---

## 3. Suggested Corrected Sentence

Replace the original sentence in the abstract with:

> *"To assess the effectiveness of the proposed approach, Random Forest will be compared with other conventional machine-learning algorithms, specifically Support Vector Machine (SVM) and XGBoost."*

*(Optional addition if retaining rationale in the abstract/introduction: "K-Nearest Neighbors (KNN) was excluded from final benchmarking due to its $O(N \cdot D)$ inference latency across large training caches in real-time Digital Twin streaming.")*

---

## 4. Recommendation

**Obtain formal approval from the Project Guide (Dr. Subasish Mohapatra)** before replacing [`Abstract.pdf`](Abstract.pdf) or updating the bound dissertation front-matter. Do not silently overwrite [`Abstract.pdf`](Abstract.pdf) prior to guide sign-off.

