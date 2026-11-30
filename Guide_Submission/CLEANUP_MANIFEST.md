# Guide_Submission Cleanup Manifest (STEP 1 — Awaiting Approval)

**Project:** Cloud-Based Digital Twinning for Structural Health Monitoring Using Random Forest  
**Scope:** Complete file-by-file classification of `Guide_Submission/` prior to removing unrelated Phase 6 (Unsupervised) and Phase 7 (Semi-Supervised) extensions.  
**Safety Status:** No files have been deleted or moved yet. `Cloud-Based-Digital-Twin-SHM/` is untouched.

---

## Summary Counts

| Classification | Count | Scope Action |
| :--- | :---: | :--- |
| **KEEP** | 51 files | Directly required by the abstract & core supervised research (RF, SVM, XGBoost, preprocessing, Digital Twin prototype). |
| **KEEP SUPPORTING** | 52 files | Relevant Phase 1–4 evidence, figures, literature review, scope/audit docs, and reproducibility files. |
| **EXCLUDE** | 12 files (+ `__pycache__/*.pyc`) | Phase 6 unsupervised extension (`Isolation Forest`, `One-Class SVM`), Phase 7 semi-supervised protocol, and Python bytecode caches. |
| **REVIEW** | 1 file | Uncertain naming/relevance; awaiting manual approval. |

---

## 1. EXCLUDE — Proposed for Removal from `Guide_Submission/`

| Original Path (relative to `Guide_Submission/`) | Reason for Exclusion | Any Retained File Depends on It? |
| :--- | :--- | :--- |
| `05_Experimental_Results/Phase6_Unsupervised_Extension/phase6_unsupervised_anomaly_detection_report.md` | Phase 6 unsupervised anomaly detection (`Isolation Forest`, `One-Class SVM`) — outside approved abstract scope. | **No.** Only referenced in `README.md` directory tree (to be updated in Step 2). |
| `05_Experimental_Results/Phase6_Unsupervised_Extension/metrics/phase6_1_per_run_prediction_breakdown.csv` | Phase 6 unsupervised per-run metrics (`Isolation Forest`, `One-Class SVM`). | **No.** |
| `05_Experimental_Results/Phase6_Unsupervised_Extension/metrics/protocol_a_cv_unsupervised_results.json` | Phase 6 unsupervised Protocol A CV metrics. | **No.** |
| `05_Experimental_Results/Phase6_Unsupervised_Extension/metrics/protocol_b_unsupervised_results.json` | Phase 6 unsupervised Protocol B metrics. | **No.** |
| `05_Experimental_Results/Phase6_Unsupervised_Extension/figures/fig14_anomaly_score_distributions.png` | Phase 6 unsupervised figure. | **No.** |
| `05_Experimental_Results/Phase6_Unsupervised_Extension/figures/fig15_confusion_matrices.png` | Phase 6 unsupervised figure. | **No.** |
| `05_Experimental_Results/Phase6_Unsupervised_Extension/figures/fig16_roc_pr_curves.png` | Phase 6 unsupervised figure. | **No.** |
| `05_Experimental_Results/Phase6_Unsupervised_Extension/figures/fig17_protocol_a_cv_comparison.png` | Phase 6 unsupervised figure. | **No.** |
| `05_Experimental_Results/Phase6_Unsupervised_Extension/figures/fig18_operational_confounder_audit.png` | Phase 6 unsupervised figure. | **No.** |
| `05_Experimental_Results/Phase6_Unsupervised_Extension/figures/fig19_damage_severity_profile.png` | Phase 6 unsupervised figure. | **No.** |
| `05_Experimental_Results/Phase6_Unsupervised_Extension/figures/fig20_threshold_sensitivity_curves.png` | Phase 6 unsupervised figure. | **No.** |
| `05_Experimental_Results/Phase7_SemiSupervised_Protocol_Summary.md` | Phase 7 semi-supervised (`Self-Training`) protocol summary — outside approved abstract scope. | **No.** Only referenced in `README.md` directory tree (to be updated in Step 2). |
| `04_Implementation/source/**/__pycache__/*.pyc` and `06_Digital_Twin_Prototype/backend/__pycache__/*.pyc` | Generated Python bytecode caches (already ignored by `.gitignore`). | **No.** |

*(Note: After removing the 11 files in `05_Experimental_Results/Phase6_Unsupervised_Extension/`, the empty `Phase6_Unsupervised_Extension/` directory tree will also be removed.)*

---

## 2. REVIEW — Uncertain Relevance (Awaiting Manual Approval)

| Original Path (relative to `Guide_Submission/`) | Why Marked for Manual Review |
| :--- | :--- |
| `07_Project_Status/Phase6_Final_Validation_Report.md` | **Naming collision:** Despite the `Phase6_` prefix, this document is the **consolidated final audit of Phases 1–5** (Random Forest, SVM, XGBoost, Phase 4 XAI, and Phase 5 Digital Twin Prototype). It contains **no** unsupervised/semi-supervised experiments, but its title (`Phase 6`) may be confused with the excluded Phase 6 unsupervised extension. Recommend **KEEP** (or rename to `Final_Validation_Report.md` if you approve). |

*(Note on `04_Implementation/source/src/preprocessing/data_loader.py`: This file is **KEEP**, but it contains two helper functions—`get_semi_supervised_budget_split()` and `get_unsupervised_healthy_splits()`—that are not called by any retained script or test. Leaving them in `data_loader.py` is harmless, or they can be kept as-is to avoid unnecessary code edits.)*

---

## 3. KEEP — Core Abstract-Required Files

* **Project Overview (`01_Project_Overview/`):**
  * `Abstract.pdf`
  * `Project_Scope.md` *(to be updated in Step 2 to remove archived Phase 6/7 mention if desired)*
  * `PROPOSED_ABSTRACT_CORRECTIONS.md` *(KNN exclusion scope note for guide approval)*
* **Implementation (`04_Implementation/`):**
  * `requirements.txt`, `execution_instructions.md`
  * `source/src/__init__.py`
  * `source/src/dataset_analysis/`: `__init__.py`, `dataset_profile.py`, `exploratory_analysis.py`, `inspect_hdf5.py`
  * `source/src/preprocessing/`: `__init__.py`, `data_loader.py`, `feature_extraction.py`, `signal_preprocessing.py`
  * `source/src/models/`: `__init__.py`, `random_forest.py`, `svm_model.py`, `xgboost_model.py`, `validate_svm.py`, `validate_xgboost.py`
  * `source/src/evaluation/`: `__init__.py`, `metrics.py`
  * `source/src/run_phase2_rf_baseline.py`, `source/src/train_comparative.py`
  * `source/tests/`: `test_preprocessing.py`, `test_metrics.py`, `test_comparative_runner.py`, `test_phase5_prototype.py`
* **Core Supervised Results (`05_Experimental_Results/`):**
  * `Model_Comparison.md`, `MODEL_COMPARISON_METHODOLOGY_NOTES.md`
  * `Evaluation_Metrics/dataset_records_metadata.csv`, `dataset_summary.json`
  * `Evaluation_Metrics/phase2_rf_baseline/` (all 6 files: `rf_baseline_metrics.json`, `rf_baseline_summary.csv`, `rf_confusion_matrices.csv`, `rf_feature_importance_by_channel.csv`, `rf_feature_importance_by_type.csv`, `rf_feature_importance_individual.csv`)
  * `Evaluation_Metrics/phase3_comparative/` (all 8 files: `comparative_summary_metrics.json`, `comparative_summary_table.csv`, `executive_summary.txt`, `harmonized_latency_benchmarks.json`, `randomforest_classbalanced_metrics.json`, `randomforest_runbalanced_metrics.json`, `svm_rbf_metrics.json`, `xgboost_metrics.json`)
* **Digital Twin Prototype (`06_Digital_Twin_Prototype/`):**
  * `README.md`, `Phase5_Prototype_Implementation_Report.md`
  * `backend/`: `main.py`, `requirements.txt`, `README.md`, `scaler_protocol_b.joblib`, `protocol_b_test_telemetry.npz`, `models/rf_reproduced_protocol_b_cb.joblib`
  * `frontend/`: `index.html`, `package.json`, `package-lock.json`, `postcss.config.js`, `tailwind.config.js`, `vite.config.js`, `README.md`, `src/App.jsx`, `src/index.css`, `src/main.jsx`, `src/components/*.jsx` (7 components)

---

## 4. KEEP SUPPORTING — Evidence, Figures, Literature, & Repo Docs

* **Literature Review (`02_Literature_Review/`):** `Literature_Review.md`, `References.md`
* **Dataset & Methodology (`03_Dataset_and_Methodology/`):** `Dataset_Description.md`, `Data_Preprocessing.md`, `Research_Methodology.md`
* **Phase 4 Interpretation & Error Analysis (`05_Experimental_Results/Evaluation_Metrics/phase4_interpretation/`):** All 21 files across `task_4_1/`, `task_4_2/`, `task_4_3/`, and `task_4_4/` (RF/SVM/XGBoost per-run error dissection, operational confounders, Gini/SHAP/Permutation XAI, SVM margin analysis).
* **Figures (`05_Experimental_Results/Figures/`):** All 33 figures across `dataset_and_signals/` (9), `phase2_rf_baseline/` (5), `phase3_comparative/` (7), and `phase4_interpretation/` (12).
* **Project Status & Root (`07_Project_Status/` & root):** `Work_Completed.md`, `README.md`, `.gitignore`, `FINAL_PRE_PUSH_AUDIT.md`.

