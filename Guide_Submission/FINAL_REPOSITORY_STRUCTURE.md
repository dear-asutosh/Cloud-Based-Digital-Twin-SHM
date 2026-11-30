# Final Repository Structure (`Guide_Submission/`)

```text
Guide_Submission/
├── .gitignore
├── README.md
├── CLEANUP_MANIFEST.md
├── FINAL_PRE_PUSH_AUDIT.md
├── FINAL_REPOSITORY_STRUCTURE.md
├── FINAL_CLEANUP_REPORT.md
│
├── 01_Project_Overview/
│   ├── Abstract.pdf
│   ├── Project_Scope.md
│   └── PROPOSED_ABSTRACT_CORRECTIONS.md
│
├── 02_Literature_Review/
│   ├── Literature_Review.md
│   └── References.md
│
├── 03_Dataset_and_Methodology/
│   ├── Dataset_Description.md
│   ├── Data_Preprocessing.md
│   └── Research_Methodology.md
│
├── 04_Implementation/
│   ├── requirements.txt
│   ├── execution_instructions.md
│   └── source/
│       ├── src/
│       │   ├── __init__.py
│       │   ├── run_phase2_rf_baseline.py
│       │   ├── train_comparative.py
│       │   ├── dataset_analysis/
│       │   │   ├── __init__.py
│       │   │   ├── dataset_profile.py
│       │   │   ├── exploratory_analysis.py
│       │   │   └── inspect_hdf5.py
│       │   ├── preprocessing/
│       │   │   ├── __init__.py
│       │   │   ├── data_loader.py
│       │   │   ├── feature_extraction.py
│       │   │   └── signal_preprocessing.py
│       │   ├── models/
│       │   │   ├── __init__.py
│       │   │   ├── random_forest.py
│       │   │   ├── svm_model.py
│       │   │   ├── validate_svm.py
│       │   │   ├── xgboost_model.py
│       │   │   └── validate_xgboost.py
│       │   └── evaluation/
│       │       ├── __init__.py
│       │       └── metrics.py
│       └── tests/
│           ├── test_preprocessing.py
│           ├── test_metrics.py
│           ├── test_comparative_runner.py
│           └── test_phase5_prototype.py
│
├── 05_Experimental_Results/
│   ├── Model_Comparison.md
│   ├── MODEL_COMPARISON_METHODOLOGY_NOTES.md
│   ├── Evaluation_Metrics/
│   │   ├── dataset_records_metadata.csv
│   │   ├── dataset_summary.json
│   │   ├── phase2_rf_baseline/           # 6 RF baseline metric & importance files
│   │   ├── phase3_comparative/           # 8 RF vs. SVM vs. XGBoost metric & benchmark files
│   │   └── phase4_interpretation/        # 21 files across task_4_1..task_4_4
│   └── Figures/
│       ├── dataset_and_signals/          # 9 figures (fig1–fig9)
│       ├── phase2_rf_baseline/           # 5 figures
│       ├── phase3_comparative/           # 7 figures
│       └── phase4_interpretation/        # 12 figures (figure_14–figure_24 + consolidated)
│
├── 06_Digital_Twin_Prototype/
│   ├── README.md
│   ├── Phase5_Prototype_Implementation_Report.md
│   ├── backend/
│   │   ├── main.py
│   │   ├── requirements.txt
│   │   ├── README.md
│   │   ├── scaler_protocol_b.joblib
│   │   ├── protocol_b_test_telemetry.npz
│   │   └── models/
│   │       └── rf_reproduced_protocol_b_cb.joblib
│   └── frontend/
│       ├── index.html
│       ├── package.json
│       ├── package-lock.json
│       ├── postcss.config.js
│       ├── tailwind.config.js
│       ├── vite.config.js
│       ├── README.md
│       └── src/
│           ├── App.jsx
│           ├── index.css
│           ├── main.jsx
│           └── components/               # 7 React UI components
│
└── 07_Project_Status/
    ├── Work_Completed.md
    └── Final_Validation_Report.md          # Phases 1–5 & Digital Twin prototype audit
```


### Additional Experiment Directory (Phase 5 RF Optimization)
```text
├── 04_Implementation/
│   ├── source/src/run_phase5_rf_optimization.py
│   ├── source/tests/test_phase5_rf_optimization.py
│   └── outputs/phase5_rf_optimization/
│       └── rf_optimized_protocol_b.joblib      # Pipeline(StandardScaler + RF)
└── 05_Experimental_Results/
    └── phase5_rf_optimization/
        ├── cv_results.csv
        ├── best_parameters.json
        ├── validation_summary.json
        ├── final_test_metrics.json
        ├── comparison_with_baseline.md
        ├── optimization_methodology.md
        ├── dataset_adjustment_ablation.json
        └── confusion_matrix.png
```
