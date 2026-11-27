# Project Progress Log — Credit Risk Prediction & Explainable AI

## Phase Overview

| Phase | Scope | Status | Key Outputs |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Environment Setup, Dataset Acquisition & Initial Validation | **Completed** | `.venv`, `requirements.txt`, `src/download_data.py`, `src/validate_data.py`, `data/raw/*`, `notebooks/01_data_inspection.ipynb`, `tests/test_data_validation.py`, `reports/PHASE_1_REPORT.md`, `docs/*` |
| **Phase 2** | Exploratory Data Analysis (EDA) & Data Quality Deep Dive | **Completed** | `src/eda.py`, `reports/metrics/phase2_eda_summary.json`, `reports/figures/01`–`06`, `notebooks/02_exploratory_data_analysis.ipynb`, `tests/test_eda.py`, `reports/PHASE_2_REPORT.md`, `docs/PHASE_2_LEARNING_GUIDE.md` |
| **Phase 3** | Leak-Free Splitting, Preprocessing & Feature Engineering | **Completed** | `src/split_data.py`, `src/features.py`, `src/preprocessing.py`, `data/processed/{train,val,test}.csv`, `reports/metrics/phase3_split_and_preprocessing_summary.json`, `notebooks/03_preprocessing_and_feature_engineering.ipynb`, `tests/test_preprocessing.py`, `reports/PHASE_3_REPORT.md`, `docs/PHASE_3_LEARNING_GUIDE.md` |
| **Phase 4** | Baseline & Advanced Model Training + Experiment Tracking | **Completed** | `src/train.py`, `models/*.joblib`, `models/model_registry.json`, `reports/metrics/phase4_*`, `reports/figures/07_phase4_model_comparison.png`, `notebooks/04_model_training_and_comparison.ipynb`, `tests/test_training.py`, `reports/PHASE_4_REPORT.md`, `docs/PHASE_4_LEARNING_GUIDE.md` |
| **Phase 5** | Final Test Evaluation, Threshold Optimization & Explainable AI (SHAP) | **Completed** | `src/evaluate.py`, `src/explain.py`, `reports/metrics/phase5_*`, `reports/figures/08`–`12`, `notebooks/05_evaluation_and_explainability.ipynb`, `tests/test_evaluation_and_shap.py`, `reports/PHASE_5_REPORT.md`, `docs/PHASE_5_LEARNING_GUIDE.md` |
| **Phase 6** | Interactive Streamlit Inference App & Final Portfolio Polish | **Completed** | `src/predict.py`, `app.py`, `tests/test_inference.py`, `reports/PHASE_6_REPORT.md`, `docs/PHASE_6_LEARNING_GUIDE.md`, finalized `README.md` |

---

## End-to-End Engineering Highlights

- **Reproducibility:** Fixed `random_state = 42`, pinned `requirements.txt`, SHA-256 raw data provenance, and automated `pytest` verification across all 6 phases.
- **Zero Data Leakage:** Group-aware stratified splits (`0` duplicate-profile overlaps), `Pipeline`-encapsulated fitting strictly inside training folds, validation-only threshold tuning, and single locked evaluation on `test.csv`.
- **Verified Test Performance (`xgboost_tuned`, `n = 4,502`):** `ROC-AUC = 0.8000`, `PR-AUC = 0.5897`, `Brier Score = 0.1294`, and monotonic risk deciles (`4.43%` in `D1` to `73.61%` in `D10`).
- **Explainability & Interactive Delivery:** Exact TreeSHAP attributions (verified via log-odds additivity tests) integrated directly into the Streamlit web application (`app.py`).
