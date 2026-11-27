# Phase 6 Technical Report: Interactive Inference App & Final Project Summary

**Project:** Credit Risk Prediction & Explainable AI  
**Phase:** Phase 6 — Inference Service, Streamlit Application & Final Portfolio Polish  
**Deliverables:** `src/predict.py`, `app.py`, `tests/test_inference.py`, `docs/PHASE_6_LEARNING_GUIDE.md`, finalized `README.md` & `docs/PROJECT_PROGRESS.md`

---

## 1. Inference Architecture (`src/predict.py` + `app.py`)

- **`src/predict.py`:**
  - Caches and loads `models/best_model.joblib` (`xgboost_tuned`) and `models/model_registry.json`.
  - Validates single-applicant payloads (`validate_applicant_payload`) across all 23 raw semantic features.
  - Computes calibrated default probability, thresholded decision, illustrative risk tier, engineered behavioral snapshot (`utilization_sep`, `utilization_mean_6m`, `months_delayed`, `max_delinquency`, `pay_to_bill_ratio_6m`), and top-10 local TreeSHAP contributions via `src/explain.py`.
- **`app.py` (Streamlit Multi-Tab Application):**
  - **Tab 1 — Applicant Risk Scoring & Local SHAP:** Interactive inputs across Demographics/Credit Limit, Repayment Status, Bill Statements, and Payment Amounts, preset low/moderate/high-risk profiles, policy threshold selector (`0.30` F1-Opt, `0.15` Cost-Sensitive, `0.21` Youden's J, `0.50` Default, or custom slider), KPI metrics, and live local SHAP chart.
  - **Tab 2 — Model Comparison & Test Evaluation:** Phase 4 CV/validation table, Phase 5 locked test metrics across policies, Risk Decile Lift table, and ROC/PR/Calibration/Confusion Matrix figures.
  - **Tab 3 — Global SHAP & Project Summary:** Top 15 global SHAP features (`phase5_shap_global_importance.csv`) and global beeswarm/bar visualizations.
  - Includes a prominent educational/portfolio disclaimer noting the 2005 historical UCI dataset is **not** a production lending system and explicitly documenting the absence of a post-training demographic fairness audit (`SEX`, `AGE`, `MARRIAGE`) as a limitation.

---

## 2. Verification & End-to-End Test Results

- **`tests/test_inference.py`:**
  - Payload validation tests (missing fields, invalid `LIMIT_BAL`, `AGE`, negative `PAY_AMT`).
  - Monotonic risk ordering across Low / Moderate / High-Risk preset profiles.
  - Exact numerical parity (`atol=1e-6`) between `predict_and_explain()` and `best_model.joblib.predict_proba()`.
  - Headless Streamlit execution via `streamlit.testing.v1.AppTest.from_file("app.py").run()` confirming zero exceptions, 4 KPI metrics, and 3 tabs render cleanly.
- **Full Repository Pytest Suite:** Verified across all 6 phases (`tests/test_*.py`).
