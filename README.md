# Credit Risk Prediction & Explainable AI

An end-to-end, reproducible machine learning and explainable AI (XAI) system that predicts credit card default probability, compares linear and tree-ensemble models without data leakage, explains global and per-applicant risk drivers using TreeSHAP, and serves live predictions through an interactive Streamlit application.

> **Disclaimer:** This project uses a historical public benchmark dataset (Taiwan credit card clients from April–September 2005) for educational and portfolio purposes. It is **not** a production-ready lending or underwriting system and must not be used for real-world credit decisions without regulatory validation, fairness auditing, calibration under current macro-economic conditions, and domain governance.

---

## Key Results (Locked Test Set, `n = 4,502`, `22.10%` Default Rate)

| Model | Test ROC-AUC | Test PR-AUC | Test Brier Score | Test Log-Loss |
| :--- | :---: | :---: | :---: | :---: |
| **`xgboost_tuned` (Selected)** | **0.8000** | **0.5897** | **0.1294** | **0.4144** |
| `xgboost_calibrated` | 0.8003 | 0.5875 | 0.1296 | 0.4148 |
| `random_forest` | 0.7965 | 0.5893 | 0.1580 | 0.4907 |
| `logistic_regression_balanced` | 0.7788 | 0.5301 | 0.1864 | 0.5635 |
| `logistic_regression_baseline` | 0.7763 | 0.5366 | 0.1368 | 0.4348 |

- **Validation-Tuned Operating Thresholds (`xgboost_tuned` evaluated on `test.csv`):**
  - **F1-Optimal (`0.30`):** Precision `0.5519` | Recall `0.5558` | F1 `0.5538`
  - **Cost-Sensitive (`0.15`, `FN:FP = 5:1`):** Precision `0.3647` | Recall `0.8101` | F1 `0.5030`
  - **Conservative Default (`0.50`):** Precision `0.6988` | Recall `0.3940` | F1 `0.5039`
- **Calibration & Lift:** Empirical default rate across predicted risk deciles rises monotonically from **`4.43%` (`D1`)** to **`73.61%` (`D10`)**.
- **Top Global SHAP Drivers:** `PAY_0`, `max_delinquency` (engineered), `months_delayed` (engineered), `LIMIT_BAL`, `BILL_AMT1`, `PAY_AMT2`, `utilization_sep` (engineered).

---

## Dataset

- **Source:** [UCI Machine Learning Repository — Default of Credit Card Clients (ID: 350)](https://archive.ics.uci.edu/dataset/350/defaultofcreditcardclients)
- **Citation:** Yeh, I. C., & Lien, C. H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients.* Expert Systems with Applications, 36(2), 2473–2480.
- **Dimensions:** 30,000 records × 25 raw columns (`ID`, `X1`–`X23`, `Y`), split via group-aware stratification (`70% / 15% / 15%`) with zero duplicate feature-profile overlap across splits.

---

## Technology Stack

- **Data & Numerics:** Python 3.9, NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Modeling & Explainability:** Scikit-learn, XGBoost, SHAP, Joblib
- **App & Notebooks:** Streamlit, Jupyter
- **Testing & Reproducibility:** Pytest, PyYAML, `ucimlrepo`

---

## Repository Structure

```text
credit-risk-ml/
├── configs/
│   └── config.yaml                     # Centralized paths, split, training & evaluation settings
├── data/
│   ├── raw/                            # Untouched UCI CSV, variables & SHA-256 metadata
│   └── processed/                      # Group-stratified train.csv, val.csv, test.csv
├── docs/
│   ├── DATA_DICTIONARY.md              # Official variable definitions & Phase 1 anomalies
│   ├── PHASE_1_LEARNING_GUIDE.md       # ...through PHASE_6_LEARNING_GUIDE.md
│   └── PROJECT_PROGRESS.md             # Complete 6-phase engineering log
├── models/
│   ├── best_model.joblib               # Tuned XGBoost pipeline (preprocessor + estimator)
│   └── model_registry.json             # Selected model metadata, thresholds & test metrics
├── notebooks/
│   ├── 01_data_inspection.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_preprocessing_and_feature_engineering.ipynb
│   ├── 04_model_training_and_comparison.ipynb
│   └── 05_evaluation_and_explainability.ipynb
├── reports/
│   ├── figures/                        # 12 diagnostic EDA, model, calibration & SHAP plots
│   ├── metrics/                        # JSON/CSV summaries for Phases 1–5
│   └── PHASE_1_REPORT.md ... PHASE_6_REPORT.md
├── src/
│   ├── config.py                       # Cross-platform path & YAML loader
│   ├── download_data.py                # Reproducible UCI dataset acquisition
│   ├── validate_data.py                # Read-only raw schema & quality validation
│   ├── eda.py                          # Statistical EDA & diagnostic plots
│   ├── split_data.py                   # Group-aware stratified train/val/test split
│   ├── features.py                     # Row-wise cleaning & 14 domain features
│   ├── preprocessing.py                # Linear & tree Scikit-learn preprocessors
│   ├── train.py                        # 5-fold CV, RandomizedSearchCV & model comparison
│   ├── evaluate.py                     # Val threshold tuning & locked test evaluation
│   ├── explain.py                      # Global & local TreeSHAP explainability
│   └── predict.py                      # Validated inference & SHAP payload service
├── tests/
│   ├── test_data_validation.py
│   ├── test_eda.py
│   ├── test_preprocessing.py
│   ├── test_training.py
│   ├── test_evaluation_and_shap.py
│   └── test_inference.py
├── app.py                              # Interactive Streamlit scoring & SHAP dashboard
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Quickstart & End-to-End Reproduction

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(macOS note: XGBoost requires OpenMP runtime — install with `brew install libomp` if not present.)*

### 2. Run the Full Reproducible Pipeline

```bash
python -m src.download_data
python -m src.validate_data
python -m src.eda
python -m src.split_data
python -m src.preprocessing
python -m src.train
python -m src.evaluate
python -m src.explain
```

### 3. Run Automated Tests

```bash
pytest -v
```

### 4. Launch the Interactive Streamlit Application

```bash
streamlit run app.py
```

---

## Project Status

All 6 phases are **Complete**:
- Phase 1: Environment Setup, Dataset Acquisition & Initial Validation
- Phase 2: Exploratory Data Analysis (EDA) & Data Quality Deep Dive
- Phase 3: Leak-Free Splitting, Preprocessing & Feature Engineering
- Phase 4: Baseline & Advanced Model Training + Experiment Tracking
- Phase 5: Final Test Evaluation, Threshold Optimization & Explainable AI (SHAP)
- Phase 6: Interactive Streamlit Inference App & Final Portfolio Polish
