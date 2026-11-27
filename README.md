# Credit Risk Prediction & Explainable AI

An end-to-end, reproducible machine learning and explainable AI (XAI) system that predicts credit card default probability, compares linear and tree-ensemble models without data leakage, explains global and per-applicant risk drivers using TreeSHAP, and serves live predictions through an interactive Streamlit application.

> **Disclaimer:** This project uses a historical public benchmark dataset (Taiwan credit card clients from April–September 2005) for educational and portfolio purposes. It is **not** a production-ready lending or underwriting system and must not be used for real-world credit decisions without regulatory validation, demographic fairness auditing, calibration under current macro-economic conditions, and domain governance.

---

## Interactive Streamlit Application

### 1. Live Applicant Risk Scoring & Local SHAP Explanation
![Streamlit Risk Scoring and Local SHAP](reports/figures/streamlit_app_local_shap.png)

### 2. Model Benchmark & Locked Test Set Evaluation
![Streamlit Model Comparison and Evaluation](reports/figures/streamlit_app_evaluation.png)

### 3. Global SHAP Explainability Dashboard
![Streamlit Global SHAP Summary](reports/figures/streamlit_app_global_shap.png)

---

## Key Results (Locked Test Set, `n = 4,502`, `22.10%` Default Rate)

| Model | Val ROC-AUC (Selection) | Test ROC-AUC | Test PR-AUC | Test Brier Score | Test Log-Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`xgboost_tuned` (Selected)** | **0.7845** | 0.8000 | **0.5897** | **0.1294** | **0.4144** |
| `xgboost_calibrated` | 0.7845 | **0.8003** | 0.5875 | 0.1296 | 0.4148 |
| `random_forest` | 0.7813 | 0.7965 | 0.5893 | 0.1580 | 0.4907 |
| `logistic_regression_balanced` | 0.7695 | 0.7788 | 0.5301 | 0.1864 | 0.5635 |
| `logistic_regression_baseline` | 0.7663 | 0.7763 | 0.5366 | 0.1368 | 0.4348 |

- **Validation-Selected Model & Threshold Protocol (Zero Test Leakage):**
  - Model selection in `src/train.py` uses **only** `train.csv` (5-fold Stratified CV) and `val.csv` (`load_train_val_splits()` never touches `test.csv`). `xgboost_tuned` was selected strictly on validation performance (`val_roc_auc = 0.7845`, `val_pr_auc = 0.5531`, `val_brier_score = 0.1341`).
  - Decision thresholds (`0.30` F1-Optimal, `0.21` Youden's $J$, `0.15` Cost-Sensitive 5:1) were tuned strictly on `val.csv` inside `src/evaluate.py` prior to the single locked evaluation on `test.csv`.
- **Test Operating Points (`xgboost_tuned`):**
  - **F1-Optimal (`0.30`):** Precision `0.5519` | Recall `0.5558` | F1 `0.5538` (`TN=3058, FP=449, FN=442, TP=553`)
  - **Cost-Sensitive (`0.15`, `FN:FP = 5:1`):** Precision `0.3647` | Recall `0.8101` | F1 `0.5030` (`TN=2103, FP=1404, FN=189, TP=806`)
  - **Conservative Default (`0.50`):** Precision `0.6988` | Recall `0.3940` | F1 `0.5039` (`TN=3338, FP=169, FN=603, TP=392`)
- **Calibration & Lift:** Empirical default rate across predicted risk deciles rises monotonically from **`4.43%` (`D1`)** to **`73.61%` (`D10`)**.

---

## Diagnostic Visualizations

### ROC, Precision-Recall & Calibration Curves (`test.csv`)
![Test ROC, Precision-Recall and Calibration Curves](reports/figures/08_phase5_roc_pr_calibration_test.png)

### Validation Threshold Sweep & Test Confusion Matrices
![Validation Threshold Optimization and Test Confusion Matrices](reports/figures/09_phase5_threshold_and_confusion_matrix.png)

### Global SHAP Feature Impact Summary (`test.csv`)
![Global SHAP Feature Impact Beeswarm](reports/figures/10_phase5_shap_global_summary.png)

---

## Limitations & Responsible AI Considerations

1. **No Formal Demographic Fairness Evaluation Included (Known Limitation):** While Phase 2 EDA documented historical default rates across demographic attributes (`SEX`, `MARRIAGE`, `AGE`), this project does **not** include a post-training algorithmic fairness audit (such as subgroup False Positive / False Negative parity, Demographic Parity, Equalized Odds, or disparate-impact testing across protected attributes), nor does it exclude protected attributes from modeling. Before any real-world credit application, protected attributes should be removed or audited rigorously under applicable fair-lending regulations.
2. **Historical & Geographic Scope:** Data covers Taiwanese credit card clients from April–September 2005; consumer behavior, interest rates, and macroeconomic conditions differ significantly today.
3. **Missing External Risk Signals:** The dataset lacks income, employment status, debt-to-income ratio, and external credit bureau scores—leading to irreducible label ambiguity (21 duplicate feature profiles in the raw dataset exhibit conflicting default outcomes).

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
│   ├── raw/                            # Populated by `python -m src.download_data`
│   └── processed/                      # Populated by `python -m src.split_data`
├── docs/
│   ├── DATA_DICTIONARY.md              # Official variable definitions & Phase 1 anomalies
│   ├── PHASE_1_LEARNING_GUIDE.md       # ...through PHASE_6_LEARNING_GUIDE.md
│   └── PROJECT_PROGRESS.md             # Complete 6-phase engineering log
├── models/
│   ├── best_model.joblib               # Tuned XGBoost pipeline (included for app.py)
│   └── model_registry.json             # Selected model metadata, thresholds & test metrics
├── notebooks/
│   ├── 01_data_inspection.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_preprocessing_and_feature_engineering.ipynb
│   ├── 04_model_training_and_comparison.ipynb
│   └── 05_evaluation_and_explainability.ipynb
├── reports/
│   ├── figures/                        # EDA, model, calibration, SHAP & Streamlit visuals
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

## Quickstart & Reproducing Results from a Fresh Clone

### 1. Environment Setup

```bash
git clone https://github.com/Theter6800/credit-risk-ml.git
cd credit-risk-ml
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(macOS note: XGBoost requires the OpenMP runtime — run `brew install libomp` if not already installed.)*

### 2. Run the Interactive App Immediately (Using Committed `models/best_model.joblib`)

```bash
streamlit run app.py
```

### 3. Reproduce the Full Pipeline & Test Suite from Scratch

```bash
python -m src.download_data
python -m src.validate_data
python -m src.eda
python -m src.split_data
python -m src.preprocessing
python -m src.train
python -m src.evaluate
python -m src.explain
pytest -v
```
