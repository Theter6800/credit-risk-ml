# Phase 3 Technical Report: Leak-Free Splitting, Preprocessing & Feature Engineering

**Project:** Credit Risk Prediction & Explainable AI  
**Phase:** Phase 3 — Leak-Free Splitting, Preprocessing & Feature Engineering  
**Outputs:** `data/processed/{train,val,test}.csv`, `src/split_data.py`, `src/features.py`, `src/preprocessing.py`, `reports/metrics/phase3_split_and_preprocessing_summary.json`, `notebooks/03_preprocessing_and_feature_engineering.ipynb`

---

## 1. Group-Aware Stratified Data Splitting

To prevent duplicate feature profiles (`108` rows across `52` unique profiles identified in Phase 2) from appearing in both training and evaluation splits, [split_data.py](file:///Users/anirudh/Downloads/credit-risk-ml/src/split_data.py) drops `ID`, renames raw columns `X1`–`X23` to official semantic names, hashes each client's 23-feature vector, and performs deterministic group-level stratified splitting (`random_state = 42`):

| Split | File | Rows | Share | Default Count | Default Rate |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Train** | `data/processed/train.csv` | 21,002 | 70.01% | 4,648 | 22.13% |
| **Validation** | `data/processed/val.csv` | 4,496 | 14.99% | 993 | 22.09% |
| **Test** | `data/processed/test.csv` | 4,502 | 15.01% | 995 | 22.10% |
| **Total** | — | **30,000** | **100.00%** | **6,636** | **22.12%** |

- **Feature-Profile Overlap Across Splits:** `0` (`train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`).
- **Raw Data Integrity:** `data/raw/default_of_credit_card_clients_raw.csv` remains unmodified (SHA-256 verified by tests).

---

## 2. Row-Wise Cleaning & Domain Feature Engineering

Implemented in `CreditFeatureEngineer` ([features.py](file:///Users/anirudh/Downloads/credit-risk-ml/src/features.py)), executing strictly row-by-row with zero cross-row statistics:

1. **Undocumented Category Consolidation:**
   - `EDUCATION`: `{0, 5, 6}` mapped to `4` (`Others`).
   - `MARRIAGE`: `{0}` mapped to `3` (`Others`).
2. **14 Engineered Domain Features:**
   - *Credit Utilization:* `utilization_sep`, `utilization_mean_6m`, `utilization_max_6m`, `over_limit_sep`
   - *Delinquency Severity & Trajectory:* `months_delayed`, `max_delinquency`, `recent_delinquency_flag`, `delinquency_trend` (`PAY_0 - PAY_6`)
   - *Billing & Payment Coverage:* `total_bill_6m`, `total_pay_6m`, `bill_change_sep_vs_apr`, `pay_to_bill_ratio_6m`, `zero_pay_months`, `negative_bill_months`

---

## 3. Model-Specific Preprocessing Pipelines

Implemented in [preprocessing.py](file:///Users/anirudh/Downloads/credit-risk-ml/src/preprocessing.py):

- **`build_linear_preprocessor()`** (for Logistic Regression):
  - `OneHotEncoder(drop="if_binary")` on `SEX`, `EDUCATION`, `MARRIAGE` (`8` encoded columns)
  - `non_negative_log1p` + `StandardScaler` on `LIMIT_BAL`, `PAY_AMT1`–`PAY_AMT6`, `total_pay_6m` (`8` columns)
  - `signed_log1p` (`sign(x) * log1p(|x|)`) + `StandardScaler` on signed skewed bill & utilization features (`11` columns)
  - `StandardScaler` on `AGE`, `PAY_0`–`PAY_6`, and bounded engineered counts/ratios/flags (`15` columns)
- **`build_tree_preprocessor()`** (for Random Forest & XGBoost):
  - Same `OneHotEncoder(drop="if_binary")` on nominal categoricals (`8` columns)
  - `passthrough` on all `34` numerical/ordinal/engineered features so monetary units remain directly interpretable for tree splits and SHAP explanations.

### Verification Summary (`phase3_split_and_preprocessing_summary.json`)
- Both pipelines fit **strictly on `X_train` (`21,002` rows)** and transform `val` (`4,496` rows) and `test` (`4,502` rows) into `(N, 42)` finite feature matrices (`all_finite = True` across all splits).
- Both pipelines serialize and reload cleanly via `joblib` for Phase 4 training and Phase 6 inference.

---

## 4. Readiness for Phase 4

All 16 `pytest` assertions pass, `notebooks/03_preprocessing_and_feature_engineering.ipynb` executes cleanly, and `data/processed/{train,val,test}.csv` are ready for **Phase 4: Baseline & Advanced Model Training + Experiment Tracking**.
