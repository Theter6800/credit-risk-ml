# Phase 5 Technical Report: Final Test Evaluation, Threshold Optimization & Explainable AI

**Project:** Credit Risk Prediction & Explainable AI  
**Phase:** Phase 5 — Threshold Optimization, Locked Test Evaluation & SHAP Explainability  
**Evaluation Protocol:** Decision thresholds tuned strictly on `data/processed/val.csv` (`4,496` rows); final evaluation executed once on locked `data/processed/test.csv` (`4,502` rows, `22.10%` default rate).

---

## 1. Validation-Selected Thresholds & Locked Test Performance (`xgboost_tuned`)

Source: [phase5_evaluation_summary.json](file:///Users/anirudh/Downloads/credit-risk-ml/reports/metrics/phase5_evaluation_summary.json)

| Operating Policy | Threshold (from `val`) | Test Precision | Test Recall | Test F1 | Test Accuracy | Confusion Matrix (`TN / FP / FN / TP`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Default Cutoff | `0.50` | **0.6988** | 0.3940 | 0.5039 | **0.8285** | `3338 / 169 / 603 / 392` |
| **F1-Optimal (Recommended Balanced)** | **`0.30`** | 0.5519 | 0.5558 | **0.5538** | 0.8021 | `3058 / 449 / 442 / 553` |
| Youden's $J$ | `0.21` | 0.4584 | 0.6754 | 0.5461 | 0.7519 | `2713 / 794 / 323 / 672` |
| Cost-Sensitive (`FN:FP = 5:1`) | `0.15` | 0.3647 | **0.8101** | 0.5030 | 0.6462 | `2103 / 1404 / 189 / 806` |

- **Threshold-Independent Test Metrics (`xgboost_tuned`):**
  - **ROC-AUC:** `0.8000`
  - **PR-AUC:** `0.5897` (vs. `0.2210` naive baseline)
  - **Brier Score:** `0.1294`
  - **Log-Loss:** `0.4144`

---

## 2. All Models on Locked Test Set (`@ 0.50`)

| Model | Test ROC-AUC | Test PR-AUC | Test Brier Score | Test Log-Loss |
| :--- | :---: | :---: | :---: | :---: |
| `xgboost_tuned` | 0.8000 | **0.5897** | **0.1294** | **0.4144** |
| `xgboost_calibrated` | **0.8003** | 0.5875 | 0.1296 | 0.4148 |
| `random_forest` | 0.7965 | 0.5893 | 0.1580 | 0.4907 |
| `logistic_regression_balanced` | 0.7788 | 0.5301 | 0.1864 | 0.5635 |
| `logistic_regression_baseline` | 0.7763 | 0.5366 | 0.1368 | 0.4348 |

---

## 3. Probability Calibration & Risk Decile Lift (`test.csv`)

Across 10 predicted-risk deciles (`D1`–`D10`) from `xgboost_tuned`:
- **`D1` (Lowest Risk):** Mean predicted `4.42%`, observed default rate **`4.43%`** (`20 / 451`)
- **`D5` (Mid Risk):** Mean predicted `13.65%`, observed default rate **`13.78%`** (`62 / 450`)
- **`D9` (High Risk):** Mean predicted `43.24%`, observed default rate **`42.22%`** (`190 / 450`)
- **`D10` (Top Decile):** Mean predicted `69.95%`, observed default rate **`73.61%`** (`332 / 451`)

Observed default risk increases monotonically across every decile (`4.43%` → `73.61%`), confirming strong calibration and ranking separation.

---

## 4. Global & Local SHAP Explainability (`xgboost_tuned`)

Source: [phase5_shap_global_importance.csv](file:///Users/anirudh/Downloads/credit-risk-ml/reports/metrics/phase5_shap_global_importance.csv)

Top 10 global drivers by mean `|SHAP|` across all `4,502` test records:
1. `PAY_0` (`0.36064`)
2. `max_delinquency` (`0.23247` — engineered)
3. `months_delayed` (`0.19721` — engineered)
4. `LIMIT_BAL` (`0.08042`)
5. `BILL_AMT1` (`0.07379`)
6. `PAY_AMT2` (`0.07377`)
7. `utilization_sep` (`0.06782` — engineered)
8. `bill_change_sep_vs_apr` (`0.06540` — engineered)
9. `total_bill_6m` (`0.06135` — engineered)
10. `PAY_AMT1` (`0.05850`)

Notably, 6 of the top 12 SHAP features are domain features engineered in Phase 3, and TreeSHAP's exact log-odds additivity property ($\text{sigmoid}(\phi_0 + \sum \phi_j) = \hat{p}$) is verified by automated tests.

---

## 5. Limitations & Responsible AI Notes

- The dataset reflects Taiwanese credit card clients from 2005 and excludes external bureau scores, employment/income, and macroeconomic shifts.
- **No Demographic Fairness Evaluation Included:** Protected demographic fields (`SEX`, `AGE`, `MARRIAGE`) remain in the benchmark feature set, and no post-training fairness evaluation (e.g., subgroup FPR/FNR parity, Equalized Odds, or Demographic Parity checks across demographic groups) was conducted. Real-world deployment would require removing protected attributes or running formal fairness auditing and regulatory compliance checks.

---

## 6. Readiness for Phase 6

All evaluation figures (`08`–`12`), locked test metrics, thresholds in `models/model_registry.json`, and `explain_single_instance()` in `src/explain.py` are verified and ready for **Phase 6: Interactive Streamlit Inference App & Final Portfolio Polish**.
