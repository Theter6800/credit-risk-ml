# Phase 4 Technical Report: Model Training, Tuning & Validation Comparison

**Project:** Credit Risk Prediction & Explainable AI  
**Phase:** Phase 4 — Baseline & Advanced Model Training + Experiment Tracking  
**Protocol:** Strict separation — all CV (`5`-fold Stratified) and training performed on `data/processed/train.csv` (`21,002` rows); model comparison performed exclusively on `data/processed/val.csv` (`4,496` rows). `data/processed/test.csv` remains locked for Phase 5.

---

## 1. Model Comparison Summary

Source: [phase4_cv_results.csv](file:///Users/anirudh/Downloads/credit-risk-ml/reports/metrics/phase4_cv_results.csv) and [phase4_model_comparison.json](file:///Users/anirudh/Downloads/credit-risk-ml/reports/metrics/phase4_model_comparison.json).

| Model | CV ROC-AUC | Val ROC-AUC | Val PR-AUC | Val Brier | Val Log-Loss | Val F1 (@0.50) | Val Prec / Rec (@0.50) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`xgboost_tuned`** | **0.7848 ± 0.0078** | **0.7845** | **0.5531** | **0.1341** | **0.4271** | 0.4765 | 0.6772 / 0.3676 |
| `xgboost_calibrated` | 0.7848 ± 0.0078 | 0.7845 | 0.5501 | 0.1345 | 0.4286 | 0.4679 | 0.6841 / 0.3555 |
| `random_forest` | 0.7821 ± 0.0074 | 0.7813 | 0.5492 | 0.1624 | 0.5019 | **0.5358** | 0.5153 / 0.5579 |
| `logistic_regression_balanced` | 0.7675 ± 0.0052 | 0.7695 | 0.4986 | 0.1882 | 0.5696 | 0.5219 | 0.4575 / **0.6073** |
| `logistic_regression_baseline` | 0.7648 ± 0.0050 | 0.7663 | 0.5017 | 0.1412 | 0.4459 | 0.4035 | 0.6032 / 0.3031 |

---

## 2. Key Technical Insights

1. **Zero Overfitting / Tight CV-to-Validation Alignment:**
   - Every model's 5-fold CV ROC-AUC matches its validation ROC-AUC within ~0.002 (`0.7848` vs `0.7845` for `xgboost_tuned`, `0.7821` vs `0.7813` for `random_forest`), confirming our Phase 3 group-aware split and leak-free `Pipeline` design.
2. **Tree Ensembles Outperform Linear Baselines:**
   - `xgboost_tuned` improves validation ROC-AUC by **+0.0182** (`0.7845` vs `0.7663`) and PR-AUC by **+0.0514** (`0.5531` vs `0.5017`) over `logistic_regression_baseline`, capturing nonlinear interactions across delinquency history (`PAY_0..PAY_6`), credit limit, and utilization.
3. **Class Weighting vs. Probability Calibration:**
   - `logistic_regression_balanced` (`class_weight="balanced"`) and `random_forest` (`balanced_subsample`) achieve higher recall (`0.6073` and `0.5579`) at the default `0.50` threshold, **but degrade Brier score (`0.1882` and `0.1624`)** because upweighting defaults shifts raw probability estimates upward.
   - By contrast, `xgboost_tuned` achieves the lowest Brier score (`0.1341`) and Log-Loss (`0.4271`), meaning its predicted probabilities are natively well-calibrated without hurting ranking performance.
4. **Tuned XGBoost Hyperparameters:**
   - `n_estimators=350`, `max_depth=3`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=1.0`, `min_child_weight=3`, `reg_lambda=5.0`.
   - Shallow trees (`max_depth=3`) with moderate L2 regularization (`reg_lambda=5.0`) and slow shrinkage (`learning_rate=0.03`) generalize best on this noisy tabular credit dataset.

---

## 3. Saved Model & Metric Artifacts

- `models/best_model.joblib` (`xgboost_tuned`)
- `models/xgboost_tuned.joblib`, `models/xgboost_calibrated.joblib`, `models/random_forest.joblib`, `models/logistic_regression_baseline.joblib`, `models/logistic_regression_balanced.joblib`
- `models/model_registry.json`
- `reports/metrics/phase4_cv_results.csv` & `reports/metrics/phase4_model_comparison.json`
- `reports/figures/07_phase4_model_comparison.png`

---

## 4. Readiness for Phase 5

Why does `xgboost_tuned` have `recall = 0.3676` at threshold `0.50` even though it ranks defaults best (`ROC-AUC = 0.7845`)? Because with a `22.1%` base default rate, a `0.50` cutoff is conservative! In **Phase 5**, we will optimize the classification threshold on `val.csv` (e.g., F1-optimal and cost-sensitive cutoffs), inspect probability calibration curves, run a **single locked evaluation on `test.csv`**, and compute global + local **SHAP** explanations.
