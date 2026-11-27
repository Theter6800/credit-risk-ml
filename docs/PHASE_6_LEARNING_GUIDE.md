# Phase 6 Learning Guide: Model Serving, Inference Validation & Responsible Deployment

In Phase 6, we turn our trained pipeline and SHAP explainer into an interactive application ([app.py](file:///Users/anirudh/Downloads/credit-risk-ml/app.py)) backed by a validated inference module ([predict.py](file:///Users/anirudh/Downloads/credit-risk-ml/src/predict.py)).

---

## 1. Preventing Train–Serving Skew via Serialized Pipelines

One of the deadliest bugs in applied ML is **train–serving skew**: rewriting feature engineering or scaling formulas slightly differently in the web app than in the training script.
- Because we wrapped `CreditFeatureEngineer` + `ColumnTransformer` + `XGBClassifier` inside a single Scikit-learn `Pipeline` (`models/best_model.joblib`), `app.py` calls the **exact same transformation code** that ran during cross-validation and locked test evaluation.
- In addition, `tests/test_inference.py` verifies row-by-row that `predict_and_explain()` reproduces `best_model.joblib.predict_proba()` to `1e-6`.

---

## 2. Input Schema & Domain Validation at Inference Time

At training time, datasets are static CSVs. At inference time, users or upstream APIs can pass missing keys, `NaN`s, negative payment amounts, or zero credit limits (which would cause division-by-zero without guards).
- `validate_applicant_payload()` enforces required keys, finite numeric types, positive `LIMIT_BAL`, valid `AGE` range, and non-negative `PAY_AMT*` before scoring—failing fast with clear, actionable error messages.

---

## 3. Decoupling Probability Estimation from Policy Thresholds

Notice how `app.py` lets a credit risk analyst switch between:
- **F1-Optimal (`0.30`):** Balanced Precision/Recall (`0.5519` / `0.5558` on test).
- **Cost-Sensitive (`0.15`):** High Recall (`0.8101`) when missed defaults are ~5× costlier than manual reviews.
- **Conservative (`0.50`):** High Precision (`0.6988`), fewer false alarms.

Separating the **calibrated risk score** (`predict_proba`) from the **business decision rule** (`prob >= threshold`) lets organizations adjust risk appetite without retraining the model!

---

## 4. Local Explainability in Interactive Decision Support

Showing only `"Probability = 72%"` leaves users guessing why. Pairing each prediction with its **Top 10 local SHAP log-odds contributions** shows *which* inputs pushed risk up (e.g., `PAY_0 = 2`, `months_delayed = 3`, `utilization_sep = 0.99`) vs. down (`LIMIT_BAL`, recent payments)—supporting transparent human-in-the-loop review.

---

## 5. Production Limitations & Governance Checklist

Even with strong benchmark validation (`ROC-AUC = 0.8000`, `Brier = 0.1294`), turning a portfolio model into a real lending system requires:
1. **Temporal & Population Validation:** Data is from Taiwan in 2005; consumer credit behavior and macroeconomics drift over time.
2. **Fairness & Regulatory Compliance:** Protected attributes (`SEX`, `AGE`, `MARRIAGE`) would need removal or disparate-impact auditing under lending laws.
3. **Monitoring & Retraining:** Tracking Population Stability Index (PSI) for feature drift and calibration drift over live cohorts.
4. **Automated UI & API Testing:** Using `streamlit.testing.v1.AppTest` alongside unit tests ensures UI changes never break inference.
