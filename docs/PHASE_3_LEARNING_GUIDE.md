# Phase 3 Learning Guide: Leak-Free Splitting, Preprocessing & Feature Engineering

In Phase 3, we move from observing raw data to preparing clean, structured numerical matrices for machine learning models—while enforcing strict safeguards against **data leakage**.

---

## 1. Why Three Splits: Train, Validation, and Test?

- **Training Set (~70%):** Used to fit model parameters (e.g., Logistic Regression weights, tree splits) and preprocessing statistics (e.g., scaling means and standard deviations).
- **Validation Set (~15%):** Used for comparing different model families, tuning hyperparameters, and selecting probability decision thresholds.
- **Test Set (~15%):** Locked away until all modeling decisions are finalized. Evaluated **once** (in Phase 5) to give an honest estimate of unseen real-world performance.

*(Using the test set repeatedly to pick hyperparameters causes "test set overfitting" — your reported test score becomes optimistically biased.)*

---

## 2. Stratified Group Splitting (Preventing Duplicate Leakage)

In a standard **stratified split**, we preserve the same class ratio (~22.12% defaults) across train, validation, and test sets.

However, Phase 1 and Phase 2 revealed **108 rows** sharing **52 duplicate feature profiles** (`X1`–`X23` identical). If one copy of a client profile lands in `train` and another copy lands in `test`, a model can effectively memorize that profile and score artificially high on `test`.

By hashing each row's 23 features into a group ID and splitting with `StratifiedGroupKFold`, we guarantee:
1. **Zero feature-profile overlap** between `train`, `val`, and `test`.
2. **Stratified target proportions** preserved across all three splits.

---

## 3. `fit` vs. `transform` — The Golden Rule Against Leakage

Think of preprocessing transformers like `StandardScaler`:
- `fit(X_train)` computes the **mean $\mu_{\text{train}}$** and **standard deviation $\sigma_{\text{train}}$** *only on the training data*.
- `transform(X_val)` and `transform(X_test)` standardize validation/test records using **those frozen training statistics** $(\mu_{\text{train}}, \sigma_{\text{train}})$.
- **Never** call `fit()` or `fit_transform()` on validation/test data or on the full dataset before splitting! Doing so leaks distribution information from the future/test set into training.

Wrapping preprocessing inside a Scikit-learn `Pipeline` also ensures that during $k$-fold cross-validation (Phase 4), each fold fits its own scaler strictly on its $k-1$ training folds.

---

## 4. Why Different Models Need Different Preprocessing

We built two separate preprocessing pipelines (`build_linear_preprocessor` and `build_tree_preprocessor`) because linear models and decision trees see geometry differently:

### Linear Models (Logistic Regression)
1. **One-Hot Encoding (`SEX`, `EDUCATION`, `MARRIAGE`):** Converts unordered categories into binary indicator columns (`0/1`) so the model does not falsely treat `MARRIAGE = 3` as three times `MARRIAGE = 1`.
2. **Skewness Compression (`log1p` and `signed_log1p`):**
   - Non-negative monetary features (`LIMIT_BAL`, `PAY_AMT1`–`PAY_AMT6`) use $\ln(1 + x)$.
   - Signed monetary features (`BILL_AMT1`–`BILL_AMT6`, which can be negative due to overpayments) use $\text{sign}(x) \cdot \ln(1 + |x|)$.
3. **Standardization (`StandardScaler`):** Centers each feature to zero mean and unit variance so L2 regularization penalizes all features fairly regardless of whether they are measured in years (`AGE`) or NT dollars (`LIMIT_BAL`).

### Tree Models (Random Forest, XGBoost)
- Decision trees make axis-aligned threshold splits ($x_j \le t$). Any monotonic scaling (`StandardScaler`, `log1p`) leaves split ordering unchanged, so scaling is unnecessary and keeping original monetary units makes SHAP explanations directly readable in NT dollars!
- We still one-hot encode nominal categoricals (`SEX`, `EDUCATION`, `MARRIAGE`) cleanly after consolidating undocumented codes (`EDUCATION`: `{0, 5, 6} -> 4`; `MARRIAGE`: `{0} -> 3`).

---

## 5. Domain-Driven Feature Engineering (Row-Wise & Inference-Safe)

Good tabular features encode domain mechanics that raw columns leave implicit:
- **Credit Utilization (`utilization_sep`, `utilization_mean_6m`, `utilization_max_6m`, `over_limit_sep`):** Borrowing \$50,000 against a \$50,000 limit (100% utilization) carries far higher risk than borrowing \$50,000 against a \$500,000 limit (10% utilization).
- **Delinquency Indicators (`months_delayed`, `max_delinquency`, `recent_delinquency_flag`, `delinquency_trend`):** Explicitly separate non-delinquent billing states (`-2, -1, 0`) from true delays (`>= 1`), helping linear models capture the sharp step-change in default risk discovered in Phase 2.
- **Payment Coverage (`pay_to_bill_ratio_6m`, `zero_pay_months`, `bill_change_sep_vs_apr`):** Capture whether a client is paying down debt or accumulating balances over time.

Because every engineered feature in `CreditFeatureEngineer` uses **only that client's own row** (no dataset-wide averages), it works identically in batch training and single-client Streamlit inference!
