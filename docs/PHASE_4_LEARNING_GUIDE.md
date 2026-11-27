# Phase 4 Learning Guide: Model Training, Cross-Validation, Calibration & Evaluation Metrics

In Phase 4, we train multiple model families strictly on `train.csv` (`21,002` clients) and compare them on `val.csv` (`4,496` clients), keeping `test.csv` locked for Phase 5.

---

## 1. Why Compare Multiple Model Families?

In tabular machine learning, no single algorithm wins universally. Comparing progressively expressive model families builds scientific confidence:
1. **Logistic Regression (Baseline):** A linear model of log-odds $\log \frac{p}{1-p} = w_0 + \mathbf{w}^T \mathbf{x}$. Fast, interpretable, and tests how much signal is captured linearly after domain feature engineering.
2. **Class-Weighted Logistic Regression (`class_weight="balanced"`):** Upweights minority defaults (`Y=1`) during training loss optimization so the model pays more attention to catching defaults.
3. **Random Forest (`RandomForestClassifier`):** An ensemble of 300 decorrelated decision trees trained via **bagging** (bootstrap samples + random feature subsets). Captures nonlinear interactions (`PAY_0` jumps, `LIMIT_BAL × utilization`) without manual feature crosses.
4. **Tuned XGBoost (`XGBClassifier`):** Gradient-boosted trees trained **sequentially**, where each new tree corrects the residual log-odds errors of earlier trees, regularized with tree depth limits, shrinkage (`learning_rate`), L2 leaf regularization (`reg_lambda`), and row/column subsampling.
5. **Calibrated XGBoost (`CalibratedClassifierCV` with Isotonic Regression):** Post-processes XGBoost's raw probability scores on out-of-fold validation predictions so predicted probabilities reflect true empirical default frequencies.

---

## 2. L2 Regularization & Hyperparameters

- In Logistic Regression, **L2 regularization** adds $\frac{1}{2C} \|\mathbf{w}\|_2^2$ to the loss, shrinking noisy weights on correlated features (like `BILL_AMT1`–`BILL_AMT6`) so coefficients stay stable.
- In XGBoost, key hyperparameters control the bias-variance trade-off:
  - `max_depth`: Controls interaction order (3–5 keeps trees generalizable on tabular credit data).
  - `learning_rate` & `n_estimators`: Smaller learning rates take gentler boosting steps across more trees.
  - `min_child_weight` & `reg_lambda`: Prevent leaves from memorizing small noisy pockets of clients.
  - `subsample` & `colsample_bytree`: Introduce stochasticity to reduce overfitting.

---

## 3. Why `class_weight="balanced"` Distorts Probabilities

A common mistake in imbalanced classification (`22.12%` defaults) is assuming `class_weight="balanced"` makes a model "better" overall:
- Upweighting positives shifts the model's intercept upward, pushing predicted probabilities higher (often near `0.50` instead of `0.22`).
- At a naive `0.50` decision cutoff, **recall increases** (catching more defaults), **precision drops** (more false alarms), and **Brier score / log-loss worsen** because probabilities are no longer calibrated to real-world default rates!
- **Better practice for risk modeling:** Keep probabilities well-calibrated (using unweighted or `CalibratedClassifierCV` models) and choose the business decision threshold separately in Phase 5!

---

## 4. Stratified Cross-Validation Inside a `Pipeline`

In 5-fold **Stratified Cross-Validation**, `train.csv` is split into 5 folds (each preserving ~22.13% defaults).
- Each iteration fits the **entire `Pipeline`** (`CreditFeatureEngineer` → `ColumnTransformer`/`StandardScaler` → `Model`) on 4 folds and evaluates on the held-out 5th fold.
- Why does this matter? Because `StandardScaler` is refit inside every fold—so validation fold statistics never leak into training!

---

## 5. Imbalance-Aware Metrics Explained

1. **ROC-AUC:** Probability that a randomly chosen defaulter receives a higher predicted risk score than a randomly chosen non-defaulter (`0.50` = random guess, `1.0` = perfect ranking). Threshold-independent.
2. **PR-AUC (Average Precision):** Area under the Precision-Recall curve. More sensitive than ROC-AUC to false positives when the positive class (`22.1%`) is the minority.
3. **Brier Score:** $\frac{1}{N} \sum_{i=1}^N (\hat{p}_i - y_i)^2$. Measures **probability calibration** (lower is better; predicting a constant `0.221` gives `0.221 * (1 - 0.221) ≈ 0.172`).
4. **Log Loss (Binary Cross-Entropy):** Heavily penalizes confident wrong probability predictions; minimized when predicted probabilities match true conditional probabilities.
