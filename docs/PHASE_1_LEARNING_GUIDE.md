# Phase 1 Learning Guide: Foundations of Tabular Machine Learning & Data Validation

Welcome to Phase 1! Because you are coming from an M.Tech engineering and computational modeling background, you can think of supervised machine learning much like **system identification or surrogate modeling**: given a set of observed system inputs and measured outcomes from past experiments, we want to approximate an unknown mapping $y \approx f(\mathbf{x})$ that generalizes accurately to unseen inputs.

Below are the 10 foundational concepts behind everything we built and observed in Phase 1.

---

## 1. What Is a Feature?

A **feature** (also called an *input variable*, *predictor*, or *covariate*) is an individual measurable property of each observation, analogous to an input parameter in a physical simulation.

- In our credit risk dataset, each row is one credit card client, and there are **23 predictor features** (`X1` through `X23`), such as credit limit (`LIMIT_BAL`), age (`AGE`), historical repayment statuses (`PAY_0`–`PAY_6`), bill amounts (`BILL_AMT1`–`BILL_AMT6`), and previous payment amounts (`PAY_AMT1`–`PAY_AMT6`).
- Note that `ID` is **not** a feature—it is just a row index (`1` to `30000`).

---

## 2. What Is a Target Variable?

The **target variable** (also called the *label*, *response*, or *dependent variable*) is the quantity we want the model to predict.

- In our dataset, the target is `Y` (`default payment next month`), where `1` means the client defaulted next month and `0` means they did not.
- During training, the model sees both features $\mathbf{X}$ and targets $y$. During real inference (prediction), the model only receives features $\mathbf{X}$ and outputs an estimated probability $\hat{p}(Y=1 \mid \mathbf{X})$.

---

## 3. Supervised Learning

**Supervised learning** is a branch of machine learning where we learn a predictive function from **labeled examples**—pairs of inputs and known ground-truth outputs $\{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$.

- By contrast, *unsupervised learning* (such as clustering or PCA) works with unlabeled data $\{\mathbf{x}_i\}$ to discover structure without a target variable.
- Credit default prediction is a classic supervised learning problem because historical bank records tell us which clients actually defaulted in the following month.

---

## 4. Binary Classification

When the target variable $y$ takes one of two discrete outcomes ($y \in \{0, 1\}$), the supervised learning problem is called **binary classification**.

- Unlike *regression* (predicting a continuous quantity like temperature or dollar loss), binary classification predicts **class membership** or, even more usefully in risk modeling, the **probability** of belonging to the positive class: $P(Y = 1 \mid \mathbf{X})$.
- In credit risk, predicted probabilities are crucial: a predicted default probability of `0.85` carries very different financial risk than `0.52`, even though both exceed a `0.50` decision cutoff.

---

## 5. Numerical and Categorical Variables

Even though every column in our raw CSV is stored as `int64`, **storage type is not the same as semantic variable type**:

- **Numerical variables** represent quantitative measurements where arithmetic differences and ordering are meaningful:
  - *Continuous/monetary:* `LIMIT_BAL` (`X1`), `BILL_AMT1`–`BILL_AMT6` (`X12`–`X17`), `PAY_AMT1`–`PAY_AMT6` (`X18`–`X23`).
  - *Discrete numerical:* `AGE` (`X5`).
- **Categorical variables** represent discrete group labels where arithmetic averages do not make sense:
  - *Nominal (unordered):* `SEX` (`1=male, 2=female`), `MARRIAGE` (`1=married, 2=single, 3=others, 0=undocumented`). Computing `mean(MARRIAGE) = 1.55` is meaningless! If fed raw integers to a linear model, the model would falsely assume `others (3) > single (2) > married (1)`.
  - *Ordinal (ordered categories):* `EDUCATION` and `PAY_0`–`PAY_6` (where `1, 2, ..., 8` months delay represents increasing delinquency severity, though `-2`, `-1`, and `0` represent distinct non-delinquent billing states).

---

## 6. Class Imbalance

**Class imbalance** occurs when one class appears far more frequently than the other in the training data.

- In our Phase 1 validation, `23,364` clients (`77.88%`) did not default (`Y=0`) and `6,636` clients (`22.12%`) defaulted (`Y=1`), a **3.52:1** ratio.
- **Why this matters:**
  1. **Accuracy trap:** A trivial model that always predicts `0` achieves `77.88%` accuracy while missing 100% of defaults!
  2. **Evaluation metrics:** We must evaluate models with imbalance-aware metrics such as **ROC-AUC**, **Precision-Recall AUC (PR-AUC)**, **F1-score**, **Recall/Precision**, and **Brier score** (calibration).
  3. **Modeling strategy:** Techniques like stratified splitting, class weighting (`class_weight='balanced'`), and decision-threshold tuning help handle imbalance without distorting real-world default probabilities.

---

## 7. Missing Values

**Missing values** occur when no observation is recorded for a feature in a given row (`NaN`, `null`, blank cells, or sentinel codes like `-999`).

- In our raw dataset, explicit missingness (`NaN`) is **0 across all 25 columns**.
- **Critical insight from Phase 1:** Absence of `NaN` does *not* guarantee clean data! *Implicit* or *disguised* missing values often appear as undocumented codes—such as `EDUCATION` values `0, 5, 6` (345 rows) and `MARRIAGE` value `0` (54 rows). Always inspect unique categorical values alongside null counts.

---

## 8. Duplicate Records

**Duplicate records** occur when multiple rows share identical values. It helps to distinguish three levels (as our `src/validate_data.py` script did):

1. **Exact full-row duplicates (including `ID`):** `0` in our dataset.
2. **Feature + target duplicates excluding `ID`:** `35` rows have identical values across all 23 features and `Y`, differing only in `ID`.
3. **Feature-only duplicates (ignoring `ID` and `Y`):** `56` rows share identical feature vectors, and **`21` groups have conflicting target labels** (`Y=0` for one client and `Y=1` for another with identical features).

- **Why this matters:**
  - Conflicting targets on identical features show inherent unpredictability (two clients with identical credit profiles may behave differently due to unmeasured life events).
  - If duplicate feature profiles appear in both the training set and the test set, the test score becomes artificially optimistic.

---

## 9. Data Leakage

**Data leakage** happens when information from outside the training set (especially from the test set or from the future relative to prediction time) accidentally influences feature engineering, preprocessing, or model training.

Common examples to guard against in upcoming phases:
- **Preprocessing leakage:** Fitting a `StandardScaler`, imputer, or SMOTE oversampler on the *entire* dataset before splitting into train and test sets. Statistics like mean and standard deviation from the test set leak into training. (Rule: always split first, fit transformers on training folds only!)
- **Identifier leakage:** Including `ID` as a feature if `ID` correlates with collection time or target order.
- **Duplicate leakage:** Allowing identical records to exist in both train and test splits.

---

## 10. Why Reproducibility Matters

In scientific computing and engineering, an experiment that cannot be reproduced cannot be trusted. In ML, reproducibility ensures that another engineer (or you, six months later during a placement interview) gets the **exact same data, splits, metrics, and model behavior**:

- **Pinned dependencies (`requirements.txt`):** Library updates in NumPy, Scikit-learn, or XGBoost can subtly change numerical outputs or default hyperparameters.
- **Data provenance & checksums (`dataset_metadata.json`):** Recording the exact UCI ID (`350`), download timestamp, and SHA-256 hash guarantees the raw dataset has not silently changed or been overwritten.
- **Fixed random seeds (`random_state = 42` in `configs/config.yaml`):** Ensures stochastic operations (train/test splits, random forests, XGBoost subsampling, cross-validation folds) produce deterministic results.
- **Automated tests (`pytest`):** Verify data invariants and pipeline assumptions automatically whenever code changes.
