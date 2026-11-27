# Phase 2 Learning Guide: Exploratory Data Analysis (EDA) for Credit Risk

In Phase 1, we verified that our dataset has the right shape (`30,000 × 25`) and zero `NaN`s. In **Phase 2**, we ask: *what patterns, risks, distortions, and traps live inside those numbers?* Think of EDA as **exploratory diagnostics on physical experimental data** before fitting a constitutive model.

---

## 1. Conditional Default Rates & Risk Segmentation

Looking at a feature's distribution alone is not enough; in binary classification we want to know how the **conditional probability** $P(Y = 1 \mid X = x)$ changes across groups.

- Example from our data:
  - Overall default rate: **22.12%**.
  - When `PAY_0 = 0` (revolving / minimum payment): **12.81%** default.
  - When `PAY_0 = 2` (2 months delayed): **69.14%** default.
  - Bottom `LIMIT_BAL` quartile (`10k–50k`): **31.79%** vs. top quartile (`240k–1M`): **13.98%**.
- Checking group sample sizes (`n`) alongside percentages is equally important: `EDUCATION = 0` has `0.0%` default only because `n = 14` rows! Small groups have high sampling variance, which justifies merging rare undocumented codes into `Others`.

---

## 2. Skewness, Kurtosis & Outliers

- **Skewness** measures asymmetry. A symmetric Gaussian has skewness `0`. Monetary data like `PAY_AMT2` has skewness **`30.454`** because most payments are small (`median = 2,009 NT$`) while a few clients pay off huge balances (`max = 1,684,259 NT$`).
- **Why it matters by model family:**
  - **Linear models (Logistic Regression):** Extreme right skew means a handful of large payments exert huge leverage on dot products $\mathbf{w}^T \mathbf{x}$. Applying `log1p(x) = ln(1 + x)` (for non-negative amounts) compresses extreme tails into well-behaved scales.
  - **Tree models (Random Forest, XGBoost):** Decision trees split on rank thresholds (`x <= t`), so monotone transformations like `log1p` do not change tree splits—trees are naturally robust to heavy tails!
- **Never blindly delete outliers in credit risk:** High `BILL_AMT` or `PAY_AMT` values are real affluent/high-spend customers, not sensor errors.

---

## 3. Pearson vs. Spearman Correlation

- **Pearson correlation ($r$)** measures **linear** association between two variables and is sensitive to extreme outliers.
- **Spearman rank correlation ($\rho$)** converts values to ranks first and measures **monotonic** association—whether one variable tends to increase/decrease when the other increases, even nonlinearly.
- Look at `PAY_AMT1` in our Phase 2 results:
  - Pearson with `Y`: `-0.0729` (weak-looking because extreme `PAY_AMT1` outliers distort linear correlation).
  - Spearman with `Y`: **`-0.1605`** (more than 2× stronger signal once rank-ordered!).

---

## 4. Multicollinearity

**Multicollinearity** occurs when two or more predictor features are strongly correlated with each other (for example, `BILL_AMT1` and `BILL_AMT2` have `Spearman r = 0.9111`).

- **Impact on prediction vs. interpretation:**
  - Predictive accuracy often remains fine if regularized (e.g., L2 / Ridge penalty in Logistic Regression).
  - **Coefficient stability and feature attribution suffer:** If two features carry 90% overlapping information, a linear model can assign `+2.0` to `BILL_AMT1` and `-1.9` to `BILL_AMT2`, making raw weights hard to interpret. Similarly, SHAP attributions split credit across correlated months.
- **Engineering fix:** Summarize redundant monthly series into meaningful ratios and trends (e.g., average utilization, net bill change, payment-to-bill ratio).

---

## 5. Non-Monotonic & Discontinuous Numerical Codes

A classic tabular-ML mistake is assuming integer codes behave linearly:
- In `PAY_0`, the raw integers are `-2, -1, 0, 1, 2, ..., 8`.
- Yet default risk is **lowest at `0` (`12.81%`)**, slightly higher at `-1` (`16.78%`) and `-2` (`13.23%`), and jumps sharply at **`1` (`33.95%`)** and **`2` (`69.14%`)**.
- If you feed raw `PAY_0` to Logistic Regression as a single continuous scalar, the model forces a single straight line across both non-delinquent states (`-2, -1, 0`) and delinquent states (`1..8`). Engineering explicit delinquency indicators or one-hot encoding fixes this cleanly.

---

## 6. How EDA Informs Phase 3 Without Causing Data Leakage

A subtle question: *doesn't looking at the dataset during EDA leak information?*
- **Safe (structural & domain EDA):** Discovering that `EDUCATION` has undocumented codes `{0, 5, 6}`, that `BILL_AMT` is right-skewed, or that `BILL_AMT / LIMIT_BAL` represents credit utilization uses domain knowledge and schema structure—these rules apply identically to every sample without computing sample-dependent statistics from the test set.
- **Unsafe (leakage if done before splitting):** Computing dataset-wide `mean`, `std`, quantile boundaries, target encodings, or selecting features using test-set p-values! Any **fitted** transformation (scaling, imputation medians, quantile bin edges, target encoding) must be fit **strictly inside the training fold** after splitting in Phase 3.
