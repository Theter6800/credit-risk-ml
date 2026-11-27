# Phase 5 Learning Guide: Decision Thresholds, Calibration & Explainable AI (SHAP)

In Phase 5, we tune classification thresholds strictly on `val.csv`, evaluate our locked `test.csv` split once, and explain model predictions with **SHAP (SHapley Additive exPlanations)**.

---

## 1. Why Tune Decision Thresholds Instead of Using `0.50`?

Most classifiers output a probability $\hat{p} = P(Y=1 \mid \mathbf{x}) \in [0, 1]$, and libraries default to predicting class `1` when $\hat{p} \ge 0.50$.

However, `0.50` assumes **balanced classes (50/50)** and **equal error costs**. Neither holds in credit risk:
- Our base default rate is **22.12%**.
- At `0.50`, `xgboost_tuned` only flags the highest-confidence defaults, missing many true defaults (low recall).
- By sweeping thresholds `0.05`–`0.95` on **`val.csv` only** (never on `test.csv`!), we can choose operating points aligned with business goals:
  - **F1-Optimal Threshold:** Balances Precision and Recall via harmonic mean.
  - **Youden's $J$ Threshold:** Maximizes $\text{TPR} - \text{FPR} = \text{Sensitivity} + \text{Specificity} - 1$.
  - **Cost-Sensitive Threshold:** Minimizes $\text{Cost}_{\text{FN}} \cdot \text{FN} + \text{Cost}_{\text{FP}} \cdot \text{FP}$ when missing a default (False Negative) is significantly costlier than reviewing/declining a safe borrower (False Positive).

---

## 2. Calibration Curves & Risk Deciles

A model with high ROC-AUC can still output miscalibrated probabilities (e.g., saying `0.70` when actual default frequency is `0.35`).
- A **Calibration Curve (Reliability Diagram)** groups predictions into quantile bins and plots **mean predicted probability** on the $x$-axis against **observed empirical default fraction** on the $y$-axis. Points lying close to the diagonal $y = x$ indicate well-calibrated probability estimates!
- **Risk Decile Lift Table:** Sorting test clients from lowest (`D1`) to highest (`D10`) predicted risk confirms whether risk rises monotonically across deciles—vital for tiered credit policies (auto-approve, manual review, decline).

---

## 3. What Are SHAP Values?

**SHAP** (Lundberg & Lee, 2017) borrows **Shapley values** from cooperative game theory to fairly distribute a model's prediction among its input features:
- Imagine features collaborating as players in a game to produce a client's risk score.
- A feature's Shapley value $\phi_j$ is its average marginal contribution across all possible subsets of other features.
- For tree ensembles (`XGBClassifier`), **`TreeExplainer`** computes **exact** Shapley values in polynomial time without noisy approximations!

---

## 4. The Additivity Property (Log-Odds Space)

For `XGBClassifier` (`objective="binary:logistic"`), TreeSHAP operates in **log-odds (margin) space**:
$$\text{logit}(\hat{p}) = \phi_0 + \sum_{j=1}^{M} \phi_j$$
where:
- $\phi_0$ (`expected_value`) is the baseline log-odds across the background dataset.
- $\phi_j > 0$ pushes predicted default risk **up**; $\phi_j < 0$ pushes default risk **down**.
- Passing $\phi_0 + \sum \phi_j$ through the logistic sigmoid $\sigma(z) = \frac{1}{1 + e^{-z}}$ recovers the exact predicted default probability $\hat{p}$! (Our `pytest` suite verifies this identity automatically.)

---

## 5. Global vs. Local Explanations & Responsible AI Caution

- **Global Explanations (`summary_plot` beeswarm & bar chart):** Show which features drive risk across the whole population (e.g., `PAY_0`, `max_delinquency`, `LIMIT_BAL`, `utilization_mean_6m`, `PAY_AMT1`) and the direction of their effect.
- **Local Explanations (single-client waterfall/bar plot):** Answer *"Why was **this specific applicant** scored at 78% risk?"*—essential for adverse-action transparency and Phase 6 interactive decision support.
- **Fairness & Responsible AI Caution:** Demographic attributes (`SEX`, `AGE`, `MARRIAGE`) are present in this 2005 historical dataset. In real regulated lending (e.g., ECOA / RBI fair-lending frameworks), protected attributes like gender or marital status must be excluded or audited for disparate impact before deployment.
