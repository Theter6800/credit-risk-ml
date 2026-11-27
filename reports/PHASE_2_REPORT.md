# Phase 2 Technical Report: Exploratory Data Analysis & Data Quality Deep Dive

**Project:** Credit Risk Prediction & Explainable AI  
**Phase:** Phase 2 — Exploratory Data Analysis (EDA) & Data Quality Deep Dive  
**Dataset:** UCI Default of Credit Card Clients (`uci_id = 350`, `30,000` records, read-only)  
**Outputs:** `reports/metrics/phase2_eda_summary.json`, `reports/figures/*.png`, `notebooks/02_exploratory_data_analysis.ipynb`

---

## 1. Executive Summary of Findings

- **Overall Default Rate:** `22.12%` (`6,636` defaults / `23,364` non-defaults).
- **Strongest Risk Predictor:** Recent repayment status (`PAY_0`) has the strongest association with default (`Pearson r = 0.3248`, `Spearman r = 0.2922`). Default risk jumps sharply from `12.81%–16.78%` for non-delinquent codes (`-2, -1, 0`) to `33.95%` at 1-month delay (`PAY_0 = 1`) and `69.14%–77.78%` at 2–7 months delay.
- **Credit Limit & Utilization Signal:** Default risk decreases monotonically as credit limit increases (`31.79%` in the bottom quartile `10k–50k NT$` vs. `13.98%` in the top quartile `240k–1M NT$`). Clients exceeding their limit in September 2005 (`BILL_AMT1 > LIMIT_BAL`, `2,115` accounts) default at `30.07%` vs. `21.52%` for within-limit accounts.
- **Severe Skewness & Multicollinearity:** Payment amounts (`PAY_AMT1`–`PAY_AMT6`) show extreme right skew (`skewness 10.64–30.45`) and `17.50%–23.91%` zero entries. Adjacent monthly bill statements (`BILL_AMT1`–`BILL_AMT6`) exhibit `Spearman r = 0.902–0.911`, creating strong multicollinearity for linear models.

---

## 2. Demographic & Categorical Risk Segmentation

### `SEX`
- `1` (Male): `11,888` clients (`39.63%`), default rate **`24.17%`**
- `2` (Female): `18,112` clients (`60.37%`), default rate **`20.78%`**

### `EDUCATION` (including Undocumented Codes)
| Code | Meaning | Count | Share | Default Rate | Phase 3 Recommendation |
| :---: | :--- | ---: | ---: | ---: | :--- |
| `1` | Graduate School | 10,585 | 35.28% | 19.23% | Keep as category `1` |
| `2` | University | 14,030 | 46.77% | 23.73% | Keep as category `2` |
| `3` | High School | 4,917 | 16.39% | 25.16% | Keep as category `3` |
| `4` | Others (documented) | 123 | 0.41% | 5.69% | Group `{0, 4, 5, 6}` into `Others (4)` |
| `0` | Undocumented | 14 | 0.05% | 0.00% | Group into `Others (4)` |
| `5` | Undocumented | 280 | 0.93% | 6.43% | Group into `Others (4)` |
| `6` | Undocumented | 51 | 0.17% | 15.69% | Group into `Others (4)` |

### `MARRIAGE` (including Undocumented Code `0`)
| Code | Meaning | Count | Share | Default Rate | Phase 3 Recommendation |
| :---: | :--- | ---: | ---: | ---: | :--- |
| `1` | Married | 13,659 | 45.53% | 23.47% | Keep as category `1` |
| `2` | Single | 15,964 | 53.21% | 20.93% | Keep as category `2` |
| `3` | Others (documented) | 323 | 1.08% | 26.01% | Group `{0, 3}` into `Others (3)` |
| `0` | Undocumented | 54 | 0.18% | 9.26% | Group into `Others (3)` |

### `AGE` Risk Profile (U-shaped Pattern)
- `(20, 25]`: `3,871` clients (`12.90%`), default rate **`26.66%`**
- `(25, 35]`: `12,938` clients (`43.13%`), default rate **`19.83%`** (lowest risk)
- `(35, 45]`: `8,522` clients (`28.41%`), default rate **`21.84%`**
- `(45, 55]`: `3,825` clients (`12.75%`), default rate **`24.94%`**
- `(55, 80]`: `844` clients (`2.81%`), default rate **`26.54%`**

---

## 3. Repayment History (`PAY_0`, `PAY_2`–`PAY_6`) Analysis

In `PAY_0` (September 2005 — most recent month):
- `-2` (2,759 rows, `9.20%`): **`13.23%`** default
- `-1` (5,686 rows, `18.95%`): **`16.78%`** default
- `0` (14,737 rows, `49.12%`): **`12.81%`** default
- `1` (3,688 rows, `12.29%`): **`33.95%`** default
- `2` (2,667 rows, `8.89%`): **`69.14%`** default
- `3`–`8` (463 rows total, `1.54%`): **`50.00%`–`77.78%`** default

**Key Modeling Implication:** Because `-2`, `-1`, and `0` are distinct non-delinquent states with low default rates (~13–17%), while `>= 1` reflects true delinquency, treating `PAY_*` solely as linear continuous numbers misses the sharp step discontinuity at `PAY_* >= 1`. In Phase 3, we should engineer delinquency summary features (e.g., max delinquency across 6 months, count of delayed months, recent vs. past delinquency trend) alongside careful encoding for linear vs. tree models.

---

## 4. Numerical Skewness, Outliers & Negative Bills

- **`BILL_AMT1`–`BILL_AMT6`:** Skewness `2.664` to `3.088`, `7.98%` to `9.08%` IQR outliers, `6.69%` to `13.40%` zero bills, and `1.97%` to `2.29%` negative bills (credit balances/overpayments). In September 2005 (`BILL_AMT1`), the `590` negative-bill accounts have an `18.47%` default rate (below average), whereas the `2,008` zero-bill accounts have a `26.59%` default rate.
- **`PAY_AMT1`–`PAY_AMT6`:** Skewness `10.641` (`PAY_AMT6`) up to `30.454` (`PAY_AMT2`, kurtosis `1,641.63`), with `17.50%` to `23.91%` zero payments. A `log1p` transform or robust scaling is well-suited for linear/distance-based models, while tree models (Random Forest, XGBoost) remain scale-invariant.

---

## 5. Correlation, `ID` Ordering & Duplicate Deep Dive

- **Top Spearman Correlations with Target `Y`:** `PAY_0` (`+0.2922`), `PAY_2` (`+0.2169`), `PAY_3` (`+0.1948`), `PAY_4` (`+0.1737`), `LIMIT_BAL` (`-0.1696`), `PAY_AMT1` (`-0.1605`).
- **Multicollinearity:** `22` feature pairs exceed `|Spearman r| >= 0.70`, dominated by `BILL_AMT` pairs (up to `0.9111` between `BILL_AMT1` and `BILL_AMT2`) and `PAY` pairs (up to `0.8222` between `PAY_4` and `PAY_5`).
- **`ID` Decile Drift Check:** Across `ID` deciles `D1`–`D10`, default rates range from `19.13%` (`D8`) to `25.77%` (`D6`) with no monotonic temporal trend, confirming `ID` should be dropped rather than used as a predictor.
- **Duplicate Profiles:** `108` rows belong to `52` unique feature-only duplicate profiles (`56` excess duplicate rows), of which `31` profiles have consistent targets and **`21` profiles have conflicting targets** (`Y=0` and `Y=1` for identical features). In Phase 3, we should group or de-duplicate carefully so identical feature profiles do not straddle train and test splits.

---

## 6. Actionable Plan for Phase 3 (Preprocessing & Feature Engineering)

1. Perform a **group-aware stratified train / validation / test split** (grouping identical `X1`–`X23` profiles together so duplicates never leak across splits, while stratifying on `Y` with fixed `random_state = 42`).
2. Drop `ID`.
3. Consolidate undocumented rare codes (`EDUCATION` `{0, 5, 6}` -> `4`; `MARRIAGE` `{0}` -> `3`) inside a reproducible Scikit-learn transformer.
4. Engineer domain-grounded features (computed per row with zero cross-row leakage):
   - Utilization ratios (`BILL_AMT1 / LIMIT_BAL`, mean/max 6-month utilization, over-limit flag)
   - Payment-to-bill coverage ratios and bill trajectory deltas
   - Delinquency counts (`months_delayed`), `max_delinquency`, `recent_delinquency_flag` (`PAY_0 >= 1`)
5. Build separate leak-free preprocessing branches (e.g., one-hot + `log1p`/scaling for Logistic Regression vs. clean numeric/ordinal encoding for tree ensembles) fitted **only on training data**.
