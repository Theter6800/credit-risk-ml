# Phase 1 Technical Validation Report

**Project:** Credit Risk Prediction & Explainable AI  
**Phase:** Phase 1 — Environment Setup, Dataset Acquisition & Initial Validation  
**Dataset:** UCI Default of Credit Card Clients (`uci_id = 350`)  
**Validation Source:** `reports/metrics/phase1_validation_summary.json`

---

## 1. Dataset Acquisition & Integrity

- **Method:** `ucimlrepo.fetch_ucirepo(id=350)` via `src/download_data.py`.
- **Saved Artifacts (Untouched Raw Data):**
  - `data/raw/default_of_credit_card_clients_raw.csv` (`30,000` rows × `25` columns)
  - `data/raw/uci_variables.csv` (official variable role and description table)
  - `data/raw/dataset_metadata.json` (UCI metadata + SHA-256 checksum `70b04919874ce71492cd9e08e7bad15389a104e79bebf7811bf338ee89947b20`)
- No cleaning, renaming, transformation, splitting, balancing, or training was performed in Phase 1.

---

## 2. Structural & Schema Validation

| Check | Expected | Observed | Status |
| :--- | :--- | :--- | :--- |
| Row Count | 30,000 | 30,000 | Pass |
| Total Columns | 25 | 25 (`ID`, `X1`–`X23`, `Y`) | Pass |
| Predictor Features | 23 | 23 (`X1`–`X23`) | Pass |
| Data Types | Numeric integers | All 25 columns are `int64` | Pass |
| Missing Values | 0 | 0 across all 25 columns | Pass |
| Target Values (`Y`) | Binary `{0, 1}` | `{0, 1}` | Pass |
| Identifier (`ID`) Uniqueness | 30,000 unique IDs | 30,000 unique (`1` to `30,000`, monotonic) | Pass |

---

## 3. Target Variable & Class Distribution

- **Target Column:** `Y` (`default payment next month`)
- **Class `0` (No Default):** `23,364` records (`77.88%`)
- **Class `1` (Default):** `6,636` records (`22.12%`)
- **Majority-to-Minority Ratio:** `3.5208 : 1`

This confirms a moderate class imbalance (~22.1% positive default rate). Accuracy alone will be misleading in later phases (a naive all-zero classifier achieves 77.88% accuracy while catching 0% of defaults), so Phase 4/5 evaluation will prioritize ROC-AUC, PR-AUC, calibration (Brier score), and recall/precision trade-offs.

---

## 4. Duplicate & Identifier Findings

- **Potential Identifier (`ID`):** Strictly unique (`1`–`30,000`), monotonically increasing. It carries no generalizable predictive signal and must be dropped prior to model training.
- **Exact Full-Row Duplicates (including `ID`):** `0`
- **Duplicates Excluding `ID` (identical `X1`–`X23` and `Y`):** `35` duplicate rows.
- **Feature-Only Duplicates (identical `X1`–`X23`, ignoring `ID` and `Y`):** `56` duplicate rows, containing **`21` groups with conflicting target labels** (identical observable feature vectors where one client defaulted and another did not).

**Implication:** Even before modeling, conflicting targets on identical feature vectors demonstrate irreducible label noise/Bayes error (unobserved external factors such as income stability or sudden shocks). Furthermore, duplicate feature vectors must be handled carefully during train/test splitting in Phase 3 to avoid near-duplicate leakage across splits.

---

## 5. Categorical Codes & Numerical Range Findings

### Categorical / Ordinal Discrepancies vs. Official UCI Documentation
1. **`X3` (`EDUCATION`):** Documented codes are `{1, 2, 3, 4}`. Observed codes are `{0, 1, 2, 3, 4, 5, 6}`:
   - `0`: 14 rows, `5`: 280 rows, `6`: 51 rows (345 rows total with undocumented codes).
2. **`X4` (`MARRIAGE`):** Documented codes are `{1, 2, 3}`. Observed codes are `{0, 1, 2, 3}`:
   - `0`: 54 rows (undocumented code).
3. **`X6`–`X11` (`PAY_0`, `PAY_2`–`PAY_6`):** Documented scale is `{-1, 1, 2, ..., 9}`. Observed values include **`-2`** and **`0`** in every month (`17,496` to `21,493` rows per column), while `9` never appears and `1` never appears in `X10` (`PAY_5`) or `X11` (`PAY_6`). Note also that `PAY_1` is absent in the official variable naming (`PAY_0` jumps to `PAY_2`).

### Numerical Range Observations
- **`X1` (`LIMIT_BAL`):** `10,000` to `1,000,000` NT$ (median `140,000`, mean `167,484.32`).
- **`X5` (`AGE`):** `21` to `79` years (median `34`, mean `35.49`).
- **`X12`–`X17` (`BILL_AMT1`–`BILL_AMT6`):** Wide ranges with negative values in 590–688 records per month (e.g., `BILL_AMT6` min `-339,603`, `BILL_AMT3` max `1,664,089`), reflecting credit balances/overpayments and strong right skew.
- **`X18`–`X23` (`PAY_AMT1`–`PAY_AMT6`):** Non-negative (`min = 0`), heavily zero-inflated (`5,249` to `7,173` zeros per month) and strongly right-skewed (`PAY_AMT2` max `1,684,259`).

---

## 6. Readiness for Phase 2

All Phase 1 scripts, validation checks, notebook inspection, and `pytest` assertions passed. No blockers remain; the dataset is verified and ready for **Phase 2: Exploratory Data Analysis (EDA) & Data Quality Deep Dive**.
