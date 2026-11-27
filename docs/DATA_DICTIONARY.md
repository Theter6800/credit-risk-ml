# Data Dictionary — UCI Default of Credit Card Clients

**Dataset Source:** [UCI ML Repository (ID: 350)](https://archive.ics.uci.edu/dataset/350/defaultofcreditcardclients)  
**Observation Window:** April 2005 – September 2005 (Taiwan credit card clients)  
**Raw File:** `data/raw/default_of_credit_card_clients_raw.csv`  
**Total Columns:** 25 (`ID`, `X1`–`X23`, `Y`)

> **Note on Raw Naming:** The official UCI `ucimlrepo` table stores raw column names as `ID`, `X1`–`X23`, and `Y`, while providing semantic aliases (`LIMIT_BAL`, `SEX`, `PAY_0`, etc.) in its variable metadata. In Phase 1, the raw CSV is preserved without renaming.

---

## 1. Identifier and Target Variables

| Raw Column | Official Semantic Name | Role | Raw Dtype | Description & Coding | Phase 1 Observed Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ID` | `ID` | Identifier | `int64` | Sequential client identifier (`1` to `30000`). | 30,000 unique values, monotonically increasing. Must be **excluded** from modeling features. |
| `Y` | `default payment next month` | Target (Binary) | `int64` | Whether the client defaulted in the next month: `0 = No`, `1 = Yes`. | `0`: 23,364 (77.88%), `1`: 6,636 (22.12%). No missing or invalid values. |

---

## 2. Credit Limit & Demographic Features (`X1`–`X5`)

| Raw Column | Official Semantic Name | Feature Type | Raw Dtype | Official UCI Description & Coding | Phase 1 Observed Values / Range |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `X1` | `LIMIT_BAL` | Numerical (Continuous) | `int64` | Amount of given credit in NT dollars (includes individual consumer credit and family/supplementary credit). | Min: `10,000`, Median: `140,000`, Max: `1,000,000`. |
| `X2` | `SEX` | Categorical (Binary) | `int64` | Gender (`1 = male`, `2 = female`). | Observed: `{1, 2}` (`1`: 11,888; `2`: 18,112). Matches documentation. |
| `X3` | `EDUCATION` | Categorical | `int64` | Education level (`1 = graduate school`, `2 = university`, `3 = high school`, `4 = others`). | Observed: `{0, 1, 2, 3, 4, 5, 6}`. **Undocumented codes:** `0` (14 rows), `5` (280 rows), `6` (51 rows) — 345 rows total. |
| `X4` | `MARRIAGE` | Categorical | `int64` | Marital status (`1 = married`, `2 = single`, `3 = others`). | Observed: `{0, 1, 2, 3}`. **Undocumented code:** `0` (54 rows). |
| `X5` | `AGE` | Numerical (Discrete/Continuous) | `int64` | Age in years. | Min: `21`, Median: `34`, Max: `79`. |

---

## 3. Historical Repayment Status (`X6`–`X11`)

Official UCI scale: `-1 = pay duly`, `1 = payment delay for 1 month`, `2 = payment delay for 2 months`, ..., `8 = payment delay for 8 months`, `9 = payment delay for 9 months and above`.

> **Important Naming & Scale Observations from Phase 1:**
> 1. `X6` is officially named `PAY_0`, followed by `X7 = PAY_2` (`PAY_1` is skipped in UCI metadata).
> 2. All six columns contain undocumented values `-2` and `0` (accounting for 17,496 to 21,493 rows per column). In standard literature using this dataset, `-2` typically reflects no consumption / inactive account and `0` reflects use of revolving credit / minimum payment made, while `9` does not appear in the data.

| Raw Column | Official Semantic Name | Feature Type | Raw Dtype | Billing Month | Observed Unique Values |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `X6` | `PAY_0` | Ordinal / Categorical | `int64` | September 2005 | `[-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]` |
| `X7` | `PAY_2` | Ordinal / Categorical | `int64` | August 2005 | `[-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]` |
| `X8` | `PAY_3` | Ordinal / Categorical | `int64` | July 2005 | `[-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]` |
| `X9` | `PAY_4` | Ordinal / Categorical | `int64` | June 2005 | `[-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]` |
| `X10` | `PAY_5` | Ordinal / Categorical | `int64` | May 2005 | `[-2, -1, 0, 2, 3, 4, 5, 6, 7, 8]` (no `1`) |
| `X11` | `PAY_6` | Ordinal / Categorical | `int64` | April 2005 | `[-2, -1, 0, 2, 3, 4, 5, 6, 7, 8]` (no `1`) |

---

## 4. Bill Statement Amounts (`X12`–`X17`)

Monetary amounts in New Taiwan (NT) dollars. Negative values occur in 590–688 records per column and represent credit balances / overpayments.

| Raw Column | Official Semantic Name | Feature Type | Raw Dtype | Billing Month | Observed Min / Max (NT$) | Negative Rows |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `X12` | `BILL_AMT1` | Numerical | `int64` | September 2005 | `-165,580` / `964,511` | 590 |
| `X13` | `BILL_AMT2` | Numerical | `int64` | August 2005 | `-69,777` / `983,931` | 669 |
| `X14` | `BILL_AMT3` | Numerical | `int64` | July 2005 | `-157,264` / `1,664,089` | 655 |
| `X15` | `BILL_AMT4` | Numerical | `int64` | June 2005 | `-170,000` / `891,586` | 675 |
| `X16` | `BILL_AMT5` | Numerical | `int64` | May 2005 | `-81,334` / `927,171` | 655 |
| `X17` | `BILL_AMT6` | Numerical | `int64` | April 2005 | `-339,603` / `961,664` | 688 |

---

## 5. Previous Payment Amounts (`X18`–`X23`)

Monetary amounts paid in the corresponding month (in NT dollars). All observed values are non-negative (`min = 0`).

| Raw Column | Official Semantic Name | Feature Type | Raw Dtype | Payment Month | Observed Min / Max (NT$) | Zero-Payment Rows |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `X18` | `PAY_AMT1` | Numerical | `int64` | September 2005 | `0` / `873,552` | 5,249 |
| `X19` | `PAY_AMT2` | Numerical | `int64` | August 2005 | `0` / `1,684,259` | 5,396 |
| `X20` | `PAY_AMT3` | Numerical | `int64` | July 2005 | `0` / `896,040` | 5,968 |
| `X21` | `PAY_AMT4` | Numerical | `int64` | June 2005 | `0` / `621,000` | 6,408 |
| `X22` | `PAY_AMT5` | Numerical | `int64` | May 2005 | `0` / `426,529` | 6,703 |
| `X23` | `PAY_AMT6` | Numerical | `int64` | April 2005 | `0` / `528,666` | 7,173 |
