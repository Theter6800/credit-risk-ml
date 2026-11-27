"""Domain-grounded, stateless feature engineering transformer for credit risk data.

All transformations operate purely row-by-row on individual client records so that
identical logic can be embedded inside Scikit-learn Pipelines without cross-row
data leakage during cross-validation or single-record Streamlit inference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PAY_STATUS_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_AMT_COLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS = [f"PAY_AMT{i}" for i in range(1, 7)]

ENGINEERED_FEATURE_NAMES = [
    "utilization_sep",
    "utilization_mean_6m",
    "utilization_max_6m",
    "over_limit_sep",
    "months_delayed",
    "max_delinquency",
    "recent_delinquency_flag",
    "delinquency_trend",
    "total_bill_6m",
    "total_pay_6m",
    "bill_change_sep_vs_apr",
    "pay_to_bill_ratio_6m",
    "zero_pay_months",
    "negative_bill_months",
]


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Clean undocumented categorical codes and engineer row-wise credit risk features.

    Operations performed:
    1. Consolidate undocumented rare codes:
       - `EDUCATION` `{0, 5, 6}` -> `4` (Others)
       - `MARRIAGE` `{0}` -> `3` (Others)
    2. Compute 14 domain features capturing credit utilization, delinquency severity/trend,
       bill accumulation, and payment coverage ratio.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray | None = None) -> CreditFeatureEngineer:
        """Stateless fit step recording input columns for `get_feature_names_out`."""
        self.input_columns_ = list(X.columns)
        self.feature_names_out_ = [*self.input_columns_, *ENGINEERED_FEATURE_NAMES]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply deterministic row-wise cleaning and feature engineering."""
        df = X.copy()

        # 1. Consolidate undocumented categorical codes (identified in Phase 1/2)
        df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4}).astype(int)
        df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3}).astype(int)

        # Safe denominator for credit limit
        safe_limit = np.maximum(df["LIMIT_BAL"].astype(float), 1.0)
        bill_matrix = df[BILL_AMT_COLS].astype(float)
        pay_amt_matrix = df[PAY_AMT_COLS].astype(float)
        pay_status_matrix = df[PAY_STATUS_COLS].astype(float)

        # 2. Credit utilization features
        util_matrix = bill_matrix.div(safe_limit, axis=0)
        df["utilization_sep"] = util_matrix["BILL_AMT1"]
        df["utilization_mean_6m"] = util_matrix.mean(axis=1)
        df["utilization_max_6m"] = util_matrix.max(axis=1)
        df["over_limit_sep"] = (bill_matrix["BILL_AMT1"] > safe_limit).astype(int)

        # 3. Delinquency severity & trajectory features
        # Codes -2, -1, 0 are non-delinquent; >= 1 indicates months delayed
        df["months_delayed"] = (pay_status_matrix >= 1).sum(axis=1).astype(int)
        df["max_delinquency"] = np.maximum(0.0, pay_status_matrix.max(axis=1))
        df["recent_delinquency_flag"] = (df["PAY_0"] >= 1).astype(int)
        df["delinquency_trend"] = df["PAY_0"].astype(float) - df["PAY_6"].astype(float)

        # 4. Bill & payment aggregate/coverage features
        total_bill = bill_matrix.sum(axis=1)
        total_pay = pay_amt_matrix.sum(axis=1)
        df["total_bill_6m"] = total_bill
        df["total_pay_6m"] = total_pay
        df["bill_change_sep_vs_apr"] = bill_matrix["BILL_AMT1"] - bill_matrix["BILL_AMT6"]

        # When 6-month total bill <= 0 (no net positive balance), treat coverage as 1.0
        df["pay_to_bill_ratio_6m"] = np.where(
            total_bill > 0.0,
            np.clip(total_pay / np.maximum(total_bill, 1.0), 0.0, 5.0),
            1.0,
        )
        df["zero_pay_months"] = (pay_amt_matrix == 0.0).sum(axis=1).astype(int)
        df["negative_bill_months"] = (bill_matrix < 0.0).sum(axis=1).astype(int)

        return df

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        """Return output feature names for Scikit-learn Pipeline compatibility."""
        if hasattr(self, "feature_names_out_"):
            return np.asarray(self.feature_names_out_)
        base = list(input_features) if input_features is not None else []
        return np.asarray([*base, *ENGINEERED_FEATURE_NAMES])
