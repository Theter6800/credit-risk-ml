"""Leak-free Scikit-learn preprocessing pipelines for linear and tree-based models.

Provides two distinct preprocessing builders:
- `build_linear_preprocessor()`: applies row-wise feature engineering, one-hot
  encoding on nominal categoricals, `log1p` / `signed_log1p` compression on
  heavily skewed monetary variables, and `StandardScaler`.
- `build_tree_preprocessor()`: applies row-wise feature engineering and one-hot
  encoding on nominal categoricals while leaving numerical/ordinal features
  unscaled for scale-invariant tree ensembles (Random Forest, XGBoost).

All transformers are picklable (no lambdas) and expose `get_feature_names_out()`
for transparent SHAP explainability in Phase 5.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import load_config, resolve_project_path
from src.features import BILL_AMT_COLS, PAY_AMT_COLS, PAY_STATUS_COLS, CreditFeatureEngineer
from src.split_data import run_split
from src.validate_data import TARGET_COLUMN

LOGGER = logging.getLogger(__name__)

NOMINAL_CATEGORICAL_COLS = ["SEX", "EDUCATION", "MARRIAGE"]

NON_NEGATIVE_SKEWED_COLS = [
    "LIMIT_BAL",
    *PAY_AMT_COLS,
    "total_pay_6m",
]

SIGNED_SKEWED_COLS = [
    *BILL_AMT_COLS,
    "total_bill_6m",
    "bill_change_sep_vs_apr",
    "utilization_sep",
    "utilization_mean_6m",
    "utilization_max_6m",
]

BOUNDED_NUMERIC_COLS = [
    "AGE",
    *PAY_STATUS_COLS,
    "over_limit_sep",
    "months_delayed",
    "max_delinquency",
    "recent_delinquency_flag",
    "delinquency_trend",
    "pay_to_bill_ratio_6m",
    "zero_pay_months",
    "negative_bill_months",
]


def signed_log1p(values: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Apply sign-preserving log1p transform: sign(x) * log(1 + |x|).

    Compresses heavy right/left tails while safely supporting zero and negative
    bill balances (overpayments). Top-level function for Joblib serializability.
    """
    arr = np.asarray(values, dtype=float)
    return np.sign(arr) * np.log1p(np.abs(arr))


def non_negative_log1p(values: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Apply log(1 + max(x, 0)) for non-negative skewed monetary amounts."""
    arr = np.maximum(np.asarray(values, dtype=float), 0.0)
    return np.log1p(arr)


def build_linear_preprocessor() -> Pipeline:
    """Build preprocessing pipeline tailored for regularized linear models."""
    non_neg_pipe = Pipeline(
        steps=[
            ("log1p", FunctionTransformer(non_negative_log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )
    signed_pipe = Pipeline(
        steps=[
            ("signed_log1p", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )
    bounded_pipe = Pipeline(steps=[("scaler", StandardScaler())])

    col_transformer = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    categories=[[1, 2], [1, 2, 3, 4], [1, 2, 3]],
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                NOMINAL_CATEGORICAL_COLS,
            ),
            ("num_pos_skewed", non_neg_pipe, NON_NEGATIVE_SKEWED_COLS),
            ("num_signed_skewed", signed_pipe, SIGNED_SKEWED_COLS),
            ("num_bounded", bounded_pipe, BOUNDED_NUMERIC_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineer", CreditFeatureEngineer()),
            ("column_transformer", col_transformer),
        ]
    )


def build_tree_preprocessor() -> Pipeline:
    """Build preprocessing pipeline tailored for tree-based models (RF, XGBoost)."""
    numeric_cols = [*NON_NEGATIVE_SKEWED_COLS, *SIGNED_SKEWED_COLS, *BOUNDED_NUMERIC_COLS]

    col_transformer = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    categories=[[1, 2], [1, 2, 3, 4], [1, 2, 3]],
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                NOMINAL_CATEGORICAL_COLS,
            ),
            ("num", "passthrough", numeric_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineer", CreditFeatureEngineer()),
            ("column_transformer", col_transformer),
        ]
    )


def load_processed_splits(
    processed_dir: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load `train.csv`, `val.csv`, and `test.csv` from `data/processed/`."""
    config = load_config()
    data_cfg = config["data"]
    base_dir = (
        resolve_project_path(processed_dir)
        if processed_dir is not None
        else resolve_project_path(data_cfg["processed_dir"])
    )
    train_df = pd.read_csv(base_dir / data_cfg["train_filename"])
    val_df = pd.read_csv(base_dir / data_cfg["val_filename"])
    test_df = pd.read_csv(base_dir / data_cfg["test_filename"])
    return train_df, val_df, test_df


def verify_preprocessing_pipelines(
    processed_dir: Path | str | None = None,
    output_json: Path | str | None = None,
) -> tuple[dict[str, Any], Path]:
    """Fit both preprocessors strictly on training data and verify val/test transforms."""
    config = load_config()
    if processed_dir is None:
        p_dir = resolve_project_path(config["data"]["processed_dir"])
    else:
        p_dir = resolve_project_path(processed_dir)

    if not (p_dir / config["data"]["train_filename"]).exists():
        _, split_summary = run_split(processed_dir=p_dir)
    else:
        # Recompute split summary check cleanly from saved files
        train_df, val_df, test_df = load_processed_splits(p_dir)
        split_summary = {
            "splits": {
                name: {
                    "rows": int(len(df)),
                    "default_count": int(df[TARGET_COLUMN].sum()),
                    "default_rate_pct": round(float(df[TARGET_COLUMN].mean()) * 100.0, 2),
                }
                for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]
            }
        }

    train_df, val_df, test_df = load_processed_splits(p_dir)
    feature_cols = [c for c in train_df.columns if c != TARGET_COLUMN]
    X_train, y_train = train_df[feature_cols], train_df[TARGET_COLUMN]
    X_val, _ = val_df[feature_cols], val_df[TARGET_COLUMN]
    X_test, _ = test_df[feature_cols], test_df[TARGET_COLUMN]

    pipeline_results: dict[str, Any] = {}
    for name, builder in [
        ("linear_preprocessor", build_linear_preprocessor),
        ("tree_preprocessor", build_tree_preprocessor),
    ]:
        pipe = builder()
        # CRITICAL LEAKAGE GUARD: fit strictly on X_train
        X_train_t = pipe.fit_transform(X_train, y_train)
        X_val_t = pipe.transform(X_val)
        X_test_t = pipe.transform(X_test)
        out_names = list(pipe.named_steps["column_transformer"].get_feature_names_out())

        pipeline_results[name] = {
            "train_transformed_shape": list(X_train_t.shape),
            "val_transformed_shape": list(X_val_t.shape),
            "test_transformed_shape": list(X_test_t.shape),
            "output_feature_count": len(out_names),
            "output_feature_names": out_names,
            "all_finite_train": bool(np.isfinite(X_train_t).all()),
            "all_finite_val": bool(np.isfinite(X_val_t).all()),
            "all_finite_test": bool(np.isfinite(X_test_t).all()),
        }

    summary = {
        "split_summary": split_summary,
        "raw_input_features_after_dropping_id": len(feature_cols),
        "pipelines": pipeline_results,
    }

    resolved_json = (
        resolve_project_path(output_json)
        if output_json is not None
        else resolve_project_path(config["reports"]["phase3_summary_json"])
    )
    resolved_json.parent.mkdir(parents=True, exist_ok=True)
    with resolved_json.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return summary, resolved_json


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for preprocessing verification."""
    parser = argparse.ArgumentParser(description="Verify Phase 3 leak-free preprocessing pipelines.")
    parser.add_argument("--processed-dir", type=str, default=None, help="Optional processed data directory.")
    parser.add_argument("--output-json", type=str, default=None, help="Optional verification JSON output path.")
    return parser.parse_args()


def main() -> None:
    """CLI entry point for Phase 3 preprocessing verification."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    summary, json_path = verify_preprocessing_pipelines(
        processed_dir=args.processed_dir,
        output_json=args.output_json,
    )
    for name, stats in summary["pipelines"].items():
        LOGGER.info(
            "Pipeline [%s]: train=%s, val=%s, test=%s | all_finite=(%s, %s, %s)",
            name,
            stats["train_transformed_shape"],
            stats["val_transformed_shape"],
            stats["test_transformed_shape"],
            stats["all_finite_train"],
            stats["all_finite_val"],
            stats["all_finite_test"],
        )
    LOGGER.info("Saved Phase 3 verification summary to %s", json_path)


if __name__ == "__main__":
    main()
