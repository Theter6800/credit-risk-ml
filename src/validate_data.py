"""Dataset validation module for Phase 1 of the Credit Risk ML project.

Performs read-only inspection and structural/quality validation of the raw UCI
Default of Credit Card Clients dataset without modifying, cleaning, transforming,
or splitting the underlying data.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_config, resolve_project_path

LOGGER = logging.getLogger(__name__)

# Official schema definitions from UCI dataset ID=350
EXPECTED_ROWS = 30000
EXPECTED_TOTAL_COLUMNS = 25
EXPECTED_FEATURE_COUNT = 23
ID_COLUMN = "ID"
TARGET_COLUMN = "Y"
FEATURE_COLUMNS = [f"X{i}" for i in range(1, EXPECTED_FEATURE_COUNT + 1)]
EXPECTED_COLUMNS = [ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]

COLUMN_ALIASES: dict[str, str] = {
    "ID": "ID",
    "X1": "LIMIT_BAL",
    "X2": "SEX",
    "X3": "EDUCATION",
    "X4": "MARRIAGE",
    "X5": "AGE",
    "X6": "PAY_0",
    "X7": "PAY_2",
    "X8": "PAY_3",
    "X9": "PAY_4",
    "X10": "PAY_5",
    "X11": "PAY_6",
    "X12": "BILL_AMT1",
    "X13": "BILL_AMT2",
    "X14": "BILL_AMT3",
    "X15": "BILL_AMT4",
    "X16": "BILL_AMT5",
    "X17": "BILL_AMT6",
    "X18": "PAY_AMT1",
    "X19": "PAY_AMT2",
    "X20": "PAY_AMT3",
    "X21": "PAY_AMT4",
    "X22": "PAY_AMT5",
    "X23": "PAY_AMT6",
    "Y": "default_payment_next_month",
}

CATEGORICAL_AND_ORDINAL_COLUMNS = [
    "X2",
    "X3",
    "X4",
    "X6",
    "X7",
    "X8",
    "X9",
    "X10",
    "X11",
    "Y",
]

NUMERICAL_CONTINUOUS_COLUMNS = [
    "X1",
    "X5",
    "X12",
    "X13",
    "X14",
    "X15",
    "X16",
    "X17",
    "X18",
    "X19",
    "X20",
    "X21",
    "X22",
    "X23",
]

# Documented domain codes per UCI dataset description
DOCUMENTED_CODES: dict[str, set[int]] = {
    "X2": {1, 2},
    "X3": {1, 2, 3, 4},
    "X4": {1, 2, 3},
    "X6": {-1, 1, 2, 3, 4, 5, 6, 7, 8, 9},
    "X7": {-1, 1, 2, 3, 4, 5, 6, 7, 8, 9},
    "X8": {-1, 1, 2, 3, 4, 5, 6, 7, 8, 9},
    "X9": {-1, 1, 2, 3, 4, 5, 6, 7, 8, 9},
    "X10": {-1, 1, 2, 3, 4, 5, 6, 7, 8, 9},
    "X11": {-1, 1, 2, 3, 4, 5, 6, 7, 8, 9},
    "Y": {0, 1},
}


def load_raw_dataset(csv_path: Path | str | None = None) -> pd.DataFrame:
    """Load the raw CSV dataset in read-only mode.

    Args:
        csv_path: Optional path to the raw CSV file. Defaults to the configured
            `data.raw_dir / data.raw_csv_filename` path.

    Returns:
        Raw pandas DataFrame.

    Raises:
        FileNotFoundError: If the raw CSV file does not exist.
    """
    if csv_path is None:
        config = load_config()
        data_cfg = config["data"]
        resolved_path = resolve_project_path(data_cfg["raw_dir"]) / data_cfg["raw_csv_filename"]
    else:
        resolved_path = resolve_project_path(csv_path)

    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Raw dataset file not found at {resolved_path}. "
            "Run `python -m src.download_data` first."
        )

    return pd.read_csv(resolved_path)


def summarize_target_distribution(df: pd.DataFrame, target_col: str = TARGET_COLUMN) -> dict[str, Any]:
    """Compute class counts, percentages, and imbalance ratio for the binary target."""
    counts = df[target_col].value_counts(dropna=False).sort_index()
    total = int(len(df))
    distribution: dict[str, Any] = {}
    for label, count in counts.items():
        pct = round(float(count) / total * 100.0, 4) if total > 0 else 0.0
        distribution[str(label)] = {"count": int(count), "percentage": pct}

    count_0 = int(counts.get(0, 0))
    count_1 = int(counts.get(1, 0))
    imbalance_ratio = round(count_0 / count_1, 4) if count_1 > 0 else None

    return {
        "target_column": target_col,
        "target_alias": COLUMN_ALIASES.get(target_col, target_col),
        "unique_values": sorted(int(v) for v in df[target_col].dropna().unique()),
        "is_binary_0_1": set(df[target_col].dropna().unique()) == {0, 1},
        "class_distribution": distribution,
        "majority_to_minority_ratio": imbalance_ratio,
    }


def summarize_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect exact, feature+target, and feature-only duplicate records."""
    full_row_duplicates = int(df.duplicated().sum())
    non_id_cols = [col for col in df.columns if col != ID_COLUMN]
    feature_and_target_duplicates = int(df.duplicated(subset=non_id_cols).sum())
    feature_only_duplicates = int(df.duplicated(subset=FEATURE_COLUMNS).sum())

    # Check whether identical feature vectors ever have conflicting target labels
    grouped = df.groupby(FEATURE_COLUMNS, dropna=False)[TARGET_COLUMN].nunique()
    conflicting_feature_groups = int((grouped > 1).sum())

    return {
        "exact_full_row_duplicates": full_row_duplicates,
        "duplicates_excluding_id": feature_and_target_duplicates,
        "feature_only_duplicates": feature_only_duplicates,
        "conflicting_target_feature_groups": conflicting_feature_groups,
    }


def summarize_categorical_columns(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize unique values, counts, and undocumented codes for categorical/ordinal columns."""
    summary: dict[str, Any] = {}
    for col in CATEGORICAL_AND_ORDINAL_COLUMNS:
        value_counts = df[col].value_counts(dropna=False).sort_index()
        observed_values = [int(v) for v in value_counts.index.tolist()]
        documented = DOCUMENTED_CODES.get(col, set())
        undocumented = sorted(v for v in observed_values if v not in documented)
        summary[col] = {
            "alias": COLUMN_ALIASES.get(col, col),
            "unique_values": observed_values,
            "n_unique": len(observed_values),
            "value_counts": {str(int(k)): int(v) for k, v in value_counts.items()},
            "documented_values": sorted(documented),
            "undocumented_values": undocumented,
            "undocumented_record_count": int(df[col].isin(undocumented).sum()) if undocumented else 0,
        }
    return summary


def summarize_numerical_ranges(df: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive range statistics and negative-value counts for numerical features."""
    summary: dict[str, Any] = {}
    for col in NUMERICAL_CONTINUOUS_COLUMNS:
        series = df[col]
        summary[col] = {
            "alias": COLUMN_ALIASES.get(col, col),
            "min": float(series.min()),
            "q25": float(series.quantile(0.25)),
            "median": float(series.median()),
            "mean": round(float(series.mean()), 4),
            "q75": float(series.quantile(0.75)),
            "max": float(series.max()),
            "std": round(float(series.std()), 4),
            "zero_count": int((series == 0).sum()),
            "negative_count": int((series < 0).sum()),
        }
    return summary


def summarize_identifier_column(df: pd.DataFrame, id_col: str = ID_COLUMN) -> dict[str, Any]:
    """Validate identifier column uniqueness, range, and ordering."""
    id_series = df[id_col]
    return {
        "column": id_col,
        "n_unique": int(id_series.nunique(dropna=False)),
        "is_unique_per_row": bool(id_series.is_unique),
        "is_monotonic_increasing": bool(id_series.is_monotonic_increasing),
        "min": int(id_series.min()),
        "max": int(id_series.max()),
        "recommendation": (
            "Exclude ID from model features in downstream preprocessing to prevent "
            "memorization or spurious correlation with row ordering."
        ),
    }


def identify_data_quality_flags(
    df: pd.DataFrame,
    categorical_summary: dict[str, Any],
    numerical_summary: dict[str, Any],
    duplicate_summary: dict[str, Any],
) -> list[dict[str, Any]]:
    """Collect notable data quality findings without modifying the raw dataset."""
    flags: list[dict[str, Any]] = []

    for col, stats in categorical_summary.items():
        if stats["undocumented_values"]:
            flags.append(
                {
                    "column": col,
                    "alias": stats["alias"],
                    "issue": "undocumented_categorical_codes",
                    "details": (
                        f"Observed values {stats['undocumented_values']} are not defined in "
                        f"official UCI documentation ({stats['undocumented_record_count']} rows)."
                    ),
                }
            )

    for col in [f"X{i}" for i in range(12, 18)]:
        neg_count = numerical_summary[col]["negative_count"]
        if neg_count > 0:
            flags.append(
                {
                    "column": col,
                    "alias": COLUMN_ALIASES[col],
                    "issue": "negative_bill_statement_amount",
                    "details": (
                        f"{neg_count} records have negative bill statement values "
                        f"(min={numerical_summary[col]['min']}), likely representing "
                        "overpayments or credit balances."
                    ),
                }
            )

    if duplicate_summary["duplicates_excluding_id"] > 0:
        flags.append(
            {
                "column": "ALL_EXCEPT_ID",
                "alias": "Features + Target",
                "issue": "duplicate_profiles_excluding_id",
                "details": (
                    f"{duplicate_summary['duplicates_excluding_id']} duplicate rows exist when "
                    "ignoring ID (and "
                    f"{duplicate_summary['feature_only_duplicates']} feature-only duplicates, "
                    f"with {duplicate_summary['conflicting_target_feature_groups']} conflicting target groups)."
                ),
            }
        )

    if "X6" in df.columns:
        flags.append(
            {
                "column": "X6..X11",
                "alias": "PAY_0..PAY_6",
                "issue": "naming_and_scale_convention",
                "details": (
                    "UCI variable descriptions label X6 as PAY_0 followed by X7=PAY_2 (skipping PAY_1), "
                    "and repayment codes include -2 and 0 in addition to documented -1, 1..9."
                ),
            }
        )

    return flags


def validate_raw_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Run all Phase 1 structural and statistical validation checks on the raw DataFrame.

    Args:
        df: Raw DataFrame loaded directly from `data/raw/`.

    Returns:
        Nested dictionary containing complete Phase 1 validation metrics and checks.
    """
    missing_per_col = {col: int(df[col].isna().sum()) for col in df.columns}
    categorical_summary = summarize_categorical_columns(df)
    numerical_summary = summarize_numerical_ranges(df)
    duplicate_summary = summarize_duplicates(df)
    target_summary = summarize_target_distribution(df)
    id_summary = summarize_identifier_column(df)
    quality_flags = identify_data_quality_flags(
        df=df,
        categorical_summary=categorical_summary,
        numerical_summary=numerical_summary,
        duplicate_summary=duplicate_summary,
    )

    schema_checks = {
        "rows_match_expected": int(df.shape[0]) == EXPECTED_ROWS,
        "columns_match_expected": int(df.shape[1]) == EXPECTED_TOTAL_COLUMNS,
        "exact_column_names_match": list(df.columns) == EXPECTED_COLUMNS,
        "feature_count_equals_23": len([c for c in df.columns if c in FEATURE_COLUMNS]) == EXPECTED_FEATURE_COUNT,
        "no_missing_values": sum(missing_per_col.values()) == 0,
        "target_valid_binary": target_summary["is_binary_0_1"],
        "id_unique": id_summary["is_unique_per_row"],
    }

    return {
        "dimensions": {"rows": int(df.shape[0]), "columns": int(df.shape[1]), "predictor_features": EXPECTED_FEATURE_COUNT},
        "columns": [
            {
                "name": col,
                "alias": COLUMN_ALIASES.get(col, col),
                "dtype": str(df[col].dtype),
                "missing_count": missing_per_col[col],
                "missing_pct": round(missing_per_col[col] / len(df) * 100.0, 4),
            }
            for col in df.columns
        ],
        "missing_values_total": int(sum(missing_per_col.values())),
        "schema_checks": schema_checks,
        "all_core_schema_checks_passed": all(schema_checks.values()),
        "target_summary": target_summary,
        "identifier_summary": id_summary,
        "duplicate_summary": duplicate_summary,
        "categorical_summary": categorical_summary,
        "numerical_summary": numerical_summary,
        "data_quality_flags": quality_flags,
    }


def save_validation_report(report: dict[str, Any], output_path: Path | str | None = None) -> Path:
    """Persist the Phase 1 validation summary JSON report."""
    if output_path is None:
        config = load_config()
        resolved_path = resolve_project_path(config["reports"]["phase1_validation_json"])
    else:
        resolved_path = resolve_project_path(output_path)

    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    with resolved_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return resolved_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset validation."""
    parser = argparse.ArgumentParser(description="Validate raw UCI Credit Card Default dataset.")
    parser.add_argument(
        "--csv-path",
        type=str,
        default=None,
        help="Optional path to raw CSV dataset (defaults to config path).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional output path for JSON validation report (defaults to config path).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for Phase 1 dataset validation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    df = load_raw_dataset(args.csv_path)
    report = validate_raw_dataset(df)
    output_path = save_validation_report(report, args.output_json)

    LOGGER.info(
        "Validation complete | Shape: %d rows x %d cols | Core schema checks passed: %s",
        report["dimensions"]["rows"],
        report["dimensions"]["columns"],
        report["all_core_schema_checks_passed"],
    )
    LOGGER.info(
        "Target distribution: 0=%d (%.2f%%), 1=%d (%.2f%%) | Imbalance ratio: %.2f:1",
        report["target_summary"]["class_distribution"]["0"]["count"],
        report["target_summary"]["class_distribution"]["0"]["percentage"],
        report["target_summary"]["class_distribution"]["1"]["count"],
        report["target_summary"]["class_distribution"]["1"]["percentage"],
        report["target_summary"]["majority_to_minority_ratio"],
    )
    LOGGER.info(
        "Missing values: %d | Full-row duplicates: %d | Duplicates excluding ID: %d",
        report["missing_values_total"],
        report["duplicate_summary"]["exact_full_row_duplicates"],
        report["duplicate_summary"]["duplicates_excluding_id"],
    )
    LOGGER.info("Saved validation JSON report to %s", output_path)


if __name__ == "__main__":
    main()
