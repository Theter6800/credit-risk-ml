"""Automated Phase 1 tests for dataset acquisition, schema, and initial validation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import load_config, resolve_project_path
from src.validate_data import (
    EXPECTED_COLUMNS,
    EXPECTED_FEATURE_COUNT,
    EXPECTED_ROWS,
    EXPECTED_TOTAL_COLUMNS,
    FEATURE_COLUMNS,
    ID_COLUMN,
    TARGET_COLUMN,
    load_raw_dataset,
    validate_raw_dataset,
)


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    """Load the raw UCI Credit Card Default dataset once per test module."""
    return load_raw_dataset()


def test_raw_dataset_file_exists_and_loads(raw_df: pd.DataFrame) -> None:
    """Verify the raw CSV exists at the configured location and loads as a non-empty DataFrame."""
    config = load_config()
    raw_csv_path = (
        resolve_project_path(config["data"]["raw_dir"]) / config["data"]["raw_csv_filename"]
    )
    assert raw_csv_path.exists(), f"Missing raw CSV at {raw_csv_path}"
    assert isinstance(raw_df, pd.DataFrame)
    assert not raw_df.empty


def test_dataset_dimensions(raw_df: pd.DataFrame) -> None:
    """Verify exact row count (30,000) and total column count (25 = ID + 23 features + Y)."""
    assert raw_df.shape == (EXPECTED_ROWS, EXPECTED_TOTAL_COLUMNS)


def test_expected_feature_count(raw_df: pd.DataFrame) -> None:
    """Verify there are exactly 23 predictor feature columns excluding ID and target."""
    predictor_cols = [col for col in raw_df.columns if col not in {ID_COLUMN, TARGET_COLUMN}]
    assert len(predictor_cols) == EXPECTED_FEATURE_COUNT
    assert predictor_cols == FEATURE_COLUMNS


def test_required_columns_present_and_ordered(raw_df: pd.DataFrame) -> None:
    """Verify all required raw columns (ID, X1..X23, Y) are present in expected order."""
    assert list(raw_df.columns) == EXPECTED_COLUMNS


def test_target_validity(raw_df: pd.DataFrame) -> None:
    """Verify the target column Y exists, has no missing values, and contains only binary {0, 1}."""
    assert TARGET_COLUMN in raw_df.columns
    assert raw_df[TARGET_COLUMN].isna().sum() == 0
    assert set(raw_df[TARGET_COLUMN].unique()) == {0, 1}


def test_no_missing_values_and_unique_id(raw_df: pd.DataFrame) -> None:
    """Verify raw dataset has zero missing values and unique client IDs."""
    assert int(raw_df.isna().sum().sum()) == 0
    assert raw_df[ID_COLUMN].is_unique
    assert raw_df[ID_COLUMN].nunique() == EXPECTED_ROWS


def test_validation_summary_passes_core_checks(raw_df: pd.DataFrame) -> None:
    """Verify `validate_raw_dataset` passes all core schema checks and captures quality flags."""
    report = validate_raw_dataset(raw_df)
    assert report["all_core_schema_checks_passed"] is True
    assert report["dimensions"]["rows"] == EXPECTED_ROWS
    assert report["dimensions"]["predictor_features"] == EXPECTED_FEATURE_COUNT
    assert report["missing_values_total"] == 0
    assert report["target_summary"]["class_distribution"]["0"]["count"] == 23364
    assert report["target_summary"]["class_distribution"]["1"]["count"] == 6636
    assert report["duplicate_summary"]["exact_full_row_duplicates"] == 0
    assert report["duplicate_summary"]["duplicates_excluding_id"] == 35
