"""Automated tests for Phase 3 splitting, feature engineering, and preprocessing."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.download_data import compute_sha256
from src.features import CreditFeatureEngineer, ENGINEERED_FEATURE_NAMES
from src.preprocessing import (
    build_linear_preprocessor,
    build_tree_preprocessor,
    verify_preprocessing_pipelines,
)
from src.split_data import _row_feature_hashes, create_stratified_group_splits
from src.validate_data import ID_COLUMN, TARGET_COLUMN, load_raw_dataset


def test_raw_dataset_unchanged_in_phase3() -> None:
    """Ensure raw CSV checksum has not been altered."""
    with Path("data/raw/dataset_metadata.json").open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    assert compute_sha256(Path("data/raw/default_of_credit_card_clients_raw.csv")) == metadata["raw_csv_sha256"]


def test_stratified_group_split_zero_overlap_and_stratification() -> None:
    """Verify no identical feature vector spans train/val/test and default rates match ~22.12%."""
    raw_df = load_raw_dataset()
    train_df, val_df, test_df, summary = create_stratified_group_splits(raw_df, random_state=42)

    assert len(train_df) + len(val_df) + len(test_df) == 30000
    assert ID_COLUMN not in train_df.columns
    assert summary["feature_profile_overlaps"] == {"train_val": 0, "train_test": 0, "val_test": 0}

    feature_cols = [c for c in train_df.columns if c != TARGET_COLUMN]
    h_train = set(_row_feature_hashes(train_df[feature_cols]))
    h_val = set(_row_feature_hashes(val_df[feature_cols]))
    h_test = set(_row_feature_hashes(test_df[feature_cols]))
    assert h_train.isdisjoint(h_val)
    assert h_train.isdisjoint(h_test)
    assert h_val.isdisjoint(h_test)

    for split_df in (train_df, val_df, test_df):
        rate = float(split_df[TARGET_COLUMN].mean())
        assert 0.21 <= rate <= 0.235


def test_feature_engineer_cleaning_and_edge_cases() -> None:
    """Verify undocumented codes are consolidated and engineered features handle edge cases."""
    raw_df = load_raw_dataset()
    train_df, _, _, _ = create_stratified_group_splits(raw_df, random_state=42)
    X_sample = train_df.drop(columns=[TARGET_COLUMN]).head(500).copy()

    # Force edge cases into first row (undocumented codes, zero/negative total bill, zero pay)
    X_sample.loc[0, "EDUCATION"] = 0
    X_sample.loc[1, "EDUCATION"] = 5
    X_sample.loc[2, "EDUCATION"] = 6
    X_sample.loc[0, "MARRIAGE"] = 0
    for col in [f"BILL_AMT{i}" for i in range(1, 7)]:
        X_sample.loc[0, col] = -500

    fe = CreditFeatureEngineer()
    transformed = fe.fit_transform(X_sample)

    assert set(transformed["EDUCATION"].unique()).issubset({1, 2, 3, 4})
    assert set(transformed["MARRIAGE"].unique()).issubset({1, 2, 3})
    for col in ENGINEERED_FEATURE_NAMES:
        assert col in transformed.columns
        assert np.isfinite(transformed[col]).all()
    assert transformed.loc[0, "pay_to_bill_ratio_6m"] == 1.0
    assert transformed.loc[0, "negative_bill_months"] == 6


def test_preprocessors_no_leakage_finite_and_picklable(tmp_path: Path) -> None:
    """Verify linear and tree preprocessors fit strictly on train, transform cleanly, and serialize."""
    raw_df = load_raw_dataset()
    train_df, val_df, test_df, _ = create_stratified_group_splits(raw_df, random_state=42)
    feature_cols = [c for c in train_df.columns if c != TARGET_COLUMN]

    X_train = train_df[feature_cols]
    X_val = val_df[feature_cols]
    X_test = test_df[feature_cols]

    for builder in (build_linear_preprocessor, build_tree_preprocessor):
        pipe = builder()
        Xt_train = pipe.fit_transform(X_train)
        Xt_val = pipe.transform(X_val)
        Xt_test = pipe.transform(X_test)

        assert Xt_train.shape[1] == Xt_val.shape[1] == Xt_test.shape[1]
        assert np.isfinite(Xt_train).all()
        assert np.isfinite(Xt_val).all()
        assert np.isfinite(Xt_test).all()

        out_names = pipe.named_steps["column_transformer"].get_feature_names_out()
        assert len(out_names) == Xt_train.shape[1]

        # Verify joblib round-trip serialization (required for Phase 4 & 6)
        pkl_path = tmp_path / "pipe.joblib"
        joblib.dump(pipe, pkl_path)
        loaded_pipe = joblib.load(pkl_path)
        np.testing.assert_allclose(loaded_pipe.transform(X_val.head(10)), Xt_val[:10])


def test_end_to_end_split_and_preprocessing_verification(tmp_path: Path) -> None:
    """Run full Phase 3 verification pipeline into temporary directory."""
    summary, json_path = verify_preprocessing_pipelines(
        processed_dir=tmp_path / "processed",
        output_json=tmp_path / "phase3_summary.json",
    )
    assert json_path.exists()
    assert summary["raw_input_features_after_dropping_id"] == 23
    assert summary["pipelines"]["linear_preprocessor"]["output_feature_count"] == 42
    assert summary["pipelines"]["tree_preprocessor"]["output_feature_count"] == 42
