"""Leak-free, group-aware stratified train/validation/test splitting module.

Loads the untouched raw dataset, maps raw `X1..X23` column names to official
semantic names, drops the `ID` column, groups identical feature profiles together
so duplicate records never straddle splits, and writes `train.csv`, `val.csv`,
and `test.csv` into `data/processed/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import load_config, resolve_project_path
from src.validate_data import COLUMN_ALIASES, ID_COLUMN, TARGET_COLUMN, load_raw_dataset

LOGGER = logging.getLogger(__name__)


def _row_feature_hashes(features_df: pd.DataFrame) -> np.ndarray:
    """Compute deterministic hashes for each row's feature vector to group duplicates."""
    hashes = []
    for row in features_df.itertuples(index=False, name=None):
        payload = "|".join(str(v) for v in row).encode("utf-8")
        hashes.append(hashlib.md5(payload).hexdigest())
    return np.asarray(hashes)


def create_stratified_group_splits(
    raw_df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split raw dataset into train/val/test without duplicate leakage across splits.

    Groups rows by identical feature vectors (`X1`..`X23`), stratifies at the
    unique-profile group level using `train_test_split(..., stratify=...)`, and
    expands each split back to its constituent rows. This guarantees zero duplicate
    feature profiles cross split boundaries while closely preserving the ~22.12%
    default rate across train, validation, and test sets.

    Args:
        raw_df: Untouched raw DataFrame (`ID`, `X1`..`X23`, `Y`).
        val_size: Desired fraction of rows in validation set (default 0.15).
        test_size: Desired fraction of rows in test set (default 0.15).
        random_state: Fixed random seed for deterministic splitting.

    Returns:
        `(train_df, val_df, test_df, split_summary)` with `ID` removed and
        columns renamed to official semantic names.
    """
    if not (0 < val_size < 0.5 and 0 < test_size < 0.5 and (val_size + test_size) < 1.0):
        raise ValueError("val_size and test_size must be in (0, 0.5) and sum to < 1.0.")

    rename_map = {k: v for k, v in COLUMN_ALIASES.items() if k != TARGET_COLUMN}
    df = raw_df.rename(columns=rename_map).drop(columns=[ID_COLUMN]).copy()

    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    groups = _row_feature_hashes(df[feature_cols])
    df["_profile_hash"] = groups

    # Aggregate unique feature-profile groups with majority/mean target for stratification
    group_table = (
        df.groupby("_profile_hash", sort=True)[TARGET_COLUMN]
        .mean()
        .round()
        .astype(int)
        .reset_index()
        .rename(columns={TARGET_COLUMN: "_group_target"})
    )

    train_val_groups, test_groups = train_test_split(
        group_table["_profile_hash"],
        test_size=test_size,
        stratify=group_table["_group_target"],
        random_state=random_state,
    )

    train_val_table = group_table[group_table["_profile_hash"].isin(train_val_groups)]
    val_relative_size = val_size / (1.0 - test_size)
    train_groups, val_groups = train_test_split(
        train_val_table["_profile_hash"],
        test_size=val_relative_size,
        stratify=train_val_table["_group_target"],
        random_state=random_state,
    )

    train_set = set(train_groups)
    val_set = set(val_groups)
    test_set = set(test_groups)

    train_df = df[df["_profile_hash"].isin(train_set)].drop(columns=["_profile_hash"]).reset_index(drop=True)
    val_df = df[df["_profile_hash"].isin(val_set)].drop(columns=["_profile_hash"]).reset_index(drop=True)
    test_df = df[df["_profile_hash"].isin(test_set)].drop(columns=["_profile_hash"]).reset_index(drop=True)

    overlap_train_val = len(train_set & val_set)
    overlap_train_test = len(train_set & test_set)
    overlap_val_test = len(val_set & test_set)

    if overlap_train_val or overlap_train_test or overlap_val_test:
        raise RuntimeError("Feature profile leakage detected across splits!")

    def _split_stats(split_df: pd.DataFrame) -> dict[str, Any]:
        return {
            "rows": int(len(split_df)),
            "share_pct": round(len(split_df) / len(df) * 100.0, 2),
            "default_count": int(split_df[TARGET_COLUMN].sum()),
            "default_rate_pct": round(float(split_df[TARGET_COLUMN].mean()) * 100.0, 2),
        }

    summary = {
        "random_state": random_state,
        "split_strategy": "Group-level stratified train_test_split (grouped by identical feature vector)",
        "total_rows": int(len(df)),
        "unique_feature_profiles": int(len(group_table)),
        "feature_columns_count": len(feature_cols),
        "feature_profile_overlaps": {
            "train_val": overlap_train_val,
            "train_test": overlap_train_test,
            "val_test": overlap_val_test,
        },
        "splits": {
            "train": _split_stats(train_df),
            "val": _split_stats(val_df),
            "test": _split_stats(test_df),
        },
    }
    return train_df, val_df, test_df, summary


def run_split(
    csv_path: Path | str | None = None,
    processed_dir: Path | str | None = None,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Load raw data, create stratified group splits, and save CSV files."""
    config = load_config()
    data_cfg = config["data"]
    split_cfg = config["split"]

    raw_df = load_raw_dataset(csv_path)
    train_df, val_df, test_df, summary = create_stratified_group_splits(
        raw_df=raw_df,
        val_size=float(split_cfg["val_size"]),
        test_size=float(split_cfg["test_size"]),
        random_state=int(split_cfg["random_state"]),
    )

    out_dir = (
        resolve_project_path(processed_dir)
        if processed_dir is not None
        else resolve_project_path(data_cfg["processed_dir"])
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = out_dir / data_cfg["train_filename"]
    val_path = out_dir / data_cfg["val_filename"]
    test_path = out_dir / data_cfg["test_filename"]

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    return {"train": train_path, "val": val_path, "test": test_path}, summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset splitting."""
    parser = argparse.ArgumentParser(description="Create leak-free stratified group train/val/test splits.")
    parser.add_argument("--csv-path", type=str, default=None, help="Optional raw CSV path.")
    parser.add_argument("--processed-dir", type=str, default=None, help="Optional processed output directory.")
    return parser.parse_args()


def main() -> None:
    """CLI entry point for dataset splitting."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    paths, summary = run_split(csv_path=args.csv_path, processed_dir=args.processed_dir)
    for name, stats in summary["splits"].items():
        LOGGER.info(
            "Split [%s]: %d rows (%.2f%%) | Default rate: %.2f%% -> %s",
            name,
            stats["rows"],
            stats["share_pct"],
            stats["default_rate_pct"],
            paths[name],
        )


if __name__ == "__main__":
    main()
