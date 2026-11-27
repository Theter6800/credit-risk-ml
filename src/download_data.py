"""Reusable data acquisition script for the UCI Default of Credit Card Clients dataset.

Downloads the official UCI dataset (ID=350) via `ucimlrepo`, preserves the untouched
original tabular data under `data/raw/`, and records dataset metadata, variable
definitions, and SHA-256 integrity checksums for reproducibility.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from ucimlrepo import fetch_ucirepo

from src.config import load_config, resolve_project_path

LOGGER = logging.getLogger(__name__)


def compute_sha256(file_path: Path) -> str:
    """Compute the SHA-256 hexadecimal digest of a file.

    Args:
        file_path: Path to the file to hash.

    Returns:
        Lowercase SHA-256 hex digest string.
    """
    sha256 = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def _serialize_metadata(raw_metadata: dict[str, Any]) -> dict[str, Any]:
    """Convert UCI metadata values into JSON-serializable types."""
    serialized: dict[str, Any] = {}
    for key, value in raw_metadata.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            serialized[key] = value
        elif isinstance(value, (list, dict)):
            serialized[key] = value
        else:
            serialized[key] = str(value)
    return serialized


def download_uci_credit_dataset(
    dataset_id: int = 350,
    raw_dir: Path | str | None = None,
    raw_csv_filename: str | None = None,
    metadata_filename: str | None = None,
    force: bool = False,
) -> dict[str, Path]:
    """Download the UCI Credit Card Default dataset and preserve raw artifacts.

    Args:
        dataset_id: UCI Machine Learning Repository dataset identifier (350).
        raw_dir: Destination directory for raw files. Defaults to config setting.
        raw_csv_filename: Output CSV filename. Defaults to config setting.
        metadata_filename: Output metadata JSON filename. Defaults to config setting.
        force: If True, re-download even if raw files already exist locally.

    Returns:
        Dictionary mapping artifact names (`raw_csv`, `variables_csv`, `metadata_json`)
        to their saved `Path` objects.
    """
    config = load_config()
    data_cfg = config["data"]

    target_dir = (
        resolve_project_path(raw_dir)
        if raw_dir is not None
        else resolve_project_path(data_cfg["raw_dir"])
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    csv_path = target_dir / (raw_csv_filename or data_cfg["raw_csv_filename"])
    variables_path = target_dir / "uci_variables.csv"
    metadata_path = target_dir / (metadata_filename or data_cfg["raw_metadata_filename"])

    if not force and csv_path.exists() and variables_path.exists() and metadata_path.exists():
        LOGGER.info("Raw dataset files already exist at %s; skipping download.", target_dir)
        return {
            "raw_csv": csv_path,
            "variables_csv": variables_path,
            "metadata_json": metadata_path,
        }

    LOGGER.info("Fetching UCI dataset ID=%s via ucimlrepo...", dataset_id)
    dataset = fetch_ucirepo(id=dataset_id)

    # `dataset.data.original` preserves the full untouched table (ID + X1..X23 + Y)
    if dataset.data.original is not None:
        raw_df: pd.DataFrame = dataset.data.original.copy()
    else:
        parts = [
            part
            for part in (dataset.data.ids, dataset.data.features, dataset.data.targets)
            if part is not None
        ]
        raw_df = pd.concat(parts, axis=1)

    # Save the exact raw tabular CSV without modifying column names or values
    raw_df.to_csv(csv_path, index=False)
    LOGGER.info("Saved raw dataset CSV (%d rows x %d cols) to %s", *raw_df.shape, csv_path)

    # Save official UCI variable definitions table
    if dataset.variables is not None:
        dataset.variables.to_csv(variables_path, index=False)
        LOGGER.info("Saved official variable table to %s", variables_path)

    # Save metadata + integrity checksum for reproducibility
    metadata_payload = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "acquisition_method": "ucimlrepo.fetch_ucirepo",
        "raw_csv_file": csv_path.name,
        "raw_csv_sha256": compute_sha256(csv_path),
        "shape": {"rows": int(raw_df.shape[0]), "columns": int(raw_df.shape[1])},
        "columns": list(raw_df.columns),
        "uci_metadata": _serialize_metadata(dict(dataset.metadata)),
    }
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata_payload, handle, indent=2)
    LOGGER.info("Saved dataset metadata JSON to %s", metadata_path)

    return {
        "raw_csv": csv_path,
        "variables_csv": variables_path,
        "metadata_json": metadata_path,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for data acquisition."""
    parser = argparse.ArgumentParser(
        description="Download and preserve the UCI Default of Credit Card Clients dataset."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download the dataset even if local raw files already exist.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for dataset download."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    config = load_config()
    dataset_id = int(config["data"]["uci_dataset_id"])
    args = parse_args()
    outputs = download_uci_credit_dataset(dataset_id=dataset_id, force=args.force)
    for label, path in outputs.items():
        LOGGER.info("Artifact [%s]: %s", label, path)


if __name__ == "__main__":
    main()
