"""Automated tests for Phase 2 EDA computations and figure generation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.download_data import compute_sha256
from src.eda import compute_eda_summary, run_eda
from src.validate_data import EXPECTED_ROWS, load_raw_dataset


@pytest.fixture(scope="module")
def eda_outputs(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, Path, list[Path]]:
    """Run Phase 2 EDA into a temporary directory so tests remain isolated."""
    tmp_dir = tmp_path_factory.mktemp("eda_test")
    json_out = tmp_dir / "phase2_eda_summary.json"
    figs_dir = tmp_dir / "figures"
    return run_eda(output_json=json_out, figures_dir=figs_dir)


def test_raw_dataset_unchanged_after_eda() -> None:
    """Verify Phase 2 EDA does not modify the original raw CSV checksum."""
    with Path("data/raw/dataset_metadata.json").open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    expected_sha = metadata["raw_csv_sha256"]
    actual_sha = compute_sha256(Path("data/raw/default_of_credit_card_clients_raw.csv"))
    assert actual_sha == expected_sha


def test_eda_summary_structure_and_counts(eda_outputs: tuple[dict, Path, list[Path]]) -> None:
    """Verify EDA summary contains expected sections and group counts sum to 30,000."""
    summary, json_path, _ = eda_outputs
    assert json_path.exists()
    assert summary["dataset_shape"] == {"rows": EXPECTED_ROWS, "columns": 25}
    assert summary["overall_default_rate_pct"] == pytest.approx(22.12, abs=0.01)

    for col in ["SEX", "EDUCATION", "MARRIAGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]:
        groups = summary["categorical_and_repayment_default_rates"][col]
        assert sum(item["count"] for item in groups) == EXPECTED_ROWS
        for item in groups:
            assert 0.0 <= item["default_rate_pct"] <= 100.0


def test_eda_correlations_and_domain_checks() -> None:
    """Verify correlation rankings and domain checks on the raw dataset."""
    raw_df = load_raw_dataset()
    summary = compute_eda_summary(raw_df)

    spearman = summary["correlations"]["spearman_with_target"]
    assert "PAY_0" in spearman
    assert spearman["PAY_0"] > 0.25
    assert len(summary["correlations"]["highly_correlated_pairs_spearman_ge_0_70"]) > 0

    util = summary["domain_checks"]["utilization_september"]
    assert util["over_limit_count"] == 2115
    assert util["over_limit_default_rate_pct"] > util["within_limit_default_rate_pct"]


def test_eda_figures_generated_and_non_empty(eda_outputs: tuple[dict, Path, list[Path]]) -> None:
    """Verify all 6 Phase 2 diagnostic PNG figures are created and non-empty."""
    _, _, fig_paths = eda_outputs
    assert len(fig_paths) == 6
    for path in fig_paths:
        assert path.exists()
        assert path.stat().st_size > 10_000
