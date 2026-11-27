"""Exploratory Data Analysis (EDA) and Data Quality Deep Dive for Phase 2.

Performs read-only statistical analysis and generates diagnostic visualizations
from the untouched raw UCI Default of Credit Card Clients dataset. No data is
modified, cleaned, split, balanced, or modeled in this phase.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless, cross-platform rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import load_config, resolve_project_path
from src.validate_data import (
    COLUMN_ALIASES,
    FEATURE_COLUMNS,
    ID_COLUMN,
    TARGET_COLUMN,
    load_raw_dataset,
)

LOGGER = logging.getLogger(__name__)

# Readable mapping dictionaries for Phase 2 inspection (in-memory only)
SEX_LABELS = {1: "Male (1)", 2: "Female (2)"}
EDUCATION_LABELS = {
    0: "Undoc (0)",
    1: "Grad School (1)",
    2: "University (2)",
    3: "High School (3)",
    4: "Others (4)",
    5: "Undoc (5)",
    6: "Undoc (6)",
}
MARRIAGE_LABELS = {
    0: "Undoc (0)",
    1: "Married (1)",
    2: "Single (2)",
    3: "Others (3)",
}
PAY_COLS_SEMANTIC = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS_SEMANTIC = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLS_SEMANTIC = [f"PAY_AMT{i}" for i in range(1, 7)]

sns.set_theme(style="whitegrid", context="notebook")


def prepare_eda_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Create an in-memory copy with semantic column aliases for readable EDA.

    Args:
        raw_df: Untouched raw DataFrame loaded from `data/raw/`.

    Returns:
        Copied DataFrame with semantic column names (`LIMIT_BAL`, `SEX`, ..., `Y`).
    """
    rename_map = {k: v for k, v in COLUMN_ALIASES.items() if k != TARGET_COLUMN}
    return raw_df.rename(columns=rename_map).copy()


def _group_default_rate(df: pd.DataFrame, col: str, target_col: str = TARGET_COLUMN) -> list[dict[str, Any]]:
    """Compute record counts, share of dataset, and default rate per category/bin."""
    total = len(df)
    grouped = (
        df.groupby(col, observed=False, dropna=False)[target_col]
        .agg(count="count", default_count="sum", default_rate="mean")
        .reset_index()
    )
    records: list[dict[str, Any]] = []
    for _, row in grouped.iterrows():
        val = row[col]
        if isinstance(val, (float, np.floating)) and float(val).is_integer():
            key = str(int(val))
        elif isinstance(val, (int, np.integer)):
            key = str(int(val))
        else:
            key = str(val)
        cnt = int(row["count"])
        def_cnt = int(row["default_count"])
        records.append(
            {
                "value": key,
                "count": cnt,
                "share_pct": round(cnt / total * 100.0, 2),
                "default_count": def_cnt,
                "default_rate_pct": round(float(row["default_rate"]) * 100.0, 2),
            }
        )
    return records


def compute_numerical_eda(df: pd.DataFrame) -> dict[str, Any]:
    """Compute distribution, skewness, and IQR outlier stats for continuous features."""
    cols = ["LIMIT_BAL", "AGE", *BILL_COLS_SEMANTIC, *PAY_AMT_COLS_SEMANTIC]
    stats: dict[str, Any] = {}
    for col in cols:
        series = df[col].astype(float)
        q25 = float(series.quantile(0.25))
        q75 = float(series.quantile(0.75))
        iqr = q75 - q25
        lower_fence = q25 - 1.5 * iqr
        upper_fence = q75 + 1.5 * iqr
        outlier_count = int(((series < lower_fence) | (series > upper_fence)).sum())

        stats[col] = {
            "min": float(series.min()),
            "q25": q25,
            "median": float(series.median()),
            "mean": round(float(series.mean()), 2),
            "q75": q75,
            "max": float(series.max()),
            "std": round(float(series.std()), 2),
            "skewness": round(float(series.skew()), 3),
            "kurtosis": round(float(series.kurtosis()), 3),
            "iqr": round(iqr, 2),
            "iqr_outlier_count": outlier_count,
            "iqr_outlier_pct": round(outlier_count / len(df) * 100.0, 2),
            "zero_pct": round(float((series == 0).mean()) * 100.0, 2),
            "negative_pct": round(float((series < 0).mean()) * 100.0, 2),
        }
    return stats


def compute_domain_checks(df: pd.DataFrame) -> dict[str, Any]:
    """Analyze domain-specific credit risk indicators without modifying the data."""
    # Utilization ratio in September 2005 (BILL_AMT1 / LIMIT_BAL)
    util_sep = df["BILL_AMT1"] / df["LIMIT_BAL"]
    over_limit_mask = df["BILL_AMT1"] > df["LIMIT_BAL"]
    negative_bill_mask = df["BILL_AMT1"] < 0
    zero_bill_mask = df["BILL_AMT1"] == 0

    # Check whether ID ordering exhibits default-rate drift across deciles
    id_deciles = pd.qcut(df[ID_COLUMN], q=10, labels=[f"D{i}" for i in range(1, 11)])
    id_df = df.assign(id_decile=id_deciles)
    id_decile_rates = _group_default_rate(id_df, "id_decile")

    # Age & Credit Limit binned default rates
    age_bins = pd.cut(df["AGE"], bins=[20, 25, 35, 45, 55, 80])
    limit_quartiles = pd.qcut(df["LIMIT_BAL"], q=4, duplicates="drop")
    binned_df = df.assign(age_bin=age_bins, limit_quartile=limit_quartiles)

    # Feature-only duplicate inspection
    semantic_features = [COLUMN_ALIASES[c] for c in FEATURE_COLUMNS]
    dup_mask = df.duplicated(subset=semantic_features, keep=False)
    dup_df = df[dup_mask]
    grouped_targets = dup_df.groupby(semantic_features, dropna=False)[TARGET_COLUMN].nunique()
    conflicting_groups = int((grouped_targets > 1).sum())

    return {
        "utilization_september": {
            "mean": round(float(util_sep.mean()), 4),
            "median": round(float(util_sep.median()), 4),
            "max": round(float(util_sep.max()), 4),
            "over_limit_count": int(over_limit_mask.sum()),
            "over_limit_default_rate_pct": round(float(df.loc[over_limit_mask, TARGET_COLUMN].mean()) * 100.0, 2),
            "within_limit_default_rate_pct": round(float(df.loc[~over_limit_mask, TARGET_COLUMN].mean()) * 100.0, 2),
            "negative_bill_sep_count": int(negative_bill_mask.sum()),
            "negative_bill_sep_default_rate_pct": round(float(df.loc[negative_bill_mask, TARGET_COLUMN].mean()) * 100.0, 2),
            "zero_bill_sep_count": int(zero_bill_mask.sum()),
            "zero_bill_sep_default_rate_pct": round(float(df.loc[zero_bill_mask, TARGET_COLUMN].mean()) * 100.0, 2),
        },
        "id_decile_default_rates": id_decile_rates,
        "age_binned_default_rates": _group_default_rate(binned_df, "age_bin"),
        "limit_quartile_default_rates": _group_default_rate(binned_df, "limit_quartile"),
        "duplicate_profile_analysis": {
            "total_rows_in_feature_duplicate_groups": int(len(dup_df)),
            "unique_feature_duplicate_profiles": int(len(grouped_targets)),
            "conflicting_target_profiles": conflicting_groups,
            "consistent_target_profiles": int((grouped_targets == 1).sum()),
        },
    }


def compute_correlations(df: pd.DataFrame) -> dict[str, Any]:
    """Compute Pearson and Spearman correlations with target and top correlated feature pairs."""
    numeric_cols = [c for c in df.columns if c not in {ID_COLUMN, TARGET_COLUMN}]
    pearson_target = df[numeric_cols].corrwith(df[TARGET_COLUMN], method="pearson").sort_values(key=abs, ascending=False)
    spearman_target = df[numeric_cols].corrwith(df[TARGET_COLUMN], method="spearman").sort_values(key=abs, ascending=False)

    corr_matrix = df[numeric_cols].corr(method="spearman")
    high_corr_pairs: list[dict[str, Any]] = []
    cols = list(corr_matrix.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr_matrix.iloc[i, j])
            if abs(val) >= 0.70:
                high_corr_pairs.append(
                    {"feature_1": cols[i], "feature_2": cols[j], "spearman_r": round(val, 4)}
                )
    high_corr_pairs.sort(key=lambda x: abs(x["spearman_r"]), reverse=True)

    return {
        "pearson_with_target": {k: round(float(v), 4) for k, v in pearson_target.items()},
        "spearman_with_target": {k: round(float(v), 4) for k, v in spearman_target.items()},
        "highly_correlated_pairs_spearman_ge_0_70": high_corr_pairs,
    }


def compute_eda_summary(raw_df: pd.DataFrame) -> dict[str, Any]:
    """Run all Phase 2 statistical EDA computations on the raw dataset."""
    df = prepare_eda_dataframe(raw_df)
    overall_default_rate = round(float(df[TARGET_COLUMN].mean()) * 100.0, 2)

    categorical_default_rates = {
        "SEX": _group_default_rate(df, "SEX"),
        "EDUCATION": _group_default_rate(df, "EDUCATION"),
        "MARRIAGE": _group_default_rate(df, "MARRIAGE"),
        **{col: _group_default_rate(df, col) for col in PAY_COLS_SEMANTIC},
    }

    return {
        "dataset_shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "overall_default_rate_pct": overall_default_rate,
        "categorical_and_repayment_default_rates": categorical_default_rates,
        "numerical_eda": compute_numerical_eda(df),
        "domain_checks": compute_domain_checks(df),
        "correlations": compute_correlations(df),
    }


def _save_fig(fig: plt.Figure, output_path: Path) -> Path:
    """Save figure tightly at 150 DPI and close it to free memory."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_eda_figures(raw_df: pd.DataFrame, figures_dir: Path) -> list[Path]:
    """Generate and save all Phase 2 diagnostic EDA plots."""
    df = prepare_eda_dataframe(raw_df)
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    overall_rate = df[TARGET_COLUMN].mean() * 100.0

    # 1. Target balance + Demographic default rates
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    target_counts = df[TARGET_COLUMN].value_counts().sort_index()
    sns.barplot(
        x=["No Default (0)", "Default (1)"],
        y=target_counts.values,
        hue=["No Default (0)", "Default (1)"],
        palette=["#2b7bba", "#d95f02"],
        legend=False,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Target Distribution (Y: Default Next Month)")
    axes[0, 0].set_ylabel("Client Count")
    for idx, cnt in enumerate(target_counts.values):
        axes[0, 0].text(idx, cnt + 350, f"{cnt:,} ({cnt / len(df) * 100:.2f}%)", ha="center", fontsize=9)
    axes[0, 0].set_ylim(0, target_counts.max() * 1.15)

    for ax, col, labels, title in [
        (axes[0, 1], "SEX", SEX_LABELS, "Default Rate by Sex"),
        (axes[1, 0], "EDUCATION", EDUCATION_LABELS, "Default Rate by Education (incl. Undocumented)"),
        (axes[1, 1], "MARRIAGE", MARRIAGE_LABELS, "Default Rate by Marital Status"),
    ]:
        grp = df.groupby(col)[TARGET_COLUMN].agg(["count", "mean"]).reset_index()
        grp["label"] = grp[col].map(labels)
        grp["rate_pct"] = grp["mean"] * 100.0
        sns.barplot(data=grp, x="label", y="rate_pct", hue="label", palette="Blues_d", legend=False, ax=ax)
        ax.axhline(overall_rate, color="#d95f02", linestyle="--", linewidth=1.2, label=f"Mean ({overall_rate:.2f}%)")
        ax.set_title(title)
        ax.set_ylabel("Default Rate (%)")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)
        ax.legend(loc="upper right", fontsize=8)
        for i, row in grp.iterrows():
            ax.text(i, row["rate_pct"] + 0.6, f"{row['rate_pct']:.1f}%\n(n={int(row['count']):,})", ha="center", fontsize=8)
        ax.set_ylim(0, max(grp["rate_pct"].max() * 1.25, overall_rate * 1.4))

    fig.suptitle("Phase 2 EDA: Target Balance & Demographic Default Rates", fontsize=14, fontweight="bold")
    fig.tight_layout()
    saved_paths.append(_save_fig(fig, figures_dir / "01_target_and_demographics_default_rate.png"))

    # 2. Credit Limit & Age distributions by Target
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    plot_df = df.assign(Default_Status=df[TARGET_COLUMN].map({0: "No Default (0)", 1: "Default (1)"}))
    sns.histplot(
        data=plot_df,
        x="LIMIT_BAL",
        hue="Default_Status",
        stat="density",
        common_norm=False,
        bins=30,
        kde=True,
        palette={"No Default (0)": "#2b7bba", "Default (1)": "#d95f02"},
        ax=axes[0],
    )
    axes[0].set_title("Credit Limit (LIMIT_BAL) Density by Default Status")
    axes[0].set_xlabel("Credit Limit (NT$)")

    sns.histplot(
        data=plot_df,
        x="AGE",
        hue="Default_Status",
        stat="density",
        common_norm=False,
        bins=25,
        kde=True,
        palette={"No Default (0)": "#2b7bba", "Default (1)": "#d95f02"},
        ax=axes[1],
    )
    axes[1].set_title("Client Age (AGE) Density by Default Status")
    axes[1].set_xlabel("Age (Years)")
    fig.tight_layout()
    saved_paths.append(_save_fig(fig, figures_dir / "02_credit_limit_and_age_distributions.png"))

    # 3. Repayment status default rates across PAY_0 .. PAY_6
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey=True)
    for ax, col in zip(axes.flat, PAY_COLS_SEMANTIC):
        grp = df.groupby(col)[TARGET_COLUMN].agg(["count", "mean"]).reset_index()
        grp["rate_pct"] = grp["mean"] * 100.0
        sns.barplot(data=grp, x=col, y="rate_pct", hue=col, palette="YlOrRd", legend=False, ax=ax)
        ax.axhline(overall_rate, color="#2b7bba", linestyle="--", linewidth=1.1)
        ax.set_title(f"{col}: Default Rate by Repayment Code")
        ax.set_xlabel("Status Code (-2, -1, 0 = Non-Delinquent; >=1 = Months Delayed)")
        ax.set_ylabel("Default Rate (%)")
        ax.set_ylim(0, 105)
        for idx, row in grp.iterrows():
            ax.text(idx, row["rate_pct"] + 1.8, f"{row['rate_pct']:.0f}%", ha="center", fontsize=7.5)

    fig.suptitle("Phase 2 EDA: Repayment History (PAY_0..PAY_6) vs. Default Rate", fontsize=14, fontweight="bold")
    fig.tight_layout()
    saved_paths.append(_save_fig(fig, figures_dir / "03_repayment_status_default_rates.png"))

    # 4. Bill amounts & Log-transformed payment amounts
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    bill_melted = df[BILL_COLS_SEMANTIC].melt(var_name="Month", value_name="Bill_NT")
    sns.boxplot(data=bill_melted, x="Month", y="Bill_NT", showfliers=False, color="#6baed6", ax=axes[0])
    axes[0].axhline(0, color="#d95f02", linestyle="--", linewidth=1)
    axes[0].set_title("Bill Statement Amounts (Outliers Hidden; Negative = Credit Balance)")
    axes[0].set_ylabel("Amount (NT$)")
    axes[0].tick_params(axis="x", rotation=20)

    pay_log = np.log1p(df[PAY_AMT_COLS_SEMANTIC]).melt(var_name="Month", value_name="Log1p_Pay")
    sns.boxplot(data=pay_log, x="Month", y="Log1p_Pay", color="#74c476", ax=axes[1])
    axes[1].set_title("Log1p Payment Amounts (log(1 + PAY_AMT)) Across 6 Months")
    axes[1].set_ylabel("log(1 + Payment NT$)")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    saved_paths.append(_save_fig(fig, figures_dir / "04_bill_and_payment_distributions.png"))

    # 5. Spearman correlation heatmap
    corr_cols = [c for c in df.columns if c != ID_COLUMN]
    spearman_corr = df[corr_cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(15, 12))
    sns.heatmap(
        spearman_corr,
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.3,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Phase 2 EDA: Spearman Rank Correlation Matrix (Features & Target Y)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    saved_paths.append(_save_fig(fig, figures_dir / "05_correlation_heatmap.png"))

    # 6. ID decile drift check & September utilization ratio risk curve
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    id_deciles = pd.qcut(df[ID_COLUMN], q=10, labels=[f"D{i}" for i in range(1, 11)])
    id_grp = df.assign(id_decile=id_deciles).groupby("id_decile", observed=False)[TARGET_COLUMN].mean() * 100.0
    sns.lineplot(x=id_grp.index.astype(str), y=id_grp.values, marker="o", color="#2b7bba", ax=axes[0])
    axes[0].axhline(overall_rate, color="#d95f02", linestyle="--", linewidth=1.1, label=f"Overall ({overall_rate:.2f}%)")
    axes[0].set_title("Default Rate Across Client ID Deciles (Ordering Drift Check)")
    axes[0].set_xlabel("ID Decile (1 = Earliest Rows, 10 = Latest Rows)")
    axes[0].set_ylabel("Default Rate (%)")
    axes[0].set_ylim(0, 35)
    axes[0].legend()

    util_sep = (df["BILL_AMT1"] / df["LIMIT_BAL"]).clip(-0.5, 1.5)
    util_bins = pd.cut(util_sep, bins=[-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5])
    util_grp = df.assign(util_bin=util_bins).groupby("util_bin", observed=False)[TARGET_COLUMN].mean() * 100.0
    sns.barplot(x=[str(b) for b in util_grp.index], y=util_grp.values, hue=[str(b) for b in util_grp.index], palette="Reds", legend=False, ax=axes[1])
    axes[1].axhline(overall_rate, color="#2b7bba", linestyle="--", linewidth=1.1)
    axes[1].set_title("Default Rate by Credit Utilization Ratio (BILL_AMT1 / LIMIT_BAL)")
    axes[1].set_xlabel("September 2005 Utilization Bin (Clipped to [-0.5, 1.5])")
    axes[1].set_ylabel("Default Rate (%)")
    axes[1].tick_params(axis="x", rotation=20)
    for idx, val in enumerate(util_grp.values):
        axes[1].text(idx, val + 0.8, f"{val:.1f}%", ha="center", fontsize=8)
    axes[1].set_ylim(0, max(util_grp.values) * 1.2)
    fig.tight_layout()
    saved_paths.append(_save_fig(fig, figures_dir / "06_id_ordering_and_utilization_check.png"))

    return saved_paths


def run_eda(
    csv_path: Path | str | None = None,
    output_json: Path | str | None = None,
    figures_dir: Path | str | None = None,
) -> tuple[dict[str, Any], Path, list[Path]]:
    """Execute complete Phase 2 EDA computations and figure generation."""
    config = load_config()
    raw_df = load_raw_dataset(csv_path)

    summary = compute_eda_summary(raw_df)

    resolved_json = (
        resolve_project_path(output_json)
        if output_json is not None
        else resolve_project_path(config["reports"]["metrics_dir"]) / "phase2_eda_summary.json"
    )
    resolved_json.parent.mkdir(parents=True, exist_ok=True)
    with resolved_json.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    resolved_fig_dir = (
        resolve_project_path(figures_dir)
        if figures_dir is not None
        else resolve_project_path(config["reports"]["figures_dir"])
    )
    saved_figs = generate_eda_figures(raw_df, resolved_fig_dir)

    return summary, resolved_json, saved_figs


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 2 EDA execution."""
    parser = argparse.ArgumentParser(description="Run Phase 2 EDA and generate diagnostic figures.")
    parser.add_argument("--csv-path", type=str, default=None, help="Optional raw CSV path.")
    parser.add_argument("--output-json", type=str, default=None, help="Optional EDA JSON output path.")
    parser.add_argument("--figures-dir", type=str, default=None, help="Optional figures directory.")
    return parser.parse_args()


def main() -> None:
    """CLI entry point for Phase 2 EDA."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    summary, json_path, fig_paths = run_eda(
        csv_path=args.csv_path,
        output_json=args.output_json,
        figures_dir=args.figures_dir,
    )
    LOGGER.info(
        "Phase 2 EDA complete | Rows: %d | Overall default rate: %.2f%%",
        summary["dataset_shape"]["rows"],
        summary["overall_default_rate_pct"],
    )
    LOGGER.info("Saved EDA JSON summary to %s", json_path)
    LOGGER.info("Generated %d figures in %s", len(fig_paths), fig_paths[0].parent if fig_paths else "N/A")


if __name__ == "__main__":
    main()
