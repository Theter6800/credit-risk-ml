"""SHAP Explainable AI (XAI) module for global and local credit risk explanations.

Uses `shap.TreeExplainer` on the tuned XGBoost pipeline (`xgboost_tuned.joblib`)
to compute exact TreeSHAP attributions in log-odds space and produce both global
importance summaries/plots and single-client local explanations (reused in Phase 6).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from src.config import load_config, resolve_project_path
from src.preprocessing import load_processed_splits
from src.validate_data import TARGET_COLUMN

LOGGER = logging.getLogger(__name__)


def transform_for_tree_explainer(pipeline: Pipeline, X_df: pd.DataFrame) -> pd.DataFrame:
    """Apply the pipeline's preprocessor and return a named feature DataFrame."""
    preprocessor = pipeline.named_steps["preprocessor"]
    transformed = preprocessor.transform(X_df)
    feature_names = list(preprocessor.named_steps["column_transformer"].get_feature_names_out())
    return pd.DataFrame(transformed, columns=feature_names, index=X_df.index)


def compute_tree_shap(
    pipeline: Pipeline,
    X_df: pd.DataFrame,
) -> tuple[shap.TreeExplainer, np.ndarray, float, pd.DataFrame]:
    """Compute TreeSHAP values for an XGBoost pipeline.

    Returns:
        `(explainer, shap_values_2d, base_value, transformed_df)` where `shap_values_2d`
        has shape `(n_samples, n_features)` in raw log-odds margin space.
    """
    xgb_model = pipeline.named_steps["model"]
    transformed_df = transform_for_tree_explainer(pipeline, X_df)
    explainer = shap.TreeExplainer(xgb_model)
    raw_shap = explainer.shap_values(transformed_df)

    # Normalize shape across shap versions
    shap_arr = np.asarray(raw_shap, dtype=float)
    if shap_arr.ndim == 3:
        shap_arr = shap_arr[:, :, 1]

    exp_val = explainer.expected_value
    if isinstance(exp_val, (list, np.ndarray)):
        base_value = float(np.asarray(exp_val).ravel()[-1])
    else:
        base_value = float(exp_val)

    return explainer, shap_arr, base_value, transformed_df


def explain_single_instance(
    pipeline: Pipeline,
    row_df: pd.DataFrame,
    top_k: int = 12,
) -> dict[str, Any]:
    """Compute predicted probability and ranked SHAP contributions for one client."""
    if len(row_df) != 1:
        raise ValueError(f"Expected single-row DataFrame, got {len(row_df)} rows.")

    prob_default = float(pipeline.predict_proba(row_df)[0, 1])
    _, shap_arr, base_value, transformed_df = compute_tree_shap(pipeline, row_df)
    shap_vec = shap_arr[0]
    feature_vals = transformed_df.iloc[0]

    contributions = pd.DataFrame(
        {
            "feature": transformed_df.columns,
            "feature_value": feature_vals.values,
            "shap_value": shap_vec,
            "abs_shap": np.abs(shap_vec),
        }
    ).sort_values("abs_shap", ascending=False)

    return {
        "predicted_probability": prob_default,
        "base_log_odds": base_value,
        "predicted_log_odds": float(base_value + np.sum(shap_vec)),
        "top_contributions": contributions.head(top_k).reset_index(drop=True),
        "all_contributions": contributions.reset_index(drop=True),
        "transformed_row": transformed_df,
        "shap_vector": shap_vec,
    }


def generate_shap_reports(
    processed_dir: Path | str | None = None,
    models_dir: Path | str | None = None,
    shap_csv_path: Path | str | None = None,
    figures_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Compute global & local SHAP explanations on the test set and save artifacts."""
    config = load_config()
    reports_cfg = config["reports"]
    resolved_models_dir = (
        resolve_project_path(models_dir)
        if models_dir is not None
        else resolve_project_path(config["training"]["models_dir"])
    )
    resolved_fig_dir = (
        resolve_project_path(figures_dir)
        if figures_dir is not None
        else resolve_project_path(reports_cfg["figures_dir"])
    )
    resolved_fig_dir.mkdir(parents=True, exist_ok=True)

    # Explain the tuned XGBoost tree pipeline on the locked test set
    pipeline: Pipeline = joblib.load(resolved_models_dir / "xgboost_tuned.joblib")
    _, _, test_df = load_processed_splits(processed_dir)
    feature_cols = [c for c in test_df.columns if c != TARGET_COLUMN]
    X_test = test_df[feature_cols]
    y_test = test_df[TARGET_COLUMN].to_numpy()

    _, shap_arr, base_value, X_test_t = compute_tree_shap(pipeline, X_test)
    test_probs = pipeline.predict_proba(X_test)[:, 1]

    # Global mean |SHAP| table
    mean_abs = np.mean(np.abs(shap_arr), axis=0)
    mean_signed = np.mean(shap_arr, axis=0)
    importance_df = pd.DataFrame(
        {
            "feature": X_test_t.columns,
            "mean_abs_shap": np.round(mean_abs, 5),
            "mean_signed_shap": np.round(mean_signed, 5),
        }
    ).sort_values("mean_abs_shap", ascending=False)

    resolved_csv = (
        resolve_project_path(shap_csv_path)
        if shap_csv_path is not None
        else resolve_project_path(reports_cfg["phase5_shap_csv"])
    )
    resolved_csv.parent.mkdir(parents=True, exist_ok=True)
    importance_df.to_csv(resolved_csv, index=False)

    # 1. Global SHAP beeswarm summary plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_arr, X_test_t, max_display=15, show=False)
    plt.title("Global SHAP Feature Impact (Top 15 Features on Test Set)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    beeswarm_path = resolved_fig_dir / "10_phase5_shap_global_summary.png"
    plt.savefig(beeswarm_path, dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Global SHAP mean |SHAP| bar plot
    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_arr, X_test_t, plot_type="bar", max_display=15, show=False)
    plt.title("Mean |SHAP| Feature Importance (Top 15 Features)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    bar_path = resolved_fig_dir / "11_phase5_shap_global_bar.png"
    plt.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Local SHAP Waterfall explanations (1 True Positive high-risk & 1 True Negative low-risk)
    tp_candidates = np.where((y_test == 1) & (test_probs >= 0.70))[0]
    tn_candidates = np.where((y_test == 0) & (test_probs <= 0.10))[0]
    high_risk_idx = int(tp_candidates[0]) if len(tp_candidates) > 0 else int(np.argmax(test_probs))
    low_risk_idx = int(tn_candidates[0]) if len(tn_candidates) > 0 else int(np.argmin(test_probs))

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, idx, label in [
        (axes[0], high_risk_idx, f"High-Risk Client (Actual=1, Pred={test_probs[high_risk_idx]:.1%})"),
        (axes[1], low_risk_idx, f"Low-Risk Client (Actual=0, Pred={test_probs[low_risk_idx]:.1%})"),
    ]:
        contrib = pd.DataFrame(
            {
                "feature": [f"{col}={X_test_t.iloc[idx][col]:.2f}" for col in X_test_t.columns],
                "shap": shap_arr[idx],
                "abs_shap": np.abs(shap_arr[idx]),
            }
        ).sort_values("abs_shap", ascending=False).head(10).iloc[::-1]
        colors = ["#d95f02" if v > 0 else "#2b7bba" for v in contrib["shap"]]
        ax.barh(contrib["feature"], contrib["shap"], color=colors)
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xlabel("SHAP Contribution (Log-Odds Impact)")

    fig.suptitle("Local SHAP Explanations: High-Risk vs. Low-Risk Test Clients (Top 10 Drivers)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    local_path = resolved_fig_dir / "12_phase5_shap_local_waterfalls.png"
    fig.savefig(local_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "base_log_odds": base_value,
        "test_rows_explained": int(len(X_test)),
        "top_10_features": importance_df.head(10).to_dict(orient="records"),
        "importance_csv": str(resolved_csv.relative_to(resolve_project_path("."))),
        "figures": {
            "beeswarm": str(beeswarm_path.relative_to(resolve_project_path("."))),
            "bar": str(bar_path.relative_to(resolve_project_path("."))),
            "local_examples": str(local_path.relative_to(resolve_project_path("."))),
        },
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for SHAP explainability generation."""
    parser = argparse.ArgumentParser(description="Generate global and local SHAP explanations (Phase 5).")
    parser.add_argument("--processed-dir", type=str, default=None, help="Optional processed data dir.")
    parser.add_argument("--models-dir", type=str, default=None, help="Optional models dir.")
    return parser.parse_args()


def main() -> None:
    """CLI entry point for Phase 5 SHAP analysis."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    summary = generate_shap_reports(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
    )
    LOGGER.info(
        "SHAP analysis complete | Explained %d test rows | Top feature: %s (mean |SHAP|=%.4f)",
        summary["test_rows_explained"],
        summary["top_10_features"][0]["feature"],
        summary["top_10_features"][0]["mean_abs_shap"],
    )


if __name__ == "__main__":
    main()
