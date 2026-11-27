"""Threshold optimization and locked test-set evaluation for Phase 5.

Optimizes classification thresholds strictly on `data/processed/val.csv`
(F1-optimal, Youden's J, and cost-sensitive cutoffs), then performs a single,
unbiased evaluation on the locked `data/processed/test.csv` split.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)

from src.config import load_config, resolve_project_path
from src.preprocessing import load_processed_splits
from src.train import compute_classification_metrics
from src.validate_data import TARGET_COLUMN

LOGGER = logging.getLogger(__name__)


def optimize_thresholds_on_validation(
    y_val: np.ndarray | pd.Series,
    val_probs: np.ndarray,
    fn_cost: float = 5.0,
    fp_cost: float = 1.0,
    grid_min: float = 0.05,
    grid_max: float = 0.95,
    grid_step: float = 0.01,
) -> tuple[dict[str, dict[str, float]], pd.DataFrame]:
    """Find optimal decision thresholds on validation predictions only.

    Returns:
        Tuple of `(selected_thresholds_dict, sweep_dataframe)`.
    """
    y_arr = np.asarray(y_val, dtype=int)
    thresholds = np.round(np.arange(grid_min, grid_max + 1e-9, grid_step), 4)
    rows: list[dict[str, float]] = []

    for thr in thresholds:
        y_pred = (val_probs >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        expected_cost = (fn_cost * fn + fp_cost * fp) / len(y_arr)
        rows.append(
            {
                "threshold": float(thr),
                "precision": float(precision_score(y_arr, y_pred, zero_division=0)),
                "recall": float(recall_score(y_arr, y_pred, zero_division=0)),
                "f1": float(f1_score(y_arr, y_pred, zero_division=0)),
                "youden_j": float(tpr - fpr),
                "expected_cost_per_client": float(expected_cost),
            }
        )

    sweep_df = pd.DataFrame(rows)
    best_f1_row = sweep_df.loc[sweep_df["f1"].idxmax()]
    best_youden_row = sweep_df.loc[sweep_df["youden_j"].idxmax()]
    best_cost_row = sweep_df.loc[sweep_df["expected_cost_per_client"].idxmin()]

    selected = {
        "default_0_50": {"threshold": 0.50},
        "f1_optimal": {
            "threshold": round(float(best_f1_row["threshold"]), 2),
            "val_f1": round(float(best_f1_row["f1"]), 4),
            "val_precision": round(float(best_f1_row["precision"]), 4),
            "val_recall": round(float(best_f1_row["recall"]), 4),
        },
        "youden_j": {
            "threshold": round(float(best_youden_row["threshold"]), 2),
            "val_youden_j": round(float(best_youden_row["youden_j"]), 4),
            "val_precision": round(float(best_youden_row["precision"]), 4),
            "val_recall": round(float(best_youden_row["recall"]), 4),
        },
        "cost_sensitive": {
            "threshold": round(float(best_cost_row["threshold"]), 2),
            "fn_cost": float(fn_cost),
            "fp_cost": float(fp_cost),
            "val_expected_cost_per_client": round(float(best_cost_row["expected_cost_per_client"]), 4),
            "val_precision": round(float(best_cost_row["precision"]), 4),
            "val_recall": round(float(best_cost_row["recall"]), 4),
        },
    }
    return selected, sweep_df


def evaluate_at_threshold(
    y_true: np.ndarray | pd.Series,
    probs: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute confusion matrix and thresholded classification metrics."""
    y_arr = np.asarray(y_true, dtype=int)
    y_pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
    base_metrics = compute_classification_metrics(y_arr, probs, threshold=threshold)
    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": base_metrics["roc_auc"],
        "pr_auc": base_metrics["pr_auc"],
        "brier_score": base_metrics["brier_score"],
        "log_loss": base_metrics["log_loss"],
        "accuracy": base_metrics["accuracy_at_0_5"],
        "precision": base_metrics["precision_at_0_5"],
        "recall": base_metrics["recall_at_0_5"],
        "f1": base_metrics["f1_at_0_5"],
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def compute_risk_deciles(y_true: np.ndarray | pd.Series, probs: np.ndarray) -> list[dict[str, Any]]:
    """Evaluate empirical default rate across predicted risk deciles on test set."""
    df = pd.DataFrame({"y_true": np.asarray(y_true, dtype=int), "prob": probs})
    df["decile"] = pd.qcut(df["prob"], q=10, labels=[f"D{i}" for i in range(1, 11)], duplicates="drop")
    grouped = (
        df.groupby("decile", observed=False)
        .agg(
            count=("y_true", "count"),
            defaults=("y_true", "sum"),
            observed_default_rate_pct=("y_true", lambda s: round(float(s.mean()) * 100.0, 2)),
            mean_predicted_prob_pct=("prob", lambda s: round(float(s.mean()) * 100.0, 2)),
        )
        .reset_index()
    )
    return grouped.to_dict(orient="records")


def _plot_test_curves(
    y_test: np.ndarray,
    model_probs: dict[str, np.ndarray],
    output_path: Path,
) -> Path:
    """Plot ROC, Precision-Recall, and Calibration curves on the locked test set."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    colors = {
        "xgboost_tuned": "#d95f02",
        "xgboost_calibrated": "#7570b3",
        "random_forest": "#1b9e77",
        "logistic_regression_baseline": "#2b7bba",
        "logistic_regression_balanced": "#e7298a",
    }

    # ROC Curve
    for name, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = compute_classification_metrics(y_test, probs)["roc_auc"]
        axes[0].plot(fpr, tpr, label=f"{name} ({auc_val:.3f})", color=colors.get(name), linewidth=1.8)
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (0.500)")
    axes[0].set_title("Test ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(fontsize=8, loc="lower right")

    # Precision-Recall Curve
    baseline_rate = float(np.mean(y_test))
    for name, probs in model_probs.items():
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = compute_classification_metrics(y_test, probs)["pr_auc"]
        axes[1].plot(rec, prec, label=f"{name} ({ap:.3f})", color=colors.get(name), linewidth=1.8)
    axes[1].axhline(baseline_rate, color="k", linestyle="--", linewidth=1, label=f"Baseline ({baseline_rate:.3f})")
    axes[1].set_title("Test Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8, loc="upper right")

    # Calibration Curve
    for name, probs in model_probs.items():
        frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=10, strategy="quantile")
        brier = compute_classification_metrics(y_test, probs)["brier_score"]
        axes[2].plot(mean_pred, frac_pos, marker="o", label=f"{name} (Brier={brier:.3f})", color=colors.get(name), linewidth=1.6)
    axes[2].plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect Calibration")
    axes[2].set_title("Test Probability Calibration (10 Quantile Bins)")
    axes[2].set_xlabel("Mean Predicted Default Probability")
    axes[2].set_ylabel("Observed Default Fraction")
    axes[2].legend(fontsize=8, loc="upper left")

    fig.suptitle("Phase 5 Final Locked Test Set Performance & Calibration", fontsize=14, fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_threshold_and_confusion(
    sweep_df: pd.DataFrame,
    selected_thresholds: dict[str, dict[str, float]],
    test_eval_by_threshold: dict[str, dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot validation threshold sweep alongside test-set confusion matrices."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # Validation threshold curve
    axes[0].plot(sweep_df["threshold"], sweep_df["precision"], label="Precision", linewidth=1.8)
    axes[0].plot(sweep_df["threshold"], sweep_df["recall"], label="Recall", linewidth=1.8)
    axes[0].plot(sweep_df["threshold"], sweep_df["f1"], label="F1 Score", linewidth=2.2, color="#d95f02")
    axes[0].axvline(selected_thresholds["f1_optimal"]["threshold"], color="#d95f02", linestyle="--", label=f"F1 Opt ({selected_thresholds['f1_optimal']['threshold']:.2f})")
    axes[0].axvline(selected_thresholds["cost_sensitive"]["threshold"], color="#1b9e77", linestyle=":", label=f"Cost Opt ({selected_thresholds['cost_sensitive']['threshold']:.2f})")
    axes[0].set_title("Validation Threshold Optimization")
    axes[0].set_xlabel("Decision Threshold")
    axes[0].set_ylabel("Score")
    axes[0].legend(fontsize=8)

    # Test confusion matrices at 0.50 vs F1-optimal
    for ax, key, title in [
        (axes[1], "default_0_50", f"Test Confusion Matrix (@ 0.50)"),
        (axes[2], "f1_optimal", f"Test Confusion Matrix (@ {selected_thresholds['f1_optimal']['threshold']:.2f} Val F1-Opt)"),
    ]:
        cm_dict = test_eval_by_threshold[key]["confusion_matrix"]
        mat = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
        sns.heatmap(
            mat,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["Actual 0", "Actual 1"],
            ax=ax,
        )
        m = test_eval_by_threshold[key]
        ax.set_title(f"{title}\nPrec={m['precision']:.2f} | Rec={m['recall']:.2f} | F1={m['f1']:.2f}", fontsize=10)

    fig.suptitle("Phase 5 Decision Threshold Tuning (Val) & Test Confusion Matrices", fontsize=13, fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_final_evaluation(
    processed_dir: Path | str | None = None,
    models_dir: Path | str | None = None,
    output_json: Path | str | None = None,
    figures_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run threshold optimization on val and locked evaluation on test."""
    config = load_config()
    eval_cfg = config["evaluation"]
    reports_cfg = config["reports"]

    resolved_models_dir = (
        resolve_project_path(models_dir)
        if models_dir is not None
        else resolve_project_path(config["training"]["models_dir"])
    )
    _, val_df, test_df = load_processed_splits(processed_dir)
    feature_cols = [c for c in val_df.columns if c != TARGET_COLUMN]

    X_val, y_val = val_df[feature_cols], val_df[TARGET_COLUMN].to_numpy()
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COLUMN].to_numpy()

    best_model = joblib.load(resolved_models_dir / "best_model.joblib")
    val_probs_best = best_model.predict_proba(X_val)[:, 1]
    test_probs_best = best_model.predict_proba(X_test)[:, 1]

    selected_thresholds, sweep_df = optimize_thresholds_on_validation(
        y_val=y_val,
        val_probs=val_probs_best,
        fn_cost=float(eval_cfg["false_negative_cost"]),
        fp_cost=float(eval_cfg["false_positive_cost"]),
        grid_min=float(eval_cfg["threshold_grid_min"]),
        grid_max=float(eval_cfg["threshold_grid_max"]),
        grid_step=float(eval_cfg["threshold_grid_step"]),
    )

    best_test_by_threshold = {
        key: evaluate_at_threshold(y_test, test_probs_best, info["threshold"])
        for key, info in selected_thresholds.items()
    }

    # Evaluate all Phase 4 models on locked test set for transparent final comparison
    model_names = [
        "xgboost_tuned",
        "xgboost_calibrated",
        "random_forest",
        "logistic_regression_balanced",
        "logistic_regression_baseline",
    ]
    test_model_probs: dict[str, np.ndarray] = {}
    all_models_test_metrics: dict[str, dict[str, float]] = {}
    for name in model_names:
        artifact = resolved_models_dir / f"{name}.joblib"
        if artifact.exists():
            clf = joblib.load(artifact)
            probs = clf.predict_proba(X_test)[:, 1]
            test_model_probs[name] = probs
            all_models_test_metrics[name] = compute_classification_metrics(y_test, probs, threshold=0.50)

    risk_deciles = compute_risk_deciles(y_test, test_probs_best)

    resolved_fig_dir = (
        resolve_project_path(figures_dir)
        if figures_dir is not None
        else resolve_project_path(reports_cfg["figures_dir"])
    )
    curves_fig = _plot_test_curves(
        y_test,
        test_model_probs,
        resolved_fig_dir / "08_phase5_roc_pr_calibration_test.png",
    )
    threshold_fig = _plot_threshold_and_confusion(
        sweep_df,
        selected_thresholds,
        best_test_by_threshold,
        resolved_fig_dir / "09_phase5_threshold_and_confusion_matrix.png",
    )

    summary = {
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "test_default_rate_pct": round(float(np.mean(y_test)) * 100.0, 2),
        "validation_selected_thresholds": selected_thresholds,
        "best_model_test_evaluation": best_test_by_threshold,
        "all_models_test_metrics_at_0_50": all_models_test_metrics,
        "test_risk_deciles": risk_deciles,
        "figures": {
            "roc_pr_calibration": str(curves_fig.relative_to(resolve_project_path("."))),
            "threshold_and_confusion": str(threshold_fig.relative_to(resolve_project_path("."))),
        },
    }

    resolved_json = (
        resolve_project_path(output_json)
        if output_json is not None
        else resolve_project_path(reports_cfg["phase5_metrics_json"])
    )
    resolved_json.parent.mkdir(parents=True, exist_ok=True)
    with resolved_json.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    # Update model_registry.json with val-tuned thresholds for Phase 6 inference
    registry_path = resolved_models_dir / "model_registry.json"
    if registry_path.exists():
        with registry_path.open("r", encoding="utf-8") as handle:
            registry = json.load(handle)
    else:
        registry = {}
    registry["recommended_thresholds"] = {
        k: v["threshold"] for k, v in selected_thresholds.items()
    }
    registry["test_metrics_f1_optimal"] = best_test_by_threshold["f1_optimal"]
    with registry_path.open("w", encoding="utf-8") as handle:
        json.dump(registry, handle, indent=2)

    return summary


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 5 evaluation."""
    parser = argparse.ArgumentParser(description="Optimize thresholds on val and evaluate locked test set.")
    parser.add_argument("--processed-dir", type=str, default=None, help="Optional processed data directory.")
    parser.add_argument("--models-dir", type=str, default=None, help="Optional models directory.")
    return parser.parse_args()


def main() -> None:
    """CLI entry point for Phase 5 evaluation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    summary = run_final_evaluation(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
    )
    f1_test = summary["best_model_test_evaluation"]["f1_optimal"]
    LOGGER.info(
        "Locked Test Evaluation | ROC-AUC=%.4f | PR-AUC=%.4f | Brier=%.4f | F1-Opt Thr=%.2f (Prec=%.4f, Rec=%.4f, F1=%.4f)",
        f1_test["roc_auc"],
        f1_test["pr_auc"],
        f1_test["brier_score"],
        f1_test["threshold"],
        f1_test["precision"],
        f1_test["recall"],
        f1_test["f1"],
    )


if __name__ == "__main__":
    main()
