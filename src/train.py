"""Model training, cross-validation, hyperparameter tuning, and experiment tracking.

Trains multiple classification models strictly on `data/processed/train.csv`,
evaluates cross-validation performance and validation metrics on
`data/processed/val.csv` (keeping `test.csv` completely locked until Phase 5),
and persists trained Scikit-learn Pipelines and experiment logs.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import load_config, resolve_project_path
from src.preprocessing import build_linear_preprocessor, build_tree_preprocessor
from src.validate_data import TARGET_COLUMN

LOGGER = logging.getLogger(__name__)


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Compute discrimination, calibration, and thresholded classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, y_prob)), 4),
        "accuracy_at_0_5": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_at_0_5": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall_at_0_5": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_at_0_5": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def _evaluate_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> dict[str, float]:
    """Run leak-free cross-validation where preprocessing is fit per training fold."""
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "neg_brier": "neg_brier_score",
        "neg_log_loss": "neg_log_loss",
    }
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise",
    )
    return {
        "cv_roc_auc_mean": round(float(np.mean(scores["test_roc_auc"])), 4),
        "cv_roc_auc_std": round(float(np.std(scores["test_roc_auc"])), 4),
        "cv_pr_auc_mean": round(float(np.mean(scores["test_pr_auc"])), 4),
        "cv_pr_auc_std": round(float(np.std(scores["test_pr_auc"])), 4),
        "cv_brier_mean": round(float(-np.mean(scores["test_neg_brier"])), 4),
        "cv_log_loss_mean": round(float(-np.mean(scores["test_neg_log_loss"])), 4),
    }


def _plot_model_comparison(results_df: pd.DataFrame, output_path: Path) -> Path:
    """Create a 3-panel bar chart comparing validation ROC-AUC, PR-AUC, and Brier Score."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    order = results_df.sort_values("val_roc_auc", ascending=False)["model_name"].tolist()

    for ax, col, title, palette, higher_better in [
        (axes[0], "val_roc_auc", "Validation ROC-AUC (Higher = Better)", "Blues_d", True),
        (axes[1], "val_pr_auc", "Validation PR-AUC (Higher = Better)", "Greens_d", True),
        (axes[2], "val_brier_score", "Validation Brier Score (Lower = Better)", "Oranges_d", False),
    ]:
        sns.barplot(
            data=results_df,
            y="model_name",
            x=col,
            order=order,
            hue="model_name",
            palette=palette,
            legend=False,
            ax=ax,
        )
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("")
        ax.set_xlabel(col)
        max_val = float(results_df[col].max())
        min_val = float(results_df[col].min())
        if higher_better:
            ax.set_xlim(max(0.0, min_val - 0.08), min(1.0, max_val + 0.05))
        else:
            ax.set_xlim(0.0, max_val * 1.22)
        for patch in ax.patches:
            width = patch.get_width()
            ax.text(
                width + (0.004 if higher_better else 0.003),
                patch.get_y() + patch.get_height() / 2.0,
                f"{width:.4f}",
                va="center",
                fontsize=9,
            )

    fig.suptitle("Phase 4 Validation Model Comparison", fontsize=14, fontweight="bold")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def load_train_val_splits(
    processed_dir: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load ONLY `train.csv` and `val.csv` (`test.csv` remains locked for Phase 5)."""
    config = load_config()
    data_cfg = config["data"]
    base_dir = (
        resolve_project_path(processed_dir)
        if processed_dir is not None
        else resolve_project_path(data_cfg["processed_dir"])
    )
    train_df = pd.read_csv(base_dir / data_cfg["train_filename"])
    val_df = pd.read_csv(base_dir / data_cfg["val_filename"])
    return train_df, val_df


def train_and_evaluate_models(
    processed_dir: Path | str | None = None,
    models_dir: Path | str | None = None,
    metrics_json_path: Path | str | None = None,
    cv_csv_path: Path | str | None = None,
    figures_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Train, cross-validate, tune, and compare candidate models on train/val splits."""
    config = load_config()
    train_cfg = config["training"]
    reports_cfg = config["reports"]

    seed = int(train_cfg["random_state"])
    cv_folds = int(train_cfg["cv_folds"])
    xgb_n_iter = int(train_cfg["xgb_n_iter"])

    resolved_models_dir = (
        resolve_project_path(models_dir)
        if models_dir is not None
        else resolve_project_path(train_cfg["models_dir"])
    )
    resolved_models_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df = load_train_val_splits(processed_dir)
    feature_cols = [c for c in train_df.columns if c != TARGET_COLUMN]
    X_train, y_train = train_df[feature_cols], train_df[TARGET_COLUMN].to_numpy()
    X_val, y_val = val_df[feature_cols], val_df[TARGET_COLUMN].to_numpy()

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    # Define candidate models (linear baselines + bagging + tuned/calibrated boosting)
    fixed_candidates: dict[str, Pipeline] = {
        "logistic_regression_baseline": Pipeline(
            steps=[
                ("preprocessor", build_linear_preprocessor()),
                ("model", LogisticRegression(C=1.0, max_iter=1000, random_state=seed)),
            ]
        ),
        "logistic_regression_balanced": Pipeline(
            steps=[
                ("preprocessor", build_linear_preprocessor()),
                (
                    "model",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", build_tree_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=12,
                        min_samples_leaf=10,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        n_jobs=4,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }

    all_records: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}

    for name, pipe in fixed_candidates.items():
        t0 = time.perf_counter()
        LOGGER.info("Training and cross-validating [%s]...", name)
        cv_stats = _evaluate_cv(pipe, X_train, y_train, cv)
        pipe.fit(X_train, y_train)
        val_prob = pipe.predict_proba(X_val)[:, 1]
        val_stats = compute_classification_metrics(y_val, val_prob)
        elapsed = round(time.perf_counter() - t0, 2)

        model_path = resolved_models_dir / f"{name}.joblib"
        joblib.dump(pipe, model_path)
        fitted_models[name] = pipe

        record = {
            "model_name": name,
            "train_time_sec": elapsed,
            "artifact_path": str(model_path.relative_to(resolve_project_path("."))),
            **cv_stats,
            **{f"val_{k}": v for k, v in val_stats.items()},
        }
        all_records.append(record)
        LOGGER.info(
            "Model [%s] | CV ROC-AUC=%.4f±%.4f | Val ROC-AUC=%.4f | Val PR-AUC=%.4f | Val Brier=%.4f",
            name,
            cv_stats["cv_roc_auc_mean"],
            cv_stats["cv_roc_auc_std"],
            val_stats["roc_auc"],
            val_stats["pr_auc"],
            val_stats["brier_score"],
        )

    # Tuned XGBoost on CPU using StratifiedKFold inside training set
    t0 = time.perf_counter()
    LOGGER.info("Tuning [xgboost_tuned] via RandomizedSearchCV (%d iterations, %d-fold CV)...", xgb_n_iter, cv_folds)
    xgb_pipe = Pipeline(
        steps=[
            ("preprocessor", build_tree_preprocessor()),
            (
                "model",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    n_jobs=4,
                    random_state=seed,
                ),
            ),
        ]
    )
    param_distributions = {
        "model__n_estimators": [150, 250, 350],
        "model__max_depth": [3, 4, 5],
        "model__learning_rate": [0.03, 0.05, 0.08],
        "model__subsample": [0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.85, 1.0],
        "model__min_child_weight": [3, 5, 10],
        "model__reg_lambda": [1.0, 3.0, 5.0],
    }
    search = RandomizedSearchCV(
        estimator=xgb_pipe,
        param_distributions=param_distributions,
        n_iter=xgb_n_iter,
        scoring="roc_auc",
        cv=cv,
        random_state=seed,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    best_xgb_pipe: Pipeline = search.best_estimator_
    xgb_cv_stats = _evaluate_cv(best_xgb_pipe, X_train, y_train, cv)
    xgb_val_prob = best_xgb_pipe.predict_proba(X_val)[:, 1]
    xgb_val_stats = compute_classification_metrics(y_val, xgb_val_prob)
    xgb_elapsed = round(time.perf_counter() - t0, 2)

    xgb_path = resolved_models_dir / "xgboost_tuned.joblib"
    joblib.dump(best_xgb_pipe, xgb_path)
    fitted_models["xgboost_tuned"] = best_xgb_pipe

    all_records.append(
        {
            "model_name": "xgboost_tuned",
            "train_time_sec": xgb_elapsed,
            "artifact_path": str(xgb_path.relative_to(resolve_project_path("."))),
            "best_params": search.best_params_,
            **xgb_cv_stats,
            **{f"val_{k}": v for k, v in xgb_val_stats.items()},
        }
    )
    LOGGER.info(
        "Model [xgboost_tuned] | CV ROC-AUC=%.4f±%.4f | Val ROC-AUC=%.4f | Val PR-AUC=%.4f | Val Brier=%.4f",
        xgb_cv_stats["cv_roc_auc_mean"],
        xgb_cv_stats["cv_roc_auc_std"],
        xgb_val_stats["roc_auc"],
        xgb_val_stats["pr_auc"],
        xgb_val_stats["brier_score"],
    )

    # Isotonic calibration wrapper on top of the tuned XGBoost hyperparameters (fit strictly on train)
    t0 = time.perf_counter()
    LOGGER.info("Training [xgboost_calibrated] (isotonic calibration, %d-fold CV on train)...", cv_folds)
    best_xgb_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    cal_base = Pipeline(
        steps=[
            ("preprocessor", build_tree_preprocessor()),
            (
                "model",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    n_jobs=4,
                    random_state=seed,
                    **best_xgb_params,
                ),
            ),
        ]
    )
    calibrated_xgb = CalibratedClassifierCV(estimator=cal_base, method="isotonic", cv=cv)
    calibrated_xgb.fit(X_train, y_train)
    cal_val_prob = calibrated_xgb.predict_proba(X_val)[:, 1]
    cal_val_stats = compute_classification_metrics(y_val, cal_val_prob)
    cal_elapsed = round(time.perf_counter() - t0, 2)

    cal_path = resolved_models_dir / "xgboost_calibrated.joblib"
    joblib.dump(calibrated_xgb, cal_path)
    fitted_models["xgboost_calibrated"] = calibrated_xgb

    all_records.append(
        {
            "model_name": "xgboost_calibrated",
            "train_time_sec": cal_elapsed,
            "artifact_path": str(cal_path.relative_to(resolve_project_path("."))),
            "cv_roc_auc_mean": xgb_cv_stats["cv_roc_auc_mean"],
            "cv_roc_auc_std": xgb_cv_stats["cv_roc_auc_std"],
            "cv_pr_auc_mean": xgb_cv_stats["cv_pr_auc_mean"],
            "cv_pr_auc_std": xgb_cv_stats["cv_pr_auc_std"],
            "cv_brier_mean": None,
            "cv_log_loss_mean": None,
            **{f"val_{k}": v for k, v in cal_val_stats.items()},
        }
    )
    LOGGER.info(
        "Model [xgboost_calibrated] | Val ROC-AUC=%.4f | Val PR-AUC=%.4f | Val Brier=%.4f",
        cal_val_stats["roc_auc"],
        cal_val_stats["pr_auc"],
        cal_val_stats["brier_score"],
    )

    # Select best overall model by validation ROC-AUC (tie-break by PR-AUC then lowest Brier)
    ranked = sorted(
        all_records,
        key=lambda r: (r["val_roc_auc"], r["val_pr_auc"], -r["val_brier_score"]),
        reverse=True,
    )
    best_record = ranked[0]
    best_model_name = best_record["model_name"]
    best_model_path = resolved_models_dir / "best_model.joblib"
    joblib.dump(fitted_models[best_model_name], best_model_path)

    # Save tabular CSV comparison & JSON experiment summary
    results_df = pd.DataFrame(
        [{k: v for k, v in rec.items() if k != "best_params"} for rec in all_records]
    ).sort_values("val_roc_auc", ascending=False)

    resolved_csv = (
        resolve_project_path(cv_csv_path)
        if cv_csv_path is not None
        else resolve_project_path(reports_cfg["phase4_cv_csv"])
    )
    resolved_csv.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(resolved_csv, index=False)

    resolved_fig_dir = (
        resolve_project_path(figures_dir)
        if figures_dir is not None
        else resolve_project_path(reports_cfg["figures_dir"])
    )
    fig_path = _plot_model_comparison(results_df, resolved_fig_dir / "07_phase4_model_comparison.png")

    summary_payload = {
        "random_state": seed,
        "cv_folds": cv_folds,
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "input_features": feature_cols,
        "best_model_name": best_model_name,
        "best_model_artifact": str(best_model_path.relative_to(resolve_project_path("."))),
        "best_xgb_params": search.best_params_,
        "models": all_records,
        "comparison_figure": str(fig_path.relative_to(resolve_project_path("."))),
    }

    resolved_json = (
        resolve_project_path(metrics_json_path)
        if metrics_json_path is not None
        else resolve_project_path(reports_cfg["phase4_metrics_json"])
    )
    resolved_json.parent.mkdir(parents=True, exist_ok=True)
    with resolved_json.open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)

    registry_path = resolved_models_dir / "model_registry.json"
    with registry_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "best_model_name": best_model_name,
                "best_model_file": "best_model.joblib",
                "explainable_tree_model_file": "xgboost_tuned.joblib",
                "feature_columns": feature_cols,
                "best_xgb_params": search.best_params_,
                "validation_metrics": {
                    k: best_record[k] for k in best_record if k.startswith("val_")
                },
            },
            handle,
            indent=2,
        )

    return summary_payload


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 4 model training."""
    parser = argparse.ArgumentParser(description="Train and compare credit risk models (Phase 4).")
    parser.add_argument("--processed-dir", type=str, default=None, help="Optional processed data dir.")
    parser.add_argument("--models-dir", type=str, default=None, help="Optional model output dir.")
    return parser.parse_args()


def main() -> None:
    """CLI entry point for Phase 4 training."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    summary = train_and_evaluate_models(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
    )
    LOGGER.info(
        "Phase 4 complete | Best validation model: %s | Artifacts saved to models/",
        summary["best_model_name"],
    )


if __name__ == "__main__":
    main()
