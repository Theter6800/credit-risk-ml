"""Automated tests for Phase 4 model training, artifact loading, and reproducibility."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import load_config, resolve_project_path
from src.preprocessing import load_processed_splits
from src.train import compute_classification_metrics
from src.validate_data import TARGET_COLUMN


def test_phase4_metrics_and_registry_files_exist() -> None:
    """Verify Phase 4 experiment logs, CSV results, figure, and model registry exist."""
    config = load_config()
    metrics_json = resolve_project_path(config["reports"]["phase4_metrics_json"])
    cv_csv = resolve_project_path(config["reports"]["phase4_cv_csv"])
    fig_path = resolve_project_path(config["reports"]["figures_dir"]) / "07_phase4_model_comparison.png"
    registry_path = resolve_project_path(config["training"]["models_dir"]) / "model_registry.json"

    for path in (metrics_json, cv_csv, fig_path, registry_path):
        assert path.exists(), f"Missing Phase 4 artifact: {path}"

    with metrics_json.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    assert len(summary["models"]) == 5
    assert summary["best_model_name"] in {m["model_name"] for m in summary["models"]}

    df_cv = pd.read_csv(cv_csv)
    assert len(df_cv) == 5
    assert (df_cv["val_roc_auc"] > 0.70).all()
    assert (df_cv["val_pr_auc"] > 0.40).all()
    assert (df_cv["val_brier_score"] < 0.25).all()


def test_saved_models_load_and_predict_valid_probabilities() -> None:
    """Verify every saved model artifact predicts valid probabilities in [0, 1] summing to 1."""
    _, val_df, _ = load_processed_splits()
    X_val_sample = val_df.drop(columns=[TARGET_COLUMN]).head(50)

    expected_models = [
        "logistic_regression_baseline.joblib",
        "logistic_regression_balanced.joblib",
        "random_forest.joblib",
        "xgboost_tuned.joblib",
        "xgboost_calibrated.joblib",
        "best_model.joblib",
    ]
    models_dir = resolve_project_path("models")
    for fname in expected_models:
        model_path = models_dir / fname
        assert model_path.exists(), f"Missing model artifact: {model_path}"
        model = joblib.load(model_path)
        probs = model.predict_proba(X_val_sample)
        assert probs.shape == (50, 2)
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(50), atol=1e-6)


def test_best_model_deterministic_inference() -> None:
    """Verify repeated inference calls on best_model.joblib produce identical predictions."""
    _, val_df, _ = load_processed_splits()
    X_val_sample = val_df.drop(columns=[TARGET_COLUMN]).head(25)
    model = joblib.load(resolve_project_path("models/best_model.joblib"))
    probs_1 = model.predict_proba(X_val_sample)[:, 1]
    probs_2 = model.predict_proba(X_val_sample)[:, 1]
    np.testing.assert_allclose(probs_1, probs_2, atol=0.0)


def test_compute_classification_metrics_handles_perfect_and_edge_cases() -> None:
    """Unit test metric calculation helper on synthetic predictions."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    metrics = compute_classification_metrics(y_true, y_prob, threshold=0.50)
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0
    assert metrics["accuracy_at_0_5"] == 1.0
    assert metrics["f1_at_0_5"] == 1.0
    assert metrics["brier_score"] < 0.05
