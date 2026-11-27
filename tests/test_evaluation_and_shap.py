"""Automated tests for Phase 5 threshold tuning, locked evaluation, and SHAP."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import load_config, resolve_project_path
from src.evaluate import optimize_thresholds_on_validation
from src.explain import explain_single_instance
from src.preprocessing import load_processed_splits
from src.validate_data import TARGET_COLUMN


def test_phase5_outputs_and_figures_exist() -> None:
    """Verify Phase 5 JSON, SHAP CSV, updated registry, and 5 figures exist."""
    config = load_config()
    eval_json = resolve_project_path(config["reports"]["phase5_metrics_json"])
    shap_csv = resolve_project_path(config["reports"]["phase5_shap_csv"])
    fig_dir = resolve_project_path(config["reports"]["figures_dir"])
    expected_figs = [
        "08_phase5_roc_pr_calibration_test.png",
        "09_phase5_threshold_and_confusion_matrix.png",
        "10_phase5_shap_global_summary.png",
        "11_phase5_shap_global_bar.png",
        "12_phase5_shap_local_waterfalls.png",
    ]
    assert eval_json.exists()
    assert shap_csv.exists()
    for fname in expected_figs:
        fpath = fig_dir / fname
        assert fpath.exists(), f"Missing Phase 5 figure: {fpath}"
        assert fpath.stat().st_size > 10_000

    with eval_json.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)
    assert summary["test_rows"] == 4502
    f1_eval = summary["best_model_test_evaluation"]["f1_optimal"]
    assert f1_eval["roc_auc"] > 0.75
    assert f1_eval["recall"] > summary["best_model_test_evaluation"]["default_0_50"]["recall"]

    shap_df = pd.read_csv(shap_csv)
    assert len(shap_df) == 42
    assert (shap_df["mean_abs_shap"] >= 0).all()


def test_threshold_optimizer_respects_cost_ratio() -> None:
    """Verify higher FN cost selects a lower or equal threshold than balanced F1 optimization."""
    y_val = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    probs = np.array([0.10, 0.20, 0.35, 0.45, 0.30, 0.55, 0.70, 0.90])
    selected, _ = optimize_thresholds_on_validation(y_val, probs, fn_cost=5.0, fp_cost=1.0)
    assert 0.05 <= selected["f1_optimal"]["threshold"] <= 0.95
    assert selected["cost_sensitive"]["threshold"] <= selected["f1_optimal"]["threshold"]


def test_shap_single_instance_additivity_property() -> None:
    """Verify TreeSHAP base_log_odds + sum(shap_values) matches model predicted probability."""
    pipeline = joblib.load(resolve_project_path("models/xgboost_tuned.joblib"))
    _, _, test_df = load_processed_splits()
    row_df = test_df.drop(columns=[TARGET_COLUMN]).iloc[[0]]

    explanation = explain_single_instance(pipeline, row_df, top_k=10)
    pred_prob = explanation["predicted_probability"]
    pred_log_odds = explanation["predicted_log_odds"]

    # Logistic sigmoid of SHAP log-odds sum must match predict_proba[:, 1]
    reconstructed_prob = float(1.0 / (1.0 + np.exp(-pred_log_odds)))
    assert np.isclose(reconstructed_prob, pred_prob, atol=1e-4)
    assert len(explanation["top_contributions"]) == 10
    assert np.isfinite(explanation["shap_vector"]).all()
