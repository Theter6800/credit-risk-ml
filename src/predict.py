"""Inference and single-client SHAP explanation service for Phase 6.

Loads the serialized `best_model.joblib` pipeline (`xgboost_tuned`) and
`model_registry.json`, validates incoming applicant payloads against the 23
expected raw semantic features, and returns calibrated probability estimates,
thresholded policy decisions, engineered indicators, and local SHAP drivers.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import resolve_project_path
from src.explain import explain_single_instance

REQUIRED_FEATURE_COLUMNS: list[str] = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]

PRESET_PROFILES: dict[str, dict[str, int | float]] = {
    "Low-Risk Client (Timely Payments, Low Utilization)": {
        "LIMIT_BAL": 300000,
        "SEX": 2,
        "EDUCATION": 1,
        "MARRIAGE": 1,
        "AGE": 36,
        "PAY_0": -1,
        "PAY_2": -1,
        "PAY_3": -1,
        "PAY_4": -1,
        "PAY_5": -1,
        "PAY_6": -1,
        "BILL_AMT1": 12000,
        "BILL_AMT2": 15000,
        "BILL_AMT3": 11000,
        "BILL_AMT4": 9500,
        "BILL_AMT5": 10200,
        "BILL_AMT6": 8400,
        "PAY_AMT1": 15000,
        "PAY_AMT2": 11000,
        "PAY_AMT3": 9500,
        "PAY_AMT4": 10200,
        "PAY_AMT5": 8400,
        "PAY_AMT6": 9000,
    },
    "Moderate-Risk Client (Revolving Balance, Minor Past Delay)": {
        "LIMIT_BAL": 100000,
        "SEX": 1,
        "EDUCATION": 2,
        "MARRIAGE": 2,
        "AGE": 29,
        "PAY_0": 0,
        "PAY_2": 0,
        "PAY_3": 1,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": 62000,
        "BILL_AMT2": 60500,
        "BILL_AMT3": 58000,
        "BILL_AMT4": 54000,
        "BILL_AMT5": 51000,
        "BILL_AMT6": 48000,
        "PAY_AMT1": 2500,
        "PAY_AMT2": 2200,
        "PAY_AMT3": 1500,
        "PAY_AMT4": 2000,
        "PAY_AMT5": 2000,
        "PAY_AMT6": 1800,
    },
    "High-Risk Client (Recent Delinquency & High Utilization)": {
        "LIMIT_BAL": 50000,
        "SEX": 1,
        "EDUCATION": 3,
        "MARRIAGE": 2,
        "AGE": 25,
        "PAY_0": 2,
        "PAY_2": 2,
        "PAY_3": 2,
        "PAY_4": 0,
        "PAY_5": 0,
        "PAY_6": 0,
        "BILL_AMT1": 49500,
        "BILL_AMT2": 48900,
        "BILL_AMT3": 47200,
        "BILL_AMT4": 46500,
        "BILL_AMT5": 45800,
        "BILL_AMT6": 45000,
        "PAY_AMT1": 0,
        "PAY_AMT2": 0,
        "PAY_AMT3": 1000,
        "PAY_AMT4": 1000,
        "PAY_AMT5": 1000,
        "PAY_AMT6": 500,
    },
}


@lru_cache(maxsize=2)
def load_inference_artifacts(models_dir: str = "models") -> tuple[Pipeline, dict[str, Any]]:
    """Load and cache the trained best pipeline and model registry metadata."""
    resolved_dir = resolve_project_path(models_dir)
    registry_path = resolved_dir / "model_registry.json"
    with registry_path.open("r", encoding="utf-8") as handle:
        registry = json.load(handle)

    model_file = registry.get("best_model_file", "best_model.joblib")
    pipeline: Pipeline = joblib.load(resolved_dir / model_file)
    return pipeline, registry


def validate_applicant_payload(payload: dict[str, int | float]) -> pd.DataFrame:
    """Validate single-applicant dictionary and return an ordered 1-row DataFrame."""
    missing = [col for col in REQUIRED_FEATURE_COLUMNS if col not in payload]
    if missing:
        raise ValueError(f"Missing required applicant feature(s): {missing}")

    clean_row: dict[str, float] = {}
    for col in REQUIRED_FEATURE_COLUMNS:
        val = float(payload[col])
        if not np.isfinite(val):
            raise ValueError(f"Feature '{col}' must be finite, got {payload[col]}.")
        clean_row[col] = val

    if clean_row["LIMIT_BAL"] <= 0:
        raise ValueError("LIMIT_BAL must be strictly positive.")
    if clean_row["AGE"] < 18 or clean_row["AGE"] > 100:
        raise ValueError("AGE must be between 18 and 100.")
    for col in [f"PAY_AMT{i}" for i in range(1, 7)]:
        if clean_row[col] < 0:
            raise ValueError(f"{col} cannot be negative.")

    return pd.DataFrame([clean_row], columns=REQUIRED_FEATURE_COLUMNS)


def assign_risk_tier(probability: float) -> str:
    """Assign an illustrative risk band from predicted default probability."""
    if probability < 0.15:
        return "Low Risk"
    if probability < 0.30:
        return "Moderate Risk"
    if probability < 0.50:
        return "Elevated Risk"
    return "High Risk"


def predict_and_explain(
    payload: dict[str, int | float],
    threshold: float | None = None,
    top_k: int = 10,
    models_dir: str = "models",
) -> dict[str, Any]:
    """Run end-to-end prediction, risk tiering, and local TreeSHAP explanation."""
    if threshold is not None and not (0.0 < threshold < 1.0):
        raise ValueError(f"Threshold must lie in (0, 1), got {threshold}.")

    pipeline, registry = load_inference_artifacts(models_dir)
    active_threshold = (
        float(threshold)
        if threshold is not None
        else float(registry.get("recommended_thresholds", {}).get("f1_optimal", 0.30))
    )

    row_df = validate_applicant_payload(payload)
    explanation = explain_single_instance(pipeline, row_df, top_k=top_k)
    prob = float(explanation["predicted_probability"])
    flagged = prob >= active_threshold

    engineered_row = pipeline.named_steps["preprocessor"].named_steps["feature_engineer"].transform(row_df).iloc[0]

    return {
        "predicted_probability": prob,
        "threshold": active_threshold,
        "predicted_label": int(flagged),
        "decision_label": "Flagged for High Default Risk" if flagged else "Below Default Risk Cutoff",
        "risk_tier": assign_risk_tier(prob),
        "base_log_odds": explanation["base_log_odds"],
        "predicted_log_odds": explanation["predicted_log_odds"],
        "top_contributions": explanation["top_contributions"],
        "engineered_snapshot": {
            "utilization_sep": round(float(engineered_row["utilization_sep"]), 4),
            "utilization_mean_6m": round(float(engineered_row["utilization_mean_6m"]), 4),
            "months_delayed": int(engineered_row["months_delayed"]),
            "max_delinquency": int(engineered_row["max_delinquency"]),
            "pay_to_bill_ratio_6m": round(float(engineered_row["pay_to_bill_ratio_6m"]), 4),
        },
        "model_name": registry.get("best_model_name", "xgboost_tuned"),
    }
