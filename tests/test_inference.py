"""Automated tests for Phase 6 inference service and Streamlit application."""

from __future__ import annotations

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.predict import (
    PRESET_PROFILES,
    load_inference_artifacts,
    predict_and_explain,
    validate_applicant_payload,
)
from src.preprocessing import load_processed_splits
from src.validate_data import TARGET_COLUMN


def test_validate_applicant_payload_rejects_invalid_inputs() -> None:
    """Verify schema and domain bounds validation on applicant payloads."""
    base = dict(PRESET_PROFILES["Low-Risk Client (Timely Payments, Low Utilization)"])

    missing = dict(base)
    missing.pop("LIMIT_BAL")
    with pytest.raises(ValueError, match="Missing required"):
        validate_applicant_payload(missing)

    bad_limit = dict(base, LIMIT_BAL=0)
    with pytest.raises(ValueError, match="LIMIT_BAL"):
        validate_applicant_payload(bad_limit)

    bad_age = dict(base, AGE=15)
    with pytest.raises(ValueError, match="AGE"):
        validate_applicant_payload(bad_age)

    bad_pay = dict(base, PAY_AMT1=-100)
    with pytest.raises(ValueError, match="PAY_AMT1"):
        validate_applicant_payload(bad_pay)


def test_preset_profiles_risk_ordering_and_shap() -> None:
    """Verify preset profiles produce sensible monotonic risk ordering and SHAP outputs."""
    low = predict_and_explain(PRESET_PROFILES["Low-Risk Client (Timely Payments, Low Utilization)"])
    mod = predict_and_explain(PRESET_PROFILES["Moderate-Risk Client (Revolving Balance, Minor Past Delay)"])
    high = predict_and_explain(PRESET_PROFILES["High-Risk Client (Recent Delinquency & High Utilization)"])

    assert 0.0 <= low["predicted_probability"] < mod["predicted_probability"] < high["predicted_probability"] <= 1.0
    assert low["predicted_label"] == 0
    assert high["predicted_label"] == 1
    assert len(high["top_contributions"]) == 10
    assert high["engineered_snapshot"]["months_delayed"] >= 3


def test_inference_matches_pipeline_predict_proba() -> None:
    """Verify `predict_and_explain` exactly matches serialized `best_model.joblib` predictions."""
    pipeline, _ = load_inference_artifacts()
    _, _, test_df = load_processed_splits()
    sample_rows = test_df.drop(columns=[TARGET_COLUMN]).head(5)
    expected_probs = pipeline.predict_proba(sample_rows)[:, 1]

    for i in range(5):
        payload = sample_rows.iloc[i].to_dict()
        result = predict_and_explain(payload, threshold=0.30)
        assert np.isclose(result["predicted_probability"], float(expected_probs[i]), atol=1e-6)


def test_streamlit_app_renders_cleanly_without_exceptions() -> None:
    """Smoke-test the full Streamlit app using Streamlit's headless AppTest runner."""
    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    assert not at.exception, f"Streamlit app raised exception(s): {at.exception}"
    assert len(at.metric) == 4
    assert len(at.tabs) == 3
