"""Interactive Streamlit application for Credit Risk Prediction & Explainable AI."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import resolve_project_path
from src.predict import PRESET_PROFILES, load_inference_artifacts, predict_and_explain

st.set_page_config(
    page_title="Credit Risk Prediction & Explainable AI",
    page_icon="📊",
    layout="wide",
)

PAY_STATUS_OPTIONS: dict[int, str] = {
    -2: "-2: No consumption / inactive",
    -1: "-1: Paid duly in full",
    0: "0: Revolving credit / min due",
    1: "1: 1 month payment delay",
    2: "2: 2 months payment delay",
    3: "3: 3 months payment delay",
    4: "4: 4 months payment delay",
    5: "5: 5 months payment delay",
    6: "6: 6 months payment delay",
    7: "7: 7 months payment delay",
    8: "8: 8+ months payment delay",
}

SEX_OPTIONS = {1: "Male (1)", 2: "Female (2)"}
EDUCATION_OPTIONS = {
    1: "Graduate School (1)",
    2: "University (2)",
    3: "High School (3)",
    4: "Others (4)",
}
MARRIAGE_OPTIONS = {
    1: "Married (1)",
    2: "Single (2)",
    3: "Others (3)",
}


def _render_local_shap_chart(contrib_df: pd.DataFrame) -> plt.Figure:
    """Create a horizontal bar chart for local SHAP contributions."""
    ordered = contrib_df.iloc[::-1]
    colors = ["#d95f02" if v > 0 else "#2b7bba" for v in ordered["shap_value"]]
    labels = [f"{row.feature} ({row.feature_value:.2f})" for row in ordered.itertuples()]

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.barh(labels, ordered["shap_value"], color=colors)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_xlabel("SHAP Contribution to Default Log-Odds (+ Increases Risk, - Decreases Risk)")
    ax.set_title("Top 10 Local Feature Drivers for This Applicant")
    fig.tight_layout()
    return fig


def main() -> None:
    """Render the multi-tab Credit Risk & Explainable AI Streamlit app."""
    _, registry = load_inference_artifacts()
    thresholds = registry.get("recommended_thresholds", {})

    st.title("Credit Risk Prediction & Explainable AI")
    st.caption(
        "End-to-end portfolio ML system trained on the UCI Default of Credit Card Clients dataset "
        "(30,000 historical Taiwan client records, April–September 2005)."
    )
    st.warning(
        "**Educational & Portfolio Disclaimer:** This application demonstrates reproducible tabular ML "
        "and SHAP explainability on a 2005 historical benchmark dataset. It is **not** a production-ready "
        "lending system and must not be used for real-world credit underwriting."
    )

    # Sidebar: Presets & Policy Threshold Selection
    st.sidebar.header("Simulation & Policy Controls")
    preset_choice = st.sidebar.selectbox(
        "Load Sample Applicant Profile",
        options=list(PRESET_PROFILES.keys()),
        index=1,
    )
    base_profile = dict(PRESET_PROFILES[preset_choice])

    policy_options = {
        f"F1-Optimal ({thresholds.get('f1_optimal', 0.30):.2f}) — Balanced": float(
            thresholds.get("f1_optimal", 0.30)
        ),
        f"Cost-Sensitive 5:1 ({thresholds.get('cost_sensitive', 0.15):.2f}) — High Recall": float(
            thresholds.get("cost_sensitive", 0.15)
        ),
        f"Youden's J ({thresholds.get('youden_j', 0.21):.2f})": float(
            thresholds.get("youden_j", 0.21)
        ),
        "Conservative Default (0.50)": 0.50,
        "Custom Threshold": -1.0,
    }
    policy_label = st.sidebar.selectbox("Decision Policy Threshold", options=list(policy_options.keys()), index=0)
    if policy_options[policy_label] < 0:
        active_threshold = st.sidebar.slider("Custom Probability Cutoff", 0.05, 0.90, 0.30, 0.01)
    else:
        active_threshold = policy_options[policy_label]

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Active Model:** `{registry.get('best_model_name', 'xgboost_tuned')}`")
    st.sidebar.markdown(f"**Active Cutoff:** `{active_threshold:.2f}`")

    tab_predict, tab_perf, tab_global = st.tabs(
        [
            "1. Applicant Risk Scoring & Local SHAP",
            "2. Model Comparison & Test Evaluation",
            "3. Global SHAP & Project Summary",
        ]
    )

    with tab_predict:
        st.subheader("Applicant Financial & Repayment Inputs")
        col_demo, col_pay_stat, col_bills, col_pays = st.columns(4)

        with col_demo:
            st.markdown("**Credit & Demographics**")
            limit_bal = st.number_input(
                "Credit Limit (LIMIT_BAL, NT$)",
                min_value=10000,
                max_value=2000000,
                value=int(base_profile["LIMIT_BAL"]),
                step=10000,
            )
            age = st.number_input("Age (AGE, years)", min_value=18, max_value=95, value=int(base_profile["AGE"]), step=1)
            sex = st.selectbox(
                "Gender (SEX)",
                options=list(SEX_OPTIONS.keys()),
                format_func=lambda k: SEX_OPTIONS[k],
                index=list(SEX_OPTIONS.keys()).index(int(base_profile["SEX"])),
            )
            education = st.selectbox(
                "Education (EDUCATION)",
                options=list(EDUCATION_OPTIONS.keys()),
                format_func=lambda k: EDUCATION_OPTIONS[k],
                index=list(EDUCATION_OPTIONS.keys()).index(int(base_profile["EDUCATION"])),
            )
            marriage = st.selectbox(
                "Marital Status (MARRIAGE)",
                options=list(MARRIAGE_OPTIONS.keys()),
                format_func=lambda k: MARRIAGE_OPTIONS[k],
                index=list(MARRIAGE_OPTIONS.keys()).index(int(base_profile["MARRIAGE"])),
            )

        pay_status_keys = list(PAY_STATUS_OPTIONS.keys())
        with col_pay_stat:
            st.markdown("**Repayment Status (Apr–Sep)**")
            pay_0 = st.selectbox("Sep (PAY_0)", pay_status_keys, format_func=lambda k: PAY_STATUS_OPTIONS[k], index=pay_status_keys.index(int(base_profile["PAY_0"])))
            pay_2 = st.selectbox("Aug (PAY_2)", pay_status_keys, format_func=lambda k: PAY_STATUS_OPTIONS[k], index=pay_status_keys.index(int(base_profile["PAY_2"])))
            pay_3 = st.selectbox("Jul (PAY_3)", pay_status_keys, format_func=lambda k: PAY_STATUS_OPTIONS[k], index=pay_status_keys.index(int(base_profile["PAY_3"])))
            pay_4 = st.selectbox("Jun (PAY_4)", pay_status_keys, format_func=lambda k: PAY_STATUS_OPTIONS[k], index=pay_status_keys.index(int(base_profile["PAY_4"])))
            pay_5 = st.selectbox("May (PAY_5)", pay_status_keys, format_func=lambda k: PAY_STATUS_OPTIONS[k], index=pay_status_keys.index(int(base_profile["PAY_5"])))
            pay_6 = st.selectbox("Apr (PAY_6)", pay_status_keys, format_func=lambda k: PAY_STATUS_OPTIONS[k], index=pay_status_keys.index(int(base_profile["PAY_6"])))

        with col_bills:
            st.markdown("**Bill Statements (NT$)**")
            bill_1 = st.number_input("Sep Bill (BILL_AMT1)", value=int(base_profile["BILL_AMT1"]), step=1000)
            bill_2 = st.number_input("Aug Bill (BILL_AMT2)", value=int(base_profile["BILL_AMT2"]), step=1000)
            bill_3 = st.number_input("Jul Bill (BILL_AMT3)", value=int(base_profile["BILL_AMT3"]), step=1000)
            bill_4 = st.number_input("Jun Bill (BILL_AMT4)", value=int(base_profile["BILL_AMT4"]), step=1000)
            bill_5 = st.number_input("May Bill (BILL_AMT5)", value=int(base_profile["BILL_AMT5"]), step=1000)
            bill_6 = st.number_input("Apr Bill (BILL_AMT6)", value=int(base_profile["BILL_AMT6"]), step=1000)

        with col_pays:
            st.markdown("**Previous Payments (NT$)**")
            pamt_1 = st.number_input("Sep Paid (PAY_AMT1)", min_value=0, value=int(base_profile["PAY_AMT1"]), step=500)
            pamt_2 = st.number_input("Aug Paid (PAY_AMT2)", min_value=0, value=int(base_profile["PAY_AMT2"]), step=500)
            pamt_3 = st.number_input("Jul Paid (PAY_AMT3)", min_value=0, value=int(base_profile["PAY_AMT3"]), step=500)
            pamt_4 = st.number_input("Jun Paid (PAY_AMT4)", min_value=0, value=int(base_profile["PAY_AMT4"]), step=500)
            pamt_5 = st.number_input("May Paid (PAY_AMT5)", min_value=0, value=int(base_profile["PAY_AMT5"]), step=500)
            pamt_6 = st.number_input("Apr Paid (PAY_AMT6)", min_value=0, value=int(base_profile["PAY_AMT6"]), step=500)

        applicant_payload = {
            "LIMIT_BAL": limit_bal,
            "SEX": sex,
            "EDUCATION": education,
            "MARRIAGE": marriage,
            "AGE": age,
            "PAY_0": pay_0,
            "PAY_2": pay_2,
            "PAY_3": pay_3,
            "PAY_4": pay_4,
            "PAY_5": pay_5,
            "PAY_6": pay_6,
            "BILL_AMT1": bill_1,
            "BILL_AMT2": bill_2,
            "BILL_AMT3": bill_3,
            "BILL_AMT4": bill_4,
            "BILL_AMT5": bill_5,
            "BILL_AMT6": bill_6,
            "PAY_AMT1": pamt_1,
            "PAY_AMT2": pamt_2,
            "PAY_AMT3": pamt_3,
            "PAY_AMT4": pamt_4,
            "PAY_AMT5": pamt_5,
            "PAY_AMT6": pamt_6,
        }

        result = predict_and_explain(applicant_payload, threshold=active_threshold, top_k=10)

        st.markdown("---")
        st.subheader("Prediction & Risk Summary")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted Default Probability", f"{result['predicted_probability']:.2%}")
        m2.metric("Policy Decision", result["decision_label"])
        m3.metric("Illustrative Risk Tier", result["risk_tier"])
        m4.metric("Active Cutoff", f"{result['threshold']:.2f}")

        snap = result["engineered_snapshot"]
        st.caption(
            f"Engineered Behavioral Snapshot — Sept Utilization: **{snap['utilization_sep']:.1%}** | "
            f"6M Mean Utilization: **{snap['utilization_mean_6m']:.1%}** | "
            f"Months Delayed: **{snap['months_delayed']}** | "
            f"Max Delay: **{snap['max_delinquency']}** | "
            f"6M Pay/Bill Ratio: **{snap['pay_to_bill_ratio_6m']:.2f}**"
        )

        col_chart, col_table = st.columns([1.3, 1.0])
        with col_chart:
            fig = _render_local_shap_chart(result["top_contributions"])
            st.pyplot(fig)
            plt.close(fig)
        with col_table:
            st.markdown("**Top 10 Local SHAP Contributions**")
            display_df = result["top_contributions"][["feature", "feature_value", "shap_value"]].copy()
            display_df["shap_value"] = display_df["shap_value"].round(4)
            st.dataframe(display_df, use_container_width=True, hide_index=True)

    with tab_perf:
        st.subheader("Model Benchmark & Locked Test Set Evaluation (`n = 4,502`)")
        cv_path = resolve_project_path("reports/metrics/phase4_cv_results.csv")
        eval_path = resolve_project_path("reports/metrics/phase5_evaluation_summary.json")

        if cv_path.exists():
            st.markdown("**Phase 4 Cross-Validation & Validation Comparison**")
            st.dataframe(pd.read_csv(cv_path), use_container_width=True, hide_index=True)

        if eval_path.exists():
            with eval_path.open("r", encoding="utf-8") as handle:
                eval_data = json.load(handle)
            st.markdown("**Phase 5 Locked Test Set Evaluation Across Threshold Policies (`xgboost_tuned`)**")
            test_tbl = pd.DataFrame(eval_data["best_model_test_evaluation"]).T
            st.dataframe(test_tbl.drop(columns=["confusion_matrix"]), use_container_width=True)

            st.markdown("**Test Risk Decile Calibration & Lift**")
            st.dataframe(pd.DataFrame(eval_data["test_risk_deciles"]), use_container_width=True, hide_index=True)

        fig_dir = resolve_project_path("reports/figures")
        c1, c2 = st.columns(2)
        if (fig_dir / "08_phase5_roc_pr_calibration_test.png").exists():
            c1.image(str(fig_dir / "08_phase5_roc_pr_calibration_test.png"), caption="Test ROC, PR & Calibration Curves")
        if (fig_dir / "09_phase5_threshold_and_confusion_matrix.png").exists():
            c2.image(str(fig_dir / "09_phase5_threshold_and_confusion_matrix.png"), caption="Threshold Optimization & Confusion Matrices")

    with tab_global:
        st.subheader("Global SHAP Explainability (`xgboost_tuned` on Locked Test Set)")
        shap_csv = resolve_project_path("reports/metrics/phase5_shap_global_importance.csv")
        if shap_csv.exists():
            st.dataframe(pd.read_csv(shap_csv).head(15), use_container_width=True, hide_index=True)

        fig_dir = resolve_project_path("reports/figures")
        g1, g2 = st.columns(2)
        if (fig_dir / "10_phase5_shap_global_summary.png").exists():
            g1.image(str(fig_dir / "10_phase5_shap_global_summary.png"), caption="Global SHAP Beeswarm Summary")
        if (fig_dir / "11_phase5_shap_global_bar.png").exists():
            g2.image(str(fig_dir / "11_phase5_shap_global_bar.png"), caption="Global Mean |SHAP| Feature Importance")


if __name__ == "__main__":
    main()
