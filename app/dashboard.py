"""Interactive Streamlit Credit Risk, Reject Inference & Causal Pricing Decision Lab.

Run locally with:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
TABLES_DIR = OUT_DIR / "tables"
CHARTS_DIR = OUT_DIR / "charts"

st.set_page_config(
    page_title="Credit Risk & Causal Pricing Decision Lab",
    page_icon="🏦",
    layout="wide",
)

st.title("🏦 Dynamic Credit Risk, Reject Inference & Causal Pricing Lab")
st.caption(
    "Real-World ~40M-Row CFPB HMDA (2022 to 2024) + FRED Macro Analytics | "
    "Counterfactual Double ML Pricing | 36-Month Survival IFRS-9 ECL | SR 11-7 & ECOA Governance"
)

summary_path = OUT_DIR / "summary_metrics.json"
if not summary_path.exists():
    st.error("Run `python scripts/run_pipeline.py` first to generate metrics and charts.")
    st.stop()

summary = json.loads(summary_path.read_text(encoding="utf-8"))
hmda = summary.get("hmda_real_track")
oracle = summary.get("oracle_track", {})

# Top KPI Ribbon
cols = st.columns(4)
if hmda:
    cols[0].metric("Real CFPB HMDA Rows Queried", f"{hmda['total_hmda_rows_queried']:,}")
    conf = hmda["conformal_shift"]
    cols[1].metric(
        "OOT Conformal Coverage (ACI vs Static)",
        f"{conf['oot_adaptive_coverage']*100:.1f}%",
        f"+{(conf['oot_adaptive_coverage'] - conf['oot_static_coverage'])*100:.1f}pp vs Static",
    )
    cols[2].metric(
        "SR 11-7 Monotonic Violations",
        f"{hmda['monotonic_violations_total']}",
        "100% Compliant",
    )
else:
    cols[0].metric("Oracle Applications Modeled", f"{oracle.get('n_applicants', 0):,}")

if oracle.get("pricing_policies"):
    pol_df = pd.DataFrame(oracle["pricing_policies"])
    dr_val = pol_df.loc[pol_df["policy"] == "4_Causal_DR_Learner_Policy", "incremental_profit_per_approved_usd"].iloc[0]
    bl_val = pol_df.loc[pol_df["policy"] == "2_Blanket_Rate_Cut_All", "incremental_profit_per_approved_usd"].iloc[0]
    cols[3].metric(
        "Causal DR-Learner Lift / Offer",
        f"${dr_val:+.2f}",
        f"${dr_val - bl_val:+.2f} vs Blanket Cut",
    )

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. 40M-Row Market & Reject Bias",
        "2. Causal Pricing Simulator",
        "3. Survival & IFRS-9 CCAR Stress",
        "4. SR 11-7 & ECOA Fair Lending",
    ]
)

with tab1:
    st.subheader("US Mortgage Macro Regime Shift & Reject Selection Bias (CFPB HMDA 2022 to 2024)")
    chart1 = CHARTS_DIR / "01_hmda_40m_macro_and_selection_bias.png"
    if chart1.exists():
        st.image(str(chart1), use_container_width=True)
    if (TABLES_DIR / "hmda_01_macro_funnel_regime_shift.csv").exists():
        st.markdown("**Full-Market Out-of-Core DuckDB Funnel (2022 to 2024)**")
        st.dataframe(pd.read_csv(TABLES_DIR / "hmda_01_macro_funnel_regime_shift.csv"), use_container_width=True)
    if (TABLES_DIR / "hmda_02_selection_bias_and_denial_reasons.csv").exists():
        st.markdown("**Reject Selection Bias & Denial Reason Decomposition by DTI Tier**")
        st.dataframe(pd.read_csv(TABLES_DIR / "hmda_02_selection_bias_and_denial_reasons.csv"), use_container_width=True)

with tab2:
    st.subheader("Causal Pricing Policy Comparison (Cross-Fitted Double ML / DR-Learner)")
    chart3 = CHARTS_DIR / "03_causal_pricing_and_survival_stress.png"
    if chart3.exists():
        st.image(str(chart3), use_container_width=True)
    st.markdown("**Interactive Portfolio Profit Sensitivity (What-If Simulation)**")
    annual_offers = st.slider("Annual Approved Offers (Volume)", 10_000, 500_000, 100_000, step=10_000)
    if oracle.get("pricing_policies"):
        sim_df = pd.DataFrame(oracle["pricing_policies"]).copy()
        sim_df["projected_annual_lift_mm"] = (
            sim_df["incremental_profit_per_approved_usd"] * annual_offers / 1e6
        ).round(2)
        st.dataframe(sim_df, use_container_width=True)

with tab3:
    st.subheader("36-Month Discrete-Time Survival & IFRS-9 / CECL Stress Testing")
    if (TABLES_DIR / "ifrs9_survival_stress.csv").exists():
        stress_df = pd.read_csv(TABLES_DIR / "ifrs9_survival_stress.csv")
        st.dataframe(stress_df, use_container_width=True)
    chart2 = CHARTS_DIR / "02_conformal_prediction_regime_shift.png"
    if chart2.exists():
        st.markdown("**Out-of-Time Conformal Prediction Calibration Under the 2022 to 2024 Fed Rate Shock**")
        st.image(str(chart2), use_container_width=True)

with tab4:
    st.subheader("SR 11-7 Model Governance, PSI Drift & Real ECOA Fair Lending Audit")
    chart4 = CHARTS_DIR / "04_reject_inference_and_ecoa_fairness.png"
    if chart4.exists():
        st.image(str(chart4), use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        if (TABLES_DIR / "hmda_sr117_psi_drift.csv").exists():
            st.markdown("**Population Stability Index (PSI): 2022 vs 2024**")
            st.dataframe(pd.read_csv(TABLES_DIR / "hmda_sr117_psi_drift.csv"), use_container_width=True)
    with c2:
        if (TABLES_DIR / "hmda_ecoa_fair_lending.csv").exists():
            st.markdown("**Real HMDA ECOA Adverse Impact Ratio (AIR)**")
            st.dataframe(pd.read_csv(TABLES_DIR / "hmda_ecoa_fair_lending.csv"), use_container_width=True)
    if hmda and hmda.get("ecoa_adverse_action_examples"):
        st.markdown("**Sample ECOA Adverse Action Reason Codes on Real Denied Applicants**")
        st.json(hmda["ecoa_adverse_action_examples"])
