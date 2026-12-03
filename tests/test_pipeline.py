"""Unit and mathematical invariant tests for the Credit Risk & Causal Pricing Engine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from credit_risk.causal_pricing import (
    estimate_structural_profit_uplift,
    evaluate_pricing_policies,
)
from credit_risk.conformal_uncertainty import evaluate_conformal_under_shift
from credit_risk.data_generator import FEATURE_COLS, MONOTONIC_CONSTRAINTS, generate_credit_dataset
from credit_risk.governance_sr117 import (
    compute_psi,
    generate_ecoa_adverse_action_codes,
    verify_monotonicity,
)
from credit_risk.reject_inference import (
    evaluate_reject_inference_classifiers,
    fit_reject_inference_classifiers,
)
from credit_risk.sql_analytics import run_sql_diagnostics
from credit_risk.survival_ecl import fit_discrete_survival_model, run_ifrs9_stress_scenarios


@pytest.fixture(scope="module")
def credit_bundle():
    return generate_credit_dataset(n_applicants=4000, seed=123)


def test_duckdb_oracle_sql_queries_execute(credit_bundle):
    sql_dir = Path(__file__).resolve().parents[1] / "sql"
    # Filter to oracle SQL files only
    con_tables = {}
    import duckdb
    con = duckdb.connect(":memory:")
    con.register("applications", credit_bundle.applications)
    con.register("loan_panel", credit_bundle.loan_panel)
    for sql_file in sorted(sql_dir.glob("0*.sql")):
        df = con.execute(sql_file.read_text(encoding="utf-8")).df()
        assert len(df) > 0, f"{sql_file.name} returned empty table"
        con_tables[sql_file.stem] = df
    con.close()
    assert len(con_tables) == 4


def test_monotonicity_and_ecoa_reason_codes(credit_bundle):
    apps = credit_bundle.applications
    train_df = apps.iloc[:3000]
    test_df = apps.iloc[3000:]

    models = fit_reject_inference_classifiers(
        train_df=train_df,
        feature_cols=FEATURE_COLS,
        observed_mask_col="funded",
        target_col="oracle_default_12m",
        monotonic_cst=MONOTONIC_CONSTRAINTS,
    )
    audit = verify_monotonicity(
        model=models.ipw_model,
        X_sample=test_df,
        feature_cols=FEATURE_COLS,
        monotonic_cst=MONOTONIC_CONSTRAINTS,
        is_classifier=True,
    )
    assert int(audit["violations_out_of_300"].sum()) == 0

    eval_df = evaluate_reject_inference_classifiers(
        models=models,
        test_df=test_df,
        true_target_col="oracle_default_12m",
        observed_mask_col="funded",
    )
    full_ttd = eval_df[eval_df["population_slice"] == "Full_TTD_Population"]
    assert (full_ttd["roc_auc"] > 0.72).all()

    # Adverse action codes return concrete top drivers for a high-risk declined applicant
    ref_med = train_df[train_df["funded"] == 1][FEATURE_COLS].median()
    risky_row = test_df.sort_values("dti_ratio", ascending=False).iloc[0]
    reasons = generate_ecoa_adverse_action_codes(
        model=models.ipw_model,
        applicant_row=risky_row,
        reference_medians=ref_med,
        feature_cols=FEATURE_COLS,
        reason_labels={c: c for c in FEATURE_COLS},
        is_classifier=True,
    )
    assert len(reasons) >= 1
    assert reasons[0][1] > 0


def test_conformal_coverage_and_aci_recovery():
    rng = np.random.default_rng(7)
    y_cal = rng.normal(0.0, 1.0, size=1500)
    pred_cal = np.zeros_like(y_cal)
    y_id = rng.normal(0.0, 1.0, size=1500)
    pred_id = np.zeros_like(y_id)
    # Introduce severe scale & location shift Out-of-Time
    y_oot = rng.normal(0.8, 1.7, size=3000)
    pred_oot = np.zeros_like(y_oot)

    summary, _ = evaluate_conformal_under_shift(
        y_cal=y_cal,
        pred_cal=pred_cal,
        y_id=y_id,
        pred_id=pred_id,
        y_oot=y_oot,
        pred_oot=pred_oot,
        alpha=0.10,
    )
    assert 0.87 <= summary.id_empirical_coverage <= 0.93
    assert summary.oot_adaptive_coverage > summary.oot_static_coverage + 0.10
    assert summary.oot_adaptive_coverage >= 0.85


def test_causal_dr_learner_beats_blanket_discount(credit_bundle):
    apps = credit_bundle.applications
    approved = apps[apps["approved"] == 1].copy()
    approved["offer_realized_profit"] = approved["realized_profit"].fillna(0.0)
    approved["is_direct_web"] = (approved["channel"] == "direct_web").astype(int)
    approved["is_partner_mkt"] = (approved["channel"] == "partner_marketplace").astype(int)
    approved["is_branch"] = (approved["channel"] == "branch").astype(int)
    tr = approved.iloc[:1600]
    te = approved.iloc[1600:]
    feats = FEATURE_COLS + [
        "requested_loan_amount",
        "base_apr",
        "is_direct_web",
        "is_partner_mkt",
        "is_branch",
    ]

    cate_profit, _, _ = estimate_structural_profit_uplift(tr, te, feats)
    policy_df, _ = evaluate_pricing_policies(te, cate_profit)
    dr_profit = float(
        policy_df.loc[policy_df["policy"] == "4_Causal_DR_Learner_Policy", "incremental_profit_per_approved_usd"].iloc[0]
    )
    blanket_profit = float(
        policy_df.loc[policy_df["policy"] == "2_Blanket_Rate_Cut_All", "incremental_profit_per_approved_usd"].iloc[0]
    )
    assert dr_profit > blanket_profit
    assert dr_profit > 0.0


def test_survival_ecl_increases_under_macro_stress(credit_bundle):
    surv_feats = [c for c in FEATURE_COLS if c != "macro_unemployment"]
    model = fit_discrete_survival_model(credit_bundle.applications, credit_bundle.loan_panel, surv_feats)
    book = credit_bundle.applications[credit_bundle.applications["funded"] == 1].iloc[:500]
    stress_df, _ = run_ifrs9_stress_scenarios(model, book)
    ecl_vals = stress_df["stage2_ecl_lifetime_mm"].to_numpy()
    assert ecl_vals[2] > ecl_vals[1] > ecl_vals[0]


def test_psi_detects_shift():
    rng = np.random.default_rng(42)
    base = rng.normal(0.0, 1.0, size=2000)
    same = rng.normal(0.0, 1.0, size=2000)
    shifted = rng.normal(1.2, 1.0, size=2000)
    assert compute_psi(base, same) < 0.05
    assert compute_psi(base, shifted) > 0.25
