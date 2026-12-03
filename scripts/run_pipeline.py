"""End-to-end reproducible runner for the Credit Risk, Reject Inference & Causal Pricing Engine.

Executes two complementary tracks:
- Track A (Real ~40M-Row CFPB HMDA 2022-2024 + FRED Macro): Out-of-core DuckDB lakehouse SQL,
  Monotonic Reject Inference, Out-of-Time Adaptive Conformal Prediction across the 2022->2024
  rate shock, SR 11-7 PSI drift, ECOA Adverse Action Reason Codes & Fair Lending audit.
- Track B (Counterfactual Credit Lifecycle Oracle): Ground-truth validation of Reject Inference
  bias recovery on unobserved declines, Cross-Fitted Double ML (DR-Learner) Causal Pricing,
  and 36-month Discrete-Time Survival Analysis & CCAR IFRS-9 Lifetime ECL Stress Testing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credit_risk.causal_pricing import (
    estimate_structural_profit_uplift,
    evaluate_pricing_policies,
    fit_dr_learner,
)
from credit_risk.data_generator import FEATURE_COLS, MONOTONIC_CONSTRAINTS, generate_credit_dataset
from credit_risk.hmda_pipeline import run_hmda_empirical_suite
from credit_risk.reject_inference import (
    evaluate_reject_inference_classifiers,
    fit_reject_inference_classifiers,
)
from credit_risk.reporting import (
    plot_causal_pricing_and_survival,
    plot_conformal_regime_shift,
    plot_hmda_macro_regime_shift,
    plot_reject_inference_and_fairness,
)
from credit_risk.sql_analytics import run_sql_diagnostics
from credit_risk.survival_ecl import fit_discrete_survival_model, run_ifrs9_stress_scenarios


def run_oracle_track(n_applicants: int, sql_dir: Path) -> dict:
    """Run Counterfactual Credit Lifecycle Oracle track (Reject Inference, Causal Pricing, Survival ECL)."""
    bundle = generate_credit_dataset(n_applicants=n_applicants, seed=42)
    apps = bundle.applications
    panel = bundle.loan_panel

    # Execute synthetic lifecycle DuckDB SQL scripts (01..04)
    oracle_sql = {
        k: v
        for k, v in run_sql_diagnostics(apps, panel, sql_dir).items()
        if not k.startswith("hmda_")
    }

    # Train/Test split by origination month (months 0-17 train, 18-23 Out-of-Time test)
    train_df = apps[apps["origination_month"] < 18].copy()
    test_df = apps[apps["origination_month"] >= 18].copy()

    # 1. Reject Inference (Naive vs IPW vs Fuzzy Parceling) audited on true oracle outcomes
    ri_models = fit_reject_inference_classifiers(
        train_df=train_df,
        feature_cols=FEATURE_COLS,
        observed_mask_col="funded",
        target_col="oracle_default_12m",
        monotonic_cst=MONOTONIC_CONSTRAINTS,
        reject_risk_uplift=1.22,
    )
    oracle_ri_eval = evaluate_reject_inference_classifiers(
        models=ri_models,
        test_df=test_df,
        true_target_col="oracle_default_12m",
        observed_mask_col="funded",
    )

    # 2. Causal Pricing (Decomposed Structural Double ML / DR-Learner) on Approved Offers
    approved_train = train_df[train_df["approved"] == 1].copy()
    approved_test = test_df[test_df["approved"] == 1].copy()
    for frame in (approved_train, approved_test):
        frame["offer_realized_profit"] = frame["realized_profit"].fillna(0.0)
        frame["is_direct_web"] = (frame["channel"] == "direct_web").astype(int)
        frame["is_partner_mkt"] = (frame["channel"] == "partner_marketplace").astype(int)
        frame["is_branch"] = (frame["channel"] == "branch").astype(int)

    pricing_features = FEATURE_COLS + [
        "requested_loan_amount",
        "base_apr",
        "is_direct_web",
        "is_partner_mkt",
        "is_branch",
    ]
    dr_profit = fit_dr_learner(
        train_df=approved_train,
        test_df=approved_test,
        feature_cols=pricing_features,
        treatment_col="rate_cut_offer",
        outcome_col="offer_realized_profit",
        is_binary_outcome=False,
    )
    cate_profit_structural, dr_takeup, dr_pd = estimate_structural_profit_uplift(
        approved_train=approved_train,
        approved_test=approved_test,
        feature_cols=pricing_features,
    )
    policy_eval, causal_diag = evaluate_pricing_policies(
        test_approved=approved_test,
        cate_profit_hat=cate_profit_structural,
    )
    causal_diag["dr_pd_ate_pp"] = round(100.0 * dr_pd.ate_dr, 2)

    # 3. 36-Month Discrete-Time Survival Analysis & IFRS-9 CCAR Macro Stress Scenarios
    surv_features = [c for c in FEATURE_COLS if c != "macro_unemployment"]
    surv_model = fit_discrete_survival_model(apps, panel, feature_cols=surv_features)
    active_book = test_df[test_df["funded"] == 1].copy()
    stress_table, stress_curves = run_ifrs9_stress_scenarios(surv_model, active_book)

    return {
        "n_applicants": n_applicants,
        "n_panel_rows": int(len(panel)),
        "oracle_sql": oracle_sql,
        "oracle_ri_eval": oracle_ri_eval,
        "dr_profit_ate": dr_profit.ate_dr,
        "dr_profit_se": dr_profit.ate_se,
        "naive_profit_diff": dr_profit.naive_diff_in_means,
        "dr_takeup_ate_pp": round(100.0 * dr_takeup.ate_dr, 2),
        "policy_eval": policy_eval,
        "causal_diag": causal_diag,
        "stress_table": stress_table,
        "stress_curves": stress_curves,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Credit Risk & Causal Pricing pipeline.")
    parser.add_argument("--n-applicants", type=int, default=16000)
    parser.add_argument("--hmda-sample-per-year", type=int, default=80000)
    parser.add_argument("--skip-hmda", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()

    sql_dir = ROOT / "sql"
    out_dir = ROOT / "outputs"
    tables_dir = out_dir / "tables"
    charts_dir = out_dir / "charts"
    tables_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    summary: dict = {}

    # Track B: Counterfactual Credit Lifecycle Oracle (always runs)
    print("\n[1/2] Running Counterfactual Credit Lifecycle Oracle (Reject Inference, Double ML, Survival ECL)...")
    oracle = run_oracle_track(n_applicants=args.n_applicants, sql_dir=sql_dir)
    oracle["oracle_ri_eval"].to_csv(tables_dir / "oracle_reject_inference.csv", index=False)
    oracle["policy_eval"].to_csv(tables_dir / "causal_pricing_policies.csv", index=False)
    oracle["stress_table"].to_csv(tables_dir / "ifrs9_survival_stress.csv", index=False)
    for k, df_sql in oracle["oracle_sql"].items():
        df_sql.to_csv(tables_dir / f"oracle_{k}.csv", index=False)

    summary["oracle_track"] = {
        "n_applicants": oracle["n_applicants"],
        "n_panel_rows": oracle["n_panel_rows"],
        "dr_profit_ate_usd": oracle["dr_profit_ate"],
        "dr_profit_se_usd": oracle["dr_profit_se"],
        "naive_profit_diff_usd": oracle["naive_profit_diff"],
        "dr_takeup_ate_pp": oracle["dr_takeup_ate_pp"],
        "causal_diagnostics": oracle["causal_diag"],
        "reject_inference": oracle["oracle_ri_eval"].to_dict(orient="records"),
        "pricing_policies": oracle["policy_eval"].to_dict(orient="records"),
        "ifrs9_stress": oracle["stress_table"].to_dict(orient="records"),
    }
    print("  -> Oracle Reject Inference:")
    print(oracle["oracle_ri_eval"].to_string(index=False))
    print("\n  -> Causal DR-Learner Pricing Policies:")
    print(oracle["policy_eval"].to_string(index=False))
    print("\n  -> IFRS-9 Survival Stress Scenarios:")
    print(oracle["stress_table"].to_string(index=False))

    # Track A: Real ~40M-Row CFPB HMDA + FRED Empirical Engine
    proc_dir = ROOT / "data" / "processed"
    raw_dir = ROOT / "data" / "raw"
    has_hmda = (not args.skip_hmda) and any(proc_dir.glob("hmda_*.parquet"))
    hmda = None
    if has_hmda:
        print("\n[2/2] Running Real ~40M-Row CFPB HMDA (2022-2024) + FRED Empirical Engine...")
        hmda = run_hmda_empirical_suite(
            processed_dir=proc_dir,
            raw_dir=raw_dir,
            sql_dir=sql_dir,
            sample_per_year=args.hmda_sample_per_year,
        )
        for k, df_sql in hmda["sql_tables"].items():
            df_sql.to_csv(tables_dir / f"{k}.csv", index=False)
        hmda["hmda_ri_eval"].to_csv(tables_dir / "hmda_reject_inference.csv", index=False)
        hmda["psi_table"].to_csv(tables_dir / "hmda_sr117_psi_drift.csv", index=False)
        hmda["monotonic_audit"].to_csv(tables_dir / "hmda_sr117_monotonicity.csv", index=False)
        hmda["fair_lending_table"].to_csv(tables_dir / "hmda_ecoa_fair_lending.csv", index=False)
        if len(hmda["fred_macro"]) > 0:
            hmda["fred_macro"].to_csv(tables_dir / "fred_annual_macro.csv", index=False)

        summary["hmda_real_track"] = {
            "total_hmda_rows_queried": hmda["total_hmda_rows"],
            "modeling_sample_rows": hmda["sample_rows_modeled"],
            "fred_macro": hmda["fred_macro"].to_dict(orient="records"),
            "macro_funnel": hmda["sql_tables"]["hmda_01_macro_funnel_regime_shift"].to_dict(orient="records"),
            "dti_selection_bias": hmda["sql_tables"]["hmda_02_selection_bias_and_denial_reasons"].to_dict(orient="records"),
            "hmda_reject_inference": hmda["hmda_ri_eval"].to_dict(orient="records"),
            "spread_regression_oot": hmda["spread_comparison"],
            "conformal_shift": hmda["conformal_summary"].__dict__,
            "psi_drift": hmda["psi_table"].to_dict(orient="records"),
            "monotonic_violations_total": int(hmda["monotonic_audit"]["violations_out_of_300"].sum()),
            "ecoa_adverse_action_examples": hmda["ecoa_examples"],
            "fair_lending_oot": hmda["fair_lending_table"].to_dict(orient="records"),
        }
        print(f"  -> Queried {hmda['total_hmda_rows']:,} REAL CFPB HMDA rows via DuckDB!")
        print("\n  -> Macro Funnel (All US Mortgage Apps 2022-2024):")
        print(hmda["sql_tables"]["hmda_01_macro_funnel_regime_shift"].to_string(index=False))
        print("\n  -> Real HMDA Reject Inference (2023-2024 OOT):")
        print(hmda["hmda_ri_eval"].to_string(index=False))
        print("\n  -> Real Out-of-Time Conformal Prediction (2022 -> 2023-24 Shock):")
        print(hmda["conformal_summary"])
        print("\n  -> SR 11-7 PSI Drift (2022 vs 2024):")
        print(hmda["psi_table"].to_string(index=False))
        print("\n  -> Real ECOA Fair Lending Audit (2023-24 OOT):")
        print(hmda["fair_lending_table"].to_string(index=False))
    else:
        print("\n[2/2] HMDA Parquet files not present (or --skip-hmda set); skipped Track A.")

    if not args.skip_plots:
        plot_causal_pricing_and_survival(
            oracle["policy_eval"],
            oracle["stress_curves"],
            charts_dir / "03_causal_pricing_and_survival_stress.png",
        )
        if hmda is not None:
            plot_hmda_macro_regime_shift(
                hmda["sql_tables"]["hmda_01_macro_funnel_regime_shift"],
                hmda["sql_tables"]["hmda_02_selection_bias_and_denial_reasons"],
                charts_dir / "01_hmda_40m_macro_and_selection_bias.png",
            )
            plot_conformal_regime_shift(
                hmda["conformal_summary"],
                hmda["aci_trace"],
                charts_dir / "02_conformal_prediction_regime_shift.png",
            )
            plot_reject_inference_and_fairness(
                oracle["oracle_ri_eval"],
                hmda["fair_lending_table"],
                charts_dir / "04_reject_inference_and_ecoa_fairness.png",
            )

    (out_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[complete] Saved all outputs to {out_dir}")


if __name__ == "__main__":
    main()
