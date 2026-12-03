"""Real-World ~40M-Row CFPB HMDA (2022-2024) + FRED Macro Analytics & Modeling Engine.

Queries all ~40 million real US mortgage applications out-of-core via DuckDB Parquet,
then builds deterministic stratified train (2022), calibration (2022), and Out-of-Time
test cohorts (2023-2024) to run:
1. Out-of-core DuckDB warehouse diagnostics across the full multi-year US mortgage market
2. Reject Inference (Naive Approved-Only vs IPW vs Fuzzy Parceling) on real credit spreads
3. Out-of-Time Split Conformal vs Adaptive Conformal Inference across the 2022->2024 rate shock
4. SR 11-7 PSI Drift, Monotonicity Verification, ECOA Adverse Action Codes & Fair Lending Audit
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from credit_risk.conformal_uncertainty import evaluate_conformal_under_shift
from credit_risk.governance_sr117 import (
    audit_fair_lending_disparate_impact,
    audit_feature_drift_psi,
    generate_ecoa_adverse_action_codes,
    verify_monotonicity,
)
from credit_risk.reject_inference import (
    compute_ece,
    compute_ks_statistic,
    fit_ipw_spread_regressor,
    fit_reject_inference_classifiers,
    regression_metrics,
)

HMDA_FEATURE_COLS = [
    "dti_pct",
    "cltv",
    "log_income",
    "log_loan_amount",
    "loan_to_income",
    "is_fha_va",
    "is_cashout_refi",
    "is_investment_prop",
    "is_non_conforming",
    "tract_to_msa_income_pct",
]

# Monotonic risk constraints for credit spread / high-risk spread (+1 higher => higher risk, -1 lower, 0 unconstrained)
HMDA_MONOTONIC_CST = [
    +1,  # dti_pct
    +1,  # cltv
    -1,  # log_income
    0,   # log_loan_amount
    +1,  # loan_to_income
    0,   # is_fha_va
    +1,  # is_cashout_refi
    +1,  # is_investment_prop
    0,   # is_non_conforming
    -1,  # tract_to_msa_income_pct
]

HMDA_REASON_LABELS = {
    "dti_pct": "Excessive Debt-to-Income (DTI) Ratio",
    "cltv": "High Combined Loan-to-Value (Collateral Leverage)",
    "log_income": "Insufficient Verified Borrower Income",
    "log_loan_amount": "Requested Loan Size Relative to Risk Tier",
    "loan_to_income": "Elevated Loan-to-Income Multiple",
    "is_fha_va": "Government-Insured Product Risk Tier",
    "is_cashout_refi": "Cash-Out Refinance Risk Profile",
    "is_investment_prop": "Non-Owner-Occupied / Investment Property Risk",
    "is_non_conforming": "Non-Conforming / Jumbo Loan Risk",
    "tract_to_msa_income_pct": "Local Market Economic / Collateral Profile",
}


def load_fred_annual_macro(raw_dir: Path) -> pd.DataFrame:
    """Parse downloaded FRED CSVs (UNRATE, MORTGAGE30US, FEDFUNDS) into annual averages."""
    series_map = {
        "fred_unrate.csv": "us_unemployment_pct",
        "fred_mortgage30.csv": "us_mortgage30_pct",
        "fred_fedfunds.csv": "us_fed_funds_pct",
    }
    frames = []
    for fname, col_name in series_map.items():
        path = raw_dir / fname
        if not path.exists():
            continue
        df = pd.read_csv(path)
        date_col = df.columns[0]
        val_col = df.columns[1]
        df["activity_year"] = pd.to_datetime(df[date_col], errors="coerce").dt.year
        df[col_name] = pd.to_numeric(df[val_col], errors="coerce")
        annual = df.groupby("activity_year", as_index=False)[col_name].mean()
        frames.append(annual)

    if not frames:
        return pd.DataFrame()
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on="activity_year", how="outer")
    return out[out["activity_year"].isin([2021, 2022, 2023, 2024, 2025])].round(3).reset_index(drop=True)


def run_hmda_sql_warehouse(parquet_glob: str, sql_dir: Path) -> Tuple[int, Dict[str, pd.DataFrame]]:
    """Run all hmda_*.sql queries out-of-core across the full multi-year Parquet lakehouse."""
    con = duckdb.connect(database=":memory:")
    con.execute("PRAGMA threads=4;")
    con.execute(f"CREATE VIEW hmda_all AS SELECT * FROM read_parquet('{parquet_glob}');")

    total_rows = int(con.execute("SELECT COUNT(*) FROM hmda_all").fetchone()[0])
    tables: Dict[str, pd.DataFrame] = {}
    for sql_file in sorted(sql_dir.glob("hmda_*.sql")):
        tables[sql_file.stem] = con.execute(sql_file.read_text(encoding="utf-8")).df()

    con.close()
    return total_rows, tables


def extract_hmda_modeling_sample(
    parquet_glob: str,
    sample_per_year: int = 80000,
) -> pd.DataFrame:
    """Deterministically sample clean first-lien consumer mortgage applications across 2022-2024.

    Uses DuckDB deterministic hash ordering over the full ~40M row dataset so sampling is
    100% reproducible, memory-safe, and balanced across macro years (2022, 2023, 2024).
    """
    con = duckdb.connect(database=":memory:")
    con.execute("PRAGMA threads=4;")
    query = f"""
    WITH clean AS (
        SELECT
            activity_year,
            lei,
            state_code,
            derived_race,
            derived_sex,
            applicant_age,
            action_taken,
            denial_reason_1,
            loan_type,
            loan_purpose,
            occupancy_type,
            conforming_loan_limit,
            loan_amount,
            property_value,
            annual_income,
            dti_pct,
            cltv,
            interest_rate,
            rate_spread,
            tract_to_msa_income_pct,
            CASE WHEN action_taken = 1 THEN 1 ELSE 0 END AS is_originated,
            CASE WHEN action_taken IN (1, 2) THEN 1 ELSE 0 END AS is_approved,
            CASE WHEN action_taken = 3 THEN 1 ELSE 0 END AS is_denied,
            CASE WHEN action_taken = 3 AND denial_reason_1 = 3 THEN 1 ELSE 0 END AS denied_credit_history,
            CASE WHEN action_taken = 1 AND rate_spread >= 1.5 THEN 1 ELSE 0 END AS high_spread_risk,
            LN(GREATEST(annual_income, 10000.0)) AS log_income,
            LN(GREATEST(loan_amount, 10000.0)) AS log_loan_amount,
            LEAST(loan_amount / GREATEST(annual_income, 10000.0), 15.0) AS loan_to_income,
            CASE WHEN loan_type IN (2, 3) THEN 1 ELSE 0 END AS is_fha_va,
            CASE WHEN loan_purpose = 32 THEN 1 ELSE 0 END AS is_cashout_refi,
            CASE WHEN occupancy_type = 3 THEN 1 ELSE 0 END AS is_investment_prop,
            CASE WHEN conforming_loan_limit = 'NC' THEN 1 ELSE 0 END AS is_non_conforming,
            HASH(
                CAST(activity_year AS VARCHAR) || '|' ||
                COALESCE(lei, '') || '|' ||
                COALESCE(state_code, '') || '|' ||
                CAST(loan_amount AS VARCHAR) || '|' ||
                CAST(annual_income AS VARCHAR) || '|' ||
                CAST(cltv AS VARCHAR) || '|' ||
                CAST(dti_pct AS VARCHAR)
            ) AS det_hash
        FROM read_parquet('{parquet_glob}')
        WHERE action_taken IN (1, 2, 3)
          AND lien_status = 1
          AND reverse_mortgage = 2
          AND open_end_loc = 2
          AND business_purpose = 2
          AND dti_pct BETWEEN 5 AND 75
          AND cltv BETWEEN 10 AND 125
          AND annual_income BETWEEN 15000 AND 1500000
          AND loan_amount BETWEEN 25000 AND 3000000
          AND tract_to_msa_income_pct BETWEEN 10 AND 300
          AND (action_taken != 1 OR (rate_spread BETWEEN -3.0 AND 8.0 AND interest_rate BETWEEN 2.0 AND 14.0))
          AND (
              HASH(
                  CAST(activity_year AS VARCHAR) || '|' ||
                  COALESCE(lei, '') || '|' ||
                  COALESCE(state_code, '') || '|' ||
                  CAST(loan_amount AS VARCHAR) || '|' ||
                  CAST(annual_income AS VARCHAR) || '|' ||
                  CAST(cltv AS VARCHAR) || '|' ||
                  CAST(dti_pct AS VARCHAR)
              ) % 40 = 0
          )
    ),
    ranked AS (
        SELECT *, ROW_NUMBER() OVER (PARTITION BY activity_year ORDER BY det_hash) AS rn
        FROM clean
    )
    SELECT * EXCLUDE (det_hash, rn)
    FROM ranked
    WHERE rn <= {int(sample_per_year)};
    """
    df = con.execute(query).df()
    con.close()
    return df


def run_hmda_empirical_suite(
    processed_dir: Path,
    raw_dir: Path,
    sql_dir: Path,
    sample_per_year: int = 80000,
) -> Dict[str, Any]:
    """Execute the full real-data HMDA + FRED empirical modeling & governance suite."""
    parquet_files = sorted(processed_dir.glob("hmda_*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No HMDA Parquet files found in {processed_dir}")

    parquet_glob = (processed_dir / "hmda_*.parquet").as_posix()
    total_rows, sql_tables = run_hmda_sql_warehouse(parquet_glob, sql_dir)
    fred_macro = load_fred_annual_macro(raw_dir)
    df = extract_hmda_modeling_sample(parquet_glob, sample_per_year=sample_per_year)

    # Split cleanly by time:
    # - 2022 -> 70% Train, 15% Calibration, 15% In-Distribution Test
    # - 2023 + 2024 -> Out-of-Time (OOT) Macro Rate-Shock Test
    df_2022 = df[df["activity_year"] == 2022].sample(frac=1.0, random_state=42).reset_index(drop=True)
    n22 = len(df_2022)
    n_tr = int(0.70 * n22)
    n_cal = int(0.85 * n22)

    train_2022 = df_2022.iloc[:n_tr].copy()
    cal_2022 = df_2022.iloc[n_tr:n_cal].copy()
    id_test_2022 = df_2022.iloc[n_cal:].copy()
    oot_2023_2024 = df[df["activity_year"].isin([2023, 2024])].sort_values("activity_year").reset_index(drop=True)

    # 1. Reject Inference on Real High-Risk Credit Spread (rate_spread >= 1.5%)
    # Observed ONLY on originated loans (is_originated == 1); censored on denied loans!
    ri_models = fit_reject_inference_classifiers(
        train_df=train_2022,
        feature_cols=HMDA_FEATURE_COLS,
        observed_mask_col="is_originated",
        target_col="high_spread_risk",
        monotonic_cst=HMDA_MONOTONIC_CST,
        reject_risk_uplift=1.25,
    )

    # Evaluate on originated OOT loans AND audit predicted risk separation on real DENIED loans!
    oot_orig = oot_2023_2024[oot_2023_2024["is_originated"] == 1].copy()
    oot_denied = oot_2023_2024[oot_2023_2024["is_denied"] == 1].copy()
    X_oot_orig = oot_orig[HMDA_FEATURE_COLS].to_numpy(dtype=float)
    y_oot_orig = oot_orig["high_spread_risk"].to_numpy(dtype=int)
    X_oot_denied = oot_denied[HMDA_FEATURE_COLS].to_numpy(dtype=float)
    denied_ch_mask = oot_denied["denied_credit_history"].to_numpy(dtype=int) == 1

    ri_rows = []
    for name, clf in [
        ("Naive_Originated_Only", ri_models.naive_model),
        ("IPW_Reject_Inference", ri_models.ipw_model),
        ("Fuzzy_Parceling_TTD", ri_models.fuzzy_model),
    ]:
        p_orig = clf.predict_proba(X_oot_orig)[:, 1]
        p_den = clf.predict_proba(X_oot_denied)[:, 1]
        auc = roc_auc_score(y_oot_orig, p_orig)
        ri_rows.append(
            {
                "model": name,
                "oot_originated_auc": round(float(auc), 4),
                "oot_originated_ks": round(compute_ks_statistic(y_oot_orig, p_orig), 4),
                "oot_originated_ece": round(compute_ece(y_oot_orig, p_orig), 4),
                "mean_pred_risk_originated_pct": round(100.0 * float(p_orig.mean()), 2),
                "mean_pred_risk_all_denied_pct": round(100.0 * float(p_den.mean()), 2),
                "mean_pred_risk_credit_history_denied_pct": round(
                    100.0 * float(p_den[denied_ch_mask].mean()), 2
                ),
            }
        )
    hmda_ri_eval = pd.DataFrame(ri_rows)

    # 2. Continuous Credit Spread Regression (Naive vs IPW) + Out-of-Time Conformal Prediction
    naive_spread, ipw_spread, _ = fit_ipw_spread_regressor(
        train_df=train_2022,
        feature_cols=HMDA_FEATURE_COLS,
        observed_mask_col="is_originated",
        target_col="rate_spread",
        monotonic_cst=HMDA_MONOTONIC_CST,
    )

    cal_orig = cal_2022[cal_2022["is_originated"] == 1].copy()
    id_orig = id_test_2022[id_test_2022["is_originated"] == 1].copy()

    # Heteroscedastic residual scale estimator (predicts local spread uncertainty from features)
    pred_cal = ipw_spread.predict(cal_orig[HMDA_FEATURE_COLS].to_numpy(dtype=float))
    abs_res_cal = np.abs(cal_orig["rate_spread"].to_numpy(dtype=float) - pred_cal)
    scale_model = HistGradientBoostingRegressor(
        max_iter=80, max_depth=4, learning_rate=0.05, min_samples_leaf=80, random_state=42
    )
    scale_model.fit(
        train_2022.loc[train_2022["is_originated"] == 1, HMDA_FEATURE_COLS].to_numpy(dtype=float),
        np.abs(
            train_2022.loc[train_2022["is_originated"] == 1, "rate_spread"].to_numpy(dtype=float)
            - ipw_spread.predict(
                train_2022.loc[train_2022["is_originated"] == 1, HMDA_FEATURE_COLS].to_numpy(dtype=float)
            )
        ),
    )

    scale_cal = np.clip(scale_model.predict(cal_orig[HMDA_FEATURE_COLS].to_numpy(dtype=float)), 0.15, 2.5)
    pred_id = ipw_spread.predict(id_orig[HMDA_FEATURE_COLS].to_numpy(dtype=float))
    scale_id = np.clip(scale_model.predict(id_orig[HMDA_FEATURE_COLS].to_numpy(dtype=float)), 0.15, 2.5)

    pred_oot = ipw_spread.predict(X_oot_orig)
    scale_oot = np.clip(scale_model.predict(X_oot_orig), 0.15, 2.5)

    conformal_summary, aci_trace = evaluate_conformal_under_shift(
        y_cal=cal_orig["rate_spread"].to_numpy(dtype=float),
        pred_cal=pred_cal,
        y_id=id_orig["rate_spread"].to_numpy(dtype=float),
        pred_id=pred_id,
        y_oot=oot_orig["rate_spread"].to_numpy(dtype=float),
        pred_oot=pred_oot,
        alpha=0.10,
        scale_cal=scale_cal,
        scale_id=scale_id,
        scale_oot=scale_oot,
    )

    spread_comparison = {
        "naive_oot_metrics": regression_metrics(
            oot_orig["rate_spread"].to_numpy(dtype=float), naive_spread.predict(X_oot_orig)
        ),
        "ipw_oot_metrics": regression_metrics(oot_orig["rate_spread"].to_numpy(dtype=float), pred_oot),
    }

    # 3. SR 11-7 Governance: PSI Drift (2022 vs 2024), Zero Monotonicity Violations, ECOA Codes, Fair Lending
    df_2024 = df[df["activity_year"] == 2024]
    psi_table = audit_feature_drift_psi(
        base_df=df_2022[df_2022["is_originated"] == 1],
        oot_df=df_2024[df_2024["is_originated"] == 1],
        cols=["interest_rate", "rate_spread", "dti_pct", "cltv", "annual_income", "loan_amount"],
    )

    monotonic_audit = verify_monotonicity(
        model=ri_models.ipw_model,
        X_sample=id_test_2022,
        feature_cols=HMDA_FEATURE_COLS,
        monotonic_cst=HMDA_MONOTONIC_CST,
        is_classifier=True,
    )

    # Generate sample ECOA Adverse Action Reason Codes for 3 real denied applicants
    ref_medians = train_2022.loc[train_2022["is_originated"] == 1, HMDA_FEATURE_COLS].median()
    sample_denied = oot_denied.sort_values("dti_pct", ascending=False).iloc[[10, 500, 1500]]
    denial_code_names = {
        1: "Debt-to-income ratio",
        2: "Employment history",
        3: "Credit history",
        4: "Collateral",
        5: "Insufficient cash",
        6: "Unverifiable information",
        7: "Application incomplete",
        9: "Other",
    }
    ecoa_examples = []
    for _, row in sample_denied.iterrows():
        reasons = generate_ecoa_adverse_action_codes(
            model=ri_models.ipw_model,
            applicant_row=row,
            reference_medians=ref_medians,
            feature_cols=HMDA_FEATURE_COLS,
            reason_labels=HMDA_REASON_LABELS,
            is_classifier=True,
            top_k=3,
        )
        ecoa_examples.append(
            {
                "year": int(row["activity_year"]),
                "state": str(row["state_code"]),
                "dti_pct": round(float(row["dti_pct"]), 1),
                "cltv": round(float(row["cltv"]), 1),
                "income_usd": round(float(row["annual_income"]), 0),
                "bank_reported_denial_reason": denial_code_names.get(
                    int(row["denial_reason_1"]) if pd.notna(row["denial_reason_1"]) else 9, "Other"
                ),
                "model_ecoa_top_reasons": reasons,
            }
        )

    # Fair Lending audit on OOT sample (raw AIR + model predicted credit risk profile)
    oot_fl = oot_2023_2024[
        oot_2023_2024["derived_race"].isin(
            ["White", "Black or African American", "Asian", "American Indian or Alaska Native"]
        )
    ].copy()
    oot_fl["pred_risk"] = ri_models.ipw_model.predict_proba(
        oot_fl[HMDA_FEATURE_COLS].to_numpy(dtype=float)
    )[:, 1]
    fair_lending_table = audit_fair_lending_disparate_impact(
        df=oot_fl,
        group_col="derived_race",
        decision_col="is_approved",
        reference_group="White",
        risk_score_col="pred_risk",
    )

    return {
        "total_hmda_rows": total_rows,
        "sample_rows_modeled": int(len(df)),
        "fred_macro": fred_macro,
        "sql_tables": sql_tables,
        "hmda_ri_eval": hmda_ri_eval,
        "spread_comparison": spread_comparison,
        "conformal_summary": conformal_summary,
        "aci_trace": aci_trace,
        "psi_table": psi_table,
        "monotonic_audit": monotonic_audit,
        "ecoa_examples": ecoa_examples,
        "fair_lending_table": fair_lending_table,
        "oot_orig_sample": oot_orig[["activity_year", "rate_spread"]].assign(pred_spread=pred_oot),
    }
