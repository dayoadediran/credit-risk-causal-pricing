"""Realistic synthetic credit lifecycle generator with known counterfactuals.

Generates three linked datasets mirroring a production lending warehouse:
1. `applications` (Through-The-Door / TTD population): approved & declined applicants,
   legacy approval propensities, causal pricing experiment assignments, and ground-truth
   oracle outcomes (hidden from training, used strictly to audit reject inference and uplift).
2. `loan_panel` (Monthly loan-month performance panel): right-censored survival history
   with seasoning curves, macroeconomic unemployment shocks, prepayment, and IFRS-9 staging.
3. `macro_calendar`: Monthly macroeconomic time series (unemployment & policy rate)
   across origination and performance horizons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit


FEATURE_COLS = [
    "fico_score",
    "annual_income",
    "dti_ratio",
    "credit_utilization",
    "months_credit_history",
    "recent_inquiries_6m",
    "delinquencies_24m",
    "thin_file_flag",
    "macro_unemployment",
]

# Monotonic risk direction wrt default probability (+1: higher feature => higher risk, -1: lower risk)
MONOTONIC_CONSTRAINTS = [
    -1,  # fico_score
    -1,  # annual_income
    +1,  # dti_ratio
    +1,  # credit_utilization
    -1,  # months_credit_history
    +1,  # recent_inquiries_6m
    +1,  # delinquencies_24m
    +1,  # thin_file_flag
    +1,  # macro_unemployment
]


@dataclass
class CreditDatasetBundle:
    applications: pd.DataFrame
    loan_panel: pd.DataFrame
    macro_calendar: pd.DataFrame


def build_macro_calendar(n_months: int = 60) -> pd.DataFrame:
    """Create a realistic 5-year macro cycle with a mild downturn around months 18-30."""
    months = np.arange(n_months)
    # Smooth economic wave: benign early vintages -> mild recession -> gradual recovery
    downturn_bump = 2.4 * np.exp(-0.5 * ((months - 24.0) / 6.5) ** 2)
    unemployment = 3.8 + downturn_bump + 0.15 * np.sin(months / 4.0)
    fed_funds = 3.25 + 2.0 * expit((months - 12.0) / 4.5) - 0.8 * expit((months - 34.0) / 5.0)
    return pd.DataFrame(
        {
            "calendar_month": months,
            "macro_unemployment": np.round(unemployment, 3),
            "macro_fed_funds": np.round(fed_funds, 3),
        }
    )


def generate_credit_dataset(
    n_applicants: int = 16000,
    seed: int = 42,
    observation_cutoff_month: int = 24,
    max_loan_term: int = 36,
) -> CreditDatasetBundle:
    """Simulate full Through-The-Door applications, legacy underwriting, pricing & survival panel."""
    rng = np.random.default_rng(seed)
    macro_calendar = build_macro_calendar(observation_cutoff_month + max_loan_term + 1)
    unemp_lookup = macro_calendar.set_index("calendar_month")["macro_unemployment"].to_dict()
    rate_lookup = macro_calendar.set_index("calendar_month")["macro_fed_funds"].to_dict()

    # 1. Applicant fundamentals with realistic cross-feature correlation
    latent_credit_health = rng.normal(0.0, 1.0, size=n_applicants)

    # Synthetic demographic proxy for Fair Lending / ECOA disparate impact audits.
    # Structural default risk is independent of protected_group once credit fundamentals are known,
    # while channel / thin-file access has mild correlation (mirroring real-world proxy bias).
    protected_group = rng.choice(["Group_A", "Group_B"], size=n_applicants, p=[0.72, 0.28])
    is_group_b = (protected_group == "Group_B").astype(int)

    fico_score = np.clip(
        685 + 68 * latent_credit_health + rng.normal(0, 26, size=n_applicants),
        490,
        845,
    ).round(0)

    annual_income = np.clip(
        np.exp(11.08 + 0.34 * latent_credit_health + rng.normal(0, 0.38, size=n_applicants)),
        24_000,
        320_000,
    ).round(-2)

    dti_ratio = np.clip(
        0.31 - 0.085 * latent_credit_health + rng.normal(0, 0.095, size=n_applicants),
        0.04,
        0.68,
    ).round(4)

    credit_utilization = np.clip(
        expit(-0.2 - 1.15 * latent_credit_health + rng.normal(0, 0.65, size=n_applicants)),
        0.01,
        0.99,
    ).round(4)

    months_credit_history = np.clip(
        84 + 42 * latent_credit_health - 12 * is_group_b + rng.normal(0, 34, size=n_applicants),
        6,
        320,
    ).round(0)

    thin_file_flag = (months_credit_history < 24).astype(int)

    inq_lam = np.clip(np.exp(0.15 - 0.45 * latent_credit_health), 0.1, 6.0)
    recent_inquiries_6m = np.clip(rng.poisson(inq_lam), 0, 8)

    delinq_lam = np.clip(np.exp(-1.1 - 0.95 * latent_credit_health), 0.02, 4.0)
    delinquencies_24m = np.clip(rng.poisson(delinq_lam), 0, 5)

    # Acquisition channel (aggregators carry mild adverse selection)
    channel_probs = np.where(
        is_group_b[:, None] == 1,
        np.array([0.30, 0.36, 0.14, 0.20]),
        np.array([0.40, 0.28, 0.18, 0.14]),
    )
    channels = np.array(["direct_web", "partner_marketplace", "branch", "aggregator"])
    u_ch = rng.random(n_applicants)
    cum_p = np.cumsum(channel_probs, axis=1)
    channel_idx = (u_ch[:, None] > cum_p).sum(axis=1)
    channel = channels[np.clip(channel_idx, 0, 3)]
    is_aggregator = (channel == "aggregator").astype(int)

    origination_month = rng.integers(0, observation_cutoff_month, size=n_applicants)
    macro_unemployment = np.array([unemp_lookup[m] for m in origination_month])
    macro_fed_funds = np.array([rate_lookup[m] for m in origination_month])

    requested_loan_amount = np.clip(
        (0.18 * annual_income * rng.uniform(0.55, 1.35, size=n_applicants)).round(-2),
        2_500,
        35_000,
    )

    # 2. Legacy Bank Underwriting Policy -> Creates Selection Bias (Rejects have unobserved outcomes!)
    # Legacy policy heavily over-weights FICO & delinquencies and under-serves thin-file borrowers.
    legacy_score = (
        0.024 * (fico_score - 650)
        - 3.4 * (dti_ratio - 0.36)
        - 1.35 * (credit_utilization - 0.45)
        - 0.65 * delinquencies_24m
        - 0.22 * recent_inquiries_6m
        - 0.85 * thin_file_flag
        - 0.30 * is_aggregator
        + 0.25 * np.log(annual_income / 65_000)
    )
    # Positivity floor/ceiling via randomized policy exploration & underwriter overrides
    approval_propensity = np.clip(expit(legacy_score), 0.06, 0.96)
    approved = rng.binomial(1, approval_propensity)

    # 3. Risk-Based Base APR + Confounded Pricing Experiment (Rate-Cut Treatment: -250 bps)
    # Treatment = 1 means applicant receives a -2.50% promotional APR discount.
    # Assignment is confounded by FICO, channel, and origination month (realistic business targeting)
    # so naive comparisons overstate or distort treatment effects; Double ML must de-bias it!
    base_apr = np.clip(
        0.075
        + 0.00055 * np.maximum(760 - fico_score, 0)
        + 0.055 * np.maximum(dti_ratio - 0.28, 0)
        + 0.018 * delinquencies_24m
        + 0.006 * (macro_fed_funds - 3.25),
        0.079,
        0.299,
    ).round(4)

    treat_logit = (
        -0.35
        + 0.007 * (fico_score - 690)
        - 0.45 * is_aggregator
        + 0.35 * (channel == "direct_web").astype(int)
        - 0.02 * (origination_month - 12)
    )
    treatment_propensity = np.clip(expit(treat_logit), 0.12, 0.88)
    rate_cut_offer = rng.binomial(1, treatment_propensity)
    rate_discount = 0.015  # 150 bps targeted price-match APR reduction when treated
    offered_apr = np.clip(base_apr - rate_discount * rate_cut_offer, 0.069, 0.299).round(4)

    # 4. Structural Risk & Heterogeneous Treatment Effects (TRUE Counterfactuals)
    # Notice: True default risk has nonlinear interactions (high DTI x high utilization)
    # and milder penalty on thin-file borrowers with strong income & low DTI (legacy policy was too harsh!)
    base_risk_logit = (
        -2.55
        - 0.0155 * (fico_score - 680)
        + 2.85 * (dti_ratio - 0.32)
        + 1.65 * (credit_utilization - 0.40)
        + 2.40 * np.maximum(dti_ratio - 0.38, 0) * np.maximum(credit_utilization - 0.55, 0)
        - 0.48 * np.log(annual_income / 65_000)
        - 0.0038 * (months_credit_history - 80)
        + 0.19 * recent_inquiries_6m
        + 0.52 * delinquencies_24m
        + 0.28 * thin_file_flag
        + 0.24 * is_aggregator
        + 0.22 * (macro_unemployment - 4.0)
    )

    # Heterogeneous Causal Effect of -250 bps APR on Default Log-Odds:
    # Stretched near-prime borrowers (high DTI, mid-to-low FICO) get genuine payment relief (-PD).
    # Super-prime borrowers (FICO > 740, low DTI) barely change default risk at all!
    payment_relief_sensitivity = expit((dti_ratio - 0.33) * 10.0) * expit((730 - fico_score) / 35.0)
    tau_default_logit = -0.58 * payment_relief_sensitivity - 0.04

    true_pd_12m_control = expit(base_risk_logit)
    true_pd_12m_treated = expit(base_risk_logit + tau_default_logit)
    true_pd_12m = np.where(rate_cut_offer == 1, true_pd_12m_treated, true_pd_12m_control)

    # Heterogeneous Causal Effect of -250 bps APR on Customer Take-Up (Acceptance):
    # Rate-shoppers on online/marketplace channels & higher-income borrowers are highly price-elastic;
    # captive branch customers & low-elasticity borrowers accept even at base APR (discount burns margin!).
    is_rate_shopper = ((channel == "direct_web") | (channel == "partner_marketplace")).astype(int)
    takeup_base_logit = (
        1.15
        - 1.85 * is_rate_shopper
        - 0.004 * (fico_score - 680)
        - 4.2 * (base_apr - 0.14)
        + 0.85 * (channel == "branch").astype(int)
    )
    tau_takeup_logit = (
        0.05
        + 1.65 * is_rate_shopper * expit((fico_score - 640) / 30.0)
        + 0.45 * expit((dti_ratio - 0.34) * 9.0)
    )
    true_takeup_control = expit(takeup_base_logit)
    true_takeup_treated = expit(takeup_base_logit + tau_takeup_logit)
    true_takeup_prob = np.where(rate_cut_offer == 1, true_takeup_treated, true_takeup_control)
    accepted = np.where(approved == 1, rng.binomial(1, true_takeup_prob), 0)

    # Counterfactual Expected Economic Value (3-year simplified NPV proxy for oracle validation)
    # Funded loan earns net interest margin (APR - cost of funds) minus expected credit loss (PD * LGD)
    cost_of_funds = 0.045 + 0.35 * (macro_fed_funds - 3.25) / 100.0
    effective_term_years = 1.85  # average interest-earning life accounting for amortization
    base_lgd = np.clip(0.42 + 0.04 * (macro_unemployment - 4.0) + 0.10 * credit_utilization, 0.28, 0.72)

    # True expected profit given acceptance under control vs treated APR
    ead_factor = 0.72
    profit_if_funded_control = requested_loan_amount * (
        (base_apr - cost_of_funds) * effective_term_years * (1.0 - true_pd_12m_control)
        - true_pd_12m_control * 1.45 * base_lgd * ead_factor
        - 0.012  # origination & servicing cost
    )
    apr_treated = np.clip(base_apr - rate_discount, 0.069, 0.299)
    profit_if_funded_treated = requested_loan_amount * (
        (apr_treated - cost_of_funds) * effective_term_years * (1.0 - true_pd_12m_treated)
        - true_pd_12m_treated * 1.45 * base_lgd * ead_factor
        - 0.012
    )
    true_expected_profit_control = true_takeup_control * profit_if_funded_control
    true_expected_profit_treated = true_takeup_treated * profit_if_funded_treated
    true_profit_uplift = true_expected_profit_treated - true_expected_profit_control

    # Realize 12-month default outcome for ALL applicants (oracle) & observed subset
    oracle_default_12m = rng.binomial(1, true_pd_12m)

    # 5. Simulate Monthly Loan-Performance Panel for Funded Loans (Survival + IFRS-9 Staging)
    funded_indices = np.where((approved == 1) & (accepted == 1))[0]
    panel_records = []
    lifetime_default_map: Dict[int, int] = {}
    time_to_event_map: Dict[int, int] = {}
    realized_loss_map: Dict[int, float] = {}
    realized_profit_map: Dict[int, float] = {}

    # Seasoning multiplier peaking around months 9-15 (classic consumer credit hazard hump)
    months_grid = np.arange(1, max_loan_term + 1)
    seasoning_curve = 0.55 + 0.95 * np.exp(-0.5 * ((months_grid - 11.5) / 5.5) ** 2)

    for idx in funded_indices:
        orig_m = int(origination_month[idx])
        max_obs_m = min(max_loan_term, observation_cutoff_month - orig_m + 12)
        loan_amt = float(requested_loan_amount[idx])
        apr = float(offered_apr[idx])
        cof = float(cost_of_funds[idx])
        lgd_i = float(base_lgd[idx])
        # Calibrate monthly baseline hazard from applicant's 12m PD
        monthly_base_h = 1.0 - (1.0 - float(true_pd_12m[idx])) ** (1.0 / 12.0)
        prepay_base_h = float(
            np.clip(0.012 + 0.00012 * (fico_score[idx] - 650) - 0.03 * (apr - 0.14), 0.004, 0.045)
        )

        defaulted = 0
        prepaid = 0
        event_month = max_obs_m
        cum_interest_net = 0.0
        realized_loss = 0.0
        stage = 1

        for mob in range(1, max_obs_m + 1):
            cal_m = orig_m + mob
            unemp_t = unemp_lookup.get(cal_m, 4.5)
            # Remaining principal amortizes approximately linearly with slight convexity
            rem_frac = max(0.08, 1.0 - ((mob - 1) / max_loan_term) ** 1.15)
            ead_t = loan_amt * rem_frac

            # Time-varying monthly default hazard with macro shock & seasoning
            macro_mult = float(np.exp(0.32 * (unemp_t - macro_unemployment[idx])))
            h_default = float(np.clip(monthly_base_h * seasoning_curve[mob - 1] * macro_mult, 1e-4, 0.25))
            h_prepay = float(np.clip(prepay_base_h * (0.6 + 0.4 * (mob / 12.0)), 1e-4, 0.15))

            u = rng.random()
            is_def_m = 0
            is_prep_m = 0
            if u < h_default:
                is_def_m = 1
                defaulted = 1
                event_month = mob
                # Downturn LGD rises with current unemployment
                downturn_lgd = float(np.clip(lgd_i + 0.045 * (unemp_t - 4.0), 0.25, 0.85))
                realized_loss = ead_t * downturn_lgd
                stage = 3
            elif u < h_default + h_prepay:
                is_prep_m = 1
                prepaid = 1
                event_month = mob
                cum_interest_net += ead_t * (apr - cof) / 12.0
            else:
                cum_interest_net += ead_t * (apr - cof) / 12.0
                # IFRS-9 Stage 2 trigger (Significant Increase in Credit Risk - SICR)
                if (h_default > 1.85 * monthly_base_h) or (unemp_t - macro_unemployment[idx] > 1.35):
                    stage = 2
                else:
                    stage = 1

            panel_records.append(
                {
                    "applicant_id": int(idx),
                    "origination_month": orig_m,
                    "calendar_month": cal_m,
                    "months_on_book": mob,
                    "macro_unemployment_t": unemp_t,
                    "ead_balance": round(ead_t, 2),
                    "monthly_hazard_true": round(h_default, 6),
                    "ifrs9_stage": stage,
                    "default_event": is_def_m,
                    "prepay_event": is_prep_m,
                    "realized_loss_m": round(realized_loss if is_def_m else 0.0, 2),
                }
            )
            if is_def_m or is_prep_m:
                break

        lifetime_default_map[int(idx)] = defaulted
        time_to_event_map[int(idx)] = event_month
        realized_loss_map[int(idx)] = round(realized_loss, 2)
        realized_profit_map[int(idx)] = round(cum_interest_net - realized_loss - 0.012 * loan_amt, 2)

    applications = pd.DataFrame(
        {
            "applicant_id": np.arange(n_applicants, dtype=int),
            "origination_month": origination_month,
            "fico_score": fico_score,
            "annual_income": annual_income,
            "dti_ratio": dti_ratio,
            "credit_utilization": credit_utilization,
            "months_credit_history": months_credit_history,
            "recent_inquiries_6m": recent_inquiries_6m,
            "delinquencies_24m": delinquencies_24m,
            "thin_file_flag": thin_file_flag,
            "channel": channel,
            "protected_group": protected_group,
            "macro_unemployment": macro_unemployment,
            "macro_fed_funds": macro_fed_funds,
            "requested_loan_amount": requested_loan_amount,
            "base_apr": base_apr,
            "rate_cut_offer": rate_cut_offer,
            "offered_apr": offered_apr,
            "approved": approved,
            "accepted": accepted,
            "funded": ((approved == 1) & (accepted == 1)).astype(int),
            # Observed outcomes (NaN for rejected / unfunded applicants — realistic!)
            "observed_default_12m": np.where(
                (approved == 1) & (accepted == 1), oracle_default_12m, np.nan
            ),
            "observed_lifetime_default": [
                lifetime_default_map.get(i, np.nan) for i in range(n_applicants)
            ],
            "observed_months_on_book": [
                time_to_event_map.get(i, np.nan) for i in range(n_applicants)
            ],
            "realized_loss": [realized_loss_map.get(i, np.nan) for i in range(n_applicants)],
            "realized_profit": [realized_profit_map.get(i, np.nan) for i in range(n_applicants)],
            # Oracle evaluation columns (NEVER used as training features!)
            "oracle_default_12m": oracle_default_12m,
            "oracle_true_pd_12m": np.round(true_pd_12m, 6),
            "oracle_true_pd_control": np.round(true_pd_12m_control, 6),
            "oracle_true_pd_treated": np.round(true_pd_12m_treated, 6),
            "oracle_true_takeup_control": np.round(true_takeup_control, 6),
            "oracle_true_takeup_treated": np.round(true_takeup_treated, 6),
            "oracle_true_profit_uplift": np.round(true_profit_uplift, 2),
            "oracle_approval_propensity": np.round(approval_propensity, 5),
            "oracle_treatment_propensity": np.round(treatment_propensity, 5),
            "oracle_base_lgd": np.round(base_lgd, 4),
        }
    )

    loan_panel = pd.DataFrame(panel_records)
    return CreditDatasetBundle(
        applications=applications,
        loan_panel=loan_panel,
        macro_calendar=macro_calendar,
    )
