"""Causal Pricing & Credit Policy Optimization via Orthogonalized Double ML (DR-Learner).

Solves the core credit pricing dilemma:
    Lowering APR increases customer take-up (volume) and lowers payment-shock default risk
    for stretched borrowers, BUT shrinks interest margin on every funded loan.

Uses Cross-Fitted Doubly Robust (AIPW / DR-Learner) estimation to estimate heterogeneous
treatment effects (CATE) under confounded historical pricing assignment:
- tau_takeup(X) = P(accept | T=1, X) - P(accept | T=0, X)
- tau_default(X) = P(default | T=1, X) - P(default | T=0, X)
- tau_profit(X) = E[Profit | T=1, X] - E[Profit | T=0, X]

Then compares four pricing policies on held-out applicants:
1. Never Discount (Status Quo Base APR)
2. Blanket Discount (Everyone gets -250 bps)
3. Naive Heuristic (Discount lowest-risk Prime borrowers)
4. Causal DR-Learner Policy (Target only segments with positive risk-adjusted profit uplift!)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold


@dataclass
class DRLearnerResult:
    cate_model: HistGradientBoostingRegressor
    cate_pred_test: np.ndarray
    mu0_pred_test: np.ndarray
    mu1_pred_test: np.ndarray
    ate_dr: float
    ate_se: float
    naive_diff_in_means: float


def fit_dr_learner(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    treatment_col: str,
    outcome_col: str,
    is_binary_outcome: bool = False,
    n_splits: int = 3,
    seed: int = 42,
) -> DRLearnerResult:
    """Cross-fitted Doubly Robust (AIPW) Learner for CATE estimation under confounding."""
    X_tr = train_df[feature_cols].to_numpy(dtype=float)
    T_tr = train_df[treatment_col].to_numpy(dtype=int)
    Y_tr = train_df[outcome_col].to_numpy(dtype=float)
    X_te = test_df[feature_cols].to_numpy(dtype=float)

    n = len(X_tr)
    e_hat = np.zeros(n, dtype=float)
    mu0_hat = np.zeros(n, dtype=float)
    mu1_hat = np.zeros(n, dtype=float)
    mu0_te_folds = np.zeros((n_splits, len(X_te)), dtype=float)
    mu1_te_folds = np.zeros((n_splits, len(X_te)), dtype=float)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold_i, (tr_idx, val_idx) in enumerate(kf.split(X_tr)):
        # Propensity model e(X) = P(T=1 | X)
        prop_clf = HistGradientBoostingClassifier(
            max_iter=120, max_depth=4, learning_rate=0.05, min_samples_leaf=40, random_state=seed
        )
        prop_clf.fit(X_tr[tr_idx], T_tr[tr_idx])
        e_hat[val_idx] = np.clip(prop_clf.predict_proba(X_tr[val_idx])[:, 1], 0.05, 0.95)

        # Outcome models mu_0(X) and mu_1(X)
        mask0 = T_tr[tr_idx] == 0
        mask1 = T_tr[tr_idx] == 1
        if is_binary_outcome:
            m0 = HistGradientBoostingClassifier(
                max_iter=140, max_depth=4, learning_rate=0.05, min_samples_leaf=40, random_state=seed
            )
            m1 = HistGradientBoostingClassifier(
                max_iter=140, max_depth=4, learning_rate=0.05, min_samples_leaf=40, random_state=seed
            )
            m0.fit(X_tr[tr_idx][mask0], Y_tr[tr_idx][mask0].astype(int))
            m1.fit(X_tr[tr_idx][mask1], Y_tr[tr_idx][mask1].astype(int))
            mu0_hat[val_idx] = m0.predict_proba(X_tr[val_idx])[:, 1]
            mu1_hat[val_idx] = m1.predict_proba(X_tr[val_idx])[:, 1]
            mu0_te_folds[fold_i] = m0.predict_proba(X_te)[:, 1]
            mu1_te_folds[fold_i] = m1.predict_proba(X_te)[:, 1]
        else:
            m0 = HistGradientBoostingRegressor(
                max_iter=140, max_depth=4, learning_rate=0.05, min_samples_leaf=40, random_state=seed
            )
            m1 = HistGradientBoostingRegressor(
                max_iter=140, max_depth=4, learning_rate=0.05, min_samples_leaf=40, random_state=seed
            )
            m0.fit(X_tr[tr_idx][mask0], Y_tr[tr_idx][mask0])
            m1.fit(X_tr[tr_idx][mask1], Y_tr[tr_idx][mask1])
            mu0_hat[val_idx] = m0.predict(X_tr[val_idx])
            mu1_hat[val_idx] = m1.predict(X_tr[val_idx])
            mu0_te_folds[fold_i] = m0.predict(X_te)
            mu1_te_folds[fold_i] = m1.predict(X_te)

    # Doubly Robust pseudo-outcome (AIPW influence score)
    pseudo_tau = (
        (mu1_hat - mu0_hat)
        + (T_tr / e_hat) * (Y_tr - mu1_hat)
        - ((1 - T_tr) / (1.0 - e_hat)) * (Y_tr - mu0_hat)
    )
    # Trim extreme 0.5% tails for variance stability in second-stage CATE regression
    lo_clip, hi_clip = np.quantile(pseudo_tau, [0.005, 0.995])
    pseudo_tau_clipped = np.clip(pseudo_tau, lo_clip, hi_clip)

    ate_dr = float(np.mean(pseudo_tau))
    ate_se = float(np.std(pseudo_tau, ddof=1) / np.sqrt(n))
    naive_diff = float(Y_tr[T_tr == 1].mean() - Y_tr[T_tr == 0].mean())

    # Second-stage CATE estimator: regress DR pseudo-outcomes on X
    cate_model = HistGradientBoostingRegressor(
        max_iter=120,
        max_depth=4,
        learning_rate=0.04,
        min_samples_leaf=60,
        l2_regularization=5.0,
        random_state=seed,
    )
    cate_model.fit(X_tr, pseudo_tau_clipped)
    cate_pred_test = cate_model.predict(X_te)

    return DRLearnerResult(
        cate_model=cate_model,
        cate_pred_test=cate_pred_test,
        mu0_pred_test=mu0_te_folds.mean(axis=0),
        mu1_pred_test=mu1_te_folds.mean(axis=0),
        ate_dr=round(ate_dr, 4),
        ate_se=round(ate_se, 4),
        naive_diff_in_means=round(naive_diff, 4),
    )


def estimate_structural_profit_uplift(
    approved_train: pd.DataFrame,
    approved_test: pd.DataFrame,
    feature_cols: List[str],
    rate_discount: float = 0.015,
    seed: int = 42,
) -> Tuple[np.ndarray, DRLearnerResult, DRLearnerResult]:
    """Decomposed Structural DR-Learner: separates low-variance take-up & PD causal primitives.

    Instead of regressing noisy single-loan realized dollar profit directly, estimates:
      1. Take-up response P(accept | T=0/1, X) + DR CATE tau_takeup(X) on all approved offers
      2. Default response P(default | T=0/1, X) + DR CATE tau_pd(X) on funded loans
    Then combines both via the exact loan unit-economics profit equation for low-variance policy CATE.
    """
    dr_takeup = fit_dr_learner(
        train_df=approved_train,
        test_df=approved_test,
        feature_cols=feature_cols,
        treatment_col="rate_cut_offer",
        outcome_col="accepted",
        is_binary_outcome=True,
        seed=seed,
    )
    funded_train = approved_train[approved_train["funded"] == 1].copy()
    dr_pd = fit_dr_learner(
        train_df=funded_train,
        test_df=approved_test,
        feature_cols=feature_cols,
        treatment_col="rate_cut_offer",
        outcome_col="observed_default_12m",
        is_binary_outcome=True,
        seed=seed + 1,
    )

    p_acc0 = np.clip(dr_takeup.mu0_pred_test, 0.02, 0.98)
    p_acc1 = np.clip(p_acc0 + dr_takeup.cate_pred_test, 0.02, 0.99)

    pd0 = np.clip(dr_pd.mu0_pred_test, 0.005, 0.90)
    pd1 = np.clip(pd0 + dr_pd.cate_pred_test, 0.005, 0.90)

    loan_amt = approved_test["requested_loan_amount"].to_numpy(dtype=float)
    base_apr = approved_test["base_apr"].to_numpy(dtype=float)
    apr1 = np.clip(base_apr - rate_discount, 0.069, 0.299)
    cof = 0.045 + 0.35 * (approved_test["macro_fed_funds"].to_numpy(dtype=float) - 3.25) / 100.0
    lgd = np.clip(
        0.42
        + 0.04 * (approved_test["macro_unemployment"].to_numpy(dtype=float) - 4.0)
        + 0.10 * approved_test["credit_utilization"].to_numpy(dtype=float),
        0.28,
        0.72,
    )

    pi0 = loan_amt * ((base_apr - cof) * 1.85 * (1.0 - pd0) - pd0 * 1.45 * lgd * 0.72 - 0.012)
    pi1 = loan_amt * ((apr1 - cof) * 1.85 * (1.0 - pd1) - pd1 * 1.45 * lgd * 0.72 - 0.012)

    cate_profit_structural = p_acc1 * pi1 - p_acc0 * pi0
    return cate_profit_structural, dr_takeup, dr_pd


def evaluate_pricing_policies(
    test_approved: pd.DataFrame,
    cate_profit_hat: np.ndarray,
    oracle_uplift_col: str = "oracle_true_profit_uplift",
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Compare Causal DR-Learner policy vs heuristics using oracle counterfactual profit uplift."""
    true_uplift = test_approved[oracle_uplift_col].to_numpy(dtype=float)
    n = len(test_approved)

    policies = {
        "1_Status_Quo_No_Discount": np.zeros(n, dtype=bool),
        "2_Blanket_Rate_Cut_All": np.ones(n, dtype=bool),
        "3_Naive_Prime_Only_Discount": (test_approved["fico_score"].to_numpy() >= 720),
        "4_Causal_DR_Learner_Policy": (cate_profit_hat > 0.0),
        "5_Oracle_Upper_Bound": (true_uplift > 0.0),
    }

    rows = []
    for name, treat_mask in policies.items():
        inc_profit_total = float(true_uplift[treat_mask].sum())
        inc_profit_per_offer = inc_profit_total / max(n, 1)
        rows.append(
            {
                "policy": name,
                "share_receiving_discount_pct": round(100.0 * float(treat_mask.mean()), 1),
                "incremental_profit_total_usd": round(inc_profit_total, 0),
                "incremental_profit_per_approved_usd": round(inc_profit_per_offer, 2),
                "precision_positive_uplift_pct": round(
                    100.0 * float((true_uplift[treat_mask] > 0).mean()) if treat_mask.any() else 0.0,
                    1,
                ),
            }
        )

    corr = float(np.corrcoef(cate_profit_hat, true_uplift)[0, 1]) if np.std(cate_profit_hat) > 0 else 0.0
    diagnostics = {
        "cate_oracle_correlation": round(corr, 4),
        "share_positive_true_uplift_pct": round(100.0 * float((true_uplift > 0).mean()), 1),
    }
    return pd.DataFrame(rows), diagnostics
