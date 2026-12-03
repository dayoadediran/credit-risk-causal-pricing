"""Reject Inference & Selection-Bias Correction for Credit Underwriting.

Compares three underwriting estimators:
1. Naive Approved-Only Model: trained strictly on funded/originated borrowers (suffers from
   selection bias when deployed on Through-The-Door applicants or expanding into near-prime).
2. IPW (Inverse Probability Weighting) Reject Inference: estimates selection propensity
   P(observed=1 | X) and applies clipped stabilized weights w_i = P(obs) / P(obs | X_i) to
   re-weight the observed book back to the full Through-The-Door (TTD) distribution.
3. Fuzzy Parceling / Augmentation (Hard/Soft Pseudo-Labeling): uses a calibrated outcome model
   plus conservative risk-band scaling to impute fractional risk outcomes for rejected
   applications, then refits a monotonic HistGradientBoosting model over the full TTD book.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def compute_ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute Kolmogorov-Smirnov (KS) separation between default and non-default score CDFs."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    order = np.argsort(y_score)
    y_sorted = y_true[order]
    n_pos = max(int(y_sorted.sum()), 1)
    n_neg = max(int(len(y_sorted) - n_pos), 1)
    cdf_pos = np.cumsum(y_sorted) / n_pos
    cdf_neg = np.cumsum(1 - y_sorted) / n_neg
    return float(np.max(np.abs(cdf_pos - cdf_neg)))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) across equal-frequency quantile bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1))
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


@dataclass
class RejectInferenceModels:
    propensity_model: object
    naive_model: HistGradientBoostingClassifier
    ipw_model: HistGradientBoostingClassifier
    fuzzy_model: HistGradientBoostingClassifier
    feature_cols: List[str]
    monotonic_cst: Optional[List[int]] = None


def fit_reject_inference_classifiers(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    observed_mask_col: str,
    target_col: str,
    monotonic_cst: Optional[List[int]] = None,
    reject_risk_uplift: float = 1.20,
    seed: int = 42,
) -> RejectInferenceModels:
    """Fit Naive Approved-Only, IPW, and Fuzzy Parceling monotonic credit classifiers."""
    X_all = train_df[feature_cols].to_numpy(dtype=float)
    obs_mask = train_df[observed_mask_col].to_numpy(dtype=int) == 1

    # 1. Estimate selection propensity e(X) = P(observed=1 | X)
    prop_model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))
    prop_model.fit(X_all, obs_mask.astype(int))
    p_obs = np.clip(prop_model.predict_proba(X_all)[:, 1], 0.05, 0.98)

    X_obs = X_all[obs_mask]
    y_obs = train_df.loc[obs_mask, target_col].to_numpy(dtype=int)

    common_kwargs = dict(
        max_iter=180,
        max_depth=5,
        learning_rate=0.05,
        min_samples_leaf=40,
        l2_regularization=1.0,
        monotonic_cst=monotonic_cst,
        random_state=seed,
    )

    # 2. Naive Approved-Only baseline
    naive_model = HistGradientBoostingClassifier(**common_kwargs)
    naive_model.fit(X_obs, y_obs)

    # 3. IPW Reject Inference (stabilized clipped inverse propensity weights)
    marginal_obs = float(obs_mask.mean())
    raw_weights = marginal_obs / p_obs[obs_mask]
    ipw_weights = np.clip(raw_weights, 0.25, 10.0)
    ipw_model = HistGradientBoostingClassifier(**common_kwargs)
    ipw_model.fit(X_obs, y_obs, sample_weight=ipw_weights)

    # 4. Fuzzy Parceling / Augmentation on Rejected Applications
    # Each rejected applicant contributes two fractional pseudo-rows (bad weight = p_bad, good = 1 - p_bad)
    rej_mask = ~obs_mask
    X_rej = X_all[rej_mask]
    if len(X_rej) > 0:
        # Use IPW probability scaled conservatively for unobserved adverse selection in rejects
        p_rej_raw = ipw_model.predict_proba(X_rej)[:, 1]
        p_rej_adj = np.clip(p_rej_raw * reject_risk_uplift, 0.005, 0.98)

        X_aug = np.vstack([X_obs, X_rej, X_rej])
        y_aug = np.concatenate([y_obs, np.ones(len(X_rej), dtype=int), np.zeros(len(X_rej), dtype=int)])
        # Mild downweight (0.65) on imputed rejects to balance bias vs. variance
        w_aug = np.concatenate([np.ones(len(X_obs)), 0.65 * p_rej_adj, 0.65 * (1.0 - p_rej_adj)])
        fuzzy_model = HistGradientBoostingClassifier(**common_kwargs)
        fuzzy_model.fit(X_aug, y_aug, sample_weight=w_aug)
    else:
        fuzzy_model = ipw_model

    return RejectInferenceModels(
        propensity_model=prop_model,
        naive_model=naive_model,
        ipw_model=ipw_model,
        fuzzy_model=fuzzy_model,
        feature_cols=feature_cols,
        monotonic_cst=monotonic_cst,
    )


def evaluate_reject_inference_classifiers(
    models: RejectInferenceModels,
    test_df: pd.DataFrame,
    true_target_col: str,
    observed_mask_col: str,
) -> pd.DataFrame:
    """Evaluate Naive vs IPW vs Fuzzy Parceling across Approved, Rejected, and Full TTD slices."""
    X_test = test_df[models.feature_cols].to_numpy(dtype=float)
    y_true = test_df[true_target_col].to_numpy(dtype=int)
    obs_mask = test_df[observed_mask_col].to_numpy(dtype=int) == 1

    slices = {
        "Approved_Book": obs_mask,
        "Rejected_Book": ~obs_mask,
        "Full_TTD_Population": np.ones(len(test_df), dtype=bool),
    }
    estimators = {
        "Naive_Approved_Only": models.naive_model,
        "IPW_Reject_Inference": models.ipw_model,
        "Fuzzy_Parceling_TTD": models.fuzzy_model,
    }

    rows = []
    for est_name, clf in estimators.items():
        probs = clf.predict_proba(X_test)[:, 1]
        for slice_name, mask in slices.items():
            if mask.sum() < 20 or len(np.unique(y_true[mask])) < 2:
                continue
            auc = roc_auc_score(y_true[mask], probs[mask])
            gini = 2.0 * auc - 1.0
            ks = compute_ks_statistic(y_true[mask], probs[mask])
            brier = brier_score_loss(y_true[mask], probs[mask])
            ece = compute_ece(y_true[mask], probs[mask])
            rows.append(
                {
                    "model": est_name,
                    "population_slice": slice_name,
                    "n_rows": int(mask.sum()),
                    "actual_rate_pct": round(100.0 * float(y_true[mask].mean()), 2),
                    "predicted_rate_pct": round(100.0 * float(probs[mask].mean()), 2),
                    "roc_auc": round(float(auc), 4),
                    "gini": round(float(gini), 4),
                    "ks_stat": round(float(ks), 4),
                    "brier_score": round(float(brier), 5),
                    "ece": round(float(ece), 4),
                }
            )
    return pd.DataFrame(rows)


def fit_ipw_spread_regressor(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    observed_mask_col: str,
    target_col: str,
    monotonic_cst: Optional[List[int]] = None,
    seed: int = 42,
) -> Tuple[HistGradientBoostingRegressor, HistGradientBoostingRegressor, object]:
    """Fit Naive vs IPW-weighted monotonic Gradient Boosted Regressor for real HMDA rate_spread."""
    X_all = train_df[feature_cols].to_numpy(dtype=float)
    obs_mask = train_df[observed_mask_col].to_numpy(dtype=int) == 1

    prop_model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))
    prop_model.fit(X_all, obs_mask.astype(int))
    p_obs = np.clip(prop_model.predict_proba(X_all)[:, 1], 0.05, 0.98)

    X_obs = X_all[obs_mask]
    y_obs = train_df.loc[obs_mask, target_col].to_numpy(dtype=float)

    kwargs = dict(
        max_iter=200,
        max_depth=6,
        learning_rate=0.05,
        min_samples_leaf=50,
        l2_regularization=1.0,
        monotonic_cst=monotonic_cst,
        random_state=seed,
    )
    naive_reg = HistGradientBoostingRegressor(**kwargs)
    naive_reg.fit(X_obs, y_obs)

    w_ipw = np.clip(float(obs_mask.mean()) / p_obs[obs_mask], 0.25, 10.0)
    ipw_reg = HistGradientBoostingRegressor(**kwargs)
    ipw_reg.fit(X_obs, y_obs, sample_weight=w_ipw)
    return naive_reg, ipw_reg, prop_model


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "bias": round(float(np.mean(y_pred - y_true)), 4),
    }
