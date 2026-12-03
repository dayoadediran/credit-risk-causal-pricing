"""Split Conformal Prediction & Adaptive Conformal Calibration for Credit Risk.

Provides finite-sample, distribution-free prediction intervals for:
1. Continuous risk pricing / credit spread (`rate_spread` / `interest_rate`) via
   Split Conformal & Conformalized Residual Scaling (heteroscedastic intervals).
2. Out-of-Time (OOT) macro regime shift auditing (e.g., calibrating on 2022 HMDA
   and testing coverage degradation on 2023-2024 when rates surged from 3% to 7%+),
   plus Online Adaptive Conformal Inference (ACI, Gibbs & Candes 2021) to restore
   target coverage automatically during macro regime shifts!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class ConformalSummary:
    target_coverage: float
    id_empirical_coverage: float
    id_avg_width: float
    oot_static_coverage: float
    oot_static_width: float
    oot_adaptive_coverage: float
    oot_adaptive_width: float
    q_hat_static: float


def fit_split_conformal_quantile(
    y_cal: np.ndarray,
    y_pred_cal: np.ndarray,
    alpha: float = 0.10,
    scale_cal: np.ndarray | None = None,
) -> float:
    """Compute finite-sample corrected split conformal quantile q_hat at level 1 - alpha."""
    y_cal = np.asarray(y_cal, dtype=float)
    y_pred_cal = np.asarray(y_pred_cal, dtype=float)
    residuals = np.abs(y_cal - y_pred_cal)
    if scale_cal is not None:
        scale = np.maximum(np.asarray(scale_cal, dtype=float), 1e-4)
        scores = residuals / scale
    else:
        scores = residuals

    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def predict_conformal_intervals(
    y_pred: np.ndarray,
    q_hat: float,
    scale: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (lower, upper) prediction intervals around point predictions."""
    y_pred = np.asarray(y_pred, dtype=float)
    radius = q_hat * np.maximum(np.asarray(scale, dtype=float), 1e-4) if scale is not None else q_hat
    return y_pred - radius, y_pred + radius


def adaptive_conformal_inference(
    y_stream: np.ndarray,
    y_pred_stream: np.ndarray,
    scores_cal: np.ndarray,
    alpha: float = 0.10,
    gamma: float = 0.05,
    scale_stream: np.ndarray | None = None,
    batch_size: int = 100,
    window_size: int = 1500,
) -> Dict[str, np.ndarray]:
    """Run batch-updated Adaptive Conformal Inference (ACI) over an Out-of-Time stream.

    When a macro shock (e.g., 2022 -> 2023/2024 rate regime shift) causes static conformal
    intervals to under-cover, ACI dynamically adjusts the effective miscoverage target alpha_t
    and updates the sliding calibration window so long-run empirical coverage tracks 1 - alpha.
    """
    y_stream = np.asarray(y_stream, dtype=float)
    y_pred_stream = np.asarray(y_pred_stream, dtype=float)
    n_stream = len(y_stream)
    scale = (
        np.maximum(np.asarray(scale_stream, dtype=float), 1e-4)
        if scale_stream is not None
        else np.ones(n_stream, dtype=float)
    )

    window = list(np.asarray(scores_cal, dtype=float)[-window_size:])
    alpha_t = alpha

    lowers = np.empty(n_stream, dtype=float)
    uppers = np.empty(n_stream, dtype=float)
    covered = np.empty(n_stream, dtype=float)
    alpha_trace = np.empty(n_stream, dtype=float)

    for start in range(0, n_stream, batch_size):
        end = min(start + batch_size, n_stream)
        eff_level = float(np.clip(1.0 - alpha_t, 0.01, 0.999))
        q_t = float(np.quantile(window, eff_level))

        rad = q_t * scale[start:end]
        lo = y_pred_stream[start:end] - rad
        hi = y_pred_stream[start:end] + rad
        lowers[start:end] = lo
        uppers[start:end] = hi

        err = ((y_stream[start:end] < lo) | (y_stream[start:end] > hi)).astype(float)
        covered[start:end] = 1.0 - err
        alpha_trace[start:end] = alpha_t

        # ACI update: tighten alpha_t if batch miscoverage exceeded target alpha
        batch_err_rate = float(err.mean())
        alpha_t = float(np.clip(alpha_t + gamma * (alpha - batch_err_rate), 0.002, 0.50))

        # Slide calibration score buffer with newly observed nonconformity scores
        new_scores = np.abs(y_stream[start:end] - y_pred_stream[start:end]) / scale[start:end]
        window.extend(new_scores.tolist())
        if len(window) > window_size:
            window = window[-window_size:]

    return {
        "lower": lowers,
        "upper": uppers,
        "covered": covered,
        "width": uppers - lowers,
        "alpha_trace": alpha_trace,
    }


def evaluate_conformal_under_shift(
    y_cal: np.ndarray,
    pred_cal: np.ndarray,
    y_id: np.ndarray,
    pred_id: np.ndarray,
    y_oot: np.ndarray,
    pred_oot: np.ndarray,
    alpha: float = 0.10,
    scale_cal: np.ndarray | None = None,
    scale_id: np.ndarray | None = None,
    scale_oot: np.ndarray | None = None,
) -> Tuple[ConformalSummary, Dict[str, np.ndarray]]:
    """Compare Static Split Conformal vs Adaptive Conformal Inference across macro shift."""
    q_hat = fit_split_conformal_quantile(y_cal, pred_cal, alpha=alpha, scale_cal=scale_cal)

    lo_id, hi_id = predict_conformal_intervals(pred_id, q_hat, scale=scale_id)
    cov_id = float(np.mean((y_id >= lo_id) & (y_id <= hi_id)))
    w_id = float(np.mean(hi_id - lo_id))

    lo_oot, hi_oot = predict_conformal_intervals(pred_oot, q_hat, scale=scale_oot)
    cov_oot_static = float(np.mean((y_oot >= lo_oot) & (y_oot <= hi_oot)))
    w_oot_static = float(np.mean(hi_oot - lo_oot))

    cal_scores = np.abs(y_cal - pred_cal) / (
        np.maximum(scale_cal, 1e-4) if scale_cal is not None else 1.0
    )
    aci_res = adaptive_conformal_inference(
        y_stream=y_oot,
        y_pred_stream=pred_oot,
        scores_cal=cal_scores,
        alpha=alpha,
        scale_stream=scale_oot,
    )

    summary = ConformalSummary(
        target_coverage=round(1.0 - alpha, 4),
        id_empirical_coverage=round(cov_id, 4),
        id_avg_width=round(w_id, 4),
        oot_static_coverage=round(cov_oot_static, 4),
        oot_static_width=round(w_oot_static, 4),
        oot_adaptive_coverage=round(float(aci_res["covered"].mean()), 4),
        oot_adaptive_width=round(float(aci_res["width"].mean()), 4),
        q_hat_static=round(q_hat, 4),
    )
    return summary, aci_res
