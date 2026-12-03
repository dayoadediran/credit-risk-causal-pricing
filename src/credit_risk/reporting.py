"""Publication-grade executive & technical visualizations for Credit Risk Portfolio."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Clean, modern visual theme (high-contrast executive slate + teal + coral)
plt.rcParams.update(
    {
        "figure.facecolor": "#0F172A",
        "axes.facecolor": "#1E293B",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#E2E8F0",
        "text.color": "#F8FAFC",
        "xtick.color": "#CBD5E1",
        "ytick.color": "#CBD5E1",
        "grid.color": "#334155",
        "grid.alpha": 0.45,
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
    }
)


def plot_hmda_macro_regime_shift(
    funnel_df: pd.DataFrame,
    dti_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Two-panel figure: US Mortgage Macro Shock (40M rows) & Reject Selection Bias by DTI."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)

    # Panel A: 2022 -> 2024 Volume & Rate Shock
    ax = axes[0]
    years = funnel_df["activity_year"].astype(str)
    x = np.arange(len(years))
    bars = ax.bar(x, funnel_df["total_requested_vol_trillions"], width=0.52, color="#38BDF8", alpha=0.88, label="Requested Volume ($T)")
    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.set_ylim(0, float(funnel_df["total_requested_vol_trillions"].max()) * 1.24)
    ax.set_ylabel("Requested Loan Volume ($ Trillions)", color="#38BDF8")
    ax.set_title("A. US Mortgage Regime Shift (2022–2024 HMDA)")
    ax.grid(axis="y", linestyle="--")
    for b, n_apps in zip(bars, funnel_df["total_applications"]):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.08,
            f"${b.get_height():.2f}T\n({n_apps/1e6:.1f}M apps)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color="#F8FAFC",
        )

    ax2 = ax.twinx()
    ax2.plot(
        x,
        funnel_df["median_interest_rate_pct"],
        color="#FB7185",
        marker="o",
        linewidth=2.6,
        markersize=8,
        label="Median Originated Rate (%)",
    )
    ax2.set_ylabel("Median Interest Rate (%)", color="#FB7185")
    ax2.tick_params(axis="y", colors="#FB7185")
    ax2.set_ylim(0, max(funnel_df["median_interest_rate_pct"].max() * 1.25, 8.5))

    # Panel B: Reject Selection Bias Across DTI Tiers
    axb = axes[1]
    labels = [s.split("_", 1)[1].replace("_", " ") for s in dti_df["dti_tier"]]
    y_pos = np.arange(len(labels))
    axb.barh(y_pos - 0.18, dti_df["censored_denial_rate_pct"], height=0.34, color="#F59E0B", label="Censored Denial Rate (%)")
    axb.barh(y_pos + 0.18, dti_df["originated_high_spread_risk_pct"], height=0.34, color="#2DD4BF", label="Originated High-Spread Rate (%)")
    axb.set_yticks(y_pos)
    axb.set_yticklabels(labels)
    axb.invert_yaxis()
    axb.set_xlabel("Share of Applications (%)")
    axb.set_title("B. Reject Bias: Censoring Surges in High-DTI Tiers")
    axb.grid(axis="x", linestyle="--")
    axb.legend(frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.8)

    fig.tight_layout(pad=2.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_conformal_regime_shift(
    conformal_summary: object,
    aci_trace: Dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Visualize Static Conformal coverage drop under 2022->2024 shock vs ACI recovery."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=180)

    # Panel A: Coverage Bar Comparison
    ax = axes[0]
    labels = ["2022 Holdout\n(In-Distribution)", "2023-24 OOT\n(Static Conformal)", "2023-24 OOT\n(Adaptive ACI)"]
    vals = [
        100.0 * conformal_summary.id_empirical_coverage,
        100.0 * conformal_summary.oot_static_coverage,
        100.0 * conformal_summary.oot_adaptive_coverage,
    ]
    colors = ["#38BDF8", "#FB7185", "#34D399"]
    bars = ax.bar(labels, vals, width=0.52, color=colors, alpha=0.92)
    ax.axhline(100.0 * conformal_summary.target_coverage, color="#FACC15", linestyle="--", linewidth=2, label="Target Coverage (90%)")
    ax.set_ylim(70, 98)
    ax.set_ylabel("Empirical Interval Coverage (%)")
    ax.set_title("A. Conformal Coverage Under 2022→2024 Rate Shock")
    ax.grid(axis="y", linestyle="--")
    ax.legend(frameon=True, facecolor="#0F172A", edgecolor="#334155")
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}%", ha="center", fontweight="bold")

    # Panel B: Rolling Adaptive Conformal Coverage Trajectory over OOT Stream
    ax2 = axes[1]
    cov = aci_trace["covered"]
    win = max(500, len(cov) // 40)
    rolling_cov = pd.Series(cov).rolling(win, min_periods=win // 2).mean().to_numpy() * 100.0
    step = max(1, len(rolling_cov) // 300)
    idx = np.arange(0, len(rolling_cov), step)
    ax2.plot(idx / 1000.0, rolling_cov[idx], color="#34D399", linewidth=2.2, label="ACI Rolling Coverage")
    ax2.axhline(100.0 * conformal_summary.oot_static_coverage, color="#FB7185", linestyle=":", linewidth=2.0, label="Static Conformal Avg")
    ax2.axhline(100.0 * conformal_summary.target_coverage, color="#FACC15", linestyle="--", linewidth=1.8, label="90% Target")
    ax2.set_xlabel("Out-of-Time Originated Loans Observed (Thousands)")
    ax2.set_ylabel("Rolling Coverage (%)")
    ax2.set_ylim(75, 97)
    ax2.set_title("B. Adaptive Conformal Inference (ACI) Self-Calibration")
    ax2.grid(True, linestyle="--")
    ax2.legend(frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.8)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_causal_pricing_and_survival(
    policy_df: pd.DataFrame,
    stress_curves: Dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Two-panel figure: Causal DR-Learner Pricing Profit Lift & IFRS-9 Stress Survival Curves."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)

    # Panel A: Causal Pricing Policy Profit Uplift
    ax = axes[0]
    short_names = [
        "Status Quo\n(No Cut)",
        "Blanket\n-150bps",
        "Naive Prime\nOnly Cut",
        "Causal DR\nLearner",
        "Oracle\nUpper Bound",
    ]
    vals = policy_df["incremental_profit_per_approved_usd"].to_numpy()
    colors = ["#64748B", "#FB7185", "#F59E0B", "#34D399", "#38BDF8"]
    bars = ax.bar(short_names[: len(vals)], vals, color=colors[: len(vals)], width=0.56)
    ax.axhline(0.0, color="#E2E8F0", linewidth=1.0)
    v_min = min(float(vals.min()), 0.0)
    v_max = max(float(vals.max()), 10.0)
    span = max(v_max - v_min, 20.0)
    ax.set_ylim(v_min - 0.18 * span, v_max + 0.22 * span)
    ax.set_ylabel("Incremental Expected Profit / Approved Offer ($)")
    ax.set_title("A. Causal Pricing (DR-Learner) vs Naive Heuristics")
    ax.grid(axis="y", linestyle="--")
    for b in bars:
        offset = 0.035 * span if b.get_height() >= 0 else -0.075 * span
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + offset,
            f"${b.get_height():+.0f}",
            ha="center",
            fontweight="bold",
            fontsize=9.2,
        )

    # Panel B: 36-Month Cumulative PD Term Structure Across Macro Stress Scenarios
    ax2 = axes[1]
    palette = ["#38BDF8", "#F59E0B", "#FB7185"]
    for (name, curve), c in zip(stress_curves.items(), palette):
        mob = np.arange(1, len(curve) + 1)
        ax2.plot(mob, 100.0 * curve, linewidth=2.6, color=c, label=name)
    ax2.axvline(12, color="#94A3B8", linestyle="--", linewidth=1.3, label="IFRS-9 Stage 1 (12m Horizon)")
    ax2.set_xlabel("Months on Book (MOB)")
    ax2.set_ylabel("Cumulative Probability of Default (%)")
    ax2.set_title("B. Survival PD Term Structure & CCAR Macro Stress")
    ax2.grid(True, linestyle="--")
    ax2.legend(frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.8)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_reject_inference_and_fairness(
    oracle_ri_df: pd.DataFrame,
    fair_lending_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Two-panel figure: Reject Inference Calibration on Rejected Book & Real ECOA Fair Lending Audit."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.1), dpi=180)

    # Panel A: Oracle Rejected Book — Actual vs Predicted Default Rate
    ax = axes[0]
    rej = oracle_ri_df[oracle_ri_df["population_slice"] == "Rejected_Book"]
    if len(rej) > 0:
        actual_pd = float(rej["actual_rate_pct"].iloc[0])
        names = [m.replace("_", "\n") for m in rej["model"]]
        preds = rej["predicted_rate_pct"].to_numpy()
        bars = ax.bar(names, preds, width=0.5, color=["#FB7185", "#38BDF8", "#34D399"][: len(preds)])
        ax.axhline(actual_pd, color="#FACC15", linestyle="--", linewidth=2.2, label=f"True Rejected-Book Default Rate ({actual_pd:.1f}%)")
        ax.set_ylabel("Default Probability on Rejected Applicants (%)")
        ax.set_title("A. Reject Inference: Closing Selection Bias on Declines")
        ax.grid(axis="y", linestyle="--")
        ax.legend(frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.8)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}%", ha="center", fontweight="bold")

    # Panel B: Real HMDA ECOA Fair Lending Adverse Impact Ratio (AIR)
    ax2 = axes[1]
    fl = fair_lending_df.head(5).copy()
    labels = [g.replace(" or ", "\n/ ") for g in fl["demographic_group"]]
    airs = fl["adverse_impact_ratio"].to_numpy()
    colors = ["#34D399" if v >= 0.80 else "#FB7185" for v in airs]
    y_pos = np.arange(len(labels))
    bars2 = ax2.barh(y_pos, airs, height=0.52, color=colors)
    ax2.axvline(0.80, color="#FACC15", linestyle="--", linewidth=2.0, label="ECOA 80% (Four-Fifths) Threshold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0.55, 1.15)
    ax2.set_xlabel("Raw Adverse Impact Ratio (vs White Reference)")
    ax2.set_title("B. Real HMDA (2023–24) ECOA Disparate Impact Audit")
    ax2.grid(axis="x", linestyle="--")
    ax2.legend(frameon=True, facecolor="#0F172A", edgecolor="#334155", fontsize=8.5)
    for b in bars2:
        ax2.text(b.get_width() + 0.01, b.get_y() + b.get_height() / 2, f"{b.get_width():.3f}", va="center", fontweight="bold", fontsize=9)

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
