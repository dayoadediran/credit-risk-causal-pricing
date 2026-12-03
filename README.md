# Credit Risk, Reject Inference and Causal Pricing

How a lending risk team moves beyond a basic default score: handling selection bias on declined applicants, keeping pricing error bars honest during an interest-rate shock, deciding who should get an APR discount, sizing recession reserves, and passing fair-lending and model-risk checks.

**Data split (real vs simulated):**
- **Real public data:** **39,793,397 real US mortgage applications** (CFPB HMDA 2022 to 2024) joined with Federal Reserve (FRED) rates and unemployment. Used for the funnel SQL warehouse, drift audit (PSI), reject inference, adaptive conformal intervals, monotonic constraints, ECOA reason codes, and fair-lending ratios.
- **Simulated counterfactuals:** Public mortgage filings never show whether a declined applicant would have repaid, or whether a borrower would have accepted a different rate. A separate **18,000-applicant simulator (~115k monthly rows)** covers causal APR pricing and 36-month lifetime loss (ECL) stress testing, with all funding and loss margins explicitly labeled as assumptions.

## At a glance

| Stage | Core Question | Key Result | Data |
|---|---|---|---|
| **1. Rate Shock & Drift** | What broke when mortgage rates jumped from 4.75% to 6.88%? | Volume fell **35.8%** ($4.32T to $2.77T); raw rate PSI hit **4.16** (red) while credit spread PSI stayed **0.063** (stable) | Real (39.8M HMDA) |
| **2. Reject Inference** | Does ignoring declined borrowers hide risk? | Approved AUC barely moved (0.6668 vs 0.6684), but Fuzzy Parceling flagged **10.85%** high-spread risk on declines vs **7.62%** on originations | Real (HMDA) + Simulated |
| **3. Conformal Error Bars** | Do 2022 pricing intervals survive 2023 to 2024 rate hikes? | Static 90% intervals dropped to **86.5%** out-of-time; Adaptive Conformal Inference restored **90.0%** coverage without retraining | Real (160k OOT HMDA) |
| **4. Causal APR Pricing** | Who should get a 1.50% rate discount? | Prime-only discounts lost **-$37.77/offer**; blanket discounts lost **-$6.62**; Double ML earned **+$47.77/offer** (**80.9%** hit rate) | Simulated (18k offers) |
| **5. Lifetime Reserves (ECL)** | How much do 36-month reserves rise in a recession? | Lifetime loss rose from **3.28%** baseline to **5.77%** adverse (**1.76x**) and **8.86%** severely adverse (**2.70x**) | Simulated (~115k loan-months) |
| **6. SR 11-7 & ECOA** | Are scores logical, explainable, and fair? | **0/300** monotonic reversals; reason codes match real bank denials; all major groups clear the **0.80** raw Adverse Impact Ratio | Real (9.4M HMDA purchase) |

## Key visuals

<p align="center"><img src="outputs/charts/01_hmda_40m_macro_and_selection_bias.png" alt="US mortgage volume, rate jump, and denial rates by DTI" width="740"></p>
<p align="center"><img src="outputs/charts/02_conformal_prediction_regime_shift.png" alt="Static vs adaptive conformal error bars across 2022 to 2024 rate shift" width="740"></p>
<p align="center"><img src="outputs/charts/03_causal_pricing_and_survival_stress.png" alt="Causal pricing profit comparison and 36-month recession stress curves" width="740"></p>
<p align="center"><img src="outputs/charts/04_reject_inference_and_ecoa_fairness.png" alt="Reject inference on declined loans and HMDA fair-lending approval ratios" width="740"></p>

## What each piece proves

- **Model spread over benchmark, not raw interest rate (real HMDA):** Across 39.79M applications, raw mortgage rates shifted wildly (PSI 4.16) as FRED 30-year rates climbed from 5.34% to 6.81%, whereas `rate_spread` above benchmark stayed stable (PSI 0.063). Also, denial rates jumped from under 16% to **51.0%** once debt-to-income (DTI) hit 50%+, creating heavy selection bias if you only train on funded loans.
- **Reject inference is a calibration safeguard, not an AUC trick (real HMDA + simulated):** Inverse Probability Weighting (IPW) and Fuzzy Parceling barely change ranking AUC on already-approved loans, but prevent under-pricing losses when loosening cutoffs into higher-DTI segments.
- **Self-updating intervals beat static error bars under macro drift (real HMDA):** Split Conformal intervals calibrated in 2022 slipped from 90.3% to 86.5% coverage in 2023 to 2024; Adaptive Conformal Inference (ACI) tracked recent residual errors in batches of 100 loans and held **90.0%** coverage by modestly widening bands from 2.06 to 2.34 percentage points.
- **Separate acceptance lift from default lift when pricing (simulated):** Discounting safe prime borrowers (`FICO >= 720`) lost the most money (-$37.77/offer) because they were already likely to take the loan. Cross-fitted Double ML (DR-Learner) targeted 44.1% of offers and delivered +$47.77/offer. *(In production, this policy would be validated with a randomized pricing A/B test; see my companion experimentation repo.)*
- **Governance built in from day one (real HMDA):** Monotonic constraints guarantee higher DTI or lower income never lowers predicted risk (0 violations). Raw approval ratios across 9.4M home-purchase applications were 1.000 White (87.6%), 1.027 Asian (89.9%), 0.850 Black (74.5%), and 0.833 American Indian/Alaska Native (73.0%), pointing toward testing cash-flow and rent data to safely expand approvals.

## Plain-English terms
- **PSI (Population Stability Index):** Measures how much a feature shifted over time (under 0.10 = stable, over 0.25 = major drift).
- **Reject inference:** Estimating risk on declined applicants whose loan repayment is never observed.
- **Conformal prediction:** Turning a point prediction into an error bar guaranteed to cover the true value a set percent of the time (here 90%).
- **Double ML (Causal ML):** Estimating how much a price change *causes* a borrower to accept or repay, rather than just correlating rates with outcomes.
- **ECL (Expected Credit Loss):** Multi-year dollar reserve a lender sets aside for future defaults (IFRS 9 / CECL).

## Docs and quick start
- Executive memo: [docs/EXECUTIVE_RISK_MEMO.md](docs/EXECUTIVE_RISK_MEMO.md)
- Technical math & SQL walkthrough: [docs/METHODOLOGY_DEEP_DIVE.md](docs/METHODOLOGY_DEEP_DIVE.md)
- Dashboard: [app/dashboard.py](app/dashboard.py) | SQL warehouse: `sql/hmda_01..04.sql`

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_real_data.py   # 39.8M real CFPB HMDA rows + FRED
python scripts/run_pipeline.py         # Full SQL + ML + charts
pytest -v
```

*Author: Adedayo Adediran ([github.com/dayoadediran](https://github.com/dayoadediran)) | MIT License*
