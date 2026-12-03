# Credit Risk, Reject Inference and Causal Pricing

Most credit risk tutorials stop after training a binary default score on approved loans. In a real lending business, that is only the starting line. Once a model goes live, a risk team still has to deal with five harder problems: we never see whether declined applicants would have repaid, interest-rate swings break static pricing models, blanket rate discounts destroy margin, finance needs multi-year recession reserves rather than 12-month scores, and regulators require logical, explainable, and fair credit decisions.

This repository works through all five problems using **39,793,397 real US mortgage applications** (2022 to 2024 Consumer Financial Protection Bureau HMDA filings joined with Federal Reserve FRED rates) alongside a clearly separated **18,000-applicant simulator** (~115k monthly loan rows) for counterfactual questions that public origination data cannot answer (such as what a borrower would have done under a different interest rate, or how defaults unfold over 36 months).

---

## 1. What the 2022 to 2024 rate shock did to US mortgages (real HMDA data)

When the Federal Reserve raised rates in 2022 and 2023, the average 30-year mortgage rate jumped from **5.34%** to **6.81%**. Querying all 39.79 million real HMDA applications in DuckDB SQL shows how sharply the applicant funnel shifted:

| Year | Retail Applications | Requested Volume | Approval Rate | Median Originated Rate | Median Credit Spread | Avg Debt-to-Income |
|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 14,320,698 | $4.32T | 77.90% | 4.750% | 0.360% | 38.72% |
| 2023 | 9,986,258 | $2.77T | 75.05% | 6.875% | 0.389% | 40.55% |
| 2024 | 10,753,852 | $3.12T | 75.68% | 6.875% | 0.332% | 40.49% |

Two practical modeling lessons fall straight out of this real data:
- **Predict credit spread, not raw interest rate.** To measure how much a feature shifts over time, risk teams use the **Population Stability Index (PSI)**, where values under 0.10 mean stable data and anything above 0.25 signals major drift. Between 2022 and 2024, raw `interest_rate` hit a PSI of **4.16** (completely broken for a static model), while `rate_spread` (the extra rate charged above the prime market benchmark) stayed steady at **0.063**. Modeling spread over benchmark keeps pricing models intact across rate cycles.
- **Decline bias spikes sharply at high debt levels.** Across 17.1 million first-lien home loan decisions, denial rates stay under 16% when a borrower's **Debt-to-Income ratio (DTI, monthly debt payments divided by gross monthly income)** is below 50%. Once DTI crosses 50%, denials jump to **51.0%**. Any model trained only on approved borrowers never observes outcomes for half of that segment.

<p align="center"><img src="outputs/charts/01_hmda_40m_macro_and_selection_bias.png" alt="US mortgage volume, rate jump, and denial rates by DTI" width="740"></p>

---

## 2. Reject inference: handling outcomes we never see on declined loans (real HMDA + simulated)

**Reject inference** is the set of methods lenders use to account for declined applicants whose repayment behavior is missing. I compared a standard approved-only gradient-boosted tree against two industry approaches:
- **Inverse Probability Weighting (IPW):** Gives heavier weight to approved borrowers who look similar to declined applicants, using each applicant's estimated probability of approval.
- **Fuzzy Parceling:** Adds declined applicants back into training as fractional good/bad examples with a conservative risk multiplier (`1.22x` to `1.25x`).

On real 2023 to 2024 HMDA originations, ranking accuracy (**AUC**, the probability a model ranks a riskier loan above a safer one) barely moved across already-approved loans (**0.6668** Approved-Only vs **0.6675** IPW vs **0.6684** Fuzzy Parceling), and the same pattern held on the simulator (all ~0.901 AUC). The real value is calibration on the declined population: on real HMDA declines, Fuzzy Parceling estimated **10.85%** high-spread risk across all declines and **11.62%** for credit-history declines, compared to **7.62%** on originated loans. Reject inference is not an AUC trick; it keeps a lender from under-estimating losses when expanding credit cutoffs. *(Because IPW assumes approval only depended on observed columns, Fuzzy Parceling serves as a conservative stress check rather than exact ground truth.)*

---

## 3. Adaptive conformal error bars during a rate jump (real 160k OOT HMDA loans)

A single point forecast for a loan's pricing spread hides how wide actual errors can get when markets turn volatile. **Conformal prediction** wraps any machine learning model in a mathematical error bar guaranteed to contain the true outcome a chosen share of the time (here **90%**) as long as new loans resemble past loans.

When calibrated on 2022 HMDA originations:
- On a 2022 holdout, standard static intervals hit **90.3%** coverage (right on the 90% target, average width 1.95 percentage points).
- On 2023 to 2024 **out-of-time (OOT, future unseen period)** loans after rates surged, those same static intervals slipped to **86.5%** coverage. They stayed too narrow right when pricing noise increased.
- **Adaptive Conformal Inference (ACI)** fixed the miss without retraining the model. By watching recent errors in rolling batches of 100 loans and nudging the interval width slightly from 2.06 to 2.34 percentage points, coverage returned to **90.0%** across ~160,000 OOT loans.

<p align="center"><img src="outputs/charts/02_conformal_prediction_regime_shift.png" alt="Static vs adaptive conformal error bars across 2022 to 2024 rate shift" width="740"></p>

---

## 4. Causal APR pricing: who should actually get a rate discount? (simulated 18k offers)

Cutting a borrower's **Annual Percentage Rate (APR)** by 1.50% makes them more likely to accept the loan and eases their monthly payment burden, but it reduces interest income on every funded loan. Because public HMDA filings never show what a borrower would have done under a different offer, this module runs on the 18,000-applicant simulator where true counterfactual outcomes are known.

**Double Machine Learning (Double ML)** estimates the causal effect of a rate cut separately from borrower risk by cross-fitting propensity and outcome models out-of-fold. Instead of trying to predict noisy single-loan dollar profit directly, I split the problem into two causal pieces (how much the 1.50% discount lifts loan acceptance, and how much it lowers default) and plugged both into the expected net profit formula:

| Pricing Policy (1.50% Rate Discount, Simulated) | Share Discounted | Net Profit / Approved Offer | Projected Lift / 100k Offers | Correct Targeting Rate |
|---|---:|---:|---:|---:|
| No Discount (Baseline) | 0.0% | $0.00 | $0.00M | n/a |
| Blanket 1.50% Discount to Everyone | 100.0% | -$6.62 | -$0.66M | 58.1% |
| Discount Safe Prime Borrowers (`FICO >= 720`) | 53.6% | -$37.77 | -$3.78M | 50.4% |
| **Causal Double ML Policy** | **44.1%** | **+$47.77** | **+$4.78M** | **80.9%** |
| *Oracle Ceiling (Known Counterfactual Truth)* | *58.1%* | *+$83.11* | *+$8.31M* | *100.0%* |

Discounting safe prime borrowers lost the most money (**-$37.77** per offer) because they were already likely to accept and rarely defaulted, so the lender simply gave away interest margin. Targeting the **44.1%** of price-sensitive borrowers where acceptance lift outweighed lost margin earned **+$47.77** per offer. *(In production, a lender would validate this targeting rule with a randomized pricing A/B test.)*

---

## 5. Multi-year survival curves and recession reserves (simulated ~115k loan-months)

Under accounting standards like **IFRS 9** and **CECL**, lenders must reserve for **Expected Credit Loss (ECL, the discounted multi-year dollar losses expected over a loan's life)**, not just 12-month default odds. Expanding funded loans into monthly rows, I fit a discrete-time **survival (hazard) model** that tracks how default risk evolves month by month (peaking around months 9 to 15) alongside unemployment and **Loss Given Default (LGD, the share of loan balance lost after a borrower defaults)**:

- **Baseline (4.1% unemployment):** 8.06% 12-month default, 15.30% 36-month cumulative default, **3.28%** discounted lifetime loss ($0.729M lifetime reserve vs $0.469M 12-month reserve).
- **Adverse (+2.5% unemployment shock, 6.6% peak):** 36-month default rises to 21.24% and lifetime loss climbs to **5.77%** (**1.76x** baseline reserves).
- **Severely Adverse (+4.5% shock, 8.6% peak):** 36-month default reaches 27.42% and lifetime loss hits **8.86%** (**2.70x** baseline), because default frequency and loss severity rise together in downturns.

<p align="center"><img src="outputs/charts/03_causal_pricing_and_survival_stress.png" alt="Causal pricing profit comparison and 36-month recession stress curves" width="740"></p>

---

## 6. Model governance, decline reasons and fair lending (real HMDA data)

Regulated US lenders operate under **SR 11-7** (Federal Reserve guidance on model risk management) and **ECOA** (the Equal Credit Opportunity Act, which requires clear reasons when declining an applicant and prohibits unfair demographic disparities). Running these checks on the real HMDA models:

- **Monotonic constraints (0 illogical reversals across 300 tests per feature):** Constraining the boosted tree guarantees that higher DTI, higher **Loan-to-Value (LTV, loan amount divided by home value)**, or lower income can never make a borrower look safer.
- **Adverse action reason codes:** Comparing a declined applicant's features against an approved median borrower surfaces concrete decline reasons (for example, flagging *"Excessive Debt-to-Income Ratio"* as #1 on a real declined Arizona application at 65% DTI).
- **Fair-lending check across 9.4M real home-purchase applications:** Using the **Adverse Impact Ratio (AIR, a group's approval rate divided by the reference group's approval rate, where 0.80 is the standard regulatory screen)**, raw approval rates were 87.6% White (1.000), 89.9% Asian (1.027), 74.5% Black or African American (0.850), and 73.0% American Indian or Alaska Native (0.833). Every major group cleared 0.80, while the raw gaps aligned with higher average LTV (93.2% vs 84.7%), higher DTI (44.1% vs 39.4%), and lower median income ($81k vs $97k), highlighting why lenders test cash-flow and rent history to expand safe approvals.

<p align="center"><img src="outputs/charts/04_reject_inference_and_ecoa_fairness.png" alt="Reject inference on declined loans and HMDA fair-lending approval ratios" width="740"></p>

---

## Deeper docs and how to run

- Executive risk memo: [docs/EXECUTIVE_RISK_MEMO.md](docs/EXECUTIVE_RISK_MEMO.md)
- Math, SQL, and feature details: [docs/METHODOLOGY_DEEP_DIVE.md](docs/METHODOLOGY_DEEP_DIVE.md)
- Interactive Streamlit app: [app/dashboard.py](app/dashboard.py) | DuckDB SQL queries: `sql/hmda_01..04.sql`

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_real_data.py   # 39.8M real CFPB HMDA rows + FRED
python scripts/run_pipeline.py         # Full SQL, modeling, and charts
pytest -v
```

*Personal portfolio project by Adedayo Adediran ([github.com/dayoadediran](https://github.com/dayoadediran)) | MIT License*
