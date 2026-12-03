# Credit Risk, Reject Inference and Causal Pricing

_Python | DuckDB SQL | Monotonic Gradient Boosting | Double ML | Survival Models | Conformal Intervals | MIT license_

Six modules covering the credit risk questions that show up once a lender moves past a basic default score: what happens to our models when we never see outcomes for declined applicants, how to price an interest-rate discount without giving away margin, how to keep error bars honest when interest rates jump, how much to reserve in a recession, and how to check fairness and explain declines.

**How to read this:** every section has a *30-second version* (plain English for anyone), a *what it means for the business* section (product, finance, and risk leaders), and a *how it works* section (analysts and modelers). Code, SQL queries, tables, and charts are in the folders below.

**Honesty note:** this is a personal portfolio project, not employer work. I keep real public data and simulated counterfactuals clearly separated:
- **Real data (Track A):** **39,793,397 real US mortgage applications** from the 2022 to 2024 CFPB Home Mortgage Disclosure Act (HMDA) public files, joined with Federal Reserve (FRED) interest rate and unemployment data. HMDA has real approvals, real denials, real denial reasons, real interest rates and credit spreads, and real demographic fields for fair-lending checks, but it does not track monthly defaults after a loan closes.
- **Simulated counterfactuals (Track B):** Public origination files cannot show whether a declined applicant would have paid back, or whether a borrower would have accepted a different interest rate. To test those questions honestly, I built a 18,000-applicant simulator (114k+ monthly loan rows) where the alternate outcomes are known. All dollar margins, funding costs, and loss assumptions in Track B are my own labeled assumptions, so trust the rankings and tradeoffs more than exact dollar totals. I kept mixed results in where extra complexity barely moved a metric.

| # | Module | Question | Method | Data |
|---|---|---|---|---|
| 1 | `hmda_warehouse` | What happened to the US mortgage market when rates jumped from 2022 to 2024? | Out-of-core DuckDB SQL on Parquet | CFPB HMDA 2022 to 2024, **39.79M real rows** + FRED macro |
| 2 | `reject_inference` | How much does ignoring declined applicants distort our risk view? | Approved-only model vs Inverse Probability Weighting (IPW) and Fuzzy Parceling | HMDA 2022 to 2024 (**real**) + Counterfactual simulator (**synthetic**) |
| 3 | `conformal_uncertainty` | How do we keep pricing error bars accurate when interest rates surge? | Split Conformal vs Adaptive Conformal Inference (self-updating intervals) | CFPB HMDA 2022 train/cal, 2023 to 2024 test (**real**) |
| 4 | `causal_pricing` | Who should actually get a 1.50% rate discount, and who should not? | Cross-fitted Double ML (DR-Learner) vs blanket and prime-only discounts | Counterfactual simulator (**synthetic**, 18k applicants) |
| 5 | `survival_ecl` | When do defaults happen, and how much do reserves rise in a recession? | 36-month monthly hazard model + downturn LGD stress paths | Monthly loan panel (**synthetic**, ~115k rows) |
| 6 | `governance_sr117` | Can we explain declines, prevent illogical score jumps, and audit fairness? | PSI drift checks, monotonic constraints, ECOA reason codes, 80% fair-lending rule | CFPB HMDA 2022 to 2024 (**real**) |

## Headline charts

<p align="center"><img src="outputs/charts/01_hmda_40m_macro_and_selection_bias.png" alt="US mortgage volume, rate jump, and denial rates by DTI" width="760"></p>
<p align="center"><img src="outputs/charts/02_conformal_prediction_regime_shift.png" alt="Static vs adaptive conformal error bars across 2022 to 2024 rate shift" width="760"></p>
<p align="center"><img src="outputs/charts/03_causal_pricing_and_survival_stress.png" alt="Causal pricing profit comparison and 36-month recession stress curves" width="760"></p>
<p align="center"><img src="outputs/charts/04_reject_inference_and_ecoa_fairness.png" alt="Reject inference on declined loans and HMDA fair-lending approval ratios" width="760"></p>

---

## 1. The full applicant funnel (what happened when rates jumped from 2022 to 2024)
**30-second version.** Before building any model, I ran SQL across all 39.79 million US mortgage applications from 2022 to 2024 to see how higher interest rates changed who applied, who got declined, and which risk features stayed stable.

**What it means for the business.**
- **Volume fell 35.8% in one year.** Retail mortgage demand dropped from **$4.32T** (14.32M applications in 2022) to **$2.77T** (9.99M in 2023), then recovered slightly to **$3.12T** (10.75M in 2024). Median originated mortgage rates rose from **4.750%** to **6.875%** over the same window (matching FRED 30-year rates moving from 5.34% to 6.81%).
- **More than half of high-debt applicants are declined.** Across 17.1M first-lien home loan decisions, denial rates stay between 11.2% and 15.5% when debt-to-income (DTI) is below 50%. Once DTI hits 50% or higher, the denial rate jumps to **51.0%**. Any model trained only on approved loans misses outcomes for half of that group.
- **Model credit spread, not raw interest rate.** Comparing 2022 to 2024, raw `interest_rate` shifted heavily with a Population Stability Index (PSI) of **4.16** (red alert). By contrast, `rate_spread` (the extra rate charged above the prime market benchmark) had a PSI of **0.063** (green, stable). Pricing models hold up much better over rate cycles when they predict spread over benchmark instead of raw coupon rate.

| Year | Retail Applications | Requested Volume | Approval Rate | Median Originated Rate | Median Spread | Avg DTI | FRED 30Y Rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 14,320,698 | $4.32T | 77.90% | 4.750% | 0.360% | 38.72% | 5.34% |
| 2023 | 9,986,258 | $2.77T | 75.05% | 6.875% | 0.389% | 40.55% | 6.81% |
| 2024 | 10,753,852 | $3.12T | 75.68% | 6.875% | 0.332% | 40.49% | 6.72% |

**How it works.** `scripts/download_real_data.py` downloads the official FFIEC/CFPB snapshot ZIPs for 2022, 2023, and 2024 (~15 GB of CSV), cleans HMDA's mixed bucket/numeric DTI strings in SQL, and writes 954 MB of ZSTD Parquet files. Four SQL files (`sql/hmda_01..04.sql`) query all 39.79M rows directly in DuckDB without loading the table into memory.

---

## 2. Reject inference (dealing with outcomes we never see on declined loans)
**30-second version.** A lender only sees loan performance for people it approved. I tested whether weighting approved loans to look like all applicants (IPW) or assigning estimated risk to declined loans (Fuzzy Parceling) improves accuracy compared to a standard approved-only model.

**What it means for the business.**
- **Do not expect a big AUC jump on already-approved loans.** On real 2023 to 2024 HMDA originations, ranking AUC barely moved: Approved-Only scored **0.6668**, IPW scored **0.6675**, and Fuzzy Parceling scored **0.6684**. The same pattern held on the simulator (all three around 0.901 AUC).
- **The difference shows up in risk levels on the declined population.** On real HMDA declines, Fuzzy Parceling estimated **10.85%** high-spread risk across all declined borrowers and **11.62%** for people the bank actually rejected for credit history, compared to **7.62%** on originated loans. On the simulator (where true default on declined loans was 37.3%), Approved-Only and IPW under-predicted the declined book (36.2% to 37.0%), while Fuzzy Parceling stayed conservative (41.3%).
- **Takeaway:** Reject inference is not an AUC trick. It is a safeguard so a lender does not under-estimate losses when loosening credit cutoffs into near-prime or higher-DTI segments. Keeping a small random approval slice (5% to 8%) makes propensity weights far more reliable in production.

**How it works.** First, a logistic model estimates the probability that an applicant was approved/originated given their features. IPW reweights approved loans by the inverse of that probability (clipped to `[0.25, 10.0]`). Fuzzy Parceling adds declined applications as fractional good/bad pseudo-rows with a conservative risk multiplier (`1.22x` to `1.25x`) and refits a monotonic gradient-boosted tree.

**Limits.** IPW assumes the lender's old approval decision only depended on fields inside the data. Real underwriters often see extra documents or bureau signals, which is why Fuzzy Parceling is included as a conservative stress check rather than treated as exact truth.

---

## 3. Adaptive error bars (keeping uncertainty honest during a rate shock)
**30-second version.** Giving a single predicted rate spread hides how wide the real error could be. I built 90% error bars (conformal prediction intervals) using 2022 data and tested whether those error bars stayed reliable when mortgage rates jumped in 2023 and 2024.

**What it means for the business.**
- **In 2022 (normal holdout):** Static error bars hit **90.3%** coverage against the 90.0% target (average width 1.95 percentage points).
- **In 2023 to 2024 (after the rate jump):** Those same static 2022 error bars slipped to **86.5%** coverage. They became too narrow right when market pricing got noisier.
- **Self-updating error bars fixed the miss without retraining the model.** Using Adaptive Conformal Inference (ACI), the interval watched recent errors in batches of 100 loans, widened slightly from 2.06 to 2.34 percentage points, and brought coverage right back to **90.0%** across ~160,000 out-of-time loans.

**How it works.** On a 2022 calibration split, we compute residual error scaled by a local uncertainty model (`src/credit_risk/conformal_uncertainty.py`). On 2023 to 2024 loans, ACI adjusts the target error rate up or down every 100 loans over a rolling 1,500-loan buffer so empirical coverage tracks 90%.

---

## 4. Causal pricing (who should actually get a lower rate)
**30-second version.** Cutting a borrower's APR by 1.50% makes them more likely to accept the loan and slightly lowers payment stress, but it reduces interest income on every funded loan. I used causal ML (Double ML) to separate customers who truly need the discount from customers who would take the loan anyway.

**What it means for the business.**

| Pricing Rule (1.50% Rate Discount) | Share Given Discount | Net Profit per Approved Offer | Projected Lift per 100k Offers | Share That Actually Gained Profit |
|---|---:|---:|---:|---:|
| No Discount (Status Quo) | 0.0% | $0.00 | $0.00M | none |
| Give Everyone 1.50% Off | 100.0% | -$6.62 | -$0.66M | 58.1% |
| Discount Prime Borrowers (`FICO >= 720`) | 53.6% | -$37.77 | -$3.78M | 50.4% |
| **Causal Double ML Policy** | **44.1%** | **+$47.77** | **+$4.78M** | **80.9%** |
| *Best Possible (Known Truth Ceiling)* | *58.1%* | *+$83.11* | *+$8.31M* | *100.0%* |

- **Discounting the safest prime borrowers lost the most money (-$37.77 per offer).** Captive prime branch customers were already likely to accept and rarely defaulted, so lowering their rate just gave away interest margin.
- **Giving everyone a discount also lost money (-$6.62 per offer).** Extra loan volume did not cover the lost margin across the whole book.
- **Splitting the causal problem into two pieces worked far better than predicting dollar profit directly.** Single-loan dollar profit is noisy because defaults are rare and large. Estimating two separate causal effects (how much a rate cut lifts acceptance, and how much it lowers default) and plugging them into the loan profit formula delivered **+$47.77 per approved offer** (**80.9%** targeting accuracy).

**How it works.** Three-fold cross-fitted Doubly Robust (AIPW) models estimate treatment propensity and counterfactual acceptance and default rates out-of-fold (`src/credit_risk/causal_pricing.py`), then calculate expected net profit with and without the 1.50% discount.

**Limits.** This module runs on the Track B simulator because observational HMDA data does not show what a borrower would have done under a different rate offer. In a live bank, you would validate this policy with a 5% to 10% randomized pricing test.

---

## 5. Multi-year survival and recession reserves (IFRS 9 and CCAR stress)
**30-second version.** A 12-month default score cannot tell finance when losses will peak or how much reserves need to grow in a recession. I built a 36-month monthly hazard model that links default risk and loss severity to unemployment.

**What it means for the business.**
- **Baseline (4.1% unemployment):** 8.06% 12-month default rate, 15.30% 36-month cumulative default rate, and **3.28%** discounted lifetime loss rate ($0.729M lifetime reserve vs $0.469M 12-month reserve on the test book).
- **Adverse (+2.5% unemployment shock, 6.6% peak):** 36-month default rises to 21.24% and lifetime loss climbs to **5.77%** (**1.76x** baseline reserves).
- **Severely Adverse (+4.5% shock, 8.6% peak):** 36-month default reaches 27.42% and lifetime loss hits **8.86%** (**2.70x** baseline reserves), because both defaults and loss severity (LGD) rise together during downturns.

**How it works.** Each funded loan is expanded into monthly rows (`src/credit_risk/survival_ecl.py`). A discrete-time hazard logistic model combines borrower features, loan age curves (peaking around months 9 to 15), and monthly unemployment, then discounts monthly expected losses over 36 months.

---

## 6. Model governance, decline reasons and fair lending (SR 11-7 and ECOA)
**30-second version.** Regulated lenders have to prove their models behave sensibly, give clear reasons when someone is declined, and check for unfair gaps across demographic groups. I ran all three checks directly on the real HMDA models.

**What it means for the business.**
- **Zero illogical score reversals (0 out of 300 checks per feature).** Monotonic constraints inside the tree model guarantee that higher DTI, higher loan-to-value, or lower income can never lower predicted risk.
- **Decline reason codes match real bank decisions.** For actual declined HMDA applicants (for example, an Arizona applicant declined for DTI at 65% DTI), comparing each feature against an approved median borrower surfaces *"Excessive Debt-to-Income (DTI) Ratio"* as the #1 reason.
- **Real HMDA fair-lending check (9.4M home purchase applications, 2022 to 2024):** Raw approval rates were 87.6% for White applicants (reference 1.000), 89.9% for Asian (1.027), 74.5% for Black or African American (0.850), and 73.0% for American Indian or Alaska Native (0.833). Every major group cleared the 80% raw Adverse Impact Ratio benchmark, while raw gaps tracked higher average loan-to-value (93.2% vs 84.7%), higher DTI (44.1% vs 39.4%), and lower median income ($81k vs $97k). That points toward testing alternative underwriting data (like rent or cash-flow history) to safely approve more thin-file borrowers.

---

## Main takeaways
1. **Rate shocks break fixed assumptions.** Raw mortgage rates drifted by PSI 4.16 in two years and pushed static 90% error bars down to 86.5%. Modeling spread over benchmark plus self-updating conformal intervals kept both stable.
2. **Test complexity in dollars, not just AUC.** Reject inference barely moved AUC on approved loans (+0.0016), yet matters for pricing risk on declined pools. Causal decomposition turned a -$37.77 prime-only discount rule into a +$47.77 targeted policy.
3. **Keep real data and simulations strictly separate.** Using 39.79M real HMDA applications alongside a clearly labeled simulator keeps market facts real while letting causal and multi-year stress methods be checked honestly.

---

## Project layout and how to run

- **Short executive memo:** [docs/EXECUTIVE_RISK_MEMO.md](docs/EXECUTIVE_RISK_MEMO.md)
- **Math and technical guide:** [docs/METHODOLOGY_DEEP_DIVE.md](docs/METHODOLOGY_DEEP_DIVE.md)
- **Interactive Streamlit dashboard:** [app/dashboard.py](app/dashboard.py)
- **SQL queries:** `sql/hmda_01..04.sql` (39.79M real HMDA rows) and `sql/01..04.sql` (simulator)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download and convert 39.79M real CFPB HMDA rows (2022-2024) + FRED macro to Parquet
python scripts/download_real_data.py --years 2022 2023 2024

# Run both tracks and generate tables and charts
python scripts/run_pipeline.py

# Run tests (6/6 passing)
pytest -v

# Open interactive dashboard
streamlit run app/dashboard.py
```
