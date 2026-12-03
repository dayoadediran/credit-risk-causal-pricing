# Credit Risk, Reject Inference and Causal Pricing

## Background
When someone applies for a home mortgage or personal loan, a lender has to make several connected decisions: should we approve this applicant, what interest rate should we offer, how confident are we in our pricing, and how much money should we set aside in case borrowers stop paying during a recession?

Most beginner data science projects only build one model that predicts default on loans that were already approved. In a real bank or fintech, that leaves major blind spots:
- We never see whether **declined applicants** would have paid back their loans.
- When market interest rates jump sharply (as US mortgage rates did from 2022 to 2024), static pricing models and fixed error bars quickly go stale.
- Offering interest-rate discounts to the wrong customers gives away profit to borrowers who would have taken the loan anyway.
- Banks cannot just deploy a black-box score. Regulators require lenders to prove their scores make logical sense, explain why someone was declined, and check for unfair gaps across demographic groups.

## Objective
This project walks through the full lending decision workflow to answer five practical questions:
1. How did the 2022 to 2024 interest-rate jump change who applied for mortgages, who got declined, and which model inputs stayed stable?
2. How much does ignoring declined applicants skew a lender's risk estimates?
3. How can a pricing model update its own error bars automatically when market rates shift?
4. How can a lender target a 1.50% interest-rate discount only to borrowers where the discount actually increases profit?
5. How much do 3-year cash reserves need to grow in a recession, and how do we verify that our model is logical, explainable, and fair?

## Data used (real vs simulated)
- **Real public mortgage data:** **39,793,397 real US mortgage applications** (2022 to 2024 Home Mortgage Disclosure Act, or **HMDA**, filings published by the Consumer Financial Protection Bureau), joined with Federal Reserve (**FRED**) 30-year mortgage rates and unemployment data. This real dataset powers the market funnel analysis, data-drift checks, reject inference, self-updating pricing error bars, and fair-lending audits.
- **Simulated unsecured / near-prime consumer loan book:** Public mortgage filings never show what a declined applicant would have done if approved, whether a borrower would have accepted a lower interest rate, or how monthly defaults unfold over 3 years. To test causal pricing and recession survival reserves honestly, I built a separate **18,000-applicant consumer loan simulator** (~115,000 monthly loan rows). *Note:* the simulator is intentionally scaled to a higher-risk unsecured / near-prime consumer book (8.1% 1-year and 15.3% 3-year baseline default, not prime 1% to 3% home mortgages) so rate-discount and recession-reserve tradeoffs show up clearly.

## Steps taken
1. **Built a fast SQL warehouse on 39.79M real mortgage rows:** Downloaded the raw 2022 to 2024 HMDA files (~15 GB of CSVs), cleaned messy debt-to-income text fields in DuckDB SQL, and compressed them into Parquet files so all 39.79M rows can be queried directly from disk.
2. **Checked how the rate shock changed the data:** Compared 2022 against 2023 and 2024 to measure application drop-offs, denial rates by debt level, and which features stayed stable over time.
3. **Tested ways to handle missing outcomes on declined applicants:** Compared a standard model trained only on approved loans against two methods that bring declined applicants back into training (**Inverse Probability Weighting** and **Fuzzy Parceling**).
4. **Built self-updating pricing error bars:** Trained a rate-spread model on 2022 loans, built 90% error bars around its predictions, and tested whether a self-updating method (**Adaptive Conformal Inference**) kept those error bars accurate on ~160,000 future 2023 to 2024 loans.
5. **Modeled targeted rate discounts (simulated):** Used causal machine learning (**Double ML**) on the 18,000-applicant simulator to estimate how a 1.50% interest-rate cut changes both loan acceptance and default risk, then compared targeted discounts against blanket and safe-borrower discounts.
6. **Built 3-year recession reserve models (simulated):** Modeled month-by-month default chances over 36 months under baseline, adverse, and severe recession unemployment scenarios.
7. **Ran bank governance and fairness audits (real HMDA):** Enforced logical score rules, generated plain decline reasons for real rejected applications, and checked raw approval ratios across 9.4 million real home-purchase applications.

---

## Key findings

### 1. What happened when mortgage rates jumped (real 39.79M HMDA applications)

| Year | Retail Applications | Requested Volume | Approval Rate | Median Originated Rate | Median Rate Spread | Avg Debt-to-Income |
|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 14,320,698 | $4.32T | 77.90% | 4.750% | 0.360% | 38.72% |
| 2023 | 9,986,258 | $2.77T | 75.05% | 6.875% | 0.389% | 40.55% |
| 2024 | 10,753,852 | $3.12T | 75.68% | 6.875% | 0.332% | 40.49% |

- **Mortgage demand fell 35.8% in one year** ($4.32T down to $2.77T) as average 30-year rates jumped from 5.34% to 6.81%.
- **Model the extra spread above market rates, not the raw interest rate.** Risk teams track how much a data column shifts over time using the **Population Stability Index (PSI)**, where anything under 0.10 is stable and anything above 0.25 is a red flag. Between 2022 and 2024, raw interest rates had a PSI of **4.16** (severely shifted), while **rate spread** (the extra rate charged above the standard prime market benchmark) stayed steady at **0.063**.
- **Denials spike sharply for high-debt borrowers.** Looking at 17.1 million primary home mortgages, denial rates stay under 16% when a borrower's **Debt-to-Income ratio (DTI, monthly debt payments divided by monthly income)** is below 50%. Once DTI reaches 50% or higher, denials jump to **51.0%**, meaning an approved-only model never sees outcomes for half of that group.

<p align="center"><img src="outputs/charts/01_hmda_40m_macro_and_selection_bias.png" alt="US mortgage volume, rate jump, and denial rates by DTI" width="740"></p>

### 2. Accounting for declined applicants (real HMDA + simulated)
**Reject inference** means estimating risk for declined applicants whose repayment is never observed. I tested two standard techniques alongside a normal approved-only tree model:
- **Inverse Probability Weighting (IPW):** Gives extra training weight to approved borrowers who look similar to declined ones.
- **Fuzzy Parceling:** Adds declined applicants into training as partial good/bad examples using a judgmental risk uplift (here **1.22x to 1.25x**, a standard conservative banking rule of thumb rather than a universal law, reflecting the reality that declined applicants usually carry extra negative clues outside the model).

On real 2023 to 2024 approved loans, ranking accuracy (**AUC**, where 0.50 is random guessing and 1.00 is perfect separation) barely changed (**0.6668** Approved-Only vs **0.6675** IPW vs **0.6684** Fuzzy Parceling). Where reject inference actually matters is estimating true risk levels on the declined group: on real HMDA declines, Fuzzy Parceling estimated **10.85%** high-spread risk across all declines and **11.62%** for people declined for credit history, versus **7.62%** on approved loans. It serves as a conservative stress check so a lender does not under-price risk when loosening approval cutoffs.

### 3. Self-updating error bars during a rate shock (real 160k future HMDA loans)
Instead of giving one single predicted rate spread, **conformal prediction** draws an error bar designed to cover the true outcome a chosen share of the time (here **90%**).
- Calibrated on 2022 loans, static error bars hit **90.3%** coverage on a 2022 test split, but slipped to **86.5%** on future 2023 to 2024 loans after rates surged.
- **Adaptive Conformal Inference (ACI)** watched recent misses in batches of 100 loans, slightly widened the error bar from 2.06 to 2.34 percentage points without retraining the model, and brought real coverage right back to **90.0%**.

<p align="center"><img src="outputs/charts/02_conformal_prediction_regime_shift.png" alt="Static vs adaptive conformal error bars across 2022 to 2024 rate shift" width="740"></p>

### 4. Targeting a 1.50% interest-rate discount (simulated 18k consumer loan offers)
Cutting a borrower's **Annual Percentage Rate (APR, yearly borrowing cost)** makes them more likely to accept the loan and slightly lowers default risk, but reduces interest earned on every funded loan. Using **causal machine learning (Double ML, which separates the true effect of a price change from background borrower traits)** on the 18,000-applicant consumer loan simulator:

*Here, **Profitable Discount Hit Rate** means the share of discounted offers where giving the 1.50% discount actually earned positive net profit (measured against the simulator's known alternate outcomes).*

| Pricing Policy (1.50% Rate Discount, Simulated) | Share Discounted | Net Profit / Approved Offer | Projected Lift / 100k Offers | Profitable Discount Hit Rate |
|---|---:|---:|---:|---:|
| No Discount (Baseline) | 0.0% | $0.00 | $0.00M | n/a |
| Give Everyone 1.50% Off | 100.0% | -$6.62 | -$0.66M | 58.1% |
| Discount Safe Prime Borrowers (`FICO >= 720`) | 53.6% | -$37.77 | -$3.78M | 50.4% |
| **Causal Double ML Policy** | **44.1%** | **+$47.77** | **+$4.78M** | **80.9%** |
| *Best Possible (If Future Were Known)* | *58.1%* | *+$83.11* | *+$8.31M* | *100.0%* |

Discounting the safest prime borrowers lost the most money (**-$37.77** per offer) because those customers were already likely to take the loan. Targeting the **44.1%** of rate-sensitive borrowers where extra loan volume outweighed lost interest earned **+$47.77** per offer. *(In a live bank, this rule would be confirmed with a randomized A/B test.)*

### 5. Three-year recession cash reserves (simulated ~115k consumer loan-months)
Under bank accounting rules (**IFRS 9** and **CECL**), lenders set aside **Expected Credit Loss (ECL, total expected dollar losses over a loan's full life)**. Running a month-by-month default model on the simulated unsecured / near-prime consumer loan book (higher baseline default than prime US mortgages) tied to unemployment and **Loss Given Default (LGD, the percent of the loan balance lost if a borrower defaults)**:
- **Baseline (4.1% unemployment):** 15.30% 3-year default rate and **3.28%** lifetime loss rate ($0.729M lifetime reserve vs $0.469M 1-year reserve).
- **Adverse Recession (6.6% peak unemployment):** 3-year default rises to 21.24% and lifetime loss climbs to **5.77%** (**1.76x** baseline).
- **Severe Recession (8.6% peak unemployment):** 3-year default reaches 27.42% and lifetime loss hits **8.86%** (**2.70x** baseline) because defaults and loss severity climb together.

<p align="center"><img src="outputs/charts/03_causal_pricing_and_survival_stress.png" alt="Causal pricing profit comparison and 36-month recession stress curves" width="740"></p>

### 6. Model safety rules, decline reasons and fair lending (real HMDA data)
US regulators enforce model-risk checks (**SR 11-7**) and fair-lending laws (**ECOA**, which requires clear decline reasons and bars unfair demographic bias):
- **No backwards predictions (0 failures across 300 checks per feature):** Built-in **monotonic rules** guarantee that higher debt, a higher **Loan-to-Value ratio (LTV, loan size divided by home price)**, or lower income can never make a borrower score as safer.
- **Clear decline reasons:** Comparing a declined applicant against a typical approved borrower surfaces human-readable reasons (for instance, flagging *"Excessive Debt-to-Income Ratio"* #1 for a real declined Arizona applicant at 65% DTI).
- **Fair-lending audit across 9.4M real home-purchase applications:** Comparing each group's approval rate against the reference group (called the **Adverse Impact Ratio**, where regulators use **0.80** as a standard screen), raw approval rates were 87.6% White (1.000), 89.9% Asian (1.027), 74.5% Black or African American (0.850), and 73.0% American Indian or Alaska Native (0.833). Every major group cleared 0.80, while the raw gaps aligned with higher average LTV (93.2% vs 84.7%), higher DTI (44.1% vs 39.4%), and lower median income ($81k vs $97k).

<p align="center"><img src="outputs/charts/04_reject_inference_and_ecoa_fairness.png" alt="Reject inference on declined loans and HMDA fair-lending approval ratios" width="740"></p>

---

## Deeper docs and how to run

- Executive risk memo: [docs/EXECUTIVE_RISK_MEMO.md](docs/EXECUTIVE_RISK_MEMO.md)
- Technical math & SQL details: [docs/METHODOLOGY_DEEP_DIVE.md](docs/METHODOLOGY_DEEP_DIVE.md)
- Interactive dashboard: [app/dashboard.py](app/dashboard.py) | SQL queries: `sql/hmda_01..04.sql`

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_real_data.py   # 39.8M real CFPB HMDA rows + FRED
python scripts/run_pipeline.py         # Full SQL, models, and charts
pytest -v
```

*Personal portfolio project by Adedayo Adediran ([github.com/dayoadediran](https://github.com/dayoadediran)) | MIT License*
