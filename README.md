# Credit Risk, Reject Inference & Causal Pricing

_Python | DuckDB SQL | Monotonic Gradient Boosting | Double ML (DR-Learner) | Discrete-Time Survival | Adaptive Conformal Inference | MIT license_

This repo extends my credit risk work into four problems that standard approved-loan default models leave unsolved: **reject inference** (learning when half of high-risk applicants are never booked), **causal pricing** (deciding who actually deserves an APR cut without giving away margin), **uncertainty calibration across a real macro rate shock**, and **SR 11-7 / ECOA governance**. Every method is tied to a business policy decision and verified end to end from public data links below.

**Read this first.** This is a personal portfolio project, not employer work. I split the work cleanly into two tracks so there is zero ambiguity about what is real data and what is simulated:
- **Track A (real data):** **39,793,397 real US mortgage applications** from the 2022–2024 CFPB Home Mortgage Disclosure Act (HMDA) public Loan Application Registers, joined with Federal Reserve (FRED) macro series (`MORTGAGE30US`, `UNRATE`, `FEDFUNDS`). HMDA gives real approvals, real denials, real denial reasons, real offered rates and credit spreads, and real demographic fields for fair-lending audits—but it does *not* include post-origination monthly defaults.
- **Track B (synthetic counterfactual oracle):** Because no public origination register lets you observe what would have happened to a declined applicant or an unoffered APR, I pair Track A with a structural lending simulator (18,000 applicants, 114k+ monthly loan-performance rows) with known counterfactuals. Dollar margins, funding costs, and downturn LGD add-ons in Track B are my own labeled assumptions; trust the policy rankings and tradeoffs more than the exact dollar totals. I report mixed results honestly where extra complexity barely moved a metric.

| # | Module | Credit Risk Problem | Methods | Data |
|---|---|---|---|---|
| 1 | `hmda_warehouse` | Full-market macro shock, approval funnel, DTI censoring cliff & lender dispersion | Out-of-core DuckDB SQL over ZSTD Parquet | CFPB HMDA 2022–2024, **39.79M real rows** + FRED macro |
| 2 | `reject_inference` | Selection bias on declined applicants (through-the-door risk vs approved-only) | Naive Approved-Only vs IPW & Fuzzy Parceling monotonic GBMs | HMDA 2022→2023–24 OOT (**real**) + Counterfactual Oracle (**synthetic**) |
| 3 | `conformal_uncertainty` | Honest pricing-spread uncertainty intervals across the 2022→2024 Fed rate shock | Heteroscedastic Split Conformal vs Adaptive Conformal Inference (ACI) | CFPB HMDA 2022 train/cal → 2023–24 OOT (**real**) |
| 4 | `causal_pricing` | Targeted -150 bps APR offers under confounded historical pricing | Cross-fitted Structural Double ML (DR-Learner) vs blanket & prime-only heuristics | Counterfactual Oracle (**synthetic**, 18k apps) |
| 5 | `survival_ecl` | Multi-year default timing & IFRS-9 / CECL macro stress reserves | 36-month discrete-time hazard survival model + downturn LGD | Monthly loan panel (**synthetic**, ~115k rows) |
| 6 | `governance_sr117` | Model risk validation, drift, explainability & fair lending | PSI drift, monotonic constraints, ECOA adverse action codes, 80% rule AIR | CFPB HMDA 2022–2024 (**real**) |

## Headline charts

<p align="center"><img src="outputs/charts/01_hmda_40m_macro_and_selection_bias.png" alt="US mortgage macro regime shift and DTI reject censoring" width="780"></p>
<p align="center"><img src="outputs/charts/02_conformal_prediction_regime_shift.png" alt="Static vs Adaptive Conformal coverage under 2022-2024 rate shock" width="780"></p>
<p align="center"><img src="outputs/charts/03_causal_pricing_and_survival_stress.png" alt="Causal DR-Learner pricing policy lift and IFRS-9 CCAR stress curves" width="780"></p>
<p align="center"><img src="outputs/charts/04_reject_inference_and_ecoa_fairness.png" alt="Reject inference calibration and real HMDA ECOA fair lending audit" width="780"></p>

---

## 1. What 39.79M real mortgage applications show about regime shifts and censoring
**30-second version.** Before training any model, I queried all 39.79 million 2022–2024 HMDA records out-of-core in DuckDB to see how the Fed rate hike reshaped the US mortgage funnel and where underwriting selection bias actually lives.

**What it means for the business.**
- **Volume dropped 35.8% in one year.** Retail requested mortgage volume fell from **$4.32T** (14.32M applications in 2022) to **$2.77T** (9.99M in 2023) before stabilizing at **$3.12T** (10.75M in 2024), as median originated rates jumped from **4.750%** to **6.875%** (matching FRED `MORTGAGE30US`: 5.34% → 6.81%).
- **Censoring is not mild—it is a cliff.** Across 17.1M decisioned first-lien consumer mortgages, denial rates sit between 11.2% and 15.5% below 50% DTI, then jump to **51.0% at DTI ≥ 50%**. Any risk model trained only on originated loans never sees outcomes for more than half of high-DTI applicants.
- **Model credit spread, not raw interest rate.** Between 2022 and 2024, raw `interest_rate` had a Population Stability Index (PSI) of **4.16 (RED — severe shift)**, while `rate_spread` above APOR stayed at **0.063 (GREEN)**. Anchoring risk pricing to spread over benchmark keeps the target stationary when macro rates move.

| Activity Year | Retail Applications | Requested Volume | Approval Rate | Median Originated Rate | Median Spread | Avg DTI | FRED 30Y Rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 14,320,698 | $4.32T | 77.90% | 4.750% | 0.360% | 38.72% | 5.34% |
| 2023 | 9,986,258 | $2.77T | 75.05% | 6.875% | 0.389% | 40.55% | 6.81% |
| 2024 | 10,753,852 | $3.12T | 75.68% | 6.875% | 0.332% | 40.49% | 6.72% |

**How it works.** `scripts/download_real_data.py` pulls the official FFIEC/CFPB snapshot ZIPs for 2022, 2023, and 2024 (~15 GB uncompressed CSV), parses HMDA's mixed string/numeric DTI buckets cleanly in SQL, and writes 954 MB of ZSTD-compressed Parquet files. Four SQL files (`sql/hmda_01..04.sql`) query the full 39.79M-row lakehouse directly in DuckDB without loading the table into memory.

---

## 2. Reject inference: closing the blind spot on declined applicants
**30-second version.** When you only train on booked loans, you see the customers who passed your old underwriting rules—not everyone walking through the door. I compared a naive approved-only model against Inverse Probability Weighting (IPW) and Fuzzy Parceling on both real HMDA data and the counterfactual oracle.

**What it means for the business.**
- **Honest mixed finding on ranking vs. level:** On the 2023–2024 HMDA Out-of-Time originated book, ranking AUC barely changed across methods (Naive **0.6668**, IPW **0.6675**, Fuzzy Parceling **0.6684**). The same held on the synthetic oracle (Full-TTD AUC ~0.901 across all three). If you only look at AUC on already-approved loans, reject inference looks like wasted effort.
- **Where it actually changes decisions is risk level on the rejected pool.** On real HMDA denials, Fuzzy Parceling pushed predicted high-spread risk up to **10.85%** across all denied applicants—and **11.62%** specifically on applicants the bank actually rejected for **Credit History**—versus **7.62%** on originated loans. On the synthetic oracle (where true rejected-book default was 37.3%), Naive and IPW under-predicted the rejected book (36.2%–37.0%) while Fuzzy Parceling stayed conservative (41.3%) and improved approved-book AUC (0.8484 vs 0.8443).
- **Takeaway:** Do not expect reject inference to magically add 5 points of AUC. Use it to avoid under-pricing losses when expanding cutoffs into near-prime or high-DTI tiers, and always keep a small randomized explore/override slice so propensity weights stay bounded.

**How it works.** Propensity `P(observed | X)` is estimated across all applications (approved + declined) via regularized logistic regression with clipped stabilized weights (`[0.25, 10.0]`). Fuzzy Parceling imputes fractional good/bad pseudo-rows for declined applications with conservative risk uplift (`1.22x`–`1.25x`) and refits a monotonic `HistGradientBoostingClassifier`.

**Limits.** IPW assumes Missing-At-Random (no unobserved underwriter signals beyond `X`). Real underwriting almost always has some unobserved bureau or document signal, which is why Fuzzy Parceling is included as a conservative stress challenger rather than treated as exact truth.

---

## 3. Adaptive Conformal Prediction under the 2022 → 2024 rate shock
**30-second version.** A point estimate for credit spread hides how uncertain the quote is—and static error bars break when the macro regime changes. I calibrated 90% prediction intervals strictly on 2022 HMDA originations and tracked what happened when rates surged in 2023–2024.

**What it means for the business.**
- **In-distribution (2022 holdout):** Heteroscedastic Split Conformal hit **90.3%** empirical coverage against the 90.0% target (average width 1.95 percentage points).
- **Out-of-time macro shock (2023–2024):** Static intervals calibrated in 2022 **dropped to 86.5% coverage**—under-covering risk right when pricing desks needed tighter protection.
- **Online self-correction pays off:** Switching to **Adaptive Conformal Inference (ACI)** dynamically widened intervals from 2.06 to 2.34 pp as live residuals drifted and **restored coverage to exactly 90.0%** across ~160,000 Out-of-Time loans without retraining the base model.

**How it works.** Locally-scaled nonconformity scores `|y - f(x)| / sigma(x)` are calibrated on a 2022 holdout slice (`src/credit_risk/conformal_uncertainty.py`). During 2023–2024 Out-of-Time deployment, ACI updates the effective miscoverage target `alpha_t` every 100 loans on a 1,500-loan sliding score window whenever realized miscoverage drifts above 10%.

---

## 4. Causal pricing: stop giving rate cuts to captive prime borrowers
**30-second version.** Offering a -150 bps APR match raises customer take-up and slightly reduces payment-shock default, but cuts interest margin on every funded loan. Using cross-fitted Double ML (DR-Learner), I compared targeted causal pricing against a blanket cut and a standard "discount our safest prime borrowers" rule.

**What it means for the business.**

| Pricing Policy (-150 bps APR Match) | Share Discounted | Net Profit / Approved Offer | Projected Lift per 100k Offers | Positive-Uplift Precision |
|---|---:|---:|---:|---:|
| Status Quo (No Discount) | 0.0% | $0.00 | $0.00M | — |
| Blanket -150 bps Cut to All | 100.0% | -$6.62 | -$0.66M | 58.1% |
| Naive Prime-Only Cut (`FICO >= 720`) | 53.6% | -$37.77 | -$3.78M | 50.4% |
| **Causal Structural DR-Learner Policy** | **44.1%** | **+$47.77** | **+$4.78M** | **80.9%** |
| *Oracle Upper Bound (theoretical ceiling)* | *58.1%* | *+$83.11* | *+$8.31M* | *100.0%* |

- **The naive prime rule was the worst policy (-$37.77/offer).** Captive super-prime branch borrowers already had high acceptance odds and almost zero default elasticity—cutting their rate just burned interest margin.
- **Decomposing the causal problem beat direct profit regression.** Regressing noisy single-loan dollar profit directly had too much default-loss variance. Separating the estimator into two cleaner Doubly Robust causal models—**take-up elasticity** (`tau_takeup`) and **default relief** (`tau_pd`)—and plugging both into the loan profit equation lifted net profit to **+$47.77 per approved offer** (**+$85.54/offer better than the prime-only rule**) with **80.9% precision**.

**How it works.** Three-fold cross-fitted AIPW (DR-Learner) estimates propensity `P(T=1|X)` and outcome models `mu_0(X), mu_1(X)` out-of-fold to de-bias confounded historical rate offers (`src/credit_risk/causal_pricing.py`), then combines predicted counterfactual take-up and PD through expected net interest margin minus expected credit loss.

**Limits.** Evaluated on the synthetic counterfactual oracle (Track B) because real-world observational data never reveals a customer's profit under an unoffered price without a randomized pricing experiment.

---

## 5. Multi-year survival curves and IFRS-9 / CCAR macro stress testing
**30-second version.** A static 12-month default score cannot tell finance when losses will peak or how much reserves must rise in a recession. I modeled monthly default hazards over 36 months with seasoning curves and downturn-sensitive LGD.

**What it means for the business.**
- **Baseline (4.1% unemployment):** 8.06% 12-month PD, 15.30% 36-month cumulative PD, **3.28%** discounted lifetime loss rate ($0.729M Stage-2 lifetime ECL vs $0.469M Stage-1 12-month ECL on the test book).
- **Adverse (+2.5pp unemployment shock, 6.6% peak):** 36-month PD jumps to 21.24% and lifetime loss rate climbs to **5.77%** (**1.76x** baseline reserves).
- **Severely Adverse CCAR (+4.5pp shock, 8.6% peak):** 36-month PD reaches 27.42% and lifetime loss rate hits **8.86%** (**2.70x** baseline reserves), driven jointly by higher default hazards and downturn LGD expansion.

**How it works.** Person-period discrete-time hazard logistic regression (`src/credit_risk/survival_ecl.py`) combines borrower fundamentals, log/hump seasoning basis functions (peaking around months 9–15 on book), and time-varying unemployment, then compounds survival recursively and discounts monthly expected losses `mPD(t) * EAD(t) * LGD(t)`.

---

## 6. SR 11-7 governance, monotonic constraints and real ECOA fair lending
**30-second version.** A risk model that cannot be explained to a declined customer or defended to Model Risk Management will never leave staging. Every credit model here enforces strict monotonicity, generates ECOA adverse action reason codes, and runs a fair-lending disparate impact audit on real HMDA data.

**What it means for the business.**
- **Zero monotonicity violations (`0 / 300` per feature).** Higher DTI, higher CLTV, or lower income can never spuriously lower predicted risk.
- **ECOA Adverse Action codes match real bank denials.** On real denied HMDA applications (for example, an Arizona applicant denied for `Debt-to-income ratio` at 65% DTI), single-feature counterfactual substitution against approved medians surfaces *"Excessive Debt-to-Income (DTI) Ratio"* as the #1 adverse driver.
- **Real HMDA Fair Lending audit (9.4M first-lien home purchase apps, 2022–2024):** Raw approval rates are 87.6% (White, AIR 1.000), 89.9% (Asian, AIR 1.027), 74.5% (Black or African American, AIR 0.850), and 73.0% (American Indian or Alaska Native, AIR 0.833). Every major group sits above the 80% raw threshold, while raw gaps align with materially higher average CLTV (93.2% vs 84.7%), higher DTI (44.1% vs 39.4%), and lower median income ($81k vs $97k)—highlighting why fair-lending reviews should inspect both raw AIR and alternative credit-access levers (like cash-flow or rent-payment underwriting).

---

## What ties these together
1. **Regime shifts break static assumptions.** Raw mortgage rates drifted by PSI 4.16 in two years and broke static 90% conformal intervals; modeling spreads over benchmark plus adaptive conformal calibration kept both stable.
2. **Complexity has to pay in dollars, not just AUC.** Reject inference barely moved originated-book AUC (+0.0016), yet matters for loss sizing on declined segments; structural causal decomposition turned a -$37.77/offer heuristic into a +$47.77/offer pricing policy.
3. **Be explicit about what data can and cannot prove.** Pairing 39.79M real HMDA applications with a clearly labeled counterfactual oracle keeps real-market findings grounded while letting causal and multi-year stress methods be verified honestly.

---

## Repository structure and quick start

- **Executive memo (3-min read):** [docs/EXECUTIVE_RISK_MEMO.md](docs/EXECUTIVE_RISK_MEMO.md)
- **Full math & intuition guide:** [docs/METHODOLOGY_DEEP_DIVE.md](docs/METHODOLOGY_DEEP_DIVE.md)
- **Interactive policy lab:** [app/dashboard.py](app/dashboard.py)
- **SQL lakehouse queries:** `sql/hmda_01..04.sql` (39.79M real rows) and `sql/01..04.sql` (oracle lifecycle)

```bash
# 1. Environment setup
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Download & convert 39.79M real CFPB HMDA rows (2022-2024) + FRED macro to Parquet (~2 GB, ~3 min)
python scripts/download_real_data.py --years 2022 2023 2024

# 3. Run the end-to-end pipeline (runs Track A if Parquet is present + Track B Oracle)
python scripts/run_pipeline.py

# 4. Run unit and mathematical invariant tests (6/6 passing)
pytest -v

# 5. Launch interactive Streamlit decision lab
streamlit run app/dashboard.py
```
