# Credit Risk Committee Memo

**To:** Chief Risk Officer, Head of Credit Policy, VP of Pricing and Finance  
**From:** Adedayo Adediran  
**Subject:** Reject Inference, Targeted Rate Discounts, and Stress Calibration on 39.79M US Mortgage Records  

---

## Summary (3-minute read)

Consumer lending models usually run into three problems once they go live:
1. **Missing outcomes on declines:** Models trained only on approved loans never see how declined applicants behave, even though more than half of high-DTI applicants are rejected.
2. **Wrong targets for rate discounts:** Because lower rates were historically offered to prime borrowers, simple rules tend to discount customers who would have taken the loan anyway.
3. **Fixed error bars during rate shocks:** Static pricing intervals and 12-month default snapshots lose accuracy when interest rates or unemployment move fast, as happened from 2022 to 2024.

Using **39.79 million real US mortgage applications (2022 to 2024 CFPB HMDA)**, **FRED macro data**, and a separate **counterfactual loan simulator**, four practical changes stand out:

| Decision Area | Common Legacy Approach | Recommended Approach | Result |
|---|---|---|---|
| **Targeted 1.50% Rate Discounts** | Blanket cut (-$6.62/offer) or Prime-only cut (-$37.77/offer) | **Causal Double ML** targeting price-sensitive and payment-stretched borrowers (44.1% of offers) | **+$47.77 per approved offer** (+$4.78M per 100k offers, 80.9% accuracy) |
| **Pricing Error Bars in Rate Shocks** | Static 90% intervals calibrated on 2022 (90.3% in 2022, drops to 86.5% in 2023 to 2024) | **Adaptive Conformal Intervals** updating every 100 loans | Restores **90.0%** coverage across 160k out-of-time loans |
| **Choice of Pricing Target** | Predicting raw interest rate (PSI = **4.16**, severe drift from 2022 to 2024) | Predicting **rate spread over benchmark** (PSI = **0.063**, stable) | Target stays stable across a +2.12% rate jump |
| **Recession Reserve Planning** | Static 12-month default snapshot | **36-month monthly hazard model** + downturn loss severity | Lifetime loss rises from **3.28%** (Baseline) to **5.77%** (Adverse) and **8.86%** (Severely Adverse) |

---

## 1. What 39.79M Real HMDA Applications Show (2022 to 2024)

- **Sharp demand drop:** Retail requested mortgage volume fell **35.8%** in one year, from **$4.32T** (14.32M applications in 2022) to **$2.77T** (9.99M in 2023) and **$3.12T** (10.75M in 2024), as median originated rates jumped from **4.750%** to **6.875%**.
- **High-DTI censoring:** Across 17.1M first-lien retail decisions, denial rates sit between 11.2% and 15.5% below 50% DTI, then jump to **51.0%** at 50%+ DTI (62.6% declined for DTI, 20.4% for credit history).
- **Honest view on reject inference:** On already-originated loans, IPW and Fuzzy Parceling moved AUC by less than 0.002 (0.6668 to 0.6684). The real value is keeping loss estimates conservative on declined pools: Fuzzy Parceling scored real credit-history declines at **11.62%** risk versus **7.62%** on originated loans.

---

## 2. Pricing Policy: Stop Discounting Captive Prime Customers

- Giving a 1.50% discount to `FICO >= 720` lost **-$37.77 per approved offer** because prime branch customers already accepted at high rates and rarely defaulted.
- Giving everyone 1.50% off lost **-$6.62 per approved offer** because lower margin outweighed extra volume.
- Splitting the causal model into separate acceptance-lift and default-relief models targeted the 44.1% of offers with positive expected lift, earning **+$47.77 per approved offer** (57.5% of the theoretical known-truth ceiling of +$83.11).
- *Assumption note:* Pricing profits come from the Track B simulator using labeled margin, funding-cost, and LGD assumptions. Trust the policy rankings more than exact dollars, and test in production with a 5% to 10% randomized holdout.

---

## 3. Reserves, Explainability and Fair Lending (SR 11-7 and ECOA)

- **Recession stress:** A +2.5% unemployment shock lifts 36-month lifetime loss from **3.28% to 5.77%** (1.76x). A +4.5% severe shock lifts it to **8.86%** (2.70x).
- **Monotonicity:** Built into the tree model with **0 out of 300 violations** per feature.
- **Decline reason codes:** Comparing declined applicants to approved medians generates top-3 adverse action reasons that match bank-reported HMDA denial reasons.
- **Fair lending (9.4M purchase applications):** All major racial groups clear the 80% raw Adverse Impact Ratio rule (`0.833` to `1.027`). Raw approval gaps track differences in CLTV, DTI, and income, making cash-flow and rent-payment underwriting pilots the best next step for safely expanding thin-file approvals.
