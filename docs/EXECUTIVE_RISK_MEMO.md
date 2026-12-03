# Credit Risk Committee Decision Memo

**To:** Chief Risk Officer, Head of Credit Policy, VP of Pricing & Finance  
**From:** Adedayo Adediran  
**Subject:** Reject Inference, Causal APR Pricing, and Macro-Shock Calibration Across 39.79M US Mortgage Records  

---

## Summary (3-minute read)

Standard credit stacks break in three predictable places:
1. **Selection bias:** Models trained only on booked loans miss the risk distribution of declined applicants—especially at high DTI, where more than half of applicants are rejected.
2. **Confounded pricing:** Historical rate cuts went disproportionately to prime borrowers, so correlation-based heuristics hand discounts to captive customers who would have funded anyway.
3. **Static calibration:** Point predictions and fixed error bars degrade quickly when rates or unemployment shift, as happened across the 2022–2024 US mortgage cycle.

Using **39.79 million real US mortgage applications (2022–2024 CFPB HMDA)**, **FRED macro series**, and a **counterfactual credit lifecycle benchmark** (clearly separated from the real data), four policy upgrades stand out:

| Decision Lever | Current / Naive Practice | Recommended Approach | Verified Result |
|---|---|---|---|
| **Targeted APR Offers (-150 bps)** | Blanket cut (`-$6.62`/offer) or Prime-only cut (`-$37.77`/offer) | **Structural Double ML (DR-Learner)** targeting elastic & payment-relieved segments (44.1% of offers) | **`+$47.77`/offer net profit** (`+$4.78M` per 100k offers; 80.9% precision) |
| **Spread Uncertainty Under Rate Shocks** | Static Split Conformal calibrated on 2022 (90.3% ID → drops to **86.5%** in 2023–24) | **Adaptive Conformal Inference (ACI)** self-calibrating online over 100-loan batches | **Restores 90.0% coverage** automatically across 160k OOT loans |
| **Target Definition & Stability** | Modeling raw coupon rate (PSI = **4.16, RED** from 2022 to 2024) | Anchor pricing models to **credit spread over APOR** (PSI = **0.063, GREEN**) | Keeps target distribution stationary across a +212 bps rate shock |
| **IFRS-9 / CCAR Reserve Planning** | Static 12-month PD snapshot | **36-month discrete-time survival hazard** + downturn LGD stress paths | Lifetime loss scales **3.28%** (Baseline) → **5.77%** (Adverse) → **8.86%** (Severely Adverse) |

---

## 1. Market Reality from 39.79M Real HMDA Applications (2022–2024)

- **Volume contraction:** Retail requested mortgage volume fell **35.8% YoY** from **$4.32T** (14.32M apps in 2022) to **$2.77T** (9.99M in 2023) and **$3.12T** (10.75M in 2024) as median originated rates jumped from **4.750%** to **6.875%**.
- **The DTI censoring cliff:** Across 17.1M first-lien retail decisions, denial rates stay between 11.2% and 15.5% under 50% DTI, then jump to **51.0% at DTI ≥ 50%** (62.6% denied for DTI, 20.4% for credit history).
- **Reject inference reality check:** On already-originated loans, IPW and Fuzzy Parceling moved OOT AUC by less than 0.002 (0.6668 → 0.6684). The real value is preventing under-estimation on marginal/declined pools: Fuzzy Parceling assigned **11.62%** risk to real Credit-History declines vs **7.62%** on originated loans.

---

## 2. Pricing Policy: Stop Subsidizing Captive Prime Borrowers

- Offering -150 bps to `FICO >= 720` loses **-$37.77 per approved offer** because super-prime branch borrowers already accept at high rates and show near-zero default elasticity.
- Offering -150 bps to everyone loses **-$6.62 per approved offer** as margin compression outweighs incremental volume.
- Decomposing the causal problem into cross-fitted **take-up elasticity** and **default-relief elasticity** via a Structural DR-Learner isolates the 44.1% of offers with positive net uplift, delivering **+$47.77 per approved offer** (57.5% of the theoretical omniscient oracle ceiling of +$83.11).
- *Assumption note:* Pricing profits come from the synthetic counterfactual oracle using labeled margin, cost-of-funds, and LGD assumptions; trust the policy ranking and segment tradeoffs rather than absolute dollar totals, and validate in production with a 5%–10% randomized pricing holdout.

---

## 3. Capital, Reserves & Regulatory Sign-Off (SR 11-7 & ECOA)

- **CCAR / IFRS-9 stress:** A +2.5pp unemployment shock lifts 36-month lifetime loss from **3.28% to 5.77%** (1.76x); a +4.5pp severely adverse shock lifts it to **8.86%** (2.70x).
- **Monotonicity:** Enforced inside gradient-boosted trees with **0 / 300 violations** across all constrained risk drivers.
- **ECOA Adverse Action codes:** Counterfactual risk contribution vs approved medians produces concrete top-3 denial drivers aligned with bank-reported HMDA denial reasons.
- **Fair Lending (9.4M purchase apps):** All major racial groups clear the 80% raw Adverse Impact Ratio threshold (`AIR = 0.833–1.027`), while raw approval gaps track underlying CLTV, DTI, and income distributions. Cash-flow and rent-payment underwriting pilots are recommended to safely expand credit access for thin-file borrowers.
