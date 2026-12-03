# Methodology Deep Dive: Intuition First, Rigorous Math Second

This document explains *why* every modeling choice in this repository exists—first in plain English for non-technical partners, and then with the exact statistical formulation used in `src/credit_risk/`.

---

## 1. Why Standard Credit Models Fail: The Selection Bias Problem (Reject Inference)

### The Plain-English Intuition
Imagine a bouncer who only lets people wearing suits into a club, and then writes a report claiming *"100% of people in this city wear suits."* That is exactly what happens when a bank trains a credit risk model exclusively on **approved and funded loans**.

You only see whether someone defaulted (or what risk-adjusted credit spread they got) **if you approved them**. Everyone you declined is missing from your outcome table. If you later expand into near-prime borrowers, enter a new acquisition channel, or tighten cutoffs during a recession, a model trained only on historical approvals systematically misprices risk on the full **Through-The-Door (TTD)** population.

### The Formal Setup
Let $A_i \in \{0, 1\}$ denote whether applicant $i$ is observed (approved/originated) and $Y_i$ denote the credit outcome (12-month default or high-risk credit spread). A naive model learns:

$$P(Y_i = 1 \mid X_i, A_i = 1)$$

When deployment covers the full applicant pool $P(X)$, we implement two complementary bias-correction estimators in `src/credit_risk/reject_inference.py`:

1. **Stabilized Inverse Probability Weighting (IPW):**
   Estimate the historical selection propensity $\hat{e}(X_i) = P(A_i = 1 \mid X_i)$ across all applications (approved + declined), then weight each observed loan by:

   $$w_i = \text{clip}\!\left(\frac{P(A = 1)}{\hat{e}(X_i)},\; 0.25,\; 10.0\right)$$

   Under Missing-at-Random (MAR) / positivity ($\hat{e}(X) > 0$), minimizing weighted empirical loss consistently recovers the Through-The-Door risk distribution.

2. **Fuzzy Parceling (Soft Augmentation):**
   Because real-world underwriting often contains unobserved underwriter signals (*Missing Not At Random*, MNAR), we also generate fractional pseudo-outcomes for rejected applicants using conservatively scaled IPW probabilities $\tilde{p}_i = \text{clip}(\gamma \cdot \hat{p}_{\text{IPW}}(X_i), 0.005, 0.98)$ with $\gamma > 1$, weighting each reject as two soft rows: $(y=1, w=0.65\tilde{p}_i)$ and $(y=0, w=0.65(1-\tilde{p}_i))$.

---

## 2. Causal Pricing & Credit Policy Optimization (Cross-Fitted Double ML / DR-Learner)

### The Plain-English Intuition
A classic pricing mistake at fintechs and banks is looking at historical data, noticing that *"people who received lower APRs defaulted less and generated more profit,"* and concluding *"we should cut rates for everyone!"*

That confuses **correlation** with **causation**. Historically, lower rates were disproportionately offered to prime borrowers and direct-channel applicants—people who were *already* lower risk. Cutting APR by 250 bps triggers **three competing causal forces**:
1. **Take-Up Elasticity (+Volume):** Rate-sensitive borrowers are more likely to accept the offer instead of walking away to a competitor.
2. **Payment-Shock Relief (-Default):** Stretched near-prime borrowers with high DTI experience genuine default reduction when their monthly payment drops.
3. **Margin Compression (-Yield):** You give up 2.50% of annual interest spread on *every* funded borrower—including super-prime borrowers who would have accepted and paid on time anyway!

### The Formal Estimator (AIPW / DR-Learner)
In `src/credit_risk/causal_pricing.py`, we use **Cross-Fitted Doubly Robust (AIPW) Learning** (Kennedy, 2023; Chernozhukov et al., 2018) to estimate the Conditional Average Treatment Effect (CATE) of a rate cut $T_i \in \{0, 1\}$ on expected profit per approved offer $Y_i$:

$$\psi_i = \big(\hat{\mu}_1(X_i) - \hat{\mu}_0(X_i)\big) + \frac{T_i}{\hat{e}(X_i)}\big(Y_i - \hat{\mu}_1(X_i)\big) - \frac{1 - T_i}{1 - \hat{e}(X_i)}\big(Y_i - \hat{\mu}_0(X_i)\big)$$

where $\hat{e}(X_i), \hat{\mu}_0(X_i), \hat{\mu}_1(X_i)$ are estimated out-of-fold via $K$-fold cross-fitting to prevent overfitting bias. Regressing $\psi_i$ onto $X_i$ yields $\hat{\tau}(X_i) = \widehat{\mathbb{E}}[Y(1) - Y(0) \mid X_i]$. The optimal risk-adjusted pricing policy is simply:

$$\pi^*(X_i) = \mathbb{I}\!\big[\hat{\tau}_{\text{profit}}(X_i) > 0\big]$$

---

## 3. Discrete-Time Survival Analysis & IFRS-9 / CECL Lifetime ECL

### The Plain-English Intuition
A binary 12-month default classifier cannot tell a CFO **when** losses will hit, how fast loans **prepay**, or how much capital reserves must jump if unemployment spikes to 8.5% next year. Accounting standards (**IFRS-9** and **CECL**) explicitly require **time-to-default term structures** and **macroeconomic forward-looking stress scenarios**.

### The Formal Formulation
In `src/credit_risk/survival_ecl.py`, each funded loan is expanded into a person-period monthly panel up to right-censoring, prepayment, or default. We estimate the monthly conditional default hazard:

$$h_i(t \mid X_i, M_t) = P(T_i = t \mid T_i \ge t, X_i, M_t)$$

combining borrower fundamentals $X_i$, nonlinear loan seasoning basis functions (capturing the consumer credit default hump around months 9–15 on book), and time-varying macroeconomic unemployment $M_t$.

Cumulative survival and marginal default probabilities follow recursively:

$$S_i(t) = \prod_{k=1}^{t} \big(1 - h_i(k)\big), \qquad \text{mPD}_i(t) = S_i(t-1) \cdot h_i(t)$$

Discounted Lifetime Expected Credit Loss (ECL) integrates credit risk, amortizing exposure, and **downturn-sensitive Loss Given Default (LGD)**:

$$\text{ECL}_i = \sum_{t=1}^{H} \frac{\text{mPD}_i(t) \cdot \text{EAD}_i(t) \cdot \text{LGD}_i(M_t)}{(1 + r)^{t/12}}$$

---

## 4. Distribution-Free Uncertainty Under Macro Regime Shift (Conformal Prediction & ACI)

### The Plain-English Intuition
Point predictions lie by omission. Saying *"this borrower's fair risk spread is 0.85%"* hides whether the true spread could be 0.70%–1.00% (tight certainty) or 0.10%–2.20% (wild uncertainty). Worse, when macro conditions abruptly shift—like the **2022 → 2023/2024 US mortgage rate surge from ~3.5% to ~7%+**—static uncertainty intervals quietly break.

### Split Conformal & Adaptive Conformal Inference (ACI)
In `src/credit_risk/conformal_uncertainty.py`, we compute locally-scaled (heteroscedastic) nonconformity scores on a held-out 2022 calibration set:

$$s_i = \frac{|y_i - \hat{f}(X_i)|}{\hat{\sigma}(X_i)}$$

and form finite-sample prediction intervals $[\hat{f}(X) - \hat{q}_{1-\alpha}\hat{\sigma}(X),\; \hat{f}(X) + \hat{q}_{1-\alpha}\hat{\sigma}(X)]$.

When deployed Out-of-Time into the 2023–2024 rate shock, we track online miscoverage using **Adaptive Conformal Inference** (Gibbs & Candès, 2021):

$$\alpha_{t+1} = \text{clip}\!\Big(\alpha_t + \gamma(\alpha - \text{err}_t),\; 0.005,\; 0.50\Big)$$

dynamically widening or tightening intervals as macro volatility shifts so empirical coverage automatically self-corrects back to the 90% target.

---

## 5. SR 11-7 Model Risk Management & ECOA Fair Lending Governance

Every credit model deployed in a regulated bank or fintech must survive Model Risk Management (**Federal Reserve SR 11-7**) and Fair Lending (**ECOA / Regulation B**) scrutiny. In `src/credit_risk/governance_sr117.py`, we enforce four non-negotiable guardrails:

1. **Strict Monotonicity Constraints:** Tree splits in `HistGradientBoosting` are mathematically constrained (`monotonic_cst`) so higher DTI, higher CLTV, or more delinquencies can *never* lower predicted risk—verified empirically with **0 violations**.
2. **Population Stability Index (PSI):** Quantifies feature and score distribution shift between 2022 development data and 2024 Out-of-Time production cohorts ($<0.10$ Green, $0.10\text{–}0.25$ Amber, $>0.25$ Red).
3. **ECOA Adverse Action Reason Codes:** For any declined application, computes single-feature counterfactual risk lift relative to healthy approved medians, producing legally actionable top-3 denial reasons.
4. **Fair Lending Disparate Impact Audit:** Computes the **Adverse Impact Ratio (AIR)** against the 80% (Four-Fifths) benchmark on millions of real HMDA applications, separating raw approval gaps from underlying credit-risk distributions.
