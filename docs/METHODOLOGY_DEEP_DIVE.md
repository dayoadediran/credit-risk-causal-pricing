# Methodology Guide: Plain English First, Exact Math Second

This guide explains why each method in `src/credit_risk/` is used, starting with a plain-English summary and then showing the exact statistical setup.

---

## 1. Reject Inference (Fixing Selection Bias on Declined Applicants)

### Plain-English Idea
If a lender only trains a risk model on people it approved in the past, the model never sees outcomes for people it turned away. That creates a blind spot whenever the lender expands into near-prime borrowers or changes underwriting cutoffs.

### Statistical Setup (`reject_inference.py`)
Let $A_i \in \{0, 1\}$ indicate whether applicant $i$ was observed (approved/originated) and $Y_i$ be the risk outcome. A standard model learns $P(Y_i = 1 \mid X_i, A_i = 1)$. We compare it against two bias-correction approaches:

1. **Stabilized Inverse Probability Weighting (IPW):**
   Estimate historical approval probability $\hat{e}(X_i) = P(A_i = 1 \mid X_i)$ across all applications, then weight each observed loan by:

   $$w_i = \text{clip}\!\left(\frac{P(A = 1)}{\hat{e}(X_i)},\; 0.25,\; 10.0\right)$$

2. **Fuzzy Parceling (Soft Augmentation):**
   Because real underwriting can include unobserved signals, we also include declined applicants as fractional good/bad pseudo-rows using conservatively scaled IPW probabilities $\tilde{p}_i = \text{clip}(\gamma \cdot \hat{p}_{\text{IPW}}(X_i), 0.005, 0.98)$ with $\gamma > 1$, weighted at $0.65\tilde{p}_i$ (bad) and $0.65(1 - \tilde{p}_i)$ (good).

---

## 2. Causal Pricing with Cross-Fitted Double ML (DR-Learner)

### Plain-English Idea
Looking at historical loans and seeing that lower APRs had higher profits does not mean cutting rates raises profit. Lower rates were historically offered to safer customers. A 1.50% rate cut causes three competing effects: higher customer acceptance (good), lower payment-shock default for stretched borrowers (good), and lower interest margin on every funded loan (bad).

### Statistical Setup (`causal_pricing.py`)
We use Cross-Fitted Doubly Robust (AIPW) learning to estimate the causal effect of a rate cut $T_i \in \{0, 1\}$ under confounded historical targeting:

$$\psi_i = \big(\hat{\mu}_1(X_i) - \hat{\mu}_0(X_i)\big) + \frac{T_i}{\hat{e}(X_i)}\big(Y_i - \hat{\mu}_1(X_i)\big) - \frac{1 - T_i}{1 - \hat{e}(X_i)}\big(Y_i - \hat{\mu}_0(X_i)\big)$$

where $\hat{e}, \hat{\mu}_0, \hat{\mu}_1$ are estimated out-of-fold. Instead of regressing noisy dollar profit directly, we estimate two lower-variance causal effects separately (take-up lift $\hat{\tau}_{\text{takeup}}$ and default reduction $\hat{\tau}_{\text{PD}}$) and combine them inside the expected loan profit equation, offering the discount only when $\widehat{\Delta \text{Profit}}(X_i) > 0$.

---

## 3. Discrete-Time Survival Analysis and IFRS 9 / CECL Reserves

### Plain-English Idea
Finance teams need to know *when* defaults occur across the life of a loan and how reserves jump if unemployment spikes.

### Statistical Setup (`survival_ecl.py`)
Each funded loan is expanded into monthly rows up to default, early payoff, or observation cutoff. We estimate the monthly default probability given survival to month $t$:

$$h_i(t \mid X_i, M_t) = P(T_i = t \mid T_i \ge t, X_i, M_t)$$

using borrower features $X_i$, loan-age seasoning curves, and monthly unemployment $M_t$. Cumulative survival is $S_i(t) = \prod_{k=1}^{t} (1 - h_i(k))$, marginal monthly default is $\text{mPD}_i(t) = S_i(t-1) h_i(t)$, and discounted lifetime expected credit loss is:

$$\text{ECL}_i = \sum_{t=1}^{H} \frac{\text{mPD}_i(t) \cdot \text{EAD}_i(t) \cdot \text{LGD}_i(M_t)}{(1 + r)^{t/12}}$$

---

## 4. Conformal Prediction Under a Macro Rate Shift

### Plain-English Idea
An error bar calibrated in a calm year can silently become too narrow when interest rates jump. Adaptive conformal prediction watches recent misses and widens or tightens the error bar automatically.

### Statistical Setup (`conformal_uncertainty.py`)
On a 2022 calibration set, we compute scaled residual scores $s_i = |y_i - \hat{f}(X_i)| / \hat{\sigma}(X_i)$ and form prediction intervals $[\hat{f}(X) - \hat{q}_{1-\alpha}\hat{\sigma}(X),\; \hat{f}(X) + \hat{q}_{1-\alpha}\hat{\sigma}(X)]$. During 2023 to 2024 deployment, Adaptive Conformal Inference (Gibbs and Candes, 2021) updates the target miscoverage level every 100 loans:

$$\alpha_{t+1} = \text{clip}\!\Big(\alpha_t + \gamma(\alpha - \text{err}_t),\; 0.002,\; 0.50\Big)$$

using a rolling 1,500-loan score window so empirical coverage tracks 90%.

---

## 5. SR 11-7 Validation and ECOA Fair Lending

In `governance_sr117.py`, we run four checks required in regulated lending:
1. **Monotonicity:** Enforce `monotonic_cst` in gradient-boosted trees and verify 0 violations on perturbed samples.
2. **Population Stability Index (PSI):** Track feature and target drift from 2022 to 2024 (`< 0.10` green, `0.10 to 0.25` amber, `> 0.25` red).
3. **ECOA Adverse Action Codes:** Substitute each feature of a declined applicant with the approved-borrower median to rank the top 3 concrete factors pushing risk up.
4. **Fair Lending Audit:** Compute group approval rates and the Adverse Impact Ratio (80% benchmark) alongside underlying credit risk drivers.
