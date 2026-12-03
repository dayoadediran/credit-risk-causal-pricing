-- hmda_02_selection_bias_and_denial_reasons.sql
-- Quantifies Reject Inference selection bias across DTI risk bands on real 1st-lien consumer mortgages.
-- Exposes how censoring rises sharply with DTI and decomposes denials into Credit History vs DTI vs Collateral.

WITH retail_apps AS (
    SELECT
        CASE
            WHEN dti_pct < 30 THEN '1_Low_DTI (<30%)'
            WHEN dti_pct < 40 THEN '2_Moderate_DTI (30-39%)'
            WHEN dti_pct < 50 THEN '3_Elevated_DTI (40-49%)'
            ELSE '4_High_DTI (50%+)'
        END AS dti_tier,
        action_taken,
        denial_reason_1,
        interest_rate,
        rate_spread,
        cltv,
        loan_amount
    FROM hmda_all
    WHERE action_taken IN (1, 2, 3)
      AND lien_status = 1
      AND reverse_mortgage = 2
      AND open_end_loc = 2
      AND business_purpose = 2
      AND dti_pct BETWEEN 5 AND 80
)
SELECT
    dti_tier,
    COUNT(*) AS total_decisioned,
    ROUND(100.0 * AVG(CASE WHEN action_taken IN (1, 2) THEN 1.0 ELSE 0.0 END), 2) AS approval_rate_pct,
    ROUND(100.0 * AVG(CASE WHEN action_taken = 3 THEN 1.0 ELSE 0.0 END), 2) AS censored_denial_rate_pct,
    ROUND(
        100.0 * SUM(CASE WHEN action_taken = 3 AND denial_reason_1 = 3 THEN 1 ELSE 0 END)
        / NULLIF(SUM(CASE WHEN action_taken = 3 THEN 1 ELSE 0 END), 0),
        2
    ) AS denied_for_credit_history_pct,
    ROUND(
        100.0 * SUM(CASE WHEN action_taken = 3 AND denial_reason_1 = 1 THEN 1 ELSE 0 END)
        / NULLIF(SUM(CASE WHEN action_taken = 3 THEN 1 ELSE 0 END), 0),
        2
    ) AS denied_for_dti_pct,
    ROUND(
        100.0 * SUM(CASE WHEN action_taken = 3 AND denial_reason_1 = 4 THEN 1 ELSE 0 END)
        / NULLIF(SUM(CASE WHEN action_taken = 3 THEN 1 ELSE 0 END), 0),
        2
    ) AS denied_for_collateral_pct,
    ROUND(
        100.0 * AVG(CASE WHEN action_taken = 1 AND rate_spread >= 1.5 THEN 1.0 WHEN action_taken = 1 THEN 0.0 END),
        2
    ) AS originated_high_spread_risk_pct,
    ROUND(MEDIAN(CASE WHEN action_taken = 1 AND rate_spread BETWEEN -5 AND 10 THEN rate_spread END), 3) AS median_originated_spread
FROM retail_apps
GROUP BY dti_tier
ORDER BY dti_tier;
