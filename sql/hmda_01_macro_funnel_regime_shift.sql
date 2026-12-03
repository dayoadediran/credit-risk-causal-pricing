-- hmda_01_macro_funnel_regime_shift.sql
-- Out-of-core DuckDB aggregation across ALL ~40 MILLION real CFPB HMDA applications (2022-2024).
-- Quantifies the historic 2022 -> 2024 interest-rate shock on origination volume, denials, and pricing.

WITH base AS (
    SELECT
        activity_year,
        action_taken,
        loan_amount,
        interest_rate,
        rate_spread,
        dti_pct,
        cltv
    FROM hmda_all
    WHERE action_taken IN (1, 2, 3, 4, 5)
      AND loan_amount > 0
      AND loan_amount < 50000000
)
SELECT
    activity_year,
    COUNT(*) AS total_applications,
    ROUND(SUM(loan_amount) / 1e12, 3) AS total_requested_vol_trillions,
    SUM(CASE WHEN action_taken = 1 THEN 1 ELSE 0 END) AS originated_loans,
    SUM(CASE WHEN action_taken = 2 THEN 1 ELSE 0 END) AS approved_not_accepted,
    SUM(CASE WHEN action_taken = 3 THEN 1 ELSE 0 END) AS denied_applications,
    ROUND(
        100.0 * SUM(CASE WHEN action_taken IN (1, 2) THEN 1 ELSE 0 END)
        / NULLIF(SUM(CASE WHEN action_taken IN (1, 2, 3) THEN 1 ELSE 0 END), 0),
        2
    ) AS underwriting_approval_rate_pct,
    ROUND(
        100.0 * SUM(CASE WHEN action_taken = 1 THEN 1 ELSE 0 END)
        / NULLIF(SUM(CASE WHEN action_taken IN (1, 2) THEN 1 ELSE 0 END), 0),
        2
    ) AS approved_takeup_rate_pct,
    ROUND(MEDIAN(CASE WHEN action_taken = 1 AND interest_rate BETWEEN 1 AND 20 THEN interest_rate END), 3) AS median_interest_rate_pct,
    ROUND(MEDIAN(CASE WHEN action_taken = 1 AND rate_spread BETWEEN -5 AND 10 THEN rate_spread END), 3) AS median_rate_spread_pct,
    ROUND(AVG(CASE WHEN dti_pct BETWEEN 5 AND 80 THEN dti_pct END), 2) AS avg_dti_pct,
    ROUND(AVG(CASE WHEN cltv BETWEEN 5 AND 150 THEN cltv END), 2) AS avg_cltv_pct
FROM base
GROUP BY activity_year
ORDER BY activity_year;
