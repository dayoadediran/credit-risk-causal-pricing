-- hmda_04_lender_pricing_dispersion.sql
-- Market-structure & competitive pricing dispersion across top US mortgage lenders (LEIs), 2022-2024.
-- Highlights underwriting selectivity vs risk-based spread dispersion across major institutions.

WITH retail AS (
    SELECT
        lei,
        action_taken,
        loan_amount,
        interest_rate,
        rate_spread,
        origination_charges
    FROM hmda_all
    WHERE action_taken IN (1, 2, 3)
      AND lien_status = 1
      AND reverse_mortgage = 2
      AND open_end_loc = 2
      AND business_purpose = 2
)
SELECT
    lei,
    COUNT(*) AS total_decisioned_apps,
    ROUND(SUM(CASE WHEN action_taken = 1 THEN loan_amount ELSE 0 END) / 1e9, 2) AS originated_vol_billions,
    ROUND(100.0 * AVG(CASE WHEN action_taken IN (1, 2) THEN 1.0 ELSE 0.0 END), 2) AS approval_rate_pct,
    ROUND(MEDIAN(CASE WHEN action_taken = 1 AND interest_rate BETWEEN 1 AND 20 THEN interest_rate END), 3) AS median_apr_pct,
    ROUND(MEDIAN(CASE WHEN action_taken = 1 AND rate_spread BETWEEN -5 AND 10 THEN rate_spread END), 3) AS median_spread_pct,
    ROUND(
        100.0 * AVG(CASE WHEN action_taken = 1 AND rate_spread >= 1.5 THEN 1.0 WHEN action_taken = 1 THEN 0.0 END),
        2
    ) AS high_spread_share_pct,
    ROUND(MEDIAN(CASE WHEN action_taken = 1 AND origination_charges BETWEEN 0 AND 50000 THEN origination_charges END), 0) AS median_origination_fee_usd
FROM retail
GROUP BY lei
HAVING COUNT(*) >= 100000
ORDER BY originated_vol_billions DESC
LIMIT 15;
