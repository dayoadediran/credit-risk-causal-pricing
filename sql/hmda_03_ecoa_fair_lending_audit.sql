-- hmda_03_ecoa_fair_lending_audit.sql
-- Nationwide ECOA / Regulation B Fair Lending diagnostic across real first-lien home purchase mortgages.
-- Computes raw approval rate, Adverse Impact Ratio (AIR vs White reference), credit controls, and rate spreads.

WITH purchase_apps AS (
    SELECT
        derived_race,
        action_taken,
        dti_pct,
        cltv,
        annual_income,
        loan_amount,
        rate_spread
    FROM hmda_all
    WHERE action_taken IN (1, 2, 3)
      AND lien_status = 1
      AND loan_purpose = 1
      AND occupancy_type = 1
      AND reverse_mortgage = 2
      AND open_end_loc = 2
      AND business_purpose = 2
      AND derived_race IN (
          'White',
          'Black or African American',
          'Asian',
          'American Indian or Alaska Native',
          'Native Hawaiian or Other Pacific Islander',
          '2 or more minority races'
      )
),
grp AS (
    SELECT
        derived_race,
        COUNT(*) AS decisioned_apps,
        AVG(CASE WHEN action_taken IN (1, 2) THEN 1.0 ELSE 0.0 END) AS approval_rate,
        AVG(CASE WHEN dti_pct BETWEEN 5 AND 80 THEN dti_pct END) AS avg_dti,
        AVG(CASE WHEN cltv BETWEEN 5 AND 150 THEN cltv END) AS avg_cltv,
        MEDIAN(CASE WHEN annual_income BETWEEN 10000 AND 2000000 THEN annual_income END) AS median_income,
        MEDIAN(CASE WHEN action_taken = 1 AND rate_spread BETWEEN -5 AND 10 THEN rate_spread END) AS median_spread,
        AVG(CASE WHEN action_taken = 1 AND rate_spread >= 1.5 THEN 1.0 WHEN action_taken = 1 THEN 0.0 END) AS high_spread_share
    FROM purchase_apps
    GROUP BY derived_race
),
ref AS (
    SELECT approval_rate AS ref_approval_rate
    FROM grp
    WHERE derived_race = 'White'
)
SELECT
    g.derived_race,
    g.decisioned_apps,
    ROUND(100.0 * g.approval_rate, 2) AS raw_approval_rate_pct,
    ROUND(g.approval_rate / NULLIF(r.ref_approval_rate, 0), 4) AS raw_adverse_impact_ratio,
    ROUND(g.avg_dti, 2) AS avg_dti_pct,
    ROUND(g.avg_cltv, 2) AS avg_cltv_pct,
    ROUND(g.median_income, 0) AS median_income_usd,
    ROUND(g.median_spread, 3) AS median_rate_spread_pct,
    ROUND(100.0 * g.high_spread_share, 2) AS high_spread_rate_pct
FROM grp g
CROSS JOIN ref r
ORDER BY g.decisioned_apps DESC;
