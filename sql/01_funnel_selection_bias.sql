-- 01_funnel_selection_bias.sql
-- Diagnoses underwriting selection bias across FICO tiers and acquisition channels.
-- Shows why training exclusively on approved & funded loans distorts through-the-door risk.

WITH banded AS (
    SELECT
        CASE
            WHEN fico_score < 600 THEN '1_Subprime (<600)'
            WHEN fico_score < 660 THEN '2_Near_Prime (600-659)'
            WHEN fico_score < 720 THEN '3_Prime (660-719)'
            ELSE '4_Super_Prime (720+)'
        END AS fico_band,
        thin_file_flag,
        approved,
        funded,
        observed_default_12m,
        oracle_default_12m,
        requested_loan_amount,
        dti_ratio
    FROM applications
)
SELECT
    fico_band,
    COUNT(*) AS total_applicants,
    ROUND(100.0 * AVG(approved), 2) AS approval_rate_pct,
    ROUND(100.0 * AVG(funded), 2) AS funded_rate_pct,
    ROUND(100.0 * AVG(thin_file_flag), 2) AS thin_file_pct,
    ROUND(100.0 * AVG(CASE WHEN funded = 1 THEN observed_default_12m END), 2) AS observed_funded_pd_pct,
    ROUND(100.0 * AVG(oracle_default_12m), 2) AS true_ttd_pd_pct,
    ROUND(
        100.0 * (
            AVG(oracle_default_12m) - AVG(CASE WHEN funded = 1 THEN observed_default_12m END)
        ),
        2
    ) AS selection_bias_gap_pp,
    ROUND(AVG(dti_ratio), 3) AS avg_dti,
    ROUND(SUM(CASE WHEN funded = 1 THEN requested_loan_amount ELSE 0 END) / 1e6, 2) AS funded_volume_mm
FROM banded
GROUP BY fico_band
ORDER BY fico_band;
