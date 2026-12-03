-- 02_vintage_loss_curves.sql
-- Computes quarterly origination vintage performance curves at 6, 12, and 24 months on book (MOB).
-- Classic Risk Committee diagnostic for spotting credit deterioration across macro cycles.

WITH cohort_loans AS (
    SELECT
        applicant_id,
        'Q' || CAST(FLOOR(origination_month / 3) + 1 AS VARCHAR) AS vintage_quarter,
        origination_month,
        requested_loan_amount,
        macro_unemployment
    FROM applications
    WHERE funded = 1
),
loan_events AS (
    SELECT
        p.applicant_id,
        MAX(CASE WHEN p.months_on_book <= 6 AND p.default_event = 1 THEN 1 ELSE 0 END) AS def_mob_6,
        MAX(CASE WHEN p.months_on_book <= 12 AND p.default_event = 1 THEN 1 ELSE 0 END) AS def_mob_12,
        MAX(CASE WHEN p.months_on_book <= 24 AND p.default_event = 1 THEN 1 ELSE 0 END) AS def_mob_24,
        SUM(p.realized_loss_m) AS total_loss
    FROM loan_panel p
    GROUP BY p.applicant_id
)
SELECT
    c.vintage_quarter,
    COUNT(*) AS funded_loans,
    ROUND(AVG(c.macro_unemployment), 2) AS avg_orig_unemp_pct,
    ROUND(SUM(c.requested_loan_amount) / 1e6, 2) AS origination_vol_mm,
    ROUND(100.0 * AVG(e.def_mob_6), 2) AS cum_default_mob6_pct,
    ROUND(100.0 * AVG(e.def_mob_12), 2) AS cum_default_mob12_pct,
    ROUND(100.0 * AVG(e.def_mob_24), 2) AS cum_default_mob24_pct,
    ROUND(100.0 * SUM(e.total_loss) / NULLIF(SUM(c.requested_loan_amount), 0), 2) AS gross_loss_rate_pct
FROM cohort_loans c
JOIN loan_events e ON c.applicant_id = e.applicant_id
GROUP BY c.vintage_quarter
ORDER BY c.vintage_quarter;
