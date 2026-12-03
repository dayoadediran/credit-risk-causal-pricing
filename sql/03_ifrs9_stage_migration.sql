-- 03_ifrs9_stage_migration.sql
-- Tracks IFRS-9 / CECL Stage 1 (12m ECL), Stage 2 (SICR Lifetime ECL), and Stage 3 (Default)
-- migration across calendar quarters as macro unemployment rises.

WITH latest_quarter_state AS (
    SELECT
        'Cal_Q' || CAST(FLOOR(calendar_month / 3) + 1 AS VARCHAR) AS calendar_quarter,
        FLOOR(calendar_month / 3) + 1 AS q_num,
        ifrs9_stage,
        ead_balance,
        macro_unemployment_t,
        realized_loss_m
    FROM loan_panel
)
SELECT
    calendar_quarter,
    ROUND(AVG(macro_unemployment_t), 2) AS avg_unemp_pct,
    COUNT(*) AS active_loan_months,
    ROUND(100.0 * AVG(CASE WHEN ifrs9_stage = 1 THEN 1.0 ELSE 0.0 END), 2) AS stage1_share_pct,
    ROUND(100.0 * AVG(CASE WHEN ifrs9_stage = 2 THEN 1.0 ELSE 0.0 END), 2) AS stage2_sicr_share_pct,
    ROUND(100.0 * AVG(CASE WHEN ifrs9_stage = 3 THEN 1.0 ELSE 0.0 END), 2) AS stage3_default_share_pct,
    ROUND(SUM(ead_balance) / 1e6, 2) AS total_ead_mm,
    ROUND(SUM(realized_loss_m) / 1e3, 1) AS realized_loss_k
FROM latest_quarter_state
WHERE q_num <= 12
GROUP BY calendar_quarter, q_num
ORDER BY q_num;
