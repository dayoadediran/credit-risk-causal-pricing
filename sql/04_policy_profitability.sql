-- 04_policy_profitability.sql
-- Breaks down unit economics, take-up rate, default rate, and realized profit by channel
-- and promotional rate-cut offer (highlighting raw confounded comparisons vs. true causal uplift).

SELECT
    channel,
    rate_cut_offer,
    COUNT(*) AS approved_offers,
    ROUND(100.0 * AVG(accepted), 2) AS takeup_rate_pct,
    ROUND(100.0 * AVG(offered_apr), 2) AS avg_offered_apr_pct,
    ROUND(100.0 * AVG(CASE WHEN funded = 1 THEN observed_default_12m END), 2) AS funded_pd_12m_pct,
    ROUND(AVG(CASE WHEN funded = 1 THEN realized_profit END), 2) AS avg_profit_per_funded_usd,
    ROUND(AVG(COALESCE(realized_profit, 0.0)), 2) AS avg_profit_per_approved_offer_usd
FROM applications
WHERE approved = 1
GROUP BY channel, rate_cut_offer
ORDER BY channel, rate_cut_offer;
