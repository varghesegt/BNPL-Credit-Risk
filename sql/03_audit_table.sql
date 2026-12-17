-- Views for data-quality monitoring, age cohort default rates, and saved decisions.

CREATE TABLE IF NOT EXISTS decisions_log (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    application_id INTEGER,
    applicant_label TEXT NOT NULL,
    fraud_status TEXT NOT NULL,
    fraud_prob REAL,
    model_used TEXT NOT NULL,
    scorecard_points INTEGER,
    predicted_pd REAL NOT NULL,
    ead_aed REAL NOT NULL,
    lgd REAL NOT NULL,
    expected_loss_aed REAL NOT NULL,
    expected_profit_aed REAL NOT NULL,
    cutoff_pd REAL NOT NULL,
    final_decision TEXT NOT NULL,
    reason_codes TEXT NOT NULL,
    notes TEXT DEFAULT ''
);

DROP VIEW IF EXISTS vw_dq_summary;
CREATE VIEW vw_dq_summary AS
SELECT
    COUNT(*) AS total_rows,
    SUM(bad_age_flag) AS bad_age_count,
    SUM(income_missing_flag) AS income_missing_count,
    SUM(low_income_flag) AS low_income_count,
    SUM(extreme_util_flag) AS extreme_util_count,
    SUM(extreme_dti_flag) AS extreme_dti_count,
    SUM(delinq_sentinel_flag) AS delinq_sentinel_count,
    SUM(dependents_missing_flag) AS dependents_missing_count
FROM dq_flags;

DROP VIEW IF EXISTS vw_age_cohort_risk;
CREATE VIEW vw_age_cohort_risk AS
SELECT
    CASE
        WHEN age_clean IS NULL THEN 'Unknown'
        WHEN age_clean < 25 THEN '18-24'
        WHEN age_clean < 35 THEN '25-34'
        WHEN age_clean < 45 THEN '35-44'
        WHEN age_clean < 55 THEN '45-54'
        WHEN age_clean < 65 THEN '55-64'
        ELSE '65+'
    END AS age_band,
    COUNT(*) AS borrowers,
    SUM(target_default) AS defaults,
    ROUND(100.0 * AVG(target_default), 2) AS default_rate_pct,
    ROUND(AVG(revolving_utilization_clean), 3) AS avg_utilization,
    ROUND(AVG(dti_clean), 3) AS avg_dti,
    ROUND(AVG(delinquency_velocity_score), 3) AS avg_delinq_velocity,
    ROUND(AVG(monthly_income_clean), 2) AS avg_monthly_income
FROM credit_features
GROUP BY age_band
ORDER BY age_band;
