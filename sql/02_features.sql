-- Engineer financial ratios, credit utilization metrics, and delinquency velocity.

DROP TABLE IF EXISTS credit_features;
CREATE TABLE credit_features AS
WITH base AS (
    SELECT
        application_id,
        target_default,
        age_clean,
        revolving_utilization_clean,
        over_limit_flag,
        dti_clean,
        monthly_income_clean,
        estimated_monthly_debt_usd,
        COALESCE(dpd_30_59_clean, 0) AS dpd_30_59,
        COALESCE(dpd_60_89_clean, 0) AS dpd_60_89,
        COALESCE(dpd_90_plus_clean, 0) AS dpd_90_plus,
        open_credit_lines,
        real_estate_lines,
        dependents_clean,
        income_missing_flag,
        low_income_flag,
        extreme_util_flag,
        extreme_dti_flag,
        delinq_sentinel_flag
    FROM clean_applications
),
delinq AS (
    SELECT
        *,
        (dpd_30_59 + dpd_60_89 + dpd_90_plus) AS total_delinq_events,
        (1.0 * dpd_30_59 + 2.5 * dpd_60_89 + 5.0 * dpd_90_plus) AS delinquency_velocity_score,
        MAX(0, open_credit_lines - real_estate_lines) AS unsecured_lines_count
    FROM base
)
SELECT
    application_id,
    target_default,
    age_clean,
    revolving_utilization_clean,
    over_limit_flag,
    dti_clean,
    monthly_income_clean,
    estimated_monthly_debt_usd,
    LN(1.0 + estimated_monthly_debt_usd) AS log_monthly_debt,
    LN(1.0 + COALESCE(monthly_income_clean, 0.0)) AS log_monthly_income,
    dpd_30_59,
    dpd_60_89,
    dpd_90_plus,
    open_credit_lines,
    real_estate_lines,
    unsecured_lines_count,
    dependents_clean,
    income_missing_flag,
    low_income_flag,
    extreme_util_flag,
    extreme_dti_flag,
    delinq_sentinel_flag,
    CASE
        WHEN monthly_income_clean IS NOT NULL AND dti_clean IS NOT NULL
            THEN MAX(0.0, monthly_income_clean * (1.0 - MIN(dti_clean, 1.5)))
        ELSE NULL
    END AS net_disposable_income,
    CASE
        WHEN monthly_income_clean IS NOT NULL
            THEN monthly_income_clean / (1.0 + COALESCE(dependents_clean, 0.0))
        ELSE NULL
    END AS income_per_dependent,
    CAST(real_estate_lines AS REAL) / (open_credit_lines + 1.0) AS secured_to_total_lines_ratio,
    CAST(unsecured_lines_count AS REAL) / (open_credit_lines + 1.0) AS unsecured_line_share,
    total_delinq_events,
    delinquency_velocity_score,
    CASE
        WHEN total_delinq_events > 0
            THEN CAST(dpd_90_plus AS REAL) / total_delinq_events
        ELSE 0.0
    END AS severe_delinq_share,
    CAST(dpd_90_plus - dpd_30_59 AS REAL) AS delinq_escalation_index,
    CAST(total_delinq_events AS REAL) / (open_credit_lines + 1.0) AS delinq_per_open_line,
    revolving_utilization_clean * (1.0 + delinquency_velocity_score) AS utilization_delinq_stress,
    CASE
        WHEN dti_clean IS NOT NULL
            THEN dti_clean * revolving_utilization_clean
        ELSE NULL
    END AS dti_utilization_interaction
FROM delinq;

CREATE UNIQUE INDEX IF NOT EXISTS idx_feat_app ON credit_features(application_id);
