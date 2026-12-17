-- Clean raw Give Me Some Credit records and flag data quality issues.
-- Everything is row-level so train/val/test rows never affect each other.

DROP TABLE IF EXISTS dq_flags;
CREATE TABLE dq_flags AS
SELECT
    application_id,
    CASE WHEN age < 18 OR age > 105 THEN 1 ELSE 0 END AS bad_age_flag,
    CASE WHEN monthly_income_raw IS NULL THEN 1 ELSE 0 END AS income_missing_flag,
    CASE WHEN monthly_income_raw IS NOT NULL AND monthly_income_raw <= 10.0 THEN 1 ELSE 0 END AS low_income_flag,
    CASE WHEN revolving_utilization > 2.0 OR revolving_utilization < 0.0 THEN 1 ELSE 0 END AS extreme_util_flag,
    CASE WHEN monthly_income_raw > 10.0 AND debt_ratio_raw > 5.0 THEN 1 ELSE 0 END AS extreme_dti_flag,
    CASE WHEN dpd_30_59_raw >= 90 OR dpd_60_89_raw >= 90 OR dpd_90_plus_raw >= 90 THEN 1 ELSE 0 END AS delinq_sentinel_flag,
    CASE WHEN dependents_raw IS NULL THEN 1 ELSE 0 END AS dependents_missing_flag
FROM raw_applications;

CREATE INDEX IF NOT EXISTS idx_dq_app ON dq_flags(application_id);

DROP TABLE IF EXISTS clean_applications;
CREATE TABLE clean_applications AS
SELECT
    r.application_id,
    r.target_default,
    CASE
        WHEN r.age < 18 OR r.age > 105 THEN NULL
        ELSE CAST(r.age AS REAL)
    END AS age_clean,
    CASE
        WHEN r.revolving_utilization < 0.0 THEN 0.0
        WHEN r.revolving_utilization > 2.0 THEN 2.0
        ELSE CAST(r.revolving_utilization AS REAL)
    END AS revolving_utilization_clean,
    CASE WHEN r.revolving_utilization > 1.0 THEN 1 ELSE 0 END AS over_limit_flag,
    -- In GMSC, when MonthlyIncome is NULL or <= 1, DebtRatio stores dollar debt instead of a ratio
    CASE
        WHEN r.monthly_income_raw IS NOT NULL AND r.monthly_income_raw > 10.0
            THEN MIN(MAX(CAST(r.debt_ratio_raw AS REAL), 0.0), 5.0)
        ELSE NULL
    END AS dti_clean,
    CASE
        WHEN r.monthly_income_raw IS NOT NULL AND r.monthly_income_raw > 10.0
            THEN CAST(r.monthly_income_raw AS REAL)
        ELSE NULL
    END AS monthly_income_clean,
    CASE
        WHEN r.monthly_income_raw IS NOT NULL AND r.monthly_income_raw > 1.0
            THEN MAX(0.0, CAST(r.debt_ratio_raw AS REAL) * CAST(r.monthly_income_raw AS REAL))
        ELSE MAX(0.0, CAST(r.debt_ratio_raw AS REAL))
    END AS estimated_monthly_debt_usd,
    CASE WHEN r.dpd_30_59_raw >= 90 THEN NULL ELSE r.dpd_30_59_raw END AS dpd_30_59_clean,
    CASE WHEN r.dpd_60_89_raw >= 90 THEN NULL ELSE r.dpd_60_89_raw END AS dpd_60_89_clean,
    CASE WHEN r.dpd_90_plus_raw >= 90 THEN NULL ELSE r.dpd_90_plus_raw END AS dpd_90_plus_clean,
    r.open_credit_lines,
    r.real_estate_lines,
    r.dependents_raw AS dependents_clean,
    f.income_missing_flag,
    f.low_income_flag,
    f.extreme_util_flag,
    f.extreme_dti_flag,
    f.delinq_sentinel_flag
FROM raw_applications AS r
JOIN dq_flags AS f
    ON r.application_id = f.application_id;

CREATE UNIQUE INDEX IF NOT EXISTS idx_clean_app ON clean_applications(application_id);
