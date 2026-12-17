import numpy as np
import pandas as pd
import shap

REASON_CODES = {
    "AA01": ("High Credit Utilization", "Revolving balances are high compared to total credit limits."),
    "AA02": ("90+ Days Delinquency History", "Borrower has past severe delinquencies (90+ days late)."),
    "AA03": ("Recent Late Payments", "Repeated 30-89 day late payment events."),
    "AA04": ("High Debt-to-Income Ratio", "Monthly debt payments are high relative to income."),
    "AA05": ("High Monthly Debt Amount", "Total estimated monthly debt payment is elevated."),
    "AA06": ("Low Disposable Income", "Verified income after debt obligations gives little buffer."),
    "AA07": ("High Unsecured Credit Share", "Too many open unsecured credit lines vs total credit."),
    "AA08": ("Low Secured Credit History", "Few or no secured/real-estate credit accounts."),
    "AA09": ("Dependent Load", "Number of dependents reduces residual repayment capacity."),
    "AA10": ("Age / Bureau Depth", "Short borrower age/credit history signal."),
}

FEATURE_TO_CODE = {
    "revolving_utilization_clean": "AA01",
    "over_limit_flag": "AA01",
    "extreme_util_flag": "AA01",
    "utilization_delinq_stress": "AA01",
    "dpd_90_plus": "AA02",
    "severe_delinq_share": "AA02",
    "delinq_escalation_index": "AA02",
    "delinquency_velocity_score": "AA03",
    "total_delinq_events": "AA03",
    "dpd_30_59": "AA03",
    "dpd_60_89": "AA03",
    "delinq_per_open_line": "AA03",
    "delinq_sentinel_flag": "AA03",
    "dti_clean": "AA04",
    "extreme_dti_flag": "AA04",
    "dti_utilization_interaction": "AA04",
    "estimated_monthly_debt_usd": "AA05",
    "log_monthly_debt": "AA05",
    "monthly_income_clean": "AA06",
    "log_monthly_income": "AA06",
    "net_disposable_income": "AA06",
    "income_per_dependent": "AA06",
    "income_missing_flag": "AA06",
    "low_income_flag": "AA06",
    "unsecured_lines_count": "AA07",
    "unsecured_line_share": "AA07",
    "open_credit_lines": "AA07",
    "real_estate_lines": "AA08",
    "secured_to_total_lines_ratio": "AA08",
    "dependents_clean": "AA09",
    "age_clean": "AA10",
}


def make_tree_explainer(model):
    return shap.TreeExplainer(model)


def _extract_shap_array(explainer, X):
    vals = explainer.shap_values(X)
    if isinstance(vals, list):
        vals = vals[1] if len(vals) > 1 else vals[0]
    arr = np.asarray(vals, dtype=float)
    if arr.ndim == 3:
        arr = arr[:, :, 1]
    return arr


def global_shap_summary(explainer, X_sample, feature_names):
    shap_vals = _extract_shap_array(explainer, X_sample[feature_names])
    rows = []
    for i, feat in enumerate(feature_names):
        rows.append(
            {
                "feature": feat,
                "reason_code": FEATURE_TO_CODE.get(feat, "AA99"),
                "mean_abs_shap": float(np.mean(np.abs(shap_vals[:, i]))),
                "mean_shap": float(np.mean(shap_vals[:, i])),
            }
        )
    return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def explain_credit_row(explainer, row_df, feature_names, top_k=4):
    one_row = row_df[feature_names].iloc[[0]]
    sv = _extract_shap_array(explainer, one_row)[0]

    contrib_rows = []
    for feat, val in zip(feature_names, sv):
        raw_val = one_row[feat].iloc[0]
        contrib_rows.append(
            {
                "feature": feat,
                "raw_value": None if pd.isna(raw_val) else float(raw_val),
                "shap_value": float(val),
                "reason_code": FEATURE_TO_CODE.get(feat, "AA99"),
            }
        )

    contrib_df = pd.DataFrame(contrib_rows).sort_values("shap_value", ascending=False).reset_index(drop=True)

    # Group positive risk drivers by reason code so we never show duplicate rejection reasons
    risk_rows = contrib_df[contrib_df["shap_value"] > 0.0]
    reason_list = []
    if not risk_rows.empty:
        grouped = (
            risk_rows.groupby("reason_code", as_index=False)
            .agg(
                shap_impact=("shap_value", "sum"),
                top_feature=("feature", "first"),
                top_value=("raw_value", "first"),
            )
            .sort_values("shap_impact", ascending=False)
        )
        for _, g in grouped.head(top_k).iterrows():
            code = str(g["reason_code"])
            title, desc = REASON_CODES.get(code, ("Other Risk Factor", "Model risk driver."))
            reason_list.append(
                {
                    "code": code,
                    "title": title,
                    "description": desc,
                    "primary_feature": str(g["top_feature"]),
                    "feature_value": None if pd.isna(g["top_value"]) else float(g["top_value"]),
                    "shap_impact": float(g["shap_impact"]),
                }
            )

    return contrib_df, reason_list
