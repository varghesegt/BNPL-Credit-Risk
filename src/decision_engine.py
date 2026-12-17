import json
import sqlite3
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import DB_PATH, DEFAULT_LGD, GROSS_YIELD, ORIGINATION_COST
from src.explain import explain_credit_row


def make_feature_row(
    age,
    revolving_utilization,
    monthly_income,
    debt_ratio,
    dpd_30_59,
    dpd_60_89,
    dpd_90_plus,
    open_credit_lines,
    real_estate_lines,
    dependents,
    delinq_sentinel_flag=0,
):
    """Build the same 31 SQL features for a single live applicant."""
    age_clean = np.nan if (age is None or age < 18 or age > 105) else float(age)
    util_clean = float(np.clip(revolving_utilization, 0.0, 2.0))
    over_limit = int(revolving_utilization > 1.0)
    extreme_util = int(revolving_utilization > 2.0 or revolving_utilization < 0.0)

    inc_missing = int(monthly_income is None or np.isnan(monthly_income))
    low_inc = int(not inc_missing and monthly_income <= 10.0)
    inc_clean = np.nan if (inc_missing or monthly_income <= 10.0) else float(monthly_income)

    if not np.isnan(inc_clean) and debt_ratio is not None and not np.isnan(debt_ratio):
        extreme_dti = int(debt_ratio > 5.0)
        dti_clean = float(np.clip(debt_ratio, 0.0, 5.0))
        est_debt = float(max(0.0, debt_ratio * inc_clean))
        net_disp = float(max(0.0, inc_clean * (1.0 - min(dti_clean, 1.5))))
    else:
        extreme_dti = 0
        dti_clean = np.nan
        est_debt = float(max(0.0, debt_ratio or 0.0))
        net_disp = np.nan

    dep_clean = np.nan if (dependents is None or np.isnan(dependents)) else float(dependents)
    inc_per_dep = np.nan if np.isnan(inc_clean) else float(inc_clean / (1.0 + (0.0 if np.isnan(dep_clean) else dep_clean)))

    unsecured = max(0, int(open_credit_lines) - int(real_estate_lines))
    total_delinq = int(dpd_30_59 + dpd_60_89 + dpd_90_plus)
    velocity = 1.0 * dpd_30_59 + 2.5 * dpd_60_89 + 5.0 * dpd_90_plus
    severe_share = float(dpd_90_plus / total_delinq) if total_delinq > 0 else 0.0
    esc_idx = float(dpd_90_plus - dpd_30_59)
    delinq_line = float(total_delinq / (open_credit_lines + 1.0))
    util_stress = float(util_clean * (1.0 + velocity))
    dti_util = np.nan if np.isnan(dti_clean) else float(dti_clean * util_clean)

    return pd.DataFrame(
        [
            {
                "age_clean": age_clean,
                "revolving_utilization_clean": util_clean,
                "over_limit_flag": over_limit,
                "dti_clean": dti_clean,
                "monthly_income_clean": inc_clean,
                "log_monthly_income": float(np.log1p(0.0 if np.isnan(inc_clean) else inc_clean)),
                "estimated_monthly_debt_usd": est_debt,
                "log_monthly_debt": float(np.log1p(est_debt)),
                "net_disposable_income": net_disp,
                "income_per_dependent": inc_per_dep,
                "dpd_30_59": int(dpd_30_59),
                "dpd_60_89": int(dpd_60_89),
                "dpd_90_plus": int(dpd_90_plus),
                "open_credit_lines": int(open_credit_lines),
                "real_estate_lines": int(real_estate_lines),
                "unsecured_lines_count": unsecured,
                "secured_to_total_lines_ratio": float(real_estate_lines / (open_credit_lines + 1.0)),
                "unsecured_line_share": float(unsecured / (open_credit_lines + 1.0)),
                "dependents_clean": dep_clean,
                "total_delinq_events": total_delinq,
                "delinquency_velocity_score": float(velocity),
                "severe_delinq_share": severe_share,
                "delinq_escalation_index": esc_idx,
                "delinq_per_open_line": delinq_line,
                "utilization_delinq_stress": util_stress,
                "dti_utilization_interaction": dti_util,
                "income_missing_flag": inc_missing,
                "low_income_flag": low_inc,
                "extreme_util_flag": extreme_util,
                "extreme_dti_flag": extreme_dti,
                "delinq_sentinel_flag": int(delinq_sentinel_flag),
            }
        ]
    )


def score_application(
    feature_row,
    scorecard,
    xgb_model,
    explainer,
    ead_aed,
    cutoff_pd=0.10,
    review_band=0.015,
    model_choice="xgb",
    fraud_prob=0.0,
    fraud_otp_thresh=0.15,
    fraud_block_thresh=0.45,
    lgd=DEFAULT_LGD,
    yield_rate=GROSS_YIELD,
    cost=ORIGINATION_COST,
    application_id=None,
    label="Manual Input",
):
    if fraud_prob >= fraud_block_thresh:
        fraud_status = "FRAUD_BLOCK"
    elif fraud_prob >= fraud_otp_thresh:
        fraud_status = "STEP_UP_OTP"
    else:
        fraud_status = "CLEAR"

    pd_woe = float(scorecard.predict_proba(feature_row)[0])
    score_woe = int(round(float(scorecard.predict_score(feature_row, clipped=True)[0])))
    pd_xgb = float(xgb_model.predict_proba(feature_row)[0])

    active_pd = pd_xgb if model_choice == "xgb" else pd_woe
    exp_loss = active_pd * lgd * ead_aed
    exp_rev = (1.0 - active_pd) * yield_rate * ead_aed
    exp_profit = exp_rev - exp_loss - cost

    low_cut = max(0.0, cutoff_pd - review_band)
    high_cut = min(1.0, cutoff_pd + review_band)

    if fraud_status == "FRAUD_BLOCK":
        decision = "DECLINE (FRAUD_BLOCK)"
    elif active_pd > high_cut:
        decision = "DECLINE"
    elif active_pd > low_cut and review_band > 0:
        decision = "MANUAL_REVIEW"
    elif fraud_status == "STEP_UP_OTP":
        decision = "APPROVE_WITH_OTP"
    else:
        decision = "APPROVE"

    shap_df, reasons = explain_credit_row(explainer, feature_row, xgb_model.feature_names, top_k=4)
    woe_pts = scorecard.explain_score(feature_row)

    return {
        "application_id": application_id,
        "applicant_label": label,
        "fraud_status": fraud_status,
        "fraud_prob": float(fraud_prob),
        "model_used": model_choice,
        "pd_woe": pd_woe,
        "score_woe": score_woe,
        "pd_xgb": pd_xgb,
        "predicted_pd": active_pd,
        "ead_aed": float(ead_aed),
        "lgd": float(lgd),
        "expected_loss_aed": float(exp_loss),
        "expected_revenue_aed": float(exp_rev),
        "expected_profit_aed": float(exp_profit),
        "cutoff_pd": float(cutoff_pd),
        "final_decision": decision,
        "reasons": reasons,
        "shap_df": shap_df,
        "woe_points_df": woe_pts,
    }


def save_decision(result, notes="", db_path=None):
    target_db = db_path or DB_PATH
    codes_json = json.dumps(
        [{"code": r["code"], "title": r["title"], "impact": round(r["shap_impact"], 4)} for r in result["reasons"]]
    )
    now_str = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(target_db) as conn:
        cur = conn.execute(
            """
            INSERT INTO decisions_log (
                created_at, application_id, applicant_label, fraud_status, fraud_prob,
                model_used, scorecard_points, predicted_pd, ead_aed, lgd,
                expected_loss_aed, expected_profit_aed, cutoff_pd, final_decision,
                reason_codes, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_str,
                result.get("application_id"),
                result["applicant_label"],
                result["fraud_status"],
                result["fraud_prob"],
                result["model_used"],
                result["score_woe"],
                result["predicted_pd"],
                result["ead_aed"],
                result["lgd"],
                result["expected_loss_aed"],
                result["expected_profit_aed"],
                result["cutoff_pd"],
                result["final_decision"],
                codes_json,
                notes,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
