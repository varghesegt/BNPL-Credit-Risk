import json
import pickle
import sqlite3

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import DB_PATH, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR
from src.credit_models import CREDIT_FEATURES
from src.decision_engine import make_feature_row, save_decision, score_application
from src.explain import make_tree_explainer
from src.fraud_model import explain_fraud_txn
from src.profit import (
    best_profit_cutoff,
    calc_ead,
    compare_same_approval_volume,
    profit_by_cutoff,
)

st.set_page_config(page_title="BNPL Credit Risk & Fraud Engine", layout="wide")


@st.cache_resource
def load_models():
    with open(MODELS_DIR / "woe_scorecard.pkl", "rb") as f:
        scorecard = pickle.load(f)
    with open(MODELS_DIR / "xgb_credit.pkl", "rb") as f:
        xgb_credit = pickle.load(f)
    credit_exp = make_tree_explainer(xgb_credit.model)

    fraud_art = None
    fraud_exp = None
    fraud_pkl = MODELS_DIR / "xgb_fraud.pkl"
    if fraud_pkl.exists():
        with open(fraud_pkl, "rb") as f:
            fraud_art = pickle.load(f)
        fraud_exp = shap.TreeExplainer(fraud_art["model"])
    return scorecard, xgb_credit, credit_exp, fraud_art, fraud_exp


@st.cache_data
def load_reports():
    with open(REPORTS_DIR / "credit_metrics.json", "r", encoding="utf-8") as f:
        cm = json.load(f)

    data = {
        "cm": cm,
        "test_df": pd.read_parquet(PROCESSED_DIR / "credit_test_scored.parquet"),
        "iv": pd.read_csv(REPORTS_DIR / "credit_iv_summary.csv"),
        "scorecard_tbl": pd.read_csv(REPORTS_DIR / "credit_scorecard_table.csv"),
        "dec_woe": pd.read_csv(REPORTS_DIR / "credit_deciles_woe.csv"),
        "dec_xgb": pd.read_csv(REPORTS_DIR / "credit_deciles_xgb.csv"),
        "cal_woe": pd.read_csv(REPORTS_DIR / "credit_cal_woe.csv"),
        "cal_raw": pd.read_csv(REPORTS_DIR / "credit_cal_xgb_raw.csv"),
        "cal_cal": pd.read_csv(REPORTS_DIR / "credit_cal_xgb_cal.csv"),
        "fraud": None,
    }

    if (REPORTS_DIR / "fraud_metrics.json").exists():
        with open(REPORTS_DIR / "fraud_metrics.json", "r", encoding="utf-8") as f:
            fm = json.load(f)
        data["fraud"] = {
            "fm": fm,
            "shap": pd.read_csv(REPORTS_DIR / "fraud_shap.csv"),
            "oot_sample": pd.read_parquet(PROCESSED_DIR / "fraud_oot_sample.parquet"),
            "oot_feats": pd.read_parquet(PROCESSED_DIR / "fraud_oot_features.parquet"),
        }
    return data


def read_sql(query):
    if not DB_PATH.exists():
        return pd.DataFrame()
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(query, conn)


def plot_roc_pr(y_true, p_woe, p_xgb):
    fig = make_subplots(rows=1, cols=2, subplot_titles=("ROC Curve", "Precision-Recall Curve"))
    for label, probs, color in [("WoE Scorecard", p_woe, "#1f4e78"), ("Calibrated XGBoost", p_xgb, "#0f766e")]:
        fpr, tpr, _ = roc_curve(y_true, probs)
        s1 = max(len(fpr) // 300, 1)
        fig.add_trace(go.Scatter(x=fpr[::s1], y=tpr[::s1], name=label, line=dict(color=color, width=2.2)), row=1, col=1)

        prec, rec, _ = precision_recall_curve(y_true, probs)
        s2 = max(len(prec) // 300, 1)
        fig.add_trace(go.Scatter(x=rec[::s2], y=prec[::s2], name=label, line=dict(color=color, width=2.2), showlegend=False), row=1, col=2)

    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(color="gray", dash="dash")), row=1, col=1)
    fig.add_hline(y=float(np.mean(y_true)), line_dash="dash", line_color="gray", row=1, col=2)
    fig.update_xaxes(title_text="False Positive Rate", row=1, col=1)
    fig.update_yaxes(title_text="True Positive Rate", row=1, col=1)
    fig.update_xaxes(title_text="Recall", row=1, col=2)
    fig.update_yaxes(title_text="Precision", row=1, col=2)
    fig.update_layout(height=390, template="plotly_white", legend=dict(orientation="h", y=1.08))
    return fig


def plot_ks_and_cal(y_true, p_xgb, ks_val, ks_cut, cal_woe, cal_raw, cal_cal):
    c1, c2 = st.columns(2)
    with c1:
        fpr, tpr, thresholds = roc_curve(y_true, p_xgb)
        order = np.argsort(thresholds)
        t_s = np.clip(thresholds[order], 0.0, 1.0)
        mask = t_s <= 0.50
        fig_ks = go.Figure()
        fig_ks.add_trace(go.Scatter(x=t_s[mask], y=fpr[order][mask], name="Good CDF", line=dict(color="#1f4e78", width=2.2)))
        fig_ks.add_trace(go.Scatter(x=t_s[mask], y=tpr[order][mask], name="Bad CDF", line=dict(color="#b91c1c", width=2.2)))
        fig_ks.add_vline(x=min(ks_cut, 0.50), line_dash="dash", line_color="#0f766e", annotation_text=f"KS={ks_val:.3f}")
        fig_ks.update_layout(title="KS Separation Curve (XGBoost)", xaxis_title="Predicted PD", yaxis_title="Cumulative Share", height=370, template="plotly_white")
        st.plotly_chart(fig_ks, width="stretch")

    with c2:
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=[0, 0.55], y=[0, 0.55], name="Perfect (y=x)", line=dict(color="gray", dash="dash")))
        fig_cal.add_trace(go.Scatter(x=cal_raw["mean_predicted_pd"], y=cal_raw["observed_default_rate"], name="Raw XGB (uncalibrated)", line=dict(color="#b91c1c", dash="dot")))
        fig_cal.add_trace(go.Scatter(x=cal_woe["mean_predicted_pd"], y=cal_woe["observed_default_rate"], name="WoE Scorecard", line=dict(color="#1f4e78", width=2.2)))
        fig_cal.add_trace(go.Scatter(x=cal_cal["mean_predicted_pd"], y=cal_cal["observed_default_rate"], name="Calibrated XGB", line=dict(color="#0f766e", width=2.5)))
        fig_cal.update_layout(title="Calibration Curve (Predicted PD vs Actual)", xaxis_title="Mean Predicted PD", yaxis_title="Actual Default Rate", height=370, template="plotly_white")
        st.plotly_chart(fig_cal, width="stretch")


def plot_shap_bars(df_shap, title, top_n=10):
    top = df_shap.assign(abs_v=df_shap["shap_value"].abs()).sort_values("abs_v", ascending=False).head(top_n).sort_values("shap_value")
    labels = [f"{r.feature} ({'NA' if pd.isna(r.raw_value) else f'{r.raw_value:.3g}'})" for r in top.itertuples()]
    colors = ["#b91c1c" if v > 0 else "#0f766e" for v in top["shap_value"]]
    fig = go.Figure(go.Bar(x=top["shap_value"], y=labels, orientation="h", marker_color=colors))
    fig.add_vline(x=0.0, line_color="gray")
    fig.update_layout(title=title, xaxis_title="SHAP Log-Odds Impact (+ = Higher Risk)", height=360, template="plotly_white")
    return fig


def main():
    if not (REPORTS_DIR / "credit_metrics.json").exists():
        st.error("No trained outputs found yet. Run `python run_pipeline.py` first.")
        return

    scorecard, xgb_credit, credit_exp, fraud_art, fraud_exp = load_models()
    rep = load_reports()
    cm = rep["cm"]
    test_df = rep["test_df"]

    m_woe = cm["woe_scorecard"]["test_metrics"]
    m_xgb = cm["xgb_challenger"]["test_metrics"]
    m_raw = cm["xgb_challenger"]["test_raw_metrics"]
    iso_def = cm["iso_approval_at_woe_opt"]

    st.title("BNPL Credit Risk & Payments Fraud Decision Engine")
    st.caption("WoE/IV Logistic Scorecard + Calibrated XGBoost | SHAP Reason Codes | Profit Cutoff Optimizer | IEEE-CIS Fraud")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Test Portfolio", f"{cm['dataset']['test_rows']:,} loans", f"Default rate: {cm['dataset']['test_default_rate']:.2%}")
    k2.metric("XGBoost ROC-AUC / Gini", f"{m_xgb['roc_auc']:.4f} / {m_xgb['gini']:.3f}", f"+{(m_xgb['gini'] - m_woe['gini']) * 100:.2f} Gini pts vs WoE")
    k3.metric("XGBoost KS / PR-AUC", f"{m_xgb['ks']:.3f} / {m_xgb['pr_auc']:.3f}", f"Calibrated ECE: {m_xgb['ece']:.4f}")
    k4.metric(f"EL Cut @ {iso_def['approval_rate']:.1%} Approval", f"{iso_def['expected_loss_reduction_pct']:.2f}% Expected", f"{iso_def['realized_loss_reduction_pct']:.2f}% Realized")

    if rep["fraud"]:
        fm = rep["fraud"]["fm"]["test_metrics"]
        k5.metric("Fraud OOT PR-AUC", f"{fm['pr_auc']:.4f}", f"Recall@1%FPR: {fm['at_10pct_fpr']['recall']:.1%}")
    else:
        k5.metric("Fraud Module", "Not run", "Run python run_pipeline.py")

    tabs = st.tabs([
        "Model Comparison",
        "Profit & Cutoff Optimizer",
        "WoE / IV Scorecard",
        "Loan Decision & SHAP",
        "Payments Fraud (IEEE-CIS)",
        "SQL Cleaning & Audit Log",
    ])

    with tabs[0]:
        st.subheader("Model A (WoE Scorecard) vs Model B (Calibrated XGBoost)")
        st.info("We evaluate using ROC-AUC, Gini, KS, PR-AUC, Brier score, ECE, and PSI instead of plain accuracy (since 93.3% of borrowers do not default).")

        comp = pd.DataFrame([
            {"Model": "WoE Logistic Scorecard", "ROC-AUC": round(m_woe["roc_auc"], 4), "Gini": round(m_woe["gini"], 4), "KS": round(m_woe["ks"], 4), "PR-AUC": round(m_woe["pr_auc"], 4), "Brier": round(m_woe["brier"], 5), "ECE": round(m_woe["ece"], 5), "Mean PD": f"{m_woe['mean_pred']:.2%}", "PSI": round(m_woe["psi"], 5)},
            {"Model": f"XGBoost Raw (spw={cm['xgb_challenger']['best_scale_pos_weight']})", "ROC-AUC": round(m_raw["roc_auc"], 4), "Gini": round(m_raw["gini"], 4), "KS": round(m_raw["ks"], 4), "PR-AUC": round(m_raw["pr_auc"], 4), "Brier": round(m_raw["brier"], 5), "ECE": round(m_raw["ece"], 5), "Mean PD": f"{m_raw['mean_pred']:.2%}", "PSI": None},
            {"Model": f"XGBoost Calibrated ({cm['xgb_challenger']['calibration_method']})", "ROC-AUC": round(m_xgb["roc_auc"], 4), "Gini": round(m_xgb["gini"], 4), "KS": round(m_xgb["ks"], 4), "PR-AUC": round(m_xgb["pr_auc"], 4), "Brier": round(m_xgb["brier"], 5), "ECE": round(m_xgb["ece"], 5), "Mean PD": f"{m_xgb['mean_pred']:.2%}", "PSI": round(m_xgb["psi"], 5)},
        ])
        st.dataframe(comp, width="stretch", hide_index=True)

        y_test = test_df["target_default"].to_numpy(dtype=int)
        st.plotly_chart(plot_roc_pr(y_test, test_df["pd_woe"].to_numpy(), test_df["pd_xgb"].to_numpy()), width="stretch")
        plot_ks_and_cal(y_test, test_df["pd_xgb"].to_numpy(), m_xgb["ks"], m_xgb["ks_cutoff"], rep["cal_woe"], rep["cal_raw"], rep["cal_cal"])

        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**Decile Capture — Calibrated XGBoost (Decile 1 = Riskiest)**")
            dx = rep["dec_xgb"].copy()
            dx["bad_rate_%"] = (dx["bad_rate"] * 100).round(2)
            dx["cum_capture_%"] = (dx["cum_bad_capture"] * 100).round(2)
            dx["lift"] = dx["lift"].round(2)
            st.dataframe(dx[["decile", "borrowers", "defaults", "bad_rate_%", "lift", "cum_capture_%"]], width="stretch", hide_index=True)
        with d2:
            st.markdown("**Decile Capture — WoE Scorecard**")
            dw = rep["dec_woe"].copy()
            dw["bad_rate_%"] = (dw["bad_rate"] * 100).round(2)
            dw["cum_capture_%"] = (dw["cum_bad_capture"] * 100).round(2)
            dw["lift"] = dw["lift"].round(2)
            st.dataframe(dw[["decile", "borrowers", "defaults", "bad_rate_%", "lift", "cum_capture_%"]], width="stretch", hide_index=True)

    with tabs[1]:
        st.subheader("Expected Loss (PD * LGD * EAD) vs Interest Revenue")
        p1, p2, p3, p4, p5 = st.columns(5)
        ead_val = p1.number_input("Loan EAD (AED)", 1000, 50000, 5000, 500)
        lgd_val = p2.slider("LGD (%)", 30, 95, 70, 5) / 100.0
        yield_val = p3.slider("Gross Yield (%)", 2.0, 20.0, 8.5, 0.5) / 100.0
        cost_val = p4.number_input("Origination Cost (AED)", 0, 200, 35, 5)
        inc_ead = p5.checkbox("Scale EAD by income (0.5x)", False)

        y_arr = test_df["target_default"].to_numpy(dtype=int)
        p_woe = test_df["pd_woe"].to_numpy(dtype=float)
        p_xgb = test_df["pd_xgb"].to_numpy(dtype=float)
        ead_arr = calc_ead(test_df, default_ead=float(ead_val), income_linked=inc_ead)

        c_base = profit_by_cutoff(y_arr, p_woe, ead_arr, lgd_val, yield_val, float(cost_val))
        c_chal = profit_by_cutoff(y_arr, p_xgb, ead_arr, lgd_val, yield_val, float(cost_val))
        opt_b = best_profit_cutoff(c_base)
        opt_c = best_profit_cutoff(c_chal)

        target_app = st.slider("Compare at Constant Approval Rate (%)", 50.0, 95.0, round(opt_b["approval_rate"] * 100, 1), 0.5)
        iso = compare_same_approval_volume(y_arr, p_woe, p_xgb, ead_arr, target_app / 100.0, lgd_val, yield_val, float(cost_val))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Best XGBoost Cutoff", f"PD <= {opt_c['pd_cutoff']:.1%}", f"Approval: {opt_c['approval_rate']:.1%}")
        m2.metric("Realized Net Profit", f"AED {opt_c['realized_profit_aed']:,.0f}", f"Expected: AED {opt_c['expected_profit_aed']:,.0f}")
        m3.metric(f"Expected Loss Cut @ {target_app:.1f}%", f"{iso['expected_loss_reduction_pct']:.2f}%", f"Baseline EL: AED {iso['baseline']['expected_loss_aed']:,.0f}")
        m4.metric(f"Realized Loss Cut @ {target_app:.1f}%", f"{iso['realized_loss_reduction_pct']:.2f}%", f"Saved: AED {iso['realized_loss_savings_aed']:,.0f}")

        fig_p = make_subplots(specs=[[{"secondary_y": True}]])
        fig_p.add_trace(go.Scatter(x=c_chal["pd_cutoff"], y=c_chal["expected_revenue_aed"] / 1e6, name="Expected Revenue (AED M)", line=dict(color="#1f4e78")), secondary_y=False)
        fig_p.add_trace(go.Scatter(x=c_chal["pd_cutoff"], y=c_chal["expected_loss_aed"] / 1e6, name="Expected Loss (AED M)", line=dict(color="#b91c1c")), secondary_y=False)
        fig_p.add_trace(go.Scatter(x=c_chal["pd_cutoff"], y=c_chal["expected_profit_aed"] / 1e6, name="Expected Net Profit (AED M)", line=dict(color="#0f766e", width=2.8)), secondary_y=False)
        fig_p.add_trace(go.Scatter(x=c_chal["pd_cutoff"], y=c_chal["approval_rate"] * 100, name="Approval Rate (%)", line=dict(color="gray", dash="dot")), secondary_y=True)
        fig_p.add_vline(x=opt_c["pd_cutoff"], line_dash="dash", line_color="#d97706", annotation_text=f"Max Profit @ PD={opt_c['pd_cutoff']:.1%}")
        fig_p.update_xaxes(title_text="Approval PD Cutoff", tickformat=".0%", range=[0.01, 0.45])
        fig_p.update_yaxes(title_text="AED Millions", secondary_y=False)
        fig_p.update_yaxes(title_text="Approval %", range=[0, 105], secondary_y=True)
        fig_p.update_layout(title="Portfolio Revenue vs Expected Credit Loss (XGBoost)", height=420, template="plotly_white")
        st.plotly_chart(fig_p, width="stretch")

        rows = []
        for r in (0.70, 0.75, 0.80, 0.85, 0.90):
            res = compare_same_approval_volume(y_arr, p_woe, p_xgb, ead_arr, r, lgd_val, yield_val, float(cost_val))
            rows.append({
                "Approval Volume": f"{r:.0%} ({res['approved_volume']:,})",
                "WoE Default Rate": f"{res['baseline']['observed_bad_rate']:.2%}",
                "XGB Default Rate": f"{res['challenger']['observed_bad_rate']:.2%}",
                "Expected Loss Cut (%)": round(res["expected_loss_reduction_pct"], 2),
                "Realized Loss Cut (%)": round(res["realized_loss_reduction_pct"], 2),
                "Profit Lift (AED)": round(res["realized_profit_lift_aed"], 0),
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    with tabs[2]:
        st.subheader("WoE / Information Value (IV) & Scorecard Points")
        c1, c2 = st.columns(2)
        with c1:
            fig_iv = px.bar(rep["iv"].head(18).sort_values("iv"), x="iv", y="feature", color="iv_band", orientation="h", title="Top 18 Features by Information Value", template="plotly_white")
            fig_iv.add_vline(x=0.02, line_dash="dash", line_color="gray")
            st.plotly_chart(fig_iv, width="stretch")
        with c2:
            feat_pick = st.selectbox("Select feature to inspect bins", cm["woe_scorecard"]["selected_features"])
            bins = rep["scorecard_tbl"][rep["scorecard_tbl"]["feature"] == feat_pick]
            fig_w = make_subplots(specs=[[{"secondary_y": True}]])
            fig_w.add_trace(go.Bar(x=bins["bin_label"].astype(str), y=bins["pct_total"] * 100, name="Pop %", marker_color="rgba(31,78,120,0.25)"), secondary_y=False)
            fig_w.add_trace(go.Scatter(x=bins["bin_label"].astype(str), y=bins["woe"], name="WoE", mode="lines+markers", line=dict(color="#0f766e", width=2.5)), secondary_y=True)
            fig_w.update_layout(title=f"Monotonic WoE Bins — {feat_pick}", height=360, template="plotly_white")
            st.plotly_chart(fig_w, width="stretch")

        show_bins = bins[["bin_label", "total", "bads", "pct_total", "bad_rate", "woe", "iv_component", "points_rounded"]].copy()
        show_bins["pct_total"] = (show_bins["pct_total"] * 100).round(2)
        show_bins["bad_rate"] = (show_bins["bad_rate"] * 100).round(2)
        show_bins["woe"] = show_bins["woe"].round(4)
        show_bins["iv_component"] = show_bins["iv_component"].round(4)
        st.dataframe(show_bins, width="stretch", hide_index=True)

        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Dropped Features (Low IV / Collinear / Sign Check)**")
            st.dataframe(pd.DataFrame(cm["woe_scorecard"]["dropped_features"]), width="stretch", hide_index=True)
        with g2:
            st.markdown("**Age Cohort Approval Parity Check**")
            st.dataframe(pd.DataFrame(cm["age_parity_audit"]), width="stretch", hide_index=True)

    with tabs[3]:
        st.subheader("Live Loan Underwriting & SHAP Rejection Reason Codes")
        s1, s2, s3, s4 = st.columns(4)
        cutoff = s1.slider("Approval Cutoff PD", 0.02, 0.35, 0.10, 0.01)
        band = s2.slider("Manual Review Band (+/- PD)", 0.00, 0.05, 0.015, 0.005)
        model_pick = s3.selectbox("Primary Model", ["xgb", "woe"], format_func=lambda x: "Calibrated XGBoost" if x == "xgb" else "WoE Scorecard")
        ead_in = s4.number_input("Loan Amount (AED)", 500, 50000, 5000, 500)

        mode = st.radio("Input Mode", ["Pick Holdout Borrower", "Enter Custom Numbers"], horizontal=True)
        app_id = None
        label = "Custom Applicant"

        if mode == "Pick Holdout Borrower":
            preset = st.selectbox("Sample Case", ["High Risk Borrower", "Borderline Borrower", "Clean Prime Borrower", "Missing Income Record", "By Application ID"])
            if preset == "High Risk Borrower":
                cand = test_df[(test_df["pd_xgb"] > 0.25) & (test_df["delinquency_velocity_score"] >= 3)].head(1)
            elif preset == "Borderline Borrower":
                cand = test_df[(test_df["pd_xgb"] >= cutoff - 0.01) & (test_df["pd_xgb"] <= cutoff + 0.01)].head(1)
            elif preset == "Clean Prime Borrower":
                cand = test_df[(test_df["pd_xgb"] < 0.025) & (test_df["monthly_income_clean"] > 6000)].head(1)
            elif preset == "Missing Income Record":
                cand = test_df[(test_df["income_missing_flag"] == 1) & (test_df["estimated_monthly_debt_usd"] > 1000)].head(1)
            else:
                pick_id = st.number_input("Application ID", int(test_df["application_id"].min()), int(test_df["application_id"].max()), int(test_df["application_id"].iloc[0]))
                cand = test_df[test_df["application_id"] == int(pick_id)]
                if cand.empty:
                    cand = test_df.head(1)
            row = cand.iloc[0]
            app_id = int(row["application_id"])
            label = f"Holdout #{app_id} (actual={int(row['target_default'])})"
            feat_row = cand[CREDIT_FEATURES].iloc[[0]]
            fraud_p = st.slider("Checkout Fraud Probability", 0.0, 0.99, 0.02, 0.01)
        else:
            a1, a2, a3, a4, a5 = st.columns(5)
            in_age = a1.slider("Age", 18, 85, 34)
            in_util = a2.slider("Revolving Utilization", 0.0, 1.8, 0.45, 0.05)
            in_inc = a3.number_input("Monthly Income", 0, 50000, 6500, 500)
            in_dti = a4.slider("Debt Ratio", 0.0, 2.0, 0.35, 0.05)
            in_dep = a5.slider("Dependents", 0, 6, 1)

            b1, b2, b3, b4, b5 = st.columns(5)
            in_30 = b1.number_input("30-59 Days Late", 0, 10, 0)
            in_60 = b2.number_input("60-89 Days Late", 0, 10, 0)
            in_90 = b3.number_input("90+ Days Late", 0, 10, 0)
            in_open = b4.number_input("Open Credit Lines", 0, 30, 6)
            in_re = b5.number_input("Real Estate Loans", 0, 10, 1)
            fraud_p = st.slider("Checkout Fraud Probability", 0.0, 0.99, 0.02, 0.01)

            feat_row = make_feature_row(
                age=float(in_age), revolving_utilization=float(in_util),
                monthly_income=float(in_inc) if in_inc > 0 else None, debt_ratio=float(in_dti),
                dpd_30_59=int(in_30), dpd_60_89=int(in_60), dpd_90_plus=int(in_90),
                open_credit_lines=int(in_open), real_estate_lines=int(in_re), dependents=float(in_dep),
            )

        res = score_application(
            feat_row, scorecard, xgb_credit, credit_exp, ead_aed=float(ead_in),
            cutoff_pd=float(cutoff), review_band=float(band), model_choice=model_pick,
            fraud_prob=float(fraud_p), application_id=app_id, label=label,
        )

        msg = f"Decision: **{res['final_decision']}** | Fraud Check: **{res['fraud_status']}** ({res['fraud_prob']:.1%})"
        if "DECLINE" in res["final_decision"]:
            st.error(msg)
        elif "REVIEW" in res["final_decision"] or "OTP" in res["final_decision"]:
            st.warning(msg)
        else:
            st.success(msg)

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("WoE Score", f"{res['score_woe']} pts", f"WoE PD: {res['pd_woe']:.2%}")
        r2.metric("Calibrated XGB PD", f"{res['pd_xgb']:.2%}", f"Cutoff: {cutoff:.1%}")
        r3.metric("Expected Loss", f"AED {res['expected_loss_aed']:,.2f}")
        r4.metric("Expected Profit", f"AED {res['expected_profit_aed']:,.2f}")

        if res["reasons"]:
            st.markdown("**Top Reason Codes**")
            st.dataframe(pd.DataFrame(res["reasons"]), width="stretch", hide_index=True)

        c_sh, c_pt = st.columns(2)
        with c_sh:
            st.plotly_chart(plot_shap_bars(res["shap_df"], "SHAP Feature Contributions (XGBoost)"), width="stretch")
        with c_pt:
            st.markdown("**WoE Scorecard Points Breakdown**")
            pts = res["woe_points_df"][["feature", "raw_value", "bin_label", "points", "points_vs_neutral"]].copy()
            pts["points"] = pts["points"].round(1)
            pts["points_vs_neutral"] = pts["points_vs_neutral"].round(1)
            st.dataframe(pts, width="stretch", hide_index=True)

        with st.form("save_decision_form"):
            note = st.text_input("Officer Note", "")
            if st.form_submit_button("Save Decision to SQLite"):
                row_id = save_decision(res, notes=note)
                st.success(f"Saved to `decisions_log` (ID #{row_id}).")

    with tabs[4]:
        st.subheader("IEEE-CIS Payments Fraud (Chronological Out-of-Time Test)")
        if not rep["fraud"] or not fraud_art:
            st.warning("Run `python run_pipeline.py` without `--credit-only` to generate fraud results.")
        else:
            fm_all = rep["fraud"]["fm"]
            fm = fm_all["test_metrics"]
            fd = fm_all["dataset"]
            st.info(f"Chronological split on `transaction_dt`: {fd['train_txns']:,} train -> {fd['val_txns']:,} val -> {fd['test_txns']:,} OOT test. Dropped leaky global cols: {', '.join(fd['dropped_leaky_cols'])}.")

            f1, f2, f3, f4 = st.columns(4)
            f1.metric("OOT PR-AUC", f"{fm['pr_auc']:.4f}", f"Fraud rate: {fd['test_fraud_rate']:.2%}")
            f2.metric("OOT ROC-AUC / Gini", f"{fm['roc_auc']:.4f}", f"Gini: {fm['gini']:.3f}")
            f3.metric("Recall @ 1% FPR", f"{fm['at_10pct_fpr']['recall']:.1%}", f"Precision: {fm['at_10pct_fpr']['precision']:.1%}")
            f4.metric("Fraud Value Caught", f"{fm['dollar_capture_rate']:.1%}", f"PSI: {fm['psi']:.4f}")

            fl, fr = st.columns(2)
            with fl:
                fig_fs = px.bar(rep["fraud"]["shap"].head(15).sort_values("mean_abs_shap"), x="mean_abs_shap", y="feature", color="reason_code", orientation="h", title="Top 15 Global Fraud SHAP Drivers", template="plotly_white")
                st.plotly_chart(fig_fs, width="stretch")
            with fr:
                oot = rep["fraud"]["oot_sample"]
                oot_f = rep["fraud"]["oot_feats"]
                q = st.selectbox("Filter Transactions", ["High Risk (P >= 0.30)", "Actual Fraud Only", "All Sampled"])
                sub = oot[oot["fraud_prob"] >= 0.30] if q == "High Risk (P >= 0.30)" else (oot[oot["is_fraud"] == 1] if q == "Actual Fraud Only" else oot)
                sub = sub.sort_values("fraud_prob", ascending=False).head(50)
                if not sub.empty:
                    tx_map = {i: f"Txn {int(r.transaction_id)} | ${r.transaction_amt:.2f} | P={r.fraud_prob:.1%} | y={int(r.is_fraud)}" for i, r in sub.iterrows()}
                    sel = st.selectbox("Select Transaction", list(tx_map.keys()), format_func=lambda k: tx_map[k])
                    f_df, f_reasons = explain_fraud_txn(fraud_exp, oot_f.loc[[sel]], fraud_art["pipeline"].feature_names)
                    if f_reasons:
                        st.dataframe(pd.DataFrame(f_reasons), width="stretch", hide_index=True)
                    st.plotly_chart(plot_shap_bars(f_df, f"Txn {int(oot.loc[sel, 'transaction_id'])} SHAP Drivers", top_n=8), width="stretch")

    with tabs[5]:
        st.subheader("SQLite Data Quality Summary & Saved Decisions")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Data Quality Flags (`vw_dq_summary`)**")
            dq = read_sql("SELECT * FROM vw_dq_summary")
            if not dq.empty:
                st.dataframe(dq.T.rename(columns={0: "count"}), width="stretch")
        with c2:
            st.markdown("**Age Cohort Risk (`vw_age_cohort_risk`)**")
            coh = read_sql("SELECT * FROM vw_age_cohort_risk")
            if not coh.empty:
                st.dataframe(coh, width="stretch", hide_index=True)

        st.markdown("**Saved Decisions (`decisions_log`)**")
        log_df = read_sql("SELECT * FROM decisions_log ORDER BY decision_id DESC LIMIT 100")
        if log_df.empty:
            st.caption("No saved decisions yet. Evaluate an applicant in tab 4 and click Save.")
        else:
            st.dataframe(log_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
