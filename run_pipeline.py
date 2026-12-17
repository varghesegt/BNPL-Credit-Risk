import argparse

from src.credit_models import train_credit_models
from src.data_loader import build_sql_db, download_gmsc, download_ieee_cis
from src.fraud_model import train_fraud_model


def main():
    parser = argparse.ArgumentParser(description="Run BNPL credit risk and fraud pipeline.")
    parser.add_argument("--skip-download", action="store_true", help="Use local files in data/raw/")
    parser.add_argument("--credit-only", action="store_true", help="Skip IEEE-CIS fraud training")
    args = parser.parse_args()

    if not args.skip_download:
        print("Checking/downloading datasets...")
        download_gmsc()
        if not args.credit_only:
            download_ieee_cis()

    print("Building SQLite database & cleaning features...")
    sql_res = build_sql_db()
    print(f"SQLite ready: {sql_res['rows']:,} rows -> {sql_res['db_path']}")
    print("DQ flags:", sql_res["dq_summary"])

    print("Training Model A (WoE Scorecard) and Model B (Calibrated XGBoost)...")
    cm = train_credit_models()
    m_woe = cm["woe_scorecard"]["test_metrics"]
    m_xgb = cm["xgb_challenger"]["test_metrics"]
    m_raw = cm["xgb_challenger"]["test_raw_metrics"]
    iso = cm["iso_approval_at_woe_opt"]

    print(
        f"WoE Scorecard | ROC-AUC: {m_woe['roc_auc']:.4f} | Gini: {m_woe['gini']:.4f} | "
        f"KS: {m_woe['ks']:.4f} | PR-AUC: {m_woe['pr_auc']:.4f} | Brier: {m_woe['brier']:.5f}"
    )
    print(
        f"XGBoost Raw   | ROC-AUC: {m_raw['roc_auc']:.4f} | ECE before calibration: {m_raw['ece']:.5f}"
    )
    print(
        f"XGBoost Calib | ROC-AUC: {m_xgb['roc_auc']:.4f} | Gini: {m_xgb['gini']:.4f} | "
        f"KS: {m_xgb['ks']:.4f} | PR-AUC: {m_xgb['pr_auc']:.4f} | ECE: {m_xgb['ece']:.5f} | PSI: {m_xgb['psi']:.5f}"
    )
    print(
        f"Same approval volume ({iso['approval_rate']:.1%}): "
        f"Expected Loss cut {iso['expected_loss_reduction_pct']:.2f}% | "
        f"Realized Loss cut {iso['realized_loss_reduction_pct']:.2f}% | "
        f"Profit lift AED {iso['realized_profit_lift_aed']:,.0f}"
    )

    if not args.credit_only:
        print("Training IEEE-CIS temporal fraud model...")
        fm = train_fraud_model()["test_metrics"]
        print(
            f"Fraud OOT     | PR-AUC: {fm['pr_auc']:.4f} | ROC-AUC: {fm['roc_auc']:.4f} | "
            f"Gini: {fm['gini']:.4f} | Recall@1%FPR: {fm['at_10pct_fpr']['recall']:.2%} | "
            f"Value caught: {fm['dollar_capture_rate']:.2%}"
        )


if __name__ == "__main__":
    main()
