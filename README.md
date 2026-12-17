# BNPL Credit Risk & Payments Fraud Decision Engine

Built this end-to-end credit risk scorecard and payments fraud project using two public datasets:
- **Give Me Some Credit** (`150,000` records, `6.68%` default rate) for loan underwriting
- **IEEE-CIS Fraud Detection** (`590,540` transactions, `3.50%` fraud rate) for checkout fraud screening

### Why I didn't use accuracy
With only ~6.7% defaults, a dumb model that approves everyone gets **93.3% accuracy** and loses money on every bad loan. Instead, everything here is evaluated on **ROC-AUC, Gini, KS, PR-AUC, Brier score, ECE, PSI**, and **expected credit loss (`PD * LGD * EAD`)**.

### Things I caught in the data (`explore_data.py` & `notes.md`)
1. **Missing income `DebtRatio` bug**: In `cs-training.csv`, when `MonthlyIncome` is missing (`29,731` rows), `DebtRatio` jumps to a median of `1,159` because it stores raw monthly debt dollars instead of a ratio. I separated those out in `sql/01_clean_data.sql` (`dti_clean` vs `estimated_monthly_debt_usd`).
2. **96/98 delinquency codes**: `269` rows had `96` or `98` in the 30/60/90-day late columns — bureau placeholder codes, not actual missed payments.
3. **Calibration shift from `scale_pos_weight`**: Tuning XGBoost with `scale_pos_weight = 3.74` helped ranking, but pushed mean predicted PD up to `15.88%` (`ECE = 0.09194`). Calibrating out-of-fold predictions with Isotonic Regression fixed ECE down to `0.00216` before computing `EL = PD * LGD * EAD`.
4. **Leaky columns in IEEE-CIS parquet**: Dropped 7 precomputed dataset-wide stats (`card1_historical_fraud_rate`, `email_historical_fraud_rate`, etc.) and split strictly by `transaction_dt` (70% train / 15% val / 15% out-of-time test).

### Results on Holdout Splits

**Credit Risk (`30,000` holdout borrowers)**
- **Model A (WoE Logistic Scorecard, PDO 600 @ 50:1):** ROC-AUC `0.8588` | Gini `0.7177` | KS `0.5637` | PR-AUC `0.3732` | Brier `0.05013` | PSI `0.00041`
- **Model B (Calibrated XGBoost, `spw=3.74`):** ROC-AUC `0.8692` | Gini `0.7384` | KS `0.5833` | PR-AUC `0.3928` | Brier `0.04874` | ECE `0.00216` | PSI `0.00348`
- **Profit & Loss Cutoff (`AED 5,000` EAD, `70%` LGD, `8.5%` gross yield, `AED 35` cost):**
  - At **80% constant approval volume** (`24,000` loans): switching from WoE to calibrated XGBoost cuts **expected credit loss by 11.35%** (`8.95%` realized loss cut, `+AED 200,175` net profit).

**Payments Fraud (`88,581` out-of-time transactions, `3.48%` fraud)**
- PR-AUC `0.5037` | ROC-AUC `0.9055` | Gini `0.8110` | PSI `0.00875`
- Recall @ 1% FPR: `39.02%` (Precision `67.47%`) | Fraud value caught (Block + OTP): `46.52%`

### How to run

```powershell
pip install -r requirements.txt
python explore_data.py        # optional EDA checks on raw data
python run_pipeline.py        # builds SQLite DB + trains WoE, XGBoost, and Fraud models
pytest -v                     # runs unit & Streamlit UI tests
streamlit run app.py          # opens the dashboard
```
