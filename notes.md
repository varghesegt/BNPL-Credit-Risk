# Build Notes / Scratchpad

### Data quirks I ran into
- **GMSC `DebtRatio` trap**: Almost messed this up on the first pass. When `MonthlyIncome` is missing (`29,731` rows), `DebtRatio` isn't a ratio at all — the median jumps to over `1,000` because it's raw monthly debt dollars. Fixed this in `sql/01_clean_data.sql` by setting `dti_clean` to `NULL` when income is missing/tiny and keeping raw dollar debt in `estimated_monthly_debt_usd`.
- **96 / 98 codes in late-payment counts**: `269` rows have `96` or `98` in the 30-59 / 60-89 / 90+ DPD columns. Clearly bureau status codes, not 98 late payments. Flagged and nulled out before computing delinquency velocity.
- **IEEE-CIS precomputed columns**: The parquet file from HuggingFace already had `card1_historical_fraud_rate`, `email_historical_fraud_rate`, `card1_avg_amt`, etc. computed across the whole dataset. Keeping them gave unrealistically high AUC because future fraud labels leaked into training. Dropped all 7 and recomputed card/email stats strictly on the first 70% chronological split.

### Modeling notes
- Plain accuracy was ~93.3% even for a dummy model predicting 0 defaults for everyone, so switched completely to ROC-AUC, Gini, KS, PR-AUC, Brier score, and PSI.
- **WoE scorecard**: Had to handle binary flags (`over_limit_flag`) and zero-inflated discrete counts (`dpd_90_plus`, `dpd_60_89`) separately from continuous features in `src/woe.py`, otherwise `min_bin_frac = 5%` collapsed them into a single bin with `IV = 0`. Also dropped `income_per_dependent` and `dti_utilization_interaction` automatically because their regression signs flipped positive in multivariate LR.
- **Calibration bug caught**: Tuning `scale_pos_weight = 3.74` improved PR-AUC on XGBoost, but raw `predict_proba` had mean PD = `15.88%` (real default rate is `6.68%`, `ECE = 0.0919`). Plugging uncalibrated PDs into `EL = PD * LGD * EAD` over-rejects good customers. Fitting `IsotonicRegression` on OOF training predictions brought ECE down to `0.00216`.

### Ideas / TODOs if I expand this later
- Try LightGBM or CatBoost as a third challenger model alongside XGBoost.
- Add an IFRS-9 / Basel IRB unexpected loss calculation on top of the calibrated PDs.
- Connect the Streamlit simulator to a FastAPI endpoint instead of calling Python directly inside `app.py`.
