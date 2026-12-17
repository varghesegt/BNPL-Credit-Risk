# %%
# Quick EDA checks on Give Me Some Credit & IEEE-CIS before writing SQL cleaning rules
import pandas as pd

from src.config import RAW_DIR
from src.data_loader import read_csv_auto

# %%
df = read_csv_auto(RAW_DIR / "cs-training.csv")
print("GMSC shape:", df.shape)
print("Default rate:", round(df["SeriousDlqin2yrs"].mean() * 100, 2), "%")
print("\nMissing values:\n", df.isna().sum())

# %%
# Check DebtRatio weirdness when MonthlyIncome is NaN
no_inc = df[df["MonthlyIncome"].isna()]
has_inc = df[df["MonthlyIncome"] > 10]
print("\nMedian DebtRatio when income is present:", round(has_inc["DebtRatio"].median(), 3))
print("Median DebtRatio when income is missing:", round(no_inc["DebtRatio"].median(), 1))
# Yep, when MonthlyIncome is missing, DebtRatio is dollar debt (median ~1159), not a ratio!

# %%
# Check weird 96/98 sentinel numbers in delinquency columns
for col in [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]:
    weird = df[df[col] >= 90]
    print(f"{col} >= 90 count: {len(weird)} | unique values: {sorted(weird[col].unique().tolist())}")

print("Age < 18 or > 105 count:", len(df[(df["age"] < 18) | (df["age"] > 105)]))
print("Utilization > 2.0 count:", len(df[df["RevolvingUtilizationOfUnsecuredLines"] > 2.0]))

# %%
# Quick look at the IEEE-CIS fraud parquet
fraud_path = RAW_DIR / "ieee_cis_fraud.parquet"
if fraud_path.exists():
    fdf = pd.read_parquet(fraud_path)
    print("\nIEEE-CIS shape:", fdf.shape)
    print("Fraud rate:", round(fdf["is_fraud"].mean() * 100, 2), "%")
    # Notice card1_historical_fraud_rate & email_historical_fraud_rate exist in the source parquet!
    # Those look like precomputed full-dataset averages -> have to drop them before training
    sus_cols = [c for c in fdf.columns if "historical" in c or "avg" in c or "txn_count" in c]
    print("Suspicious precomputed cols to drop:", sus_cols)
