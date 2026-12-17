import sqlite3

import numpy as np
import pandas as pd
import pytest

from src.credit_models import CREDIT_FEATURES, CalibratedXGBCredit
from src.data_loader import build_sql_db
from src.decision_engine import make_feature_row, save_decision, score_application
from src.explain import make_tree_explainer
from src.profit import best_profit_cutoff, compare_same_approval_volume, profit_by_cutoff
from src.woe import WoEScorecard


def test_sql_cleaning_and_ratios(tmp_path):
    csv_path = tmp_path / "mini.csv"
    df = pd.DataFrame(
        {
            "application_id": [1, 2, 3],
            "SeriousDlqin2yrs": [0, 1, 1],
            "RevolvingUtilizationOfUnsecuredLines": [0.25, 12.5, 0.90],
            "age": [35, 0, 42],
            "NumberOfTime30-59DaysPastDueNotWorse": [0, 98, 2],
            "DebtRatio": [0.30, 1450.0, 0.45],
            "MonthlyIncome": [8000.0, np.nan, 5000.0],
            "NumberOfOpenCreditLinesAndLoans": [6, 2, 4],
            "NumberOfTimes90DaysLate": [0, 98, 1],
            "NumberRealEstateLoansOrLines": [1, 0, 0],
            "NumberOfTime60-89DaysPastDueNotWorse": [0, 98, 0],
            "NumberOfDependents": [1.0, np.nan, 2.0],
        }
    )
    df.to_csv(csv_path, index=False)
    db_file = tmp_path / "test.db"

    res = build_sql_db(csv_path=csv_path, db_path=db_file)
    dq = res["dq_summary"]
    assert dq["bad_age_count"] == 1
    assert dq["income_missing_count"] == 1
    assert dq["extreme_util_count"] == 1
    assert dq["delinq_sentinel_count"] == 1

    with sqlite3.connect(db_file) as conn:
        feat = pd.read_sql_query("SELECT * FROM credit_features ORDER BY application_id", conn)

    row2 = feat.iloc[1]
    assert pd.isna(row2["dti_clean"])
    assert pd.isna(row2["age_clean"])
    assert float(row2["estimated_monthly_debt_usd"]) == pytest.approx(1450.0)
    assert float(row2["revolving_utilization_clean"]) == pytest.approx(2.0)
    assert int(row2["dpd_90_plus"]) == 0

    row3 = feat.iloc[2]
    assert float(row3["delinquency_velocity_score"]) == pytest.approx(7.0)


def test_profit_optimizer_and_iso_approval():
    rng = np.random.default_rng(99)
    n = 2000
    true_pd = rng.beta(1.5, 18.0, size=n)
    y = rng.binomial(1, true_pd)
    base_pd = np.clip(true_pd + rng.normal(0.0, 0.08, size=n), 0.005, 0.95)
    chal_pd = np.clip(true_pd + rng.normal(0.0, 0.01, size=n), 0.005, 0.95)
    ead = np.full(n, 5000.0)

    curve = profit_by_cutoff(y, chal_pd, ead)
    opt = best_profit_cutoff(curve)
    assert 0.01 <= opt["pd_cutoff"] <= 0.50

    iso = compare_same_approval_volume(y, base_pd, chal_pd, ead, approval_rate=0.80)
    assert iso["baseline"]["approved_count"] == iso["challenger"]["approved_count"]
    assert iso["realized_loss_reduction_pct"] > 0.0


def test_decision_engine_end_to_end(tmp_path):
    rng = np.random.default_rng(77)
    n = 500
    raw = pd.DataFrame(
        {
            "application_id": np.arange(1, n + 1),
            "SeriousDlqin2yrs": np.zeros(n, dtype=int),
            "RevolvingUtilizationOfUnsecuredLines": rng.uniform(0.0, 1.3, size=n),
            "age": rng.integers(21, 72, size=n),
            "NumberOfTime30-59DaysPastDueNotWorse": rng.poisson(0.3, size=n),
            "DebtRatio": rng.uniform(0.05, 1.2, size=n),
            "MonthlyIncome": rng.lognormal(8.7, 0.45, size=n),
            "NumberOfOpenCreditLinesAndLoans": rng.integers(1, 14, size=n),
            "NumberOfTimes90DaysLate": rng.poisson(0.15, size=n),
            "NumberRealEstateLoansOrLines": rng.integers(0, 3, size=n),
            "NumberOfTime60-89DaysPastDueNotWorse": rng.poisson(0.15, size=n),
            "NumberOfDependents": rng.integers(0, 4, size=n),
        }
    )
    logit = -3.1 + 1.9 * raw["RevolvingUtilizationOfUnsecuredLines"] + 1.3 * raw["NumberOfTimes90DaysLate"]
    raw["SeriousDlqin2yrs"] = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit)))

    csv_file = tmp_path / "mini.csv"
    db_file = tmp_path / "mini.db"
    raw.to_csv(csv_file, index=False)
    build_sql_db(csv_path=csv_file, db_path=db_file)

    with sqlite3.connect(db_file) as conn:
        feat_df = pd.read_sql_query("SELECT * FROM credit_features ORDER BY application_id", conn)

    cols = [c for c in CREDIT_FEATURES if c in feat_df.columns]
    X, y = feat_df[cols], feat_df["target_default"].to_numpy(dtype=int)

    sc = WoEScorecard(max_bins=4, min_bin_frac=0.05, min_iv=0.02).fit(X, y)
    xgb = CalibratedXGBCredit(n_splits=3, seed=42).fit(X, y)
    exp = make_tree_explainer(xgb.model)

    risky = make_feature_row(24, 1.45, 2200.0, 0.85, 2, 1, 2, 4, 0, 3)
    res = score_application(risky, sc, xgb, exp, ead_aed=5000.0, cutoff_pd=0.12, fraud_prob=0.01)
    assert res["final_decision"] == "DECLINE"
    assert len(res["reasons"]) >= 1

    row_id = save_decision(res, notes="high delinquency", db_path=db_file)
    assert row_id == 1
