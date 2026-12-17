import numpy as np
import pandas as pd
import pytest

from src.woe import WoEScorecard


def test_woe_scorecard_monotonic_and_pdo():
    rng = np.random.default_rng(123)
    n = 3000
    util = rng.uniform(0.0, 1.2, size=n)
    delinq = rng.poisson(0.4, size=n).astype(float)
    income = rng.lognormal(mean=8.6, sigma=0.5, size=n)
    income[rng.random(n) < 0.15] = np.nan

    logit = -3.0 + 2.2 * util + 0.8 * delinq - 0.00012 * np.nan_to_num(income, nan=4000.0)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit)))

    X = pd.DataFrame(
        {
            "revolving_utilization_clean": util,
            "delinquency_velocity_score": delinq,
            "monthly_income_clean": income,
        }
    )

    sc = WoEScorecard(max_bins=5, min_bin_frac=0.05, min_iv=0.02).fit(X, y)
    assert len(sc.selected_features) >= 2
    assert np.all(sc.lr.coef_[0] <= 0.0)

    for feat in sc.selected_features:
        woes = sc.bins[feat]["table"]
        num_woes = woes.loc[woes["bin_id"] >= 0, "woe"].to_numpy()
        if len(num_woes) > 2:
            diffs = np.diff(num_woes)
            assert np.all(diffs >= -1e-6) or np.all(diffs <= 1e-6)

    scores = sc.predict_score(X.iloc[:8], clipped=False)
    probs = sc.predict_proba(X.iloc[:8])
    for i in range(8):
        pts_df = sc.explain_score(X.iloc[[i]])
        assert float(pts_df["points"].sum()) == pytest.approx(float(scores[i]), abs=1e-6)

    order = np.argsort(scores)
    assert np.all(np.diff(probs[order]) <= 1e-9)
