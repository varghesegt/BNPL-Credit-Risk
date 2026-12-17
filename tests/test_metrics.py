import numpy as np
import pytest

from src.metrics import decile_table, eval_binary_model, expected_calibration_error, ks_stat, psi


def test_metrics_perfect_split():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.05, 0.1, 0.15, 0.2, 0.8, 0.85, 0.9, 0.95])
    m = eval_binary_model(y, p)

    assert "accuracy" not in m
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["gini"] == pytest.approx(1.0)
    assert m["ks"] == pytest.approx(1.0)
    assert m["pr_auc"] == pytest.approx(1.0)


def test_psi_detects_shift():
    rng = np.random.default_rng(42)
    ref = rng.beta(2, 18, size=5000)
    same = rng.beta(2, 18, size=5000)
    shifted = rng.beta(6, 10, size=5000)

    assert psi(ref, same) < 0.02
    assert psi(ref, shifted) > 0.25


def test_deciles_and_ece():
    rng = np.random.default_rng(7)
    p = rng.uniform(0.01, 0.40, size=1000)
    y = rng.binomial(1, p)

    tbl = decile_table(y, p, n_bins=10)
    assert len(tbl) == 10
    assert int(tbl["borrowers"].sum()) == 1000
    assert tbl["cum_bad_capture"].iloc[-1] == pytest.approx(1.0)

    ece = expected_calibration_error(y, p)
    assert 0.0 <= ece < 0.06
    ks, _ = ks_stat(y, p)
    assert 0.0 <= ks <= 1.0
