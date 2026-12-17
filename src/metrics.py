import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def ks_stat(y_true, y_prob):
    """Return (KS statistic, threshold at max separation)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    fpr, tpr, thresholds = roc_curve(y, p)
    diff = tpr - fpr
    idx = int(np.argmax(diff))
    return float(diff[idx]), float(thresholds[idx])


def expected_calibration_error(y_true, y_prob, n_bins=10):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def calibration_table(y_true, y_prob, n_bins=10):
    """Bin predictions by quantile to compare predicted PD vs actual default rate."""
    df = pd.DataFrame({"y": np.asarray(y_true, dtype=float), "p": np.asarray(y_prob, dtype=float)})
    df["bin"] = pd.qcut(df["p"], q=n_bins, labels=False, duplicates="drop")
    out = (
        df.groupby("bin", as_index=False)
        .agg(
            count=("y", "size"),
            mean_predicted_pd=("p", "mean"),
            observed_default_rate=("y", "mean"),
        )
        .sort_values("mean_predicted_pd")
        .reset_index(drop=True)
    )
    return out


def psi(expected, actual, n_bins=10, eps=1e-6):
    """Population Stability Index (<0.10 stable, 0.10-0.25 monitor, >=0.25 shift)."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[~np.isnan(exp)]
    act = act[~np.isnan(act)]

    edges = np.unique(np.quantile(exp, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)
    exp_pct = np.clip(exp_counts / max(len(exp), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(act), 1), eps, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def decile_table(y_true, y_prob, n_bins=10):
    """Rank borrowers from riskiest (Decile 1) to safest and calculate lift/capture."""
    df = pd.DataFrame({"y": np.asarray(y_true, dtype=int), "pd": np.asarray(y_prob, dtype=float)})
    df["rank_pct"] = df["pd"].rank(method="first", ascending=False) / len(df)
    df["decile"] = np.ceil(df["rank_pct"] * n_bins).astype(int).clip(1, n_bins)

    overall_rate = float(df["y"].mean())
    total_bads = int(df["y"].sum())

    tbl = (
        df.groupby("decile", as_index=False)
        .agg(
            borrowers=("y", "size"),
            defaults=("y", "sum"),
            min_pd=("pd", "min"),
            mean_pd=("pd", "mean"),
            max_pd=("pd", "max"),
        )
        .sort_values("decile")
        .reset_index(drop=True)
    )
    tbl["bad_rate"] = tbl["defaults"] / tbl["borrowers"]
    tbl["lift"] = tbl["bad_rate"] / max(overall_rate, 1e-9)
    tbl["cum_defaults"] = tbl["defaults"].cumsum()
    tbl["cum_bad_capture"] = tbl["cum_defaults"] / max(total_bads, 1)
    tbl["cum_borrowers_pct"] = tbl["borrowers"].cumsum() / len(df)
    return tbl


def eval_binary_model(y_true, y_prob, train_prob=None):
    # We skip plain accuracy because with ~6.7% defaults, predicting all 0s gets ~93% accuracy
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    auc = float(roc_auc_score(y, p))
    ks, ks_cut = ks_stat(y, p)

    out = {
        "roc_auc": auc,
        "gini": 2.0 * auc - 1.0,
        "pr_auc": float(average_precision_score(y, p)),
        "ks": ks,
        "ks_cutoff": ks_cut,
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "mean_pred": float(np.mean(p)),
        "actual_rate": float(np.mean(y)),
    }
    if train_prob is not None:
        out["psi"] = psi(train_prob, p)
    return out
