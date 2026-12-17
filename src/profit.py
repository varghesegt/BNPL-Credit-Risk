import numpy as np
import pandas as pd


def calc_ead(df, default_ead=5000.0, income_linked=False):
    n = len(df)
    if not income_linked or "monthly_income_clean" not in df.columns:
        return np.full(n, float(default_ead), dtype=float)
    inc = pd.to_numeric(df["monthly_income_clean"], errors="coerce").fillna(8000.0).to_numpy(dtype=float)
    return np.clip(inc * 0.5, 1500.0, 25000.0)


def profit_by_cutoff(y_true, pd_pred, ead, lgd=0.70, yield_rate=0.085, cost=35.0):
    """Evaluate Expected Loss = PD * LGD * EAD vs revenue across approval PD thresholds."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(pd_pred, dtype=float)
    ead_arr = np.asarray(ead, dtype=float)
    n = len(y)

    cutoffs = np.unique(
        np.concatenate(
            [
                np.linspace(0.01, 0.25, 49),
                np.linspace(0.26, 0.60, 18),
                np.quantile(p, np.linspace(0.05, 0.99, 39)),
            ]
        )
    )
    cutoffs = np.sort(np.clip(cutoffs, 0.005, 0.95))

    rows = []
    for t in cutoffs:
        ok = p <= t
        n_app = int(np.sum(ok))
        if n_app == 0:
            continue

        app_ead = ead_arr[ok]
        app_pd = p[ok]
        app_y = y[ok]

        exp_loss = float(np.sum(app_pd * lgd * app_ead))
        exp_rev = float(np.sum((1.0 - app_pd) * yield_rate * app_ead))
        op_cost = float(n_app * cost)

        real_loss = float(np.sum(app_y * lgd * app_ead))
        real_rev = float(np.sum((1.0 - app_y) * yield_rate * app_ead))

        rows.append(
            {
                "pd_cutoff": float(t),
                "approved_count": n_app,
                "approval_rate": float(n_app / n),
                "expected_bad_rate": float(np.mean(app_pd)),
                "observed_bad_rate": float(np.mean(app_y)),
                "expected_loss_aed": exp_loss,
                "expected_revenue_aed": exp_rev,
                "expected_profit_aed": exp_rev - exp_loss - op_cost,
                "realized_loss_aed": real_loss,
                "realized_revenue_aed": real_rev,
                "realized_profit_aed": real_rev - real_loss - op_cost,
            }
        )

    return pd.DataFrame(rows).sort_values("pd_cutoff").reset_index(drop=True)


def best_profit_cutoff(curve_df):
    idx = int(curve_df["expected_profit_aed"].idxmax())
    row = curve_df.iloc[idx].to_dict()
    return {k: float(v) if isinstance(v, (np.floating, float)) else int(v) for k, v in row.items()}


def compare_same_approval_volume(
    y_true,
    pd_base,
    pd_chal,
    ead,
    approval_rate,
    lgd=0.70,
    yield_rate=0.085,
    cost=35.0,
):
    """Compare Baseline vs Challenger when approving the exact same number of applicants."""
    y = np.asarray(y_true, dtype=float)
    b = np.asarray(pd_base, dtype=float)
    c = np.asarray(pd_chal, dtype=float)
    ead_arr = np.asarray(ead, dtype=float)
    n = len(y)

    k = int(np.clip(round(approval_rate * n), 1, n))
    base_idx = np.argsort(b, kind="mergesort")[:k]
    chal_idx = np.argsort(c, kind="mergesort")[:k]

    def _stats(idx, probs):
        sel_y = y[idx]
        sel_p = probs[idx]
        sel_ead = ead_arr[idx]
        exp_loss = float(np.sum(sel_p * lgd * sel_ead))
        real_loss = float(np.sum(sel_y * lgd * sel_ead))
        exp_rev = float(np.sum((1.0 - sel_p) * yield_rate * sel_ead))
        real_rev = float(np.sum((1.0 - sel_y) * yield_rate * sel_ead))
        op_cost = float(len(idx) * cost)
        return {
            "approved_count": len(idx),
            "approval_rate": float(len(idx) / n),
            "implied_cutoff": float(np.max(sel_p)),
            "expected_bad_rate": float(np.mean(sel_p)),
            "observed_bad_rate": float(np.mean(sel_y)),
            "expected_loss_aed": exp_loss,
            "realized_loss_aed": real_loss,
            "expected_profit_aed": exp_rev - exp_loss - op_cost,
            "realized_profit_aed": real_rev - real_loss - op_cost,
        }

    base_s = _stats(base_idx, b)
    chal_s = _stats(chal_idx, c)

    exp_cut = 100.0 * (base_s["expected_loss_aed"] - chal_s["expected_loss_aed"]) / max(base_s["expected_loss_aed"], 1e-9)
    real_cut = 100.0 * (base_s["realized_loss_aed"] - chal_s["realized_loss_aed"]) / max(base_s["realized_loss_aed"], 1e-9)

    return {
        "approval_rate": float(approval_rate),
        "approved_volume": k,
        "baseline": base_s,
        "challenger": chal_s,
        "expected_loss_reduction_pct": float(exp_cut),
        "realized_loss_reduction_pct": float(real_cut),
        "realized_loss_savings_aed": float(base_s["realized_loss_aed"] - chal_s["realized_loss_aed"]),
        "realized_profit_lift_aed": float(chal_s["realized_profit_aed"] - base_s["realized_profit_aed"]),
    }
