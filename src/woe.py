import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.config import SCORE_BASE_ODDS, SCORE_BASE_POINTS, SCORE_MAX, SCORE_MIN, SCORE_PDO


def _bin_stats(bin_ids, y, labels):
    df = pd.DataFrame({"bin_id": bin_ids, "y": y})
    g = df.groupby("bin_id", as_index=False).agg(total=("y", "size"), bads=("y", "sum"))
    g["goods"] = g["total"] - g["bads"]

    # Add 0.5 smoothing so zero-bad bins do not blow up log(good/bad)
    sg = g["goods"].to_numpy(dtype=float) + 0.5
    sb = g["bads"].to_numpy(dtype=float) + 0.5
    dist_good = sg / sg.sum()
    dist_bad = sb / sb.sum()

    woe = np.log(dist_good / dist_bad)
    iv_comp = (dist_good - dist_bad) * woe

    g["bin_label"] = g["bin_id"].map(labels)
    g["pct_total"] = g["total"] / max(len(df), 1)
    g["bad_rate"] = g["bads"] / g["total"].clip(lower=1)
    g["dist_good"] = dist_good
    g["dist_bad"] = dist_bad
    g["woe"] = woe
    g["iv_component"] = iv_comp
    return g.sort_values("bin_id").reset_index(drop=True)


def _make_bin_labels(edges):
    if not edges:
        return {0: "All"}
    labels = {0: f"<= {edges[0]:.4g}"}
    for i in range(1, len(edges)):
        labels[i] = f"({edges[i - 1]:.4g}, {edges[i]:.4g}]"
    labels[len(edges)] = f"> {edges[-1]:.4g}"
    return labels


def _is_monotonic(woes, tol=1e-6):
    if len(woes) <= 2:
        direction = "increasing" if (len(woes) == 2 and woes[1] >= woes[0]) else "decreasing"
        return True, direction
    diffs = np.diff(woes)
    if np.all(diffs >= -tol):
        return True, "increasing"
    if np.all(diffs <= tol):
        return True, "decreasing"
    return False, "non_monotonic"


def _iv_label(iv):
    if iv < 0.02:
        return "Useless (<0.02)"
    if iv < 0.10:
        return "Weak (0.02-0.10)"
    if iv < 0.30:
        return "Medium (0.10-0.30)"
    if iv <= 0.50:
        return "Strong (0.30-0.50)"
    return "Very Strong (>0.50)"


def fit_feature_bins(series, y, max_bins=6, min_bin_frac=0.05):
    name = str(series.name)
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    valid = ~np.isnan(vals)
    n_total = len(vals)
    valid_vals = vals[valid]
    valid_y = y[valid]

    unique_vals = np.unique(valid_vals)
    is_binary = len(unique_vals) == 2 and set(unique_vals).issubset({0.0, 1.0})

    if is_binary:
        min_count = 50
        edges = [0.5]
    elif len(unique_vals) <= 15:
        # Discrete delinquency counts need a slightly smaller min bin size
        min_count = max(int(np.ceil(min(min_bin_frac, 0.03) * n_total)), 50)
        tree = DecisionTreeClassifier(max_leaf_nodes=max_bins, min_samples_leaf=min_count, random_state=42)
        tree.fit(valid_vals.reshape(-1, 1), valid_y)
        splits = tree.tree_.threshold[tree.tree_.feature >= 0]
        edges = sorted(float(t) for t in np.unique(np.round(splits, 8)))
    elif len(unique_vals) > 1:
        min_count = max(int(np.ceil(min_bin_frac * n_total)), 50)
        tree = DecisionTreeClassifier(max_leaf_nodes=max_bins, min_samples_leaf=min_count, random_state=42)
        tree.fit(valid_vals.reshape(-1, 1), valid_y)
        splits = tree.tree_.threshold[tree.tree_.feature >= 0]
        edges = sorted(float(t) for t in np.unique(np.round(splits, 8)))
    else:
        min_count = 50
        edges = []

    # Merge tiny bins and fix any non-monotonic jumps in WoE
    while len(edges) > 0:
        b_ids = np.digitize(valid_vals, bins=edges, right=True)
        counts = np.bincount(b_ids, minlength=len(edges) + 1)
        too_small = np.where(counts < min_count)[0]
        if len(too_small) > 0:
            i = int(too_small[0])
            if i == 0:
                edges.pop(0)
            elif i == len(edges):
                edges.pop(-1)
            else:
                edges.pop(i - 1 if counts[i - 1] <= counts[i + 1] else i)
            continue

        if len(edges) >= 1:
            stats = _bin_stats(b_ids, valid_y, _make_bin_labels(edges))
            woes = stats["woe"].to_numpy()
            ok, _ = _is_monotonic(woes)
            if not ok and len(edges) > 1:
                diffs = np.diff(woes)
                overall = 1.0 if woes[-1] >= woes[0] else -1.0
                bad_steps = np.where(diffs * overall < -1e-6)[0]
                if len(bad_steps) > 0:
                    drop_i = int(bad_steps[np.argmin(np.abs(diffs[bad_steps]))])
                else:
                    drop_i = int(np.argmin(np.abs(diffs)))
                edges.pop(drop_i)
                continue
        break

    label_map = _make_bin_labels(edges)
    all_bins = np.full(n_total, -1, dtype=int)
    if edges:
        all_bins[valid] = np.digitize(valid_vals, bins=edges, right=True)
    else:
        all_bins[valid] = 0

    if np.any(~valid):
        label_map[-1] = "Missing"

    table = _bin_stats(all_bins, y, label_map)
    table.insert(0, "feature", name)
    _, mono_dir = _is_monotonic(table.loc[table["bin_id"] >= 0, "woe"].to_numpy())

    return {
        "feature": name,
        "edges": edges,
        "table": table,
        "iv": float(table["iv_component"].sum()),
        "direction": mono_dir,
    }


class WoEScorecard:
    """WoE/IV binning + Logistic Regression + PDO credit score mapping."""

    def __init__(self, max_bins=6, min_bin_frac=0.05, min_iv=0.02, max_corr=0.75):
        self.max_bins = max_bins
        self.min_bin_frac = min_bin_frac
        self.min_iv = min_iv
        self.max_corr = max_corr

        self.bins = {}
        self.iv_summary = pd.DataFrame()
        self.selected_features = []
        self.dropped_features = []
        self.lr = None
        self.scorecard_table = pd.DataFrame()
        self.factor = SCORE_PDO / np.log(2.0)
        self.offset = SCORE_BASE_POINTS - self.factor * np.log(SCORE_BASE_ODDS)

    def _map_series_to_woe(self, series, info):
        vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        valid = ~np.isnan(vals)
        b_ids = np.full(len(vals), -1, dtype=int)
        if info["edges"]:
            b_ids[valid] = np.digitize(vals[valid], bins=info["edges"], right=True)
        else:
            b_ids[valid] = 0

        woe_map = dict(zip(info["table"]["bin_id"], info["table"]["woe"]))
        return np.array([woe_map.get(int(b), 0.0) for b in b_ids], dtype=float)

    def transform_woe(self, X, features=None):
        cols = features if features is not None else self.selected_features
        return pd.DataFrame(
            {col: self._map_series_to_woe(X[col], self.bins[col]) for col in cols},
            index=X.index,
        )

    def fit(self, X_train, y_train):
        y = np.asarray(y_train, dtype=int)
        self.bins = {}
        self.dropped_features = []

        iv_rows = []
        for col in X_train.columns:
            info = fit_feature_bins(
                X_train[col],
                y,
                max_bins=self.max_bins,
                min_bin_frac=self.min_bin_frac,
            )
            self.bins[col] = info
            iv_rows.append(
                {
                    "feature": col,
                    "iv": info["iv"],
                    "n_bins": len(info["table"]),
                    "monotonic_direction": info["direction"],
                    "iv_band": _iv_label(info["iv"]),
                }
            )

        self.iv_summary = pd.DataFrame(iv_rows).sort_values("iv", ascending=False).reset_index(drop=True)

        # Keep features above minimum IV, sorted strongest first
        keep = [r["feature"] for r in iv_rows if r["iv"] >= self.min_iv]
        keep.sort(key=lambda c: self.bins[c]["iv"], reverse=True)
        for col in X_train.columns:
            if col not in keep:
                self.dropped_features.append(
                    {"feature": col, "reason": f"Low IV ({self.bins[col]['iv']:.4f} < {self.min_iv})"}
                )

        # Drop redundant collinear features
        woe_df = self.transform_woe(X_train, features=keep)
        selected = []
        for col in keep:
            if not selected:
                selected.append(col)
                continue
            corrs = woe_df[selected].apply(lambda s: abs(float(s.corr(woe_df[col]))))
            max_r = float(corrs.max())
            if max_r > self.max_corr:
                self.dropped_features.append(
                    {"feature": col, "reason": f"Too correlated with {corrs.idxmax()} (|r|={max_r:.3f})"}
                )
            else:
                selected.append(col)

        # Positive WoE means safer borrowers, so LR coefficients must be negative
        # If adding correlated features flips a sign positive, drop the worst one and refit
        while True:
            lr = LogisticRegression(max_iter=1000)
            lr.fit(woe_df[selected], y)
            coefs = lr.coef_[0]
            bad_signs = [i for i, b in enumerate(coefs) if b > 1e-6]
            if not bad_signs or len(selected) <= 1:
                self.selected_features = selected
                self.lr = lr
                break
            worst_i = max(bad_signs, key=lambda i: coefs[i])
            removed = selected.pop(worst_i)
            self.dropped_features.append(
                {"feature": removed, "reason": f"Sign flipped in regression (coef={coefs[worst_i]:.4f})"}
            )

        self._build_points_table()
        return self

    def _build_points_table(self):
        intercept = float(self.lr.intercept_[0])
        coefs = dict(zip(self.selected_features, self.lr.coef_[0]))
        per_feat_base = (self.offset - self.factor * intercept) / len(self.selected_features)

        parts = []
        for feat in self.selected_features:
            tbl = self.bins[feat]["table"].copy()
            beta = float(coefs[feat])
            tbl["lr_coef"] = beta
            tbl["points"] = per_feat_base - self.factor * beta * tbl["woe"]
            tbl["points_rounded"] = np.round(tbl["points"]).astype(int)
            parts.append(tbl)
        self.scorecard_table = pd.concat(parts, ignore_index=True)

    def predict_proba(self, X):
        woe_df = self.transform_woe(X, features=self.selected_features)
        return self.lr.predict_proba(woe_df)[:, 1]

    def predict_score(self, X, clipped=False):
        woe_df = self.transform_woe(X, features=self.selected_features)
        logits = self.lr.decision_function(woe_df)
        scores = self.offset - self.factor * logits
        if clipped:
            scores = np.clip(scores, SCORE_MIN, SCORE_MAX)
        return scores

    def explain_score(self, row):
        df_row = row.to_frame().T if isinstance(row, pd.Series) else row.iloc[[0]]
        intercept = float(self.lr.intercept_[0])
        per_feat_base = (self.offset - self.factor * intercept) / len(self.selected_features)
        coefs = dict(zip(self.selected_features, self.lr.coef_[0]))

        rows = []
        for feat in self.selected_features:
            val = pd.to_numeric(df_row[feat].iloc[0], errors="coerce")
            info = self.bins[feat]
            if np.isnan(val):
                bid = -1
            elif info["edges"]:
                bid = int(np.digitize(np.array([float(val)]), bins=info["edges"], right=True)[0])
            else:
                bid = 0

            matched = info["table"][info["table"]["bin_id"] == bid]
            if matched.empty:
                label, woe_val = "Missing", 0.0
            else:
                label = str(matched["bin_label"].iloc[0])
                woe_val = float(matched["woe"].iloc[0])

            beta = float(coefs[feat])
            pts = per_feat_base - self.factor * beta * woe_val
            pts_vs_neutral = -self.factor * beta * woe_val
            rows.append(
                {
                    "feature": feat,
                    "raw_value": None if np.isnan(val) else float(val),
                    "bin_label": label,
                    "woe": woe_val,
                    "points": float(pts),
                    "points_vs_neutral": float(pts_vs_neutral),
                }
            )
        return pd.DataFrame(rows).sort_values("points_vs_neutral", ascending=True).reset_index(drop=True)
