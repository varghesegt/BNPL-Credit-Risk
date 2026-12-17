import json
import pickle

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from src.config import (
    DEFAULT_EAD,
    DEFAULT_LGD,
    GROSS_YIELD,
    MODELS_DIR,
    ORIGINATION_COST,
    PROCESSED_DIR,
    REPORTS_DIR,
    SEED,
    make_dirs,
)
from src.data_loader import load_credit_features
from src.explain import global_shap_summary, make_tree_explainer
from src.metrics import calibration_table, decile_table, eval_binary_model, psi
from src.profit import (
    best_profit_cutoff,
    calc_ead,
    compare_same_approval_volume,
    profit_by_cutoff,
)
from src.woe import WoEScorecard

CREDIT_FEATURES = [
    "age_clean",
    "revolving_utilization_clean",
    "over_limit_flag",
    "dti_clean",
    "monthly_income_clean",
    "log_monthly_income",
    "estimated_monthly_debt_usd",
    "log_monthly_debt",
    "net_disposable_income",
    "income_per_dependent",
    "dpd_30_59",
    "dpd_60_89",
    "dpd_90_plus",
    "open_credit_lines",
    "real_estate_lines",
    "unsecured_lines_count",
    "secured_to_total_lines_ratio",
    "unsecured_line_share",
    "dependents_clean",
    "total_delinq_events",
    "delinquency_velocity_score",
    "severe_delinq_share",
    "delinq_escalation_index",
    "delinq_per_open_line",
    "utilization_delinq_stress",
    "dti_utilization_interaction",
    "income_missing_flag",
    "low_income_flag",
    "extreme_util_flag",
    "extreme_dti_flag",
    "delinq_sentinel_flag",
]


class CalibratedXGBCredit:
    """XGBoost with scale_pos_weight CV tuning and out-of-fold probability calibration."""

    def __init__(self, n_splits=5, seed=SEED):
        self.n_splits = n_splits
        self.seed = seed
        self.feature_names = []
        self.best_spw = 1.0
        self.best_trees = 250
        self.trials = []
        self.model = None
        self.cal_method = "isotonic"
        self.iso = None
        self.platt = None
        self.oof_cal = None

    def _new_xgb(self, spw, n_estimators=800, early_stop=None):
        params = dict(
            n_estimators=n_estimators,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=20,
            reg_lambda=5.0,
            reg_alpha=1.0,
            scale_pos_weight=spw,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            random_state=self.seed,
            n_jobs=-1,
        )
        if early_stop is not None:
            params["early_stopping_rounds"] = early_stop
        return XGBClassifier(**params)

    def fit(self, X_train, y_train):
        self.feature_names = list(X_train.columns)
        y = np.asarray(y_train, dtype=int)

        pos = max(int(np.sum(y == 1)), 1)
        neg = int(np.sum(y == 0))
        ratio = neg / pos
        spw_choices = [1.0, float(round(np.sqrt(ratio), 2)), float(round(ratio, 2))]

        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
        best_combo = -1.0
        best_oof = None

        for spw in spw_choices:
            oof = np.zeros(len(y), dtype=float)
            iters = []
            for tr_idx, va_idx in skf.split(X_train, y):
                clf = self._new_xgb(spw=spw, n_estimators=900, early_stop=40)
                clf.fit(
                    X_train.iloc[tr_idx],
                    y[tr_idx],
                    eval_set=[(X_train.iloc[va_idx], y[va_idx])],
                    verbose=False,
                )
                oof[va_idx] = clf.predict_proba(X_train.iloc[va_idx])[:, 1]
                iters.append(int(clf.best_iteration) + 1)

            roc = float(roc_auc_score(y, oof))
            pr = float(average_precision_score(y, oof))
            mean_trees = int(np.clip(round(np.mean(iters)), 50, 900))
            self.trials.append({"scale_pos_weight": spw, "roc_auc": roc, "pr_auc": pr, "trees": mean_trees})

            score = 0.5 * roc + 0.5 * pr
            if score > best_combo:
                best_combo = score
                best_oof = oof
                self.best_spw = spw
                self.best_trees = mean_trees

        # scale_pos_weight > 1 pushes raw probabilities up, so we calibrate OOF outputs back to true PDs
        # tried both Platt scaling and isotonic regression -> pick whichever gets lower Brier score
        clipped = np.clip(best_oof, 1e-6, 1.0 - 1e-6)
        oof_logit = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

        platt = LogisticRegression(max_iter=1000)
        platt.fit(oof_logit, y)
        platt_p = platt.predict_proba(oof_logit)[:, 1]

        iso = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")
        iso.fit(best_oof, y)
        iso_p = iso.predict(best_oof)

        self.platt = platt
        self.iso = iso
        if brier_score_loss(y, iso_p) <= brier_score_loss(y, platt_p):
            self.cal_method = "isotonic"
            self.oof_cal = iso_p
        else:
            self.cal_method = "platt"
            self.oof_cal = platt_p

        self.model = self._new_xgb(spw=self.best_spw, n_estimators=self.best_trees)
        self.model.fit(X_train, y, verbose=False)
        return self

    def predict_raw(self, X):
        return self.model.predict_proba(X[self.feature_names])[:, 1]

    def predict_proba(self, X):
        raw = self.predict_raw(X)
        if self.cal_method == "isotonic":
            return np.asarray(self.iso.predict(raw), dtype=float)
        clipped = np.clip(raw, 1e-6, 1.0 - 1e-6)
        logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
        return np.asarray(self.platt.predict_proba(logits)[:, 1], dtype=float)


def _age_parity_check(df_test, pd_xgb, y_test, cutoff):
    ages = pd.to_numeric(df_test["age_clean"], errors="coerce")
    bands = pd.cut(ages, bins=[17, 29, 44, 59, 120], labels=["18-29", "30-44", "45-59", "60+"])
    bands = bands.astype("object").fillna("Unknown")

    tmp = pd.DataFrame(
        {
            "age_band": bands.to_numpy(),
            "approved": (pd_xgb <= cutoff).astype(int),
            "pd": pd_xgb,
            "default": y_test,
        }
    )
    rows = []
    for band, grp in tmp.groupby("age_band", sort=False):
        rows.append(
            {
                "age_band": str(band),
                "count": int(len(grp)),
                "approval_rate": float(grp["approved"].mean()),
                "mean_pred_pd": float(grp["pd"].mean()),
                "actual_default_rate": float(grp["default"].mean()),
            }
        )
    order = {"18-29": 0, "30-44": 1, "45-59": 2, "60+": 3, "Unknown": 4}
    rows.sort(key=lambda r: order.get(r["age_band"], 9))
    return rows


def train_credit_models(db_path=None):
    make_dirs()
    df = load_credit_features(db_path=db_path)
    feat_cols = [c for c in CREDIT_FEATURES if c in df.columns]
    X_all = df[feat_cols].copy()
    y_all = df["target_default"].to_numpy(dtype=int)

    # 65% train / 15% validation / 20% untouched holdout test
    idx = np.arange(len(df))
    idx_tv, idx_test = train_test_split(idx, test_size=0.20, stratify=y_all, random_state=SEED)
    idx_train, idx_val = train_test_split(idx_tv, test_size=0.15 / 0.80, stratify=y_all[idx_tv], random_state=SEED)

    X_train, y_train = X_all.iloc[idx_train].reset_index(drop=True), y_all[idx_train]
    X_val, y_val = X_all.iloc[idx_val].reset_index(drop=True), y_all[idx_val]
    X_test, y_test = X_all.iloc[idx_test].reset_index(drop=True), y_all[idx_test]
    df_test = df.iloc[idx_test].reset_index(drop=True)

    # Model A: WoE + Logistic Regression scorecard
    scorecard = WoEScorecard(max_bins=6, min_bin_frac=0.05, min_iv=0.02, max_corr=0.75)
    scorecard.fit(X_train, y_train)

    pd_woe_train = scorecard.predict_proba(X_train)
    pd_woe_val = scorecard.predict_proba(X_val)
    pd_woe_test = scorecard.predict_proba(X_test)
    score_train = scorecard.predict_score(X_train, clipped=True)
    score_test = scorecard.predict_score(X_test, clipped=True)

    # Model B: Imbalance-tuned & calibrated XGBoost
    # TODO: maybe benchmark LightGBM alongside XGBoost later
    xgb_model = CalibratedXGBCredit(n_splits=5, seed=SEED)
    xgb_model.fit(X_train, y_train)

    pd_xgb_train = xgb_model.oof_cal
    pd_xgb_val = xgb_model.predict_proba(X_val)
    pd_xgb_test_raw = xgb_model.predict_raw(X_test)
    pd_xgb_test = xgb_model.predict_proba(X_test)

    m_woe_val = eval_binary_model(y_val, pd_woe_val, train_prob=pd_woe_train)
    m_woe_test = eval_binary_model(y_test, pd_woe_test, train_prob=pd_woe_train)
    m_woe_test["score_psi"] = psi(score_train, score_test)

    m_xgb_val = eval_binary_model(y_val, pd_xgb_val, train_prob=pd_xgb_train)
    m_xgb_raw_test = eval_binary_model(y_test, pd_xgb_test_raw)
    m_xgb_test = eval_binary_model(y_test, pd_xgb_test, train_prob=pd_xgb_train)

    # Global SHAP importance on a 5,000-row stratified holdout sample
    explainer = make_tree_explainer(xgb_model.model)
    samp_idx = train_test_split(np.arange(len(X_test)), train_size=min(5000, len(X_test)), stratify=y_test, random_state=SEED)[0]
    shap_global = global_shap_summary(explainer, X_test.iloc[samp_idx], xgb_model.feature_names)

    # Profit cutoff curves and constant-approval comparison
    ead_test = calc_ead(df_test, default_ead=DEFAULT_EAD)
    curve_base = profit_by_cutoff(y_test, pd_woe_test, ead_test, DEFAULT_LGD, GROSS_YIELD, ORIGINATION_COST)
    curve_chal = profit_by_cutoff(y_test, pd_xgb_test, ead_test, DEFAULT_LGD, GROSS_YIELD, ORIGINATION_COST)

    opt_base = best_profit_cutoff(curve_base)
    opt_chal = best_profit_cutoff(curve_chal)

    iso_opt = compare_same_approval_volume(
        y_test, pd_woe_test, pd_xgb_test, ead_test, opt_base["approval_rate"], DEFAULT_LGD, GROSS_YIELD, ORIGINATION_COST
    )
    iso_grid = [
        compare_same_approval_volume(y_test, pd_woe_test, pd_xgb_test, ead_test, r, DEFAULT_LGD, GROSS_YIELD, ORIGINATION_COST)
        for r in (0.70, 0.75, 0.80, 0.85, 0.90)
    ]

    with open(MODELS_DIR / "woe_scorecard.pkl", "wb") as f:
        pickle.dump(scorecard, f)
    with open(MODELS_DIR / "xgb_credit.pkl", "wb") as f:
        pickle.dump(xgb_model, f)

    scored = df_test.copy()
    scored["pd_woe"] = pd_woe_test
    scored["score_woe"] = np.round(score_test).astype(int)
    scored["pd_xgb_raw"] = pd_xgb_test_raw
    scored["pd_xgb"] = pd_xgb_test
    scored["ead_aed"] = ead_test
    scored.to_parquet(PROCESSED_DIR / "credit_test_scored.parquet", index=False)

    scorecard.iv_summary.to_csv(REPORTS_DIR / "credit_iv_summary.csv", index=False)
    scorecard.scorecard_table.to_csv(REPORTS_DIR / "credit_scorecard_table.csv", index=False)
    decile_table(y_test, pd_woe_test).to_csv(REPORTS_DIR / "credit_deciles_woe.csv", index=False)
    decile_table(y_test, pd_xgb_test).to_csv(REPORTS_DIR / "credit_deciles_xgb.csv", index=False)
    shap_global.to_csv(REPORTS_DIR / "credit_shap_global.csv", index=False)
    curve_base.to_csv(REPORTS_DIR / "credit_profit_woe.csv", index=False)
    curve_chal.to_csv(REPORTS_DIR / "credit_profit_xgb.csv", index=False)
    calibration_table(y_test, pd_woe_test).to_csv(REPORTS_DIR / "credit_cal_woe.csv", index=False)
    calibration_table(y_test, pd_xgb_test_raw).to_csv(REPORTS_DIR / "credit_cal_xgb_raw.csv", index=False)
    calibration_table(y_test, pd_xgb_test).to_csv(REPORTS_DIR / "credit_cal_xgb_cal.csv", index=False)

    summary = {
        "dataset": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
            "default_rate": float(np.mean(y_all)),
            "test_default_rate": float(np.mean(y_test)),
            "num_features": len(feat_cols),
        },
        "woe_scorecard": {
            "selected_features": scorecard.selected_features,
            "dropped_features": scorecard.dropped_features,
            "val_metrics": m_woe_val,
            "test_metrics": m_woe_test,
            "best_cutoff": opt_base,
        },
        "xgb_challenger": {
            "best_scale_pos_weight": xgb_model.best_spw,
            "best_trees": xgb_model.best_trees,
            "calibration_method": xgb_model.cal_method,
            "cv_trials": xgb_model.trials,
            "val_metrics": m_xgb_val,
            "test_raw_metrics": m_xgb_raw_test,
            "test_metrics": m_xgb_test,
            "best_cutoff": opt_chal,
        },
        "iso_approval_at_woe_opt": iso_opt,
        "iso_approval_grid": iso_grid,
        "age_parity_audit": _age_parity_check(df_test, pd_xgb_test, y_test, opt_chal["pd_cutoff"]),
    }

    with open(REPORTS_DIR / "credit_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
