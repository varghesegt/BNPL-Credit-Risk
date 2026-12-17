import json
import pickle

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBClassifier

from src.config import MODELS_DIR, PROCESSED_DIR, RAW_DIR, REPORTS_DIR, SEED, make_dirs
from src.explain import _extract_shap_array
from src.metrics import expected_calibration_error, psi

# These columns in the HuggingFace parquet were precomputed across the entire dataset (target leakage)
# Found these while exploring the parquet columns - dropping them before splitting!
LEAKY_COLS = [
    "card1_txn_count",
    "card1_avg_amt",
    "card1_historical_fraud_rate",
    "email_txn_count",
    "email_historical_fraud_rate",
    "is_high_risk_product",
    "amt_vs_card_avg_ratio",
]

CAT_COLS = [
    "product_cd",
    "card4",
    "card6",
    "purchaser_email_domain",
    "recipient_email_domain",
    "device_type",
]

NUM_COLS = [
    "transaction_amt", "log_amt", "hour_of_day", "day_of_week", "has_identity",
    "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1", "dist2",
    "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12", "C13", "C14",
    "D1", "D2", "D3", "D4", "D5", "D10", "D11", "D15",
    "M1_enc", "M2_enc", "M3_enc", "M4_enc", "M5_enc", "M6_enc", "M7_enc", "M8_enc", "M9_enc",
    "id_01", "id_02", "id_03", "id_05", "id_06", "id_09", "id_11", "id_13", "id_17", "id_19", "id_20",
]

FRAUD_REASONS = {
    "FR01": "High card/entity velocity (C-features)",
    "FR02": "Unusual transaction amount vs card history",
    "FR03": "Risky product code or off-hours timing",
    "FR04": "Card / BIN profile anomaly",
    "FR05": "Email domain mismatch or anonymous email",
    "FR06": "Short time delta / account recency (D-features)",
    "FR07": "Device or digital identity anomaly",
    "FR08": "Address / verification check mismatch",
}


def fraud_reason_code(feat):
    if feat.startswith("C") or feat.startswith("c_"):
        return "FR01"
    if feat in {"transaction_amt", "log_amt", "amt_cents", "is_round_amt", "amt_to_card1_mean_ratio", "amt_card1_zscore"}:
        return "FR02"
    if feat in {"product_cd_enc", "has_identity", "is_night_txn", "hour_of_day", "day_of_week"}:
        return "FR03"
    if feat.startswith("card"):
        return "FR04"
    if "email" in feat:
        return "FR05"
    if feat.startswith("D") or feat.startswith("d_"):
        return "FR06"
    if feat.startswith("id_") or feat == "device_type_enc":
        return "FR07"
    return "FR08"


def _add_row_features(df):
    out = df.copy()
    amt = pd.to_numeric(out["transaction_amt"], errors="coerce").fillna(0.0)
    out["amt_cents"] = amt - np.floor(amt)
    out["is_round_amt"] = (out["amt_cents"].abs() < 1e-4).astype("int8")
    out["is_night_txn"] = out["hour_of_day"].isin([0, 1, 2, 3, 4, 5]).astype("int8")

    p_mail = out["purchaser_email_domain"].fillna("missing").astype(str)
    r_mail = out["recipient_email_domain"].fillna("missing").astype(str)
    out["email_domain_match"] = ((p_mail != "missing") & (p_mail == r_mail)).astype("int8")
    out["missing_recipient_email"] = (r_mail == "missing").astype("int8")
    out["is_anonymous_email"] = (p_mail == "anonymous.com").astype("int8")

    c_cols = [f"C{i}" for i in range(1, 15) if f"C{i}" in out.columns]
    out["c_velocity_sum"] = out[c_cols].fillna(0.0).sum(axis=1)
    out["c_ratio_c1_c2"] = out["C1"].fillna(0.0) / (out["C2"].fillna(0.0) + 1.0)
    out["c_ratio_c13_c1"] = out["C13"].fillna(0.0) / (out["C1"].fillna(0.0) + 1.0)

    d_cols = [c for c in ("D1", "D4", "D10", "D15") if c in out.columns]
    out["d_recency_min"] = out[d_cols].min(axis=1)
    out["d1_to_d15_ratio"] = out["D1"].fillna(0.0) / (out["D15"].fillna(0.0).abs() + 1.0)

    m_cols = [f"M{i}_enc" for i in range(1, 10) if f"M{i}_enc" in out.columns]
    out["m_missing_count"] = out[m_cols].isna().sum(axis=1).astype("int8")
    out["m_positive_sum"] = out[m_cols].fillna(0.0).sum(axis=1)

    id_cols = [c for c in ("id_01", "id_02", "id_03", "id_05", "id_06", "id_11", "id_13", "id_17", "id_19", "id_20") if c in out.columns]
    out["id_missing_count"] = out[id_cols].isna().sum(axis=1).astype("int8")
    return out


class FraudFeatureBuilder:
    def __init__(self):
        self.global_mean = 100.0
        self.global_std = 100.0
        self.card_mean = {}
        self.card_std = {}
        self.card_freq = {}
        self.email_freq = {}
        self.encoder = None
        self.feature_names = []

    def fit(self, df_train):
        self.global_mean = float(df_train["transaction_amt"].mean())
        self.global_std = max(float(df_train["transaction_amt"].std()), 1.0)

        stats = df_train.groupby("card1")["transaction_amt"].agg(["mean", "std", "count"])
        self.card_mean = stats["mean"].to_dict()
        self.card_std = stats["std"].fillna(self.global_std).clip(lower=5.0).to_dict()
        self.card_freq = stats["count"].to_dict()

        mails = df_train["purchaser_email_domain"].fillna("missing").astype(str)
        self.email_freq = mails.value_counts().to_dict()

        cats = df_train[CAT_COLS].fillna("missing").astype(str)
        self.encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
        self.encoder.fit(cats)
        return self

    def transform(self, df):
        work = _add_row_features(df)
        card1 = work["card1"].astype("int64")
        c_mean = card1.map(self.card_mean).fillna(self.global_mean)
        c_std = card1.map(self.card_std).fillna(self.global_std)

        work["card1_train_txn_freq"] = card1.map(self.card_freq).fillna(0).astype("float32")
        work["amt_to_card1_mean_ratio"] = (work["transaction_amt"] / c_mean.clip(lower=1.0)).astype("float32")
        work["amt_card1_zscore"] = ((work["transaction_amt"] - c_mean) / c_std.clip(lower=5.0)).astype("float32")

        mails = work["purchaser_email_domain"].fillna("missing").astype(str)
        work["email_train_freq"] = mails.map(self.email_freq).fillna(0).astype("float32")

        cats = work[CAT_COLS].fillna("missing").astype(str)
        enc = self.encoder.transform(cats)
        for i, col in enumerate(CAT_COLS):
            work[f"{col}_enc"] = enc[:, i].astype("float32")

        extra = [
            "amt_cents", "is_round_amt", "is_night_txn", "email_domain_match",
            "missing_recipient_email", "is_anonymous_email", "c_velocity_sum",
            "c_ratio_c1_c2", "c_ratio_c13_c1", "d_recency_min", "d1_to_d15_ratio",
            "m_missing_count", "m_positive_sum", "id_missing_count",
            "card1_train_txn_freq", "amt_to_card1_mean_ratio", "amt_card1_zscore",
            "email_train_freq", *[f"{c}_enc" for c in CAT_COLS],
        ]
        cols = [c for c in (*NUM_COLS, *extra) if c in work.columns]
        self.feature_names = cols
        return work[cols].astype("float32")


def _metrics_at_fpr(y_true, y_prob, target_fpr):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    valid = np.where(fpr <= target_fpr)[0]
    idx = int(valid[-1]) if len(valid) > 0 else 0
    thresh = float(thresholds[idx])
    flagged = y_prob >= thresh
    tp = int(np.sum(y_true[flagged] == 1))
    prec = float(tp / max(int(np.sum(flagged)), 1))
    return {
        "target_fpr": float(target_fpr),
        "actual_fpr": float(fpr[idx]),
        "threshold": thresh,
        "recall": float(tpr[idx]),
        "precision": prec,
    }


def explain_fraud_txn(explainer, row_features, feature_names, top_k=3):
    sv = _extract_shap_array(explainer, row_features[feature_names].iloc[[0]])[0]
    rows = []
    for feat, val in zip(feature_names, sv):
        raw_v = row_features[feat].iloc[0]
        rows.append(
            {
                "feature": feat,
                "raw_value": None if pd.isna(raw_v) else float(raw_v),
                "shap_value": float(val),
                "reason_code": fraud_reason_code(feat),
            }
        )
    df = pd.DataFrame(rows).sort_values("shap_value", ascending=False).reset_index(drop=True)
    risk = df[df["shap_value"] > 0.0]

    reasons = []
    if not risk.empty:
        grp = (
            risk.groupby("reason_code", as_index=False)
            .agg(shap_impact=("shap_value", "sum"), primary_feature=("feature", "first"))
            .sort_values("shap_impact", ascending=False)
        )
        for _, r in grp.head(top_k).iterrows():
            code = str(r["reason_code"])
            reasons.append(
                {
                    "code": code,
                    "title": FRAUD_REASONS[code],
                    "primary_feature": str(r["primary_feature"]),
                    "shap_impact": float(r["shap_impact"]),
                }
            )
    return df, reasons


def train_fraud_model(parquet_path=None):
    make_dirs()
    src = parquet_path or (RAW_DIR / "ieee_cis_fraud.parquet")
    df = pd.read_parquet(src)

    dropped = [c for c in LEAKY_COLS if c in df.columns]
    df = df.drop(columns=dropped)

    # Sort by time so we train on older transactions and test on future ones
    df = df.sort_values("transaction_dt", kind="mergesort").reset_index(drop=True)
    n = len(df)
    tr_end = int(0.70 * n)
    va_end = int(0.85 * n)

    df_train = df.iloc[:tr_end].reset_index(drop=True)
    df_val = df.iloc[tr_end:va_end].reset_index(drop=True)
    df_test = df.iloc[va_end:].reset_index(drop=True)

    y_train = df_train["is_fraud"].to_numpy(dtype=int)
    y_val = df_val["is_fraud"].to_numpy(dtype=int)
    y_test = df_test["is_fraud"].to_numpy(dtype=int)

    pipe = FraudFeatureBuilder().fit(df_train)
    X_train = pipe.transform(df_train)
    X_val = pipe.transform(df_val)
    X_test = pipe.transform(df_test)

    es_cut = int(0.85 * len(X_train))
    pos = max(int(np.sum(y_train[:es_cut] == 1)), 1)
    neg = int(np.sum(y_train[:es_cut] == 0))
    spw = float(round(np.sqrt(neg / pos), 2))

    xgb_es = XGBClassifier(
        n_estimators=900,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.75,
        min_child_weight=10,
        reg_lambda=5.0,
        reg_alpha=1.0,
        scale_pos_weight=spw,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        early_stopping_rounds=40,
        random_state=SEED,
        n_jobs=-1,
    )
    xgb_es.fit(X_train.iloc[:es_cut], y_train[:es_cut], eval_set=[(X_train.iloc[es_cut:], y_train[es_cut:])], verbose=False)
    best_trees = int(xgb_es.best_iteration + 1)

    xgb_fraud = XGBClassifier(
        n_estimators=best_trees,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.75,
        min_child_weight=10,
        reg_lambda=5.0,
        reg_alpha=1.0,
        scale_pos_weight=spw,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1,
    )
    xgb_fraud.fit(X_train, y_train, verbose=False)

    val_raw = xgb_fraud.predict_proba(X_val)[:, 1]
    cal = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")
    cal.fit(val_raw, y_val)

    train_cal = np.asarray(cal.predict(xgb_fraud.predict_proba(X_train)[:, 1]), dtype=float)
    val_cal = np.asarray(cal.predict(val_raw), dtype=float)
    test_cal = np.asarray(cal.predict(xgb_fraud.predict_proba(X_test)[:, 1]), dtype=float)

    block_thresh = _metrics_at_fpr(y_val, val_cal, 0.005)["threshold"]
    otp_thresh = _metrics_at_fpr(y_val, val_cal, 0.020)["threshold"]

    roc = float(roc_auc_score(y_test, test_cal))
    pr = float(average_precision_score(y_test, test_cal))

    amt_test = df_test["transaction_amt"].to_numpy(dtype=float)
    total_fraud_amt = float(np.sum(amt_test[y_test == 1]))
    caught_mask = (test_cal >= otp_thresh) & (y_test == 1)
    caught_amt = float(np.sum(amt_test[caught_mask]))

    # Sample 4,000 OOT transactions for SHAP summary
    import shap
    explainer = shap.TreeExplainer(xgb_fraud)
    rng = np.random.default_rng(SEED)
    f_idx = np.where(y_test == 1)[0]
    l_idx = np.where(y_test == 0)[0]
    s_idx = np.concatenate([rng.choice(f_idx, min(1000, len(f_idx)), replace=False), rng.choice(l_idx, min(3000, len(l_idx)), replace=False)])

    sv = _extract_shap_array(explainer, X_test.iloc[s_idx][pipe.feature_names])
    shap_df = pd.DataFrame(
        {
            "feature": pipe.feature_names,
            "reason_code": [fraud_reason_code(c) for c in pipe.feature_names],
            "mean_abs_shap": np.mean(np.abs(sv), axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_df.to_csv(REPORTS_DIR / "fraud_shap.csv", index=False)

    with open(MODELS_DIR / "xgb_fraud.pkl", "wb") as f:
        pickle.dump(
            {
                "pipeline": pipe,
                "model": xgb_fraud,
                "calibrator": cal,
                "block_thresh": float(block_thresh),
                "otp_thresh": float(otp_thresh),
            },
            f,
        )

    keep_l = rng.choice(l_idx, min(12000, len(l_idx)), replace=False)
    ui_idx = np.sort(np.concatenate([f_idx, keep_l]))
    ui_sample = df_test.iloc[ui_idx][
        [
            "transaction_id", "transaction_dt", "transaction_amt", "hour_of_day",
            "product_cd", "card4", "card6", "purchaser_email_domain",
            "recipient_email_domain", "device_type", "is_fraud",
        ]
    ].copy()
    ui_sample["fraud_prob"] = test_cal[ui_idx]
    ui_sample.to_parquet(PROCESSED_DIR / "fraud_oot_sample.parquet", index=False)
    X_test.iloc[ui_idx].to_parquet(PROCESSED_DIR / "fraud_oot_features.parquet", index=False)

    summary = {
        "dataset": {
            "dropped_leaky_cols": dropped,
            "total_txns": int(n),
            "train_txns": int(len(df_train)),
            "val_txns": int(len(df_val)),
            "test_txns": int(len(df_test)),
            "train_fraud_rate": float(np.mean(y_train)),
            "test_fraud_rate": float(np.mean(y_test)),
            "num_features": len(pipe.feature_names),
        },
        "model": {
            "scale_pos_weight": spw,
            "best_trees": best_trees,
            "block_threshold": float(block_thresh),
            "otp_threshold": float(otp_thresh),
        },
        "test_metrics": {
            "roc_auc": roc,
            "gini": 2.0 * roc - 1.0,
            "pr_auc": pr,
            "brier": float(brier_score_loss(y_test, test_cal)),
            "ece": expected_calibration_error(y_test, test_cal),
            "psi": psi(train_cal, test_cal),
            "at_05pct_fpr": _metrics_at_fpr(y_test, test_cal, 0.005),
            "at_10pct_fpr": _metrics_at_fpr(y_test, test_cal, 0.010),
            "at_20pct_fpr": _metrics_at_fpr(y_test, test_cal, 0.020),
            "total_fraud_usd": total_fraud_amt,
            "caught_fraud_usd": caught_amt,
            "dollar_capture_rate": float(caught_amt / max(total_fraud_amt, 1.0)),
        },
    }

    with open(REPORTS_DIR / "fraud_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
