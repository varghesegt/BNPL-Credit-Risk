import sqlite3
from pathlib import Path

import pandas as pd
import requests

from src.config import DB_PATH, RAW_DIR, SQL_DIR, make_dirs

GMSC_URLS = [
    "https://raw.githubusercontent.com/mesfind/datasets/master/cs-training.csv",
    "https://raw.githubusercontent.com/timmoti/give_me_some_credit/master/cs-training.csv",
    "https://raw.githubusercontent.com/jxchen/Kaggle/master/Give%20Me%20Some%20Credit/cs-training.csv",
]

IEEE_PARQUET_URL = (
    "https://huggingface.co/datasets/Kshitijbhatt1998/"
    "ieee-fraud-detection-pipeline-features/resolve/main/fraud_features.parquet"
)

GMSC_RENAME = {
    "SeriousDlqin2yrs": "target_default",
    "RevolvingUtilizationOfUnsecuredLines": "revolving_utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "dpd_30_59_raw",
    "DebtRatio": "debt_ratio_raw",
    "MonthlyIncome": "monthly_income_raw",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "dpd_90_plus_raw",
    "NumberRealEstateLoansOrLines": "real_estate_lines",
    "NumberOfTime60-89DaysPastDueNotWorse": "dpd_60_89_raw",
    "NumberOfDependents": "dependents_raw",
}


def read_csv_auto(path, nrows=None):
    with open(path, "r", encoding="utf-8-sig") as f:
        header = f.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    return pd.read_csv(path, sep=sep, nrows=nrows, na_values=["NA", "na", ""])


def download_file(url, dest, timeout=120):
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
        tmp.replace(dest)


def download_gmsc(force=False):
    make_dirs()
    dest = RAW_DIR / "cs-training.csv"
    if dest.exists() and not force:
        return dest

    last_err = None
    for url in GMSC_URLS:
        try:
            download_file(url, dest, timeout=60)
            break
        except Exception as e:
            last_err = e
    else:
        raise RuntimeError(f"Could not download Give Me Some Credit CSV: {last_err}")

    df = read_csv_auto(dest)
    if "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "application_id"})
    elif "" in df.columns:
        df = df.rename(columns={"": "application_id"})
    df.to_csv(dest, index=False)
    return dest


def download_ieee_cis(force=False):
    make_dirs()
    dest = RAW_DIR / "ieee_cis_fraud.parquet"
    if dest.exists() and not force:
        return dest
    download_file(IEEE_PARQUET_URL, dest, timeout=180)
    return dest


def build_sql_db(csv_path=None, db_path=None):
    """Load cs-training.csv into SQLite and run the 3 SQL cleaning/feature scripts."""
    make_dirs()
    source_csv = Path(csv_path) if csv_path else (RAW_DIR / "cs-training.csv")
    target_db = Path(db_path) if db_path else DB_PATH

    df = read_csv_auto(source_csv)
    if "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "application_id"})
    elif "application_id" not in df.columns:
        df.insert(0, "application_id", range(1, len(df) + 1))

    df = df.rename(columns=GMSC_RENAME)
    cols = ["application_id", *GMSC_RENAME.values()]
    df = df[cols].copy()
    df["application_id"] = df["application_id"].astype("int64")
    df["target_default"] = df["target_default"].astype("int64")

    with sqlite3.connect(target_db) as conn:
        df.to_sql("raw_applications", conn, if_exists="replace", index=False)
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_raw_app ON raw_applications(application_id)")

        for sql_name in ("01_clean_data.sql", "02_features.sql", "03_audit_table.sql"):
            sql_text = (SQL_DIR / sql_name).read_text(encoding="utf-8")
            conn.executescript(sql_text)

        dq = pd.read_sql_query("SELECT * FROM vw_dq_summary", conn).iloc[0].to_dict()
        n_rows = int(pd.read_sql_query("SELECT COUNT(*) AS n FROM credit_features", conn).iloc[0]["n"])

    return {
        "db_path": str(target_db),
        "rows": n_rows,
        "dq_summary": {k: int(v) for k, v in dq.items()},
    }


def load_credit_features(db_path=None):
    target_db = Path(db_path) if db_path else DB_PATH
    with sqlite3.connect(target_db) as conn:
        return pd.read_sql_query("SELECT * FROM credit_features ORDER BY application_id", conn)
