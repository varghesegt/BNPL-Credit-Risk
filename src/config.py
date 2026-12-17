import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DB_PATH = DATA_DIR / "credit_risk.db"
SQL_DIR = BASE_DIR / "sql"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

os.environ.setdefault("MPLCONFIGDIR", str(PROCESSED_DIR / ".mpl_cache"))

SEED = 42

# Scorecard scaling: 600 points at 50:1 good-to-bad odds, +20 points doubles odds
SCORE_BASE_POINTS = 600.0
SCORE_BASE_ODDS = 50.0
SCORE_PDO = 20.0
SCORE_MIN = 300
SCORE_MAX = 850

# Default BNPL loan assumptions (AED)
DEFAULT_EAD = 5000.0
DEFAULT_LGD = 0.70
GROSS_YIELD = 0.085
ORIGINATION_COST = 35.0


def make_dirs():
    for folder in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, REPORTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
