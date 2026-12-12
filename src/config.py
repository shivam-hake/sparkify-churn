"""
config.py
All paths and settings in one place, so every script uses the same values.
"""
from pathlib import Path

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "mini_sparkify_event_data.json"
RAW_ZIP = ROOT / "data" / "raw" / "mini_sparkify_event_data.zip"
CLEAN_FILE = ROOT / "data" / "processed" / "events_clean.parquet"
FEATURES_FILE = ROOT / "data" / "processed" / "user_features.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

for d in [CLEAN_FILE.parent, MODELS_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ---------- Reproducibility ----------
SEED = 42

# ---------- Validation ----------
TEST_SIZE = 0.20      # 20% of users kept aside as a final hold-out test
CV_FOLDS = 5          # stratified K-fold
CV_REPEATS = 3        # repeat K-fold 3 times with new shuffles (small data -> less luck)
OPTUNA_TRIALS = 40    # tuning trials for LightGBM (kept small to avoid overfitting the CV score)

# ---------- Business cost assumptions (used to pick the decision threshold) ----------
# A retention offer (e.g. one free month) costs the company 1 unit.
# Missing a real churner costs 10 units (their lost future revenue).
COST_FALSE_POSITIVE = 1    # offer given to someone who would have stayed anyway
COST_FALSE_NEGATIVE = 10   # real churner we failed to flag

# ---------- Pages that reveal the answer (must never become features) ----------
LEAKY_PAGES = ["Cancel", "Cancellation Confirmation"]

# ---------- Last N days used for the "recent activity trend" feature ----------
RECENT_DAYS = 14
