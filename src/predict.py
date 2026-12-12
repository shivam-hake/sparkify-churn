"""
predict.py  (Step 6)
Score users with the saved model and explain each score in plain words.

Usage (from the src folder):
    python predict.py                 -> scores every user, saves reports/user_risk_scores.csv
    python predict.py --user 100010   -> prints one user's risk and top reasons
"""
import argparse
import warnings

import joblib
import numpy as np
import pandas as pd

from config import FEATURES_FILE, MODELS_DIR, REPORTS_DIR
from explain import FRIENDLY, compute_shap

warnings.filterwarnings("ignore")


def risk_band(p, threshold):
    if p >= max(0.5, threshold * 2):
        return "High"
    if p >= threshold:
        return "Medium"
    return "Low"


def load_bundle():
    return joblib.load(MODELS_DIR / "churn_model.joblib")


def score(features: pd.DataFrame, bundle=None, reference: pd.DataFrame = None, top_k=3):
    """
    features : one row per user with the model's feature columns
    reference: table used to judge whether a value is 'high' or 'low' (default: itself)
    Returns probability, risk band, flag and top reasons for every row.
    """
    bundle = bundle or load_bundle()
    cols = bundle["features"]
    X = features[cols]
    ref = reference[cols] if reference is not None else X
    medians = ref.median()

    proba = bundle["calibrated"].predict_proba(X)[:, 1]
    shap_vals, _ = compute_shap(bundle["raw"], X)

    reasons = []
    for i in range(len(X)):
        order = np.argsort(-shap_vals[i])             # biggest push towards churn first
        texts = []
        for j in order[:top_k]:
            if shap_vals[i, j] <= 0:
                break
            name, val = cols[j], X.iloc[i, j]
            level = "high" if val > medians[name] else "low"
            if name.startswith(("os_", "is_")):
                level = "yes" if val == 1 else "no"
            texts.append(f"{FRIENDLY.get(name, name)}: {level} ({val:.2f})")
        reasons.append("; ".join(texts) if texts else "No strong risk signals")

    out = pd.DataFrame({
        "churn_probability": proba.round(3),
        "risk_band": [risk_band(p, bundle["threshold"]) for p in proba],
        "flag_for_offer": (proba >= bundle["threshold"]).astype(int),
        "top_reasons": reasons,
    }, index=features.index)
    return out, shap_vals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", type=str, help="score a single userId")
    args = parser.parse_args()

    bundle = load_bundle()
    df = pd.read_csv(FEATURES_FILE, dtype={"userId": str})
    result, _ = score(df, bundle)
    result.insert(0, "userId", df["userId"])
    result["actually_churned"] = df["churn"]

    if args.user:
        row = result[result["userId"] == args.user]
        if row.empty:
            print(f"User {args.user} not found.")
            return
        r = row.iloc[0]
        print(f"User {r.userId}: churn probability {r.churn_probability:.0%} "
              f"({r.risk_band} risk) | flag for offer: {'YES' if r.flag_for_offer else 'no'}")
        print("Top reasons:", r.top_reasons)
        return

    result = result.sort_values("churn_probability", ascending=False)
    path = REPORTS_DIR / "user_risk_scores.csv"
    result.to_csv(path, index=False)
    print(f"Scored {len(result)} users (threshold {bundle['threshold']:.2f}). "
          f"Flagged for retention offer: {result.flag_for_offer.sum()}")
    print(result.head(5)[["userId", "churn_probability", "risk_band", "top_reasons"]]
          .to_string(index=False))
    print(f"Saved -> {path}")
    print("Note: these are in-sample scores (the final model saw these users). "
          "Honest performance numbers are in reports/metrics.json (hold-out test).")


if __name__ == "__main__":
    main()
