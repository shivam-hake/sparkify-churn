"""
explain.py  (Step 5)
Explain the model with SHAP:
  - global: which features push churn risk up or down across all users
  - local : why ONE specific user got their risk score

SHAP runs on the raw (uncalibrated) LightGBM. Calibration is a smooth, increasing
function of the raw score, so it never changes which features matter or in which
direction - it only rescales the final probability.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import shap
import warnings
warnings.filterwarnings("ignore")
from config import FEATURES_FILE, FIG_DIR, MODELS_DIR, REPORTS_DIR

# Friendly names used in charts, the reasons column, and the app
FRIENDLY = {
    "tenure_days": "Days since sign-up",
    "is_male": "Gender (male)",
    "os_windows": "Uses Windows", "os_mac": "Uses Mac",
    "os_ios": "Uses iPhone/iPad", "os_linux": "Uses Linux",
    "songs_per_day": "Songs per day",
    "sessions_per_week": "Sessions per week",
    "songs_per_session": "Songs per session",
    "avg_session_minutes": "Avg session length (min)",
    "unique_artist_ratio": "Artist variety",
    "thumbs_up_per_100_songs": "Thumbs up per 100 songs",
    "thumbs_down_per_100_songs": "Thumbs down per 100 songs",
    "thumbs_down_share": "Share of ratings that are thumbs down",
    "ads_per_100_songs": "Ads per 100 songs",
    "errors_per_session": "Errors per session",
    "help_visits_per_session": "Help page visits per session",
    "settings_visits_per_session": "Settings visits per session",
    "friends_added_per_100_songs": "Friends added per 100 songs",
    "playlist_adds_per_100_songs": "Playlist adds per 100 songs",
    "downgrade_page_per_session": "Downgrade page visits per session",
    "upgrade_page_per_session": "Upgrade page visits per session",
    "is_paid_now": "On paid plan",
    "level_changes": "Number of plan changes",
    "recent_activity_trend": "Recent activity trend",
}


def compute_shap(model, X):
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X)
    if isinstance(values, list):          # older SHAP versions return [class0, class1]
        values = values[1]
    if values.ndim == 3:                  # some versions return (n, features, classes)
        values = values[:, :, 1]
    base = explainer.expected_value
    base = float(base[1] if np.ndim(base) else base)
    return values, base


def main():
    bundle = joblib.load(MODELS_DIR / "churn_model.joblib")
    df = pd.read_csv(FEATURES_FILE)
    X = df[bundle["features"]]
    X_named = X.rename(columns=FRIENDLY)

    values, base = compute_shap(bundle["raw"], X)

    # Save raw SHAP values so predict.py and the app can reuse them
    shap_df = pd.DataFrame(values, columns=bundle["features"])
    shap_df.insert(0, "userId", df["userId"])
    shap_df.to_csv(REPORTS_DIR / "shap_values.csv", index=False)

    # Global importance = mean |SHAP| per feature
    importance = (pd.Series(np.abs(values).mean(axis=0), index=X_named.columns)
                  .sort_values(ascending=False))
    importance.rename("mean_abs_shap").to_csv(REPORTS_DIR / "feature_importance.csv")
    print("Top 8 churn drivers (mean |SHAP|):")
    for name, v in importance.head(8).items():
        print(f"  {name:<40} {v:.3f}")

    # 1) Beeswarm: every dot is a user; colour = feature value, x = push on churn risk
    plt.figure()
    shap.summary_plot(values, X_named, max_display=12, show=False, plot_size=(8, 5.5))
    plt.title("What drives churn risk (each dot = one user)")
    plt.tight_layout(); plt.savefig(FIG_DIR / "10_shap_beeswarm.png", bbox_inches="tight")
    plt.close("all")

    # 2) Bar chart of global importance
    top = importance.head(12)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(top.index, top.values, color="#2F5D7C")
    ax.set_xlabel("Mean |SHAP value| (impact on log-odds of churn)")
    ax.set_title("Global feature importance")
    fig.tight_layout(); fig.savefig(FIG_DIR / "11_shap_importance.png"); plt.close(fig)

    # 3) Waterfall for the highest-risk user: a single prediction, explained
    i = int(np.argmax(bundle["raw"].predict_proba(X)[:, 1]))
    exp = shap.Explanation(values=values[i], base_values=base,
                           data=X_named.iloc[i].round(2).values,
                           feature_names=list(X_named.columns))
    plt.figure()
    shap.plots.waterfall(exp, max_display=10, show=False)
    plt.title(f"Why user {df['userId'].iloc[i]} is high risk")
    plt.tight_layout(); plt.savefig(FIG_DIR / "12_shap_waterfall_example.png", bbox_inches="tight")
    plt.close("all")
    print("Saved SHAP charts and reports/shap_values.csv")


if __name__ == "__main__":
    main()
