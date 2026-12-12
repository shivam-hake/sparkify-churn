"""
eda.py  (Step 3)
Exploratory Data Analysis: answer simple questions with charts before any modelling.
All charts are saved to reports/figures/.
"""
import matplotlib
matplotlib.use("Agg")  # save charts to files without opening windows
import matplotlib.pyplot as plt
import pandas as pd
from config import CLEAN_FILE, FEATURES_FILE, FIG_DIR

STAY, CHURN = "#2F5D7C", "#E0A030"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print("  saved", name)


def churn_split(feat):
    counts = feat["churn"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.bar(["Stayed", "Churned"], counts.values, color=[STAY, CHURN])
    for i, v in enumerate(counts.values):
        ax.text(i, v + 2, f"{v} ({v / counts.sum():.0%})", ha="center")
    ax.set_title("How many users churned?")
    ax.set_ylabel("Users")
    save(fig, "01_churn_split.png")


def churn_by_level(feat):
    rate = feat.groupby("is_paid_now")["churn"].mean().rename({0: "Free", 1: "Paid"})
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.bar(rate.index, rate.values * 100, color=[CHURN, STAY])
    for i, v in enumerate(rate.values):
        ax.text(i, v * 100 + 0.8, f"{v:.0%}", ha="center")
    ax.set_title("Churn rate: free vs paid (current plan)")
    ax.set_ylabel("Churn rate (%)")
    save(fig, "02_churn_by_plan.png")


def behaviour_boxplots(feat):
    cols = [("tenure_days", "Tenure (days)"),
            ("sessions_per_week", "Sessions per week"),
            ("thumbs_down_share", "Thumbs-down share"),
            ("ads_per_100_songs", "Ads per 100 songs"),
            ("songs_per_session", "Songs per session"),
            ("level_changes", "Plan changes")]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6))
    for ax, (c, title) in zip(axes.ravel(), cols):
        data = [feat.loc[feat.churn == 0, c], feat.loc[feat.churn == 1, c]]
        bp = ax.boxplot(data, tick_labels=["Stayed", "Churned"], patch_artist=True,
                        showfliers=False, widths=0.55,
                        medianprops={"color": "black"})
        for patch, col in zip(bp["boxes"], [STAY, CHURN]):
            patch.set_facecolor(col)
            patch.set_alpha(0.75)
        ax.set_title(title)
    fig.suptitle("Behaviour of churners vs stayers (outliers hidden)", y=1.01)
    save(fig, "03_behaviour_boxplots.png")


def correlation_with_churn(feat):
    corr = feat.drop(columns=["userId"]).corr(numeric_only=True)["churn"].drop("churn")
    corr = corr.sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.barh(corr.index, corr.values, color=[CHURN if v > 0 else STAY for v in corr.values])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_title("Correlation of each feature with churn")
    ax.set_xlabel("Pearson correlation")
    save(fig, "04_correlation_with_churn.png")


def daily_activity(events):
    songs = events[events["page"] == "NextSong"].copy()
    songs["day"] = songs["ts"].dt.floor("D")
    daily = songs.groupby(["day", "churn"])["userId"].nunique().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(daily.index, daily[0], color=STAY, label="Users who stayed")
    ax.plot(daily.index, daily[1], color=CHURN, label="Users who later churned")
    ax.set_title("Daily active listeners over the 2-month log")
    ax.set_ylabel("Active users")
    ax.legend(frameon=False)
    save(fig, "05_daily_active_users.png")


def main():
    feat = pd.read_csv(FEATURES_FILE)
    events = pd.read_parquet(CLEAN_FILE, columns=["userId", "ts", "page", "churn"])
    print("Creating EDA charts...")
    churn_split(feat)
    churn_by_level(feat)
    behaviour_boxplots(feat)
    correlation_with_churn(feat)
    daily_activity(events)


if __name__ == "__main__":
    main()
