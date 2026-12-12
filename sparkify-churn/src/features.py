"""
features.py  (Step 2)
Turn ~278k raw events into ONE ROW PER USER with behaviour features + churn label.

Input : data/processed/events_clean.parquet
Output: data/processed/user_features.csv

Rule: the 'Cancel' and 'Cancellation Confirmation' pages are removed BEFORE building
features. If we kept them, the model would simply learn "visited cancel page = churn"
(data leakage) and be useless in real life.
"""
import numpy as np
import pandas as pd
from config import CLEAN_FILE, FEATURES_FILE, LEAKY_PAGES, RECENT_DAYS


def page_count(df, page_name):
    """How many times each user visited a given page."""
    return df[df["page"] == page_name].groupby("userId").size()


def parse_os(user_agent: str) -> str:
    ua = str(user_agent)
    if "iPhone" in ua or "iPad" in ua:
        return "ios"
    if "Macintosh" in ua:
        return "mac"
    if "Windows" in ua:
        return "windows"
    return "linux"


def build_features(events: pd.DataFrame) -> pd.DataFrame:
    # Labels first (one per user), then drop the pages that leak the answer
    labels = events.groupby("userId")["churn"].first()
    ev = events[~events["page"].isin(LEAKY_PAGES)].copy()

    g = ev.groupby("userId")
    first_ts, last_ts = g["ts"].min(), g["ts"].max()

    # Observation length in days (at least 1 day so we never divide by zero)
    span_days = ((last_ts - first_ts).dt.total_seconds() / 86400).clip(lower=1)

    feat = pd.DataFrame(index=labels.index)

    # ---------- Profile ----------
    feat["tenure_days"] = (last_ts - g["registration"].first()).dt.total_seconds() / 86400
    feat["is_male"] = (g["gender"].first() == "M").astype(int)
    os_series = g["userAgent"].first().map(parse_os)
    for os_name in ["windows", "mac", "ios", "linux"]:
        feat[f"os_{os_name}"] = (os_series == os_name).astype(int)

    # ---------- Engagement ----------
    songs = page_count(ev, "NextSong").reindex(feat.index, fill_value=0)
    sessions = g["sessionId"].nunique()
    feat["songs_per_day"] = songs / span_days
    feat["sessions_per_week"] = sessions / span_days * 7
    feat["songs_per_session"] = songs / sessions

    sess = ev.groupby(["userId", "sessionId"])["ts"].agg(["min", "max"])
    sess_minutes = (sess["max"] - sess["min"]).dt.total_seconds() / 60
    feat["avg_session_minutes"] = sess_minutes.groupby("userId").mean()

    artists = ev[ev["page"] == "NextSong"].groupby("userId")["artist"].nunique()
    feat["unique_artist_ratio"] = (artists / songs.replace(0, np.nan)).fillna(0)

    per100 = songs.replace(0, np.nan) / 100  # "per 100 songs" normaliser

    # ---------- Satisfaction ----------
    up = page_count(ev, "Thumbs Up").reindex(feat.index, fill_value=0)
    down = page_count(ev, "Thumbs Down").reindex(feat.index, fill_value=0)
    feat["thumbs_up_per_100_songs"] = (up / per100).fillna(0)
    feat["thumbs_down_per_100_songs"] = (down / per100).fillna(0)
    feat["thumbs_down_share"] = (down / (up + down).replace(0, np.nan)).fillna(0)

    # ---------- Friction / frustration ----------
    ads = page_count(ev, "Roll Advert").reindex(feat.index, fill_value=0)
    feat["ads_per_100_songs"] = (ads / per100).fillna(0)
    for page, name in [("Error", "errors"), ("Help", "help_visits"),
                       ("Settings", "settings_visits")]:
        feat[f"{name}_per_session"] = page_count(ev, page).reindex(feat.index, fill_value=0) / sessions

    # ---------- Social ----------
    for page, name in [("Add Friend", "friends_added"), ("Add to Playlist", "playlist_adds")]:
        cnt = page_count(ev, page).reindex(feat.index, fill_value=0)
        feat[f"{name}_per_100_songs"] = (cnt / per100).fillna(0)

    # ---------- Subscription ----------
    feat["downgrade_page_per_session"] = page_count(ev, "Downgrade").reindex(feat.index, fill_value=0) / sessions
    feat["upgrade_page_per_session"] = page_count(ev, "Upgrade").reindex(feat.index, fill_value=0) / sessions
    feat["is_paid_now"] = (g["level"].last() == "paid").astype(int)
    feat["level_changes"] = g["level"].apply(lambda s: int((s != s.shift()).sum() - 1))

    # ---------- Trend: last RECENT_DAYS vs earlier ----------
    # ratio < 1 means the user is listening less recently than before
    cutoff = (last_ts - pd.Timedelta(days=RECENT_DAYS)).rename("cutoff")
    song_ev = ev[ev["page"] == "NextSong"].join(cutoff, on="userId")
    recent = song_ev[song_ev["ts"] > song_ev["cutoff"]].groupby("userId").size()
    early = song_ev[song_ev["ts"] <= song_ev["cutoff"]].groupby("userId").size()
    early_days = (span_days - RECENT_DAYS).clip(lower=0)
    recent_rate = recent.reindex(feat.index, fill_value=0) / np.minimum(span_days, RECENT_DAYS)
    early_rate = early.reindex(feat.index, fill_value=0) / early_days.replace(0, np.nan)
    # +1 smoothing keeps the ratio stable; users with no "early" period get 1 (no trend)
    feat["recent_activity_trend"] = ((recent_rate + 1) / (early_rate + 1)).fillna(1.0)

    feat = feat.fillna(0)
    feat["churn"] = labels
    return feat.reset_index()


def main():
    events = pd.read_parquet(CLEAN_FILE)
    feat = build_features(events)
    feat.to_csv(FEATURES_FILE, index=False)
    print(f"Feature table: {feat.shape[0]} users x {feat.shape[1] - 2} features")
    print(f"Saved -> {FEATURES_FILE}")


if __name__ == "__main__":
    main()
