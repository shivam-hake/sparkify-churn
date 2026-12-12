"""
app.py  -  simple Streamlit dashboard for the churn model.

Run from the project folder:
    streamlit run app/app.py
It opens in your browser at http://localhost:8501
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import FEATURES_FILE, FIG_DIR, MODELS_DIR, REPORTS_DIR  # noqa: E402
from explain import FRIENDLY  # noqa: E402
from predict import load_bundle, score  # noqa: E402

st.set_page_config(page_title="Sparkify churn radar", page_icon="🎧", layout="wide")

if not (MODELS_DIR / "churn_model.joblib").exists():
    st.error("No trained model found. Run `python run_all.py` from the project folder first.")
    st.stop()


@st.cache_resource
def get_bundle():
    return load_bundle()


@st.cache_data
def get_data():
    feats = pd.read_csv(FEATURES_FILE, dtype={"userId": str})
    with open(REPORTS_DIR / "metrics.json") as f:
        metrics = json.load(f)
    return feats, metrics


bundle = get_bundle()
feats, metrics = get_data()
scores, shap_vals = score(feats, bundle)
scores.insert(0, "userId", feats["userId"])
cols = bundle["features"]

st.title("🎧 Sparkify churn radar")
st.caption("Predicts which music-streaming users are likely to cancel, and explains why.")

tab_overview, tab_list, tab_user, tab_whatif = st.tabs(
    ["Overview", "At-risk users", "Explain one user", "What-if simulator"])

# ------------------------------------------------------------------ Overview
with tab_overview:
    t = metrics["test"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Users analysed", metrics["n_users"], f"{metrics['n_churners']} churned")
    c2.metric("Test ROC-AUC", f"{t['roc_auc']:.2f}")
    c3.metric("Test recall (churners caught)", f"{t['recall']:.0%}")
    c4.metric("Decision threshold", f"{metrics['threshold']:.2f}")

    st.subheader("Business cost on the hold-out test users")
    st.write(f"Cost model: a wasted offer costs {metrics['cost_fp']}, "
             f"a missed churner costs {metrics['cost_fn']}. Lower is better.")
    cost_df = pd.DataFrame({
        "Policy": ["Our model (tuned threshold)", "Our model (threshold 0.5)",
                   "Offer to everyone", "No offers at all"],
        "Cost": [t["cost_model_threshold"], t["cost_default_0_5"],
                 t["cost_offer_everyone"], t["cost_no_offers"]],
    }).set_index("Policy")
    st.bar_chart(cost_df)

    st.subheader("Model comparison (cross-validation on training users)")
    comp = pd.DataFrame(metrics["cv_comparison"]).set_index("model")
    st.dataframe(comp.round(3))

    st.subheader("Charts")
    for name in ["01_churn_split.png", "03_behaviour_boxplots.png", "10_shap_beeswarm.png",
                 "07_cost_vs_threshold.png", "08_test_curves.png"]:
        if (FIG_DIR / name).exists():
            st.image(str(FIG_DIR / name))

# ------------------------------------------------------------------ At-risk list
with tab_list:
    st.subheader("Users ranked by churn probability")
    band = st.multiselect("Risk band", ["High", "Medium", "Low"], default=["High", "Medium"])
    view = scores[scores["risk_band"].isin(band)].sort_values("churn_probability", ascending=False)
    st.write(f"{len(view)} users shown | {int(scores['flag_for_offer'].sum())} flagged for a "
             f"retention offer at threshold {bundle['threshold']:.2f}")
    st.dataframe(view.reset_index(drop=True))
    st.download_button("Download as CSV", view.to_csv(index=False), "at_risk_users.csv")
    st.caption("These are in-sample scores for demonstration. Honest accuracy is in the Overview tab.")

# ------------------------------------------------------------------ Explain one user
with tab_user:
    uid = st.selectbox("Pick a user", scores.sort_values("churn_probability", ascending=False)["userId"])
    i = feats.index[feats["userId"] == uid][0]
    r = scores.loc[i]
    a, b, c = st.columns(3)
    a.metric("Churn probability", f"{r['churn_probability']:.0%}")
    b.metric("Risk band", r["risk_band"])
    c.metric("Actually churned?", "Yes" if feats.loc[i, "churn"] == 1 else "No")
    st.write("**Top reasons:**", r["top_reasons"])

    contrib = (pd.Series(shap_vals[i], index=[FRIENDLY.get(c_, c_) for c_ in cols])
               .sort_values(key=abs, ascending=False).head(10))
    st.write("How each feature pushed this user's risk (positive = towards churn):")
    st.bar_chart(contrib)
    with st.expander("See this user's feature values"):
        st.dataframe(feats.loc[[i], cols].T.rename(columns={i: "value"}))

# ------------------------------------------------------------------ What-if
with tab_whatif:
    st.write("Start from a user and change their behaviour to see how the risk responds.")
    uid2 = st.selectbox("Start from user", feats["userId"], key="whatif_user")
    base = feats.loc[feats["userId"] == uid2, cols].iloc[0].copy()
    tweak = ["sessions_per_week", "tenure_days", "thumbs_down_per_100_songs",
             "thumbs_down_share", "ads_per_100_songs", "playlist_adds_per_100_songs",
             "unique_artist_ratio", "songs_per_day"]
    new = base.copy()
    left, right = st.columns(2)
    for k, col in enumerate(tweak):
        lo, hi = float(feats[col].min()), float(feats[col].quantile(0.98))
        hi = max(hi, float(base[col]))
        holder = left if k % 2 == 0 else right
        new[col] = holder.slider(FRIENDLY[col], lo, hi, float(base[col]), key=f"s_{col}")
    p_old = bundle["calibrated"].predict_proba(base.to_frame().T)[:, 1][0]
    p_new = bundle["calibrated"].predict_proba(new.to_frame().T)[:, 1][0]
    st.metric("Churn probability", f"{p_new:.0%}", f"{(p_new - p_old) * 100:+.1f} points vs original")
