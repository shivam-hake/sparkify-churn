# Sparkify churn radar: predicting and explaining customer churn

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ssparkify-churn-radar.streamlit.app/)

**Live dashboard:** https://ssparkify-churn-radar.streamlit.app/

Predicts which users of a music-streaming app ("Sparkify") are likely to cancel their
subscription, explains **why** for every user, and picks the alert threshold that
**minimises business cost** instead of using the default 0.5.

Built with plain Python scripts + a simple Streamlit dashboard. Runs in about 30 seconds
on a normal laptop (tested on 8 GB RAM, no GPU needed).

---

## Quick start (Windows)

**Option A: double-click**
1. Double-click `setup_and_run.bat` (creates a virtual environment, installs packages, runs everything).
2. Double-click `open_dashboard.bat` (opens the dashboard in your browser).

**Option B: terminal (VS Code or Command Prompt), from this folder**
```bash
python -m venv churn-env
churn-env\Scripts\activate
pip install -r requirements.txt
python run_all.py
streamlit run app/app.py
```
Use Python 3.10, 3.11 or 3.12. On Mac/Linux use `source churn-env/bin/activate`.

You can also run steps one by one from the `src` folder, e.g. `python train.py`,
or score a single user with `python predict.py --user 100010`.

---

## Results (hold-out test set: 45 users, 10 churners)

| Metric | Value |
|---|---|
| ROC-AUC | 0.90 |
| PR-AUC (average precision) | 0.74 (random = 0.22) |
| Recall at chosen threshold | 100% (10 of 10 churners caught) |
| Precision at chosen threshold | 45% |
| Brier score | 0.151 uncalibrated → 0.114 calibrated |

**Business impact** (cost = 1 per wasted offer, 10 per missed churner):

| Policy | Cost |
|---|---|
| No retention offers | 100 |
| Offer to everyone | 35 |
| Model with default threshold 0.5 | 44 |
| **Model with cost-optimal threshold 0.18** | **12** |

The tuned threshold cut cost by about 73% compared with the default 0.5 and by about 66%
compared with giving everyone an offer.

**Cross-validation on the 180 training users** (5-fold × 3 repeats, PR-AUC mean ± std):
Dummy 0.23 · Logistic Regression 0.62 ± 0.13 · Random Forest 0.63 ± 0.16 ·
LightGBM default 0.59 ± 0.12 · **LightGBM tuned 0.69 ± 0.16**

**Top churn drivers (SHAP):** many sessions per week packed into a short life,
recent sign-up (low tenure), many thumbs-down ratings, high artist variety (not settling
on favourites), few playlist adds, more ads.

> Honest caveat: with only 10 churners in the test set, one user more or less changes
> recall by 10 points. Treat the test numbers as a rough check, and the repeated-CV
> numbers (with their standard deviations) as the more reliable estimate.

---

## Project structure

```
sparkify-churn/
├── data/
│   ├── raw/mini_sparkify_event_data.zip   # dataset (auto-unzipped on first run)
│   └── processed/                          # created by the pipeline
├── src/
│   ├── config.py      # paths, seed, CV settings, business costs
│   ├── data_prep.py   # step 1: load, clean, create churn label
│   ├── features.py    # step 2: 278k events -> 1 row per user (25 features)
│   ├── eda.py         # step 3: charts
│   ├── train.py       # step 4: compare models, Optuna, calibration, threshold, test
│   ├── explain.py     # step 5: SHAP global + per-user explanations
│   └── predict.py     # step 6: risk score + top 3 reasons per user
├── app/app.py         # Streamlit dashboard
├── models/            # saved model (created by the pipeline)
├── reports/           # metrics.json, CSVs and figures/ (created by the pipeline)
├── run_all.py         # runs steps 1-6 in order
├── setup_and_run.bat  # Windows: setup + run
├── open_dashboard.bat # Windows: open dashboard
└── requirements.txt
```

---

## How it works

1. **Data:** 286,500 events from 225 users over two months (Oct–Dec 2018).
   Events with an empty `userId` (guests, logged-out) are removed → 278,154 events.
2. **Label:** a user churned if they reached the `Cancellation Confirmation` page
   (52 of 225 users, 23%).
3. **Leakage control:** the `Cancel` and `Cancellation Confirmation` pages are removed
   before any feature is built.
4. **Features (25):** engagement (songs/day, sessions/week, session length, artist variety),
   satisfaction (thumbs up/down rates), friction (ads, errors, help visits),
   social (friends, playlists), subscription (paid now, plan changes, downgrade visits),
   trend (last 14 days vs earlier), profile (tenure, gender, OS).
   Counts are turned into **rates** so users with different history lengths are comparable.
5. **Validation:** 80/20 stratified split. All model choices use repeated stratified
   5-fold CV on the 80%. The 20% test set is used **once**, at the end.
6. **Models:** Dummy → Logistic Regression → Random Forest → LightGBM → LightGBM tuned with
   Optuna (40 trials, objective PR-AUC). `class_weight="balanced"` handles the 23/77 imbalance.
7. **Calibration:** balanced class weights inflate probabilities, so Platt (sigmoid)
   scaling maps scores back to real-world probabilities.
8. **Threshold:** chosen on out-of-fold predictions to minimise `1×FP + 10×FN`.
9. **Explainability:** SHAP TreeExplainer gives global drivers and a per-user breakdown.
10. **Serving:** `predict.py` writes a ranked CSV with probabilities and plain-language reasons;
    the Streamlit app shows metrics, the at-risk list, per-user explanations and a what-if simulator.

---

## Limitations and next steps

- **Small data:** 225 users. The medium Sparkify file (~450 users) would give steadier estimates.
- **Observation window:** churners' history ends when they cancel, so their windows are
  shorter. Rate features partly reflect this. A stricter design would build features from
  a fixed window (e.g. days 1–30 of each user) and predict churn in the following 30 days.
- **Selection bias:** the tuned model's CV score is the best of 40 trials, so it is slightly
  optimistic. Nested CV would remove this bias.
- **Cost values are assumptions.** Change `COST_FALSE_POSITIVE` / `COST_FALSE_NEGATIVE`
  in `src/config.py` and rerun to see how the threshold moves.

## Dataset

Sparkify mini event log (Udacity Data Scientist capstone), a simulated but realistic
music-streaming event log. Shipped here zipped (~10 MB) for convenience.
