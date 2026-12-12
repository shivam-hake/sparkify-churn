"""
train.py  (Step 4)
1. Split users into train (80%) and a hold-out test set (20%), stratified by churn.
2. Compare models with repeated stratified K-fold cross-validation on the train set.
3. Tune LightGBM with Optuna (objective: PR-AUC).
4. Calibrate probabilities (sigmoid / Platt scaling).
5. Pick the decision threshold that minimises business cost on out-of-fold predictions.
6. Evaluate ONCE on the untouched hold-out test set.
7. Refit the final model on all users and save it for prediction + the app.
"""
import json
import warnings

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_validate, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import (COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE, CV_FOLDS, CV_REPEATS,
                    FEATURES_FILE, FIG_DIR, MODELS_DIR, OPTUNA_TRIALS, REPORTS_DIR,
                    SEED, TEST_SIZE)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
STAY, CHURN, INK = "#2F5D7C", "#E0A030", "#333333"


# ----------------------------------------------------------------- helpers
def load_xy():
    df = pd.read_csv(FEATURES_FILE)
    X = df.drop(columns=["userId", "churn"])
    y = df["churn"]
    return df, X, y


def cv_splitter():
    return RepeatedStratifiedKFold(n_splits=CV_FOLDS, n_repeats=CV_REPEATS, random_state=SEED)


def business_cost(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return fp * COST_FALSE_POSITIVE + fn * COST_FALSE_NEGATIVE


def lgbm(**params):
    base = dict(objective="binary", class_weight="balanced", random_state=SEED,
                n_jobs=-1, verbose=-1)
    base.update(params)
    return lgb.LGBMClassifier(**base)


# ----------------------------------------------------------------- 1. compare models
def compare_models(X, y):
    models = {
        "Dummy (always 'stay')": DummyClassifier(strategy="prior"),
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, C=0.5)),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=5, class_weight="balanced",
            random_state=SEED, n_jobs=-1),
        "LightGBM (default)": lgbm(n_estimators=200, num_leaves=15),
    }
    rows = []
    for name, model in models.items():
        res = cross_validate(model, X, y, cv=cv_splitter(),
                             scoring=["roc_auc", "average_precision"])
        rows.append({"model": name,
                     "roc_auc_mean": res["test_roc_auc"].mean(),
                     "roc_auc_std": res["test_roc_auc"].std(),
                     "pr_auc_mean": res["test_average_precision"].mean(),
                     "pr_auc_std": res["test_average_precision"].std()})
        print(f"  {name:<24} ROC-AUC {rows[-1]['roc_auc_mean']:.3f} ± {rows[-1]['roc_auc_std']:.3f}"
              f" | PR-AUC {rows[-1]['pr_auc_mean']:.3f} ± {rows[-1]['pr_auc_std']:.3f}")
    return rows


# ----------------------------------------------------------------- 2. tune LightGBM
def tune_lgbm(X, y):
    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 50, 400),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            num_leaves=trial.suggest_int("num_leaves", 4, 16),
            max_depth=trial.suggest_int("max_depth", 2, 5),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 30),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            subsample_freq=1,
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        )
        scores = cross_validate(lgbm(**params), X, y, cv=cv_splitter(),
                                scoring="average_precision")["test_score"]
        return scores.mean()

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=False)
    best = study.best_params
    best["subsample_freq"] = 1
    print(f"  best CV PR-AUC {study.best_value:.3f} with {best}")

    # re-score the best params on ROC-AUC too, for the comparison table
    res = cross_validate(lgbm(**best), X, y, cv=cv_splitter(),
                         scoring=["roc_auc", "average_precision"])
    row = {"model": "LightGBM (Optuna-tuned)",
           "roc_auc_mean": res["test_roc_auc"].mean(), "roc_auc_std": res["test_roc_auc"].std(),
           "pr_auc_mean": res["test_average_precision"].mean(),
           "pr_auc_std": res["test_average_precision"].std()}
    return best, row, study


# ----------------------------------------------------------------- 3. threshold
def choose_threshold(y, proba):
    thresholds = np.round(np.arange(0.02, 0.96, 0.01), 2)
    costs = [business_cost(y, (proba >= t).astype(int)) for t in thresholds]
    best_t = float(thresholds[int(np.argmin(costs))])
    return best_t, thresholds, np.array(costs)


# ----------------------------------------------------------------- plots
def plot_model_comparison(df):
    df = df.sort_values("pr_auc_mean")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(df["model"], df["pr_auc_mean"], xerr=df["pr_auc_std"],
            color=[CHURN if "tuned" in m else STAY for m in df["model"]], alpha=0.9)
    ax.set_xlabel("PR-AUC (mean ± std over 15 CV folds)")
    ax.set_title("Model comparison on the training users")
    ax.set_xlim(0, 1)
    fig.tight_layout(); fig.savefig(FIG_DIR / "06_model_comparison.png"); plt.close(fig)


def plot_cost_curve(thresholds, costs, best_t):
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(thresholds, costs, color=STAY)
    ax.axvline(best_t, color=CHURN, ls="--", label=f"Chosen threshold = {best_t:.2f}")
    ax.axvline(0.5, color="grey", ls=":", label="Default 0.5")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Business cost (out-of-fold)")
    ax.set_title(f"Cost = {COST_FALSE_POSITIVE}×FP + {COST_FALSE_NEGATIVE}×FN")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "07_cost_vs_threshold.png"); plt.close(fig)


def plot_test_curves(y_test, proba, raw_proba):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    fpr, tpr, _ = roc_curve(y_test, proba)
    axes[0].plot(fpr, tpr, color=STAY, lw=2, label=f"AUC = {roc_auc_score(y_test, proba):.2f}")
    axes[0].plot([0, 1], [0, 1], color="grey", ls=":")
    axes[0].set(title="ROC curve (test)", xlabel="False positive rate", ylabel="True positive rate")
    axes[0].legend(frameon=False, loc="lower right")

    prec, rec, _ = precision_recall_curve(y_test, proba)
    axes[1].plot(rec, prec, color=STAY, lw=2,
                 label=f"AP = {average_precision_score(y_test, proba):.2f}")
    axes[1].axhline(y_test.mean(), color="grey", ls=":", label=f"Random = {y_test.mean():.2f}")
    axes[1].set(title="Precision-recall curve (test)", xlabel="Recall", ylabel="Precision")
    axes[1].legend(frameon=False)

    for p, lab, col in [(raw_proba, "Uncalibrated", "grey"), (proba, "Calibrated", CHURN)]:
        frac, mean_pred = calibration_curve(y_test, p, n_bins=4, strategy="quantile")
        axes[2].plot(mean_pred, frac, marker="o", color=col, label=lab)
    axes[2].plot([0, 1], [0, 1], color=INK, ls=":", lw=0.8)
    axes[2].set(title="Calibration (test)", xlabel="Predicted probability",
                ylabel="Actual churn rate")
    axes[2].legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "08_test_curves.png"); plt.close(fig)


def plot_confusion(cm, threshold):
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap="Blues")
    labels = [["True negative", "False positive"], ["False negative", "True positive"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n{labels[i][j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else INK, fontsize=9)
    ax.set_xticks([0, 1], ["Predicted stay", "Predicted churn"])
    ax.set_yticks([0, 1], ["Actually stayed", "Actually churned"])
    ax.set_title(f"Test confusion matrix (t = {threshold:.2f})")
    fig.tight_layout(); fig.savefig(FIG_DIR / "09_confusion_matrix.png"); plt.close(fig)


# ----------------------------------------------------------------- main
def main():
    df, X, y = load_xy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    print(f"Train users: {len(X_train)} ({y_train.sum()} churners) | "
          f"Test users: {len(X_test)} ({y_test.sum()} churners)")

    print("\n[1] Comparing models with repeated stratified 5-fold CV...")
    rows = compare_models(X_train, y_train)

    print(f"\n[2] Tuning LightGBM with Optuna ({OPTUNA_TRIALS} trials)...")
    best_params, tuned_row, _ = tune_lgbm(X_train, y_train)
    rows.append(tuned_row)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    plot_model_comparison(comparison)

    print("\n[3] Calibrating + choosing the cost-optimal threshold...")
    calibrated = CalibratedClassifierCV(lgbm(**best_params), method="sigmoid", cv=5)
    oof = cross_val_predict(calibrated, X_train, y_train,
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                            method="predict_proba")[:, 1]
    threshold, ts, costs = choose_threshold(y_train.values, oof)
    theory_t = COST_FALSE_POSITIVE / (COST_FALSE_POSITIVE + COST_FALSE_NEGATIVE)
    print(f"  chosen threshold {threshold:.2f} (theory for perfectly calibrated "
          f"probabilities: {theory_t:.3f})")
    plot_cost_curve(ts, costs, threshold)

    print("\n[4] Final check on the untouched hold-out test set...")
    calibrated.fit(X_train, y_train)
    raw = lgbm(**best_params).fit(X_train, y_train)
    p_test = calibrated.predict_proba(X_test)[:, 1]
    p_raw = raw.predict_proba(X_test)[:, 1]
    y_hat = (p_test >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_hat, labels=[0, 1])

    # Baseline policies for the business story
    n_test, n_churn = len(y_test), int(y_test.sum())
    cost_model = business_cost(y_test, y_hat)
    cost_nobody = n_churn * COST_FALSE_NEGATIVE                 # never give offers
    cost_everyone = (n_test - n_churn) * COST_FALSE_POSITIVE   # offer to every user
    cost_default = business_cost(y_test, (p_test >= 0.5).astype(int))

    test_metrics = {
        "roc_auc": roc_auc_score(y_test, p_test),
        "pr_auc": average_precision_score(y_test, p_test),
        "brier_calibrated": brier_score_loss(y_test, p_test),
        "brier_uncalibrated": brier_score_loss(y_test, p_raw),
        "precision": precision_score(y_test, y_hat, zero_division=0),
        "recall": recall_score(y_test, y_hat),
        "f1": f1_score(y_test, y_hat),
        "confusion_matrix": cm.tolist(),
        "cost_model_threshold": int(cost_model),
        "cost_default_0_5": int(cost_default),
        "cost_no_offers": int(cost_nobody),
        "cost_offer_everyone": int(cost_everyone),
    }
    for k in ["roc_auc", "pr_auc", "precision", "recall", "f1",
              "brier_uncalibrated", "brier_calibrated"]:
        print(f"  {k:<20} {test_metrics[k]:.3f}")
    print(f"  cost: model={cost_model} | threshold 0.5={cost_default} | "
          f"no offers={cost_nobody} | offer everyone={cost_everyone}")
    plot_test_curves(y_test, p_test, p_raw)
    plot_confusion(cm, threshold)

    print("\n[5] Refitting the final model on ALL users and saving...")
    final_calibrated = CalibratedClassifierCV(lgbm(**best_params), method="sigmoid", cv=5).fit(X, y)
    final_raw = lgbm(**best_params).fit(X, y)   # used by SHAP for explanations
    joblib.dump({"calibrated": final_calibrated, "raw": final_raw,
                 "features": list(X.columns), "threshold": threshold},
                MODELS_DIR / "churn_model.joblib")

    summary = {
        "n_users": int(len(df)), "n_churners": int(y.sum()),
        "n_features": int(X.shape[1]),
        "train_users": int(len(X_train)), "test_users": int(len(X_test)),
        "best_params": best_params, "threshold": threshold,
        "theoretical_threshold": theory_t,
        "cost_fp": COST_FALSE_POSITIVE, "cost_fn": COST_FALSE_NEGATIVE,
        "cv_comparison": comparison.round(4).to_dict(orient="records"),
        "test": {k: (round(v, 4) if isinstance(v, float) else v)
                 for k, v in test_metrics.items()},
    }
    with open(REPORTS_DIR / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  saved model -> {MODELS_DIR / 'churn_model.joblib'}")
    print(f"  saved metrics -> {REPORTS_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
