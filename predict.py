"""Step 2 (Sub-system 1): predict overall survival and explain the predictions."""
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sksurv.metrics import brier_score, concordance_index_censored
from sksurv.util import Surv

HORIZON = 60  # months
SEED = 42


def split(d, seed=SEED):
    """80/20 split, keeping the share of deaths and of chemotherapy similar in both parts."""
    groups = d.event.astype(int).astype(str) + d.chemo.astype(int).astype(str)
    return train_test_split(np.arange(len(d)), test_size=0.2, stratify=groups, random_state=seed)


# ---------------------------------------------------------------- Cox baseline
def fit_cox(X, t, e):
    """Cox needs complete, scaled inputs: fill missing values with the training median, then standardise."""
    imp = SimpleImputer(strategy="median").fit(X)
    Z = pd.DataFrame(imp.transform(X), columns=X.columns)
    mean, sd = Z.mean(), Z.std().replace(0, 1)
    model = CoxPHFitter(penalizer=0.01).fit(((Z - mean) / sd).assign(T=t, E=e), "T", "E")
    prep = lambda X_new: (pd.DataFrame(imp.transform(X_new), columns=X.columns) - mean) / sd
    return model, prep


def cox_predict(model, prep, X):
    Z = prep(X)
    risk = model.predict_partial_hazard(Z).values
    s60 = model.predict_survival_function(Z, times=[HORIZON]).values.ravel()
    return risk, s60


# ---------------------------------------------------------------- XGBoost
def xgb_label(t, e):
    return np.where(e == 1, t, -t)          # XGBoost's survival:cox marks censored patients with a minus sign


def tune_xgb(X, t, e):
    """5-fold cross-validation over a small grid; keeps the setting with the lowest Cox loss."""
    data = xgb.DMatrix(X, label=xgb_label(t, e))
    best = None
    for lr in [0.01, 0.05, 0.1]:
        for depth in [2, 3, 4]:
            params = {"objective": "survival:cox", "eval_metric": "cox-nloglik", "eta": lr, "max_depth": depth,
                      "subsample": 0.8, "colsample_bytree": 0.8, "seed": SEED, "verbosity": 0}
            cv = xgb.cv(params, data, num_boost_round=1000, nfold=5, early_stopping_rounds=50, seed=SEED)
            loss = cv["test-cox-nloglik-mean"].min()
            if best is None or loss < best[0]:
                best = (loss, params, len(cv))
    return best[1], best[2]


def fit_xgb(params, n_trees, X, t, e):
    return xgb.train(params, xgb.DMatrix(X, label=xgb_label(t, e)), num_boost_round=n_trees)


def baseline_hazard(eta, t, e):
    """Breslow estimate: turns XGBoost's risk scores into survival probabilities."""
    order = np.argsort(t)
    t, e, r = t[order], e[order], np.exp(eta[order])
    at_risk = np.cumsum(r[::-1])[::-1]              # sum of risk scores of everyone still at risk
    H = np.cumsum(np.where(e == 1, 1 / at_risk, 0))
    return lambda time: H[np.searchsorted(t, time, side="right") - 1]


def xgb_predict(model, H0, X):
    eta = model.predict(xgb.DMatrix(X), output_margin=True)    # log hazard ratio
    return eta, np.exp(-H0(HORIZON) * np.exp(eta))


# ---------------------------------------------------------------- evaluation
def c_index(risk, t, e):
    return concordance_index_censored(e.astype(bool), t, risk)[0]


def brier60(s60, t_train, e_train, t_test, e_test):
    """Brier score at 60 months. scikit-survival needs test times within the training range,
    so follow-up after the last training time is capped (this does not change the value at 60 months)."""
    tmax = t_train.max() - 1e-3
    e_test = e_test.astype(bool) & (t_test <= tmax)
    t_test = np.minimum(t_test, tmax)
    y_train = Surv.from_arrays(e_train.astype(bool), t_train)
    y_test = Surv.from_arrays(e_test, t_test)
    return brier_score(y_train, y_test, s60.reshape(-1, 1), [HORIZON])[1][0]


def bootstrap_c(risk, t, e, n=1000, seed=SEED):
    """95% CI of the C-index by resampling the test set."""
    rng = np.random.default_rng(seed)
    vals = [c_index(risk[j], t[j], e[j]) for j in (rng.integers(0, len(t), len(t)) for _ in range(n))]
    return np.percentile(vals, [2.5, 97.5])


def calibration(s60, t, e, groups=5):
    """Mean predicted vs. observed (Kaplan-Meier) 60-month survival in five risk groups."""
    q = pd.qcut(s60, groups, labels=False)
    rows = []
    for g in range(groups):
        m = q == g
        km = KaplanMeierFitter().fit(t[m], e[m]).predict(HORIZON)
        rows.append({"group": g + 1, "n": int(m.sum()), "predicted": s60[m].mean(), "observed": km})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- SHAP
def shap_values(model, X):
    return shap.TreeExplainer(model).shap_values(X)


def shap_ranking(values, X):
    return (pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(values).mean(0)})
            .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
