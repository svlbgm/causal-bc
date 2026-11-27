"""Step 3 (Sub-system 2): estimate the effect of chemotherapy in ER-negative patients."""
import numpy as np
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from data import CONFOUNDERS

HORIZON = 60
TRIM = (0.1, 0.9)
SEED = 42
CONTINUOUS = ["age", "size", "nodes"]


def used(df, cols):
    """Drop columns that are constant in this data (e.g. a cohort with no patients in a bootstrap sample)."""
    return [c for c in cols if df[c].nunique() > 1]


# ---------------------------------------------------------------- propensity score and weights
def propensity(df, cols=CONFOUNDERS):
    """P(chemotherapy | confounders) from logistic regression; spline terms let age, size and nodes act non-linearly."""
    cols = used(df, cols)
    cont = [c for c in CONTINUOUS if c in cols]
    other = [c for c in cols if c not in cont]
    prep = ColumnTransformer([("spline", SplineTransformer(n_knots=4, include_bias=False), cont),
                              ("rest", "passthrough", other)])
    model = make_pipeline(prep, LogisticRegression(C=1e6, max_iter=20000))   # C=1e6: practically no penalty
    model.fit(df[cols], df.chemo)
    return np.clip(model.predict_proba(df[cols])[:, 1], 1e-6, 1 - 1e-6)


def weights(a, ps, scheme):
    """iptw: stabilised inverse probability weights, trim: same but only for 0.1 <= ps <= 0.9,
    overlap: treated get 1 - ps, untreated get ps (most weight to patients who could get either treatment)."""
    if scheme == "overlap":
        return np.where(a == 1, 1 - ps, ps), np.ones(len(a), bool)
    p1 = a.mean()
    w = np.where(a == 1, p1 / ps, (1 - p1) / (1 - ps))
    keep = (ps >= TRIM[0]) & (ps <= TRIM[1]) if scheme == "trim" else np.ones(len(a), bool)
    return w, keep


# ---------------------------------------------------------------- balance checks
def smd(x, a, w):
    """Standardised mean difference: weighted difference of means / pooled SD (|SMD| < 0.1 = balanced)."""
    m1, m0 = np.average(x[a == 1], weights=w[a == 1]), np.average(x[a == 0], weights=w[a == 0])
    sd = np.sqrt((x[a == 1].var(ddof=1) + x[a == 0].var(ddof=1)) / 2)
    return (m1 - m0) / sd


def ess(w):
    """Effective sample size: how many 'equal-weight' patients the weighted group is worth."""
    return w.sum() ** 2 / (w ** 2).sum()


def variance_ratio(x, a, w):
    """Weighted variance treated / untreated. Close to 1 = similar spread (0.5-2 is the usual rule of thumb).
    Needed because overlap weights balance the *means* exactly by construction, so SMD alone proves little."""
    def wvar(v, ww):
        m = np.average(v, weights=ww)
        return np.average((v - m) ** 2, weights=ww)
    return wvar(x[a == 1], w[a == 1]) / wvar(x[a == 0], w[a == 0])


def balance(df, scheme, cols=CONFOUNDERS):
    ps = propensity(df, cols)
    a = df.chemo.values
    w, keep = weights(a, ps, scheme) if scheme != "none" else (np.ones(len(a)), np.ones(len(a), bool))
    d, w, a = df[keep], w[keep], a[keep]
    table = {c: smd(d[c].values, a, w) for c in used(d, cols)}
    vr = {c: variance_ratio(d[c].values, a, w) for c in CONTINUOUS}
    info = {"scheme": scheme, "patients": int(keep.sum()), "max_abs_smd": max(abs(v) for v in table.values()),
            "ess_treated": ess(w[a == 1]), "ess_untreated": ess(w[a == 0])}
    info.update({f"vr_{c}": v for c, v in vr.items()})
    return info, table


def overlap_population(df, cols=CONFOUNDERS):
    """Who the overlap-weighted estimate is about: covariate averages weighted by ps*(1-ps),
    next to the averages of all ER-negative patients."""
    ps = propensity(df, cols)
    h = ps * (1 - ps)
    rows = {"age (mean)": df.age, "tumour size mm (mean)": df["size"], "positive nodes (mean)": df.nodes,
            "node-positive %": 100 * (df.nodes > 0), "grade 3 %": 100 * (df.grade == 3), "HER2-positive %": 100 * df.her2_pos}
    return {name: (v.mean(), np.average(v, weights=h)) for name, v in rows.items()}


# ---------------------------------------------------------------- effect estimates
def km60(t, e, w=None):
    return float(KaplanMeierFitter().fit(t, e, weights=w).predict(HORIZON))


def naive(df, cols=None):
    """Unadjusted Kaplan-Meier difference at 60 months."""
    a = df.chemo == 1
    s1, s0 = km60(df.time[a], df.event[a]), km60(df.time[~a], df.event[~a])
    return s1, s0, s1 - s0


def weighted_km(df, cols=CONFOUNDERS, scheme="overlap"):
    """Main estimator: weighted Kaplan-Meier curves, difference at 60 months."""
    ps = propensity(df, cols)
    w, keep = weights(df.chemo.values, ps, scheme)
    d, w = df[keep], w[keep]
    a = d.chemo.values == 1
    s1, s0 = km60(d.time[a], d.event[a], w[a]), km60(d.time[~a], d.event[~a], w[~a])
    return s1, s0, s1 - s0


def standardisation(df, cols=CONFOUNDERS):
    """Second estimator: a Cox model predicts every patient's 60-month survival with and without chemotherapy;
    the predictions are averaged with overlap weights ps*(1-ps), so the target population matches the main estimate."""
    cols = used(df, cols)
    cox = CoxPHFitter(penalizer=0.001).fit(df[cols + ["chemo", "time", "event"]], "time", "event")
    with_chemo = cox.predict_survival_function(df[cols].assign(chemo=1), times=[HORIZON]).values.ravel()
    without = cox.predict_survival_function(df[cols].assign(chemo=0), times=[HORIZON]).values.ravel()
    ps = propensity(df, cols)
    h = ps * (1 - ps)
    s1, s0 = np.average(with_chemo, weights=h), np.average(without, weights=h)
    return s1, s0, s1 - s0


def bootstrap(df, estimator, n=1000, seed=SEED, **kw):
    """95% CI: resample patients, refit everything (incl. the propensity model), repeat n times."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        sample = df.iloc[rng.integers(0, len(df), len(df))].reset_index(drop=True)
        diffs.append(estimator(sample, **kw)[2])
    return np.percentile(diffs, [2.5, 97.5])


# ---------------------------------------------------------------- checks
def e_value(s1, s0):
    """How strong an unmeasured confounder would need to be to explain the effect away (risk-ratio scale)."""
    rr = (1 - s1) / (1 - s0)                 # five-year mortality risk ratio
    rr = rr if rr >= 1 else 1 / rr
    return rr + np.sqrt(rr * (rr - 1))


def placebo(df, n=200, seed=SEED):
    """Shuffle the chemotherapy labels and re-estimate: the 'effect' of a random label should be about 0."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        fake = df.copy()
        fake["chemo"] = rng.permutation(fake.chemo.values)
        out.append(weighted_km(fake)[2])
    return np.mean(out), np.percentile(out, [2.5, 97.5])
