"""Runs the whole project and writes all tables and figures to results/.

    python run.py
"""
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lifelines import KaplanMeierFitter

import causal
import data
import predict

warnings.filterwarnings("ignore")   # lifelines warns about weights in every bootstrap run
OUT = "results"
os.makedirs(OUT, exist_ok=True)
start = time.time()
lines = []


def say(text=""):
    print(text, flush=True)
    lines.append(str(text))


# ================================================================ 1. data
data.download()
raw = data.load()
d = data.eligible(data.clean(raw))
say(f"Patients in the snapshot: {len(raw)}; eligible (treatment + survival data): {len(d)}")
say(f"Chemotherapy: {int(d.chemo.sum())} treated, {int((d.chemo == 0).sum())} untreated")

known = d[(d.time >= 60) | (d.event == 1)]                 # five-year status is known
died5 = (known.event == 1) & (known.time <= 60)
desc = pd.DataFrame({
    "mean age": d.groupby("chemo").age.mean(),
    "node-positive %": d.groupby("chemo").nodes.apply(lambda x: 100 * (x.dropna() > 0).mean()),
    "ER-negative %": 100 * d.groupby("chemo").er_neg.mean(),
    "grade 3 %": d.groupby("chemo").grade.apply(lambda x: 100 * (x.dropna() == 3).mean()),
    "died within 5 years %": 100 * died5.groupby(known.chemo).mean(),
}).T.rename(columns={0.0: "no chemo", 1.0: "chemo"})
desc.columns.name = None
desc.round(1).to_csv(f"{OUT}/descriptives.csv")
say("\nCrude comparison (Table 18):\n" + desc.round(1).to_string())

# ================================================================ 2. prediction (Sub-system 1)
say("\n--- Sub-system 1: prediction ---")
X = data.features(d)
t, e = d.time.values, d.event.values.astype(int)
tr, te = predict.split(d)
say(f"Train {len(tr)}, test {len(te)}")

cox, prep = predict.fit_cox(X.iloc[tr], t[tr], e[tr])
cox_risk, cox_s60 = predict.cox_predict(cox, prep, X.iloc[te])

params, n_trees = predict.tune_xgb(X.iloc[tr], t[tr], e[tr])
model = predict.fit_xgb(params, n_trees, X.iloc[tr], t[tr], e[tr])
eta_train = model.predict(predict.xgb.DMatrix(X.iloc[tr]), output_margin=True)
H0 = predict.baseline_hazard(eta_train, t[tr], e[tr])
xgb_risk, xgb_s60 = predict.xgb_predict(model, H0, X.iloc[te])
say(f"XGBoost chosen by CV: learning rate {params['eta']}, depth {params['max_depth']}, {n_trees} trees")

# ablation: same XGBoost settings without the treatment columns
X_nt = data.features(d, treatments=False)
model_nt = predict.fit_xgb(params, n_trees, X_nt.iloc[tr], t[tr], e[tr])
H0_nt = predict.baseline_hazard(model_nt.predict(predict.xgb.DMatrix(X_nt.iloc[tr]), output_margin=True), t[tr], e[tr])
nt_risk, nt_s60 = predict.xgb_predict(model_nt, H0_nt, X_nt.iloc[te])

km_ref = np.full(len(te), KaplanMeierFitter().fit(t[tr], e[tr]).predict(60))   # model that knows nothing
rows = []
for name, risk, s60 in [("Cox PH", cox_risk, cox_s60), ("XGBoost", xgb_risk, xgb_s60),
                        ("XGBoost without treatments", nt_risk, nt_s60), ("Kaplan-Meier (no covariates)", None, km_ref)]:
    row = {"model": name, "brier_60": predict.brier60(s60, t[tr], e[tr], t[te], e[te])}
    if risk is not None:
        row["c_index"] = predict.c_index(risk, t[te], e[te])
        row["c_low"], row["c_high"] = predict.bootstrap_c(risk, t[te], e[te])
    rows.append(row)
pred = pd.DataFrame(rows)
pred.round(3).to_csv(f"{OUT}/prediction.csv", index=False)
say("\nPrediction on the test set (Table 19):\n" + pred.round(3).to_string(index=False))

cal = predict.calibration(xgb_s60, t[te], e[te])
cal.round(3).to_csv(f"{OUT}/calibration.csv", index=False)
say("\nCalibration of XGBoost at 60 months:\n" + cal.round(3).to_string(index=False))

sv = predict.shap_values(model, X.iloc[te])
rank = predict.shap_ranking(sv, X.iloc[te])
rank.round(4).to_csv(f"{OUT}/shap_ranking.csv", index=False)
chemo_col = list(X.columns).index("chemo")
treated = X.iloc[te].chemo.values == 1
shap_chemo = sv[treated, chemo_col].mean()
say("\nSHAP top 5: " + ", ".join(rank.feature.head(5)))
say(f"Mean SHAP of chemotherapy in treated test patients: {shap_chemo:+.3f} (+ = higher predicted risk)")
say("SHAP top 5 without treatments: " + ", ".join(predict.shap_ranking(predict.shap_values(model_nt, X_nt.iloc[te]), X_nt.iloc[te]).feature.head(5)))

shap.summary_plot(sv, X.iloc[te], show=False, max_display=10)
plt.tight_layout(); plt.savefig(f"{OUT}/shap_summary.png", dpi=150); plt.close()
explanation = shap.TreeExplainer(model)(X.iloc[te])
for label, idx in [("high_risk", int(np.argmax(xgb_risk))), ("low_risk", int(np.argmin(xgb_risk)))]:
    shap.plots.waterfall(explanation[idx], max_display=8, show=False)
    plt.title(f"Example {label.replace('_', '-')} patient: predicted 5-year survival {xgb_s60[idx]:.2f}")
    plt.tight_layout(); plt.savefig(f"{OUT}/shap_patient_{label}.png", dpi=150); plt.close()

# ================================================================ 3. causal effect (Sub-system 2)
say("\n--- Sub-system 2: causal effect in ER-negative patients ---")
er = d[d.er_neg == 1]
df = data.causal_table(er)
say(f"ER-negative: {len(er)}; complete cases: {len(df)} ({int(df.chemo.sum())} treated)")
node_table = pd.crosstab(pd.Series(np.where(df.nodes > 0, "node-positive", "node-negative"), name="nodes"),
                         df.chemo.map({1: "chemo", 0: "no chemo"}).rename("treatment"))
say("Treatment by nodal status:\n" + node_table.to_string())

checks = [causal.balance(df, s)[0] for s in ["none", "iptw", "trim", "overlap"]]
bal = pd.DataFrame(checks)
bal.round(3).to_csv(f"{OUT}/balance.csv", index=False)
say("\nBalance of the weighting schemes (Table 20; vr_ = variance ratio, goal close to 1):\n" + bal.round(3).to_string(index=False))
pop = pd.DataFrame(causal.overlap_population(df), index=["all ER-negative", "overlap population"]).T
pop.round(1).to_csv(f"{OUT}/overlap_population.csv")
say("\nWho the main estimate is about:\n" + pop.round(1).to_string())

ps = causal.propensity(df)
plt.figure(figsize=(6, 4))
plt.hist(ps[df.chemo == 1], bins=25, alpha=.6, label="chemotherapy")
plt.hist(ps[df.chemo == 0], bins=25, alpha=.6, label="no chemotherapy")
plt.xlabel("Propensity score"); plt.ylabel("Patients"); plt.legend(); plt.tight_layout()
plt.savefig(f"{OUT}/propensity.png", dpi=150); plt.close()

w, _ = causal.weights(df.chemo.values, ps, "overlap")
plt.figure(figsize=(6, 4))
for a, label in [(1, "chemotherapy"), (0, "no chemotherapy")]:
    m = df.chemo.values == a
    KaplanMeierFitter().fit(df.time[m], df.event[m], weights=w[m], label=label).plot_survival_function(ci_show=False)
plt.axvline(60, ls="--", c="grey"); plt.xlabel("Months since diagnosis"); plt.ylabel("Overlap-weighted survival")
plt.tight_layout(); plt.savefig(f"{OUT}/weighted_km.png", dpi=150); plt.close()

ihc = data.causal_table(d[d.er_ihc_neg == 1])
surg = data.causal_table(er, extra=["mastectomy"])
analyses = [
    ("Naive Kaplan-Meier", causal.naive, df, {}),
    ("IPTW (pre-specified, fails balance)", causal.weighted_km, df, {"scheme": "iptw"}),
    ("IPTW after trimming (fails balance)", causal.weighted_km, df, {"scheme": "trim"}),
    ("Overlap weights (MAIN)", causal.weighted_km, df, {"scheme": "overlap"}),
    ("Cox standardisation", causal.standardisation, df, {}),
    ("ER defined by IHC", causal.weighted_km, ihc, {}),
    ("Adding surgery type", causal.weighted_km, surg, {"cols": data.CONFOUNDERS + ["mastectomy"]}),
]
rows = []
for name, fn, table, kw in analyses:
    s1, s0, diff = fn(table, **kw)
    low, high = causal.bootstrap(table, fn, **kw)
    n = causal.balance(table, "trim")[0]["patients"] if kw.get("scheme") == "trim" else len(table)
    rows.append({"analysis": name, "n": n, "S1_60": s1, "S0_60": s0, "difference": diff,
                 "ci_low": low, "ci_high": high, "e_value": causal.e_value(s1, s0)})
    say(f"{name}: {s1:.3f} vs {s0:.3f}, difference {diff:+.3f} (95% CI {low:+.3f} to {high:+.3f})")
res = pd.DataFrame(rows)
res.round(3).to_csv(f"{OUT}/causal.csv", index=False)

mean_p, (lo_p, hi_p) = causal.placebo(df)
say(f"\nPlacebo (shuffled chemotherapy, 200 runs): mean {mean_p:+.3f} (95% range {lo_p:+.3f} to {hi_p:+.3f})")

# ================================================================ 4. integration: one table, three answers
main = res.loc[res.analysis == "Overlap weights (MAIN)"].iloc[0]
naive_row = res.loc[res.analysis == "Naive Kaplan-Meier"].iloc[0]
compare = pd.DataFrame([
    {"question": "Naive: do treated patients survive less?", "answer": f"{naive_row.difference:+.3f} in 5-year survival",
     "reading": "looks harmful"},
    {"question": "SHAP: does the model link chemo with risk?", "answer": f"{shap_chemo:+.3f} log-hazard in treated patients",
     "reading": "looks harmful"},
    {"question": "Causal: what changes if chemo is given?", "answer": f"{main.difference:+.3f} ({main.ci_low:+.3f} to {main.ci_high:+.3f})",
     "reading": "no clear effect; apparent harm explained by confounding"},
])
compare.to_csv(f"{OUT}/comparison.csv", index=False)
say("\nComparison (naive vs SHAP vs causal):\n" + compare.to_string(index=False))

say(f"\nTotal run time: {(time.time() - start) / 60:.1f} minutes")
open(f"{OUT}/summary.txt", "w").write("\n".join(lines))
