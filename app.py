"""Demo app: prediction vs. causation for chemotherapy in breast cancer.

    streamlit run app.py
"""
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from lifelines import KaplanMeierFitter

import importlib

import causal
import data
import predict

# Streamlit keeps imported files in memory between runs; reload them so changes on GitHub are always used
for module in (data, predict, causal):
    importlib.reload(module)

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Prediction vs causation", page_icon="🧬", layout="wide")

# ---------------------------------------------------------------- look (colours shared with the report and slides)
NAVY, CHEMO, NOCHEMO, GREY = "#1F4E79", "#C4541F", "#1F6FB2", "#B8BEC8"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#E6E9EE", "grid.linewidth": 0.8, "axes.edgecolor": "#8A93A3",
                     "axes.labelcolor": "#1B2433", "xtick.color": "#4A5568", "ytick.color": "#4A5568",
                     "font.size": 10, "legend.frameon": False, "figure.dpi": 110})
st.markdown("""
<style>
footer {visibility: hidden;}
.block-container {padding-top: 4rem; max-width: 1250px;}
h1 {font-size: 1.9rem !important; font-weight: 650 !important;}
h3 {font-size: 1.1rem !important; font-weight: 600 !important; letter-spacing: .01em;}
[data-testid="stMetric"] {background: rgba(120, 135, 160, 0.08); border: 1px solid rgba(120, 135, 160, 0.25);
                          border-left: 4px solid #3B7DC4; border-radius: 6px; padding: 12px 16px;}
[data-testid="stMetricLabel"] p {font-size: .82rem; opacity: .75; text-transform: uppercase; letter-spacing: .04em;}
[data-testid="stMetricValue"] {font-size: 1.7rem; font-variant-numeric: tabular-nums;}
[data-testid="stSidebar"] {background: #16213A;}
[data-testid="stSidebar"] * {color: #DCE3EE !important;}
[data-testid="stSidebar"] [data-testid="stAlert"] {background: #22304F;}
.eyebrow {font-size: .78rem; font-weight: 600; letter-spacing: .14em; text-transform: uppercase; color: #C4541F;
          margin-bottom: -0.6rem;}
.sub {opacity: .75; font-size: 1rem; margin-top: -0.4rem; margin-bottom: 1.2rem;}
.footnote {opacity: .65; font-size: .8rem; border-top: 1px solid rgba(120, 135, 160, 0.3); padding-top: .6rem; margin-top: 2rem;}
</style>""", unsafe_allow_html=True)


def header(eyebrow, title, sub=""):
    st.markdown(f'<p class="eyebrow">{eyebrow}</p>', unsafe_allow_html=True)
    st.title(title, anchor=False)
    if sub:
        st.markdown(f'<p class="sub">{sub}</p>', unsafe_allow_html=True)

# XGBoost settings chosen by cross-validation in run.py (tuning takes too long for an app)
PARAMS = {"objective": "survival:cox", "eta": 0.05, "max_depth": 2, "subsample": 0.8,
          "colsample_bytree": 0.8, "seed": 42, "verbosity": 0}
N_TREES = 85
SCHEMES = {"No weighting (naive)": "none", "IPTW (planned method)": "iptw",
           "IPTW + trimming (planned fallback)": "trim", "Overlap weights (used)": "overlap"}
CI_NAMES = {"none": "Naive Kaplan-Meier", "iptw": "IPTW (pre-specified, fails balance)",
            "trim": "IPTW after trimming (fails balance)", "overlap": "Overlap weights (MAIN)"}


# ---------------------------------------------------------------- cached data and models
@st.cache_data
def patients():
    data.download()
    return data.eligible(data.clean(data.load()))


@st.cache_resource
def model():
    d = patients()
    X = data.features(d)
    tr, _ = predict.split(d)
    t, e = d.time.values[tr], d.event.values[tr].astype(int)
    m = predict.fit_xgb(PARAMS, N_TREES, X.iloc[tr], t, e)
    H0 = predict.baseline_hazard(m.predict(predict.xgb.DMatrix(X.iloc[tr]), output_margin=True), t, e)
    return m, H0, shap.TreeExplainer(m), list(X.columns)


@st.cache_data
def er_negative():
    d = patients()
    return data.causal_table(d[d.er_neg == 1])


@st.cache_data
def saved_cis():
    path = os.path.join("results", "causal.csv")
    return pd.read_csv(path).set_index("analysis") if os.path.exists(path) else None


# ---------------------------------------------------------------- layout
st.sidebar.markdown("### Prediction vs. causation")
st.sidebar.caption("Chemotherapy and 5-year survival in breast cancer · METABRIC")
page = st.sidebar.radio("Page", ["1 · The trap", "2 · Prediction", "3 · Causal effect"])
st.sidebar.markdown("---")
st.sidebar.caption("Data: METABRIC via cBioPortal  \nModels: XGBoost-Cox, SHAP  \n"
                   "Causal: propensity score, overlap weights, weighted Kaplan–Meier")
st.sidebar.markdown('<p style="border:1px solid #3A4A6B; border-radius:6px; padding:8px 12px; font-size:.85rem">'
                    'For education only. Not medical advice.</p>', unsafe_allow_html=True)
st.sidebar.caption("AIN4311 · Bahçeşehir University")

# ================================================================ page 1
if page == "1 · The trap":
    d = patients()
    header("Step 1 · Naive comparison", "The trap: treated patients die more often",
           "Crude five-year death rates in all eligible METABRIC patients, before any adjustment.")
    known = d[(d.time >= 60) | (d.event == 1)]
    died = 100 * ((known.event == 1) & (known.time <= 60)).groupby(known.chemo).mean()
    c1, c2 = st.columns(2)
    c1.metric("Died within 5 years, chemo", f"{died[1]:.1f}%")
    c2.metric("Died within 5 years, no chemo", f"{died[0]:.1f}%")
    st.write("Taken at face value, chemotherapy looks harmful. But look at **who** received it:")
    table = pd.DataFrame({
        "Mean age": d.groupby("chemo").age.mean(),
        "Node-positive %": d.groupby("chemo").nodes.apply(lambda x: 100 * (x.dropna() > 0).mean()),
        "ER-negative %": 100 * d.groupby("chemo").er_neg.mean(),
        "Grade 3 %": d.groupby("chemo").grade.apply(lambda x: 100 * (x.dropna() == 3).mean()),
    }).T.round(1).rename(columns={0.0: "No chemo", 1.0: "Chemo"})[["Chemo", "No chemo"]]
    st.table(table.map(lambda v: f"{v:.1f}"))
    st.warning("Chemotherapy was given to patients with a worse prognosis. They would have died more often "
               "even without chemo. This is **confounding by indication**: the raw comparison is not a fair test.")
    st.markdown(f'<p class="footnote">Data: METABRIC (cBioPortal), {len(d):,} patients with treatment and survival data. '
                'Death percentages use patients whose five-year status is known.</p>', unsafe_allow_html=True)

# ================================================================ page 2
elif page == "2 · Prediction":
    m, H0, explainer, cols = model()
    header("Sub-system 1 · Prediction", "What does the prediction model say?",
           "Choose a patient. The XGBoost survival model predicts her five-year survival, "
           "and SHAP shows which inputs pushed the prediction up or down.")
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Patient profile", anchor=False)
        age = st.slider("Age at diagnosis", 25, 90, 55)
        size = st.slider("Tumour size (mm)", 5, 100, 25)
        nodes = st.slider("Positive lymph nodes", 0, 20, 2)
        grade = st.selectbox("Grade", [1, 2, 3], index=2)
        er_neg = st.radio("ER status", ["Negative", "Positive"], horizontal=True,
                          help="The prediction model is trained on all 1,979 patients (ER+ and ER−), so ER status is an input. "
                               "The causal analysis on page 3 uses ER-negative patients only.") == "Negative"
        pr_pos = st.radio("PR status", ["Positive", "Negative"], horizontal=True) == "Positive"
        her2 = st.radio("HER2 status", ["Negative", "Positive"], horizontal=True) == "Positive"
        hist = st.selectbox("Histology", ["ductal", "lobular", "mixed", "other"])
        mast = st.radio("Surgery", ["Breast-conserving", "Mastectomy"], horizontal=True) == "Mastectomy"
        cohort = st.selectbox("Cohort (hospital)", [1, 2, 3, 4, 5])
        chemo = st.checkbox("Chemotherapy", value=True)
        hormone = st.checkbox("Hormone therapy")
        radio = st.checkbox("Radiotherapy", value=True)

    def row(with_chemo):
        r = {"age": age, "size": size, "nodes": nodes, "grade": grade, "er_neg": er_neg, "pr_pos": pr_pos,
             "her2_pos": her2, "mastectomy": mast, "hist_lobular": hist == "lobular", "hist_mixed": hist == "mixed",
             "hist_other": hist == "other", "chemo": with_chemo, "hormone": hormone, "radio": radio}
        for c in [2, 3, 4, 5]:
            r[f"cohort_{c}"] = cohort == c
        return pd.DataFrame([r])[cols].astype(float)

    X = row(chemo)
    _, s60 = predict.xgb_predict(m, H0, X)
    _, s60_other = predict.xgb_predict(m, H0, row(not chemo))
    with right:
        k1, k2 = st.columns(2)
        k1.metric("Predicted five-year survival", f"{s60[0]:.1%}")
        k2.metric(f"Same patient, chemo {'off' if chemo else 'on'}", f"{s60_other[0]:.1%}")
        st.subheader("SHAP explanation", anchor=False)
        shap.plots.waterfall(explainer(X)[0], max_display=8, show=False)
        st.pyplot(plt.gcf(), clear_figure=True)
        st.caption("How to read the plot: values are on the log-hazard scale. E[f(X)] is the average patient, f(x) is this "
                   "patient. Red bars push the predicted risk up, blue bars push it down; +0.69 would mean twice the hazard.")
        st.warning("The model gives *lower* predicted survival with chemotherapy. This is **not** the effect of "
                   "chemo: the model learned that treated patients were sicker. To ask what chemo *does*, see page 3.")

# ================================================================ page 3
else:
    df = er_negative()
    header("Sub-system 2 · Causal effect", "A fair comparison in ER-negative patients",
           f"{len(df)} ER-negative patients with complete data ({int(df.chemo.sum())} received chemotherapy). "
           "Weighting tries to make the two groups look alike. Pick a method and check whether they become balanced.")
    choice = st.radio("Weighting method", list(SCHEMES), horizontal=True)
    scheme = SCHEMES[choice]

    info, after = causal.balance(df, scheme)
    _, before = causal.balance(df, "none")
    ok = info["max_abs_smd"] < 0.1
    c1, c2, c3 = st.columns(3)
    c1.metric("Max |SMD| (goal < 0.1)", f"{info['max_abs_smd']:.3f}")
    c2.metric("Effective size, chemo group", f"{info['ess_treated']:.0f} of {int(df.chemo.sum())}")
    c3.metric("Effective size, no-chemo group", f"{info['ess_untreated']:.0f} of {int((df.chemo == 0).sum())}")
    v1, v2, v3 = st.columns(3)
    v1.metric("Variance ratio, age (goal ≈ 1)", f"{info['vr_age']:.2f}")
    v2.metric("Variance ratio, tumour size", f"{info['vr_size']:.2f}")
    v3.metric("Variance ratio, nodes", f"{info['vr_nodes']:.2f}")
    (st.success if ok else st.error)(
        "Balanced: the groups are comparable, the comparison is fair." if ok else
        "Not balanced: the groups still differ, so the difference below cannot be trusted.")

    left, right = st.columns(2)
    with left:
        st.subheader("Balance of each confounder", anchor=False)
        names = list(before)
        fig, ax = plt.subplots(figsize=(6, 5))
        y = np.arange(len(names))
        ax.barh(y - 0.2, [abs(before[n]) for n in names], 0.4, label="before weighting", color=GREY)
        ax.barh(y + 0.2, [abs(after.get(n, 0)) for n in names], 0.4, label="after weighting", color=NAVY)
        ax.axvline(0.1, ls="--", c=CHEMO, lw=1.2, label="threshold 0.1")
        ax.set_yticks(y); ax.set_yticklabels(names); ax.grid(axis="y", visible=False)
        ax.set_xlabel("|standardised mean difference|"); ax.legend(loc="lower right"); fig.tight_layout()
        st.pyplot(fig, clear_figure=True)

    with right:
        st.subheader("Survival curves", anchor=False)
        ps = causal.propensity(df)
        a = df.chemo.values
        if scheme == "none":
            w, keep = np.ones(len(df)), np.ones(len(df), bool)
        else:
            w, keep = causal.weights(a, ps, scheme)
        fig, ax = plt.subplots(figsize=(6, 5))
        for g, label, col in [(1, "chemotherapy", CHEMO), (0, "no chemotherapy", NOCHEMO)]:
            m = keep & (a == g)
            KaplanMeierFitter().fit(df.time[m], df.event[m], weights=w[m], label=label).plot_survival_function(
                ax=ax, ci_show=False, color=col, lw=2)
        ax.axvline(60, ls="--", c="#8A93A3", lw=1); ax.text(61, 0.02, "60 months", color="#6B7585", fontsize=9)
        ax.set_ylim(0, 1.02); ax.set_xlabel("Months since diagnosis"); ax.set_ylabel("Survival probability")
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)

    s1, s0, diff = causal.naive(df) if scheme == "none" else causal.weighted_km(df, scheme=scheme)
    cis = saved_cis()
    ci = ""
    if cis is not None and CI_NAMES[scheme] in cis.index:
        r = cis.loc[CI_NAMES[scheme]]
        ci = f" (95% CI {r.ci_low:+.3f} to {r.ci_high:+.3f})"
    st.subheader("Five-year survival: chemo − no chemo", anchor=False)
    r1, r2, r3 = st.columns(3)
    r1.metric("With chemotherapy", f"{s1:.3f}")
    r2.metric("Without chemotherapy", f"{s0:.3f}")
    r3.metric("Difference", f"{diff:+.3f}", help="Survival at 60 months with chemo minus without chemo")
    if ci:
        st.caption(f"95% bootstrap confidence interval of the difference{ci.replace(' (95% CI', ':').rstrip(')')} "
                   "(1,000 resamples, from the saved results).")
    if scheme == "overlap":
        st.info("After a fair comparison the apparent harm disappears. The difference is close to zero and the "
                "confidence interval is wide, so the data cannot show whether chemotherapy helps. "
                "Note: overlap weights describe patients who could realistically have received either treatment.")

    if scheme == "overlap":
        with st.expander("Is SMD ≈ 0 not automatic with overlap weights? Who is this estimate about?"):
            st.write("Yes: with a logistic propensity model, overlap weights balance the **means** exactly by construction. "
                     "That is why the variance ratios above are shown as an extra check; they are close to 1, so the spread "
                     "of age, size and nodes is also similar. The estimate describes the **overlap population**, the patients "
                     "for whom both decisions were realistic. They look very similar to all ER-negative patients:")
            pop = pd.DataFrame(causal.overlap_population(df), index=["All ER-negative", "Overlap population"]).T
            st.table(pop.map(lambda v: f"{v:.1f}"))

    with st.expander("Why does IPTW fail here?"):
        st.write("In ER-negative patients, nodal status almost decided the treatment:")
        st.table(pd.crosstab(pd.Series(np.where(df.nodes > 0, "node-positive", "node-negative"), name="nodes"),
                             df.chemo.map({1: "chemo", 0: "no chemo"}).rename("treatment")))
        st.write("The few untreated node-positive patients get propensity scores near 1 and therefore huge IPTW "
                 "weights (1 / (1 − ps)). A handful of patients then dominate the comparison. Overlap weights "
                 "give those patients little weight instead.")
