"""Demo app: prediction vs. causation for chemotherapy in breast cancer.

    streamlit run app.py
"""
import importlib
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from lifelines import KaplanMeierFitter

import causal
import data
import predict

# Streamlit keeps imported files in memory between runs; reload them so changes on GitHub are always used
for module in (data, predict, causal):
    importlib.reload(module)

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Prediction vs causation · breast cancer", page_icon="🔬", layout="wide")

# ---------------------------------------------------------------- look: light clinical-lab style
INK, MUTED, LINE = "#2A2230", "#6E6672", "#E4DDD8"
CHEMO, NOCHEMO, BEFORE = "#B23A62", "#237A86", "#B9B1AE"          # rose = chemo, teal = no chemo
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#EEE8E4", "grid.linewidth": 0.8, "axes.edgecolor": "#9A9094",
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "font.size": 10, "legend.frameon": False, "figure.dpi": 110,
                     "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF"})
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500&display=swap');
html, body, [class*="css"], .stMarkdown, p, li, label {font-family: 'Inter', sans-serif;}
footer {visibility: hidden;}
.stApp {background: #FBFAF7;}
.block-container {padding-top: 3.5rem; max-width: 1200px;}
h1, h2, h3 {font-family: 'Fraunces', Georgia, serif !important; color: #2A2230 !important; letter-spacing: -0.01em;}
h1 {font-size: 2.1rem !important; font-weight: 600 !important;}
h3 {font-size: 1.15rem !important; font-weight: 600 !important;}
.tag {font-family: 'JetBrains Mono', monospace; font-size: .74rem; letter-spacing: .12em; text-transform: uppercase;
      color: #B23A62; margin-bottom: -0.5rem;}
.lead {color: #4A4250; font-size: 1.02rem; margin-top: -0.3rem; margin-bottom: 1.1rem; max-width: 860px;}
[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #E4DDD8; border-top: 3px solid #B23A62;
                          border-radius: 8px; padding: 12px 16px;}
[data-testid="stMetricLabel"] p {font-family: 'JetBrains Mono', monospace; font-size: .72rem; color: #6E6672;
                                 text-transform: uppercase; letter-spacing: .06em;}
[data-testid="stMetricValue"] {font-family: 'Fraunces', Georgia, serif; font-size: 1.9rem; color: #2A2230;}
[data-testid="stSidebar"] {background: #F3EEEA; border-right: 1px solid #E4DDD8;}
.note {background: #FFFFFF; border: 1px solid #E4DDD8; border-top: 3px solid #237A86; border-radius: 8px;
       padding: 12px 16px; color: #2A2230; margin: .4rem 0 1rem 0;}
.note.warn {border-top-color: #B23A62;}
.verdict {border-radius: 8px; padding: 12px 16px; font-weight: 600; margin: .6rem 0 1rem 0;}
.verdict.ok {background: #E3F1EF; color: #17575F; border: 1px solid #B9DCD7;}
.verdict.bad {background: #F7E3E9; color: #8A2447; border: 1px solid #ECC2CF;}
.answer {background: #FFFFFF; border: 1px solid #E4DDD8; border-radius: 10px; padding: 18px 20px; height: 100%;}
.answer .num {font-family: 'Fraunces', Georgia, serif; font-size: 2.4rem; font-weight: 600; line-height: 1.1;}
.answer .lbl {font-family: 'JetBrains Mono', monospace; font-size: .72rem; letter-spacing: .08em;
              text-transform: uppercase; color: #6E6672;}
.key {background: #F7E3E9; border: 1px solid #ECC2CF; border-radius: 8px; padding: 12px 18px; color: #2A2230; font-size: 1.05rem; margin: .2rem 0 1.2rem 0;}
.key b {color: #8A2447;}
.flow {font-family: 'JetBrains Mono', monospace; font-size: .8rem; color: #6E6672; letter-spacing: .04em; margin-bottom: 1rem;}
.foot {color: #6E6672; font-size: .8rem; border-top: 1px solid #E4DDD8; padding-top: .6rem; margin-top: 2rem;}
</style>""", unsafe_allow_html=True)


def header(tag, title, lead=""):
    st.markdown(f'<p class="tag">{tag}</p>', unsafe_allow_html=True)
    st.title(title, anchor=False)
    if lead:
        st.markdown(f'<p class="lead">{lead}</p>', unsafe_allow_html=True)


def key(text):
    st.markdown(f'<div class="key"><b>Key point · </b>{text}</div>', unsafe_allow_html=True)


def note(text, warn=False):
    st.markdown(f'<div class="note{" warn" if warn else ""}">{text}</div>', unsafe_allow_html=True)


# XGBoost settings chosen by cross-validation in run.py (tuning takes too long for an app)
PARAMS = {"objective": "survival:cox", "eta": 0.05, "max_depth": 2, "subsample": 0.8,
          "colsample_bytree": 0.8, "seed": 42, "verbosity": 0}
N_TREES = 85
SCHEMES = {"No adjustment": "none", "Standard weights (IPTW)": "iptw",
           "IPTW + trimming": "trim", "Overlap weights ✓": "overlap"}
CI_NAMES = {"none": "Naive Kaplan-Meier", "iptw": "IPTW (pre-specified, fails balance)",
            "trim": "IPTW after trimming (fails balance)", "overlap": "Overlap weights (MAIN)"}
NICE = {"age": "Age", "size": "Tumour size", "nodes": "Positive lymph nodes", "grade": "Grade",
        "pr_pos": "PR-positive", "her2_pos": "HER2-positive", "hist_lobular": "Lobular histology",
        "hist_mixed": "Mixed histology", "hist_other": "Other histology", "cohort_2": "Hospital cohort 2",
        "cohort_3": "Hospital cohort 3", "cohort_4": "Hospital cohort 4", "cohort_5": "Hospital cohort 5"}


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
def saved(name):
    path = os.path.join("results", name)
    return pd.read_csv(path) if os.path.exists(path) else None


# ---------------------------------------------------------------- sidebar
st.sidebar.markdown("### Prediction vs. causation")
st.sidebar.caption("Does chemotherapy change 5-year survival in ER-negative breast cancer?")
page = st.sidebar.radio("Walk through the study", ["1 · The question", "2 · What the AI predicts",
                                                   "3 · A fair comparison", "4 · Three answers"])
st.sidebar.markdown("---")
st.sidebar.markdown("**The idea:** an AI model says chemo is harmful. A fair, checked comparison shows that harm "
                    "was an illusion caused by who got treated.")
st.sidebar.caption("**Data** METABRIC via cBioPortal  \n**Prediction** Cox, XGBoost, SHAP  \n"
                   "**Causal** propensity score, overlap weights, weighted Kaplan–Meier")
st.sidebar.caption("For education only. Not medical advice.  \nAIN4311 · Bahçeşehir University")

# ================================================================ page 1
if page == "1 · The question":
    d = patients()
    header("Step 1 · The question", "Do patients who get chemotherapy survive less?",
           "A first look at all eligible METABRIC patients, with no adjustment.")
    st.markdown('<p class="flow">1 THE QUESTION → 2 WHAT THE AI SAYS → 3 A FAIR COMPARISON → 4 THE ANSWER</p>',
                unsafe_allow_html=True)
    key("Chemo patients died twice as often, but they were also much sicker. A raw comparison cannot tell "
        "what chemo itself does.")
    known = d[(d.time >= 60) | (d.event == 1)]
    died = 100 * ((known.event == 1) & (known.time <= 60)).groupby(known.chemo).mean()
    c1, c2 = st.columns(2)
    c1.metric("Died within 5 years · with chemo", f"{died[1]:.1f}%")
    c2.metric("Died within 5 years · without chemo", f"{died[0]:.1f}%")
    st.subheader("But who received chemotherapy?", anchor=False)
    table = pd.DataFrame({
        "Mean age (years)": d.groupby("chemo").age.mean(),
        "Cancer in lymph nodes (%)": d.groupby("chemo").nodes.apply(lambda x: 100 * (x.dropna() > 0).mean()),
        "ER-negative (%)": 100 * d.groupby("chemo").er_neg.mean(),
        "Grade 3, most aggressive (%)": d.groupby("chemo").grade.apply(lambda x: 100 * (x.dropna() == 3).mean()),
    }).T.round(1).rename(columns={0.0: "No chemo", 1.0: "Chemo"})[["Chemo", "No chemo"]]
    st.table(table.map(lambda v: f"{v:.1f}"))
    note("Doctors gave chemotherapy to the <b>sickest</b> patients, who would have died more often anyway. "
         "This is <b>confounding</b>: disease severity drives both the treatment and death, so the raw comparison "
         "is not a fair test. Like umbrellas and getting wet: rain causes both.", warn=True)
    st.markdown(f'<p class="foot">METABRIC (cBioPortal), {len(d):,} patients with treatment and survival data. '
                'Death percentages use patients whose five-year status is known.</p>', unsafe_allow_html=True)

# ================================================================ page 2
elif page == "2 · What the AI predicts":
    m, H0, explainer, cols = model()
    header("Step 2 · Sub-system 1 · Prediction", "What does the AI model predict?",
           "An XGBoost survival model (test C-index 0.68, where 0.5 is random) predicts this patient's chance of "
           "surviving five years. SHAP shows which details pushed her predicted risk up or down.")
    key("The model predicts survival well, but it links chemo with <b>higher</b> risk. It learned "
        "<i>who</i> got chemo (sicker patients), not what chemo <i>does</i>.")
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.subheader("Patient profile", anchor=False)
        age = st.slider("Age at diagnosis", 25, 90, 55)
        size = st.slider("Tumour size (mm)", 5, 100, 25)
        nodes = st.slider("Positive lymph nodes", 0, 20, 2)
        grade = st.selectbox("Grade", [1, 2, 3], index=2)
        er_neg = st.radio("ER status", ["Negative", "Positive"], horizontal=True,
                          help="The prediction model is trained on all 1,979 patients (ER+ and ER−), so ER status is an input. "
                               "The fair comparison on page 3 uses ER-negative patients only.") == "Negative"
        pr_pos = st.radio("PR status", ["Positive", "Negative"], horizontal=True) == "Positive"
        her2 = st.radio("HER2 status", ["Negative", "Positive"], horizontal=True) == "Positive"
        hist = st.selectbox("Histology", ["ductal", "lobular", "mixed", "other"])
        mast = st.radio("Surgery", ["Breast-conserving", "Mastectomy"], horizontal=True) == "Mastectomy"
        cohort = st.selectbox("Hospital cohort", [1, 2, 3, 4, 5])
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
        k1.metric("Predicted 5-year survival", f"{s60[0]:.1%}")
        k2.metric(f"Same patient, chemo {'off' if chemo else 'on'}", f"{s60_other[0]:.1%}",
                  delta=f"{100 * (s60_other[0] - s60[0]):+.1f} points", delta_color="off")
        st.subheader("Why the model predicts this (SHAP)", anchor=False)
        shap.plots.waterfall(explainer(X)[0], max_display=8, show=False)
        st.pyplot(plt.gcf(), clear_figure=True)
        st.caption("Start at the average patient (bottom, E[f(X)]) and add each bar to reach this patient (top, f(x)). "
                   "Red bars push the predicted risk up, blue bars push it down (log-hazard scale).")
        note("The model gives <b>lower</b> survival with chemotherapy. That is <b>not</b> what chemo does: the model "
             "learned that treated patients were sicker. It answers <i>who is at risk</i>, not <i>what if we treat</i>. "
             "Page 3 asks the causal question.", warn=True)

# ================================================================ page 3
elif page == "3 · A fair comparison":
    df = er_negative()
    header("Step 3 · Sub-system 2 · Causal effect", "A fair comparison in ER-negative patients",
           f"{len(df)} ER-negative patients ({int(df.chemo.sum())} with chemo). Each patient gets a weight so the two "
           "groups look alike. A method is only trusted if the groups really become balanced.")
    key("Weighting only counts if the groups really become alike. Switch the method: the standard one "
        "(IPTW) fails the check, overlap weights pass, and then the chemo and no-chemo survival lines almost overlap.")
    choice = st.radio("Choose a weighting method", list(SCHEMES), horizontal=True,
                      captions=["raw comparison", "textbook method (planned)", "IPTW minus extreme patients",
                                "comparable patients count most"])
    scheme = SCHEMES[choice]

    info, after = causal.balance(df, scheme)
    _, before = causal.balance(df, "none")
    ok = info["max_abs_smd"] < 0.1
    st.markdown(f'<div class="verdict {"ok" if ok else "bad"}">'
                f'{"✓ Balanced: the groups are comparable, so the comparison is fair." if ok else "✗ Not balanced: the groups still differ, so the result below cannot be trusted."}'
                '</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Largest imbalance (SMD, goal < 0.1)", f"{info['max_abs_smd']:.3f}")
    c2.metric("No-chemo group is worth", f"{info['ess_untreated']:.0f} of {int((df.chemo == 0).sum())} patients",
              help="Effective sample size: with extreme weights, a few patients count for the whole group.")
    vrs = [info["vr_age"], info["vr_size"], info["vr_nodes"]]
    c3.metric("Spread ratios (goal ≈ 1)", f"{min(vrs):.2f} – {max(vrs):.2f}",
              help="Variance ratios of age, tumour size and nodes between the groups.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Are the groups alike? (love plot)", anchor=False)
        names = sorted(before, key=lambda n: abs(before[n]))
        fig, ax = plt.subplots(figsize=(6, 5.2))
        y = np.arange(len(names))
        ax.axvspan(0, 0.1, color="#E3F1EF", zorder=0)
        ax.axvline(0.1, ls="--", c=NOCHEMO, lw=1.2)
        for i, n in enumerate(names):
            ax.plot([abs(before[n]), abs(after.get(n, 0))], [i, i], c="#D9D1CD", lw=1.5, zorder=1)
        ax.scatter([abs(before[n]) for n in names], y, s=55, facecolors="white", edgecolors=BEFORE, lw=1.8,
                   label="before weighting", zorder=2)
        ax.scatter([abs(after.get(n, 0)) for n in names], y, s=60, c=CHEMO if not ok else NOCHEMO,
                   label="after weighting", zorder=3)
        ax.set_yticks(y); ax.set_yticklabels([NICE.get(n, n) for n in names]); ax.grid(axis="y", visible=False)
        ax.set_xlim(left=0); ax.set_xlabel("Imbalance between groups (|SMD|) · shaded area = balanced")
        ax.legend(loc="lower right"); fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
        st.caption("Each row is one patient detail. Hollow dots: before weighting. Filled dots: after. "
                   "All filled dots must fall inside the shaded area.")

    with right:
        st.subheader("Survival with and without chemo", anchor=False)
        ps = causal.propensity(df)
        a = df.chemo.values
        if scheme == "none":
            w, keep = np.ones(len(df)), np.ones(len(df), bool)
        else:
            w, keep = causal.weights(a, ps, scheme)
        fig, ax = plt.subplots(figsize=(6, 5.2))
        for g, label, col in [(1, "chemotherapy", CHEMO), (0, "no chemotherapy", NOCHEMO)]:
            mk = keep & (a == g)
            KaplanMeierFitter().fit(df.time[mk], df.event[mk], weights=w[mk], label=label).plot_survival_function(
                ax=ax, ci_show=False, color=col, lw=2.2)
        ax.axvline(60, ls="--", c="#9A9094", lw=1); ax.text(62, 0.03, "5 years", color=MUTED, fontsize=9)
        ax.set_ylim(0, 1.02); ax.set_xlabel("Months since diagnosis"); ax.set_ylabel("Share of patients alive")
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
        st.caption("Weighted Kaplan–Meier curves. When the groups are balanced, the gap between the lines "
                   "is the effect of chemotherapy.")

    s1, s0, diff = causal.naive(df) if scheme == "none" else causal.weighted_km(df, scheme=scheme)
    cis = saved("causal.csv")
    st.subheader("Five-year survival: with chemo − without chemo", anchor=False)
    r1, r2, r3 = st.columns(3)
    r1.metric("Alive at 5 years · with chemo", f"{s1:.3f}")
    r2.metric("Alive at 5 years · without chemo", f"{s0:.3f}")
    r3.metric("Difference", f"{diff:+.3f}")
    if cis is not None and CI_NAMES[scheme] in set(cis.analysis):
        r = cis.set_index("analysis").loc[CI_NAMES[scheme]]
        st.caption(f"95% bootstrap interval of the difference: {r.ci_low:+.3f} to {r.ci_high:+.3f} "
                   "(1,000 resamples, from the saved results of run.py).")
    if scheme == "overlap":
        note("After a fair comparison the apparent harm disappears: the difference is close to zero. "
             "The interval is wide, so these data cannot show whether chemotherapy <i>helps</i>.")
    elif not ok:
        note("This method fails the balance check, so its result is <b>not</b> interpreted.", warn=True)

    with st.expander("Why does the standard method (IPTW) fail here?"):
        st.write("In ER-negative patients, lymph-node status almost decided the treatment:")
        st.table(pd.crosstab(pd.Series(np.where(df.nodes > 0, "cancer in lymph nodes", "no cancer in lymph nodes"),
                                       name="patients"), df.chemo.map({1: "chemo", 0: "no chemo"}).rename("treatment")))
        fig, ax = plt.subplots(figsize=(7, 2.6))
        ax.hist(ps[a == 1], bins=25, alpha=.75, color=CHEMO, label="chemo")
        ax.hist(ps[a == 0], bins=25, alpha=.75, color=NOCHEMO, label="no chemo")
        ax.set_xlabel("Chance of getting chemo (propensity score)"); ax.set_ylabel("Patients"); ax.legend()
        fig.tight_layout(); st.pyplot(fig, clear_figure=True)
        st.write("The few untreated patients with a score near 1 get huge IPTW weights (1 / (1 − score)), so a "
                 "handful of patients decide the result. Overlap weights (chemo: 1 − score, no chemo: score) give "
                 "them little weight instead.")
    if scheme == "overlap":
        with st.expander("Isn't the balance automatic with overlap weights? Who is this result about?"):
            st.write("Yes, for the averages: with a logistic propensity model, overlap weights balance the means "
                     "exactly. That is why the spread ratios are checked as well. The result describes the "
                     "**overlap population**, patients for whom both decisions were realistic. They look very "
                     "similar to all ER-negative patients:")
            pop = pd.DataFrame(causal.overlap_population(df), index=["All ER-negative", "Overlap population"]).T
            st.table(pop.map(lambda v: f"{v:.1f}"))

# ================================================================ page 4
else:
    header("Step 4 · Integration", "Three answers to the same question",
           "What does chemotherapy do to five-year survival? Numbers from the final run of the analysis (run.py).")
    cis, comp = saved("causal.csv"), saved("comparison.csv")
    naive_txt, main_txt, ci_txt, shap_txt = "−0.135", "−0.007", "95% CI −0.145 to 0.122", "+0.110"
    if cis is not None:
        c = cis.set_index("analysis")
        naive_txt = f"{c.loc['Naive Kaplan-Meier', 'difference']:+.3f}".replace("-", "−")
        mr = c.loc["Overlap weights (MAIN)"]
        main_txt = f"{mr.difference:+.3f}".replace("-", "−")
        ci_txt = f"95% CI {mr.ci_low:+.3f} to {mr.ci_high:+.3f}".replace("-", "−")
    if comp is not None:
        shap_txt = comp.answer.iloc[1].split(" ")[0].replace("-", "−")
    cards = [("Simple comparison", naive_txt, "difference in 5-year survival", "Looks harmful", CHEMO),
             ("AI model + SHAP", shap_txt, "chemo's push on predicted risk", "Looks harmful", CHEMO),
             ("Fair comparison", main_txt, ci_txt, "No clear effect", NOCHEMO)]
    cols3 = st.columns(3)
    for col, (lbl, num, sub, verdict, colour) in zip(cols3, cards):
        col.markdown(f'<div class="answer"><p class="lbl">{lbl}</p><p class="num" style="color:{colour}">{num}</p>'
                     f'<p style="color:#6E6672">{sub}</p><p style="font-weight:600">{verdict}</p></div>',
                     unsafe_allow_html=True)
    st.write("")
    key("Same data, same question, three answers. Only the fair comparison, checked for balance, answers "
        "<i>what does chemo do?</i>")
    note("<b>The apparent harm was confounding.</b> A prediction model can be accurate and still give the wrong "
         "answer to a <i>what if</i> question. Prediction tells us <b>who is at risk</b>; only a checked, fair "
         "comparison tells us <b>what a treatment changes</b>.")
    st.markdown('<p class="foot">Robustness: a second estimator (Cox standardisation) gave −0.013, a placebo test '
                'with shuffled chemo labels gave −0.003. Limitations: observational data from 1977–2005, '
                'no chemotherapy start dates, 428 patients.</p>', unsafe_allow_html=True)
