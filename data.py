"""Step 1: download the METABRIC clinical data and build the analysis cohorts."""
import json
import os

import numpy as np
import pandas as pd
import requests

API = "https://www.cbioportal.org/api/studies/brca_metabric/clinical-data"
FOLDER = "data"

# adjustment set from the DAG (report, Table 9)
CONFOUNDERS = ["age", "size", "nodes", "grade", "pr_pos", "her2_pos",
               "hist_lobular", "hist_mixed", "hist_other",
               "cohort_2", "cohort_3", "cohort_4", "cohort_5"]
TREATMENTS = ["chemo", "hormone", "radio"]


def download(folder=FOLDER):
    """Save the patient and sample tables once; later runs reuse the saved files."""
    os.makedirs(folder, exist_ok=True)
    for kind in ["PATIENT", "SAMPLE"]:
        path = os.path.join(folder, kind.lower() + ".json")
        if os.path.exists(path):
            continue
        params = {"clinicalDataType": kind, "projection": "SUMMARY", "pageSize": 10_000_000}
        r = requests.get(API, params=params, timeout=300)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)


def load(folder=FOLDER):
    """The API gives one row per (patient, attribute); turn it into one row per patient."""
    tables = []
    for kind in ["patient", "sample"]:
        rows = pd.DataFrame(json.load(open(os.path.join(folder, kind + ".json"))))
        tables.append(rows.pivot_table(index="patientId", columns="clinicalAttributeId",
                                       values="value", aggfunc="first"))
    return tables[0].join(tables[1])


def clean(raw):
    """Recode the variables we need into numbers."""
    d = pd.DataFrame(index=raw.index)
    num = lambda col: pd.to_numeric(raw[col], errors="coerce")
    d["age"] = num("AGE_AT_DIAGNOSIS")
    d["size"] = num("TUMOR_SIZE")
    d["nodes"] = num("LYMPH_NODES_EXAMINED_POSITIVE")
    d["grade"] = num("GRADE")
    d["er_neg"] = raw["ER_STATUS"].map({"Negative": 1, "Positive": 0})
    d["er_ihc_neg"] = raw["ER_IHC"].map({"Negative": 1, "Positve": 0})  # "Positve" is misspelt in the source
    d["pr_pos"] = raw["PR_STATUS"].map({"Positive": 1, "Negative": 0})
    d["her2_pos"] = raw["HER2_STATUS"].map({"Positive": 1, "Negative": 0})

    hist = raw["HISTOLOGICAL_SUBTYPE"].map({"Ductal/NST": "ductal", "Lobular": "lobular", "Mixed": "mixed"})
    hist[raw["HISTOLOGICAL_SUBTYPE"].notna() & hist.isna()] = "other"
    d["histology"] = hist

    d["mastectomy"] = raw["BREAST_SURGERY"].map({"MASTECTOMY": 1, "BREAST CONSERVING": 0})
    d["cohort"] = num("COHORT")
    d["chemo"] = raw["CHEMOTHERAPY"].map({"YES": 1, "NO": 0})
    d["hormone"] = raw["HORMONE_THERAPY"].map({"YES": 1, "NO": 0})
    d["radio"] = raw["RADIO_THERAPY"].map({"YES": 1, "NO": 0})
    d["time"] = num("OS_MONTHS")                                    # months from diagnosis
    d["event"] = raw["OS_STATUS"].map({"1:DECEASED": 1, "0:LIVING": 0})
    return d


def eligible(d):
    """Patients with treatment and survival data; one record with time 0 is removed."""
    keep = d.chemo.notna() & d.time.notna() & d.event.notna() & (d.time > 0)
    return d[keep].copy()


def features(d, treatments=True):
    """Model inputs: numbers stay numbers, categories become 0/1 columns. Missing values stay NaN."""
    X = d[["age", "size", "nodes", "grade", "er_neg", "pr_pos", "her2_pos", "mastectomy"]].copy()
    for h in ["lobular", "mixed", "other"]:
        X["hist_" + h] = (d.histology == h).astype(float).where(d.histology.notna())
    for c in [2, 3, 4, 5]:                                          # cohort 1 is the reference
        X[f"cohort_{c}"] = (d.cohort == c).astype(float)
    if treatments:
        X[TREATMENTS] = d[TREATMENTS]
    return X.astype(float)


def causal_table(d, extra=()):
    """ER-negative complete cases with the confounders, treatment and outcome."""
    X = features(d, treatments=False)
    cols = CONFOUNDERS + list(extra)
    t = X[cols].copy()
    t["chemo"], t["time"], t["event"] = d.chemo, d.time, d.event
    return t.dropna().reset_index(drop=True)
