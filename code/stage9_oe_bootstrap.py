# -*- coding: utf-8 -*-
"""Stage 9 (R3 reviewer 2, comment 3): patient-level bootstrap intervals for O:E.

The frozen MIMIC-IV parsimonious model (died ~ fi10 + age + male) is applied
without re-estimation to NWICU and eICU (and to MIMIC-IV, apparent) in the
first-day cohorts and in the 24 h landmark cohorts. For each cohort the O:E
ratio (observed deaths / sum of predicted risks) is recomputed in 1,000
patient-level bootstrap resamples; the 95% CI is the 2.5th-97.5th percentile
interval. The Poisson approximation is also reported for comparison.

Outputs: analysis/stage9/stage9_oe_bootstrap.json and .csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rev_common import (ANA, OUT, cluster_indices, resample_indices,
                        frozen_predict, apply_nwicu_label_exclusion)

STAGE = os.path.join(OUT, "stage9")
os.makedirs(STAGE, exist_ok=True)

PID_MAP = pd.read_csv(os.path.join(ANA, "db_audit", "fixed_fi14_eicu.csv"),
                      usecols=["stay_id", "subject_id"])
PID_MAP["stay_id"] = PID_MAP["stay_id"].astype(str)


def set_pid(db, a):
    # identical to stage4_optimism_calibration.set_pid
    if db == "eicu":
        a = a.copy()
        a["stay_id"] = a["stay_id"].astype(str)
        a = a.merge(PID_MAP, on="stay_id", how="left", suffixes=("", "_map"))
        if "subject_id_map" in a.columns:
            a["subject_id"] = a["subject_id"].fillna(a.pop("subject_id_map"))
    if "subject_id" in a.columns and a["subject_id"].notna().any():
        a["_pid"] = a["subject_id"].astype(str).values
    else:
        a["_pid"] = np.arange(len(a))
    return a


# frozen coefficients: identical derivation to stage4 Part 2
r = pd.read_csv(os.path.join(ANA, "rev", "rev_mimiciv.csv"))
r["stay_id"] = r["stay_id"].astype(str)
r["fi10"] = r["fi_lab"] * 10
orig = smf.logit("died ~ fi10 + age + male", data=r.dropna(subset=["fi10", "age", "male"])).fit(disp=0)
COEF = {k: float(v) for k, v in orig.params.items()}


def load_cohort(db, landmark):
    if landmark:
        a = pd.read_csv(os.path.join(OUT, "stage3", f"landmark_hosp_{db}.csv"))
    else:
        a = pd.read_csv(os.path.join(ANA, f"analysis_{db}.csv"))
    a["stay_id"] = a["stay_id"].astype(str)
    a = a.dropna(subset=["fi_lab", "age", "male", "died"]).copy()
    if not landmark:
        a = apply_nwicu_label_exclusion(a, db)
    a["fi10"] = a["fi_lab"] * 10
    a = set_pid(db, a)
    return a


def oe_stats(y, p, groups, B=1000, seed=0):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    O, E = y.sum(), p.sum()
    oe = O / E
    # Poisson approximation (as previously reported)
    pois_lo = float(np.exp(np.log(oe) - 1.96 / np.sqrt(O)))
    pois_hi = float(np.exp(np.log(oe) + 1.96 / np.sqrt(O)))
    _, idx = cluster_indices(groups)
    rng = np.random.default_rng(seed)
    reps = []
    for ii in resample_indices(idx, B, rng):
        o_b, e_b = y[ii].sum(), p[ii].sum()
        if e_b > 0:
            reps.append(o_b / e_b)
    reps = np.asarray(reps)
    return dict(n=int(len(y)), deaths=int(O), expected=round(float(E), 2),
                oe=round(float(oe), 4),
                oe_boot_lo=round(float(np.percentile(reps, 2.5)), 4),
                oe_boot_hi=round(float(np.percentile(reps, 97.5)), 4),
                oe_poisson_lo=round(pois_lo, 4), oe_poisson_hi=round(pois_hi, 4),
                replicates=int(len(reps)))


RES = {"stage": 9, "bootstrap_unit": "patient (subject_id / uniquepid)",
       "replicates": 1000, "coefficients": COEF, "cohorts": {}}
rows = []
seed = 91000
for landmark in (False, True):
    for db in ["mimiciv", "nwicu", "eicu"]:
        a = load_cohort(db, landmark)
        p = frozen_predict(COEF, a, fi_col="fi10", fi10=True)
        seed += 1
        key = ("landmark_" if landmark else "") + db
        st = oe_stats(a["died"], p, a["_pid"].values, B=1000, seed=seed)
        RES["cohorts"][key] = st
        rows.append(dict(cohort=key, **st))
        print(key, st, flush=True)

pd.DataFrame(rows).to_csv(os.path.join(STAGE, "stage9_oe_bootstrap.csv"), index=False)
with open(os.path.join(STAGE, "stage9_oe_bootstrap.json"), "w", encoding="utf-8") as f:
    json.dump(RES, f, indent=2, ensure_ascii=False)
print("WROTE", os.path.join(STAGE, "stage9_oe_bootstrap.json"))
