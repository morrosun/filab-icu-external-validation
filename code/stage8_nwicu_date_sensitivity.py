# -*- coding: utf-8 -*-
"""Stage 8 (R3): conservative sensitivity to NWICU date-only death timing.

Reviewers noted NWICU supplies a death date but no reliable death time, so exact
24 h classification cannot be verified. We take the recorded deathtime as the
base case and bound the uncertainty by placing the death at the earliest (00:00)
and latest (23:59) moment of the recorded date, then exclude any death that would
fall within 24 h of ICU admission and re-evaluate frozen-coefficient performance.

Requires the patient-level NWICU landmark table (landmark_hosp_nwicu.csv), which
cannot be redistributed under the PhysioNet data use agreement; credentialed users
must regenerate it with stage3_landmark.py from the source database.
Outputs: analysis/stage8/stage8_nwicu_date_sensitivity.json
"""
import os, sys, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
ZY = os.path.dirname(REV)
ANA = os.path.join(ZY, "analysis")
OUT = os.path.join(REV, "analysis", "stage8")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, HERE)
from rev_common import frozen_predict, performance, fit_or, cluster_indices, resample_indices

LM = os.path.join(REV, "analysis", "stage3", "landmark_hosp_nwicu.csv")
S3 = json.load(open(os.path.join(REV, "analysis", "stage3", "stage3_results.json"), encoding="utf-8"))
COEF = {k: float(v) for k, v in S3["original_coefficients"].items()}

d = pd.read_csv(LM)
d["stay_id"] = d["stay_id"].astype(str)
d["intime"] = pd.to_datetime(d["intime"], errors="coerce")
d["deathtime"] = pd.to_datetime(d["deathtime"], errors="coerce")
d["_pid"] = d["subject_id"].astype(str) if "subject_id" in d.columns else d["stay_id"]
d["fi10"] = d["fi_lab"] * 10

# hours from ICU admission to death under each assumption about the time of day
h_base = (d["deathtime"] - d["intime"]).dt.total_seconds() / 3600
d["h_base"] = h_base
d["h_earliest"] = (d["deathtime"].dt.normalize() - d["intime"]).dt.total_seconds() / 3600
d["h_latest"] = (d["deathtime"].dt.normalize() + pd.Timedelta(hours=23, minutes=59)
                 - d["intime"]).dt.total_seconds() / 3600


def oe_bootstrap(y, p, groups, B=1000, seed=0):
    """Patient-level percentile bootstrap for O:E (same method as stage9)."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    _, idx = cluster_indices(groups)
    rng = np.random.default_rng(seed)
    reps = []
    for ii in resample_indices(idx, B, rng):
        e_b = p[ii].sum()
        if e_b > 0:
            reps.append(y[ii].sum() / e_b)
    reps = np.asarray(reps)
    return float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))


def evaluate(df, label, seed):
    p = frozen_predict(COEF, df, fi_col="fi10", fi10=True)
    perf = performance(df["died"], p, df["_pid"], B=1000, seed=seed)
    # O:E interval: patient-level bootstrap (replaces the Poisson interval
    # returned by performance(), so that all R3 O:E intervals use one method)
    poisson_lo, poisson_hi = perf["oe_lo"], perf["oe_hi"]
    # seed 91005 = the seed stage9 uses for landmark_nwicu, so the base-case
    # O:E interval is identical to Table 4 / stage9 (single source)
    oe_lo, oe_hi = oe_bootstrap(df["died"], p, df["_pid"], B=1000, seed=91005)
    local, _ = fit_or(df, "died ~ fi10 + age + male", "fi10", cluster="_pid")
    return dict(label=label, n=int(len(df)), deaths=int(df["died"].sum()),
                auc=perf["auc"], auc_lo=perf["auc_lo"], auc_hi=perf["auc_hi"],
                slope=perf["slope"], slope_lo=perf["slope_lo"], slope_hi=perf["slope_hi"],
                citl=perf["citl"], citl_lo=perf["citl_lo"], citl_hi=perf["citl_hi"],
                oe=perf["oe"], oe_lo=round(oe_lo, 4), oe_hi=round(oe_hi, 4),
                oe_poisson_lo=poisson_lo, oe_poisson_hi=poisson_hi,
                fi_or=local)


RES = {
    "stage": 8,
    "purpose": "Conservative sensitivity to date-only death timing in NWICU (R3 reviewer concern)",
    "variables": {
        "death_date_source": "hosp.admissions.deathtime (date part = dod, NWICU date-only mortality date)",
        "icu_admission_time": "icu.icustays.intime",
        "hospital_discharge": "hosp.admissions.dischtime",
        "landmark_rule": "hospital observation >=24 h after ICU admission and no death <24 h",
        "early_death_rule": "died == 1 and (deathtime - intime) < 24 h",
        "outcome": "in-hospital death after the landmark",
    },
    "assumptions": {
        "base": "recorded deathtime as stored in hosp.admissions.deathtime",
        "earliest": "death placed at 00:00 of the recorded death date (most conservative)",
        "latest": "death placed at 23:59 of the recorded death date",
    },
    "coefficients": {k: round(v, 6) for k, v in COEF.items()},
}

RES["results"] = {}
# base-case seed = stage3 role_A seed for NWICU (43100 + 1) so AUC/slope/CITL CIs
# equal Table 4; O:E bootstrap seed = stage9 seed for landmark_nwicu (set in evaluate)
scenarios = [("base", "h_base", 43101), ("earliest", "h_earliest", 48200),
             ("latest", "h_latest", 48300)]
for label, col, seed in scenarios:
    reclass = (d["died"] == 1) & (d[col] < 24)
    keep = d[~reclass].copy()
    r = evaluate(keep, label, seed)
    r["reclassified_as_early_deaths"] = int(reclass.sum())
    r["excluded_hospitalizations"] = int(len(d) - len(keep))
    RES["results"][label] = r
    print(f"[{label}] n={r['n']} deaths={r['deaths']} reclassified_early={r['reclassified_as_early_deaths']} "
          f"AUC={r['auc']} slope={r['slope']} CITL={r['citl']} O:E={r['oe']}", flush=True)

# boundary deaths: those whose 24 h status could change across the two extremes
b = d[(d["died"] == 1) & (d["h_earliest"] < 24) & (d["h_latest"] >= 24)]
RES["boundary_deaths"] = dict(
    n=int(len(b)),
    h_base_min=float(b["h_base"].min()) if len(b) else None,
    h_base_max=float(b["h_base"].max()) if len(b) else None,
    description="Deaths whose classification as <24 h depends on the assumed time of day",
)
print("[boundary] deaths whose 24 h status is date-time dependent:", len(b), flush=True)

path = os.path.join(OUT, "stage8_nwicu_date_sensitivity.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(RES, f, ensure_ascii=False, indent=2, default=str)
print("WROTE", path, flush=True)
