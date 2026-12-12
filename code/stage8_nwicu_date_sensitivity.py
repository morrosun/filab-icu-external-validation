# -*- coding: utf-8 -*-
"""Stage 8 (R3): conservative sensitivity to NWICU date-only death timing.

Reviewers noted NWICU supplies a death date but no reliable death time, so exact
24 h classification cannot be verified. We take the recorded deathtime as the
base case and bound the uncertainty by placing the death at the earliest (00:00)
and latest (23:59) moment of the recorded date, then exclude any death that would
fall within 24 h of ICU admission and re-evaluate frozen-coefficient performance.

Uses only archived local CSV/JSON (no database required).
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
from rev_common import frozen_predict, performance, fit_or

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


def evaluate(df, label, seed):
    p = frozen_predict(COEF, df, fi_col="fi10", fi10=True)
    perf = performance(df["died"], p, df["_pid"], B=1000, seed=seed)
    local, _ = fit_or(df, "died ~ fi10 + age + male", "fi10", cluster="_pid")
    return dict(label=label, n=int(len(df)), deaths=int(df["died"].sum()),
                auc=perf["auc"], auc_lo=perf["auc_lo"], auc_hi=perf["auc_hi"],
                slope=perf["slope"], slope_lo=perf["slope_lo"], slope_hi=perf["slope_hi"],
                citl=perf["citl"], citl_lo=perf["citl_lo"], citl_hi=perf["citl_hi"],
                oe=perf["oe"], oe_lo=perf["oe_lo"], oe_hi=perf["oe_hi"],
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
scenarios = [("base", "h_base", 48100), ("earliest", "h_earliest", 48200),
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
