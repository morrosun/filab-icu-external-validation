# -*- coding: utf-8 -*-
"""R3: update ONLY the calibration-interval labels in Figure 3.

Reproduces the original Figure 3 exactly (same layout, colours, 10-point
calibration curves, n/deaths annotations) from analysis/db_audit/fig23_numbers.json,
then replaces the model-based slope intervals in the B-D legends with the
patient-level bootstrap intervals used in the revised Table 3.

The upstream figure library is untouched; only the revision-local copy used by
build_manuscript_revision.py is rewritten.
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
ZY = os.path.dirname(REV)
ANA = os.path.join(REV, "analysis")
SRC_ANA = os.path.join(ZY, "analysis")
FIG = os.path.join(REV, "figures")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 11, "axes.labelsize": 11,
    "axes.linewidth": 1.1, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "figure.dpi": 150, "savefig.dpi": 300, "axes.unicode_minus": False,
})

ext = json.load(open(os.path.join(SRC_ANA, "db_audit", "fig23_numbers.json"), encoding="utf-8"))["ext"]
boot = json.load(open(os.path.join(ANA, "stage4", "stage4_results.json"), encoding="utf-8"))["calibration"]
KEYS = {"MIMIC-IV": "mimiciv", "NWICU": "nwicu", "eICU": "eicu"}
# Replace only the slope-interval labels with Table 3's bootstrap intervals.
for name, key in KEYS.items():
    ext[name]["slope_lo"] = boot[key]["slope_lo"]
    ext[name]["slope_hi"] = boot[key]["slope_hi"]

COL = {"MIMIC-IV": "#4C72B0", "NWICU": "#DD8452", "eICU": "#55A868"}
names = ["MIMIC-IV", "NWICU", "eICU"]
labels = ["MIMIC-IV\n(apparent)", "NWICU\n(frozen external)", "eICU\n(frozen external)"]

def letter(ax, s, dx=-0.16):
    ax.text(dx, 1.08, s, transform=ax.transAxes, fontsize=15, fontweight="bold", va="top")

fig, axes = plt.subplots(2, 2, figsize=(11, 8.8))
fig.subplots_adjust(hspace=0.46, wspace=0.28)
axA = axes[0, 0]
aucs = np.array([ext[n]["auc"] for n in names])
los_ = np.array([ext[n]["auc_lo"] for n in names]); his_ = np.array([ext[n]["auc_hi"] for n in names])
axA.errorbar(aucs, np.arange(3), xerr=[aucs - los_, his_ - aucs], fmt="o", ms=6,
             color="#55A868", capsize=3.5, lw=1.2)
for i, n in enumerate(names):
    e = ext[n]
    axA.text(e["auc_hi"] + 0.006, i, f"{e['auc']:.3f} ({e['auc_lo']:.3f}\u2013{e['auc_hi']:.3f})",
             va="center", fontsize=8.5)
axA.set_yticks(np.arange(3)); axA.set_yticklabels(labels, fontsize=9)
axA.invert_yaxis(); axA.margins(y=0.20)
axA.axvline(0.5, color="grey", ls=":", lw=0.9)
axA.set_xlim(0.665, 0.775)
axA.set_xlabel("In-hospital mortality AUC (95% CI)")
axA.set_title("Cross-database discrimination", fontsize=10.5)
letter(axA, "A")

for (r, c), tag, name in zip([(0, 1), (1, 0), (1, 1)], ["B", "C", "D"], names):
    ax = axes[r, c]; e = ext[name]
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Ideal calibration")
    ax.plot(e["cal_x"], e["cal_y"], "o-", color=COL[name], ms=5, lw=1.4,
            label=f"{name}\nslope {e['slope']:.2f} ({e['slope_lo']:.2f}\u2013{e['slope_hi']:.2f})\n"
                  f"CITL {e['citl']:.2f}; O:E {e['oe']:.2f}")
    ax.set_xlabel("Predicted probability of in-hospital death")
    ax.set_ylabel("Observed proportion")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=7.6, loc="upper left", frameon=False)
    ax.text(0.97, 0.05, f"n = {e['n']:,}; deaths = {e['deaths']:,}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8)
    ax.set_title(f"Calibration \u2014 {name}", fontsize=10.5)
    letter(ax, tag, dx=-0.16)

out = os.path.join(FIG, "fig3_validation_calibration.png")
fig.savefig(out, dpi=300, bbox_inches="tight")
print("Saved", out)
