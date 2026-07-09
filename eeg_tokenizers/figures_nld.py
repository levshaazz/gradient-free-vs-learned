"""Regenerate honest nonlinear-dynamics figures from the results CSV.

Two EPS panels (black-and-white safe, marker/hatch coded):
  fig_nld_featurespace.eps  -- permutation entropy vs RQA determinism,
                               markers by coding type; shows that
                               amplitude-coded paradigms occupy a
                               low-complexity / high-determinism region and
                               Sleep-EDF sits at the boundary.
  fig_nld_separation.eps     -- amplitude vs frequency group means for the
                               invariants that separate the coding axis.
"""
from __future__ import annotations
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import LOGS_DIR, PLOTS_DIR

rows = list(csv.DictReader(open(LOGS_DIR / "nonlinear_dynamics.csv")))
OUT = PLOTS_DIR / "paper"
OUT.mkdir(parents=True, exist_ok=True)

LABELS = {
    "bci_iv_2a": "BCI-IV-2a", "physionet_mi": "PhysioNet-MI",
    "sleep_edf": "Sleep-EDF", "mental_arithmetic": "Mental Arith.",
    "epfl_p300": "EPFL P300", "ssvep_nakanishi": "SSVEP",
}


def _g(r, m):
    return float(r[m + "_mean"])


# ── Fig 1: dynamical feature space ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.4, 4.2))
for coding, marker in [("amplitude", "o"), ("frequency", "s")]:
    grp = [r for r in rows if r["coding"] == coding]
    xs = [_g(r, "perm_entropy") for r in grp]
    ys = [_g(r, "rqa_det") for r in grp]
    ax.scatter(xs, ys, s=90, marker=marker, facecolors="none",
               edgecolors="black", linewidths=1.4,
               label=f"{coding}-coded")
    for r in grp:
        ax.annotate(LABELS[r["dataset"]],
                    (_g(r, "perm_entropy"), _g(r, "rqa_det")),
                    fontsize=7.5, xytext=(4, 3), textcoords="offset points")
ax.set_xlabel("Permutation entropy $H_{\\mathrm{p}}$ (ordinal complexity)")
ax.set_ylabel("RQA determinism DET")
ax.legend(frameon=False, fontsize=9, loc="lower left")
ax.set_title("Dynamical feature space of the six paradigms", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig_nld_featurespace.eps", format="eps")
plt.close(fig)

# ── Fig 2: amplitude vs frequency group means ──────────────────────────────
measures = [("perm_entropy", "$H_{\\mathrm{p}}$"),
            ("sample_entropy", "SampEn"),
            ("hjorth_mobility", "Hjorth mob."),
            ("rqa_det", "DET"),
            ("rqa_lam", "LAM")]
amp = [r for r in rows if r["coding"] == "amplitude"]
frq = [r for r in rows if r["coding"] == "frequency"]
amp_means = [np.mean([_g(r, m) for r in amp]) for m, _ in measures]
frq_means = [np.mean([_g(r, m) for r in frq]) for m, _ in measures]

x = np.arange(len(measures))
w = 0.38
fig, ax = plt.subplots(figsize=(5.4, 3.6))
ax.bar(x - w / 2, amp_means, w, label="amplitude-coded",
       facecolor="white", edgecolor="black", hatch="////")
ax.bar(x + w / 2, frq_means, w, label="frequency-coded",
       facecolor="0.7", edgecolor="black")
ax.set_xticks(x)
ax.set_xticklabels([lab for _, lab in measures], fontsize=9)
ax.set_ylabel("Group mean")
ax.legend(frameon=False, fontsize=9, loc="upper right")
ax.set_title("Coding-axis separation by dynamical invariants", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig_nld_separation.eps", format="eps")
plt.close(fig)

print("Wrote fig_nld_featurespace.eps and fig_nld_separation.eps")
