"""Render the three Section-4 figures (Figs 4-5: NLD feature space, coding-axis
separation, amplitude-decodability predictor) in the SAME visual style as the
rest of the paper's figures (see make_paper_figures.py), and export BOTH .pdf
(for the article-class proof) and .eps (for the journal build).

Style is copied from make_paper_figures.py so Figs 4-5 no longer clash with
Figs 1-3/6-7. Reads the committed result CSVs; no data reloading.
"""
from __future__ import annotations
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import LOGS_DIR, PLOTS_DIR

# ── paper-wide style (identical to make_paper_figures.py) ───────────────────
STYLE = {
    "font.family": "sans-serif", "font.size": 10,
    "axes.labelsize": 11, "axes.titlesize": 12,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8,
    "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    "axes.spines.top": False, "axes.spines.right": False,
}
plt.rcParams.update(STYLE)

# coding-type palette drawn from the paper's material-design colours
CODE = {
    "amplitude": {"c": "#1976D2", "m": "o", "label": "amplitude-coded"},
    "frequency": {"c": "#D32F2F", "m": "s", "label": "frequency-coded"},
    "mixed":     {"c": "#7B1FA2", "m": "^", "label": "mixed (Sleep-EDF)"},
}
LABELS = {"bci_iv_2a": "BCI-IV-2a", "physionet_mi": "PhysioNet-MI",
          "sleep_edf": "Sleep-EDF", "mental_arithmetic": "Mental Arith.",
          "epfl_p300": "EPFL P300", "ssvep_nakanishi": "SSVEP"}
OUT = PLOTS_DIR / "paper"
OUT.mkdir(parents=True, exist_ok=True)


def _save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.eps", format="eps", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _rows(csvname):
    return list(csv.DictReader(open(LOGS_DIR / csvname)))


def g(r, m):
    return float(r[m + "_mean"])


# ── Fig 4a: dynamical feature space ─────────────────────────────────────────
rows = _rows("nonlinear_dynamics.csv")
# treat Sleep-EDF as the mixed case for colour/marker
def coding_of(r):
    return "mixed" if r["dataset"] == "sleep_edf" else r["coding"]

# per-dataset label offsets (dx pt, dy pt, horizontal align) to avoid overlaps
LABEL_OFF = {
    "mental_arithmetic": (-7, 3, "right"), "epfl_p300": (7, 4, "left"),
    "sleep_edf": (-7, -12, "right"), "ssvep_nakanishi": (7, 5, "left"),
    "physionet_mi": (7, -11, "left"), "bci_iv_2a": (7, 4, "left"),
}
fig, ax = plt.subplots(figsize=(5.8, 4.4))
for code in ("amplitude", "frequency", "mixed"):
    grp = [r for r in rows if coding_of(r) == code]
    if not grp:
        continue
    s = CODE[code]
    ax.scatter([g(r, "perm_entropy") for r in grp], [g(r, "rqa_det") for r in grp],
               s=95, marker=s["m"], facecolor=s["c"], edgecolor="black",
               linewidths=0.8, alpha=0.9, label=s["label"], zorder=3)
    for r in grp:
        dx, dy, ha = LABEL_OFF.get(r["dataset"], (6, 3, "left"))
        ax.annotate(LABELS[r["dataset"]], (g(r, "perm_entropy"), g(r, "rqa_det")),
                    fontsize=8, xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.7))
ax.set_xlabel("Permutation entropy $H_{\\mathrm{p}}$ (ordinal complexity)")
ax.set_ylabel("RQA determinism DET")
ax.set_xlim(0.52, 1.03)
ax.legend(frameon=False, loc="lower left")
ax.grid(True, alpha=0.25, linewidth=0.5)
_save(fig, "fig_nld_featurespace")

# ── Fig 4b: coding-axis separation (grouped means) ──────────────────────────
measures = [("perm_entropy", "$H_{\\mathrm{p}}$"), ("sample_entropy", "SampEn"),
            ("hjorth_mobility", "Hjorth\nmob."), ("rqa_det", "DET"), ("rqa_lam", "LAM")]
amp = [r for r in rows if r["coding"] == "amplitude"]
frq = [r for r in rows if r["coding"] == "frequency"]
x = np.arange(len(measures))
w = 0.38
fig, ax = plt.subplots(figsize=(5.6, 3.6))
ax.bar(x - w / 2, [np.mean([g(r, m) for r in amp]) for m, _ in measures], w,
       label="amplitude-coded", color=CODE["amplitude"]["c"], edgecolor="black", linewidth=0.6)
ax.bar(x + w / 2, [np.mean([g(r, m) for r in frq]) for m, _ in measures], w,
       label="frequency-coded", color=CODE["frequency"]["c"], edgecolor="black", linewidth=0.6)
ax.set_xticks(x)
ax.set_xticklabels([lab for _, lab in measures])
ax.set_ylabel("Group mean")
ax.legend(frameon=False, loc="upper right")
ax.grid(True, axis="y", alpha=0.25, linewidth=0.5)
_save(fig, "fig_nld_separation")

# ── Fig 5: amplitude-decodability predictor ─────────────────────────────────
fp = _rows("amplitude_decode_folds.csv")
fa = np.array([float(r["amp_decode_kappa"]) for r in fp])
fk = np.array([float(r["tokenizer_kappa"]) for r in fp])
fig, ax = plt.subplots(figsize=(5.8, 4.2))
for code in ("amplitude", "frequency", "mixed"):
    pts = [r for r in fp if r["coding"] == code]
    if not pts:
        continue
    s = CODE[code]
    ax.scatter([float(r["amp_decode_kappa"]) for r in pts],
               [float(r["tokenizer_kappa"]) for r in pts], marker=s["m"], s=48,
               facecolor=s["c"], edgecolor="black", linewidths=0.5, alpha=0.85,
               label=s["label"], zorder=3)
b1, b0 = np.polyfit(fa, fk, 1)
xs = np.linspace(fa.min(), fa.max(), 50)
ax.plot(xs, b1 * xs + b0, "--", color="0.35", lw=1.2, zorder=2)
r = np.corrcoef(fa, fk)[0, 1]
ax.set_xlabel("Amplitude-only decodability $\\kappa_{\\mathrm{amp}}$ (LDA, CV)")
ax.set_ylabel("Per-fold tokenizer $\\kappa$ (BPE)")
ax.set_title(f"Amplitude decodability vs tokenizability "
             f"($r={r:.2f}$, $n={len(fp)}$ folds)")
ax.legend(frameon=False, loc="upper left")
ax.grid(True, alpha=0.25, linewidth=0.5)
_save(fig, "fig_nld_predictor")

print("Wrote styled fig_nld_featurespace / fig_nld_separation / fig_nld_predictor (.pdf + .eps)")
