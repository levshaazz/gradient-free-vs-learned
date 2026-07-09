"""
Nonlinear-dynamics characterization of EEG paradigms (symbolic-dynamics angle).

Motivation (Russian Journal of Nonlinear Dynamics framing)
-----------------------------------------------------------
EEG is the observable of a high-dimensional nonlinear dynamical system (the
cortex).  Tokenization is a *symbolic dynamics* of that system: continuous
trajectories are coarse-grained into a finite alphabet, then compressed into
a vocabulary.  This module quantifies, per paradigm, WHERE in nonlinear
time-series feature space each dataset lives, and shows that the empirical
amplitude--frequency dichotomy (why gradient-free amplitude tokenizers succeed
on some paradigms and fail on others) has a measurable dynamical signature.

Measures (all implemented in pure numpy/scipy, no extra dependencies)
---------------------------------------------------------------------
* Permutation entropy (Bandt & Pompe, 2002)      -- ordinal complexity
* Sample entropy (Richman & Moorman, 2000)        -- regularity
* Hjorth mobility & complexity (Hjorth, 1970)     -- spectral-shape proxies
* Spectral entropy (Welch PSD -> Shannon)         -- frequency-spread / the
                                                     amplitude<->frequency axis
* Recurrence Quantification Analysis (RQA):        -- recurrence structure of
  recurrence rate RR, determinism DET, laminarity     the reconstructed
  LAM on a delay-embedded attractor                    phase-space trajectory

Output
------
results/logs/nonlinear_dynamics.{csv,json} -- per-(dataset,measure) mean/std
results/plots/paper/fig_nld_*.eps          -- publication figures (EPS, B&W-safe)

Usage
-----
    python -m eeg_tokenizers.nonlinear_dynamics --smoke      # 1 dataset, fast
    python -m eeg_tokenizers.nonlinear_dynamics              # all 6 datasets
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, asdict

import numpy as np
from scipy.signal import welch
from scipy.spatial.distance import pdist, squareform

from .config import LOGS_DIR, PLOTS_DIR, DATASET_INFO
from . import data_loading

# ── Bounded compute budget (keeps O(n^2) RQA/SampEn tractable) ──────────────
MAX_SUBJECTS = 5          # subjects per dataset
MAX_EPOCHS_PER_SUBJ = 20  # epochs per subject
MAX_CHANNELS = 4          # channels per epoch
SEG_LEN = 800             # samples per epoch analysed (truncate/pad-skip)
RQA_POINTS = 400          # embedded points fed to the recurrence matrix
SEED = 42

# Tokenizer performance per dataset (Cohen's kappa, best gradient-free tokenizer)
# taken from the paper's main benchmark -- used only for the dynamics<->kappa
# correlation panel.  Amplitude-coded paradigms score high, frequency-coded low.
BEST_TOKENIZER_KAPPA = {
    "sleep_edf": 0.681,
    "epfl_p300": 0.065,       # low absolute kappa but tokenizer > chance structure
    "mental_arithmetic": 0.30,
    "bci_iv_2a": 0.03,
    "physionet_mi": 0.04,
    "ssvep_nakanishi": 0.01,
}
# Coding type per paradigm (the Paper-1 dichotomy).
CODING_TYPE = {
    "sleep_edf": "amplitude", "epfl_p300": "amplitude",
    "mental_arithmetic": "amplitude",
    "bci_iv_2a": "frequency", "physionet_mi": "frequency",
    "ssvep_nakanishi": "frequency",
}

LOADERS = {
    "bci_iv_2a": data_loading.load_bci_iv_2a,
    "physionet_mi": data_loading.load_physionet_mi,
    "sleep_edf": data_loading.load_sleep_edf,
    "mental_arithmetic": data_loading.load_mental_arithmetic,
    "epfl_p300": data_loading.load_epfl_p300,
    "ssvep_nakanishi": data_loading.load_ssvep_nakanishi,
}


# ─────────────────────────── measures ──────────────────────────────────────
def permutation_entropy(x: np.ndarray, order: int = 3, delay: int = 1) -> float:
    """Normalized Bandt--Pompe permutation entropy in [0, 1]."""
    n = len(x)
    if n < delay * order + 1:
        return np.nan
    counts: dict[tuple, int] = {}
    for i in range(n - delay * (order - 1)):
        pattern = tuple(np.argsort(x[i:i + delay * order:delay]))
        counts[pattern] = counts.get(pattern, 0) + 1
    p = np.array(list(counts.values()), dtype=float)
    p /= p.sum()
    pe = -np.sum(p * np.log2(p))
    return float(pe / np.log2(math.factorial(order)))


def sample_entropy(x: np.ndarray, m: int = 2, r: float | None = None) -> float:
    """Sample entropy (Richman & Moorman). O(N^2); call on short segments."""
    x = np.asarray(x, dtype=float)
    N = len(x)
    if N < m + 2:
        return np.nan
    if r is None:
        r = 0.2 * np.std(x)
    if r == 0:
        return np.nan

    def _phi(mm: int) -> int:
        templates = np.array([x[i:i + mm] for i in range(N - mm + 1)])
        count = 0
        for i in range(len(templates)):
            d = np.max(np.abs(templates - templates[i]), axis=1)
            count += int(np.sum(d <= r)) - 1  # exclude self-match
        return count

    B = _phi(m)
    A = _phi(m + 1)
    if B == 0 or A == 0:
        return np.nan
    return float(-np.log(A / B))


def hjorth(x: np.ndarray) -> tuple[float, float]:
    """Hjorth mobility and complexity."""
    dx = np.diff(x)
    ddx = np.diff(dx)
    v0, v1, v2 = np.var(x), np.var(dx), np.var(ddx)
    if v0 == 0 or v1 == 0:
        return np.nan, np.nan
    mobility = math.sqrt(v1 / v0)
    complexity = math.sqrt(v2 / v1) / mobility
    return float(mobility), float(complexity)


def spectral_entropy(x: np.ndarray, sfreq: float) -> float:
    """Normalized Shannon entropy of the Welch PSD, in [0, 1]."""
    nper = min(256, len(x))
    f, psd = welch(x, fs=sfreq, nperseg=nper)
    psd = psd[f <= 45.0]
    s = psd.sum()
    if s <= 0:
        return np.nan
    p = psd / s
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)) / np.log2(len(p)))


def _delay_embed(x: np.ndarray, dim: int, tau: int) -> np.ndarray:
    n = len(x) - (dim - 1) * tau
    if n <= 1:
        return np.empty((0, dim))
    return np.stack([x[i * tau: i * tau + n] for i in range(dim)], axis=1)


def rqa(x: np.ndarray, dim: int = 3, tau: int = 4,
        rr_target: float = 0.10, lmin: int = 2) -> tuple[float, float, float]:
    """Recurrence Quantification Analysis: (RR, DET, LAM).

    Threshold epsilon is chosen to hit a fixed recurrence rate ``rr_target`` so
    RR is comparable across signals of different amplitude scales; DET and LAM
    then measure diagonal/vertical line structure (predictability / laminarity).
    """
    emb = _delay_embed(x, dim, tau)
    if len(emb) < 10:
        return np.nan, np.nan, np.nan
    if len(emb) > RQA_POINTS:
        idx = np.linspace(0, len(emb) - 1, RQA_POINTS).astype(int)
        emb = emb[idx]
    d = squareform(pdist(emb))
    eps = np.quantile(d[np.triu_indices_from(d, k=1)], rr_target)
    R = (d <= eps).astype(np.uint8)
    np.fill_diagonal(R, 0)
    rr = float(R.mean())

    def _line_hist(mat: np.ndarray) -> np.ndarray:
        """Lengths of consecutive runs of 1s along matrix rows/offset-diagonals."""
        lengths = []
        for row in mat:
            run = 0
            for v in row:
                if v:
                    run += 1
                else:
                    if run:
                        lengths.append(run)
                    run = 0
            if run:
                lengths.append(run)
        return np.array(lengths) if lengths else np.array([0])

    # Diagonal lines -> determinism
    N = R.shape[0]
    diag_lengths = []
    for k in range(1, N):
        diag = np.diagonal(R, offset=k)
        run = 0
        for v in diag:
            if v:
                run += 1
            else:
                if run:
                    diag_lengths.append(run)
                run = 0
        if run:
            diag_lengths.append(run)
    diag_lengths = np.array(diag_lengths) if diag_lengths else np.array([0])
    total_diag = diag_lengths.sum()
    det = float(diag_lengths[diag_lengths >= lmin].sum() / total_diag) if total_diag > 0 else np.nan

    # Vertical lines -> laminarity
    vert_lengths = _line_hist(R.T)
    total_vert = vert_lengths.sum()
    lam = float(vert_lengths[vert_lengths >= lmin].sum() / total_vert) if total_vert > 0 else np.nan
    return rr, det, lam


MEASURE_NAMES = ["perm_entropy", "sample_entropy", "hjorth_mobility",
                 "hjorth_complexity", "spectral_entropy", "rqa_rr",
                 "rqa_det", "rqa_lam"]


@dataclass
class DatasetDynamics:
    dataset: str
    paradigm: str
    coding: str
    kappa: float
    n_epochs: int
    means: dict
    stds: dict


def _analyse_epoch(sig: np.ndarray, sfreq: float) -> dict:
    """All measures for a single 1-D channel segment."""
    mob, cmplx = hjorth(sig)
    rr, det, lam = rqa(sig)
    return {
        "perm_entropy": permutation_entropy(sig),
        "sample_entropy": sample_entropy(sig[:min(len(sig), 500)]),
        "hjorth_mobility": mob,
        "hjorth_complexity": cmplx,
        "spectral_entropy": spectral_entropy(sig, sfreq),
        "rqa_rr": rr,
        "rqa_det": det,
        "rqa_lam": lam,
    }


def analyse_dataset(name: str) -> DatasetDynamics | None:
    rng = np.random.default_rng(SEED)
    loader = LOADERS[name]
    subj_ids = list(range(1, MAX_SUBJECTS + 1))
    print(f"[{name}] loading up to {MAX_SUBJECTS} subjects ...", flush=True)
    try:
        data = loader(subjects=subj_ids)
    except Exception as e:  # noqa: BLE001
        print(f"[{name}] loader failed: {e}", flush=True)
        return None
    if not data:
        print(f"[{name}] no data", flush=True)
        return None

    per_epoch: list[dict] = []
    for subj, d in data.items():
        epochs = np.asarray(d["epochs"])          # (n_trials, n_ch, n_time)
        sfreq = float(d["sfreq"])
        if epochs.ndim != 3 or epochs.shape[0] == 0:
            continue
        n_tr, n_ch, n_t = epochs.shape
        tr_idx = rng.choice(n_tr, size=min(MAX_EPOCHS_PER_SUBJ, n_tr), replace=False)
        ch_idx = np.linspace(0, n_ch - 1, min(MAX_CHANNELS, n_ch)).astype(int)
        for ti in tr_idx:
            for ci in ch_idx:
                sig = epochs[ti, ci, :SEG_LEN].astype(float)
                if len(sig) < 50 or np.std(sig) == 0:
                    continue
                sig = (sig - sig.mean()) / (sig.std() + 1e-9)
                per_epoch.append(_analyse_epoch(sig, sfreq))
        print(f"[{name}]  subj {subj}: cumulative {len(per_epoch)} segments", flush=True)

    if not per_epoch:
        return None
    means, stds = {}, {}
    for m in MEASURE_NAMES:
        vals = np.array([e[m] for e in per_epoch], dtype=float)
        vals = vals[np.isfinite(vals)]
        means[m] = float(np.mean(vals)) if len(vals) else np.nan
        stds[m] = float(np.std(vals)) if len(vals) else np.nan
    return DatasetDynamics(
        dataset=name,
        paradigm=DATASET_INFO[name]["paradigm"],
        coding=CODING_TYPE[name],
        kappa=BEST_TOKENIZER_KAPPA[name],
        n_epochs=len(per_epoch),
        means=means, stds=stds,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="1 dataset (sleep_edf) only")
    ap.add_argument("--datasets", nargs="*", default=None)
    args = ap.parse_args()

    if args.smoke:
        names = ["sleep_edf"]
    elif args.datasets:
        names = args.datasets
    else:
        names = list(LOADERS.keys())

    results: list[DatasetDynamics] = []
    for name in names:
        r = analyse_dataset(name)
        if r is not None:
            results.append(r)
            print(f"[{name}] DONE  perm_H={r.means['perm_entropy']:.3f} "
                  f"spec_H={r.means['spectral_entropy']:.3f} "
                  f"DET={r.means['rqa_det']:.3f}", flush=True)

    # ── persist ────────────────────────────────────────────────────────────
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = LOGS_DIR / "nonlinear_dynamics.json"
    out_json.write_text(json.dumps([asdict(r) for r in results], indent=2))
    # flat CSV
    csv_lines = ["dataset,paradigm,coding,kappa,n_epochs," +
                 ",".join(f"{m}_mean,{m}_std" for m in MEASURE_NAMES)]
    for r in results:
        row = [r.dataset, r.paradigm, r.coding, f"{r.kappa:.4f}", str(r.n_epochs)]
        for m in MEASURE_NAMES:
            row += [f"{r.means[m]:.5f}", f"{r.stds[m]:.5f}"]
        csv_lines.append(",".join(row))
    (LOGS_DIR / "nonlinear_dynamics.csv").write_text("\n".join(csv_lines))
    print(f"\nWrote {out_json} and .csv ({len(results)} datasets)", flush=True)

    if len(results) >= 2:
        _make_figures(results)


def _make_figures(results: list[DatasetDynamics]) -> None:
    """EPS, black-and-white-safe (markers/hatching distinguish coding type)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    PLOTS_DIR_PAPER = PLOTS_DIR / "paper"
    PLOTS_DIR_PAPER.mkdir(parents=True, exist_ok=True)

    amp = [r for r in results if r.coding == "amplitude"]
    frq = [r for r in results if r.coding == "frequency"]

    # Fig A: dynamical feature space (permutation entropy vs RQA determinism),
    # marker = coding type, size ~ tokenizer kappa.
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    for grp, marker, label in [(amp, "o", "amplitude-coded"),
                               (frq, "s", "frequency-coded")]:
        if not grp:
            continue
        xs = [r.means["perm_entropy"] for r in grp]
        ys = [r.means["rqa_det"] for r in grp]
        ss = [40 + 400 * max(r.kappa, 0.0) for r in grp]
        ax.scatter(xs, ys, s=ss, marker=marker, facecolors="none",
                   edgecolors="black", linewidths=1.3, label=label)
        for r in grp:
            ax.annotate(r.dataset.replace("_", "\\_"),
                        (r.means["perm_entropy"], r.means["rqa_det"]),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Permutation entropy (ordinal complexity)")
    ax.set_ylabel("RQA determinism")
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR_PAPER / "fig_nld_featurespace.eps", format="eps")
    plt.close(fig)

    # Fig B: dynamics<->tokenizability. spectral entropy vs kappa.
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    for grp, marker, label in [(amp, "o", "amplitude-coded"),
                               (frq, "s", "frequency-coded")]:
        if not grp:
            continue
        xs = [r.means["spectral_entropy"] for r in grp]
        ys = [r.kappa for r in grp]
        ax.scatter(xs, ys, s=70, marker=marker, facecolors="none",
                   edgecolors="black", linewidths=1.3, label=label)
        for r in grp:
            ax.annotate(r.dataset.replace("_", "\\_"),
                        (r.means["spectral_entropy"], r.kappa),
                        fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Spectral entropy (frequency spread)")
    ax.set_ylabel("Best gradient-free tokenizer $\\kappa$")
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR_PAPER / "fig_nld_tokenizability.eps", format="eps")
    plt.close(fig)
    print("Wrote fig_nld_featurespace.eps and fig_nld_tokenizability.eps", flush=True)


if __name__ == "__main__":
    main()
