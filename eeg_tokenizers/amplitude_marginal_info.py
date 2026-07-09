"""
Supervised predictor of tokenizability: Amplitude-Marginal class-Information.

Rationale
---------
Histogram-based tokenization operates on the *amplitude marginal* of the signal
(the class-conditional distribution of quantized amplitude values), discarding
phase/frequency structure. If discriminative information lives in that marginal,
amplitude symbolization can recover it; if it lives in phase/frequency, no
amplitude tokenizer can. We therefore quantify, in a supervised and
classifier-free way, how much class information the amplitude marginal carries,
and test whether it *predicts* tokenizer performance across datasets and folds
--- where the unsupervised nonlinear-dynamics invariants
(nonlinear_dynamics.py) only separated the coding *type*.

Measure
-------
For a set of trials, each channel's z-scored samples are digitized into
``B`` global quantile bins.  For channel c we estimate the single-sample mutual
information between the amplitude bin and the trial label,
    I_c(Bin; Y) = sum_{b,y} p(b,y) log2 [ p(b,y) / (p(b) p(y)) ],
with a Miller--Madow bias correction, and report the label-entropy fraction
    AMI = mean_c I_c(Bin; Y) / H(Y)  in [0, 1].
AMI = 0 means the amplitude marginal is class-independent (all discriminative
information is in phase/frequency); larger AMI means a more class-informative
amplitude marginal.

We compute AMI (i) per dataset and (ii) per cross-validation fold, reproducing
the exact fold membership of experiment.py, and correlate it with the logged
per-fold tokenizer kappa (results/logs/per_fold_results.csv).

Usage
-----
    python -m eeg_tokenizers.amplitude_marginal_info            # all datasets
    python -m eeg_tokenizers.amplitude_marginal_info --smoke    # sleep+bci only
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut
from scipy.stats import pearsonr, spearmanr

from .config import LOGS_DIR, PLOTS_DIR, DATASET_INFO, MAX_SUBJECTS_FULL
from . import data_loading

B = 64            # amplitude bins (matches DEFAULT_N_BINS)
MAX_SUBJECTS = MAX_SUBJECTS_FULL   # 20, same cap as the benchmark
BEST_VOCAB = 256  # main-text vocabulary

CODING = {
    "sleep_edf": "mixed", "epfl_p300": "amplitude", "mental_arithmetic": "amplitude",
    "bci_iv_2a": "frequency", "physionet_mi": "frequency", "ssvep_nakanishi": "frequency",
}
ORDER = ["mental_arithmetic", "epfl_p300", "sleep_edf",
         "bci_iv_2a", "physionet_mi", "ssvep_nakanishi"]


# ─────────────────────────── information measure ───────────────────────────
def _mi_bits(bins: np.ndarray, y: np.ndarray, n_bins: int, n_cls: int) -> float:
    """Miller--Madow-corrected mutual information I(bin; y) in bits."""
    joint = np.zeros((n_bins, n_cls), dtype=np.float64)
    for b, c in zip(bins, y):
        joint[b, c] += 1.0
    N = joint.sum()
    if N == 0:
        return 0.0
    p = joint / N
    pb = p.sum(1, keepdims=True)
    py = p.sum(0, keepdims=True)
    nz = p > 0
    mi = np.sum(p[nz] * np.log2(p[nz] / (pb @ py)[nz]))
    # Miller--Madow bias correction: + (m_eff - 1) / (2 N ln 2)
    m_eff = np.count_nonzero(joint.sum(1) > 0) * np.count_nonzero(joint.sum(0) > 0)
    mi -= (m_eff - np.count_nonzero(joint.sum(1) > 0)
           - np.count_nonzero(joint.sum(0) > 0) + 1) / (2 * N * np.log(2))
    return max(mi, 0.0)


def _entropy_bits(y: np.ndarray, n_cls: int) -> float:
    counts = np.bincount(y, minlength=n_cls).astype(float)
    p = counts[counts > 0] / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def _ami_for_trials(epochs: np.ndarray, labels: np.ndarray,
                    edges: list[np.ndarray]) -> float:
    """AMI = mean_c I_c(bin; y)/H(y) for the given trials, using fixed edges."""
    n_cls = int(labels.max()) + 1
    Hy = _entropy_bits(labels, n_cls)
    if Hy == 0:
        return np.nan
    n_ch = epochs.shape[1]
    # sample-level labels: each sample inherits its trial's label
    per_ch = []
    for c in range(n_ch):
        sig = epochs[:, c, :].astype(np.float64)
        mu = sig.mean(1, keepdims=True)
        sd = sig.std(1, keepdims=True) + 1e-9
        z = (sig - mu) / sd                      # per-epoch z-score
        bins = np.digitize(z.ravel(), edges[c]).clip(0, B - 1)
        ylab = np.repeat(labels, z.shape[1])
        per_ch.append(_mi_bits(bins, ylab, B, n_cls) / Hy)
    return float(np.mean(per_ch))


def _global_edges(epochs: np.ndarray) -> list[np.ndarray]:
    """Per-channel global quantile bin edges (B-1 interior edges) on z-scored data."""
    edges = []
    for c in range(epochs.shape[1]):
        sig = epochs[:, c, :].astype(np.float64)
        mu = sig.mean(1, keepdims=True)
        sd = sig.std(1, keepdims=True) + 1e-9
        z = ((sig - mu) / sd).ravel()
        q = np.quantile(z, np.linspace(0, 1, B + 1)[1:-1])
        edges.append(q)
    return edges


# ─────────────────────────── fold reproduction ────────────────────────────
def _splits(labels, groups, cv_strategy):
    """Reproduce experiment.py fold membership exactly."""
    if cv_strategy == "LOSO":
        return list(LeaveOneGroupOut().split(np.zeros(len(labels)), labels, groups))
    unique = np.unique(groups)
    n_splits = min(5, len(unique))
    if n_splits < 2:
        return list(LeaveOneGroupOut().split(np.zeros(len(labels)), labels, groups))
    rng = np.random.RandomState(0)
    shuffled = unique.copy()
    rng.shuffle(shuffled)
    fold_size = len(shuffled) // n_splits
    splits = []
    for i in range(n_splits):
        start = i * fold_size
        end = len(shuffled) if i == n_splits - 1 else start + fold_size
        test = set(shuffled[start:end])
        mask = np.array([g in test for g in groups])
        splits.append((np.where(~mask)[0], np.where(mask)[0]))
    return splits


def _assemble(ds_name):
    subjects = list(range(1, MAX_SUBJECTS + 1))
    data = data_loading.load_dataset(ds_name, subjects=subjects)
    all_e, all_y, all_g = [], [], []
    for subj_id, d in sorted(data.items()):
        all_e.append(np.asarray(d["epochs"]))
        all_y.append(np.asarray(d["labels"]))
        all_g.append(np.full(len(d["labels"]), subj_id))
    min_t = min(e.shape[2] for e in all_e)
    epochs = np.concatenate([e[:, :, :min_t] for e in all_e], axis=0)
    labels = np.concatenate(all_y).astype(int)
    # relabel to 0..K-1
    _, labels = np.unique(labels, return_inverse=True)
    groups = np.concatenate(all_g)
    return epochs, labels, groups


# ─────────────────────────── kappa join ───────────────────────────────────
def _fold_kappa(dataset: str):
    """Best-classifier per-fold kappa (BPE, V=256), averaged over seeds -> {fold: kappa}."""
    rows = [r for r in csv.DictReader(open(LOGS_DIR / "per_fold_results.csv"))
            if r["tokenizer"] == "BPE" and int(r["vocab_size"]) == BEST_VOCAB
            and r["dataset"] == dataset]
    by_fold: dict[int, list] = {}
    for r in rows:
        k = max(float(r["fold_kappa_lr"]), float(r["fold_kappa_rf"]))
        by_fold.setdefault(int(r["fold"]), []).append(k)
    return {f: float(np.mean(v)) for f, v in by_fold.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    names = ["sleep_edf", "bci_iv_2a"] if args.smoke else ORDER

    per_dataset = []          # dataset-level AMI
    fold_points = []          # (dataset, coding, fold, ami, kappa)
    for ds in names:
        print(f"[{ds}] assembling ...", flush=True)
        epochs, labels, groups = _assemble(ds)
        edges = _global_edges(epochs)
        ami_all = _ami_for_trials(epochs, labels, edges)
        splits = _splits(labels, groups, DATASET_INFO[ds]["cv_strategy"])
        kap = _fold_kappa(ds)
        fold_amis = []
        for fold_idx, (_tr, te) in enumerate(splits):
            a = _ami_for_trials(epochs[te], labels[te], edges)
            fold_amis.append(a)
            if fold_idx in kap:
                fold_points.append((ds, CODING[ds], fold_idx, a, kap[fold_idx]))
        per_dataset.append({
            "dataset": ds, "coding": CODING[ds], "ami": ami_all,
            "ami_fold_mean": float(np.nanmean(fold_amis)),
            "n_folds": len(splits),
        })
        print(f"[{ds}] AMI={ami_all:.4f}  folds={len(splits)}", flush=True)

    # ── dataset-level correlation (best tokenizer kappa) ───────────────────
    best_kappa = {r["dataset"]: max(_fold_kappa(r["dataset"]).values())
                  for r in per_dataset}
    ds_ami = np.array([r["ami"] for r in per_dataset])
    ds_kap = np.array([np.mean(list(_fold_kappa(r["dataset"]).values()))
                       for r in per_dataset])
    corr = {}
    if len(per_dataset) >= 3:
        corr["dataset_pearson_r"] = float(pearsonr(ds_ami, ds_kap)[0])
        corr["dataset_spearman_rho"] = float(spearmanr(ds_ami, ds_kap)[0])

    # ── fold-level correlation (the high-n predictive test) ────────────────
    if fold_points:
        fa = np.array([p[3] for p in fold_points])
        fk = np.array([p[4] for p in fold_points])
        pr, pp = pearsonr(fa, fk)
        sr, sp = spearmanr(fa, fk)
        corr.update({"fold_n": len(fold_points),
                     "fold_pearson_r": float(pr), "fold_pearson_p": float(pp),
                     "fold_spearman_rho": float(sr), "fold_spearman_p": float(sp)})

    # ── persist ────────────────────────────────────────────────────────────
    out = {"per_dataset": per_dataset,
           "mean_fold_kappa": {r["dataset"]: float(np.mean(list(_fold_kappa(r["dataset"]).values())))
                               for r in per_dataset},
           "correlations": corr}
    (LOGS_DIR / "amplitude_marginal_info.json").write_text(json.dumps(out, indent=2))
    with open(LOGS_DIR / "amplitude_marginal_folds.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "coding", "fold", "ami", "fold_kappa"])
        w.writerows(fold_points)
    print("\n=== correlations ===")
    for k, v in corr.items():
        print(f"  {k}: {v}")
    print(f"\nWrote amplitude_marginal_info.json and _folds.csv")

    if fold_points and not args.smoke:
        _figure(per_dataset, fold_points, corr)


def _figure(per_dataset, fold_points, corr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT = PLOTS_DIR / "paper"
    OUT.mkdir(parents=True, exist_ok=True)

    markers = {"amplitude": "o", "mixed": "^", "frequency": "s"}
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for coding, mk in markers.items():
        pts = [p for p in fold_points if p[1] == coding]
        if pts:
            ax.scatter([p[3] for p in pts], [p[4] for p in pts], marker=mk,
                       s=42, facecolors="none", edgecolors="black", linewidths=1.1,
                       label=f"{coding}-coded (folds)")
    # regression line over all fold points
    fa = np.array([p[3] for p in fold_points]); fk = np.array([p[4] for p in fold_points])
    xs = np.linspace(fa.min(), fa.max(), 50)
    b1, b0 = np.polyfit(fa, fk, 1)
    ax.plot(xs, b1 * xs + b0, "k--", lw=1.0)
    r = corr.get("fold_pearson_r", float("nan"))
    n = corr.get("fold_n", len(fold_points))
    ax.set_xlabel("Amplitude-marginal class-information AMI  $=\\overline{I(\\mathrm{bin};Y)}/H(Y)$")
    ax.set_ylabel("Per-fold tokenizer $\\kappa$ (BPE)")
    ax.set_title(f"Supervised amplitude-marginal predictor: $r={r:.2f}$ ($n={n}$ folds)",
                 fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_nld_predictor.eps", format="eps")
    plt.close(fig)
    print("Wrote fig_nld_predictor.eps")


if __name__ == "__main__":
    main()
