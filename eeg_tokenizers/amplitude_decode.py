"""
Supervised amplitude-decodability predictor of tokenizability (v2).

Fixes the confound found in amplitude_marginal_info.py: per-epoch z-scoring
removes absolute power, so single-sample marginal MI misses cognitive-load
information. Here we measure how well the class can be decoded from
*amplitude-only, permutation-invariant* features that PRESERVE absolute power:

  per channel: log-variance, mean|x|, and 10 quantiles of |x|  (12 features/ch)

These features are order-agnostic (invariant to any time permutation), so by
construction they cannot encode phase or frequency structure --- only the
amplitude distribution. We train an LDA on the training fold and score Cohen's
kappa on the held-out fold, reproducing experiment.py fold membership exactly,
and correlate the per-fold amplitude-decodability kappa with the logged per-fold
tokenizer kappa. If amplitude decodability predicts tokenizability, the two
kappas correlate; residual tokenizer kappa beyond it is attributable to
temporal BPE merges rather than the amplitude marginal.

    python -m eeg_tokenizers.amplitude_decode
"""
from __future__ import annotations

import csv
import json

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import cohen_kappa_score
from scipy.stats import pearsonr, spearmanr

from .config import LOGS_DIR, PLOTS_DIR, DATASET_INFO
from .amplitude_marginal_info import _assemble, _splits, _fold_kappa, CODING, ORDER


def _amp_features(epochs: np.ndarray) -> np.ndarray:
    """Permutation-invariant amplitude features per trial: (n_trials, n_ch*12)."""
    a = np.abs(epochs.astype(np.float64))              # (N, C, T)
    var = np.log(epochs.var(axis=2) + 1e-12)           # (N, C) absolute power
    mabs = a.mean(axis=2)                              # (N, C)
    qs = np.quantile(a, np.linspace(0.05, 0.95, 10), axis=2)  # (10, N, C)
    qs = np.moveaxis(qs, 0, -1)                        # (N, C, 10)
    feat = np.concatenate([var[..., None], mabs[..., None], qs], axis=2)  # (N,C,12)
    return feat.reshape(len(epochs), -1)


def _fold_decode_kappa(epochs, labels, splits) -> list[float]:
    X = _amp_features(epochs)
    out = []
    for tr, te in splits:
        if len(tr) == 0 or len(te) == 0:
            out.append(np.nan); continue
        sc = StandardScaler().fit(X[tr])
        clf = LinearDiscriminantAnalysis()
        try:
            clf.fit(sc.transform(X[tr]), labels[tr])
            pred = clf.predict(sc.transform(X[te]))
            out.append(float(cohen_kappa_score(labels[te], pred)))
        except Exception:
            out.append(np.nan)
    return out


def main():
    per_dataset, fold_points = [], []
    for ds in ORDER:
        print(f"[{ds}] assembling ...", flush=True)
        epochs, labels, groups = _assemble(ds)
        splits = _splits(labels, groups, DATASET_INFO[ds]["cv_strategy"])
        dec = _fold_decode_kappa(epochs, labels, splits)
        kap = _fold_kappa(ds)
        for fi, a in enumerate(dec):
            if fi in kap and np.isfinite(a):
                fold_points.append((ds, CODING[ds], fi, a, kap[fi]))
        mean_dec = float(np.nanmean(dec))
        per_dataset.append({"dataset": ds, "coding": CODING[ds],
                            "amp_decode_kappa": mean_dec,
                            "tokenizer_kappa_mean": float(np.mean(list(kap.values())))})
        print(f"[{ds}] amp-decode kappa={mean_dec:.3f}  "
              f"tok kappa={per_dataset[-1]['tokenizer_kappa_mean']:.3f}", flush=True)

    da = np.array([r["amp_decode_kappa"] for r in per_dataset])
    dk = np.array([r["tokenizer_kappa_mean"] for r in per_dataset])
    corr = {"dataset_n": len(per_dataset),
            "dataset_pearson_r": float(pearsonr(da, dk)[0]),
            "dataset_spearman_rho": float(spearmanr(da, dk)[0])}
    fa = np.array([p[3] for p in fold_points]); fk = np.array([p[4] for p in fold_points])
    pr, pp = pearsonr(fa, fk); sr, sp = spearmanr(fa, fk)
    corr.update({"fold_n": len(fold_points),
                 "fold_pearson_r": float(pr), "fold_pearson_p": float(pp),
                 "fold_spearman_rho": float(sr), "fold_spearman_p": float(sp)})

    (LOGS_DIR / "amplitude_decode.json").write_text(
        json.dumps({"per_dataset": per_dataset, "correlations": corr}, indent=2))
    with open(LOGS_DIR / "amplitude_decode_folds.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["dataset", "coding", "fold", "amp_decode_kappa", "tokenizer_kappa"])
        w.writerows(fold_points)

    print("\n=== correlations ===")
    for k, v in corr.items():
        print(f"  {k}: {v}")

    # figure
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT = PLOTS_DIR / "paper"; OUT.mkdir(parents=True, exist_ok=True)
    markers = {"amplitude": "o", "mixed": "^", "frequency": "s"}
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for coding, mk in markers.items():
        pts = [p for p in fold_points if p[1] == coding]
        if pts:
            ax.scatter([p[3] for p in pts], [p[4] for p in pts], marker=mk, s=44,
                       facecolors="none", edgecolors="black", linewidths=1.1,
                       label=f"{coding}-coded")
    b1, b0 = np.polyfit(fa, fk, 1)
    xs = np.linspace(fa.min(), fa.max(), 50)
    ax.plot(xs, b1 * xs + b0, "k--", lw=1.0)
    ax.set_xlabel("Amplitude-only decodability $\\kappa_{\\mathrm{amp}}$ (LDA, CV)")
    ax.set_ylabel("Per-fold tokenizer $\\kappa$ (BPE)")
    ax.set_title(f"Amplitude decodability vs tokenizability: "
                 f"$r={pr:.2f}$ ($n={len(fold_points)}$)", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_nld_predictor.eps", format="eps")
    plt.close(fig)
    print("Wrote fig_nld_predictor.eps")


if __name__ == "__main__":
    main()
