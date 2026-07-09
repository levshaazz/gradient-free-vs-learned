"""
Additional analyses for the paper draft.
Generates per-subject breakdowns, transfer validation, correlation plots,
and supplementary figures.

Usage:
    python -m eeg_tokenizers.analysis_extra
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats

LOGS = Path(__file__).resolve().parent.parent / "results" / "logs"
PLOTS = Path(__file__).resolve().parent.parent / "results" / "plots" / "extra"
PLOTS.mkdir(parents=True, exist_ok=True)

# Consistent style
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 11,
})
COLORS = {
    "BPE": "#2196F3", "Unigram": "#4CAF50", "WordPiece": "#FF9800",
    "VQ-VAE": "#E91E63", "PSD": "#795548", "EEGNet": "#673AB7",
    "SSVEP_FFT": "#00BCD4", "RandomMerge": "#9E9E9E",
}

DS_LABELS = {
    "sleep_edf": "Sleep-EDF", "bci_iv_2a": "BCI-IV-2a",
    "physionet_mi": "PhysioNet-MI", "mental_arithmetic": "Mental Arith",
    "epfl_p300": "EPFL P300", "ssvep_nakanishi": "SSVEP",
}

def _ds_label(ds: str) -> str:
    return DS_LABELS.get(ds, ds.replace("_", " "))


def load_perfold():
    df = pd.read_csv(LOGS / "per_fold_results.csv")
    return df


def load_main():
    df = pd.read_csv(LOGS / "tokenizer_comparison_results.csv")
    return df


def load_transfer():
    return pd.read_csv(LOGS / "exp_transfer_results.csv")


def load_mi():
    return pd.read_csv(LOGS / "exp_mutual_info_results.csv")


# =========================================================================
# Analysis 1: Per-subject (per-fold) performance breakdown
# =========================================================================
def fig_per_subject_breakdown(pf: pd.DataFrame):
    """For each dataset, show per-fold kappa distribution by tokenizer."""
    datasets = ["sleep_edf", "bci_iv_2a", "physionet_mi",
                "mental_arithmetic", "epfl_p300", "ssvep_nakanishi"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.ravel()

    for i, ds in enumerate(datasets):
        ax = axes[i]
        sub = pf[(pf["dataset"] == ds) & (pf["seed"] == 42)]
        if sub.empty:
            ax.set_title(ds)
            continue

        tokenizers = ["BPE", "Unigram", "WordPiece", "VQ-VAE", "PSD", "EEGNet"]
        data_rf = []
        labels = []
        for tok in tokenizers:
            t = sub[sub["tokenizer"] == tok]
            if t.empty:
                continue
            # Pick best vocab size
            if tok in ("PSD", "EEGNet", "SSVEP_FFT"):
                vals = t["fold_kappa_rf"].values
            else:
                best_v = t.groupby("vocab_size")["fold_kappa_rf"].mean().idxmax()
                vals = t[t["vocab_size"] == best_v]["fold_kappa_rf"].values
            data_rf.append(vals)
            labels.append(tok)

        if data_rf:
            bp = ax.boxplot(data_rf, labels=labels, patch_artist=True, widths=0.6)
            for patch, lab in zip(bp["boxes"], labels):
                patch.set_facecolor(COLORS.get(lab, "#ccc"))
                patch.set_alpha(0.7)
        ax.set_title(_ds_label(ds))
        ax.set_ylabel("Fold κ (RF)")
        ax.axhline(0, color="gray", ls="--", lw=0.8)
        ax.tick_params(axis="x", rotation=30)

    fig.suptitle("Per-Fold (Per-Subject) κ Distribution by Tokenizer", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(PLOTS / "fig_per_subject_boxplot.png")
    fig.savefig(PLOTS / "fig_per_subject_boxplot.pdf")
    plt.close(fig)
    print(f"  Saved fig_per_subject_boxplot")


# =========================================================================
# Analysis 2: Generalization gap analysis
# =========================================================================
def fig_generalization_gap(pf: pd.DataFrame):
    """Train vs test kappa — shows overfitting patterns."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    datasets = ["sleep_edf", "bci_iv_2a", "mental_arithmetic"]

    for ax, ds in zip(axes, datasets):
        sub = pf[(pf["dataset"] == ds) & (pf["seed"] == 42)]
        tokenizers = ["BPE", "Unigram", "WordPiece", "VQ-VAE"]
        for tok in tokenizers:
            t = sub[sub["tokenizer"] == tok]
            if t.empty:
                continue
            best_v = t.groupby("vocab_size")["fold_kappa_rf"].mean().idxmax()
            t = t[t["vocab_size"] == best_v]
            ax.scatter(t["train_kappa_rf"], t["fold_kappa_rf"],
                       c=COLORS[tok], label=tok, s=50, alpha=0.7, edgecolors="k", lw=0.5)
        # diagonal
        lims = [ax.get_xlim(), ax.get_ylim()]
        lo = min(lims[0][0], lims[1][0])
        hi = max(lims[0][1], lims[1][1])
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8, alpha=0.5)
        ax.set_xlabel("Train κ (RF)")
        ax.set_ylabel("Test κ (RF)")
        ax.set_title(_ds_label(ds))
        ax.legend(fontsize=8)

    fig.suptitle("Generalization Gap: Train vs Test κ per Fold", fontsize=13)
    plt.tight_layout()
    fig.savefig(PLOTS / "fig_generalization_gap.png")
    fig.savefig(PLOTS / "fig_generalization_gap.pdf")
    plt.close(fig)
    print(f"  Saved fig_generalization_gap")


# =========================================================================
# Analysis 3: Log-transform effect — detailed per-seed, per-V
# =========================================================================
def fig_log_transform_detailed(main: pd.DataFrame):
    """Log transform Δκ for LR and RF, per tokenizer on sleep_edf."""
    sleep = main[main["dataset"] == "sleep_edf"]
    tokenizers = ["BPE", "Unigram", "WordPiece", "VQ-VAE"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, title in zip(axes,
                                  ["lr_kappa", "rf_kappa"],
                                  ["LogReg", "Random Forest"]):
        for tok in tokenizers:
            raw = sleep[(sleep["tokenizer"] == tok) & (~sleep["log_transform"])]
            log = sleep[(sleep["tokenizer"] == tok) & (sleep["log_transform"])]
            if raw.empty or log.empty:
                continue
            merged = raw.merge(log, on=["vocab_size", "seed"],
                               suffixes=("_raw", "_log"))
            delta = merged[f"{metric}_log"] - merged[f"{metric}_raw"]
            vs = merged["vocab_size"].values

            rng = np.random.default_rng(42)
            ax.scatter(vs + rng.standard_normal(len(vs)) * 5,
                       delta, c=COLORS[tok], label=tok,
                       s=40, alpha=0.7, edgecolors="k", lw=0.3)

        ax.axhline(0, color="gray", ls="--", lw=1)
        ax.set_xlabel("Vocab Size")
        ax.set_ylabel("Δκ (log − raw)")
        ax.set_title(f"Sleep-EDF: Log Transform Effect ({title})")
        ax.legend(fontsize=8)
        ax.set_xticks([256, 512, 1024])

    plt.tight_layout()
    fig.savefig(PLOTS / "fig_log_transform_detailed.png")
    fig.savefig(PLOTS / "fig_log_transform_detailed.pdf")
    plt.close(fig)
    print(f"  Saved fig_log_transform_detailed")


# =========================================================================
# Analysis 4: Compression ratio vs classification (per-fold scatter)
# =========================================================================
def fig_compression_scatter(pf: pd.DataFrame):
    """Per-fold compression ratio vs kappa, colored by tokenizer."""
    fig, ax = plt.subplots(figsize=(10, 7))
    tokenizers = ["BPE", "Unigram", "WordPiece", "VQ-VAE"]
    markers = {"sleep_edf": "o", "bci_iv_2a": "s", "mental_arithmetic": "^",
               "physionet_mi": "D", "epfl_p300": "v", "ssvep_nakanishi": "P"}

    for tok in tokenizers:
        sub = pf[(pf["tokenizer"] == tok) & (pf["seed"] == 42)]
        for ds, marker in markers.items():
            d = sub[sub["dataset"] == ds]
            if d.empty:
                continue
            ax.scatter(d["compression_ratio"], d["fold_kappa_rf"],
                       c=COLORS[tok], marker=marker, s=35, alpha=0.5,
                       edgecolors="none")

    # Legend for tokenizers
    for tok in tokenizers:
        ax.scatter([], [], c=COLORS[tok], label=tok, s=60)
    # Legend for datasets
    for ds, marker in markers.items():
        ax.scatter([], [], c="gray", marker=marker,
                   label=_ds_label(ds), s=60)
    ax.legend(fontsize=7, ncol=2, loc="upper left")
    ax.set_xlabel("Compression Ratio")
    ax.set_ylabel("Fold κ (RF)")
    ax.set_title("Compression vs Classification: Per-Fold Scatter")
    ax.axhline(0, color="gray", ls="--", lw=0.8)

    plt.tight_layout()
    fig.savefig(PLOTS / "fig_compression_vs_kappa_scatter.png")
    fig.savefig(PLOTS / "fig_compression_vs_kappa_scatter.pdf")
    plt.close(fig)
    print(f"  Saved fig_compression_vs_kappa_scatter")


# =========================================================================
# Analysis 5: Vocab utilization analysis
# =========================================================================
def fig_vocab_utilization(pf: pd.DataFrame):
    """How much of the vocabulary is actually used, per tokenizer."""
    fig, ax = plt.subplots(figsize=(10, 5))
    tokenizers = ["BPE", "Unigram", "WordPiece", "VQ-VAE"]
    datasets = ["sleep_edf", "bci_iv_2a", "mental_arithmetic"]

    x = np.arange(len(datasets))
    w = 0.18
    for i, tok in enumerate(tokenizers):
        means = []
        for ds in datasets:
            sub = pf[(pf["tokenizer"] == tok) & (pf["dataset"] == ds) &
                     (pf["seed"] == 42) & (pf["vocab_size"] == 256)]
            means.append(sub["vocab_utilization"].mean() if not sub.empty else 0)
        ax.bar(x + i * w, means, w, label=tok, color=COLORS[tok], alpha=0.8)

    ax.set_xticks(x + 1.5 * w)
    ax.set_xticklabels([_ds_label(d) for d in datasets])
    ax.set_ylabel("Vocab Utilization (fraction)")
    ax.set_title("Vocabulary Utilization at V=256")
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.axhline(1.0, color="gray", ls="--", lw=0.8)

    plt.tight_layout()
    fig.savefig(PLOTS / "fig_vocab_utilization.png")
    fig.savefig(PLOTS / "fig_vocab_utilization.pdf")
    plt.close(fig)
    print(f"  Saved fig_vocab_utilization")


# =========================================================================
# Analysis 6: Per-fold heatmap — subject difficulty profile
# =========================================================================
def fig_subject_difficulty(pf: pd.DataFrame):
    """Heatmap: fold (≈subject) × tokenizer, showing which subjects are
    hard for which tokenizers. Uses sleep_edf as the main dataset."""
    for ds in ["sleep_edf", "bci_iv_2a"]:
        sub = pf[(pf["dataset"] == ds) & (pf["seed"] == 42)]
        if sub.empty:
            continue

        tokenizers = ["BPE", "Unigram", "WordPiece", "VQ-VAE", "PSD", "EEGNet"]
        avail_toks = []
        matrix = []

        for tok in tokenizers:
            t = sub[sub["tokenizer"] == tok]
            if t.empty:
                continue
            if tok in ("PSD", "EEGNet", "SSVEP_FFT"):
                vals = t.groupby("fold")["fold_kappa_rf"].mean()
            else:
                best_v = t.groupby("vocab_size")["fold_kappa_rf"].mean().idxmax()
                vals = t[t["vocab_size"] == best_v].groupby("fold")["fold_kappa_rf"].mean()
            matrix.append(vals.values)
            avail_toks.append(tok)

        if not matrix:
            continue

        # Align to same number of folds
        min_folds = min(len(m) for m in matrix)
        matrix = np.array([m[:min_folds] for m in matrix])

        fig, ax = plt.subplots(figsize=(max(8, min_folds * 0.6), 5))
        # Adaptive vmin/vmax for better contrast
        data_min = max(0, matrix.min() - 0.05)
        data_max = min(1, matrix.max() + 0.05)
        im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=data_min, vmax=data_max)
        ax.set_yticks(range(len(avail_toks)))
        ax.set_yticklabels(avail_toks)
        ax.set_xlabel("Fold (≈ Subject)")
        ax.set_title(f"Subject Difficulty Profile: {_ds_label(ds)}")
        plt.colorbar(im, ax=ax, label="Fold κ (RF)")

        # Annotate
        for yi in range(matrix.shape[0]):
            for xi in range(matrix.shape[1]):
                v = matrix[yi, xi]
                color = "white" if v < 0.3 else "black"
                ax.text(xi, yi, f"{v:.2f}", ha="center", va="center",
                        fontsize=7, color=color)

        plt.tight_layout()
        fig.savefig(PLOTS / f"fig_subject_difficulty_{ds}.png")
        fig.savefig(PLOTS / f"fig_subject_difficulty_{ds}.pdf")
        plt.close(fig)
        print(f"  Saved fig_subject_difficulty_{ds}")


# =========================================================================
# Analysis 7: Cross-tokenizer fold correlation
# =========================================================================
def fig_fold_correlation(pf: pd.DataFrame):
    """Correlation of per-fold kappa between tokenizer pairs.
    High correlation = same subjects are easy/hard → subject effect dominates.
    Low correlation = tokenizers exploit different signal aspects."""
    ds = "sleep_edf"
    sub = pf[(pf["dataset"] == ds) & (pf["seed"] == 42)]
    tokenizers = ["BPE", "Unigram", "WordPiece", "VQ-VAE", "PSD"]

    # Build fold-kappa vectors
    fold_vecs = {}
    for tok in tokenizers:
        t = sub[sub["tokenizer"] == tok]
        if t.empty:
            continue
        if tok in ("PSD", "EEGNet"):
            vals = t.groupby("fold")["fold_kappa_rf"].mean().sort_index()
        else:
            best_v = t.groupby("vocab_size")["fold_kappa_rf"].mean().idxmax()
            vals = t[t["vocab_size"] == best_v].groupby("fold")["fold_kappa_rf"].mean().sort_index()
        fold_vecs[tok] = vals.values

    toks = list(fold_vecs.keys())
    n = len(toks)
    corr_matrix = np.ones((n, n))
    for i in range(n):
        for j in range(n):
            min_len = min(len(fold_vecs[toks[i]]), len(fold_vecs[toks[j]]))
            if min_len > 2:
                r, _ = stats.pearsonr(fold_vecs[toks[i]][:min_len],
                                       fold_vecs[toks[j]][:min_len])
                corr_matrix[i, j] = r

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr_matrix, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n))
    ax.set_xticklabels(toks, rotation=45)
    ax.set_yticks(range(n))
    ax.set_yticklabels(toks)
    for yi in range(n):
        for xi in range(n):
            ax.text(xi, yi, f"{corr_matrix[yi, xi]:.2f}",
                    ha="center", va="center", fontsize=9)
    plt.colorbar(im, ax=ax, label="Pearson r")
    ax.set_title(f"Cross-Tokenizer Fold κ Correlation ({ds})")
    plt.tight_layout()
    fig.savefig(PLOTS / "fig_fold_correlation.png")
    fig.savefig(PLOTS / "fig_fold_correlation.pdf")
    plt.close(fig)
    print(f"  Saved fig_fold_correlation")


# =========================================================================
# Analysis 8: Transfer validation — detailed delta by group
# =========================================================================
def fig_transfer_detail(tr: pd.DataFrame):
    """Detailed transfer delta plot with error bars per tokenizer."""
    amp_pairs = tr[tr["group"] == "amplitude"].copy()
    if amp_pairs.empty:
        print("  No transfer data for amplitude group")
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    tokenizers = ["BPE", "Unigram", "WordPiece"]

    for ax, tok in zip(axes, tokenizers):
        sub = amp_pairs[amp_pairs["tokenizer"] == tok]
        if sub.empty:
            continue
        # Group by source->target
        sub = sub.copy()
        sub["pair"] = sub["source"] + " → " + sub["target"]
        pairs = sub["pair"].unique()
        y = np.arange(len(pairs))
        deltas = [sub[sub["pair"] == p]["delta"].values[0] for p in pairs]
        colors = ["#4CAF50" if d > 0 else "#F44336" for d in deltas]

        ax.barh(y, deltas, color=colors, alpha=0.7, edgecolor="k", lw=0.5)
        ax.set_yticks(y)
        ax.set_yticklabels([p.replace("_", " ") for p in pairs], fontsize=7)
        ax.axvline(0, color="k", lw=1)
        ax.set_xlabel("Δκ (transfer − in-domain)")
        ax.set_title(tok)

    fig.suptitle("Cross-Dataset Transfer: Δκ for Amplitude Paradigms", fontsize=13)
    plt.tight_layout()
    fig.savefig(PLOTS / "fig_transfer_detail.png")
    fig.savefig(PLOTS / "fig_transfer_detail.pdf")
    plt.close(fig)
    print(f"  Saved fig_transfer_detail")


# =========================================================================
# Analysis 9: MI vs kappa with regression line, per tokenizer
# =========================================================================
def fig_mi_regression(mi: pd.DataFrame):
    """MI vs kappa with per-tokenizer regression."""
    fig, ax = plt.subplots(figsize=(9, 6))
    for tok in ["BPE", "Unigram", "WordPiece", "RandomMerge"]:
        sub = mi[mi["tokenizer"] == tok]
        if sub.empty:
            continue
        ax.scatter(sub["mi_bits"], sub["best_kappa"],
                   c=COLORS.get(tok, "gray"), label=tok, s=80,
                   edgecolors="k", lw=0.5, alpha=0.7)

    # Overall regression (exclude RandomMerge which is always 0)
    non_rand = mi[mi["tokenizer"] != "RandomMerge"]
    if len(non_rand) > 3:
        slope, intercept, r, p, se = stats.linregress(
            non_rand["mi_bits"], non_rand["best_kappa"])
        x_fit = np.linspace(0, non_rand["mi_bits"].max(), 100)
        ax.plot(x_fit, slope * x_fit + intercept, "k--", lw=1.5,
                label=f"R²={r**2:.3f}, p={p:.1e}")

    ax.set_xlabel("Mutual Information (bits)")
    ax.set_ylabel("Best κ")
    ax.set_title("Mutual Information vs Classification Performance")
    ax.legend()
    ax.axhline(0, color="gray", ls=":", lw=0.5)

    plt.tight_layout()
    fig.savefig(PLOTS / "fig_mi_regression.png")
    fig.savefig(PLOTS / "fig_mi_regression.pdf")
    plt.close(fig)
    print(f"  Saved fig_mi_regression")


# =========================================================================
# Analysis 10: Summary dashboard — best results per paradigm type
# =========================================================================
def fig_paradigm_summary(main: pd.DataFrame):
    """Side-by-side: amplitude vs frequency paradigms, best method per dataset."""
    amp_ds = ["sleep_edf", "mental_arithmetic", "epfl_p300"]
    freq_ds = ["bci_iv_2a", "physionet_mi", "ssvep_nakanishi"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, ds_list, title in zip(axes,
                                   [amp_ds, freq_ds],
                                   ["Amplitude-Coded", "Frequency-Coded"]):
        methods = ["BPE", "Unigram", "WordPiece", "VQ-VAE", "PSD", "EEGNet"]
        x = np.arange(len(ds_list))
        w = 0.12

        for i, m in enumerate(methods):
            vals = []
            for ds in ds_list:
                sub = main[(main["tokenizer"] == m) & (main["dataset"] == ds)]
                if sub.empty:
                    vals.append(0)
                    continue
                best = max(sub["lr_kappa"].mean(), sub["rf_kappa"].mean())
                vals.append(best)
            ax.bar(x + i * w, vals, w, label=m, color=COLORS.get(m, "gray"),
                   alpha=0.85, edgecolor="k", lw=0.3)

        ax.set_xticks(x + 2.5 * w)
        ax.set_xticklabels([_ds_label(d) for d in ds_list], fontsize=9)
        ax.set_ylabel("Mean κ")
        ax.set_title(title)
        ax.legend(fontsize=7, ncol=2)
        ax.axhline(0, color="gray", ls="--", lw=0.8)

    fig.suptitle("Paradigm Dichotomy: Amplitude vs Frequency Coding", fontsize=13)
    plt.tight_layout()
    fig.savefig(PLOTS / "fig_paradigm_summary.png")
    fig.savefig(PLOTS / "fig_paradigm_summary.pdf")
    plt.close(fig)
    print(f"  Saved fig_paradigm_summary")


# =========================================================================
# Analysis 11: Effect size (Cohen's d) between tokenizer pairs
# =========================================================================
def compute_effect_sizes(main: pd.DataFrame):
    """Compute paired Cohen's d between BPE and each other tokenizer."""
    results = []
    for ds in main["dataset"].unique():
        for other in ["Unigram", "WordPiece", "VQ-VAE"]:
            bpe = main[(main["tokenizer"] == "BPE") & (main["dataset"] == ds) &
                       (~main["log_transform"])]
            oth = main[(main["tokenizer"] == other) & (main["dataset"] == ds) &
                       (~main["log_transform"])]
            if bpe.empty or oth.empty:
                continue
            # Align by seed and vocab
            merged = bpe.merge(oth, on=["seed", "vocab_size"], suffixes=("_bpe", "_oth"))
            if merged.empty:
                continue
            d_lr = merged["lr_kappa_bpe"] - merged["lr_kappa_oth"]
            d_rf = merged["rf_kappa_bpe"] - merged["rf_kappa_oth"]
            results.append({
                "dataset": ds, "comparison": f"BPE vs {other}",
                "mean_delta_lr": d_lr.mean(), "std_delta_lr": d_lr.std(),
                "cohens_d_lr": d_lr.mean() / d_lr.std() if d_lr.std() > 0 else 0,
                "mean_delta_rf": d_rf.mean(), "std_delta_rf": d_rf.std(),
                "cohens_d_rf": d_rf.mean() / d_rf.std() if d_rf.std() > 0 else 0,
                "n": len(merged),
            })
    df = pd.DataFrame(results)
    out = LOGS / "effect_sizes.csv"
    df.to_csv(out, index=False)
    print(f"  Effect sizes saved to {out}")
    return df


# =========================================================================
# Analysis 12: Per-class F1 analysis (from per-fold data)
# =========================================================================
def fig_per_class_f1(pf: pd.DataFrame):
    """Per-class F1 for sleep_edf — shows which classes BPE handles well."""
    # BPE and Unigram (both have per-fold data at V=256)
    sub = pf[(pf["dataset"] == "sleep_edf") & (pf["seed"] == 42) &
             (pf["tokenizer"].isin(["BPE", "Unigram"])) &
             (pf["vocab_size"] == 256)]
    if sub.empty:
        print("  No per-class data for sleep_edf")
        return

    classes = ["Wake", "N1", "N2", "N3", "REM"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    for ax, tok in zip(axes, ["BPE", "Unigram"]):
        t = sub[sub["tokenizer"] == tok]
        if t.empty:
            continue
        # Parse per_class_f1_rf
        all_f1 = []
        for _, row in t.iterrows():
            f1_str = str(row["per_class_f1_rf"])
            vals = [float(x) for x in f1_str.split(";") if x.strip()]
            if len(vals) == len(classes):
                all_f1.append(vals)
        if not all_f1:
            continue
        all_f1 = np.array(all_f1)
        means = all_f1.mean(axis=0)
        stds = all_f1.std(axis=0)

        x = np.arange(len(classes))
        bars = ax.bar(x, means, yerr=stds, capsize=4,
                       color=COLORS[tok], alpha=0.8, edgecolor="k", lw=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(classes)
        ax.set_ylabel("F1 Score")
        ax.set_title(f"{tok} — Per-Class F1 on Sleep-EDF")
        ax.set_ylim(0, 1)

        # Annotate
        for xi, (m, s) in enumerate(zip(means, stds)):
            ax.text(xi, m + s + 0.02, f"{m:.2f}", ha="center", fontsize=9)

    plt.tight_layout()
    fig.savefig(PLOTS / "fig_per_class_f1_sleep.png")
    fig.savefig(PLOTS / "fig_per_class_f1_sleep.pdf")
    plt.close(fig)
    print(f"  Saved fig_per_class_f1_sleep")


# =========================================================================
# Main
# =========================================================================
def main():
    print("Loading data...")
    pf = load_perfold()
    main_df = load_main()
    tr = load_transfer()
    mi = load_mi()

    print(f"  per_fold: {len(pf)} rows")
    print(f"  main: {len(main_df)} rows")
    print(f"  transfer: {len(tr)} rows")
    print(f"  mutual_info: {len(mi)} rows")

    print("\nGenerating figures...")
    fig_per_subject_breakdown(pf)
    fig_generalization_gap(pf)
    fig_log_transform_detailed(main_df)
    fig_compression_scatter(pf)
    fig_vocab_utilization(pf)
    fig_subject_difficulty(pf)
    fig_fold_correlation(pf)
    fig_transfer_detail(tr)
    fig_mi_regression(mi)
    fig_paradigm_summary(main_df)
    fig_per_class_f1(pf)

    print("\nComputing effect sizes...")
    es = compute_effect_sizes(main_df)
    print(es.to_string(index=False))

    print("\n=== Additional Statistics ===")
    # Fold-level correlation between BPE and PSD on sleep_edf
    sleep_pf = pf[(pf["dataset"] == "sleep_edf") & (pf["seed"] == 42)]
    bpe_folds = sleep_pf[(sleep_pf["tokenizer"] == "BPE") &
                         (sleep_pf["vocab_size"] == 256)].sort_values("fold")["fold_kappa_rf"].values
    psd_folds = sleep_pf[(sleep_pf["tokenizer"] == "PSD")].sort_values("fold")["fold_kappa_rf"].values
    min_n = min(len(bpe_folds), len(psd_folds))
    if min_n > 2:
        r, p = stats.pearsonr(bpe_folds[:min_n], psd_folds[:min_n])
        print(f"  BPE vs PSD fold-κ correlation (sleep_edf): r={r:.3f}, p={p:.3f}")
        print(f"    → {'High' if r > 0.7 else 'Moderate' if r > 0.4 else 'Low'} correlation"
              f" = {'same subjects are easy/hard' if r > 0.5 else 'different signal aspects'}")

    # Compression ratio stats
    for tok in ["BPE", "Unigram", "WordPiece", "VQ-VAE"]:
        comp = pf[pf["tokenizer"] == tok]["compression_ratio"]
        print(f"  {tok} compression: mean={comp.mean():.3f}, "
              f"std={comp.std():.3f}, range=[{comp.min():.3f}, {comp.max():.3f}]")

    print("\nDone! All figures saved to", PLOTS)


if __name__ == "__main__":
    main()
