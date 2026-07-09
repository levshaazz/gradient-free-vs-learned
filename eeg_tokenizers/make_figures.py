"""
Generate publication-quality figures for the tokenizer comparison paper.

Usage:
    python -m eeg_tokenizers.make_figures
    python -m eeg_tokenizers.make_figures --csv results/logs/tokenizer_comparison_results.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path
from typing import Optional

from .config import PLOTS_DIR, LOGS_DIR, DATASET_INFO
from .statistics import bootstrap_ci, analyze_results
from .utils import get_logger

logger = get_logger("figures")

# ─── Style ────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})

# Consistent color palette
COLORS = {
    "BPE": "#2196F3",
    "Unigram": "#4CAF50",
    "WordPiece": "#FF9800",
    "RandomMerge": "#9E9E9E",
    "VQ-VAE": "#E91E63",
    "PSD": "#795548",
    "EEGNet": "#673AB7",
    "SSVEP_FFT": "#00BCD4",
}

HATCHES = {
    "BPE": "",
    "Unigram": "//",
    "WordPiece": "\\\\",
    "RandomMerge": "..",
    "VQ-VAE": "xx",
    "PSD": "--",
    "EEGNet": "++",
    "SSVEP_FFT": "oo",
}

# Tokenizer type labels
TYPE_MAP = {
    "BPE": "Gradient-free",
    "Unigram": "Gradient-free",
    "WordPiece": "Gradient-free",
    "RandomMerge": "Null baseline",
    "VQ-VAE": "Learned",
    "PSD": "Signal baseline",
    "EEGNet": "Neural baseline",
    "SSVEP_FFT": "Signal baseline",
}

DATASET_LABELS = {
    "sleep_edf": "Sleep-EDF\n(5-class)",
    "bci_iv_2a": "BCI-IV-2a\n(MI, 4-class)",
    "physionet_mi": "PhysioNet-MI\n(MI, 4-class)",
    "mental_arithmetic": "Mental Arith\n(2-class)",
    "epfl_p300": "P300\n(2-class)",
    "ssvep_nakanishi": "SSVEP\n(12-class)",
}


def _load_data(csv_path: Optional[Path] = None) -> pd.DataFrame:
    if csv_path is None:
        csv_path = LOGS_DIR / "tokenizer_comparison_results.csv"
    return pd.read_csv(csv_path)


# ─── Figure 1: Main comparison bar chart (kappa) ────────────────────────────

def fig_main_comparison(csv_path: Optional[Path] = None,
                        metric: str = "lr_kappa",
                        save: bool = True) -> plt.Figure:
    """
    Grouped bar chart: Cohen's kappa per tokenizer per dataset.
    Uses best of LR/RF per (tokenizer, dataset).
    """
    df = _load_data(csv_path)

    datasets = [d for d in DATASET_INFO.keys() if d in df["dataset"].unique()]
    tokenizers = [t for t in COLORS.keys() if t in df["tokenizer"].unique()]

    fig, ax = plt.subplots(figsize=(12, 5))

    n_ds = len(datasets)
    n_tok = len(tokenizers)
    bar_w = 0.8 / n_tok
    x = np.arange(n_ds)

    for i, tok in enumerate(tokenizers):
        means = []
        errs_lo = []
        errs_hi = []
        for ds in datasets:
            subset = df[(df["tokenizer"] == tok) & (df["dataset"] == ds)
                        & (df["log_transform"] == False)]
            if len(subset) == 0:
                means.append(0)
                errs_lo.append(0)
                errs_hi.append(0)
                continue
            # Best of LR and RF kappa
            lr_vals = subset["lr_kappa"].dropna().values
            rf_vals = subset["rf_kappa"].dropna().values
            if len(lr_vals) > 0 and len(rf_vals) > 0:
                best_vals = np.maximum(lr_vals, rf_vals)
            elif len(rf_vals) > 0:
                best_vals = rf_vals
            else:
                best_vals = lr_vals
            mean, ci_lo, ci_hi = bootstrap_ci(best_vals)
            means.append(mean)
            errs_lo.append(mean - ci_lo)
            errs_hi.append(ci_hi - mean)

        offsets = x + (i - n_tok / 2 + 0.5) * bar_w
        bars = ax.bar(offsets, means, bar_w * 0.9,
                       yerr=[errs_lo, errs_hi], capsize=2,
                       color=COLORS[tok], hatch=HATCHES[tok],
                       edgecolor="white", linewidth=0.5,
                       label=f"{tok} ({TYPE_MAP[tok]})")

    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABELS.get(d, d) for d in datasets])
    ax.set_ylabel("Cohen's κ (best of LR/RF)")
    ax.set_title("Tokenizer Comparison Across EEG Paradigms")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.set_ylim(bottom=-0.05)
    fig.tight_layout()

    if save:
        out = PLOTS_DIR / "fig1_main_comparison.png"
        fig.savefig(out)
        logger.info(f"Saved {out}")
        fig.savefig(PLOTS_DIR / "fig1_main_comparison.pdf")

    return fig


# ─── Figure 2: Gradient-free vs Learned scatter ─────────────────────────────

def fig_gf_vs_learned(csv_path: Optional[Path] = None,
                      save: bool = True) -> plt.Figure:
    """
    Scatter: gradient-free (BPE, Unigram, WordPiece) vs learned (VQ-VAE) kappa.
    One point per dataset, colored by paradigm type.
    """
    df = _load_data(csv_path)

    gf_toks = ["BPE", "Unigram", "WordPiece"]
    learned_tok = "VQ-VAE"

    fig, ax = plt.subplots(figsize=(5, 5))

    paradigm_colors = {
        "amplitude": "#2196F3",
        "frequency": "#E91E63",
    }
    amp_datasets = {"sleep_edf", "mental_arithmetic", "epfl_p300"}
    freq_datasets = {"bci_iv_2a", "physionet_mi", "ssvep_nakanishi"}

    # Human-readable short labels for annotations
    _SHORT_LABELS = {
        "sleep_edf": "sleep\nedf", "mental_arithmetic": "mental\narithmetic",
        "epfl_p300": "epfl\np300", "bci_iv_2a": "bci\niv 2a",
        "physionet_mi": "physionet", "ssvep_nakanishi": "ssvep\nnakanishi",
    }

    for ds in df["dataset"].unique():
        ds_data = df[df["dataset"] == ds]
        # Best gradient-free kappa: best V per tokenizer, then mean over seeds
        gf_kappas = []
        for tok in gf_toks:
            sub = ds_data[ds_data["tokenizer"] == tok]
            if len(sub) > 0:
                best_per_v = sub.groupby("vocab_size")[["lr_kappa", "rf_kappa"]].mean()
                best = best_per_v.max().max()
                gf_kappas.append(best)
        if not gf_kappas:
            continue
        gf_best = max(gf_kappas)

        # VQ-VAE kappa
        vq = ds_data[ds_data["tokenizer"] == learned_tok]
        if len(vq) == 0:
            continue
        vq_per_v = vq.groupby("vocab_size")[["lr_kappa", "rf_kappa"]].mean()
        vq_best = vq_per_v.max().max()

        ptype = "amplitude" if ds in amp_datasets else "frequency"
        ax.scatter(gf_best, vq_best, s=100, c=paradigm_colors[ptype],
                   edgecolors="black", linewidth=0.5, zorder=5)
        label = _SHORT_LABELS.get(ds, ds)
        ax.annotate(label, (gf_best, vq_best),
                    textcoords="offset points", xytext=(8, 4), fontsize=7)

    # Diagonal
    lims = [-0.1, max(0.8, ax.get_xlim()[1])]
    ax.plot(lims, lims, "k--", alpha=0.3, linewidth=0.8)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Best Gradient-Free κ (BPE / Unigram / WordPiece)")
    ax.set_ylabel("VQ-VAE κ (Learned)")
    ax.set_title("Gradient-Free vs Learned Tokenizers")
    ax.set_aspect("equal")

    # Legend
    handles = [
        mpatches.Patch(color=paradigm_colors["amplitude"], label="Amplitude-coded"),
        mpatches.Patch(color=paradigm_colors["frequency"], label="Frequency-coded"),
    ]
    ax.legend(handles=handles, loc="upper left")
    fig.tight_layout()

    if save:
        out = PLOTS_DIR / "fig2_gf_vs_learned.png"
        fig.savefig(out)
        logger.info(f"Saved {out}")
        fig.savefig(PLOTS_DIR / "fig2_gf_vs_learned.pdf")

    return fig


# ─── Figure 3: Compute time vs accuracy ─────────────────────────────────────

def fig_compute_tradeoff(csv_path: Optional[Path] = None,
                         save: bool = True) -> plt.Figure:
    """
    Bubble chart: mean time vs mean kappa, bubble size = n_datasets where method > chance.
    """
    df = _load_data(csv_path)

    fig, ax = plt.subplots(figsize=(8, 5))

    for tok in df["tokenizer"].unique():
        sub = df[df["tokenizer"] == tok]
        if len(sub) == 0:
            continue
        mean_time = sub["elapsed_s"].mean()
        best_kappa = max(sub["lr_kappa"].mean(), sub["rf_kappa"].mean())
        # Count datasets where kappa > 0.05
        n_good = 0
        for ds in sub["dataset"].unique():
            ds_sub = sub[sub["dataset"] == ds]
            k = max(ds_sub["lr_kappa"].mean(), ds_sub["rf_kappa"].mean())
            if k > 0.05:
                n_good += 1

        ax.scatter(mean_time, best_kappa,
                   s=max(50, n_good * 80),
                   c=COLORS.get(tok, "#666"),
                   edgecolors="black", linewidth=0.5,
                   alpha=0.8, zorder=5)
        ax.annotate(tok, (mean_time, best_kappa),
                    textcoords="offset points", xytext=(8, 4), fontsize=8)

    ax.set_xlabel("Mean compute time (s)")
    ax.set_ylabel("Mean Cohen's κ")
    ax.set_title("Compute-Accuracy Trade-off")
    ax.set_xscale("log")
    fig.tight_layout()

    if save:
        out = PLOTS_DIR / "fig3_compute_tradeoff.png"
        fig.savefig(out)
        logger.info(f"Saved {out}")
        fig.savefig(PLOTS_DIR / "fig3_compute_tradeoff.pdf")

    return fig


# ─── Figure 4: Heatmap of kappa across datasets ─────────────────────────────

def fig_heatmap(csv_path: Optional[Path] = None,
                save: bool = True) -> plt.Figure:
    """
    Heatmap: tokenizer × dataset, color = best kappa, annotated with values.
    """
    df = _load_data(csv_path)

    datasets = [d for d in DATASET_INFO.keys() if d in df["dataset"].unique()]
    tokenizers = [t for t in COLORS.keys() if t in df["tokenizer"].unique()]

    matrix = np.full((len(tokenizers), len(datasets)), np.nan)
    for i, tok in enumerate(tokenizers):
        for j, ds in enumerate(datasets):
            sub = df[(df["tokenizer"] == tok) & (df["dataset"] == ds)
                     & (df["log_transform"] == False)]
            if len(sub) > 0:
                matrix[i, j] = max(sub["lr_kappa"].mean(), sub["rf_kappa"].mean())

    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=-0.05, vmax=0.8)

    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels([DATASET_LABELS.get(d, d) for d in datasets], rotation=0)
    ax.set_yticks(range(len(tokenizers)))
    ax.set_yticklabels([f"{t} ({TYPE_MAP[t]})" for t in tokenizers])

    # Annotate cells
    for i in range(len(tokenizers)):
        for j in range(len(datasets)):
            v = matrix[i, j]
            if not np.isnan(v):
                color = "white" if v < 0.2 or v > 0.6 else "black"
                ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                        fontsize=8, color=color)

    plt.colorbar(im, ax=ax, label="Cohen's κ", shrink=0.8)
    ax.set_title("Cohen's κ: Tokenizer × Dataset")
    fig.tight_layout()

    if save:
        out = PLOTS_DIR / "fig4_heatmap.png"
        fig.savefig(out)
        logger.info(f"Saved {out}")
        fig.savefig(PLOTS_DIR / "fig4_heatmap.pdf")

    return fig


# ─── Figure 5: Paradigm dichotomy ───────────────────────────────────────────

def fig_paradigm_dichotomy(csv_path: Optional[Path] = None,
                           save: bool = True) -> plt.Figure:
    """
    Side-by-side: amplitude-coded vs frequency-coded datasets.
    Shows that tokenizers work on amplitude but fail on frequency.
    """
    df = _load_data(csv_path)

    amp_ds = ["sleep_edf", "mental_arithmetic", "epfl_p300"]
    freq_ds = ["bci_iv_2a", "physionet_mi", "ssvep_nakanishi"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

    tokenizers = [t for t in ["BPE", "Unigram", "WordPiece", "VQ-VAE", "PSD"]
                  if t in df["tokenizer"].unique()]

    def _plot_group(ax, ds_list, title):
        n_ds = len([d for d in ds_list if d in df["dataset"].unique()])
        n_tok = len(tokenizers)
        bar_w = 0.8 / n_tok
        x = np.arange(n_ds)
        ds_present = [d for d in ds_list if d in df["dataset"].unique()]

        for i, tok in enumerate(tokenizers):
            vals = []
            for ds in ds_present:
                sub = df[(df["tokenizer"] == tok) & (df["dataset"] == ds)
                         & (df["log_transform"] == False)]
                if len(sub) > 0:
                    vals.append(max(sub["lr_kappa"].mean(), sub["rf_kappa"].mean()))
                else:
                    vals.append(0)
            offsets = x + (i - n_tok / 2 + 0.5) * bar_w
            ax.bar(offsets, vals, bar_w * 0.9,
                   color=COLORS[tok], hatch=HATCHES[tok],
                   edgecolor="white", linewidth=0.5,
                   label=tok)

        ax.set_xticks(x)
        ax.set_xticklabels([DATASET_LABELS.get(d, d) for d in ds_present])
        ax.set_title(title)
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")

    _plot_group(ax1, amp_ds, "Amplitude-Coded Paradigms")
    _plot_group(ax2, freq_ds, "Frequency-Coded Paradigms")

    ax1.set_ylabel("Cohen's κ")
    ax2.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.suptitle("Amplitude vs Frequency Coding Dichotomy", fontsize=12, y=1.02)
    fig.tight_layout()

    if save:
        out = PLOTS_DIR / "fig5_paradigm_dichotomy.png"
        fig.savefig(out)
        logger.info(f"Saved {out}")
        fig.savefig(PLOTS_DIR / "fig5_paradigm_dichotomy.pdf")

    return fig


# ─── Figure 6: κ vs compression ratio ──────────────────────────────────────

def fig_kappa_vs_compression(save: bool = True) -> Optional[plt.Figure]:
    """Scatter: compression ratio vs kappa, colored by tokenizer."""
    perfold_path = LOGS_DIR / "per_fold_results.csv"
    if not perfold_path.exists():
        logger.info("Skipping fig6: per_fold_results.csv not found")
        return None

    df = pd.read_csv(perfold_path)
    main_df = _load_data()
    if "compression_ratio" not in df.columns:
        return None

    fig, ax = plt.subplots(figsize=(7, 5))
    tokenizers = [t for t in ["BPE", "Unigram", "WordPiece"] if t in df["tokenizer"].unique()]

    for tok in tokenizers:
        sub = df[(df["tokenizer"] == tok) & (df["compression_ratio"] > 0)]
        if len(sub) == 0:
            continue
        # Get per-dataset avg compression and kappa
        for ds in sub["dataset"].unique():
            ds_sub = sub[sub["dataset"] == ds]
            comp = ds_sub["compression_ratio"].mean()
            kappa = ds_sub["fold_kappa_rf"].mean()
            ax.scatter(comp, kappa, s=80, c=COLORS.get(tok, "#666"),
                       edgecolors="black", linewidth=0.5, zorder=5)
            ax.annotate(ds.replace("_", "\n"), (comp, kappa),
                        textcoords="offset points", xytext=(6, 3), fontsize=6)

    # Legend
    handles = [mpatches.Patch(color=COLORS[t], label=t) for t in tokenizers]
    ax.legend(handles=handles, loc="best", frameon=False)
    ax.set_xlabel("Compression Ratio")
    ax.set_ylabel("Cohen's κ (RF)")
    ax.set_title("Compression Ratio vs Classification Performance")
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    fig.tight_layout()

    if save:
        out = PLOTS_DIR / "fig6_kappa_vs_compression.png"
        fig.savefig(out)
        logger.info(f"Saved {out}")
        fig.savefig(PLOTS_DIR / "fig6_kappa_vs_compression.pdf")
    return fig


# ─── Figure 7: κ vs vocab_size curves ─────────────────────────────────────

def fig_kappa_vs_vocab(csv_path: Optional[Path] = None,
                       save: bool = True) -> Optional[plt.Figure]:
    """Line plot: kappa vs vocab_size for each tokenizer, faceted by dataset."""
    df = _load_data(csv_path)
    vocab_sizes = sorted(df[df["vocab_size"] > 0]["vocab_size"].unique())
    if len(vocab_sizes) < 2:
        logger.info("Skipping fig7: need ≥2 vocab sizes")
        return None

    tokenizers = [t for t in ["BPE", "Unigram", "WordPiece", "VQ-VAE"]
                  if t in df["tokenizer"].unique()]
    datasets = [d for d in DATASET_INFO.keys() if d in df["dataset"].unique()]

    n_ds = len(datasets)
    cols = min(3, n_ds)
    rows = (n_ds + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)

    for idx, ds in enumerate(datasets):
        ax = axes[idx // cols][idx % cols]
        for tok in tokenizers:
            vals = []
            for v in vocab_sizes:
                sub = df[(df["tokenizer"] == tok) & (df["dataset"] == ds) &
                         (df["vocab_size"] == v)]
                if len(sub) > 0:
                    vals.append(max(sub["lr_kappa"].mean(), sub["rf_kappa"].mean()))
                else:
                    vals.append(np.nan)
            ax.plot(vocab_sizes, vals, "o-", color=COLORS.get(tok, "#666"),
                    label=tok, markersize=5)
        ax.set_title(DATASET_LABELS.get(ds, ds))
        ax.set_xlabel("Vocab size")
        ax.set_ylabel("Cohen's κ")
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        if idx == 0:
            ax.legend(frameon=False, fontsize=7)

    # Hide unused axes
    for idx in range(n_ds, rows * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    fig.suptitle("Effect of Vocabulary Size on Classification", fontsize=12)
    fig.tight_layout()

    if save:
        out = PLOTS_DIR / "fig7_kappa_vs_vocab.png"
        fig.savefig(out)
        logger.info(f"Saved {out}")
        fig.savefig(PLOTS_DIR / "fig7_kappa_vs_vocab.pdf")
    return fig


# ─── Figure 8: log_transform effect ───────────────────────────────────────

def fig_log_transform_effect(csv_path: Optional[Path] = None,
                             save: bool = True) -> plt.Figure:
    """Paired scatter: raw kappa vs log kappa for LR, showing systematic gain."""
    df = _load_data(csv_path)
    tokenizers = [t for t in ["BPE", "Unigram", "WordPiece", "VQ-VAE"]
                  if t in df["tokenizer"].unique()]

    fig, ax = plt.subplots(figsize=(6, 6))

    for tok in tokenizers:
        for ds in df["dataset"].unique():
            raw = df[(df["tokenizer"] == tok) & (df["dataset"] == ds) &
                     (df["log_transform"] == False)]
            log = df[(df["tokenizer"] == tok) & (df["dataset"] == ds) &
                     (df["log_transform"] == True)]
            if len(raw) == 0 or len(log) == 0:
                continue
            raw_k = raw["lr_kappa"].mean()
            log_k = log["lr_kappa"].mean()
            ax.scatter(raw_k, log_k, s=60, c=COLORS.get(tok, "#666"),
                       edgecolors="black", linewidth=0.3, alpha=0.8)

    lims = [min(-0.1, ax.get_xlim()[0]), max(0.8, ax.get_xlim()[1])]
    ax.plot(lims, lims, "k--", alpha=0.3, linewidth=0.8)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("LR κ (raw histogram)")
    ax.set_ylabel("LR κ (log-transformed histogram)")
    ax.set_title("Effect of Log-Transform on LogReg")
    ax.set_aspect("equal")

    handles = [mpatches.Patch(color=COLORS[t], label=t) for t in tokenizers]
    ax.legend(handles=handles, loc="upper left", frameon=False)
    fig.tight_layout()

    if save:
        out = PLOTS_DIR / "fig8_log_transform.png"
        fig.savefig(out)
        logger.info(f"Saved {out}")
        fig.savefig(PLOTS_DIR / "fig8_log_transform.pdf")
    return fig


# ─── Figure 9: Compute cost vs accuracy Pareto ────────────────────────────

def fig_pareto(csv_path: Optional[Path] = None,
               save: bool = True) -> plt.Figure:
    """Pareto frontier: training time vs best kappa per tokenizer per dataset."""
    df = _load_data(csv_path)

    fig, ax = plt.subplots(figsize=(8, 5))

    for tok in df["tokenizer"].unique():
        for ds in df["dataset"].unique():
            sub = df[(df["tokenizer"] == tok) & (df["dataset"] == ds)
                     & (df["log_transform"] == False)]
            if len(sub) == 0:
                continue
            t = sub["elapsed_s"].mean()
            k = max(sub["lr_kappa"].mean(), sub["rf_kappa"].mean())
            ax.scatter(t, k, s=60, c=COLORS.get(tok, "#666"),
                       edgecolors="black", linewidth=0.3, alpha=0.7)

    handles = [mpatches.Patch(color=COLORS.get(t, "#666"), label=t)
               for t in df["tokenizer"].unique() if t in COLORS]
    ax.legend(handles=handles, loc="best", frameon=False, fontsize=7)
    ax.set_xlabel("Compute time (s)")
    ax.set_ylabel("Cohen's κ")
    ax.set_title("Compute Cost vs Classification Quality (per dataset)")
    ax.set_xscale("log")
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    fig.tight_layout()

    if save:
        out = PLOTS_DIR / "fig9_pareto.png"
        fig.savefig(out)
        logger.info(f"Saved {out}")
        fig.savefig(PLOTS_DIR / "fig9_pareto.pdf")
    return fig


# ─── Figure 10: Per-subject kappa heatmap ──────────────────────────────────

def fig_per_subject_heatmap(save: bool = True) -> Optional[plt.Figure]:
    """Heatmap: per-fold kappa (proxy for per-subject in LOSO)."""
    perfold_path = LOGS_DIR / "per_fold_results.csv"
    if not perfold_path.exists():
        logger.info("Skipping fig10: per_fold_results.csv not found")
        return None

    df = pd.read_csv(perfold_path)
    if len(df) == 0:
        return None

    # Pick one dataset (sleep_edf as most interesting)
    for target_ds in ["sleep_edf", "bci_iv_2a"]:
        ds_df = df[df["dataset"] == target_ds]
        if len(ds_df) > 0:
            break
    else:
        return None

    tokenizers = [t for t in ["BPE", "Unigram", "WordPiece", "VQ-VAE", "PSD", "EEGNet"]
                  if t in ds_df["tokenizer"].unique()]
    folds = sorted(ds_df["fold"].unique())

    matrix = np.full((len(tokenizers), len(folds)), np.nan)
    for i, tok in enumerate(tokenizers):
        for j, fold in enumerate(folds):
            sub = ds_df[(ds_df["tokenizer"] == tok) & (ds_df["fold"] == fold)]
            if len(sub) > 0:
                matrix[i, j] = sub["fold_kappa_rf"].mean()

    fig, ax = plt.subplots(figsize=(max(8, len(folds) * 0.6), 4))
    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=-0.1, vmax=0.8)

    ax.set_xticks(range(len(folds)))
    ax.set_xticklabels([f"Fold {f}" for f in folds], fontsize=7, rotation=45)
    ax.set_yticks(range(len(tokenizers)))
    ax.set_yticklabels(tokenizers)

    for i in range(len(tokenizers)):
        for j in range(len(folds)):
            v = matrix[i, j]
            if not np.isnan(v):
                color = "white" if v < 0.1 or v > 0.6 else "black"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=6, color=color)

    plt.colorbar(im, ax=ax, label="Cohen's κ (RF)", shrink=0.8)
    ax.set_title(f"Per-Fold κ: {target_ds}")
    fig.tight_layout()

    if save:
        out = PLOTS_DIR / "fig10_per_subject_heatmap.png"
        fig.savefig(out)
        logger.info(f"Saved {out}")
        fig.savefig(PLOTS_DIR / "fig10_per_subject_heatmap.pdf")
    return fig


# ─── Figure 11: V-curve (κ vs vocab_size by paradigm) ─────────────────────

def fig_vocab_sensitivity(csv_path: Optional[Path] = None,
                          save: bool = True) -> Optional[plt.Figure]:
    """2x3 subplot grid: best κ vs vocab_size per dataset, lines by tokenizer."""
    df = _load_data(csv_path)

    # Filter to rows with valid vocab_size
    df_v = df[df["vocab_size"] > 0].copy()
    vocab_sizes = sorted(df_v["vocab_size"].unique())
    if len(vocab_sizes) < 2:
        logger.warning("Skipping fig11: need >=2 vocab sizes, got %d", len(vocab_sizes))
        return None

    datasets = [d for d in DATASET_INFO.keys() if d in df_v["dataset"].unique()]
    tokenizers = [t for t in COLORS.keys() if t in df_v["tokenizer"].unique()]

    if not datasets or not tokenizers:
        logger.warning("Skipping fig11: no matching datasets or tokenizers")
        return None

    rows, cols = 2, 3
    fig, axes = plt.subplots(rows, cols, figsize=(15, 8), squeeze=False)

    for idx, ds in enumerate(datasets[:rows * cols]):
        ax = axes[idx // cols][idx % cols]
        for tok in tokenizers:
            kappas = []
            for v in vocab_sizes:
                sub = df_v[(df_v["tokenizer"] == tok) & (df_v["dataset"] == ds) &
                           (df_v["vocab_size"] == v)]
                if len(sub) > 0:
                    # Best κ: max of lr, rf, and log variants if available
                    k_candidates = []
                    for col in ["lr_kappa", "rf_kappa"]:
                        if col in sub.columns:
                            k_candidates.append(sub[col].mean())
                    if "log_lr_kappa" in sub.columns:
                        k_candidates.append(sub["log_lr_kappa"].mean())
                    if "log_rf_kappa" in sub.columns:
                        k_candidates.append(sub["log_rf_kappa"].mean())
                    kappas.append(max(k_candidates) if k_candidates else np.nan)
                else:
                    kappas.append(np.nan)
            ax.plot(vocab_sizes, kappas, "o-", color=COLORS.get(tok, "#666"),
                    label=tok, markersize=4, linewidth=1.5)
        ax.set_title(DATASET_LABELS.get(ds, ds), fontsize=9)
        ax.set_xlabel("Vocab size")
        ax.set_ylabel("Best κ")
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        if idx == 0:
            ax.legend(frameon=False, fontsize=7)

    # Hide unused axes
    for idx in range(len(datasets), rows * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    fig.suptitle("Vocabulary Size Sensitivity (κ vs V)", fontsize=12)
    fig.tight_layout()

    if save:
        out = PLOTS_DIR / "fig11_vocab_sensitivity.png"
        fig.savefig(out)
        logger.info(f"Saved {out}")
        fig.savefig(PLOTS_DIR / "fig11_vocab_sensitivity.pdf")
    return fig


# ─── Figure 12: Transfer directional heatmap ─────────────────────────────

def fig_transfer_heatmap(save: bool = True) -> Optional[plt.Figure]:
    """Heatmap of cross-dataset transfer: source × target, values = mean Δκ."""
    transfer_path = LOGS_DIR / "exp_transfer_results.csv"
    if not transfer_path.exists():
        logger.warning("Skipping fig12: exp_transfer_results.csv not found")
        return None

    df = pd.read_csv(transfer_path)
    if len(df) == 0:
        logger.warning("Skipping fig12: transfer results CSV is empty")
        return None

    # Filter to amplitude-coded datasets
    amp_datasets = ["sleep_edf", "mental_arithmetic", "epfl_p300"]
    # Normalise column names (CSV uses 'source'/'target'/'delta')
    col_map = {}
    if "source" in df.columns and "source_dataset" not in df.columns:
        col_map["source"] = "source_dataset"
    if "target" in df.columns and "target_dataset" not in df.columns:
        col_map["target"] = "target_dataset"
    if "delta" in df.columns and "delta_kappa" not in df.columns:
        col_map["delta"] = "delta_kappa"
    if col_map:
        df = df.rename(columns=col_map)

    df = df[df["source_dataset"].isin(amp_datasets) & df["target_dataset"].isin(amp_datasets)]
    if len(df) == 0:
        logger.warning("Skipping fig12: no amplitude-coded transfer results")
        return None

    if "delta_kappa" not in df.columns:
        logger.warning("Skipping fig12: delta_kappa column not found")
        return None

    # Pivot: mean delta_kappa across tokenizers
    pivot = df.groupby(["source_dataset", "target_dataset"])["delta_kappa"].mean().reset_index()
    pivot_table = pivot.pivot(index="source_dataset", columns="target_dataset", values="delta_kappa")

    # Reorder to match amp_datasets order
    present_ds = [d for d in amp_datasets if d in pivot_table.index]
    pivot_table = pivot_table.reindex(index=present_ds, columns=present_ds)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(pivot_table, cmap="RdYlGn", center=0, annot=True, fmt=".3f",
                linewidths=0.5, ax=ax, cbar_kws={"label": "Mean Δκ"})
    ax.set_xlabel("Target Dataset")
    ax.set_ylabel("Source Dataset")
    ax.set_title("Cross-Dataset Transfer (Amplitude-Coded)")
    fig.tight_layout()

    if save:
        out = PLOTS_DIR / "fig12_transfer_heatmap.png"
        fig.savefig(out)
        logger.info(f"Saved {out}")
        fig.savefig(PLOTS_DIR / "fig12_transfer_heatmap.pdf")
    return fig


# ─── Figure 13: Log-transform box plots ──────────────────────────────────

def fig_log_transform_box(csv_path: Optional[Path] = None,
                          save: bool = True) -> Optional[plt.Figure]:
    """Box plots of Δκ (log - raw) per dataset, split by classifier (LR vs RF)."""
    df = _load_data(csv_path)

    if "log_transform" not in df.columns:
        logger.warning("Skipping fig13: log_transform column not found")
        return None

    tokenizers = [t for t in COLORS.keys() if t in df["tokenizer"].unique()]
    datasets = [d for d in DATASET_INFO.keys() if d in df["dataset"].unique()]

    records = []
    for tok in tokenizers:
        for ds in datasets:
            for seed in df["seed"].unique():
                raw = df[(df["tokenizer"] == tok) & (df["dataset"] == ds) &
                         (df["log_transform"] == False) & (df["seed"] == seed)]
                log = df[(df["tokenizer"] == tok) & (df["dataset"] == ds) &
                         (df["log_transform"] == True) & (df["seed"] == seed)]
                if len(raw) == 0 or len(log) == 0:
                    continue
                # Match by vocab_size if present
                for _, raw_row in raw.iterrows():
                    match = log
                    if "vocab_size" in df.columns:
                        match = match[match["vocab_size"] == raw_row.get("vocab_size")]
                    if len(match) == 0:
                        continue
                    log_row = match.iloc[0]
                    for clf, raw_col, log_col in [("LR", "lr_kappa", "lr_kappa"),
                                                   ("RF", "rf_kappa", "rf_kappa")]:
                        if raw_col in raw_row and log_col in log_row:
                            delta = log_row[log_col] - raw_row[raw_col]
                            records.append({"dataset": ds, "classifier": clf,
                                            "delta_kappa": delta, "tokenizer": tok})

    if not records:
        logger.warning("Skipping fig13: no paired log/raw data found")
        return None

    rec_df = pd.DataFrame(records)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=rec_df, x="dataset", y="delta_kappa", hue="classifier",
                ax=ax, palette={"LR": "#2196F3", "RF": "#E91E63"})
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Dataset")
    ax.set_ylabel("Δκ (log − raw)")
    ax.set_title("Effect of Log-Transform on Classification (Δκ)")
    ax.set_xticklabels([DATASET_LABELS.get(d, d) for d in
                        rec_df["dataset"].unique()], rotation=0)
    ax.legend(title="Classifier", frameon=False)
    fig.tight_layout()

    if save:
        out = PLOTS_DIR / "fig13_log_transform_box.png"
        fig.savefig(out)
        logger.info(f"Saved {out}")
        fig.savefig(PLOTS_DIR / "fig13_log_transform_box.pdf")
    return fig


# ─── Figure 14: Compression vs accuracy Pareto ───────────────────────────

def fig_compression_pareto(save: bool = True) -> Optional[plt.Figure]:
    """Scatter with Pareto frontier: compression_ratio vs fold κ (RF)."""
    perfold_path = LOGS_DIR / "per_fold_results.csv"
    if not perfold_path.exists():
        logger.warning("Skipping fig14: per_fold_results.csv not found")
        return None

    df = pd.read_csv(perfold_path)
    if "compression_ratio" not in df.columns or "fold_kappa_rf" not in df.columns:
        logger.warning("Skipping fig14: required columns not found")
        return None

    df = df[df["compression_ratio"] > 0].copy()
    if len(df) == 0:
        logger.warning("Skipping fig14: no rows with compression_ratio > 0")
        return None

    fig, ax = plt.subplots(figsize=(8, 6))

    # Dataset markers
    ds_markers = {"sleep_edf": "o", "bci_iv_2a": "s", "physionet_mi": "^",
                  "mental_arithmetic": "D", "epfl_p300": "v", "ssvep_nakanishi": "P"}

    for tok in df["tokenizer"].unique():
        for ds in df["dataset"].unique():
            sub = df[(df["tokenizer"] == tok) & (df["dataset"] == ds)]
            if len(sub) == 0:
                continue
            ax.scatter(sub["compression_ratio"], sub["fold_kappa_rf"],
                       s=40, c=COLORS.get(tok, "#666"),
                       marker=ds_markers.get(ds, "o"),
                       alpha=0.6, edgecolors="none")

    # Pareto frontier (upper envelope)
    all_comp = df["compression_ratio"].values
    all_kappa = df["fold_kappa_rf"].values
    # Sort by compression_ratio
    order = np.argsort(all_comp)
    comp_sorted = all_comp[order]
    kappa_sorted = all_kappa[order]
    # Build Pareto front: keep point if its kappa >= max kappa of all points with lower comp
    pareto_comp = []
    pareto_kappa = []
    max_k = -np.inf
    for c, k in zip(comp_sorted, kappa_sorted):
        if k >= max_k:
            pareto_comp.append(c)
            pareto_kappa.append(k)
            max_k = k
    if len(pareto_comp) > 1:
        ax.plot(pareto_comp, pareto_kappa, "k--", linewidth=1.2, alpha=0.5,
                label="Pareto frontier")

    # Legends
    tok_handles = [mpatches.Patch(color=COLORS.get(t, "#666"), label=t)
                   for t in df["tokenizer"].unique() if t in COLORS]
    ds_handles = [plt.Line2D([0], [0], marker=ds_markers.get(d, "o"),
                              color="gray", markerfacecolor="gray",
                              markersize=6, linestyle="None",
                              label=DATASET_LABELS.get(d, d).replace("\n", " "))
                  for d in df["dataset"].unique()]
    leg1 = ax.legend(handles=tok_handles, loc="upper left", frameon=False,
                     fontsize=7, title="Tokenizer")
    ax.add_artist(leg1)
    ax.legend(handles=ds_handles, loc="lower right", frameon=False,
              fontsize=6, title="Dataset")

    ax.set_xlabel("Compression Ratio")
    ax.set_ylabel("Cohen's κ (RF)")
    ax.set_title("Compression vs Accuracy — Pareto Frontier")
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    fig.tight_layout()

    if save:
        out = PLOTS_DIR / "fig14_compression_pareto.png"
        fig.savefig(out)
        logger.info(f"Saved {out}")
        fig.savefig(PLOTS_DIR / "fig14_compression_pareto.pdf")
    return fig


# ─── Figure 15: Per-subject violin plots ─────────────────────────────────

def fig_per_subject_violin(save: bool = True) -> Optional[plt.Figure]:
    """Violin (or bar) plots of per-fold κ by tokenizer for the dataset with most folds."""
    perfold_path = LOGS_DIR / "per_fold_results.csv"
    if not perfold_path.exists():
        logger.warning("Skipping fig15: per_fold_results.csv not found")
        return None

    df = pd.read_csv(perfold_path)
    if "fold_kappa_rf" not in df.columns:
        logger.warning("Skipping fig15: fold_kappa_rf column not found")
        return None

    # Pick dataset with most folds (prefer sleep_edf)
    fold_counts = df.groupby("dataset")["fold"].nunique()
    if "sleep_edf" in fold_counts.index and fold_counts["sleep_edf"] >= 3:
        target_ds = "sleep_edf"
    else:
        target_ds = fold_counts.idxmax()

    ds_df = df[df["dataset"] == target_ds].copy()
    if len(ds_df) == 0:
        logger.warning("Skipping fig15: no data for %s", target_ds)
        return None

    tokenizers = [t for t in COLORS.keys() if t in ds_df["tokenizer"].unique()]
    if not tokenizers:
        logger.warning("Skipping fig15: no known tokenizers in data")
        return None

    ds_df = ds_df[ds_df["tokenizer"].isin(tokenizers)]

    fig, ax = plt.subplots(figsize=(10, 5))

    n_folds = ds_df["fold"].nunique()
    # Use violin if enough data points, else fall back to bar
    if n_folds >= 5 and len(ds_df) >= 20:
        sns.violinplot(data=ds_df, x="fold", y="fold_kappa_rf", hue="tokenizer",
                       ax=ax, palette={t: COLORS[t] for t in tokenizers},
                       inner="point", cut=0, scale="width")
    else:
        sns.barplot(data=ds_df, x="fold", y="fold_kappa_rf", hue="tokenizer",
                    ax=ax, palette={t: COLORS[t] for t in tokenizers})

    ax.set_xlabel("Fold (Subject)")
    ax.set_ylabel("Cohen's κ (RF)")
    ax.set_title(f"Per-Subject Performance — {DATASET_LABELS.get(target_ds, target_ds).replace(chr(10), ' ')}")
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=7)
    fig.tight_layout()

    if save:
        out = PLOTS_DIR / "fig15_per_subject_violin.png"
        fig.savefig(out)
        logger.info(f"Saved {out}")
        fig.savefig(PLOTS_DIR / "fig15_per_subject_violin.pdf")
    return fig


# ─── Figure 16: MI vs κ scatter ──────────────────────────────────────────

def fig_mi_vs_kappa(save: bool = True) -> Optional[plt.Figure]:
    """Scatter: mutual information (bits) vs best κ, with linear fit + R²."""
    mi_path = LOGS_DIR / "exp_mutual_info_results.csv"
    if not mi_path.exists():
        logger.warning("Skipping fig16: exp_mutual_info_results.csv not found")
        return None

    mi_df = pd.read_csv(mi_path)
    main_df = _load_data()

    if len(mi_df) == 0 or len(main_df) == 0:
        logger.warning("Skipping fig16: empty MI or main results")
        return None

    # Determine MI column name
    mi_col = None
    for candidate in ["mutual_information", "mi_bits", "MI", "mi"]:
        if candidate in mi_df.columns:
            mi_col = candidate
            break
    if mi_col is None:
        logger.warning("Skipping fig16: no MI column found in %s", list(mi_df.columns))
        return None

    # Best κ per (tokenizer, dataset) from main results
    best_kappa = {}
    for (tok, ds), grp in main_df.groupby(["tokenizer", "dataset"]):
        k_candidates = [grp["lr_kappa"].mean(), grp["rf_kappa"].mean()]
        best_kappa[(tok, ds)] = max(k_candidates)

    # Match
    records = []
    for _, row in mi_df.iterrows():
        tok = row.get("tokenizer")
        ds = row.get("dataset")
        mi_val = row.get(mi_col)
        if pd.isna(mi_val):
            continue
        key = (tok, ds)
        if key in best_kappa:
            records.append({"tokenizer": tok, "dataset": ds,
                            "mi": float(mi_val), "kappa": best_kappa[key]})

    if not records:
        logger.warning("Skipping fig16: no matching MI/kappa pairs")
        return None

    rec_df = pd.DataFrame(records)

    fig, ax = plt.subplots(figsize=(7, 5))

    for tok in rec_df["tokenizer"].unique():
        sub = rec_df[rec_df["tokenizer"] == tok]
        ax.scatter(sub["mi"], sub["kappa"], s=70, c=COLORS.get(tok, "#666"),
                   edgecolors="black", linewidth=0.3, label=tok, zorder=5)

    # Linear fit
    x = rec_df["mi"].values
    y = rec_df["kappa"].values
    if len(x) >= 3:
        coeffs = np.polyfit(x, y, 1)
        y_hat = np.polyval(coeffs, x)
        ss_res = np.sum((y - y_hat) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        x_line = np.linspace(x.min(), x.max(), 100)
        ax.plot(x_line, np.polyval(coeffs, x_line), "k--", linewidth=1, alpha=0.5)
        ax.annotate(f"R² = {r2:.3f}", xy=(0.05, 0.95), xycoords="axes fraction",
                    fontsize=9, ha="left", va="top",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    ax.set_xlabel("Mutual Information (bits)")
    ax.set_ylabel("Best Cohen's κ")
    ax.set_title("Mutual Information vs Classification Performance")
    ax.legend(frameon=False, fontsize=7)
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    fig.tight_layout()

    if save:
        out = PLOTS_DIR / "fig16_mi_vs_kappa.png"
        fig.savefig(out)
        logger.info(f"Saved {out}")
        fig.savefig(PLOTS_DIR / "fig16_mi_vs_kappa.pdf")
    return fig


# ─── Figure 17: Friedman rankings with CI ────────────────────────────────

def fig_friedman_ranks(csv_path: Optional[Path] = None,
                       save: bool = True) -> Optional[plt.Figure]:
    """Horizontal bar chart: mean rank per tokenizer with bootstrap 95% CI."""
    df = _load_data(csv_path)

    datasets = [d for d in DATASET_INFO.keys() if d in df["dataset"].unique()]
    tokenizers = [t for t in COLORS.keys() if t in df["tokenizer"].unique()]

    if len(datasets) < 2 or len(tokenizers) < 2:
        logger.warning("Skipping fig17: need >=2 datasets and >=2 tokenizers")
        return None

    # Best κ per (tokenizer, dataset)
    best_matrix = {}  # {ds: {tok: kappa}}
    for ds in datasets:
        best_matrix[ds] = {}
        for tok in tokenizers:
            sub = df[(df["tokenizer"] == tok) & (df["dataset"] == ds)
                     & (df["log_transform"] == False)]
            if len(sub) > 0:
                best_matrix[ds][tok] = max(sub["lr_kappa"].mean(),
                                           sub["rf_kappa"].mean())
            else:
                best_matrix[ds][tok] = np.nan

    # Rank per dataset (lower is better; NaN gets worst rank)
    rank_matrix = []  # list of dicts {tok: rank}
    for ds in datasets:
        kappas = best_matrix[ds]
        valid = {t: k for t, k in kappas.items() if not np.isnan(k)}
        sorted_toks = sorted(valid.keys(), key=lambda t: -valid[t])
        ranks = {}
        for r, t in enumerate(sorted_toks, 1):
            ranks[t] = r
        # NaN tokenizers get worst rank
        for t in tokenizers:
            if t not in ranks:
                ranks[t] = len(tokenizers)
        rank_matrix.append(ranks)

    # Bootstrap CI for mean rank
    mean_ranks = {}
    ci_lo = {}
    ci_hi = {}
    for tok in tokenizers:
        tok_ranks = np.array([rm[tok] for rm in rank_matrix])
        mean_ranks[tok] = tok_ranks.mean()
        # Bootstrap
        rng = np.random.RandomState(42)
        n_boot = 1000
        boot_means = []
        for _ in range(n_boot):
            idx = rng.choice(len(tok_ranks), size=len(tok_ranks), replace=True)
            boot_means.append(tok_ranks[idx].mean())
        boot_means = np.array(boot_means)
        ci_lo[tok] = np.percentile(boot_means, 2.5)
        ci_hi[tok] = np.percentile(boot_means, 97.5)

    # Sort by mean rank (best first)
    sorted_toks = sorted(tokenizers, key=lambda t: mean_ranks[t])

    fig, ax = plt.subplots(figsize=(8, max(4, len(sorted_toks) * 0.5)))

    y_pos = np.arange(len(sorted_toks))
    bars_vals = [mean_ranks[t] for t in sorted_toks]
    errs = [[mean_ranks[t] - ci_lo[t] for t in sorted_toks],
            [ci_hi[t] - mean_ranks[t] for t in sorted_toks]]
    bar_colors = [COLORS.get(t, "#666") for t in sorted_toks]

    ax.barh(y_pos, bars_vals, xerr=errs, capsize=4,
            color=bar_colors, edgecolor="white", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{t} ({TYPE_MAP.get(t, '')})" for t in sorted_toks])
    ax.set_xlabel("Mean Rank (lower = better)")
    ax.set_title("Friedman Rankings Across Datasets (with 95% Bootstrap CI)")
    ax.invert_xaxis()  # Lower rank on the right (better)
    fig.tight_layout()

    if save:
        out = PLOTS_DIR / "fig17_friedman_ranks.png"
        fig.savefig(out)
        logger.info(f"Saved {out}")
        fig.savefig(PLOTS_DIR / "fig17_friedman_ranks.pdf")
    return fig


# ─── Figure 18: Vocab utilization stacked bars ───────────────────────────

def fig_vocab_utilization(save: bool = True) -> Optional[plt.Figure]:
    """Bar chart of mean vocab utilization per tokenizer, grouped by dataset."""
    perfold_path = LOGS_DIR / "per_fold_results.csv"
    if not perfold_path.exists():
        logger.warning("Skipping fig18: per_fold_results.csv not found")
        return None

    df = pd.read_csv(perfold_path)
    if "vocab_utilization" not in df.columns:
        logger.warning("Skipping fig18: vocab_utilization column not found")
        return None

    df = df[df["vocab_utilization"] > 0].copy()
    if len(df) == 0:
        logger.warning("Skipping fig18: no rows with vocab_utilization > 0")
        return None

    tokenizers = [t for t in COLORS.keys() if t in df["tokenizer"].unique()]
    datasets = [d for d in DATASET_INFO.keys() if d in df["dataset"].unique()]

    if not tokenizers or not datasets:
        logger.warning("Skipping fig18: no known tokenizers or datasets")
        return None

    # Compute mean utilization per (tokenizer, dataset)
    agg = df.groupby(["tokenizer", "dataset"])["vocab_utilization"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(max(8, len(tokenizers) * 1.5), 5))

    n_tok = len(tokenizers)
    n_ds = len(datasets)
    bar_w = 0.8 / n_ds
    x = np.arange(n_tok)

    # Color gradient: green (high) to red (low)
    cmap = plt.cm.RdYlGn

    for j, ds in enumerate(datasets):
        vals = []
        colors = []
        for tok in tokenizers:
            sub = agg[(agg["tokenizer"] == tok) & (agg["dataset"] == ds)]
            if len(sub) > 0:
                v = sub["vocab_utilization"].values[0]
            else:
                v = 0
            vals.append(v)
            colors.append(cmap(v))  # v should be 0-1 for utilization fraction

        offsets = x + (j - n_ds / 2 + 0.5) * bar_w
        ax.bar(offsets, vals, bar_w * 0.9, color=colors,
               edgecolor="white", linewidth=0.5,
               label=DATASET_LABELS.get(ds, ds).replace("\n", " "))

    ax.set_xticks(x)
    ax.set_xticklabels(tokenizers, rotation=30, ha="right")
    ax.set_ylabel("Mean Vocab Utilization")
    ax.set_title("Vocabulary Utilization by Tokenizer and Dataset")
    ax.set_ylim(0, max(1.05, ax.get_ylim()[1]))
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=7)

    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Utilization", shrink=0.6, pad=0.15)

    fig.tight_layout()

    if save:
        out = PLOTS_DIR / "fig18_vocab_utilization.png"
        fig.savefig(out)
        logger.info(f"Saved {out}")
        fig.savefig(PLOTS_DIR / "fig18_vocab_utilization.pdf")
    return fig


# ─── Main entry point ───────────────────────────────────────────────────────

def make_all_figures(csv_path: Optional[Path] = None):
    """Generate all figures and summary statistics."""
    logger.info("Generating figures...")

    # Summary CSV with bootstrap CIs
    summary = analyze_results(csv_path)
    print("\n=== Summary (best kappa per tokenizer x dataset) ===")
    cols = ["tokenizer", "dataset", "best_kappa", "best_classifier",
            "lr_kappa_mean", "lr_kappa_ci_lo", "lr_kappa_ci_hi"]
    available_cols = [c for c in cols if c in summary.columns]
    print(summary[available_cols].to_string(index=False))

    # Figures
    fig_main_comparison(csv_path)
    fig_gf_vs_learned(csv_path)
    fig_compute_tradeoff(csv_path)
    fig_heatmap(csv_path)
    fig_paradigm_dichotomy(csv_path)
    fig_kappa_vs_compression()
    fig_kappa_vs_vocab(csv_path)
    fig_log_transform_effect(csv_path)
    fig_pareto(csv_path)
    fig_per_subject_heatmap()

    # Figures 11-18
    try:
        fig_vocab_sensitivity(csv_path)
    except Exception as e:
        logger.warning("fig11 failed: %s", e)

    try:
        fig_transfer_heatmap()
    except Exception as e:
        logger.warning("fig12 failed: %s", e)

    try:
        fig_log_transform_box(csv_path)
    except Exception as e:
        logger.warning("fig13 failed: %s", e)

    try:
        fig_compression_pareto()
    except Exception as e:
        logger.warning("fig14 failed: %s", e)

    try:
        fig_per_subject_violin()
    except Exception as e:
        logger.warning("fig15 failed: %s", e)

    try:
        fig_mi_vs_kappa()
    except Exception as e:
        logger.warning("fig16 failed: %s", e)

    try:
        fig_friedman_ranks(csv_path)
    except Exception as e:
        logger.warning("fig17 failed: %s", e)

    try:
        fig_vocab_utilization()
    except Exception as e:
        logger.warning("fig18 failed: %s", e)

    plt.close("all")
    logger.info(f"All figures saved to {PLOTS_DIR}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()
    make_all_figures(args.csv)
