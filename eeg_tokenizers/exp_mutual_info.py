"""
Experiment: Information-Theoretic Analysis.

Compute MI(tokens; labels), compression ratio, entropy rate for each tokenizer.
Plot Pareto frontier of compression vs classification accuracy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import (
    PLOTS_DIR, LOGS_DIR, DATASET_INFO, QUICK_N_SUBJECTS, MAX_SUBJECTS_FULL,
    DEFAULT_QUANT_METHOD, DEFAULT_N_BINS,
)
from .data_loading import load_dataset
from .quantization import quantize
from .tokenizers import TOKENIZER_REGISTRY
from .utils import get_logger, append_csv

logger = get_logger("exp_mutual_info")

MI_DIR = PLOTS_DIR / "mutual_info"
MI_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = LOGS_DIR / "exp_mutual_info_results.csv"


# ─── Information measures ────────────────────────────────────────────────────

def discrete_mi(token_seqs: list[list[int]], labels: np.ndarray,
                vocab_size: int) -> float:
    """
    Mutual information I(token_distribution; class) in nats.

    Computes MI between per-trial token histograms and class labels
    using sklearn.metrics.mutual_info_score on discretized histograms.
    """
    n_trials = len(labels)
    n_ch = max(1, len(token_seqs) // n_trials)

    # Build per-trial histogram (vectorized via np.bincount)
    histograms = np.zeros((n_trials, vocab_size), dtype=np.float64)
    for i, seq in enumerate(token_seqs):
        trial = i // n_ch
        arr = np.array(seq, dtype=np.int64)
        arr = arr[(arr >= 0) & (arr < vocab_size)]
        if len(arr) > 0:
            histograms[trial] += np.bincount(arr, minlength=vocab_size)

    # Normalize per trial
    row_sums = histograms.sum(axis=1, keepdims=True)
    histograms = histograms / (row_sums + 1e-10)

    # Compute MI using KNN estimator on continuous features
    # This gives MI(histogram_features; labels), a practical measure
    # of how much discriminative information the tokenizer preserves
    from sklearn.feature_selection import mutual_info_classif
    # Use only non-zero columns to speed up and improve estimate
    nonzero_cols = histograms.sum(axis=0) > 0
    if nonzero_cols.sum() == 0:
        return 0.0
    X = histograms[:, nonzero_cols]
    mi_per_feature = mutual_info_classif(X, labels, discrete_features=False,
                                          random_state=42, n_neighbors=3)
    # mutual_info_classif returns nats; convert to bits
    return float(mi_per_feature.sum()) / np.log(2)


def compression_ratio(original_lengths: list[int],
                      encoded_lengths: list[int]) -> float:
    """Mean compression ratio = original_len / encoded_len."""
    ratios = [o / max(e, 1) for o, e in zip(original_lengths, encoded_lengths)]
    return float(np.mean(ratios))


def entropy_rate(token_seqs: list[list[int]], vocab_size: int) -> float:
    """Shannon entropy rate H(tokens) in bits per token."""
    # Vectorized: flatten all sequences, single bincount
    all_tokens = np.concatenate([np.array(s, dtype=np.int64) for s in token_seqs if len(s) > 0])
    if len(all_tokens) == 0:
        return 0.0
    counts = np.bincount(all_tokens, minlength=vocab_size)
    probs = counts[counts > 0] / counts.sum()
    return float(-np.sum(probs * np.log2(probs)))


def perplexity(token_seqs: list[list[int]], vocab_size: int) -> float:
    """Perplexity = 2^H(tokens)."""
    h = entropy_rate(token_seqs, vocab_size)
    return float(2 ** h)


# ─── Plotting ────────────────────────────────────────────────────────────────

COLORS = {
    "BPE": "#2196F3", "Unigram": "#4CAF50", "WordPiece": "#FF9800",
    "RandomMerge": "#9E9E9E", "VQ-VAE": "#E91E63",
}


def plot_pareto(df: pd.DataFrame, ds_name: str) -> plt.Figure:
    """Scatter: compression ratio vs best kappa, highlight Pareto front."""
    fig, ax = plt.subplots(figsize=(7, 5))

    ds_data = df[df["dataset"] == ds_name]
    for tok in ds_data["tokenizer"].unique():
        sub = ds_data[ds_data["tokenizer"] == tok]
        ax.scatter(sub["compression_ratio"], sub["best_kappa"],
                   s=80, c=COLORS.get(tok, "#666"), label=tok,
                   edgecolors="black", linewidth=0.5, zorder=5)

    ax.set_xlabel("Compression Ratio (original / encoded length)")
    ax.set_ylabel("Cohen's kappa (best of LR/RF)")
    ax.set_title(f"Compression vs Accuracy: {ds_name}")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_mi_bars(df: pd.DataFrame) -> plt.Figure:
    """Grouped bar: MI per tokenizer per dataset."""
    datasets = df["dataset"].unique()
    tokenizers = df["tokenizer"].unique()

    fig, ax = plt.subplots(figsize=(10, 5))
    n_ds = len(datasets)
    n_tok = len(tokenizers)
    bar_w = 0.8 / n_tok
    x = np.arange(n_ds)

    for i, tok in enumerate(tokenizers):
        vals = []
        for ds in datasets:
            sub = df[(df["tokenizer"] == tok) & (df["dataset"] == ds)]
            vals.append(sub["mi_bits"].mean() if len(sub) > 0 else 0)
        ax.bar(x + i * bar_w, vals, bar_w, label=tok,
               color=COLORS.get(tok, "#666"), edgecolor="white")

    ax.set_xticks(x + bar_w * n_tok / 2)
    ax.set_xticklabels(datasets, rotation=15)
    ax.set_ylabel("MI (bits)")
    ax.set_title("Mutual Information: Tokens vs Labels")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_entropy_comparison(df: pd.DataFrame) -> plt.Figure:
    """Bar chart: entropy rate and perplexity per tokenizer."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    tokenizers = df["tokenizer"].unique()
    datasets = df["dataset"].unique()

    for i, tok in enumerate(tokenizers):
        entropies = []
        perplexities = []
        for ds in datasets:
            sub = df[(df["tokenizer"] == tok) & (df["dataset"] == ds)]
            if len(sub) > 0:
                entropies.append(sub["entropy_rate"].mean())
                perplexities.append(sub["perplexity"].mean())
        if entropies:
            ax1.bar(i, np.mean(entropies), color=COLORS.get(tok, "#666"),
                    edgecolor="white")
            ax2.bar(i, np.mean(perplexities), color=COLORS.get(tok, "#666"),
                    edgecolor="white")

    ax1.set_xticks(range(len(tokenizers)))
    ax1.set_xticklabels(tokenizers, rotation=15, fontsize=8)
    ax1.set_ylabel("Entropy (bits/token)")
    ax1.set_title("Token Entropy Rate")

    ax2.set_xticks(range(len(tokenizers)))
    ax2.set_xticklabels(tokenizers, rotation=15, fontsize=8)
    ax2.set_ylabel("Perplexity")
    ax2.set_title("Token Perplexity")

    fig.tight_layout()
    return fig


# ─── Main experiment ─────────────────────────────────────────────────────────

def run_mutual_info_analysis(datasets: list[str] | None = None,
                             tokenizer_names: list[str] | None = None,
                             vocab_size: int = 256,
                             quick: bool = True) -> pd.DataFrame:
    """Compute MI, compression, entropy for all tokenizers on all datasets."""
    if datasets is None:
        datasets = ["sleep_edf", "bci_iv_2a", "mental_arithmetic"]
    if tokenizer_names is None:
        tokenizer_names = ["BPE", "Unigram", "WordPiece", "RandomMerge"]

    n_subjects = QUICK_N_SUBJECTS if quick else MAX_SUBJECTS_FULL
    method = DEFAULT_QUANT_METHOD
    n_bins = DEFAULT_N_BINS

    # Load existing classification results for Pareto
    main_csv = LOGS_DIR / "tokenizer_comparison_results.csv"
    if main_csv.exists():
        main_df = pd.read_csv(main_csv)
    else:
        main_df = pd.DataFrame()

    all_rows = []

    for ds_name in datasets:
        info = DATASET_INFO[ds_name]
        subjects = list(range(1, (n_subjects or info["n_subjects"]) + 1))

        logger.info(f"Loading {ds_name}...")
        data = load_dataset(ds_name, subjects=subjects)
        all_epochs, all_labels = [], []
        for sid, sd in sorted(data.items()):
            all_epochs.append(sd["epochs"])
            all_labels.append(sd["labels"])
        # B24: truncate to min epoch length (PhysioNet MI varies)
        min_t = min(e.shape[2] for e in all_epochs)
        all_epochs = [e[:, :, :min_t] for e in all_epochs]
        epochs = np.concatenate(all_epochs)
        labels = np.concatenate(all_labels)

        n_trials, n_ch, n_time = epochs.shape
        flat = epochs.reshape(-1, n_time)
        codes, params = quantize(flat, method, n_bins, normalize=True)
        original_len = n_time

        for tok_name in tokenizer_names:
            if tok_name not in TOKENIZER_REGISTRY or TOKENIZER_REGISTRY[tok_name] is None:
                continue

            logger.info(f"  {tok_name} on {ds_name}...")
            tok_cls = TOKENIZER_REGISTRY[tok_name]
            tok = tok_cls()

            # Train
            train_seqs = [codes[i].tolist() for i in range(min(2000, len(codes)))]
            tok.train(train_seqs, vocab_size=vocab_size, base_vocab_size=n_bins)

            # Encode
            all_seqs = [codes[i].tolist() for i in range(len(codes))]
            encoded = tok.encode(all_seqs)

            V = tok.get_vocab_size()

            # MI
            mi = discrete_mi(encoded, labels, V)

            # Compression
            orig_lens = [len(s) for s in all_seqs]
            enc_lens = [len(s) for s in encoded]
            comp_ratio = compression_ratio(orig_lens, enc_lens)

            # Entropy
            ent = entropy_rate(encoded, V)
            perp = perplexity(encoded, V)

            # Best kappa from main results
            best_kappa = 0.0
            if len(main_df) > 0:
                match = main_df[(main_df["tokenizer"] == tok_name) &
                                (main_df["dataset"] == ds_name)]
                if len(match) > 0:
                    best_kappa = max(
                        match["lr_kappa"].max() if "lr_kappa" in match else 0,
                        match["rf_kappa"].max() if "rf_kappa" in match else 0,
                    )

            row = {
                "tokenizer": tok_name,
                "dataset": ds_name,
                "vocab_size": vocab_size,
                "mi_bits": round(mi, 4),
                "compression_ratio": round(comp_ratio, 2),
                "entropy_rate": round(ent, 4),
                "perplexity": round(perp, 2),
                "best_kappa": round(best_kappa, 4),
            }
            all_rows.append(row)
            append_csv(row, CSV_PATH)
            logger.info(f"    MI={mi:.3f}bits, CR={comp_ratio:.1f}x, "
                        f"H={ent:.2f}bits/tok, PPL={perp:.1f}")

    df = pd.DataFrame(all_rows)

    # Generate figures
    if len(df) > 0:
        fig_mi = plot_mi_bars(df)
        fig_mi.savefig(MI_DIR / "fig_mi_comparison.png", dpi=300)
        fig_mi.savefig(MI_DIR / "fig_mi_comparison.pdf")
        plt.close(fig_mi)

        fig_ent = plot_entropy_comparison(df)
        fig_ent.savefig(MI_DIR / "fig_entropy_comparison.png", dpi=300)
        fig_ent.savefig(MI_DIR / "fig_entropy_comparison.pdf")
        plt.close(fig_ent)

        for ds in df["dataset"].unique():
            fig_p = plot_pareto(df, ds)
            fig_p.savefig(MI_DIR / f"fig_pareto_{ds}.png", dpi=300)
            fig_p.savefig(MI_DIR / f"fig_pareto_{ds}.pdf")
            plt.close(fig_p)

        logger.info(f"Figures saved to {MI_DIR}")

    return df
