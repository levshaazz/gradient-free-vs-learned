"""
Experiment: Token Visualization.

Decode BPE/Unigram/WordPiece tokens back to amplitude waveform patterns.
Show top-K most frequent tokens, per-class frequency distributions,
and class-discriminative tokens.
"""
from __future__ import annotations

import numpy as np
import json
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
from .utils import get_logger

logger = get_logger("exp_token_vis")

VIS_DIR = PLOTS_DIR / "token_vis"
VIS_DIR.mkdir(parents=True, exist_ok=True)


# ─── Token decoding ─────────────────────────────────────────────────────────

def decode_token_to_base_seq(tokenizer, token_id: int) -> list[int]:
    """Decode token ID to list of base symbols, works for all tokenizer types."""
    name = tokenizer.name

    if name in ("BPE", "RandomMerge"):
        vocab = tokenizer._vocab
        return vocab.decode_token(token_id)
    elif name == "WordPiece":
        vocab = tokenizer._vocab
        # WordPieceVocab uses token_to_seq dict (no decode_token method)
        return vocab.token_to_seq.get(token_id, [token_id])
    elif name == "Unigram":
        if 0 <= token_id < len(tokenizer._pieces):
            return list(tokenizer._pieces[token_id])
        return [token_id]
    else:
        return [token_id]


def base_seq_to_waveform(base_seq: list[int], bin_centers: np.ndarray) -> np.ndarray:
    """Map base symbol sequence to continuous amplitude values."""
    clipped = np.clip(base_seq, 0, len(bin_centers) - 1)
    return bin_centers[clipped]


# ─── Token frequency analysis ───────────────────────────────────────────────

def compute_token_frequencies(encoded_seqs: list[list[int]], labels: np.ndarray,
                              n_classes: int) -> np.ndarray:
    """Per-class token frequency matrix (n_classes, max_token_id+1)."""
    max_id = max(max(s) for s in encoded_seqs if len(s) > 0) + 1
    freq = np.zeros((n_classes, max_id), dtype=np.float64)
    for seq, label in zip(encoded_seqs, labels):
        for tok in seq:
            freq[label, tok] += 1
    # Normalize per class
    row_sums = freq.sum(axis=1, keepdims=True)
    freq = freq / (row_sums + 1e-10)
    return freq


def find_discriminative_tokens(freq: np.ndarray, k: int = 10) -> list[int]:
    """Tokens with highest chi-squared statistic across classes."""
    # Expected frequency under uniform class distribution
    marginal = freq.mean(axis=0)
    chi2 = np.zeros(freq.shape[1])
    for c in range(freq.shape[0]):
        chi2 += (freq[c] - marginal) ** 2 / (marginal + 1e-10)
    return np.argsort(chi2)[-k:][::-1].tolist()


# ─── Plotting ────────────────────────────────────────────────────────────────

def plot_token_waveforms(waveforms: list[np.ndarray], token_ids: list[int],
                         tok_name: str, ds_name: str, freqs: list[float],
                         n_cols: int = 5) -> plt.Figure:
    """Grid of token waveform subplots."""
    n = len(waveforms)
    n_rows = (n + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 2.5, n_rows * 1.8))
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for i, (wf, tid, f) in enumerate(zip(waveforms, token_ids, freqs)):
        r, c = i // n_cols, i % n_cols
        ax = axes[r, c]
        ax.plot(wf, linewidth=1.5, color="#2196F3", marker="o", markersize=3)
        f_str = f"{f:.1%}" if f >= 0.005 else f"{f:.2%}"
        ax.set_title(f"Token {tid}\nlen={len(wf)}, f={f_str}", fontsize=7)
        if len(wf) > 1:
            margin = max(0.1, (wf.max() - wf.min()) * 0.2)
            ax.set_ylim(wf.min() - margin, wf.max() + margin)
        ax.set_xticks([])
        ax.tick_params(axis="y", labelsize=6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Hide empty subplots
    for i in range(n, n_rows * n_cols):
        axes[i // n_cols, i % n_cols].set_visible(False)

    fig.suptitle(f"Top-{n} Tokens: {tok_name} on {ds_name}", fontsize=11)
    fig.tight_layout()
    return fig


def plot_class_token_distribution(freq: np.ndarray, token_ids: list[int],
                                   class_names: list[str],
                                   tok_name: str, ds_name: str) -> plt.Figure:
    """Bar chart of token usage per class for discriminative tokens."""
    n_tok = len(token_ids)
    n_cls = len(class_names)
    fig, ax = plt.subplots(figsize=(max(8, n_tok * 0.8), 4))

    x = np.arange(n_tok)
    bar_w = 0.8 / n_cls
    colors = plt.cm.Set2(np.linspace(0, 1, n_cls))

    for ci, (cname, color) in enumerate(zip(class_names, colors)):
        vals = [freq[ci, tid] for tid in token_ids]
        ax.bar(x + ci * bar_w, vals, bar_w, label=cname, color=color, edgecolor="white")

    ax.set_xticks(x + bar_w * n_cls / 2)
    ax.set_xticklabels([f"T{tid}" for tid in token_ids], fontsize=7)
    ax.set_ylabel("Relative frequency")
    ax.set_title(f"Class-Discriminative Tokens: {tok_name} on {ds_name}")
    ax.legend(fontsize=7, ncol=min(n_cls, 4))
    fig.tight_layout()
    return fig


# ─── Main experiment ─────────────────────────────────────────────────────────

def run_token_visualization(datasets: list[str] | None = None,
                            tokenizer_names: list[str] | None = None,
                            vocab_size: int = 256,
                            quick: bool = True) -> None:
    """
    Generate token visualization for each tokenizer on each dataset.
    """
    if datasets is None:
        datasets = ["sleep_edf", "mental_arithmetic"]
    if tokenizer_names is None:
        tokenizer_names = ["BPE", "Unigram", "WordPiece"]

    n_subjects = QUICK_N_SUBJECTS if quick else MAX_SUBJECTS_FULL
    method = DEFAULT_QUANT_METHOD
    n_bins = DEFAULT_N_BINS
    stats = {}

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
        n_classes = len(np.unique(labels))
        class_names = [f"Class {i}" for i in range(n_classes)]
        if ds_name == "sleep_edf":
            class_names = ["Wake", "N1", "N2", "N3", "REM"]

        # Quantize
        flat = epochs.reshape(-1, epochs.shape[-1])
        codes, params = quantize(flat, method, n_bins, normalize=True)
        bin_centers = params.get("bin_centers", np.linspace(-3, 3, n_bins))

        for tok_name in tokenizer_names:
            if tok_name not in TOKENIZER_REGISTRY or TOKENIZER_REGISTRY[tok_name] is None:
                continue

            logger.info(f"  {tok_name} on {ds_name}...")
            tok_cls = TOKENIZER_REGISTRY[tok_name]
            tok = tok_cls()

            # Train tokenizer
            train_seqs = [codes[i].tolist() for i in range(min(2000, len(codes)))]
            tok.train(train_seqs, vocab_size=vocab_size, base_vocab_size=n_bins)

            # Encode all data
            all_seqs = [codes[i].tolist() for i in range(len(codes))]
            encoded = tok.encode(all_seqs)

            # Reshape encoded to per-trial (n_ch sequences per trial)
            n_trials, n_ch = epochs.shape[0], epochs.shape[1]
            # encoded has n_trials * n_ch sequences, we use all for frequency
            # but labels correspond to trials
            trial_labels = np.repeat(labels, n_ch)

            # Token frequencies
            freq = compute_token_frequencies(encoded, trial_labels, n_classes)

            # Find top-20 most frequent MERGED tokens (skip base tokens)
            all_tokens = [t for seq in encoded for t in seq]
            counter = Counter(all_tokens)
            total = len(all_tokens)

            # Build merged token candidates with their decoded lengths
            merged_candidates = []
            for tid, cnt in counter.items():
                if tid < n_bins:
                    continue  # skip base tokens (single points)
                base_seq = decode_token_to_base_seq(tok, tid)
                token_len = len(base_seq)
                merged_candidates.append((tid, cnt, token_len))

            if len(merged_candidates) < 5:
                # Fallback: include base tokens if very few merges
                for tid, cnt in counter.items():
                    if tid < n_bins:
                        merged_candidates.append((tid, cnt, 1))

            # Strategy: pick tokens that are both frequent AND long.
            # Sort by len * sqrt(freq) to favour interesting long patterns
            # over trivially frequent short merges.
            for i, (tid, cnt, tlen) in enumerate(merged_candidates):
                merged_candidates[i] = (tid, cnt, tlen,
                                        tlen * (cnt / total) ** 0.5)
            merged_candidates.sort(key=lambda x: -x[3])
            top_20 = [tid for tid, _, _, _ in merged_candidates[:20]]
            top_freqs = [counter[tid] / total for tid in top_20]

            # Decode tokens to waveforms
            waveforms = []
            for tid in top_20:
                base_seq = decode_token_to_base_seq(tok, tid)
                wf = base_seq_to_waveform(base_seq, bin_centers)
                waveforms.append(wf)

            # Plot token waveforms
            v_suffix = f"_V{vocab_size}" if vocab_size != 256 else ""
            fig = plot_token_waveforms(waveforms, top_20, tok_name, ds_name, top_freqs)
            out_path = VIS_DIR / f"top_tokens_{tok_name}_{ds_name}{v_suffix}.png"
            fig.savefig(out_path, dpi=300)
            fig.savefig(out_path.with_suffix(".pdf"))
            plt.close(fig)
            logger.info(f"    Saved {out_path}")

            # Find and plot discriminative tokens
            disc_tokens = find_discriminative_tokens(freq, k=10)
            fig2 = plot_class_token_distribution(
                freq, disc_tokens, class_names, tok_name, ds_name)
            out_path2 = VIS_DIR / f"class_tokens_{tok_name}_{ds_name}{v_suffix}.png"
            fig2.savefig(out_path2, dpi=300)
            fig2.savefig(out_path2.with_suffix(".pdf"))
            plt.close(fig2)
            logger.info(f"    Saved {out_path2}")

            # Stats
            token_lengths = [len(decode_token_to_base_seq(tok, tid))
                            for tid in range(n_bins, vocab_size)]
            stats[f"{tok_name}_{ds_name}"] = {
                "top_20_ids": top_20,
                "top_20_freqs": [round(f, 5) for f in top_freqs],
                "top_20_lengths": [len(wf) for wf in waveforms],
                "disc_token_ids": disc_tokens,
                "mean_token_length": round(float(np.mean(token_lengths)), 2),
                "max_token_length": int(np.max(token_lengths)),
                "vocab_size": vocab_size,
            }

    # Save stats
    stats_path = LOGS_DIR / f"token_vis_stats{v_suffix}.json" if vocab_size != 256 else LOGS_DIR / "token_vis_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    logger.info(f"Stats saved to {stats_path}")
