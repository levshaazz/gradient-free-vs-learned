"""
Experiment: Cross-Dataset Transfer.

Train tokenizer vocabulary on dataset A, apply to dataset B.
Tests whether amplitude-coded vocabularies are transferable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import (
    PLOTS_DIR, LOGS_DIR, DATASET_INFO, QUICK_N_SUBJECTS, MAX_SUBJECTS_FULL,
    DEFAULT_QUANT_METHOD, DEFAULT_N_BINS, LOGREG_C, LOGREG_MAX_ITER,
    LOGREG_SOLVER, LOGREG_CLASS_WEIGHT, LOGREG_TOL,
)
from .data_loading import load_dataset
from .quantization import quantize
from .tokenizers import TOKENIZER_REGISTRY
from .utils import get_logger, append_csv

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score

logger = get_logger("exp_transfer")

TRANSFER_DIR = PLOTS_DIR / "transfer"
TRANSFER_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = LOGS_DIR / "exp_transfer_results.csv"

# Transfer groups
AMPLITUDE_DATASETS = ["sleep_edf", "mental_arithmetic", "epfl_p300"]
FREQUENCY_DATASETS = ["bci_iv_2a", "physionet_mi"]


# ─── Core functions ──────────────────────────────────────────────────────────

def _load_and_quantize(ds_name: str, n_subjects: int | None,
                       method: str, n_bins: int):
    """Load dataset, stack, quantize. Returns epochs, labels, groups, codes, params."""
    info = DATASET_INFO[ds_name]
    subjects = list(range(1, (n_subjects or info["n_subjects"]) + 1))
    data = load_dataset(ds_name, subjects=subjects)
    all_ep, all_lab, all_grp = [], [], []
    for sid, sd in sorted(data.items()):
        all_ep.append(sd["epochs"])
        all_lab.append(sd["labels"])
        all_grp.append(np.full(len(sd["labels"]), sid))
    # B24: truncate to min epoch length (PhysioNet MI varies)
    min_t = min(e.shape[2] for e in all_ep)
    all_ep = [e[:, :, :min_t] for e in all_ep]
    epochs = np.concatenate(all_ep)
    labels = np.concatenate(all_lab)
    groups = np.concatenate(all_grp)
    flat = epochs.reshape(-1, epochs.shape[-1])
    codes, params = quantize(flat, method, n_bins, normalize=True)
    return epochs, labels, groups, codes, params


def _train_tokenizer(tok_cls, codes, vocab_size, n_bins, max_seqs=2000):
    """Train tokenizer on quantized codes."""
    tok = tok_cls()
    seqs = [codes[i].tolist() for i in range(min(max_seqs, len(codes)))]
    tok.train(seqs, vocab_size=vocab_size, base_vocab_size=n_bins)
    return tok


def _evaluate_tokenizer(tok, epochs, labels, method, n_bins, groups=None):
    """Compute histogram features and classify with LogReg. Returns kappa.

    If groups (subject IDs) are provided, does a subject-aware 70/30 split
    to avoid leaking within-subject correlations across train/test.
    """
    n = len(labels)
    rng = np.random.RandomState(42)

    if groups is not None:
        # Subject-aware split: assign ~70% of unique subjects to train
        unique_subj = np.unique(groups)
        rng.shuffle(unique_subj)
        split_s = max(1, int(0.7 * len(unique_subj)))
        train_subj = set(unique_subj[:split_s])
        train_mask = np.array([g in train_subj for g in groups])
        tr = np.where(train_mask)[0]
        te = np.where(~train_mask)[0]
    else:
        # Fallback: random trial-level split
        perm = rng.permutation(n)
        split = int(0.7 * n)
        tr, te = perm[:split], perm[split:]

    if len(tr) == 0 or len(te) == 0:
        return 0.0, 0.0

    # B9 fix: precompute quantization on train only, apply to test via
    # precomputed_codes to prevent adaptive bin-edge leakage.
    n_time = epochs.shape[-1]
    flat_tr = epochs[tr].reshape(-1, n_time)
    codes_tr, _ = quantize(flat_tr, method, n_bins, normalize=True)
    flat_te = epochs[te].reshape(-1, n_time)
    codes_te, _ = quantize(flat_te, method, n_bins, normalize=True)

    hist_tr = tok.histograms(epochs[tr], method, n_bins, precomputed_codes=codes_tr)
    hist_te = tok.histograms(epochs[te], method, n_bins, precomputed_codes=codes_te)

    clf = LogisticRegression(
        max_iter=LOGREG_MAX_ITER, C=LOGREG_C, solver=LOGREG_SOLVER,
        class_weight=LOGREG_CLASS_WEIGHT, tol=LOGREG_TOL,
    )
    clf.fit(hist_tr, labels[tr])
    y_pred = clf.predict(hist_te)
    kappa = cohen_kappa_score(labels[te], y_pred)
    bal_acc = balanced_accuracy_score(labels[te], y_pred)
    return float(kappa), float(bal_acc)


# ─── Plotting ────────────────────────────────────────────────────────────────

def plot_transfer_matrix(df: pd.DataFrame, tok_name: str) -> plt.Figure:
    """Heatmap: source × target kappa for a specific tokenizer."""
    sub = df[df["tokenizer"] == tok_name]
    sources = sorted(sub["source"].unique())
    targets = sorted(sub["target"].unique())

    matrix = np.full((len(sources), len(targets)), np.nan)
    for i, src in enumerate(sources):
        for j, tgt in enumerate(targets):
            row = sub[(sub["source"] == src) & (sub["target"] == tgt)]
            if len(row) > 0:
                matrix[i, j] = row["transfer_kappa"].values[0]

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=-0.05, vmax=0.8)
    ax.set_xticks(range(len(targets)))
    ax.set_xticklabels(targets, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(sources)))
    ax.set_yticklabels(sources, fontsize=8)
    ax.set_xlabel("Target dataset")
    ax.set_ylabel("Source dataset (vocabulary trained on)")

    for i in range(len(sources)):
        for j in range(len(targets)):
            v = matrix[i, j]
            if not np.isnan(v):
                color = "white" if v < 0.1 or v > 0.5 else "black"
                ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                        fontsize=8, color=color)

    plt.colorbar(im, ax=ax, label="Cohen's kappa", shrink=0.8)
    ax.set_title(f"Transfer Matrix: {tok_name}")
    fig.tight_layout()
    return fig


def plot_transfer_vs_indomain(df: pd.DataFrame) -> plt.Figure:
    """Scatter: transfer kappa vs in-domain kappa."""
    fig, ax = plt.subplots(figsize=(6, 6))

    colors = {"BPE": "#2196F3", "Unigram": "#4CAF50", "WordPiece": "#FF9800"}

    for tok in df["tokenizer"].unique():
        sub = df[(df["tokenizer"] == tok) & (df["source"] != df["target"])]
        if len(sub) == 0:
            continue
        ax.scatter(sub["indomain_kappa"], sub["transfer_kappa"],
                   s=60, c=colors.get(tok, "#666"), label=tok,
                   edgecolors="black", linewidth=0.5, alpha=0.8)

    lims = [-0.1, max(0.8, ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, "k--", alpha=0.3, linewidth=0.8)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("In-domain kappa")
    ax.set_ylabel("Transfer kappa")
    ax.set_title("Transfer vs In-Domain Performance")
    ax.set_aspect("equal")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


# ─── Main experiment ─────────────────────────────────────────────────────────

def run_transfer_experiment(tokenizer_names: list[str] | None = None,
                            vocab_size: int = 256,
                            quick: bool = True) -> pd.DataFrame:
    """Run cross-dataset transfer for all tokenizer × source × target pairs."""
    if tokenizer_names is None:
        tokenizer_names = ["BPE", "Unigram", "WordPiece"]

    n_subjects = QUICK_N_SUBJECTS if quick else MAX_SUBJECTS_FULL
    method = DEFAULT_QUANT_METHOD
    n_bins = DEFAULT_N_BINS

    # Load and cache all datasets
    dataset_cache = {}
    all_datasets = list(set(AMPLITUDE_DATASETS + FREQUENCY_DATASETS))
    # Filter to available datasets
    available = [d for d in all_datasets if d in DATASET_INFO]

    for ds in available:
        logger.info(f"Loading {ds}...")
        ep, lab, grp, codes, params = _load_and_quantize(ds, n_subjects, method, n_bins)
        dataset_cache[ds] = (ep, lab, grp, codes, params)

    all_rows = []

    # O12: Pre-train ALL tokenizers for ALL datasets before the transfer loop.
    # This avoids redundant training: each (tok_name, ds_name) is trained once
    # and reused as both source tokenizer and in-domain baseline.
    tokenizer_cache = {}  # (tok_name, ds_name) → trained tokenizer
    valid_tok_names = []
    for tok_name in tokenizer_names:
        if tok_name not in TOKENIZER_REGISTRY or TOKENIZER_REGISTRY[tok_name] is None:
            continue
        valid_tok_names.append(tok_name)
        tok_cls = TOKENIZER_REGISTRY[tok_name]
        for ds_name in available:
            _, _, _, codes, _ = dataset_cache[ds_name]
            logger.info(f"Pre-training {tok_name} on {ds_name}...")
            tokenizer_cache[(tok_name, ds_name)] = _train_tokenizer(
                tok_cls, codes, vocab_size, n_bins)

    # O12: Pre-compute in-domain kappas for all (tok_name, dataset) pairs.
    # Each in-domain evaluation is deterministic (seed=42 inside _evaluate_tokenizer),
    # so we cache the result and reuse it across all source datasets.
    indomain_kappa_cache = {}  # (tok_name, ds_name) → kappa
    for tok_name in valid_tok_names:
        for ds_name in available:
            tok = tokenizer_cache[(tok_name, ds_name)]
            t_ep, t_lab, t_grp, _, _ = dataset_cache[ds_name]
            kappa, _ = _evaluate_tokenizer(tok, t_ep, t_lab, method, n_bins, groups=t_grp)
            indomain_kappa_cache[(tok_name, ds_name)] = kappa
            logger.info(f"  In-domain {tok_name}/{ds_name}: kappa={kappa:.3f}")

    for tok_name in valid_tok_names:
        # Test pairs within each group
        for group_name, group_ds in [("amplitude", AMPLITUDE_DATASETS),
                                      ("frequency", FREQUENCY_DATASETS)]:
            group_available = [d for d in group_ds if d in dataset_cache]

            for source_ds in group_available:
                # O12: Reuse pre-trained source tokenizer from cache
                tok = tokenizer_cache[(tok_name, source_ds)]

                for target_ds in group_available:
                    t_ep, t_lab, t_grp, _, _ = dataset_cache[target_ds]

                    # Transfer: apply source tokenizer on target data
                    t0 = time.perf_counter()
                    transfer_kappa, transfer_acc = _evaluate_tokenizer(
                        tok, t_ep, t_lab, method, n_bins, groups=t_grp)
                    elapsed = time.perf_counter() - t0

                    # In-domain baseline: reuse pre-computed kappa
                    if source_ds == target_ds:
                        indomain_kappa = transfer_kappa
                    else:
                        indomain_kappa = indomain_kappa_cache[(tok_name, target_ds)]

                    row = {
                        "tokenizer": tok_name,
                        "source": source_ds,
                        "target": target_ds,
                        "group": group_name,
                        "vocab_size": vocab_size,
                        "transfer_kappa": round(transfer_kappa, 4),
                        "transfer_bal_acc": round(transfer_acc, 4),
                        "indomain_kappa": round(indomain_kappa, 4),
                        "delta": round(transfer_kappa - indomain_kappa, 4),
                        "elapsed_s": round(elapsed, 1),
                    }
                    all_rows.append(row)
                    append_csv(row, CSV_PATH)

                    is_self = "SELF" if source_ds == target_ds else ""
                    logger.info(f"  {tok_name}: {source_ds} -> {target_ds} "
                                f"kappa={transfer_kappa:.3f} "
                                f"(indomain={indomain_kappa:.3f}, "
                                f"delta={transfer_kappa - indomain_kappa:+.3f}) "
                                f"{is_self}")

    df = pd.DataFrame(all_rows)

    # Figures
    if len(df) > 0:
        for tok_name in df["tokenizer"].unique():
            fig = plot_transfer_matrix(df, tok_name)
            fig.savefig(TRANSFER_DIR / f"transfer_matrix_{tok_name}.png", dpi=300)
            fig.savefig(TRANSFER_DIR / f"transfer_matrix_{tok_name}.pdf")
            plt.close(fig)

        fig2 = plot_transfer_vs_indomain(df)
        fig2.savefig(TRANSFER_DIR / "transfer_vs_indomain.png", dpi=300)
        fig2.savefig(TRANSFER_DIR / "transfer_vs_indomain.pdf")
        plt.close(fig2)

        logger.info(f"Figures saved to {TRANSFER_DIR}")

    return df
