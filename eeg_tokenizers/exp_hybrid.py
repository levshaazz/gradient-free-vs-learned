"""
Experiment: Hybrid Tokenizer.

Combine BPE histogram features with PSD features.
Test concatenation, learned fusion, and spectral-domain BPE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.signal import welch, stft

from .config import (
    PLOTS_DIR, LOGS_DIR, DATASET_INFO, QUICK_N_SUBJECTS, MAX_SUBJECTS_FULL,
    DEFAULT_QUANT_METHOD, DEFAULT_N_BINS, FREQ_BANDS,
    LOGREG_C, LOGREG_MAX_ITER, LOGREG_SOLVER,
    LOGREG_CLASS_WEIGHT, LOGREG_TOL, DEVICE,
)
from .data_loading import load_dataset
from .quantization import quantize
from .tokenizers import TOKENIZER_REGISTRY
from .experiment import _psd_features
from .utils import get_logger, append_csv

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score

logger = get_logger("exp_hybrid")

HYBRID_DIR = PLOTS_DIR / "hybrid"
HYBRID_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = LOGS_DIR / "exp_hybrid_results.csv"

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as torchF
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


# ─── Feature extraction ─────────────────────────────────────────────────────

def _spectral_bpe_train(epochs, sfreq, tok_cls, vocab_size, n_bins,
                        win_sec=0.5):
    """
    Train spectral-domain BPE: STFT → quantize magnitude → BPE tokenizer.

    Returns (tokenizer, quantization_edges, nperseg) for reuse on test data.
    """
    n_trials, n_ch, n_time = epochs.shape
    nperseg = int(win_sec * sfreq)
    nperseg = min(nperseg, n_time)
    if nperseg < 4:
        nperseg = 4

    # STFT per channel
    all_spectral_seqs = []
    for trial in range(n_trials):
        for ch in range(n_ch):
            f, t, Zxx = stft(epochs[trial, ch], fs=sfreq, nperseg=nperseg,
                              noverlap=nperseg // 2)
            mag = np.log1p(np.abs(Zxx))
            seq = mag.T.flatten()
            all_spectral_seqs.append(seq)

    # Quantize spectral values (edges fitted on train data only)
    all_arr = np.concatenate(all_spectral_seqs)
    percentiles = np.linspace(0, 100, n_bins + 1)
    edges = np.percentile(all_arr, percentiles)

    coded_seqs = []
    for seq in all_spectral_seqs:
        coded = np.searchsorted(edges[1:-1], seq).astype(np.int32)
        coded_seqs.append(coded.tolist())

    # Train BPE on spectral codes
    tok = tok_cls()
    train_sub = coded_seqs[:min(2000, len(coded_seqs))]
    tok.train(train_sub, vocab_size=vocab_size, base_vocab_size=n_bins)

    return tok, edges, nperseg


def _spectral_bpe_apply(epochs, sfreq, tok, edges, nperseg):
    """
    Apply a pre-trained spectral BPE tokenizer to epochs.

    Returns histogram features (n_trials, n_ch * V).
    """
    n_trials, n_ch, n_time = epochs.shape
    V = tok.get_vocab_size()

    all_spectral_seqs = []
    for trial in range(n_trials):
        for ch in range(n_ch):
            f, t, Zxx = stft(epochs[trial, ch], fs=sfreq, nperseg=nperseg,
                              noverlap=nperseg // 2)
            mag = np.log1p(np.abs(Zxx))
            seq = mag.T.flatten()
            all_spectral_seqs.append(seq)

    coded_seqs = []
    for seq in all_spectral_seqs:
        coded = np.searchsorted(edges[1:-1], seq).astype(np.int32)
        coded_seqs.append(coded.tolist())

    encoded = tok.encode(coded_seqs)

    hist = np.zeros((n_trials, n_ch, V), dtype=np.float32)
    for idx, seq in enumerate(encoded):
        trial = idx // n_ch
        ch = idx % n_ch
        arr = np.array(seq, dtype=np.int64)
        arr = arr[(arr >= 0) & (arr < V)]
        if len(arr) > 0:
            hist[trial, ch] += np.bincount(arr, minlength=V).astype(np.float32)

    sums = hist.sum(axis=-1, keepdims=True)
    hist = hist / (sums + 1e-10)
    return hist.reshape(n_trials, -1)


# ─── Fusion MLP ──────────────────────────────────────────────────────────────

if _HAS_TORCH:
    class FusionMLP(nn.Module):
        """Two-stream MLP: [BPE features | PSD features] → fused → class."""

        def __init__(self, dim_bpe: int, dim_psd: int, n_classes: int,
                     hidden: int = 128, dropout: float = 0.3):
            super().__init__()
            self.bpe_proj = nn.Linear(dim_bpe, hidden)
            self.psd_proj = nn.Linear(dim_psd, hidden)
            self.fused = nn.Sequential(
                nn.Linear(hidden * 2, hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, n_classes),
            )

        def forward(self, x_bpe, x_psd):
            h_bpe = torchF.relu(self.bpe_proj(x_bpe))
            h_psd = torchF.relu(self.psd_proj(x_psd))
            return self.fused(torch.cat([h_bpe, h_psd], dim=1))


def _classify_fusion_mlp(X_bpe_tr, X_psd_tr, y_tr, X_bpe_te, X_psd_te,
                          n_classes, n_epochs=50, lr=1e-3):
    """Train FusionMLP with val split, StandardScaler, and early stopping."""
    # StandardScaler on both feature sets
    sc_bpe = StandardScaler().fit(X_bpe_tr)
    sc_psd = StandardScaler().fit(X_psd_tr)
    X_bpe_tr_s = sc_bpe.transform(X_bpe_tr)
    X_psd_tr_s = sc_psd.transform(X_psd_tr)
    X_bpe_te_s = sc_bpe.transform(X_bpe_te)
    X_psd_te_s = sc_psd.transform(X_psd_te)

    if not _HAS_TORCH:
        X_tr = np.hstack([X_bpe_tr_s, X_psd_tr_s])
        X_te = np.hstack([X_bpe_te_s, X_psd_te_s])
        clf = LogisticRegression(max_iter=500, C=1.0, solver='saga',
                                  class_weight='balanced')
        clf.fit(X_tr, y_tr)
        return clf.predict(X_te)

    # Val split (10%)
    n = len(y_tr)
    rng = np.random.RandomState(42)
    perm = rng.permutation(n)
    n_val = max(1, n // 10)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    model = FusionMLP(X_bpe_tr_s.shape[1], X_psd_tr_s.shape[1], n_classes).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    criterion = nn.CrossEntropyLoss()

    X_bpe_t = torch.tensor(X_bpe_tr_s[tr_idx], dtype=torch.float32).to(DEVICE)
    X_psd_t = torch.tensor(X_psd_tr_s[tr_idx], dtype=torch.float32).to(DEVICE)
    y_t = torch.tensor(y_tr[tr_idx], dtype=torch.long).to(DEVICE)
    X_bpe_v = torch.tensor(X_bpe_tr_s[val_idx], dtype=torch.float32).to(DEVICE)
    X_psd_v = torch.tensor(X_psd_tr_s[val_idx], dtype=torch.float32).to(DEVICE)
    y_v = torch.tensor(y_tr[val_idx], dtype=torch.long).to(DEVICE)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    model.train()
    for epoch in range(n_epochs):
        logits = model(X_bpe_t, X_psd_t)
        loss = criterion(logits, y_t)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_bpe_v, X_psd_v), y_v).item()
        model.train()

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 7:
                break

    if best_state:
        model.load_state_dict(best_state)
    model.to(DEVICE).eval()

    with torch.no_grad():
        X_bpe_te_t = torch.tensor(X_bpe_te_s, dtype=torch.float32).to(DEVICE)
        X_psd_te_t = torch.tensor(X_psd_te_s, dtype=torch.float32).to(DEVICE)
        y_pred = model(X_bpe_te_t, X_psd_te_t).argmax(dim=1).cpu().numpy()
    return y_pred


# ─── Main experiment ─────────────────────────────────────────────────────────

def run_hybrid_experiment(datasets: list[str] | None = None,
                          tokenizer_names: list[str] | None = None,
                          vocab_size: int = 256,
                          quick: bool = True) -> pd.DataFrame:
    """Test hybrid methods: BPE+PSD concat, fusion MLP, spectral-domain BPE."""
    if datasets is None:
        datasets = ["sleep_edf", "bci_iv_2a", "mental_arithmetic"]
    if tokenizer_names is None:
        tokenizer_names = ["BPE"]

    n_subjects = QUICK_N_SUBJECTS if quick else MAX_SUBJECTS_FULL
    method = DEFAULT_QUANT_METHOD
    n_bins = DEFAULT_N_BINS
    all_rows = []

    for ds_name in datasets:
        info = DATASET_INFO[ds_name]
        subjects = list(range(1, (n_subjects or info["n_subjects"]) + 1))
        cv_strategy = info["cv_strategy"]
        sfreq = info["sfreq"]

        logger.info(f"Loading {ds_name}...")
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
        n_classes = len(np.unique(labels))

        # CV splits
        if cv_strategy == "LOSO":
            logo = LeaveOneGroupOut()
            splits = list(logo.split(epochs, labels, groups))
        else:
            unique_groups = np.unique(groups)
            n_splits = min(3 if quick else 5, len(unique_groups))
            rng = np.random.RandomState(42)
            shuffled = unique_groups.copy()
            rng.shuffle(shuffled)
            fold_size = len(shuffled) // n_splits
            splits = []
            for i in range(n_splits):
                start = i * fold_size
                end = len(shuffled) if i == n_splits - 1 else start + fold_size
                test_groups = set(shuffled[start:end])
                test_mask = np.array([g in test_groups for g in groups])
                splits.append((np.where(~test_mask)[0], np.where(test_mask)[0]))

        for tok_name in tokenizer_names:
            if tok_name not in TOKENIZER_REGISTRY or TOKENIZER_REGISTRY[tok_name] is None:
                continue
            tok_cls = TOKENIZER_REGISTRY[tok_name]

            # Methods to test
            methods = ["bpe_only", "psd_only", "concat", "fusion_mlp", "spectral_bpe"]

            # Resume logic: skip already-computed methods
            done_keys = set()
            if CSV_PATH.exists():
                import csv as csv_mod
                with open(CSV_PATH, "r", encoding="utf-8") as f:
                    for row in csv_mod.DictReader(f):
                        done_keys.add((row.get("method"), row.get("dataset"),
                                       row.get("tokenizer"), str(row.get("vocab_size"))))

            for hybrid_method in methods:
                if (hybrid_method, ds_name, tok_name, str(vocab_size)) in done_keys:
                    logger.info(f"  SKIP (cached): {hybrid_method} ({tok_name}) on {ds_name}")
                    continue
                logger.info(f"  {hybrid_method} ({tok_name}) on {ds_name}...")
                t0 = time.perf_counter()
                all_true, all_pred = [], []

                for fold_idx, (tr_idx, te_idx) in enumerate(splits):
                    y_train = labels[tr_idx]
                    y_test = labels[te_idx]

                    # PSD features (always needed for concat/fusion/psd_only)
                    X_psd_tr = _psd_features(epochs[tr_idx], sfreq)
                    X_psd_te = _psd_features(epochs[te_idx], sfreq)

                    if hybrid_method == "psd_only":
                        sc = StandardScaler().fit(X_psd_tr)
                        clf = LogisticRegression(
                            max_iter=LOGREG_MAX_ITER, C=LOGREG_C,
                            solver=LOGREG_SOLVER,
                            class_weight=LOGREG_CLASS_WEIGHT, tol=LOGREG_TOL)
                        clf.fit(sc.transform(X_psd_tr), y_train)
                        y_pred = clf.predict(sc.transform(X_psd_te))

                    elif hybrid_method == "spectral_bpe":
                        # Train tokenizer on train data only, apply to both
                        spec_tok, spec_edges, spec_nperseg = _spectral_bpe_train(
                            epochs[tr_idx], sfreq, tok_cls, vocab_size, n_bins)
                        X_tr = _spectral_bpe_apply(
                            epochs[tr_idx], sfreq, spec_tok, spec_edges, spec_nperseg)
                        X_te = _spectral_bpe_apply(
                            epochs[te_idx], sfreq, spec_tok, spec_edges, spec_nperseg)
                        sc = StandardScaler().fit(X_tr)
                        clf = LogisticRegression(
                            max_iter=LOGREG_MAX_ITER, C=LOGREG_C,
                            solver=LOGREG_SOLVER,
                            class_weight=LOGREG_CLASS_WEIGHT, tol=LOGREG_TOL)
                        clf.fit(sc.transform(X_tr), y_train)
                        y_pred = clf.predict(sc.transform(X_te))

                    else:
                        # BPE histogram features
                        flat_tr = epochs[tr_idx].reshape(-1, epochs.shape[-1])
                        codes_tr, _ = quantize(flat_tr, method, n_bins, normalize=True)
                        train_seqs = [codes_tr[i].tolist()
                                      for i in range(min(2000, len(codes_tr)))]
                        tok = tok_cls()
                        tok.train(train_seqs, vocab_size=vocab_size,
                                  base_vocab_size=n_bins)
                        # B10 fix: precompute codes to prevent adaptive
                        # quantization leakage (bin edges fitted per split).
                        flat_te = epochs[te_idx].reshape(-1, epochs.shape[-1])
                        codes_te, _ = quantize(flat_te, method, n_bins, normalize=True)
                        X_bpe_tr = tok.histograms(epochs[tr_idx], method, n_bins,
                                                  precomputed_codes=codes_tr)
                        X_bpe_te = tok.histograms(epochs[te_idx], method, n_bins,
                                                  precomputed_codes=codes_te)

                        if hybrid_method == "bpe_only":
                            sc = StandardScaler().fit(X_bpe_tr)
                            clf = LogisticRegression(
                                max_iter=LOGREG_MAX_ITER, C=LOGREG_C,
                                solver=LOGREG_SOLVER,
                                class_weight=LOGREG_CLASS_WEIGHT, tol=LOGREG_TOL)
                            clf.fit(sc.transform(X_bpe_tr), y_train)
                            y_pred = clf.predict(sc.transform(X_bpe_te))

                        elif hybrid_method == "concat":
                            sc_bpe = StandardScaler().fit(X_bpe_tr)
                            sc_psd = StandardScaler().fit(X_psd_tr)
                            X_tr = np.hstack([sc_bpe.transform(X_bpe_tr),
                                              sc_psd.transform(X_psd_tr)])
                            X_te = np.hstack([sc_bpe.transform(X_bpe_te),
                                              sc_psd.transform(X_psd_te)])
                            clf = LogisticRegression(
                                max_iter=LOGREG_MAX_ITER, C=LOGREG_C,
                                solver=LOGREG_SOLVER,
                                class_weight=LOGREG_CLASS_WEIGHT, tol=LOGREG_TOL)
                            clf.fit(X_tr, y_train)
                            y_pred = clf.predict(X_te)

                        elif hybrid_method == "fusion_mlp":
                            y_pred = _classify_fusion_mlp(
                                X_bpe_tr, X_psd_tr, y_train,
                                X_bpe_te, X_psd_te, n_classes)

                    all_true.extend(y_test)
                    all_pred.extend(y_pred)

                kappa = cohen_kappa_score(all_true, all_pred)
                bal_acc = balanced_accuracy_score(all_true, all_pred)
                elapsed = time.perf_counter() - t0

                row = {
                    "method": hybrid_method,
                    "tokenizer": tok_name,
                    "dataset": ds_name,
                    "vocab_size": vocab_size,
                    "balanced_accuracy": round(bal_acc, 4),
                    "kappa": round(kappa, 4),
                    "elapsed_s": round(elapsed, 1),
                }
                all_rows.append(row)
                append_csv(row, CSV_PATH)
                logger.info(f"    {hybrid_method}: bal_acc={bal_acc:.3f}, "
                            f"kappa={kappa:.3f}, {elapsed:.1f}s")

    df = pd.DataFrame(all_rows)

    if len(df) > 0:
        fig = plot_hybrid_comparison(df)
        fig.savefig(HYBRID_DIR / "fig_hybrid_comparison.png", dpi=300)
        fig.savefig(HYBRID_DIR / "fig_hybrid_comparison.pdf")
        plt.close(fig)
        logger.info(f"Figures saved to {HYBRID_DIR}")

    return df


def plot_hybrid_comparison(df: pd.DataFrame) -> plt.Figure:
    """Bar chart comparing hybrid methods."""
    datasets = df["dataset"].unique()
    methods = df["method"].unique()

    fig, ax = plt.subplots(figsize=(10, 5))
    n_ds = len(datasets)
    n_m = len(methods)
    bar_w = 0.8 / n_m
    x = np.arange(n_ds)

    colors = plt.cm.Set2(np.linspace(0, 1, n_m))
    for i, m in enumerate(methods):
        vals = []
        for ds in datasets:
            sub = df[(df["method"] == m) & (df["dataset"] == ds)]
            vals.append(sub["kappa"].mean() if len(sub) > 0 else 0)
        ax.bar(x + i * bar_w, vals, bar_w, label=m, color=colors[i],
               edgecolor="white")

    _DS_LABELS = {"sleep_edf": "Sleep-EDF", "bci_iv_2a": "BCI-IV-2a",
                   "mental_arithmetic": "Mental Arith", "physionet_mi": "PhysioNet-MI",
                   "epfl_p300": "EPFL P300", "ssvep_nakanishi": "SSVEP"}
    _M_LABELS = {"bpe_only": "BPE only", "psd_only": "PSD only",
                 "concat": "Concat", "fusion_mlp": "Fusion MLP",
                 "spectral_bpe": "Spectral BPE"}
    ax.set_xticks(x + bar_w * n_m / 2)
    ax.set_xticklabels([_DS_LABELS.get(d, d) for d in datasets])
    ax.set_ylabel("Cohen's $\\kappa$")
    ax.set_title("Hybrid Methods Comparison")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, [_M_LABELS.get(l, l) for l in labels], frameon=False, fontsize=8)
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    fig.tight_layout()
    return fig
