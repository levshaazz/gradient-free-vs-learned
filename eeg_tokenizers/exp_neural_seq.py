"""
Experiment: Tokenizer + Neural Sequence Classifier.

Feed BPE/Unigram token sequences to LSTM/Transformer instead of histogram+LogReg.
Compare with EEGNet baseline on raw epochs.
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
    DEFAULT_QUANT_METHOD, DEFAULT_N_BINS, DEVICE, BATCH_SIZE,
)
from .data_loading import load_dataset
from .quantization import quantize
from .tokenizers import TOKENIZER_REGISTRY
from .baselines import classify_eegnet
from .utils import get_logger, append_csv

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score

logger = get_logger("exp_neural_seq")

NEURAL_DIR = PLOTS_DIR / "neural_seq"
NEURAL_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = LOGS_DIR / "exp_neural_seq_results.csv"

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


# ─── LSTM Classifier ────────────────────────────────────────────────────────

if _HAS_TORCH:
    class LSTMClassifier(nn.Module):
        """Bidirectional LSTM on token sequences with attention pooling."""

        def __init__(self, vocab_size: int, n_classes: int,
                     d_model: int = 128, n_layers: int = 2,
                     dropout: float = 0.3):
            super().__init__()
            self.pad_token = vocab_size + 1
            self.embedding = nn.Embedding(vocab_size + 2, d_model,
                                           padding_idx=self.pad_token)
            self.lstm = nn.LSTM(d_model, d_model // 2, n_layers,
                                batch_first=True, bidirectional=True,
                                dropout=dropout if n_layers > 1 else 0)
            self.attn = nn.Linear(d_model, 1)
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(d_model, n_classes)

        def forward(self, x):
            # x: (B, seq_len) int
            mask = (x != self.pad_token)
            emb = self.embedding(x)  # (B, L, D)
            out, _ = self.lstm(emb)   # (B, L, D)

            # Attention pooling
            scores = self.attn(out).squeeze(-1)  # (B, L)
            scores = scores.masked_fill(~mask, -65000.0)  # fp16-safe (max ~65504)
            weights = F.softmax(scores, dim=1).unsqueeze(-1)  # (B, L, 1)
            pooled = (out * weights).sum(dim=1)  # (B, D)

            return self.fc(self.dropout(pooled))


def _train_seq_classifier(model, X_train, y_train, n_epochs=30,
                           batch_size=None, lr=1e-3):
    """Train sequence classifier with early stopping, AMP, and pin_memory."""
    if batch_size is None:
        batch_size = min(BATCH_SIZE, max(32, len(X_train) // 4))

    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    criterion = nn.CrossEntropyLoss()

    n = len(X_train)
    rng = np.random.RandomState(42)
    perm = rng.permutation(n)
    n_val = max(1, n // 10)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    X_tr_t = torch.tensor(X_train[tr_idx], dtype=torch.long)
    y_tr_t = torch.tensor(y_train[tr_idx], dtype=torch.long)
    X_val_t = torch.tensor(X_train[val_idx], dtype=torch.long).to(DEVICE)
    y_val_t = torch.tensor(y_train[val_idx], dtype=torch.long).to(DEVICE)

    dataset = torch.utils.data.TensorDataset(X_tr_t, y_tr_t)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        pin_memory=(DEVICE == "cuda"), num_workers=0)

    use_amp = (DEVICE == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    best_val_loss = float("inf")
    best_state = None
    patience = 5
    patience_counter = 0

    model.train()
    for epoch in range(n_epochs):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = criterion(model(xb), yb)
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss = criterion(model(xb), yb)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).item()
        model.train()

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.debug(f"Early stopping at epoch {epoch+1}/{n_epochs}")
                break

    if best_state:
        model.load_state_dict(best_state)
    model.to(DEVICE).eval()
    return model


def _predict_seq(model, X_test):
    """Predict with sequence classifier."""
    model.eval()
    X_t = torch.tensor(X_test, dtype=torch.long).to(DEVICE)
    with torch.no_grad():
        logits = model(X_t)
        y_pred = logits.argmax(dim=1).cpu().numpy()
        y_proba = F.softmax(logits, dim=1).cpu().numpy()
    return y_pred, y_proba


def _prepare_sequences(tokenizer, epochs, method, n_bins, max_len=512):
    """Quantize + encode + pad to fixed length. Returns (n_trials, max_len)."""
    n_trials, n_ch, n_time = epochs.shape
    flat = epochs.reshape(-1, n_time)
    codes, _ = quantize(flat, method, n_bins, normalize=True)

    all_seqs = [codes[i].tolist() for i in range(len(codes))]
    encoded = tokenizer.encode(all_seqs)

    V = tokenizer.get_vocab_size()
    pad_token = V + 1
    sep_token = V

    # Concatenate channels with SEP for each trial
    result = np.full((n_trials, max_len), pad_token, dtype=np.int64)
    for trial in range(n_trials):
        seq = []
        for ch in range(n_ch):
            idx = trial * n_ch + ch
            if idx < len(encoded):
                seq.extend(encoded[idx])
                if ch < n_ch - 1:
                    seq.append(sep_token)
        seq = seq[:max_len]
        result[trial, :len(seq)] = seq

    return result


# ─── Main experiment ─────────────────────────────────────────────────────────

def run_neural_seq_experiment(datasets: list[str] | None = None,
                              tokenizer_names: list[str] | None = None,
                              vocab_size: int = 256,
                              quick: bool = True) -> pd.DataFrame:
    """Compare histogram+LogReg vs sequence+LSTM vs EEGNet."""
    if not _HAS_TORCH:
        logger.error("PyTorch required for neural sequence experiment")
        return pd.DataFrame()

    if datasets is None:
        datasets = ["sleep_edf", "bci_iv_2a"]
    if tokenizer_names is None:
        tokenizer_names = ["BPE", "Unigram"]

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

        # EEGNet baseline (run once per dataset)
        logger.info(f"  EEGNet baseline...")
        t0 = time.perf_counter()
        all_true, all_pred = [], []
        for tr_idx, te_idx in splits:
            y_pred, _ = classify_eegnet(
                epochs[tr_idx], labels[tr_idx], epochs[te_idx], sfreq=sfreq)
            all_true.extend(labels[te_idx])
            all_pred.extend(y_pred)
        eegnet_kappa = cohen_kappa_score(all_true, all_pred)
        eegnet_acc = balanced_accuracy_score(all_true, all_pred)
        elapsed_eegnet = time.perf_counter() - t0

        row = {
            "tokenizer": "EEGNet", "classifier": "EEGNet",
            "dataset": ds_name, "vocab_size": 0,
            "balanced_accuracy": round(eegnet_acc, 4),
            "kappa": round(eegnet_kappa, 4),
            "elapsed_s": round(elapsed_eegnet, 1),
        }
        all_rows.append(row)
        append_csv(row, CSV_PATH)
        logger.info(f"    EEGNet: bal_acc={eegnet_acc:.3f}, kappa={eegnet_kappa:.3f}")

        # Tokenizer + LSTM
        for tok_name in tokenizer_names:
            if tok_name not in TOKENIZER_REGISTRY or TOKENIZER_REGISTRY[tok_name] is None:
                continue
            tok_cls = TOKENIZER_REGISTRY[tok_name]

            logger.info(f"  {tok_name} + LSTM on {ds_name}...")
            t0 = time.perf_counter()
            all_true, all_pred = [], []

            for fold_idx, (tr_idx, te_idx) in enumerate(splits):
                # Train tokenizer on train fold
                flat_tr = epochs[tr_idx].reshape(-1, epochs.shape[-1])
                codes_tr, _ = quantize(flat_tr, method, n_bins, normalize=True)
                train_seqs = [codes_tr[i].tolist()
                              for i in range(min(2000, len(codes_tr)))]
                tok = tok_cls()
                tok.train(train_seqs, vocab_size=vocab_size, base_vocab_size=n_bins)

                # Prepare sequences
                max_len = min(512, epochs.shape[-1])
                X_tr = _prepare_sequences(tok, epochs[tr_idx], method, n_bins, max_len)
                X_te = _prepare_sequences(tok, epochs[te_idx], method, n_bins, max_len)
                V = tok.get_vocab_size()

                # Train LSTM
                model = LSTMClassifier(V, n_classes, d_model=64, n_layers=2)
                model = _train_seq_classifier(model, X_tr, labels[tr_idx],
                                               n_epochs=20, batch_size=64)
                y_pred, _ = _predict_seq(model, X_te)
                all_true.extend(labels[te_idx])
                all_pred.extend(y_pred)

                logger.info(f"    Fold {fold_idx+1}/{len(splits)} done")

            lstm_kappa = cohen_kappa_score(all_true, all_pred)
            lstm_acc = balanced_accuracy_score(all_true, all_pred)
            elapsed_lstm = time.perf_counter() - t0

            row = {
                "tokenizer": tok_name, "classifier": "LSTM",
                "dataset": ds_name, "vocab_size": vocab_size,
                "balanced_accuracy": round(lstm_acc, 4),
                "kappa": round(lstm_kappa, 4),
                "elapsed_s": round(elapsed_lstm, 1),
            }
            all_rows.append(row)
            append_csv(row, CSV_PATH)
            logger.info(f"    {tok_name}+LSTM: bal_acc={lstm_acc:.3f}, "
                        f"kappa={lstm_kappa:.3f}, {elapsed_lstm:.1f}s")

    df = pd.DataFrame(all_rows)

    # Figure
    if len(df) > 0:
        fig = plot_neural_comparison(df)
        fig.savefig(NEURAL_DIR / "fig_neural_vs_hist.png", dpi=300)
        fig.savefig(NEURAL_DIR / "fig_neural_vs_hist.pdf")
        plt.close(fig)
        logger.info(f"Figures saved to {NEURAL_DIR}")

    return df


def plot_neural_comparison(df: pd.DataFrame) -> plt.Figure:
    """Bar chart: histogram+LogReg vs LSTM vs EEGNet per dataset."""
    datasets = df["dataset"].unique()
    fig, ax = plt.subplots(figsize=(10, 5))

    # Group by (dataset, classifier_type)
    methods = []
    for _, row in df.iterrows():
        label = f"{row['tokenizer']}+{row['classifier']}" if row["classifier"] != "EEGNet" else "EEGNet"
        if label not in methods:
            methods.append(label)

    n_ds = len(datasets)
    n_meth = len(methods)
    bar_w = 0.8 / n_meth
    x = np.arange(n_ds)

    colors = plt.cm.Set2(np.linspace(0, 1, n_meth))

    for i, meth in enumerate(methods):
        vals = []
        for ds in datasets:
            parts = meth.split("+")
            if len(parts) == 1:
                sub = df[(df["classifier"] == parts[0]) & (df["dataset"] == ds)]
            else:
                sub = df[(df["tokenizer"] == parts[0]) &
                         (df["classifier"] == parts[1]) & (df["dataset"] == ds)]
            vals.append(sub["kappa"].mean() if len(sub) > 0 else 0)
        ax.bar(x + i * bar_w, vals, bar_w, label=meth, color=colors[i],
               edgecolor="white")

    _DS_LABELS = {"sleep_edf": "Sleep-EDF", "bci_iv_2a": "BCI-IV-2a",
                   "mental_arithmetic": "Mental Arith", "physionet_mi": "PhysioNet-MI",
                   "epfl_p300": "EPFL P300", "ssvep_nakanishi": "SSVEP"}
    ax.set_xticks(x + bar_w * n_meth / 2)
    ax.set_xticklabels([_DS_LABELS.get(d, d) for d in datasets])
    ax.set_ylabel("Cohen's $\\kappa$")
    ax.set_title("Sequence Classifiers vs EEGNet")
    ax.legend(frameon=False)
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    fig.tight_layout()
    return fig
