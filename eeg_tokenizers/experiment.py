"""
Main experiment: compare tokenizers across datasets.

Pipeline for each (tokenizer, dataset, vocab_size, seed):
1. Load dataset → epochs (n_trials, n_ch, n_time), labels, groups
2. Train tokenizer on all training data per fold
3. Compute histogram features
4. Classify with LogReg (primary) and RF
5. Cross-validate (LOSO or 5-fold depending on dataset)
6. Log results to CSV

This is the core experiment of the paper.
"""
from __future__ import annotations

import numpy as np
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, cohen_kappa_score)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import LabelEncoder

from .config import (
    DATASET_INFO, RANDOM_SEEDS, N_JOBS, LOGS_DIR, MODELS_DIR, DEVICE,
    LOGREG_C, LOGREG_MAX_ITER, LOGREG_SOLVER, LOGREG_CLASS_WEIGHT, LOGREG_TOL,
    DEFAULT_QUANT_METHOD, DEFAULT_N_BINS, QUICK_N_SUBJECTS, QUICK_VOCAB_SIZES,
    QUICK_SEEDS, DEFAULT_VOCAB_SIZES, TOKENIZER_NAMES, FREQ_BANDS,
    MAX_SUBJECTS_FULL, MAX_BPE_TRAIN_TOKENS, QUICK_MAX_BPE_TRAIN_TOKENS,
)
from .data_loading import load_dataset
from .utils import get_logger, append_csv, pca_reduce
from .tokenizers import TOKENIZER_REGISTRY
from .baselines import classify_eegnet, classify_ssvep_fft
from .quantization import quantize

logger = get_logger("experiment")

CSV_PATH = LOGS_DIR / "tokenizer_comparison_results.csv"
PERFOLD_CSV = LOGS_DIR / "per_fold_results.csv"

# ─── Tokenizer cache for LOSO folds (O4 optimization) ────────────────────────
# For LOSO CV, fold splits are deterministic (not seed-dependent).
# If we use a fixed seed for training-data subsampling, the trained tokenizer
# is identical across experiment seeds.  Cache by (tokenizer_name, dataset,
# vocab_size, fold_idx).  Memory-only cache; no disk persistence.
_LOSO_TOKENIZER_CACHE: dict[tuple, object] = {}
_DONE_KEYS_LOCK = threading.Lock()  # O13: protect _DONE_KEYS for parallel seeds

try:
    from tqdm import tqdm as _tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False


# ─── Classification helpers ──────────────────────────────────────────────────

def _classify_logreg_gpu(X_train, y_train, X_test, y_test):
    """GPU-accelerated logistic regression via PyTorch (LBFGS + class weights)."""
    import torch
    import torch.nn.functional as F

    device = DEVICE if DEVICE == "cuda" else "cpu"
    classes = np.unique(y_train)
    n_classes = len(classes)
    n_features = X_train.shape[1]

    # Remap labels to 0..n_classes-1
    label_map = {c: i for i, c in enumerate(classes)}
    y_tr = np.array([label_map[y] for y in y_train], dtype=np.int64)
    y_te = np.array([label_map[y] for y in y_test], dtype=np.int64)

    # Compute class weights (balanced)
    class_counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    class_weights = len(y_tr) / (n_classes * class_counts + 1e-8)
    cw = torch.tensor(class_weights, dtype=torch.float32, device=device)

    # Move data to GPU
    X_tr_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_tr_t = torch.tensor(y_tr, device=device)
    X_te_t = torch.tensor(X_test, dtype=torch.float32, device=device)

    # Linear model
    W = torch.zeros(n_features, n_classes, device=device, requires_grad=True)
    b = torch.zeros(n_classes, device=device, requires_grad=True)

    # L2 regularization strength (sklearn C=1.0 → lambda=1/C=1.0)
    l2_lambda = 1.0 / LOGREG_C

    optimizer = torch.optim.LBFGS([W, b], max_iter=20, line_search_fn="strong_wolfe")

    for _ in range(LOGREG_MAX_ITER // 20):  # LBFGS does ~20 inner iters
        def closure():
            optimizer.zero_grad()
            logits = X_tr_t @ W + b
            loss = F.cross_entropy(logits, y_tr_t, weight=cw)
            loss = loss + l2_lambda * 0.5 * W.pow(2).sum()
            loss.backward()
            return loss
        prev_loss = closure().item()
        optimizer.step(closure)
        curr_loss = closure().item()
        if abs(prev_loss - curr_loss) < LOGREG_TOL:
            break

    # Predict
    with torch.no_grad():
        logits_test = X_te_t @ W + b
        proba = F.softmax(logits_test, dim=1).cpu().numpy()
        pred_idx = logits_test.argmax(dim=1).cpu().numpy()

    # Map back to original labels
    inv_map = {i: c for c, i in label_map.items()}
    y_pred = np.array([inv_map[i] for i in pred_idx])

    del X_tr_t, y_tr_t, X_te_t, W, b
    return y_pred, proba


def _classify_logreg(X_train, y_train, X_test, y_test):
    """LogReg: GPU (PyTorch LBFGS) for high-dim data, else sklearn SAGA."""
    # GPU LogReg wins only when n_features is large (>1024); after PCA sklearn is faster
    if DEVICE == "cuda" and X_train.shape[1] > 1024:
        try:
            return _classify_logreg_gpu(X_train, y_train, X_test, y_test)
        except Exception:
            pass
    clf = LogisticRegression(
        max_iter=LOGREG_MAX_ITER, C=LOGREG_C, solver=LOGREG_SOLVER,
        class_weight=LOGREG_CLASS_WEIGHT, tol=LOGREG_TOL,
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)
    return y_pred, y_proba


def _classify_rf(X_train, y_train, X_test, y_test, random_state=42):
    clf = RandomForestClassifier(
        n_estimators=100, max_depth=20,
        class_weight="balanced_subsample",
        n_jobs=N_JOBS, random_state=random_state,
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)
    return y_pred, y_proba


def _compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
    }
    return metrics


# ─── PSD baseline feature extraction ─────────────────────────────────────────

def _psd_features(epochs: np.ndarray, sfreq: float) -> np.ndarray:
    """Compute PSD band-power features: (n_trials, n_ch × 5 bands).

    Uses Welch's method → log1p → mean power per canonical EEG band.
    """
    from scipy.signal import welch

    n_trials, n_ch, n_t = epochs.shape
    nperseg = min(256, n_t)
    flat = epochs.reshape(-1, n_t)
    freqs, pxx = welch(flat, fs=sfreq, nperseg=nperseg, axis=-1)
    log_pxx = np.log1p(pxx)  # compress dynamic range
    log_pxx = log_pxx.reshape(n_trials, n_ch, -1)

    bands = list(FREQ_BANDS.values())
    features = np.zeros((n_trials, n_ch, len(bands)), dtype=np.float32)
    for bi, (lo, hi) in enumerate(bands):
        mask = (freqs >= lo) & (freqs <= hi)
        if mask.any():
            features[:, :, bi] = log_pxx[:, :, mask].mean(axis=-1)
    return features.reshape(n_trials, -1)


# ─── Cross-validation ────────────────────────────────────────────────────────

def _run_cv(X, y, groups, clf_fn, cv_strategy, seed=42):
    """Run LOSO or 5-fold CV, return aggregated metrics."""
    if cv_strategy == "LOSO":
        logo = LeaveOneGroupOut()
        splits = list(logo.split(X, y, groups))
    else:
        # Subject-stratified K-fold
        unique_groups = np.unique(groups)
        n_splits = min(5, len(unique_groups))
        if n_splits < 2:
            logo = LeaveOneGroupOut()
            splits = list(logo.split(X, y, groups))
        else:
            rng = np.random.RandomState(seed)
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

    all_y_true = []
    all_y_pred = []
    all_y_proba = []

    for train_idx, test_idx in splits:
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        y_pred, y_proba = clf_fn(X[train_idx], y[train_idx],
                                  X[test_idx], y[test_idx])
        all_y_true.extend(y[test_idx])
        all_y_pred.extend(y_pred)
        if y_proba is not None:
            all_y_proba.extend(y_proba)

    return _compute_metrics(np.array(all_y_true), np.array(all_y_pred))


# ─── Per-fold tokenizer training CV ──────────────────────────────────────────

def _gpu_pca_fit_transform(X_train, X_test, n_comp):
    """GPU PCA via torch.pca_lowrank: fit on train, project both."""
    try:
        import torch
        if torch.cuda.is_available():
            free_vram = torch.cuda.mem_get_info()[0]
            # Need VRAM for train + test matrices in fp32 (fp16 lacks QR support)
            bytes_needed = (X_train.shape[0] + X_test.shape[0]) * X_train.shape[1] * 4
            if bytes_needed < free_vram * 0.50:
                X_t = torch.tensor(X_train, dtype=torch.float32, device="cuda")
                _, _, V = torch.pca_lowrank(X_t, q=n_comp, niter=2)
                X_train_r = (X_t @ V).cpu().numpy()
                X_test_t = torch.tensor(X_test, dtype=torch.float32, device="cuda")
                X_test_r = (X_test_t @ V).cpu().numpy()
                del X_t, X_test_t, V
                return X_train_r, X_test_r
    except Exception:
        pass
    return None, None


def _classify_and_evaluate(X_train, X_test, y_train, y_test,
                           return_train_preds: bool = False,
                           random_state: int = 42):
    """PCA (if needed) → classify with LR + RF → return predictions.

    If return_train_preds is True, also return train predictions for
    generalization gap analysis.
    """
    n_features = X_train.shape[1]
    if n_features > 1024:
        n_comp = min(512, X_train.shape[0] - 1, n_features)
        if n_comp > 0:
            # Try GPU PCA first
            Xtr_r, Xte_r = _gpu_pca_fit_transform(
                X_train.astype(np.float32), X_test.astype(np.float32), n_comp)
            if Xtr_r is not None:
                X_train, X_test = Xtr_r, Xte_r
            else:
                # CPU fallback
                from sklearn.decomposition import TruncatedSVD
                import scipy.sparse as sp
                svd = TruncatedSVD(n_components=n_comp, random_state=42)
                X_train = svd.fit_transform(sp.csr_matrix(X_train)).astype(np.float32)
                X_test = svd.transform(sp.csr_matrix(X_test)).astype(np.float32)

    y_pred_lr, _ = _classify_logreg(X_train, y_train, X_test, y_test)
    y_pred_rf, _ = _classify_rf(X_train, y_train, X_test, y_test,
                                random_state=random_state)

    if return_train_preds:
        y_train_pred_lr, _ = _classify_logreg(X_train, y_train, X_train, y_train)
        y_train_pred_rf, _ = _classify_rf(X_train, y_train, X_train, y_train,
                                          random_state=random_state)
        return y_pred_lr, y_pred_rf, y_train_pred_lr, y_train_pred_rf

    return y_pred_lr, y_pred_rf


def _run_tokenizer_cv(epochs, labels, groups, tokenizer_cls, tokenizer_name,
                      vocab_size, cv_strategy, seed, dataset_name,
                      method=DEFAULT_QUANT_METHOD, n_bins=DEFAULT_N_BINS):
    """
    Full pipeline: for each CV fold, train tokenizer ONCE on train set,
    compute features for both raw and log-transformed histograms, classify.

    Returns dict: {False: (metrics_lr, metrics_rf), True: (metrics_lr, metrics_rf)}
    """

    if cv_strategy == "LOSO":
        logo = LeaveOneGroupOut()
        splits = list(logo.split(epochs, labels, groups))
    else:
        unique_groups = np.unique(groups)
        n_splits = min(5, len(unique_groups))
        if n_splits < 2:
            logo = LeaveOneGroupOut()
            splits = list(logo.split(epochs, labels, groups))
        else:
            # O15: Fix fold assignment with seed=0 so tokenizer LOSO cache
            # works across experiment seeds. Variability comes from classifier
            # random_state (seed), not fold composition.
            rng = np.random.RandomState(0)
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

    # Accumulators for both log variants
    LOG_VARIANTS = [False, True]
    accum = {lt: {"y_true": [], "y_pred_lr": [], "y_pred_rf": []}
             for lt in LOG_VARIANTS}
    fold_details = []  # per-fold metadata

    is_psd = tokenizer_name == "PSD"
    is_vqvae = tokenizer_name == "VQ-VAE"
    is_eegnet = tokenizer_name == "EEGNet"
    is_ssvep_fft = tokenizer_name == "SSVEP_FFT"
    # Baselines don't use histograms — no log variant needed
    is_baseline = is_psd or is_eegnet or is_ssvep_fft

    n_folds = len(splits)
    for fold_idx, (train_idx, test_idx) in enumerate(splits):
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue

        t0 = time.perf_counter()
        y_train = labels[train_idx]
        y_test = labels[test_idx]

        if is_eegnet or is_ssvep_fft:
            sfreq = DATASET_INFO.get(dataset_name, {}).get("sfreq", 256)
            if is_eegnet:
                y_pred, _ = classify_eegnet(
                    epochs[train_idx], y_train, epochs[test_idx], sfreq=sfreq)
            else:
                y_pred, _ = classify_ssvep_fft(
                    epochs[train_idx], y_train, epochs[test_idx], sfreq=sfreq)
            # Same result for both log variants (no histogram)
            for lt in LOG_VARIANTS:
                accum[lt]["y_pred_lr"].extend(y_pred)
                accum[lt]["y_pred_rf"].extend(y_pred)
                accum[lt]["y_true"].extend(y_test)
            elapsed = time.perf_counter() - t0
            logger.info(f"  Fold {fold_idx+1}/{n_folds} done in {elapsed:.1f}s")
            continue

        if is_psd:
            sfreq = DATASET_INFO.get(dataset_name, {}).get("sfreq", 256)
            if not hasattr(_run_tokenizer_cv, '_psd_cache'):
                _run_tokenizer_cv._psd_cache = {}
            cache_key = dataset_name
            if cache_key not in _run_tokenizer_cv._psd_cache:
                _run_tokenizer_cv._psd_cache[cache_key] = _psd_features(epochs, sfreq)
            psd_all = _run_tokenizer_cv._psd_cache[cache_key]
            X_train_raw = psd_all[train_idx]
            X_test_raw = psd_all[test_idx]
            # PSD: same features for both log variants
            y_pred_lr, y_pred_rf = _classify_and_evaluate(
                X_train_raw, X_test_raw, y_train, y_test,
                random_state=seed)
            for lt in LOG_VARIANTS:
                accum[lt]["y_pred_lr"].extend(y_pred_lr)
                accum[lt]["y_pred_rf"].extend(y_pred_rf)
                accum[lt]["y_true"].extend(y_test)
            elapsed = time.perf_counter() - t0
            logger.info(f"  Fold {fold_idx+1}/{n_folds} done in {elapsed:.1f}s")
            continue

        # ── Quantize train/test separately per fold (no leakage) ──
        n_ch = epochs.shape[1]
        n_time = epochs.shape[2]
        codes_train = None
        codes_test = None
        if not is_vqvae and not is_baseline:
            flat_tr = epochs[train_idx].reshape(-1, n_time)
            codes_train, _ = quantize(flat_tr, method, n_bins, normalize=True)
            flat_te = epochs[test_idx].reshape(-1, n_time)
            codes_test, _ = quantize(flat_te, method, n_bins, normalize=True)

        # ── Train tokenizer ONCE (with fold cache for cross-seed reuse) ──
        # O15: Cache tokenizer for both LOSO and 5-fold CV (folds are now
        # fixed across seeds via seed=0 split). VQ-VAE excluded (GPU-trained).
        fold_cache_key = (tokenizer_name, dataset_name, vocab_size, fold_idx) \
            if not is_vqvae else None
        tok = _LOSO_TOKENIZER_CACHE.get(fold_cache_key) if fold_cache_key else None

        if tok is not None:
            logger.debug(f"  Tokenizer cache hit: {fold_cache_key}")
        else:
            tok = tokenizer_cls()
            if is_vqvae:
                tok._n_codes = vocab_size
                tok.train_on_epochs(epochs[train_idx])
            else:
                train_seqs = codes_train.tolist()  # O5: vectorised tolist()

                MAX_TRAIN_SEQS = 5000 if tokenizer_name == "BPE" else 2000
                if len(train_seqs) > MAX_TRAIN_SEQS:
                    # Fixed seed=0: tokenizer is identical across experiment seeds
                    rng = np.random.RandomState(0)
                    idx = rng.choice(len(train_seqs), MAX_TRAIN_SEQS, replace=False)
                    train_seqs_sub = [train_seqs[i] for i in idx]
                else:
                    train_seqs_sub = train_seqs

                # O16: limit BPE training tokens (pair freqs stabilise early)
                if tokenizer_name == "BPE":
                    tok.train(train_seqs_sub, vocab_size=vocab_size,
                              base_vocab_size=n_bins,
                              max_train_tokens=MAX_BPE_TRAIN_TOKENS)
                else:
                    tok.train(train_seqs_sub, vocab_size=vocab_size,
                              base_vocab_size=n_bins)

            # Cache for reuse across seeds
            if fold_cache_key is not None:
                _LOSO_TOKENIZER_CACHE[fold_cache_key] = tok

        # Measure timing breakdown and collect per-fold metadata
        t_train = time.perf_counter() - t0  # tok training time so far

        # Compression ratio and vocab utilization (non-baseline only)
        compression_ratio = 0.0
        vocab_utilization = 0.0
        if not is_baseline and not is_vqvae and codes_train is not None:
            test_seqs = codes_test.tolist()  # O5: vectorised tolist()
            encoded_test = tok.encode(test_seqs)
            total_input = sum(len(s) for s in test_seqs)
            total_output = sum(len(s) for s in encoded_test)
            compression_ratio = total_input / max(total_output, 1)
            # Vocab utilization: fraction of vocab actually used
            used_tokens = set()
            for seq in encoded_test:
                used_tokens.update(seq)
            vocab_utilization = len(used_tokens) / max(tok.get_vocab_size(), 1)

        # O6: encode once, derive both raw and log histograms from same result
        t_hist_start = time.perf_counter()
        X_train_raw = tok.histograms(epochs[train_idx], method, n_bins,
                                     log_transform=False,
                                     precomputed_codes=codes_train)
        X_test_raw = tok.histograms(epochs[test_idx], method, n_bins,
                                    log_transform=False,
                                    precomputed_codes=codes_test)
        # Track train predictions for generalization gap (raw variant only)
        y_train_pred_lr_raw = None
        y_train_pred_rf_raw = None
        for lt in LOG_VARIANTS:
            if lt:
                # Log variant: apply log1p(1000 * raw) — same transform as base.py
                X_train_feat = np.log1p(X_train_raw * 1000)
                X_test_feat = np.log1p(X_test_raw * 1000)
            else:
                X_train_feat = X_train_raw
                X_test_feat = X_test_raw
            if not lt:
                # Raw variant: also get train predictions for gen gap
                y_pred_lr, y_pred_rf, y_train_pred_lr_raw, y_train_pred_rf_raw = \
                    _classify_and_evaluate(
                        X_train_feat, X_test_feat, y_train, y_test,
                        return_train_preds=True, random_state=seed)
            else:
                y_pred_lr, y_pred_rf = _classify_and_evaluate(
                    X_train_feat, X_test_feat, y_train, y_test,
                    random_state=seed)
            accum[lt]["y_pred_lr"].extend(y_pred_lr)
            accum[lt]["y_pred_rf"].extend(y_pred_rf)
            accum[lt]["y_true"].extend(y_test)

        elapsed = time.perf_counter() - t0
        t_hist_classify = time.perf_counter() - t_hist_start

        # Per-fold kappa (raw variant only)
        fold_kappa_lr = cohen_kappa_score(y_test, accum[False]["y_pred_lr"][-len(y_test):])
        fold_kappa_rf = cohen_kappa_score(y_test, accum[False]["y_pred_rf"][-len(y_test):])

        # Per-class F1 (raw variant, test set)
        per_class_f1_lr = f1_score(y_test, accum[False]["y_pred_lr"][-len(y_test):],
                                   average=None)
        per_class_f1_rf = f1_score(y_test, accum[False]["y_pred_rf"][-len(y_test):],
                                   average=None)

        # Train kappa for generalization gap
        train_kappa_lr = 0.0
        train_kappa_rf = 0.0
        if y_train_pred_lr_raw is not None:
            train_kappa_lr = cohen_kappa_score(y_train, y_train_pred_lr_raw)
            train_kappa_rf = cohen_kappa_score(y_train, y_train_pred_rf_raw)

        fold_details.append({
            "fold": fold_idx, "n_train": len(train_idx), "n_test": len(test_idx),
            "t_train_s": round(t_train, 2), "t_hist_classify_s": round(t_hist_classify, 2),
            "t_total_s": round(elapsed, 2),
            "compression_ratio": round(compression_ratio, 3),
            "vocab_utilization": round(vocab_utilization, 3),
            "fold_kappa_lr": round(fold_kappa_lr, 4),
            "fold_kappa_rf": round(fold_kappa_rf, 4),
            "per_class_f1_lr": ";".join(f"{v:.4f}" for v in per_class_f1_lr),
            "per_class_f1_rf": ";".join(f"{v:.4f}" for v in per_class_f1_rf),
            "train_kappa_lr": round(train_kappa_lr, 4),
            "train_kappa_rf": round(train_kappa_rf, 4),
            "gen_gap_lr": round(train_kappa_lr - fold_kappa_lr, 4),
            "gen_gap_rf": round(train_kappa_rf - fold_kappa_rf, 4),
        })
        logger.info(f"  Fold {fold_idx+1}/{n_folds} done in {elapsed:.1f}s "
                    f"(κ_lr={fold_kappa_lr:.3f}, κ_rf={fold_kappa_rf:.3f})")

    # Aggregate metrics for both log variants
    results = {}
    for lt in LOG_VARIANTS:
        y_true = np.array(accum[lt]["y_true"])
        metrics_lr = _compute_metrics(y_true, np.array(accum[lt]["y_pred_lr"]))
        metrics_rf = _compute_metrics(y_true, np.array(accum[lt]["y_pred_rf"]))
        results[lt] = (metrics_lr, metrics_rf)

    results["_fold_details"] = fold_details
    return results


# ─── Check if result already exists (resume logic) ──────────────────────────

_DONE_KEYS: set | None = None


def _load_done_keys():
    """Load set of (tokenizer, dataset, vocab_size, seed, log_transform) already in CSV. O(1) lookup."""
    global _DONE_KEYS
    if _DONE_KEYS is not None:
        return _DONE_KEYS
    _DONE_KEYS = set()
    if not CSV_PATH.exists():
        return _DONE_KEYS
    try:
        import csv
        with open(CSV_PATH, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = (row.get("tokenizer", ""), row.get("dataset", ""),
                       str(row.get("vocab_size", "")), str(row.get("seed", "")),
                       str(row.get("log_transform", "False")))
                _DONE_KEYS.add(key)
    except Exception:
        pass
    return _DONE_KEYS


def _result_exists(tokenizer_name, dataset_name, vocab_size, seed,
                   log_transform=False):
    """Check if this combination is already in the CSV. O(1) via cached set."""
    done = _load_done_keys()
    return (tokenizer_name, dataset_name, str(vocab_size), str(seed),
            str(log_transform)) in done


# ─── Main experiment entry point ─────────────────────────────────────────────

def run_comparison(datasets: list[str] | None = None,
                   tokenizer_names: list[str] | None = None,
                   vocab_sizes: list[int] | None = None,
                   seeds: list[int] | None = None,
                   quick: bool = False) -> None:
    """
    Run the full tokenizer comparison experiment.

    Trains each tokenizer ONCE per fold and evaluates both raw and
    log-transformed histograms, saving 2 rows per run.

    Parameters
    ----------
    datasets : list of str or None
        Dataset names. None = all 6.
    tokenizer_names : list of str or None
        Tokenizer names. None = all from TOKENIZER_NAMES.
    vocab_sizes : list of int or None
        Vocabulary sizes to test. None = defaults.
    seeds : list of int or None
        Random seeds. None = all 5.
    quick : bool
        If True, use 3 subjects, V=256, 1 seed.
    """
    if datasets is None:
        datasets = list(DATASET_INFO.keys())
    if tokenizer_names is None:
        tokenizer_names = TOKENIZER_NAMES
    if vocab_sizes is None:
        vocab_sizes = QUICK_VOCAB_SIZES if quick else DEFAULT_VOCAB_SIZES
    if seeds is None:
        seeds = QUICK_SEEDS if quick else RANDOM_SEEDS

    # O15: Cap subjects for full run (PhysioNet 109→20, Sleep 78→20)
    n_subjects_limit = QUICK_N_SUBJECTS if quick else MAX_SUBJECTS_FULL

    total = len(datasets) * len(tokenizer_names) * len(vocab_sizes) * len(seeds)
    logger.info(f"Starting comparison: {len(tokenizer_names)} tokenizers × "
                f"{len(datasets)} datasets × {len(vocab_sizes)} vocab sizes × "
                f"{len(seeds)} seeds = {total} runs (×2 log variants)")

    for ds_name in datasets:
        info = DATASET_INFO[ds_name]
        cv_strategy = info["cv_strategy"]

        # Load dataset
        logger.info(f"\n{'='*60}\nDataset: {ds_name}\n{'='*60}")
        subjects = list(range(1, (n_subjects_limit or info["n_subjects"]) + 1))
        try:
            data = load_dataset(ds_name, subjects=subjects)
        except Exception as e:
            logger.error(f"Failed to load {ds_name}: {e}")
            continue

        # Stack per-subject data into single arrays
        all_epochs, all_labels, all_groups = [], [], []
        for subj_id, subj_data in sorted(data.items()):
            all_epochs.append(subj_data["epochs"])
            all_labels.append(subj_data["labels"])
            all_groups.append(np.full(len(subj_data["labels"]), subj_id))
        # B24: PhysioNet MI subjects have different epoch lengths (721 vs 577).
        # Truncate all to the minimum length before concatenation.
        min_t = min(e.shape[2] for e in all_epochs)
        all_epochs = [e[:, :, :min_t] for e in all_epochs]
        epochs = np.concatenate(all_epochs, axis=0)
        labels = np.concatenate(all_labels, axis=0)
        groups = np.concatenate(all_groups, axis=0)

        logger.info(f"Loaded: {epochs.shape}, {len(np.unique(labels))} classes, "
                    f"{len(np.unique(groups))} subjects")

        for tok_name in tokenizer_names:
            if tok_name not in TOKENIZER_REGISTRY:
                logger.warning(f"Unknown tokenizer: {tok_name}")
                continue
            tok_cls = TOKENIZER_REGISTRY[tok_name]

            # Baselines don't use vocab_size — run once with V=0
            if tok_name in ("PSD", "EEGNet", "SSVEP_FFT"):
                effective_vocab_sizes = [0]
            else:
                effective_vocab_sizes = vocab_sizes

            # SSVEP_FFT only applies to SSVEP datasets
            if tok_name == "SSVEP_FFT" and "ssvep" not in ds_name:
                continue

            for V in effective_vocab_sizes:
                # O13: Determine if seeds can run in parallel.
                # GPU-bound tokenizers (VQ-VAE, EEGNet, SSVEP_FFT) must be
                # serialised to avoid GPU contention. CPU-bound tokenizers
                # (BPE, Unigram, WordPiece, PSD) can run seeds concurrently.
                # B22: Parallel seed execution causes deadlocks (tqdm + logging
                # + LOSO cache race condition in threads). Run serially.
                max_workers = 1

                def _run_one_seed(seed, _tok_name=tok_name, _ds_name=ds_name,
                                  _V=V, _tok_cls=tok_cls,
                                  _cv_strategy=cv_strategy,
                                  _epochs=epochs, _labels=labels,
                                  _groups=groups):
                    """Execute a single seed; returns (seed, results, elapsed) or None if cached."""
                    # Check if BOTH log variants already exist
                    both_exist = all(
                        _result_exists(_tok_name, _ds_name, _V, seed, lt)
                        for lt in [False, True]
                    )
                    if both_exist:
                        logger.info(f"  SKIP (cached): {_tok_name} V={_V} seed={seed}")
                        return None

                    logger.info(f"\n  {_tok_name} | V={_V} | seed={seed}")

                    t0 = time.perf_counter()
                    try:
                        results = _run_tokenizer_cv(
                            _epochs, _labels, _groups,
                            _tok_cls, _tok_name, _V, _cv_strategy, seed, _ds_name)
                    except Exception as e:
                        import traceback
                        logger.error(f"  FAILED: {e}\n{traceback.format_exc()}")
                        return None

                    elapsed = time.perf_counter() - t0
                    return (seed, results, elapsed)

                # Submit seeds to thread pool
                if max_workers > 1 and len(seeds) > 1:
                    futures = {}
                    with ThreadPoolExecutor(max_workers=max_workers) as pool:
                        for seed in seeds:
                            futures[pool.submit(_run_one_seed, seed)] = seed
                        seed_results = []
                        for future in as_completed(futures):
                            result = future.result()
                            if result is not None:
                                seed_results.append(result)
                else:
                    # Serial execution for GPU-bound or single seed
                    seed_results = []
                    for seed in seeds:
                        result = _run_one_seed(seed)
                        if result is not None:
                            seed_results.append(result)

                # Write results to CSV (serial, after all seeds complete)
                for seed, results, elapsed in seed_results:
                    # Save one row per log variant
                    for lt in [False, True]:
                        if _result_exists(tok_name, ds_name, V, seed, lt):
                            continue
                        metrics_lr, metrics_rf = results[lt]
                        row = {
                            "tokenizer": tok_name,
                            "dataset": ds_name,
                            "vocab_size": V,
                            "seed": seed,
                            "log_transform": lt,
                            "n_subjects": len(np.unique(groups)),
                            "elapsed_s": round(elapsed, 1),
                            **{f"lr_{k}": v for k, v in metrics_lr.items()},
                            **{f"rf_{k}": v for k, v in metrics_rf.items()},
                        }
                        append_csv(row, CSV_PATH)
                        # Update in-memory cache to prevent duplicates
                        with _DONE_KEYS_LOCK:
                            if _DONE_KEYS is not None:
                                _DONE_KEYS.add((tok_name, ds_name, str(V),
                                                str(seed), str(lt)))

                    # Save per-fold details
                    fold_details = results.get("_fold_details", [])
                    for fd in fold_details:
                        fold_row = {
                            "tokenizer": tok_name, "dataset": ds_name,
                            "vocab_size": V, "seed": seed, **fd,
                        }
                        append_csv(fold_row, PERFOLD_CSV)

                    metrics_lr, metrics_rf = results[False]
                    logger.info(
                        f"  raw: LR bal={metrics_lr['balanced_accuracy']:.3f} "
                        f"κ={metrics_lr['kappa']:.3f} | "
                        f"RF bal={metrics_rf['balanced_accuracy']:.3f} "
                        f"κ={metrics_rf['kappa']:.3f}"
                    )
                    metrics_lr, metrics_rf = results[True]
                    logger.info(
                        f"  log: LR bal={metrics_lr['balanced_accuracy']:.3f} "
                        f"κ={metrics_lr['kappa']:.3f} | "
                        f"RF bal={metrics_rf['balanced_accuracy']:.3f} "
                        f"κ={metrics_rf['kappa']:.3f} | "
                        f"{elapsed:.1f}s"
                    )

    logger.info(f"\nAll results saved to {CSV_PATH}")


# ─── O18: Pipeline-parallel comparison ─────────────────────────────────────

# Tokenizers that are CPU-only (no GPU contention)
_CPU_TOKENIZERS = {"BPE", "Unigram", "WordPiece", "RandomMerge", "PSD"}
# Tokenizers that use GPU (must run serially to avoid VRAM contention)
_GPU_TOKENIZERS = {"VQ-VAE", "EEGNet", "SSVEP_FFT"}


def _run_single_task(ds_name, tok_name, vocab_sizes, seeds, quick,
                     n_subjects_limit, n_jobs_override=None):
    """Run one (dataset, tokenizer) combination with all vocab_sizes × seeds.

    This function is designed to be called from a ThreadPoolExecutor.
    It loads data, runs CV, and writes results — fully self-contained.

    n_jobs_override controls inner parallelism (joblib) to avoid
    over-subscription when multiple tasks run concurrently.
    """
    import eeg_tokenizers.config as _cfg
    import eeg_tokenizers.bpe_engine as _bpe
    from eeg_tokenizers.tokenizers import bpe as _bpe_tok
    old_n_jobs = _cfg.N_JOBS
    if n_jobs_override is not None:
        # O18: Disable inner joblib parallelism (set N_JOBS=1) when running
        # multiple tasks concurrently. Joblib's loky reusable executor is
        # not thread-safe and causes ShutdownExecutorError when shared.
        _cfg.N_JOBS = n_jobs_override
        _bpe.N_JOBS = n_jobs_override
        _bpe_tok.N_JOBS = n_jobs_override

    info = DATASET_INFO[ds_name]
    cv_strategy = info["cv_strategy"]

    subjects = list(range(1, (n_subjects_limit or info["n_subjects"]) + 1))
    try:
        data = load_dataset(ds_name, subjects=subjects)
    except Exception as e:
        logger.error(f"[parallel] Failed to load {ds_name}: {e}")
        return []

    all_epochs, all_labels, all_groups = [], [], []
    for subj_id, subj_data in sorted(data.items()):
        all_epochs.append(subj_data["epochs"])
        all_labels.append(subj_data["labels"])
        all_groups.append(np.full(len(subj_data["labels"]), subj_id))
    min_t = min(e.shape[2] for e in all_epochs)
    all_epochs = [e[:, :, :min_t] for e in all_epochs]
    epochs = np.concatenate(all_epochs, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    groups = np.concatenate(all_groups, axis=0)

    tok_cls = TOKENIZER_REGISTRY.get(tok_name)
    if tok_name in ("PSD", "EEGNet", "SSVEP_FFT"):
        effective_vocab_sizes = [0]
    else:
        effective_vocab_sizes = vocab_sizes
    if tok_name == "SSVEP_FFT" and "ssvep" not in ds_name:
        return []

    results_collected = []
    try:
        for V in effective_vocab_sizes:
            for seed in seeds:
                both_exist = all(
                    _result_exists(tok_name, ds_name, V, seed, lt)
                    for lt in [False, True]
                )
                if both_exist:
                    logger.info(f"  [par] SKIP (cached): {tok_name}/{ds_name} V={V} seed={seed}")
                    continue

                logger.info(f"  [par] {tok_name}/{ds_name} V={V} seed={seed}")
                t0 = time.perf_counter()
                try:
                    results = _run_tokenizer_cv(
                        epochs, labels, groups,
                        tok_cls, tok_name, V, cv_strategy, seed, ds_name)
                except Exception as e:
                    import traceback
                    logger.error(f"  [par] FAILED: {tok_name}/{ds_name}: {e}\n"
                                 f"{traceback.format_exc()}")
                    continue
                elapsed = time.perf_counter() - t0

                # Write results to CSV immediately (thread-safe via filelock)
                for lt in [False, True]:
                    if _result_exists(tok_name, ds_name, V, seed, lt):
                        continue
                    metrics_lr, metrics_rf = results[lt]
                    row = {
                        "tokenizer": tok_name, "dataset": ds_name,
                        "vocab_size": V, "seed": seed, "log_transform": lt,
                        "n_subjects": len(np.unique(groups)),
                        "elapsed_s": round(elapsed, 1),
                        **{f"lr_{k}": v for k, v in metrics_lr.items()},
                        **{f"rf_{k}": v for k, v in metrics_rf.items()},
                    }
                    append_csv(row, CSV_PATH)
                    with _DONE_KEYS_LOCK:
                        if _DONE_KEYS is not None:
                            _DONE_KEYS.add((tok_name, ds_name, str(V),
                                            str(seed), str(lt)))

                fold_details = results.get("_fold_details", [])
                for fd in fold_details:
                    append_csv({"tokenizer": tok_name, "dataset": ds_name,
                                "vocab_size": V, "seed": seed, **fd}, PERFOLD_CSV)

                metrics_lr, _ = results[False]
                results_collected.append((tok_name, ds_name, V, seed, elapsed,
                                          metrics_lr.get("kappa", 0)))
                logger.info(f"  [par] {tok_name}/{ds_name} V={V} seed={seed} "
                            f"done in {elapsed:.1f}s (κ={metrics_lr.get('kappa',0):.3f})")
    finally:
        # Restore N_JOBS to avoid side effects
        if n_jobs_override is not None:
            _cfg.N_JOBS = old_n_jobs
            _bpe.N_JOBS = old_n_jobs

    return results_collected


def run_comparison_parallel(datasets: list[str] | None = None,
                            tokenizer_names: list[str] | None = None,
                            vocab_sizes: list[int] | None = None,
                            seeds: list[int] | None = None,
                            quick: bool = False,
                            max_cpu_parallel: int = 3) -> None:
    """
    Pipeline-parallel tokenizer comparison (O18).

    Runs CPU-bound tokenizers in parallel (up to max_cpu_parallel workers),
    with each worker using N_JOBS/max_cpu_parallel cores. GPU-bound tokenizers
    run serially after CPU tasks complete.

    This dramatically improves throughput when multiple tokenizers are
    evaluated: instead of sequential BPE→Unigram→WordPiece, all three
    run concurrently, each on 2-3 cores.

    Parameters
    ----------
    datasets, tokenizer_names, vocab_sizes, seeds, quick
        Same as run_comparison().
    max_cpu_parallel : int
        Maximum number of CPU tokenizers to run in parallel (default 3).
    """
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

    if datasets is None:
        datasets = list(DATASET_INFO.keys())
    if tokenizer_names is None:
        tokenizer_names = TOKENIZER_NAMES
    if vocab_sizes is None:
        vocab_sizes = QUICK_VOCAB_SIZES if quick else DEFAULT_VOCAB_SIZES
    if seeds is None:
        seeds = QUICK_SEEDS if quick else RANDOM_SEEDS
    n_subjects_limit = QUICK_N_SUBJECTS if quick else MAX_SUBJECTS_FULL

    # Partition into CPU and GPU tasks
    cpu_tasks = []
    gpu_tasks = []
    for ds_name in datasets:
        for tok_name in tokenizer_names:
            if tok_name not in TOKENIZER_REGISTRY:
                continue
            if tok_name == "SSVEP_FFT" and "ssvep" not in ds_name:
                continue
            task = (ds_name, tok_name)
            if tok_name in _GPU_TOKENIZERS:
                gpu_tasks.append(task)
            else:
                cpu_tasks.append(task)

    total_tasks = len(cpu_tasks) + len(gpu_tasks)
    logger.info(f"O18 parallel comparison: {len(cpu_tasks)} CPU tasks + "
                f"{len(gpu_tasks)} GPU tasks = {total_tasks} total")

    # Each CPU worker gets N_JOBS // max_cpu_parallel cores
    n_jobs_per_worker = max(1, N_JOBS // max_cpu_parallel)
    all_results = []
    _results_lock = threading.Lock()
    t_start = time.perf_counter()

    # ── O18b: CPU ∥ GPU overlap ──────────────────────────────────────────
    # CPU tasks run in ProcessPool (bypass GIL for dict/set/heap loops).
    # GPU tasks run serially in a separate thread (one GPU, no contention).
    # Both groups start simultaneously → wall time ≈ max(CPU, GPU).

    def _run_gpu_tasks():
        """Run all GPU tasks serially in this thread."""
        gpu_results = []
        for ds_name, tok_name in gpu_tasks:
            try:
                results = _run_single_task(
                    ds_name, tok_name, vocab_sizes, seeds, quick,
                    n_subjects_limit, None)  # full N_JOBS for GPU tasks
                gpu_results.extend(results)
                logger.info(f"  GPU task {tok_name}/{ds_name}: "
                            f"{len(results)} results")
            except Exception as e:
                logger.error(f"  GPU task {tok_name}/{ds_name} FAILED: {e}")
        with _results_lock:
            all_results.extend(gpu_results)

    # Start GPU thread (runs concurrently with CPU ProcessPool)
    gpu_thread = None
    if gpu_tasks:
        logger.info(f"Starting {len(gpu_tasks)} GPU tasks (serial, background thread)")
        gpu_thread = threading.Thread(target=_run_gpu_tasks, daemon=False)
        gpu_thread.start()

    # CPU tasks: ProcessPool (bypass GIL)
    if cpu_tasks:
        logger.info(f"Starting {len(cpu_tasks)} CPU tasks "
                    f"({max_cpu_parallel} workers x {n_jobs_per_worker} cores)")
        from concurrent.futures import ProcessPoolExecutor as _PPE
        with _PPE(max_workers=max_cpu_parallel) as pool:
            futures = {}
            for ds_name, tok_name in cpu_tasks:
                f = pool.submit(
                    _run_single_task,
                    ds_name, tok_name, vocab_sizes, seeds, quick,
                    n_subjects_limit, 1)
                futures[f] = (ds_name, tok_name)

            for future in as_completed(futures):
                ds_name, tok_name = futures[future]
                try:
                    results = future.result()
                    with _results_lock:
                        all_results.extend(results)
                    logger.info(f"  CPU task {tok_name}/{ds_name}: "
                                f"{len(results)} results")
                except Exception as e:
                    logger.error(f"  CPU task {tok_name}/{ds_name} FAILED: {e}")

    cpu_time = time.perf_counter() - t_start

    # Wait for GPU thread to finish
    if gpu_thread is not None:
        gpu_thread.join()

    total_time = time.perf_counter() - t_start
    logger.info(f"\nO18b parallel done: {len(all_results)} results in {total_time:.1f}s "
                f"(CPU finished at {cpu_time:.1f}s, wall={total_time:.1f}s)")
    logger.info(f"All results saved to {CSV_PATH}")
