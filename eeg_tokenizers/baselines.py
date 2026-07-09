"""
Baseline classifiers for the Gradient-Free vs Learned comparison.

EEGNet-lite and SSVEP_FFT — adapted from Paper 1 (Waveform-or-Rhythm).
These operate on raw EEG epochs (n_trials, n_ch, n_time) and produce
predictions directly, bypassing the tokenization pipeline entirely.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

from .config import (
    DEVICE, FREQ_BANDS, LOGREG_C, LOGREG_MAX_ITER, LOGREG_SOLVER,
    LOGREG_CLASS_WEIGHT, LOGREG_TOL,
)
from .utils import get_logger

logger = get_logger("baselines")

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


# ─── EEGNet-lite ─────────────────────────────────────────────────────────────

if _HAS_TORCH:
    class EEGNetLite(nn.Module):
        """Compact EEGNet (Lawhern et al. 2018) for raw EEG classification."""

        def __init__(self, n_channels: int, n_times: int, n_classes: int,
                     F1: int = 8, D: int = 2, F2: int = 16, dropout: float = 0.25):
            super().__init__()
            # Temporal convolution
            self.conv1 = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
            self.bn1 = nn.BatchNorm2d(F1)
            # Depthwise spatial convolution
            self.conv2 = nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False)
            self.bn2 = nn.BatchNorm2d(F1 * D)
            self.pool1 = nn.AvgPool2d((1, 4))
            self.drop1 = nn.Dropout(dropout)
            # Separable convolution
            self.conv3 = nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, 8), bias=False)
            self.bn3 = nn.BatchNorm2d(F2)
            self.pool2 = nn.AvgPool2d((1, 8))
            self.drop2 = nn.Dropout(dropout)

            # Compute flattened feature size
            with torch.no_grad():
                dummy = torch.zeros(1, 1, n_channels, n_times)
                x = self.pool1(F.elu(self.bn2(self.conv2(self.bn1(self.conv1(dummy))))))
                x = self.pool2(F.elu(self.bn3(self.conv3(x))))
                self._flat_features = x.numel()

            self.fc = nn.Linear(self._flat_features, n_classes)

        def forward(self, x):
            # x: (B, 1, C, T)
            x = self.bn1(self.conv1(x))
            x = self.drop1(self.pool1(F.elu(self.bn2(self.conv2(x)))))
            x = self.drop2(self.pool2(F.elu(self.bn3(self.conv3(x)))))
            return self.fc(x.flatten(1))


def classify_eegnet(X_train, y_train, X_test, sfreq=256,
                    n_epochs=50, lr=1e-3, batch_size=64, **kwargs):
    """
    Train EEGNet-lite on raw EEG and predict.

    Parameters
    ----------
    X_train : (n_train, n_ch, n_time) float array
    y_train : (n_train,) int labels
    X_test : (n_test, n_ch, n_time) float array
    Returns: (y_pred, y_proba)
    """
    if not _HAS_TORCH:
        # Fallback: PSD + LogReg
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        X_tr = _psd_features_flat(X_train, sfreq)
        X_te = _psd_features_flat(X_test, sfreq)
        sc = StandardScaler().fit(X_tr)
        clf = LogisticRegression(max_iter=500, C=1.0, solver='saga',
                                  class_weight='balanced')
        clf.fit(sc.transform(X_tr), y_train)
        return clf.predict(sc.transform(X_te)), clf.predict_proba(sc.transform(X_te))

    n_ch, n_time = X_train.shape[1], X_train.shape[2]
    n_classes = len(np.unique(y_train))

    model = EEGNetLite(n_ch, n_time, n_classes).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    criterion = nn.CrossEntropyLoss()

    # Validation split (10%)
    n = len(X_train)
    rng = np.random.RandomState(42)
    perm = rng.permutation(n)
    n_val = max(1, n // 10)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    X_tr_t = torch.tensor(X_train[tr_idx], dtype=torch.float32).unsqueeze(1)
    y_tr_t = torch.tensor(y_train[tr_idx], dtype=torch.long)
    X_val_t = torch.tensor(X_train[val_idx], dtype=torch.float32).unsqueeze(1).to(DEVICE)
    y_val_t = torch.tensor(y_train[val_idx], dtype=torch.long).to(DEVICE)

    dataset = torch.utils.data.TensorDataset(X_tr_t, y_tr_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    patience = 7

    # O17: AMP for faster training on CUDA (2-3× throughput on Ampere+)
    use_amp = (DEVICE == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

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

        # Validation
        model.eval()
        with torch.no_grad():
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    val_loss = criterion(model(X_val_t), y_val_t).item()
            else:
                val_loss = criterion(model(X_val_t), y_val_t).item()
        model.train()

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(DEVICE).eval()

    # Predict
    X_te_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)
    with torch.no_grad():
        logits = model(X_te_t)
        y_proba = F.softmax(logits, dim=1).cpu().numpy()
        y_pred = logits.argmax(dim=1).cpu().numpy()

    return y_pred, y_proba


# ─── SSVEP FFT baseline ─────────────────────────────────────────────────────

def classify_ssvep_fft(X_train, y_train, X_test, sfreq=256, **kwargs):
    """
    FFT power spectrum (1-45 Hz) → PCA → LogReg.
    Designed for SSVEP where frequency peaks are the discriminative signal.

    Parameters
    ----------
    X_train, X_test : (n_trials, n_ch, n_time) float arrays
    Returns: (y_pred, y_proba)
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import TruncatedSVD

    def _fft_features(X, fs):
        n_trials, n_ch, n_t = X.shape
        # Hann window to reduce spectral leakage
        window = np.hanning(n_t)
        X_windowed = X * window[np.newaxis, np.newaxis, :]
        # Real FFT
        fft_vals = np.fft.rfft(X_windowed, axis=-1)
        power = np.abs(fft_vals) ** 2
        freqs = np.fft.rfftfreq(n_t, d=1.0 / fs)
        # Keep 1-45 Hz
        mask = (freqs >= 1) & (freqs <= 45)
        ps = np.log1p(power[:, :, mask])
        return ps.reshape(n_trials, -1)

    X_tr = _fft_features(X_train, sfreq)
    X_te = _fft_features(X_test, sfreq)

    # PCA reduction if needed
    if X_tr.shape[1] > 512:
        n_comp = min(512, X_tr.shape[0] - 1, X_tr.shape[1])
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        X_tr = svd.fit_transform(X_tr)
        X_te = svd.transform(X_te)

    sc = StandardScaler().fit(X_tr)
    X_tr = sc.transform(X_tr)
    X_te = sc.transform(X_te)

    clf = LogisticRegression(
        max_iter=LOGREG_MAX_ITER, C=LOGREG_C, solver=LOGREG_SOLVER,
        class_weight=LOGREG_CLASS_WEIGHT, tol=LOGREG_TOL,
    )
    clf.fit(X_tr, y_train)
    return clf.predict(X_te), clf.predict_proba(X_te)


def _psd_features_flat(X, sfreq):
    """Compute PSD features (helper for fallback)."""
    n_trials, n_ch, n_t = X.shape
    nperseg = min(256, n_t)
    flat = X.reshape(-1, n_t)
    freqs, pxx = welch(flat, fs=sfreq, nperseg=nperseg, axis=-1)
    log_pxx = np.log1p(pxx).reshape(n_trials, n_ch, -1)

    bands = list(FREQ_BANDS.values())
    features = np.zeros((n_trials, n_ch, len(bands)), dtype=np.float32)
    for bi, (lo, hi) in enumerate(bands):
        mask = (freqs >= lo) & (freqs <= hi)
        if mask.any():
            features[:, :, bi] = log_pxx[:, :, mask].mean(axis=-1)
    return features.reshape(n_trials, -1)
