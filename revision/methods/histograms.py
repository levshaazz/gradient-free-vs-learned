"""Aggregate a fixed intact token stream into flat and temporal histograms."""

import numpy as np


def histogram_pair(encoded, token_widths, n_samples, window_size, vocab, covered_samples):
    """Return matrices per signal, preserving all tokens even at boundaries."""
    counts_per_signal = np.fromiter(map(len, encoded), dtype=np.int64, count=len(encoded))
    if not len(encoded) or not np.all(counts_per_signal > 0):
        raise ValueError("Every channel must emit at least one token")
    tokens = np.concatenate(encoded).astype(np.int64, copy=False)
    if not np.all((tokens >= 0) & (tokens < vocab)):
        raise ValueError("Token outside fitted vocabulary")
    widths = token_widths[tokens]
    first = np.cumsum(counts_per_signal) - counts_per_signal
    offsets = np.cumsum(widths, dtype=np.int64) - widths
    if not np.all(np.add.reduceat(widths, first) == covered_samples):
        raise ValueError("Token spans do not partition the expected sample coverage")

    signals = np.repeat(np.arange(len(encoded)), counts_per_signal)
    local_starts = offsets - np.repeat(offsets[first], counts_per_signal)
    windows = (2 * local_starts + widths) // (2 * window_size)
    n_windows = (n_samples + window_size - 1) // window_size
    if not np.all((windows >= 0) & (windows < n_windows)):
        raise ValueError("Token midpoint outside the epoch")

    flat = np.bincount(signals * vocab + tokens, minlength=len(encoded) * vocab)
    flat = flat.reshape(len(encoded), vocab).astype(np.float32)
    flat /= flat.sum(axis=-1, keepdims=True) + 1e-10
    temporal = np.bincount((signals * n_windows + windows) * vocab + tokens,
                           minlength=len(encoded) * n_windows * vocab)
    temporal = temporal.reshape(len(encoded), n_windows, vocab).astype(np.float32)
    temporal /= temporal.sum(axis=-1, keepdims=True) + 1e-10
    return flat, temporal
