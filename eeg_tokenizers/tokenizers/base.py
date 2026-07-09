"""
Abstract base class for all EEG tokenizers.

Every tokenizer must implement:
  - train(sequences, vocab_size) → fit on training data
  - encode(sequences) → list of token sequences
  - vocab_size → current vocabulary size
  - save / load → persist to / restore from disk
  - histograms(epochs, method, n_bins) → (n_trials, n_ch * V) feature matrix

The histogram pipeline (quantize → encode → histogram → L1-normalize) is
shared across all tokenizers and implemented in the base class.
"""
from __future__ import annotations

import abc
import hashlib
import json
import numpy as np
from pathlib import Path
from typing import Optional

from ..config import N_JOBS, CACHE_DIR, DEFAULT_N_BINS, DEFAULT_QUANT_METHOD
from ..quantization import quantize


# ── Disk + memory cache for histograms ────────────────────────────────────────
_HIST_CACHE_DIR = CACHE_DIR / "hist_cache"
_MEM_CACHE: dict[str, np.ndarray] = {}


class BaseTokenizer(abc.ABC):
    """Abstract tokenizer interface for EEG integer sequences."""

    name: str = "base"

    # ── Core abstract methods ──────────────────────────────────────────────────

    @abc.abstractmethod
    def train(self, sequences: list[list[int]], vocab_size: int,
              base_vocab_size: int = 64) -> None:
        """Fit tokenizer on training sequences."""
        ...

    @abc.abstractmethod
    def encode(self, sequences: list[list[int]]) -> list[list[int]]:
        """Encode integer sequences into token sequences."""
        ...

    @abc.abstractmethod
    def get_vocab_size(self) -> int:
        """Return current effective vocabulary size."""
        ...

    @abc.abstractmethod
    def save(self, path: str | Path) -> None:
        """Persist tokenizer state to disk."""
        ...

    @classmethod
    @abc.abstractmethod
    def load(cls, path: str | Path) -> "BaseTokenizer":
        """Load tokenizer from disk."""
        ...

    # ── Shared histogram pipeline ─────────────────────────────────────────────

    def histograms(self, epochs: np.ndarray,
                   method: str = DEFAULT_QUANT_METHOD,
                   n_bins: int = DEFAULT_N_BINS,
                   log_transform: bool = False,
                   precomputed_codes: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Convert EEG epochs → quantize → encode → per-channel histogram features.

        Parameters
        ----------
        epochs : (n_trials, n_ch, n_time)
        method : quantization method
        n_bins : number of quantization bins
        log_transform : if True, apply log1p after L1-normalisation
        precomputed_codes : optional (n_trials*n_ch, n_time) pre-quantized array

        Returns
        -------
        (n_trials, n_ch * vocab_size) histogram features.
        """
        n_trials, n_ch, n_time = epochs.shape
        V = self.get_vocab_size()
        n_total = n_trials * n_ch

        # Quantize all channels (or use precomputed)
        if precomputed_codes is not None:
            codes_flat = precomputed_codes
        else:
            flat = epochs.reshape(-1, n_time)
            codes_flat, _ = quantize(flat, method, n_bins, normalize=True)

        # Convert to list of lists and encode
        seq_list = codes_flat.tolist()  # O5: vectorised tolist()
        encoded = self.encode(seq_list)

        # Vectorised histogram: build COO indices then bincount
        # Pre-allocate by computing total length to avoid repeated concat
        lengths = []
        for seq in encoded:
            if seq:
                lengths.append(len(seq))
            else:
                lengths.append(0)
        total_len = sum(lengths)

        if total_len > 0:
            rows = np.empty(total_len, dtype=np.int64)
            cols = np.empty(total_len, dtype=np.int64)
            pos = 0
            for idx, seq in enumerate(encoded):
                if not seq:
                    continue
                n = len(seq)
                rows[pos:pos + n] = idx
                cols[pos:pos + n] = seq
                pos += n
            rows = rows[:pos]
            cols = cols[:pos]
            # Filter valid codes
            valid = (cols >= 0) & (cols < V)
            if not valid.all():
                rows = rows[valid]
                cols = cols[valid]
            flat_idx = rows * V + cols
            counts_flat = np.bincount(flat_idx, minlength=n_total * V)
            histograms = counts_flat[:n_total * V].reshape(
                n_trials, n_ch, V).astype(np.float32)
        else:
            histograms = np.zeros((n_trials, n_ch, V), dtype=np.float32)

        # L1-normalise per channel
        sums = histograms.sum(axis=-1, keepdims=True)
        histograms = histograms / (sums + 1e-10)

        # Optional log transform (compresses dynamic range, helps LogReg)
        if log_transform:
            histograms = np.log1p(histograms * 1000)

        return histograms.reshape(n_trials, -1)

    def cached_histograms(self, epochs: np.ndarray,
                          method: str = DEFAULT_QUANT_METHOD,
                          n_bins: int = DEFAULT_N_BINS,
                          log_transform: bool = False) -> np.ndarray:
        """Histogram pipeline with disk + memory caching."""
        suffix = "_log" if log_transform else ""
        key = self._cache_key(epochs, method, n_bins) + suffix
        cache_path = _HIST_CACHE_DIR / f"{key}.npz"

        # Memory cache
        key_str = str(cache_path)
        if key_str in _MEM_CACHE:
            return _MEM_CACHE[key_str]

        # Disk cache
        if cache_path.exists():
            data = np.load(cache_path)
            result = data["hist"]
            _MEM_CACHE[key_str] = result
            return result

        # Compute
        result = self.histograms(epochs, method, n_bins, log_transform=log_transform)
        _HIST_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, hist=result)
        _MEM_CACHE[key_str] = result
        return result

    def _cache_key(self, epochs: np.ndarray, method: str, n_bins: int) -> str:
        """Build cache key from tokenizer state + data fingerprint."""
        tok_hash = hashlib.md5(self._state_fingerprint().encode()).hexdigest()[:12]
        n, c, t = epochs.shape
        n_sample = min(8, n)
        sample = np.concatenate([epochs[:n_sample].ravel(),
                                  epochs[-n_sample:].ravel()])
        data_hash = hashlib.md5(sample.tobytes()).hexdigest()[:12]
        return f"{self.name}_t{tok_hash}_d{data_hash}_{method}_b{n_bins}_n{n}_c{c}_t{t}"

    def _state_fingerprint(self) -> str:
        """Override to provide a unique string for the trained tokenizer state."""
        return f"{self.name}_{self.get_vocab_size()}"
