"""
BPE tokenizer — wrapper around the existing bpe_engine from Paper 1.
"""
from __future__ import annotations

import numpy as np
from pathlib import Path

from .base import BaseTokenizer
from ..bpe_engine import BPEVocab, train_bpe, apply_bpe_batch
from ..config import N_JOBS


class BPETokenizer(BaseTokenizer):
    """Standard Byte Pair Encoding tokenizer for EEG integer sequences."""

    name = "BPE"

    def __init__(self):
        self._vocab: BPEVocab | None = None

    def train(self, sequences: list[list[int]], vocab_size: int,
              base_vocab_size: int = 64,
              max_train_tokens: int | None = None) -> None:
        self._vocab = train_bpe(sequences, vocab_size=vocab_size,
                                base_vocab_size=base_vocab_size,
                                max_train_tokens=max_train_tokens)

    def encode(self, sequences: list[list[int]]) -> list[list[int]]:
        assert self._vocab is not None, "Call train() or load() first"
        return apply_bpe_batch(sequences, self._vocab, n_jobs=N_JOBS)

    def get_vocab_size(self) -> int:
        assert self._vocab is not None
        return self._vocab.vocab_size

    def save(self, path: str | Path) -> None:
        assert self._vocab is not None
        self._vocab.save(str(path))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        tok = cls()
        tok._vocab = BPEVocab.load(str(path))
        return tok

    def _state_fingerprint(self) -> str:
        if self._vocab is None:
            return "BPE_untrained"
        import hashlib
        return hashlib.md5(str(self._vocab.merges).encode()).hexdigest()
