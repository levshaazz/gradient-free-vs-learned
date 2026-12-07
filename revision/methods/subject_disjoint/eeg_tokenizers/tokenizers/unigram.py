"""
Unigram tokenizer for EEG integer sequences.

Implements the Unigram language model tokenization (Kudo, 2018).
Unlike BPE which greedily merges the most frequent pair, Unigram:
1. Starts with a large initial vocabulary (base tokens + frequent bigrams/trigrams)
2. Uses EM to estimate token probabilities (E-step: Viterbi, M-step: recount)
3. Iteratively prunes tokens with lowest marginal likelihood contribution
4. Until desired vocab_size is reached

Optimized for EEG integer sequences (short alphabet, long sequences).
"""
from __future__ import annotations

import math
import numpy as np
from collections import Counter
from pathlib import Path

from .base import BaseTokenizer
from ..utils import get_logger, save_json, load_json

logger = get_logger("unigram")

# ─── Numba-accelerated Viterbi DP ─────────────────────────────────────────────
try:
    import numba

    @numba.njit(cache=True)
    def _viterbi_numba(seq_arr, log_probs_arr, piece_keys, piece_idx_arr,
                       max_len):
        """Numba-accelerated Viterbi DP for integer sequences.

        Parameters
        ----------
        seq_arr : int32 array (n,) — input sequence
        log_probs_arr : float64 array (n_pieces,) — log prob per piece
        piece_keys : int64 array (n_entries,) — hash keys for piece lookup
        piece_idx_arr : int32 array (n_entries,) — piece idx for each hash entry
        max_len : int — maximum piece length

        Returns
        -------
        tokens : int32 array — optimal segmentation (piece indices), reversed
        n_tokens : int — number of valid tokens in output
        """
        n = len(seq_arr)
        INF = -1e30
        dp = np.full(n + 1, INF)
        bp = np.zeros(n + 1, dtype=numba.int32)
        bp_len = np.zeros(n + 1, dtype=numba.int32)
        dp[0] = 0.0

        # Build open-addressing hash table from piece_keys → piece_idx_arr
        n_entries = len(piece_keys)
        ht_size = 1
        while ht_size < n_entries * 2:
            ht_size *= 2
        ht_mask = ht_size - 1

        ht_keys = np.full(ht_size, -9223372036854775807, dtype=numba.int64)
        ht_idx = np.zeros(ht_size, dtype=numba.int32)
        ht_logp = np.full(ht_size, INF)

        for e in range(n_entries):
            k = piece_keys[e]
            slot = int(k & ht_mask)
            if slot < 0:
                slot += ht_size
            while ht_keys[slot] != -9223372036854775807:
                slot = (slot + 1) & ht_mask
            ht_keys[slot] = k
            ht_idx[slot] = piece_idx_arr[e]
            ht_logp[slot] = log_probs_arr[piece_idx_arr[e]]

        # DP forward pass
        for i in range(1, n + 1):
            for length in range(1, min(max_len, i) + 1):
                # Compute hash for seq[i-length:i]
                h = numba.int64(0)
                for j in range(i - length, i):
                    h = h * numba.int64(1000003) + numba.int64(seq_arr[j]) + numba.int64(1)
                # Lookup in hash table
                slot = int(h & ht_mask)
                if slot < 0:
                    slot += ht_size
                while True:
                    if ht_keys[slot] == -9223372036854775807:
                        break
                    if ht_keys[slot] == h:
                        score = dp[i - length] + ht_logp[slot]
                        if score > dp[i]:
                            dp[i] = score
                            bp[i] = ht_idx[slot]
                            bp_len[i] = numba.int32(length)
                        break
                    slot = (slot + 1) & ht_mask

        # Backtrack (reversed order)
        tokens = np.zeros(n, dtype=numba.int32)
        n_tokens = 0
        i = n
        while i > 0:
            length = bp_len[i]
            if length == 0:
                # Fallback: single-element piece hash
                val = seq_arr[i - 1]
                h = numba.int64(val) + numba.int64(1)
                slot = int(h & ht_mask)
                if slot < 0:
                    slot += ht_size
                found_idx = numba.int32(0)
                while True:
                    if ht_keys[slot] == -9223372036854775807:
                        break
                    if ht_keys[slot] == h:
                        found_idx = ht_idx[slot]
                        break
                    slot = (slot + 1) & ht_mask
                tokens[n_tokens] = found_idx
                n_tokens += 1
                i -= 1
            else:
                tokens[n_tokens] = bp[i]
                n_tokens += 1
                i -= length

        return tokens, n_tokens

    _HAS_NUMBA = True

except ImportError:
    _HAS_NUMBA = False


def _compute_piece_hash(piece):
    """Compute the same hash as the Numba kernel for a piece tuple."""
    h = np.int64(0)
    for val in piece:
        h = h * np.int64(1000003) + np.int64(val) + np.int64(1)
    return int(h)


class UnigramTokenizer(BaseTokenizer):
    """Unigram language model tokenizer for integer sequences."""

    name = "Unigram"

    def __init__(self):
        self._pieces: list[tuple[int, ...]] = []   # idx → base sequence
        self._log_probs: list[float] = []           # idx → log probability
        self._piece_to_idx: dict[tuple[int, ...], int] = {}
        self._base_vocab_size: int = 0

    def train(self, sequences: list[list[int]], vocab_size: int,
              base_vocab_size: int = 64, max_piece_len: int = 8,
              n_em_iterations: int = 3, shrink_factor: float = 0.8) -> None:
        self._base_vocab_size = base_vocab_size

        logger.info(f"Training Unigram: target V={vocab_size}, base={base_vocab_size}, "
                    f"{len(sequences)} seqs")

        # Step 1: Seed vocab with base tokens + frequent short n-grams
        seed_size = min(vocab_size * 3, vocab_size + 5000)

        # Count bigrams and trigrams only (fast, sufficient for EEG)
        ngram_counts: Counter = Counter()
        for seq in sequences:
            for n in range(2, min(max_piece_len + 1, len(seq) + 1)):
                for i in range(0, len(seq) - n + 1, max(1, n // 2)):  # stride for speed
                    ngram_counts[tuple(seq[i:i + n])] += 1

        # Build initial vocabulary
        self._pieces = []
        self._piece_to_idx = {}

        # Base tokens first
        for i in range(base_vocab_size):
            piece = (i,)
            self._pieces.append(piece)
            self._piece_to_idx[piece] = len(self._pieces) - 1

        # Add top n-grams
        n_extra = seed_size - base_vocab_size
        for ngram, _ in ngram_counts.most_common(max(n_extra, 0)):
            if ngram not in self._piece_to_idx:
                self._piece_to_idx[ngram] = len(self._pieces)
                self._pieces.append(ngram)

        n_tokens = len(self._pieces)
        self._log_probs = [-math.log(n_tokens)] * n_tokens
        logger.info(f"Initial vocab: {n_tokens} tokens")

        # Step 2: EM + pruning loop
        while len(self._pieces) > vocab_size:
            # E-step: Viterbi + count
            counts = self._e_step(sequences)

            # M-step: update log probs
            total = sum(counts)
            n_cur = len(self._pieces)
            for i in range(n_cur):
                self._log_probs[i] = math.log((counts[i] + 0.1) / (total + 0.1 * n_cur))

            # Prune
            target = max(vocab_size, int(n_cur * shrink_factor))
            n_remove = n_cur - target
            if n_remove <= 0:
                break

            # Score: count * log_prob (contribution to total log-likelihood)
            scores = []
            for i in range(n_cur):
                if len(self._pieces[i]) == 1:
                    continue  # never remove base tokens
                scores.append((i, counts[i] * self._log_probs[i]))

            scores.sort(key=lambda x: x[1])
            # Remove tokens with scores closest to zero (least useful).
            # Scores are count * log_prob (negative); most negative = most
            # useful.  After ascending sort the LAST entries are closest to
            # zero, so we take scores[-n_remove:].
            remove_set = set(idx for idx, _ in scores[-n_remove:])

            # Rebuild
            new_pieces = []
            new_log_probs = []
            new_idx_map = {}
            for i in range(n_cur):
                if i not in remove_set:
                    new_idx_map[i] = len(new_pieces)
                    new_pieces.append(self._pieces[i])
                    new_log_probs.append(self._log_probs[i])

            self._pieces = new_pieces
            self._log_probs = new_log_probs
            self._piece_to_idx = {p: i for i, p in enumerate(self._pieces)}
            logger.info(f"Pruned to {len(self._pieces)} tokens")

        # Final EM iterations
        for _ in range(n_em_iterations):
            counts = self._e_step(sequences)
            total = sum(counts)
            n_cur = len(self._pieces)
            for i in range(n_cur):
                self._log_probs[i] = math.log((counts[i] + 0.1) / (total + 0.1 * n_cur))

        logger.info(f"Unigram training complete: V={len(self._pieces)}")

    def _e_step(self, sequences: list[list[int]]) -> list[int]:
        """Viterbi segment all sequences and count token usage.

        O17: When Numba is available, Viterbi releases the GIL, so we use
        ThreadPoolExecutor for true parallelism without serialization overhead.
        """
        n_pieces = len(self._pieces)
        n_seqs = len(sequences)

        if n_seqs > 500 and _HAS_NUMBA:
            from concurrent.futures import ThreadPoolExecutor
            from ..config import N_JOBS
            import numpy as _np

            # Pre-build Numba arrays once (shared across threads)
            self._prepare_numba_arrays()

            # Partition into chunks
            chunk_size = max(1, n_seqs // N_JOBS)
            chunks = [sequences[i:i + chunk_size]
                      for i in range(0, n_seqs, chunk_size)]

            partial_counts = [None] * len(chunks)

            def _count_chunk(idx):
                local = _np.zeros(n_pieces, dtype=_np.int64)
                for seq in chunks[idx]:
                    tokens = self._viterbi(seq)
                    for t in tokens:
                        local[t] += 1
                partial_counts[idx] = local

            with ThreadPoolExecutor(max_workers=N_JOBS) as pool:
                list(pool.map(_count_chunk, range(len(chunks))))

            counts_arr = _np.zeros(n_pieces, dtype=_np.int64)
            for pc in partial_counts:
                counts_arr += pc
            return counts_arr.tolist()

        counts = [0] * n_pieces
        for seq in sequences:
            tokens = self._viterbi(seq)
            for t in tokens:
                counts[t] += 1
        return counts

    def _prepare_numba_arrays(self):
        """Pre-compute arrays for Numba Viterbi. Cache until vocab changes."""
        state = (tuple(self._pieces), tuple(self._log_probs))
        if getattr(self, "_numba_cache_state", None) == state:
            return self._numba_arrays
        n_pieces = len(self._pieces)
        log_probs_arr = np.array(self._log_probs, dtype=np.float64)
        piece_keys = np.empty(n_pieces, dtype=np.int64)
        piece_idx_arr = np.arange(n_pieces, dtype=np.int32)
        for i, piece in enumerate(self._pieces):
            piece_keys[i] = _compute_piece_hash(piece)
        # Guard: if hash collision detected, disable Numba path
        if len(set(piece_keys)) < n_pieces:
            logger.warning("Numba Viterbi hash collision detected — falling back to Python")
            self._numba_arrays = None
            self._numba_cache_n = len(self._pieces)
            self._numba_cache_state = state
            return None
        max_len = max((len(p) for p in self._pieces), default=1)
        self._numba_arrays = (log_probs_arr, piece_keys, piece_idx_arr, max_len)
        self._numba_cache_n = n_pieces
        self._numba_cache_state = state
        return self._numba_arrays

    def _viterbi(self, seq: list[int]) -> list[int]:
        """Viterbi segmentation — Numba-accelerated when available."""
        n = len(seq)
        if n == 0:
            return []

        # Fast path: Numba JIT
        if _HAS_NUMBA:
            result = self._prepare_numba_arrays()
            if result is not None:
                log_probs_arr, piece_keys, piece_idx_arr, max_len = result
                seq_arr = np.array(seq, dtype=np.int32)
                tokens_arr, n_tokens = _viterbi_numba(
                    seq_arr, log_probs_arr, piece_keys, piece_idx_arr, max_len)
                # Result is in reverse order — flip
                return tokens_arr[:n_tokens][::-1].tolist()

        # Fallback: pure Python
        max_len = max((len(p) for p in self._pieces), default=1)
        INF = float('-inf')

        # dp[i] = best log-prob to segment seq[:i]
        dp = [INF] * (n + 1)
        bp = [0] * (n + 1)  # back-pointer: piece index
        bp_len = [0] * (n + 1)  # back-pointer: piece length
        dp[0] = 0.0

        for i in range(1, n + 1):
            for length in range(1, min(max_len, i) + 1):
                piece = tuple(seq[i - length:i])
                idx = self._piece_to_idx.get(piece)
                if idx is not None:
                    score = dp[i - length] + self._log_probs[idx]
                    if score > dp[i]:
                        dp[i] = score
                        bp[i] = idx
                        bp_len[i] = length

        # Backtrack
        tokens = []
        i = n
        while i > 0:
            length = bp_len[i]
            if length == 0:
                # Fallback: single base token
                base_val = seq[i - 1]
                piece = (base_val,)
                idx = self._piece_to_idx.get(piece, 0)
                tokens.append(idx)
                i -= 1
            else:
                tokens.append(bp[i])
                i -= length

        tokens.reverse()
        return tokens

    def encode(self, sequences: list[list[int]]) -> list[list[int]]:
        return [self._viterbi(seq) for seq in sequences]

    def get_vocab_size(self) -> int:
        return len(self._pieces)

    def save(self, path: str | Path) -> None:
        data = {
            "name": self.name,
            "base_vocab_size": self._base_vocab_size,
            "pieces": [list(p) for p in self._pieces],
            "log_probs": self._log_probs,
        }
        save_json(data, path)

    @classmethod
    def load(cls, path: str | Path) -> "UnigramTokenizer":
        data = load_json(path)
        tok = cls()
        tok._base_vocab_size = data["base_vocab_size"]
        tok._pieces = [tuple(p) for p in data["pieces"]]
        tok._log_probs = data["log_probs"]
        tok._piece_to_idx = {p: i for i, p in enumerate(tok._pieces)}
        return tok

    def _state_fingerprint(self) -> str:
        import hashlib
        return hashlib.sha256(repr((self._pieces, self._log_probs)).encode()).hexdigest()
