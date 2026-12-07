"""
Random Merge baseline tokenizer.

Uses the same merge-based framework as BPE, but selects pairs to merge
at random instead of by frequency. This serves as a null hypothesis:
if BPE performs similarly to random merges, the merge structure is not
contributing meaningful information.
"""
from __future__ import annotations

import numpy as np
from collections import Counter, defaultdict
from pathlib import Path

from .base import BaseTokenizer
from ..bpe_engine import BPEVocab, apply_bpe_batch
from ..config import N_JOBS
from ..utils import get_logger, save_json, load_json

logger = get_logger("random_merge")


def train_random_merge(sequences: list[list[int]], n_merges: int,
                       base_vocab_size: int = 64,
                       seed: int = 42) -> BPEVocab:
    """
    Train a vocabulary with random merge selection.

    At each step, picks a random pair (that exists in the corpus) to merge.
    Uses the same BPEVocab data structure for compatibility.

    Optimised with linked-list + inverted index (same pattern as WordPiece O7):
      - Flatten all sequences into numpy arrays with sentinel separators
      - Build pair_positions mapping each pair to set of positions
      - For each merge: pick random pair, apply in-place, update incrementally
    """
    rng = np.random.RandomState(seed)
    vocab = BPEVocab(base_vocab_size=base_vocab_size)

    # --- Build linked-list representation for all sequences ---
    total_len = sum(len(s) for s in sequences)
    n_seqs = len(sequences)
    # Layout: [sentinel] [seq_0 tokens] [sentinel] [seq_1 tokens] ... [sentinel]
    n_nodes = total_len + n_seqs + 1
    ll_token = np.full(n_nodes, -1, dtype=np.int32)
    ll_next = np.full(n_nodes, -1, dtype=np.int32)
    ll_prev = np.full(n_nodes, -1, dtype=np.int32)

    pos = 0
    for seq_idx, seq in enumerate(sequences):
        pos += 1  # skip sentinel
        for t in seq:
            ll_token[pos] = t
            ll_next[pos - 1] = pos
            ll_prev[pos] = pos - 1
            pos += 1
        ll_next[pos - 1] = pos
        ll_prev[pos] = pos - 1

    # --- Vectorized initial pair counting ---
    real_mask = ll_token != -1
    real_indices = np.where(real_mask)[0]

    pair_counts: Counter = Counter()
    next_of_real = ll_next[real_indices]
    valid = (next_of_real >= 0) & (next_of_real < n_nodes)
    valid[valid] &= (ll_token[next_of_real[valid]] != -1)
    valid_indices = real_indices[valid]
    valid_nexts = next_of_real[valid]
    left_tokens = ll_token[valid_indices]
    right_tokens = ll_token[valid_nexts]
    for lt, rt in zip(left_tokens.tolist(), right_tokens.tolist()):
        pair_counts[(lt, rt)] += 1

    # --- Build position index: pair -> set of node indices ---
    pair_positions: dict[tuple[int, int], set] = defaultdict(set)
    for idx, nxt in zip(valid_indices.tolist(), valid_nexts.tolist()):
        pair_positions[(int(ll_token[idx]), int(ll_token[nxt]))].add(idx)

    # --- Helper functions for incremental pair count updates ---
    def _dec_pair(pair):
        pair_counts[pair] -= 1
        if pair_counts[pair] <= 0:
            del pair_counts[pair]

    def _inc_pair(pair):
        pair_counts[pair] += 1

    for step in range(n_merges):
        if not pair_counts:
            break

        # Pick a random pair (uniform over existing pairs)
        pairs = list(pair_counts.keys())
        idx = rng.randint(0, len(pairs))
        chosen_pair = pairs[idx]

        new_id = vocab.add_merge(chosen_pair)
        a, b = chosen_pair

        # Get all positions where (a, b) occurs — sorted for deterministic
        # left-to-right processing order
        positions = sorted(pair_positions.get((a, b), set()))

        for pos_a in positions:
            # Verify this position still has the pair (a, b)
            if ll_token[pos_a] != a:
                continue
            pos_b = ll_next[pos_a]
            if pos_b < 0 or ll_token[pos_b] != b:
                continue

            # --- Decrement old pair counts around merge site ---
            left_pos = ll_prev[pos_a]
            if left_pos >= 0 and ll_token[left_pos] != -1:
                left = ll_token[left_pos]
                lp = (left, a)
                _dec_pair(lp)
                pair_positions.get(lp, set()).discard(left_pos)

            _dec_pair((a, b))
            pair_positions.get((a, b), set()).discard(pos_a)

            right_pos = ll_next[pos_b]
            if right_pos >= 0 and ll_token[right_pos] != -1:
                right = ll_token[right_pos]
                rp = (b, right)
                _dec_pair(rp)
                pair_positions.get(rp, set()).discard(pos_b)

            # --- Merge: replace (pos_a, pos_b) with single node at pos_a ---
            ll_token[pos_a] = new_id
            ll_next[pos_a] = ll_next[pos_b]
            if ll_next[pos_b] >= 0:
                ll_prev[ll_next[pos_b]] = pos_a
            ll_token[pos_b] = -1
            ll_next[pos_b] = -1
            ll_prev[pos_b] = -1

            # --- Increment new pair counts around merged token ---
            if left_pos >= 0 and ll_token[left_pos] != -1:
                left = ll_token[left_pos]
                lp_new = (left, new_id)
                _inc_pair(lp_new)
                pair_positions.setdefault(lp_new, set()).add(left_pos)

            new_right_pos = ll_next[pos_a]
            if new_right_pos >= 0 and ll_token[new_right_pos] != -1:
                right = ll_token[new_right_pos]
                rp_new = (new_id, right)
                _inc_pair(rp_new)
                pair_positions.setdefault(rp_new, set()).add(pos_a)

        # Clean up empty pair_positions entry
        if (a, b) in pair_positions and not pair_positions[(a, b)]:
            del pair_positions[(a, b)]

        if (step + 1) % 50 == 0:
            logger.info(f"Random merge {step + 1}/{n_merges}")

    return vocab


class RandomMergeTokenizer(BaseTokenizer):
    """Random merge baseline — same structure as BPE, random pair selection."""

    name = "RandomMerge"

    def __init__(self, seed: int = 42):
        self._vocab: BPEVocab | None = None
        self._seed = seed

    def train(self, sequences: list[list[int]], vocab_size: int,
              base_vocab_size: int = 64) -> None:
        n_merges = vocab_size - base_vocab_size
        self._vocab = train_random_merge(sequences, n_merges=n_merges,
                                          base_vocab_size=base_vocab_size,
                                          seed=self._seed)

    def encode(self, sequences: list[list[int]]) -> list[list[int]]:
        assert self._vocab is not None
        return apply_bpe_batch(sequences, self._vocab, n_jobs=N_JOBS)

    def get_vocab_size(self) -> int:
        assert self._vocab is not None
        return self._vocab.vocab_size

    def save(self, path: str | Path) -> None:
        assert self._vocab is not None
        self._vocab.save(str(path))

    @classmethod
    def load(cls, path: str | Path) -> "RandomMergeTokenizer":
        tok = cls()
        tok._vocab = BPEVocab.load(str(path))
        return tok

    def _state_fingerprint(self) -> str:
        if self._vocab is None:
            return "RandomMerge_untrained"
        import hashlib
        return hashlib.md5(str(self._vocab.merges).encode()).hexdigest()
