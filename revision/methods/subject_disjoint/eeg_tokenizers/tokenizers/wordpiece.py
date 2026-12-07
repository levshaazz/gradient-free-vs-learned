"""
WordPiece tokenizer for EEG integer sequences.

WordPiece (Schuster & Nakajima, 2012; Wu et al., 2016) is similar to BPE
but uses a different merge criterion: instead of merging the most frequent pair,
it merges the pair that maximizes the likelihood gain:

    score(a, b) = count(ab) / (count(a) * count(b))

This favors merging rare pairs that co-occur surprisingly often.
"""
from __future__ import annotations

import heapq
import numpy as np
from collections import Counter, defaultdict
from pathlib import Path

from .base import BaseTokenizer
from ..utils import get_logger, save_json, load_json

logger = get_logger("wordpiece")


class WordPieceVocab:
    """Vocabulary for WordPiece tokenizer."""

    def __init__(self, base_vocab_size: int):
        self.base_vocab_size = base_vocab_size
        self.merges: list[tuple[int, int]] = []
        self.token_to_seq: dict[int, list[int]] = {}
        self.merge_to_token: dict[tuple[int, int], int] = {}
        for i in range(base_vocab_size):
            self.token_to_seq[i] = [i]

    @property
    def vocab_size(self) -> int:
        return self.base_vocab_size + len(self.merges)

    def add_merge(self, pair: tuple[int, int]) -> int:
        new_id = self.base_vocab_size + len(self.merges)
        self.merges.append(pair)
        self.merge_to_token[pair] = new_id
        self.token_to_seq[new_id] = (
            self.token_to_seq.get(pair[0], [pair[0]]) +
            self.token_to_seq.get(pair[1], [pair[1]])
        )
        return new_id


def _wp_score(pair, pair_counts, token_counts):
    """WordPiece merge score: count(ab) / (count(a) * count(b))."""
    cnt = pair_counts.get(pair, 0)
    if cnt <= 0:
        return -1.0
    ca = token_counts.get(pair[0], 1)
    cb = token_counts.get(pair[1], 1)
    return cnt / (ca * cb)


def train_wordpiece(sequences: list[list[int]], n_merges: int,
                    base_vocab_size: int = 64) -> WordPieceVocab:
    """Train WordPiece vocabulary using mutual-information merge criterion.

    Uses a max-heap with lazy deletion for O(log P) best-pair selection
    (instead of O(P) linear scan). Incremental pair/token counting:
    after each merge, only update counts in neighborhoods of merged
    positions.

    Optimizations over naive implementation:
      - Vectorized initial pair counting via numpy concatenation + sentinels
      - Inverted index (token → set of pairs) avoids O(P) dirty scan per merge
      - Linked-list sequence representation avoids list rebuilds per merge
    """
    vocab = WordPieceVocab(base_vocab_size)

    # --- Build linked-list representation for all sequences ---
    # Flatten all sequences into a single array with sentinel separators.
    # Each node has: token_id, next_idx, prev_idx, seq_id
    # Sentinels (token_id = -1) separate sequences and are never merged.
    total_len = sum(len(s) for s in sequences)
    n_seqs = len(sequences)
    # Allocate arrays: nodes + sentinels between/around sequences
    # Layout: [sentinel] [seq_0 tokens] [sentinel] [seq_1 tokens] ... [sentinel]
    # Total nodes = total_len + n_seqs + 1 (one sentinel between each pair + ends)
    n_nodes = total_len + n_seqs + 1
    ll_token = np.full(n_nodes, -1, dtype=np.int32)  # token id (-1 = sentinel)
    ll_next = np.full(n_nodes, -1, dtype=np.int32)    # next node index
    ll_prev = np.full(n_nodes, -1, dtype=np.int32)    # prev node index

    pos = 0
    for seq_idx, seq in enumerate(sequences):
        # Skip sentinel node (token already -1 from np.full init)
        pos += 1
        # Place sequence tokens
        for t in seq:
            ll_token[pos] = t
            ll_next[pos - 1] = pos
            ll_prev[pos] = pos - 1
            pos += 1
        # Link to sentinel after this sequence (sentinel token already -1)
        ll_next[pos - 1] = pos
        ll_prev[pos] = pos - 1
    # Note: final pos should be n_nodes - 1 (last sentinel)

    # --- Vectorized initial pair counting ---
    # Extract only real tokens (non-sentinel), find adjacent pairs
    real_mask = ll_token != -1
    real_indices = np.where(real_mask)[0]

    # Token counts: simple bincount on real tokens
    token_counts: Counter = Counter()
    real_tokens = ll_token[real_indices]
    for tok_id, cnt in zip(*np.unique(real_tokens, return_counts=True)):
        token_counts[int(tok_id)] = int(cnt)

    # Pair counts: for each real node, check if its next node is also real
    pair_counts: Counter = Counter()
    next_of_real = ll_next[real_indices]
    # Filter to pairs where next is also a real token
    valid = (next_of_real >= 0) & (next_of_real < n_nodes)
    valid[valid] &= (ll_token[next_of_real[valid]] != -1)
    valid_indices = real_indices[valid]
    valid_nexts = next_of_real[valid]
    left_tokens = ll_token[valid_indices]
    right_tokens = ll_token[valid_nexts]
    # Count pairs using a dict (faster than Counter for bulk)
    for lt, rt in zip(left_tokens.tolist(), right_tokens.tolist()):
        pair_counts[(lt, rt)] += 1

    # --- Inverted index: token_id → set of pairs containing it ---
    token_to_pairs: dict[int, set] = defaultdict(set)
    for pair in pair_counts:
        token_to_pairs[pair[0]].add(pair)
        token_to_pairs[pair[1]].add(pair)

    def _inv_add(pair):
        """Register pair in inverted index."""
        token_to_pairs[pair[0]].add(pair)
        token_to_pairs[pair[1]].add(pair)

    def _inv_remove(pair):
        """Remove pair from inverted index."""
        s0 = token_to_pairs.get(pair[0])
        if s0 is not None:
            s0.discard(pair)
        s1 = token_to_pairs.get(pair[1])
        if s1 is not None:
            s1.discard(pair)

    # --- Build position index: for each pair, which positions have it ---
    # pair → set of node indices where (node, next) == pair
    pair_positions: dict[tuple[int, int], set] = defaultdict(set)
    for idx, nxt in zip(valid_indices.tolist(), valid_nexts.tolist()):
        pair_positions[(int(ll_token[idx]), int(ll_token[nxt]))].add(idx)

    # Build max-heap (negate score for min-heap → max-heap)
    heap: list[tuple[float, tuple[int, int]]] = []
    for pair in pair_counts:
        score = _wp_score(pair, pair_counts, token_counts)
        if score > 0:
            heapq.heappush(heap, (-score, pair))

    # Track which pairs need re-scoring (dirty set)
    dirty_pairs: set = set()

    def _push_pair(pair):
        """Compute score and push to heap if pair exists."""
        cnt = pair_counts.get(pair, 0)
        if cnt > 0:
            score = _wp_score(pair, pair_counts, token_counts)
            if score > 0:
                heapq.heappush(heap, (-score, pair))

    def _dec_pair(pair):
        """Decrement pair count, clean up if zero."""
        pair_counts[pair] -= 1
        if pair_counts[pair] <= 0:
            del pair_counts[pair]
            _inv_remove(pair)

    def _inc_pair(pair):
        """Increment pair count, register in inverted index."""
        pair_counts[pair] += 1
        if pair_counts[pair] == 1:
            _inv_add(pair)

    for step in range(n_merges):
        # Pop best non-stale entry from heap
        best_pair = None
        while heap:
            neg_score, candidate = heapq.heappop(heap)
            cnt = pair_counts.get(candidate, 0)
            if cnt <= 0:
                continue
            if candidate in dirty_pairs:
                dirty_pairs.discard(candidate)
                _push_pair(candidate)
                continue
            cur_score = _wp_score(candidate, pair_counts, token_counts)
            if abs(-neg_score - cur_score) > 1e-12 * max(abs(cur_score), 1.0):
                heapq.heappush(heap, (-cur_score, candidate))
                continue
            best_pair = candidate
            break

        if best_pair is None:
            break

        new_id = vocab.add_merge(best_pair)
        a, b = best_pair

        affected_pairs: set = set()
        token_counts[new_id] = 0

        # Get all positions where (a, b) occurs — sorted for deterministic
        # left-to-right processing order matching the original sequential code
        positions = sorted(pair_positions.get((a, b), set()))

        for pos_a in positions:
            # Verify this position still has the pair (a, b)
            # (earlier merges in this batch may have consumed it)
            if ll_token[pos_a] != a:
                continue
            pos_b = ll_next[pos_a]
            if pos_b < 0 or ll_token[pos_b] != b:
                continue

            # --- Decrement old pair counts around merge site ---
            # Left neighbor pair: (left, a)
            left_pos = ll_prev[pos_a]
            if left_pos >= 0 and ll_token[left_pos] != -1:
                left = ll_token[left_pos]
                lp = (left, a)
                _dec_pair(lp)
                affected_pairs.add(lp)
                pair_positions.get(lp, set()).discard(left_pos)

            # The merged pair itself
            _dec_pair((a, b))
            pair_positions.get((a, b), set()).discard(pos_a)

            # Right neighbor pair: (b, right)
            right_pos = ll_next[pos_b]
            if right_pos >= 0 and ll_token[right_pos] != -1:
                right = ll_token[right_pos]
                rp = (b, right)
                _dec_pair(rp)
                affected_pairs.add(rp)
                pair_positions.get(rp, set()).discard(pos_b)

            # --- Update token counts ---
            token_counts[a] -= 1
            token_counts[b] -= 1
            token_counts[new_id] += 1

            # --- Merge: replace (pos_a, pos_b) with single node at pos_a ---
            ll_token[pos_a] = new_id
            # Splice out pos_b from linked list
            ll_next[pos_a] = ll_next[pos_b]
            if ll_next[pos_b] >= 0:
                ll_prev[ll_next[pos_b]] = pos_a
            # Mark pos_b as dead
            ll_token[pos_b] = -1
            ll_next[pos_b] = -1
            ll_prev[pos_b] = -1

            # --- Increment new pair counts around merged token ---
            if left_pos >= 0 and ll_token[left_pos] != -1:
                left = ll_token[left_pos]
                lp_new = (left, new_id)
                _inc_pair(lp_new)
                affected_pairs.add(lp_new)
                pair_positions.setdefault(lp_new, set()).add(left_pos)

            new_right_pos = ll_next[pos_a]
            if new_right_pos >= 0 and ll_token[new_right_pos] != -1:
                right = ll_token[new_right_pos]
                rp_new = (new_id, right)
                _inc_pair(rp_new)
                affected_pairs.add(rp_new)
                pair_positions.setdefault(rp_new, set()).add(pos_a)

        # Clean up zero-count tokens
        if token_counts.get(a, 0) <= 0:
            token_counts.pop(a, None)
        if token_counts.get(b, 0) <= 0:
            token_counts.pop(b, None)

        # WordPiece scores depend on token counts in the denominator.
        # When tokens a or b lose occurrences, any pair containing them
        # may have its score INCREASE (smaller denominator). Unlike BPE,
        # we cannot rely on lazy deletion alone because the heap maximum
        # may be stale-low. Collect all pairs with changed scores and
        # re-push them all with fresh values.
        dirty_pairs.discard((a, b))
        rescore = set(affected_pairs)
        for p in token_to_pairs.get(a, set()):
            if p in pair_counts:
                rescore.add(p)
        for p in token_to_pairs.get(b, set()):
            if p in pair_counts:
                rescore.add(p)
        for p in rescore:
            dirty_pairs.add(p)
            _push_pair(p)

        if (step + 1) % 50 == 0:
            logger.info(f"WordPiece merge {step + 1}/{n_merges}")

    return vocab


def _to_bpe_vocab(wp_vocab: WordPieceVocab):
    """Convert WordPieceVocab to BPEVocab for fast encoding."""
    from ..bpe_engine import BPEVocab
    bpe = BPEVocab(base_vocab_size=wp_vocab.base_vocab_size)
    for pair in wp_vocab.merges:
        bpe.add_merge(pair)
    return bpe


def apply_wordpiece_batch(sequences: list[list[int]],
                          vocab: WordPieceVocab) -> list[list[int]]:
    """Apply WordPiece merges using BPE's optimized engine."""
    from ..bpe_engine import apply_bpe_batch
    from ..config import N_JOBS
    bpe_vocab = _to_bpe_vocab(vocab)
    return apply_bpe_batch(sequences, bpe_vocab, n_jobs=N_JOBS)


class WordPieceTokenizer(BaseTokenizer):
    """WordPiece tokenizer using mutual-information merge criterion."""

    name = "WordPiece"

    def __init__(self):
        self._vocab: WordPieceVocab | None = None

    def train(self, sequences: list[list[int]], vocab_size: int,
              base_vocab_size: int = 64) -> None:
        n_merges = vocab_size - base_vocab_size
        self._vocab = train_wordpiece(sequences, n_merges=n_merges,
                                       base_vocab_size=base_vocab_size)

    def encode(self, sequences: list[list[int]]) -> list[list[int]]:
        assert self._vocab is not None
        return apply_wordpiece_batch(sequences, self._vocab)

    def get_vocab_size(self) -> int:
        assert self._vocab is not None
        return self._vocab.vocab_size

    def save(self, path: str | Path) -> None:
        assert self._vocab is not None
        data = {
            "base_vocab_size": self._vocab.base_vocab_size,
            "merges": self._vocab.merges,
            "token_to_seq": {str(k): v for k, v in self._vocab.token_to_seq.items()},
        }
        save_json(data, path)

    @classmethod
    def load(cls, path: str | Path) -> "WordPieceTokenizer":
        data = load_json(path)
        tok = cls()
        vocab = WordPieceVocab(data["base_vocab_size"])
        vocab.merges = [tuple(m) for m in data["merges"]]
        vocab.token_to_seq = {int(k): v for k, v in data["token_to_seq"].items()}
        vocab.merge_to_token = {}
        for i, (a, b) in enumerate(vocab.merges):
            vocab.merge_to_token[(a, b)] = vocab.base_vocab_size + i
        tok._vocab = vocab
        return tok

    def _state_fingerprint(self) -> str:
        if self._vocab is None:
            return "WordPiece_untrained"
        import hashlib
        return hashlib.md5(str(self._vocab.merges).encode()).hexdigest()
