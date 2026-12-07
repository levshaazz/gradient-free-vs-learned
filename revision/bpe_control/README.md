# BPE implementation check

The main benchmark reports scores aggregated over participants and seeds. This check compares the archived and updated BPE trainers using the same Sleep-EDF data, random forest and test participants in fold 1 of Fig. 4 (fold 0 in the machine-readable files). The test set contains 11,102 epochs from four participants. The random-forest seed was 42, the initial alphabet had 64 symbols and the target vocabulary had 256 tokens.

Quantization and the selection of 5,000 training channel–epoch streams were fixed to the archived procedure. The archived trainer reproduced the recorded training and test κ, all five stage-specific F1 scores and the compression ratio to the precision of the fold log. With updated pair priorities, the test κ changed from 0.671796 to 0.670543. The two vocabularies first diverged at merge 21, and 667 test epochs received different predictions. These differences describe one fold. The main table retains the original scores.

The [fold metrics](sleep-rf-fold1.csv), [input and model identifiers](sleep-replay.json) and the regenerated ordered vocabularies for the [archived](legacy-vocab.json) and [updated](fixed-vocab.json) trainers document the replay. The [updated training source](../methods/subject_disjoint/) is recorded separately from [the archived code](https://github.com/levshaazz/gradient-free-vs-learned/tree/f9123d58d431e3b2bbe6e4dced7abe0b1c5049dd).

## Comparison across datasets

The [per-fold compression ratios](compression-fingerprint.csv) compare both trainers at vocabulary size 256 on the same held-out inputs for all 42 folds of the six datasets. The archived trainer matched the recorded compression ratio to the three decimal places stored in the fold log in 42 folds. The updated trainer matched in 0. The hashes identify dictionaries regenerated for this check. The original fitted dictionaries for the main benchmark were not available. The classifiers were replayed on one Sleep-EDF fold as described above.
