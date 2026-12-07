# Reproducing the revised results

Run these commands from the repository root with NumPy, pandas and SciPy installed. They recompute the statistics from the released counts and benchmark scores. [Experiment implementations](methods/README.md)

```bash
python revision/check_followups.py
python revision/friedman/recalculate.py results/logs/tokenizer_comparison_results.csv --check --sleep
```

## Motor imagery and SSVEP

Both studies pooled predictions for original held-out trials within each training repetition, then averaged the resulting metrics across repetitions. Each leave-one-subject-out fold contains one participant. For pointwise 95% intervals, the analysis resamples these folds 10,000 times with replacement, using identical weights across arms and repetitions. It recomputes pooled Cohen’s κ for each draw and keeps the fitted models fixed.

In the fold count files, `y_true` gives the reference class and each `pred_N` column counts trials assigned to class N. The Sleep-EDF count file pools the folds and uses the five stage names for its prediction columns.

| Study | Comparison | Difference in κ | Pointwise 95% interval |
|---|---|---:|---:|
| BCI-IV-2a | BPE, windowed minus flat | +0.0406 | [−0.0013, 0.0869] |
| BCI-IV-2a | Unigram, windowed minus flat | +0.0368 | [0.0003, 0.0743] |
| BCI-IV-2a | WordPiece-style, windowed minus flat | +0.0337 | [0.0098, 0.0556] |
| BCI-IV-2a | VQ-VAE, windowed minus flat | −0.0096 | [−0.0202, 0.0000] |
| Nakanishi SSVEP | Compact-CNN minus EEGNetLite | +0.8141 | [0.6108, 0.9418] |
| Nakanishi SSVEP | Compact-CNN minus FFT + LR | +0.1565 | [0.0730, 0.2439] |

**BCI-IV-2a** contributed 5,184 four-class trials from nine participants. Both representations use the same fitted tokenizer and token stream. The windowed approach assigns each token to a 64-sample (256 ms) window by its midpoint and normalizes counts within each channel and window. VQ-VAE leaves the final 41-sample window empty. Logistic regression uses one deterministic dictionary-tokenizer repetition or five VQ-VAE repetitions. Windowing also changes feature dimension and sparsity. [Paired effects](mi_windows/paired_summary.csv) · [Fold confusion counts](mi_windows/confusion_counts.csv)

**Nakanishi SSVEP** contributed 1,440 trials, 12 targets and eight participants. EEGNetLite, FFT + LR and the Waytowich-style Compact-CNN achieved κ of −0.0008, 0.6568 and 0.8133, respectively. Each neural pipeline used five seeds with five inner-training and two validation participants per fold. FFT + LR used all seven outer-training participants. The Compact-CNN changes architecture, filtering and segmentation together and averages four one-second segment probability vectors per trial. [Pipeline summaries](ssvep/summary.csv) · [Paired effects](ssvep/paired_deltas.csv) · [Fold confusion counts](ssvep/confusion_counts.csv)

## Sleep-EDF and the subject-disjoint comparison

Table S1 reports stage F1 for 15 method/readout combinations on 20 participants in five subject-disjoint folds. It pools each repetition’s test predictions across folds before computing each stage’s F1. The 54,740 unique epochs comprise 37,457 W, 1,221 N1, 9,489 N2, 2,765 N3 (stages 3 and 4) and 3,808 REM. N1 had the lowest F1 for every combination. [Table S1](sleep_edf/table_s1.csv) · [Pooled counts by training repetition](sleep_edf/pooled_confusion_counts.csv)

All 25 Sleep-EDF VQ-VAE fits used 256 active codes in their final training epoch. Code perplexity ranged from 192.2 to 208.3. These diagnostics describe training-set occupancy. [Codebook statistics by fit](sleep_edf/vq_training_codebook.csv)

For all six datasets, the subject-disjoint follow-up reports participant and trial counts, actual repetitions, pooled κ, balanced accuracy and macro F1. Its signed comparisons use the named method minus BPE within the same dataset and readout. To express BPE minus VQ-VAE, negate the difference and reverse and negate the confidence bounds. [Method results](subject_disjoint/primary_summary.csv) · [Paired comparisons](subject_disjoint/paired_comparisons.csv)

## Original benchmark

The Friedman test uses six datasets as blocks. Within each dataset it ranks each tokenizer’s mean LR κ over three vocabulary sizes, five seeds and two histogram transformations. PSD uses LR and EEGNet uses its neural head. Both baselines have two identical transformation entries per seed. FFT was evaluated only on SSVEP. The six-method test gives χ²(5) = 6.7619 and asymptotic *p* = 0.23896. The `--sleep` option also prints Sleep-EDF raw VQ-VAE RF scores by vocabulary size and paired log-minus-raw effects for BPE and Unigram. [Score matrix](friedman/score_matrix.csv) · [Calculation](friedman/recalculate.py)

The historical score file includes the verified PSD entries for BNCI2014-009 at 256 Hz (historical key `epfl_p300`) for five seeds under both transformation labels. The ten corresponding rows in commit `4d17aa6` differ from this release. The worked Friedman calculation uses the corrected scores. [Corrected benchmark](../results/logs/tokenizer_comparison_results.csv) · [Previous snapshot](https://github.com/levshaazz/gradient-free-vs-learned/blob/4d17aa63d0b1a4a0f385eff7a7c2d7a4bfad7d02/results/logs/tokenizer_comparison_results.csv)

## BPE implementation check

The [paired Sleep-EDF replay](bpe_control/) compares the two BPE trainers in one held-out group with the same training inputs and classifier.
