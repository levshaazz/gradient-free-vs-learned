# Gradient-free and learned tokenizers for EEG signal classification: a systematic comparison across six EEG datasets

Albert A. Nasybullin and Alexei V. Kornaev · Innopolis University

Research code, figures and results for a comparison of EEG tokenizers across six datasets.

We compare BPE, Unigram, a WordPiece-style tokenizer and a VQ-VAE trained within each fold. The six datasets cover five paradigms: two motor imagery cohorts, sleep staging, mental arithmetic, P300 and SSVEP. The main comparison uses a histogram of token counts for each channel and epoch. The follow-up experiments test which findings hold when temporal aggregation or the classifier changes.

![Signal processing and tokenization pipeline](images/fig_pipeline.png)

## Original benchmark

At vocabulary size 256, BPE with a random forest reached Cohen’s κ = 0.681 on Sleep-EDF. Unigram reached 0.666 and VQ-VAE reached 0.562 with the same readout. All four flat-histogram tokenizers scored κ ≤ 0.056 on the two motor imagery datasets and on SSVEP. The original Sleep-EDF hybrid experiment reported κ = 0.803 for the configuration labelled Fusion MLP. Its archived aggregates do not establish a matched comparison with the later subject-disjoint runs.

![Cohen’s kappa for six methods on the six datasets](images/fig1_heatmap.png)

The heatmap uses raw (untransformed) histograms at vocabulary size 256. For each tokenizer and PSD, we select the readout with the higher mean κ across the five seeds (logistic regression or random forest). EEGNet uses its neural head. The P300 dataset is BNCI2014-009 at 256 Hz (`epfl_p300` in the historical CSV). The corrected P300 PSD + LR score is κ = 0.103. In the initial pipeline, adaptive bin edges could depend on the held-out batch. The follow-up experiments fit the bin edges and learned transformations on training participants.

[Original benchmark results](results/logs/tokenizer_comparison_results.csv) · [Means and sample standard deviations in Figure 3](images/fig2_dotplot.png) · [Results by fold in Figure 4](images/fig3_diagnostic.png)

## Follow-up results

| Comparison | Result |
|---|---|
| SSVEP, eight held-out participants and 1,440 trials | Trial-level κ was −0.0008 for EEGNetLite, 0.6568 for FFT + logistic regression and 0.8133 for the specialized Compact-CNN. Architecture, filtering and segmentation changed together. |
| Windowed vs. flat histograms, BCI-IV-2a | With logistic regression and 256 ms windows, the paired differences in κ were +0.0406 for BPE, +0.0368 for Unigram, +0.0337 for WordPiece and −0.0096 for VQ-VAE. The BPE interval includes zero. |
| Stage-wise F1 on Sleep-EDF | N1 had the lowest F1 for each of the 15 method–readout combinations. The highest N1 F1 was 0.232 for VQ-VAE + RF. The historical hybrid results contain only aggregate metrics. |

The Friedman comparison in §8 covers the six methods evaluated on all six datasets. Each dataset contributes one block. The test gives χ²(5) = 6.762, *p* = 0.239. Figure 5 shows how four three-sample BPE tokens align with one N3 recording.

[Analysis tables, paired intervals and reproduction commands](revision/README.md) · [Token spans in Figure 5](images/fig_before_after.png)

## Working with the repository

- [Dataset access and participant selection](data_download/README.md)
- [Benchmark package](eeg_tokenizers/) and [archived logs](results/logs/)
- [Software citation and manuscript metadata](CITATION.cff)
- [Repository snapshot preceding this revision](https://github.com/levshaazz/gradient-free-vs-learned/tree/4d17aa63d0b1a4a0f385eff7a7c2d7a4bfad7d02), including the earlier nonlinear-dynamics analysis and its RJND-specific checks

Install the benchmark dependencies from the repository root with `python -m pip install -r requirements.txt`. For analysis of the retained results, start with the commands in [revision/README.md](revision/README.md).

## Authors and license

[Albert A. Nasybullin](https://orcid.org/0009-0000-7265-4378) and [Alexei V. Kornaev](https://orcid.org/0000-0001-5121-6045). Code is distributed under the [MIT license](LICENSE).
