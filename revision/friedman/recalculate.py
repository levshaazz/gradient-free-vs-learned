"""Reproduce the six-dataset comparison from tokenizer_comparison_results.csv.

Pass --check to compare the computed matrix to the distributed values.
Pass --sleep to inspect the Sleep-EDF vocabulary and histogram comparisons.
Pass --folds <per_fold_results.csv> for the five-fold Sleep-EDF effect.
Requires pandas and SciPy. The archived lr_kappa column holds native EEGNet
predictions, logistic regression for the other five methods and two identical
histogram-variant entries per baseline and seed.
"""

import argparse
from itertools import product
from pathlib import Path

import pandas as pd
from scipy.stats import friedmanchisquare


DATASETS = ["bci_iv_2a", "epfl_p300", "mental_arithmetic", "physionet_mi",
            "sleep_edf", "ssvep_nakanishi"]
METHODS = ["EEGNet", "Unigram", "BPE", "VQ-VAE", "PSD", "WordPiece"]
SEEDS = (42, 123, 456, 789, 2024)


def benchmark_scores(path):
    keys = ["dataset", "tokenizer", "vocab_size", "seed", "log_transform"]
    archive = pd.read_csv(path, usecols=keys + ["lr_kappa"])
    rows = archive.loc[archive.dataset.isin(DATASETS) & archive.tokenizer.isin(METHODS)]
    if rows[keys].isna().any().any() or rows.duplicated(keys).any():
        raise ValueError("Missing or repeated configuration identifiers in benchmark")
    if not rows.lr_kappa.between(-1, 1).all():
        raise ValueError("A benchmark score is missing or outside [-1, 1]")
    for (dataset, method), group in rows.groupby(["dataset", "tokenizer"]):
        baseline = method in ("EEGNet", "PSD")
        vocabularies = (0,) if baseline else (256, 512, 1024)
        expected = set(product(vocabularies, SEEDS, (False, True)))
        observed = set(group[["vocab_size", "seed", "log_transform"]].itertuples(index=False, name=None))
        if observed != expected:
            raise ValueError(f"Incomplete configuration grid for {dataset}/{method}")
        if baseline and (group.groupby("seed").lr_kappa.nunique() != 1).any():
            raise ValueError(f"Different baseline scores under raw and log labels for {dataset}/{method}")
    cells = rows.groupby(["dataset", "tokenizer"]).lr_kappa
    means = cells.mean().unstack().reindex(index=DATASETS, columns=METHODS)
    if means.isna().any().any():
        raise ValueError("All six methods must have observations on all six datasets")
    counts = cells.count().unstack().loc[DATASETS, METHODS]
    return means, counts


def sleep_histograms(path):
    rows = pd.read_csv(path)
    sleep = rows.loc[rows.dataset == "sleep_edf"]
    vq = sleep.loc[(sleep.tokenizer == "VQ-VAE") & ~sleep.log_transform]
    print("Sleep-EDF raw VQ-VAE RF, mean kappa by vocabulary size")
    print(vq.groupby("vocab_size").rf_kappa.mean().to_string())
    dictionary = sleep.loc[(sleep.vocab_size == 256) & sleep.tokenizer.isin(["BPE", "Unigram"])]
    for metric in ("lr_kappa", "rf_kappa"):
        paired = dictionary.pivot(index=["tokenizer", "seed"], columns="log_transform", values=metric)
        print(f"Sleep-EDF {metric}, log minus raw, V=256")
        print((paired[True] - paired[False]).unstack("seed").to_string())


def sleep_effect(path):
    columns = ["dataset", "tokenizer", "vocab_size", "seed", "fold", "fold_kappa_rf"]
    folds = pd.read_csv(path, usecols=columns)
    pair = ["BPE", "VQ-VAE"]
    selected = folds.loc[(folds.dataset == "sleep_edf") & (folds.vocab_size == 256)
                         & (folds.seed == 42) & folds.tokenizer.isin(pair)]
    if not selected.fold_kappa_rf.between(-1, 1).all():
        raise ValueError("A fold score is missing or outside [-1, 1]")
    scores = selected.pivot(index="fold", columns="tokenizer", values="fold_kappa_rf")
    scores = scores.reindex(columns=pair).sort_index()
    if list(scores.index) != list(range(5)) or scores.isna().any().any():
        raise ValueError("Expected five aligned RF fold scores for each tokenizer")
    delta = scores.BPE - scores["VQ-VAE"]
    pooled_sd = scores.var(ddof=1).mean() ** 0.5  # Equal numbers of scores.
    print("Sleep-EDF raw RF, V=256, seed=42")
    print(scores.assign(BPE_minus_VQ=delta).to_string())
    print(f"Mean difference = {delta.mean():.6f}, pooled d = {delta.mean()/pooled_sd:.6f}, "
          f"paired d_z = {delta.mean()/delta.std(ddof=1):.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--output", type=Path, help="write the dataset-by-method score matrix")
    parser.add_argument("--folds", type=Path, help="historical per_fold_results.csv")
    parser.add_argument("--sleep", action="store_true", help="show Sleep-EDF histogram and vocabulary diagnostics")
    parser.add_argument("--check", action="store_true", help="verify the distributed score matrix")
    args = parser.parse_args()
    scores, counts = benchmark_scores(args.benchmark)
    ranks = scores.rank(axis="columns", ascending=False, method="average")
    stat, p_value = friedmanchisquare(*scores.to_numpy().T)
    print("Number of archived scores per cell")
    print(counts.to_string())
    print("Within-dataset ranks (1 = highest kappa)")
    print(ranks.to_string())
    print("Mean ranks")
    print(ranks.mean().to_string())
    print(f"Friedman chi-square({len(METHODS)-1}) = {stat:.9f}, asymptotic p = {p_value:.9f}")
    if args.check:
        expected = pd.read_csv(Path(__file__).with_name("score_matrix.csv"), index_col="dataset")
        pd.testing.assert_frame_equal(scores, expected, check_names=False, atol=1e-12, rtol=0)
        print("All 36 dataset-by-method scores match score_matrix.csv")
    if args.sleep:
        sleep_histograms(args.benchmark)
    if args.folds:
        sleep_effect(args.folds)
    if args.output:
        scores.to_csv(args.output, lineterminator="\n")


if __name__ == "__main__":
    main()
