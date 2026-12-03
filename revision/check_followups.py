"""Recompute the reported point estimates and paired intervals from integer counts."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METRICS = ("kappa", "accuracy", "balanced_accuracy", "macro_f1")
SEEDS = (42, 123, 456, 789, 2024)
STAGES = ("W", "N1", "N2", "N3", "REM")


def kappa(counts):
    total = counts.sum(axis=(-2, -1))
    hits = np.trace(counts, axis1=-2, axis2=-1) / total
    chance = (counts.sum(axis=-2) * counts.sum(axis=-1)).sum(axis=-1) / total**2
    return (hits - chance) / (1 - chance)


def stage_f1(counts):
    denominators = counts.sum(axis=-2) + counts.sum(axis=-1)
    return 2 * counts.diagonal(axis1=-2, axis2=-1) / denominators


def metrics(counts):
    hits = counts.diagonal()
    return np.array([kappa(counts), hits.sum() / counts.sum(),
                     (hits / counts.sum(axis=1)).mean(), stage_f1(counts).mean()])


def check_table(observed, path, keys):
    expected = pd.read_csv(path).set_index(keys).sort_index()
    actual = pd.DataFrame(observed).set_index(keys).sort_index()
    pd.testing.assert_frame_equal(actual[expected.columns], expected, check_dtype=False,
                                  check_exact=False, atol=1e-12, rtol=0)


def resample_arms(path, arm_keys, seed_key, expected_seeds, n_folds, n_classes, per_class):
    rows = pd.read_csv(path)
    count_columns = [f"pred_{i}" for i in range(n_classes)]
    # Folds are in the same order for every arm. One held-out participant per fold.
    rng = np.random.default_rng(20261007)
    weights = rng.multinomial(n_folds, np.full(n_folds, 1 / n_folds), size=10_000)
    row_index = pd.MultiIndex.from_product([range(n_folds), range(n_classes)],
                                          names=["fold", "y_true"])
    results = {}
    for key, arm in rows.groupby(arm_keys):
        seeds = expected_seeds[key]
        if set(arm[seed_key]) != set(seeds):
            raise ValueError(f"Unexpected repetitions for {key}")
        points, resampled = [], []
        for seed in seeds:
            repeat = arm.loc[arm[seed_key] == seed].set_index(["fold", "y_true"]).sort_index()
            if not repeat.index.equals(row_index):
                raise ValueError(f"Incomplete or duplicated fold/class rows for {key}, seed {seed}")
            counts = repeat[count_columns].to_numpy()
            if counts.dtype.kind not in "iu" or (counts < 0).any():
                raise ValueError("Confusion matrix counts must be nonnegative integers")
            np.testing.assert_array_equal(counts.sum(axis=1), per_class)
            counts = counts.reshape(n_folds, n_classes, n_classes)
            points.append(metrics(counts.sum(axis=0)))
            resampled.append(kappa(np.einsum("bf,fij->bij", weights, counts)))
        results[key] = (dict(zip(METRICS, np.mean(points, axis=0))), np.mean(resampled, axis=0))
    if results.keys() != expected_seeds.keys():
        raise ValueError(f"Unexpected method coverage in {path.name}")
    return results


def limits(draws):
    return np.quantile(draws, (0.025, 0.975))


def check_mi():
    path = HERE / "mi_windows"
    methods = ["BPE", "Unigram", "WordPiece", "VQ-VAE"]
    seeds = {(m, arm): SEEDS if m == "VQ-VAE" else (42,)
             for m in methods for arm in ("flat", "windowed")}
    scores = resample_arms(path / "confusion_counts.csv", ["method", "representation"],
                          "tokenizer_seed", seeds, n_folds=9, n_classes=4, per_class=144)
    rows = []
    for method in methods:
        flat, bootstrap_flat = scores[method, "flat"]
        windowed, bootstrap_windowed = scores[method, "windowed"]
        row = dict(dataset="bci_iv_2a", method=method, n_subjects=9, n_trials=5184,
                   n_tokenizer_seeds=len(seeds[method, "flat"]))
        for metric in METRICS:
            row[f"flat_{metric}"] = flat[metric]
            row[f"windowed_{metric}"] = windowed[metric]
            row[f"delta_{metric}"] = windowed[metric] - flat[metric]
        row["delta_kappa_ci_low"], row["delta_kappa_ci_high"] = limits(bootstrap_windowed - bootstrap_flat)
        rows.append(row)
    check_table(rows, path / "paired_summary.csv", ["method"])
    print("MI windowed minus flat, four point estimates and paired intervals verified")
    columns = ["delta_kappa", "delta_kappa_ci_low", "delta_kappa_ci_high"]
    print(pd.DataFrame(rows).set_index("method")[columns].to_string(float_format="{:.4f}".format))


def check_ssvep():
    path = HERE / "ssvep"
    compact = "EEGNet_SSVEP_Waytowich_style"
    seeds = {"EEGNetLite": SEEDS, "SSVEP_FFT": (42,), compact: SEEDS}
    scores = resample_arms(path / "confusion_counts.csv", "method", "seed", seeds,
                          n_folds=8, n_classes=12, per_class=15)
    summary, paired = [], []
    for method, (point, resamples) in scores.items():
        low, high = limits(resamples)
        summary.append(dict(method=method, n_trials=1440, n_subjects=8, n_seeds=len(seeds[method]),
                            **point, kappa_ci_low=low, kappa_ci_high=high))
        if method != compact:
            low, high = limits(scores[compact][1] - resamples)
            paired.append(dict(comparison=f"{compact} minus {method}",
                               delta_kappa=scores[compact][0]["kappa"] - point["kappa"],
                               kappa_ci_low=low, kappa_ci_high=high))
    check_table(summary, path / "summary.csv", ["method"])
    check_table(paired, path / "paired_deltas.csv", ["comparison"])
    print("SSVEP, three pipeline summaries and two paired intervals verified")
    print(pd.DataFrame(paired).set_index("comparison").to_string(float_format="{:.4f}".format))


def check_sleep():
    path = HERE / "sleep_edf"
    counts = pd.read_csv(path / "pooled_confusion_counts.csv")
    support = [37457, 1221, 9489, 2765, 3808]
    rows = []
    for (method, classifier), arm in counts.groupby(["method", "classifier"]):
        scores = []
        for _, repeat in arm.groupby(["tokenizer_seed", "classifier_seed"]):
            matrix = repeat.set_index("true_stage").loc[list(STAGES), list(STAGES)].to_numpy()
            if matrix.dtype.kind not in "iu" or (matrix < 0).any():
                raise ValueError("Sleep stage confusion counts must be nonnegative integers")
            np.testing.assert_array_equal(matrix.sum(axis=1), support)
            scores.append(stage_f1(matrix))
        rows.append(dict(method=method, classifier=classifier, actual_repetitions=len(scores),
                         **dict(zip(STAGES, np.mean(scores, axis=0)))))
    check_table(rows, path / "table_s1.csv", ["method", "classifier"])
    if len(rows) != 15:
        raise ValueError("Table S1 requires 15 method/readout combinations")
    print("Sleep-EDF, 75 stage F1 values verified across 54,740 unique test epochs")


def check_primary():
    path = HERE / "subject_disjoint"
    scores = pd.read_csv(path / "primary_summary.csv").set_index(["dataset", "classifier", "method"]).sort_index()
    paired = pd.read_csv(path / "paired_comparisons.csv")
    for row in paired.itertuples():
        method, reference = row.comparison.split(" minus ")
        scores_by_method = scores.loc[(row.dataset, row.classifier), "kappa_mean_over_training_seeds"]
        np.testing.assert_allclose(scores_by_method[method] - scores_by_method[reference],
                                   row.delta_kappa, atol=1e-12, rtol=0)
    print(f"Subject-disjoint comparison, {len(paired)} signed contrasts agree with method means")


if __name__ == "__main__":
    check_mi()
    check_ssvep()
    check_sleep()
    check_primary()
