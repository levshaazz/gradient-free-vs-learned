"""
Statistical analysis for the tokenizer comparison.

Bootstrap confidence intervals and pairwise significance tests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

from .config import N_BOOTSTRAP, LOGS_DIR
from .utils import get_logger

logger = get_logger("statistics")


def bootstrap_ci(values: np.ndarray, n_boot: int = N_BOOTSTRAP,
                 alpha: float = 0.05, seed: int = 42) -> tuple[float, float, float]:
    """
    Compute bootstrap confidence interval for the mean.

    Returns: (mean, ci_lower, ci_upper)
    """
    rng = np.random.RandomState(seed)
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    if n == 1:
        return float(values[0]), float(values[0]), float(values[0])

    boot_means = np.array([
        values[rng.randint(0, n, n)].mean() for _ in range(n_boot)
    ])
    lo = np.percentile(boot_means, 100 * alpha / 2)
    hi = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return float(values.mean()), float(lo), float(hi)


def bootstrap_paired_test(a: np.ndarray, b: np.ndarray,
                          n_boot: int = N_BOOTSTRAP,
                          seed: int = 42) -> float:
    """
    Legacy two-sample label permutation on equal-length configuration arrays.
    The historical function name is retained for existing callers.
    """
    rng = np.random.RandomState(seed)
    n = min(len(a), len(b))
    if n == 0:
        return 1.0
    a, b = a[:n], b[:n]
    observed_diff = a.mean() - b.mean()

    # Pool and resample under H0
    pooled = np.concatenate([a, b])
    count = 0
    for _ in range(n_boot):
        perm = rng.permutation(2 * n)
        a_boot = pooled[perm[:n]]
        b_boot = pooled[perm[n:]]
        if abs(a_boot.mean() - b_boot.mean()) >= abs(observed_diff):
            count += 1
    return count / n_boot


def analyze_results(csv_path: Optional[Path] = None,
                    output_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Analyze tokenizer comparison results with bootstrap CIs.

    Average archived configurations within each tokenizer and dataset.
    The descriptive intervals resample configuration rows.

    Returns a DataFrame and optionally saves to output_path.
    """
    if csv_path is None:
        csv_path = LOGS_DIR / "tokenizer_comparison_results.csv"
    if output_path is None:
        output_path = LOGS_DIR / "tokenizer_comparison_summary.csv"

    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df)} rows from {csv_path}")

    # Primary metrics
    metrics = {
        "lr_kappa": "LR κ",
        "rf_kappa": "RF κ",
        "lr_balanced_accuracy": "LR bal_acc",
        "rf_balanced_accuracy": "RF bal_acc",
    }

    rows = []
    for (tok, ds), grp in df.groupby(["tokenizer", "dataset"]):
        row = {"tokenizer": tok, "dataset": ds, "n_seeds": grp["seed"].nunique(),
               "n_configurations": len(grp)}

        for metric_col, label in metrics.items():
            if metric_col not in grp.columns:
                continue
            vals = grp[metric_col].dropna().values
            if len(vals) == 0:
                continue
            mean, ci_lo, ci_hi = bootstrap_ci(vals)
            row[f"{metric_col}_mean"] = round(mean, 4)
            row[f"{metric_col}_ci_lo"] = round(ci_lo, 4)
            row[f"{metric_col}_ci_hi"] = round(ci_hi, 4)

        # Best classifier selection (max of LR and RF kappa)
        lr_k = row.get("lr_kappa_mean", -1)
        rf_k = row.get("rf_kappa_mean", -1)
        row["best_kappa"] = max(lr_k, rf_k)
        row["best_classifier"] = "RF" if rf_k > lr_k else "LR"
        if tok == "EEGNet":
            # The archive repeats the neural classifier's scores in both fields.
            row["best_classifier"] = "neural_head"

        rows.append(row)

    summary = pd.DataFrame(rows)
    summary = summary.sort_values(["dataset", "best_kappa"], ascending=[True, False])
    summary.to_csv(output_path, index=False)
    logger.info(f"Summary saved to {output_path}")

    return summary


def pairwise_significance(csv_path: Optional[Path] = None,
                          metric: str = "lr_kappa") -> pd.DataFrame:
    """
    Legacy exploratory configuration-level comparisons within each dataset.

    Returns DataFrame with columns: dataset, tok_a, tok_b, diff, p_value.
    """
    if csv_path is None:
        csv_path = LOGS_DIR / "tokenizer_comparison_results.csv"

    df = pd.read_csv(csv_path)
    results = []

    for ds, ds_grp in df.groupby("dataset"):
        tokenizers = ds_grp["tokenizer"].unique()
        for i, tok_a in enumerate(tokenizers):
            for tok_b in tokenizers[i + 1:]:
                vals_a = ds_grp[ds_grp["tokenizer"] == tok_a][metric].dropna().values
                vals_b = ds_grp[ds_grp["tokenizer"] == tok_b][metric].dropna().values
                if len(vals_a) == 0 or len(vals_b) == 0:
                    continue
                diff = vals_a.mean() - vals_b.mean()
                p = bootstrap_paired_test(vals_a, vals_b)
                results.append({
                    "dataset": ds,
                    "tok_a": tok_a,
                    "tok_b": tok_b,
                    "mean_diff": round(diff, 4),
                    "p_value": round(p, 4),
                    "significant": p < 0.05,
                })

    return pd.DataFrame(results)


# ─── Effect sizes ────────────────────────────────────────────────────────────

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Unpaired Cohen's d with pooled standard deviation."""
    na, nb = len(a), len(b)
    if na + nb < 3:
        return 0.0
    pooled_std = np.sqrt(((na - 1) * np.var(a, ddof=1) +
                           (nb - 1) * np.var(b, ddof=1)) / (na + nb - 2))
    if pooled_std < 1e-10:
        return 0.0
    return float((a.mean() - b.mean()) / pooled_std)


def cohens_d_paired(a: np.ndarray, b: np.ndarray) -> float:
    """Paired Cohen's d_z = mean(diff) / std(diff)."""
    n = min(len(a), len(b))
    if n < 2:
        return 0.0
    diff = a[:n] - b[:n]
    sd = np.std(diff, ddof=1)
    if sd < 1e-10:
        return 0.0
    return float(diff.mean() / sd)


# ─── Friedman + Nemenyi (Demsar 2006) ───────────────────────────────────────

def compute_rank_matrix(csv_path: Optional[Path] = None,
                        metric: str = "lr_kappa") -> tuple[np.ndarray, list, list]:
    """
    Rank tokenizers per dataset. Returns (rank_matrix, tokenizer_names, dataset_names).
    rank_matrix shape: (n_datasets, n_tokenizers).
    """
    if csv_path is None:
        csv_path = LOGS_DIR / "tokenizer_comparison_results.csv"
    df = pd.read_csv(csv_path)

    # One block per dataset. Average over vocabulary, seed and histogram
    # transform. For EEGNet, lr_kappa stores its own classifier's score.
    if not np.isfinite(df[metric]).all():
        raise ValueError(f"Expected finite scores in {metric}")
    scores = df.groupby(["dataset", "tokenizer"])[metric].mean().unstack()
    complete = scores.dropna(axis="columns")
    ranks = complete.rank(axis="columns", ascending=False, method="average")
    return ranks.to_numpy(), ranks.columns.tolist(), ranks.index.tolist()


def friedman_test(rank_matrix: np.ndarray) -> tuple[float, float]:
    """Friedman omnibus test. Returns (chi2, p_value)."""
    from scipy import stats
    n_ds, n_tok = rank_matrix.shape
    if n_ds < 2 or n_tok < 3:
        raise ValueError("Friedman test requires at least two datasets and three complete methods")
    if np.all(rank_matrix == rank_matrix[:, :1]):
        raise ValueError("Friedman test is undefined when all methods tie in every dataset")
    # scipy expects each column = one treatment
    stat, p = stats.friedmanchisquare(*[rank_matrix[:, j] for j in range(n_tok)])
    return float(stat), float(p)


def nemenyi_cd(n_methods: int, n_datasets: int, alpha: float = 0.05) -> float:
    """
    Critical difference for Nemenyi post-hoc test.
    CD = q_alpha * sqrt(k*(k+1) / (6*N))

    q_alpha values from Demsar (2006) Table 5 for alpha=0.05.
    """
    # q_alpha for alpha=0.05, k methods (studentized range / sqrt(2))
    # Approximate with tabulated values for common k
    q_table = {
        2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728,
        6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
    }
    q = q_table.get(n_methods, 2.569)  # default to k=4
    return q * np.sqrt(n_methods * (n_methods + 1) / (6 * n_datasets))


def plot_critical_difference(rank_matrix: np.ndarray, names: list[str],
                              cd: float, title: str = "Critical Difference Diagram",
                              save_path: Optional[Path] = None):
    """
    Draw Critical Difference diagram (Demsar 2006).
    Methods connected by a bar are NOT significantly different.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    avg_ranks = rank_matrix.mean(axis=0)
    n = len(names)

    # Sort by average rank
    order = np.argsort(avg_ranks)
    sorted_names = [names[i] for i in order]
    sorted_ranks = avg_ranks[order]

    fig, ax = plt.subplots(figsize=(10, 2 + n * 0.3))

    # Number line
    lo = 1
    hi = n
    ax.set_xlim(lo - 0.3, hi + 0.3)
    ax.set_ylim(-0.5, n * 0.5 + 1)
    ax.axhline(0.5, color="black", linewidth=0.8)

    # Tick marks
    for r in range(1, n + 1):
        ax.plot([r, r], [0.4, 0.6], "k-", linewidth=0.8)
        ax.text(r, 0.2, str(r), ha="center", fontsize=9)

    # Place method names
    left_methods = order[:n // 2]
    right_methods = order[n // 2:]

    y_pos = {}
    for i, idx in enumerate(left_methods):
        y = 1.0 + i * 0.5
        rank = avg_ranks[idx]
        ax.plot([rank, rank], [0.5, y], "k-", linewidth=0.6)
        ax.text(rank - 0.1, y, f"{names[idx]} ({rank:.2f})",
                ha="right", va="center", fontsize=8)
        y_pos[idx] = y

    for i, idx in enumerate(right_methods):
        y = 1.0 + i * 0.5
        rank = avg_ranks[idx]
        ax.plot([rank, rank], [0.5, y], "k-", linewidth=0.6)
        ax.text(rank + 0.1, y, f"({rank:.2f}) {names[idx]}",
                ha="left", va="center", fontsize=8)
        y_pos[idx] = y

    # Draw CD bars (connect methods within CD of each other)
    groups = []
    for i in range(n):
        for j in range(i + 1, n):
            if abs(sorted_ranks[i] - sorted_ranks[j]) < cd:
                # Check if this pair extends an existing group
                merged = False
                for g in groups:
                    if order[i] in g or order[j] in g:
                        g.add(order[i])
                        g.add(order[j])
                        merged = True
                        break
                if not merged:
                    groups.append({order[i], order[j]})

    # Merge overlapping groups
    merged_groups = []
    for g in groups:
        found = False
        for mg in merged_groups:
            if mg & g:
                mg.update(g)
                found = True
                break
        if not found:
            merged_groups.append(g)

    bar_y = max(y_pos.values(), default=1.0) + 0.5
    for gi, g in enumerate(merged_groups):
        ranks_in_group = [avg_ranks[idx] for idx in g]
        lo_r = min(ranks_in_group)
        hi_r = max(ranks_in_group)
        y = bar_y + gi * 0.3
        ax.plot([lo_r, hi_r], [y, y], "k-", linewidth=2.5, solid_capstyle="round")

    ax.text((1 + n) / 2, -0.3, f"CD = {cd:.2f}", ha="center", fontsize=9,
            style="italic")

    ax.set_title(title, fontsize=11)
    # Hide spines but keep text visible (axis("off") would hide tick text too)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        fig.savefig(save_path.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
    return fig


# ─── Bayesian signed-rank ───────────────────────────────────────────────────

def bayesian_signed_rank(a: np.ndarray, b: np.ndarray,
                          rope: float = 0.01, n_samples: int = 10000,
                          seed: int = 42) -> dict:
    """
    Simplified Bayesian signed-rank test (Benavoli et al. 2017).

    Returns: {p_a_better, p_rope, p_b_better}
    """
    rng = np.random.RandomState(seed)
    n = min(len(a), len(b))
    if n < 2:
        return {"p_a_better": 0.5, "p_rope": 0.0, "p_b_better": 0.5}

    diff = a[:n] - b[:n]

    # Bootstrap the mean difference
    boot_means = np.array([
        diff[rng.randint(0, n, n)].mean() for _ in range(n_samples)
    ])

    p_a = float((boot_means > rope).mean())
    p_b = float((boot_means < -rope).mean())
    p_rope = float(1 - p_a - p_b)

    return {
        "p_a_better": round(p_a, 4),
        "p_rope": round(p_rope, 4),
        "p_b_better": round(p_b, 4),
    }


# ─── Run full statistical analysis ──────────────────────────────────────────

def run_full_statistical_analysis(csv_path: Optional[Path] = None) -> dict:
    """Run statistical tests and generate a post-hoc diagram for a significant omnibus test."""
    import json

    if csv_path is None:
        csv_path = LOGS_DIR / "tokenizer_comparison_results.csv"

    results = {}

    # 1. Summary with CIs
    analyze_results(csv_path)
    results["summary_saved"] = True

    # 2. Pairwise significance
    pw = pairwise_significance(csv_path)
    if len(pw) > 0:
        pw.to_csv(LOGS_DIR / "pairwise_significance.csv", index=False)
        results["n_significant_pairs"] = int(pw["significant"].sum())
        results["pairwise_scope"] = (
            "Legacy exploratory configuration-row permutations at unadjusted p < 0.05. "
            "The tests use equally long prefixes and do not pair subjects."
        )

    # 3. Friedman + Nemenyi
    rank_matrix, tok_names, ds_names = compute_rank_matrix(csv_path)
    results["avg_ranks"] = {name: round(float(rank_matrix[:, i].mean()), 2)
                            for i, name in enumerate(tok_names)}

    chi2, p = friedman_test(rank_matrix)
    results["friedman_metric"] = "lr_kappa"
    results["friedman_aggregation"] = (
        "Mean over archived configurations per dataset and method; EEGNet uses "
        "its native classifier. Rank complete methods within datasets with average ties."
    )
    results["friedman_datasets"] = ds_names
    results["friedman_df"] = len(tok_names) - 1
    results["friedman_chi2"] = round(chi2, 4)
    results["friedman_p"] = round(p, 6)

    n_methods = len(tok_names)
    n_datasets = len(ds_names)
    cd = nemenyi_cd(n_methods, n_datasets)
    results["nemenyi_cd"] = round(cd, 3)

    # CD diagram
    from .config import PLOTS_DIR
    results["cd_diagram_saved"] = None
    if p < 0.05:
        cd_path = PLOTS_DIR / "fig6_critical_difference.png"
        plot_critical_difference(rank_matrix, tok_names, cd, save_path=cd_path)
        results["cd_diagram_saved"] = cd_path.name

    # 4. Effect sizes for top comparison
    logger.info(f"Friedman chi2={chi2:.2f}, p={p:.4f}, CD={cd:.2f}")
    logger.info(f"Avg ranks: {results['avg_ranks']}")

    # Save
    stats_path = LOGS_DIR / "statistical_tests.json"
    with open(stats_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Stats saved to {stats_path}")

    return results
