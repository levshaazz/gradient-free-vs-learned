"""
Entry point for the Gradient-Free vs Learned EEG Tokenizers comparison.

Usage:
    python -m eeg_tokenizers.run_all --quick     # 3 subjects, V=256, 1 seed
    python -m eeg_tokenizers.run_all              # full run
    python -m eeg_tokenizers.run_all --datasets sleep_edf bci_iv_2a
    python -m eeg_tokenizers.run_all --tokenizers BPE Unigram WordPiece
    python -m eeg_tokenizers.run_all --experiments main token_vis mi transfer neural hybrid stats figures
"""
import argparse
import sys


ALL_EXPERIMENTS = ["main", "token_vis", "mi", "transfer", "neural", "hybrid",
                   "stats", "figures"]


def main():
    parser = argparse.ArgumentParser(
        description="Gradient-Free vs Learned EEG Tokenizer Comparison")
    parser.add_argument("--quick", action="store_true",
                        help="Quick run: 3 subjects, V=256, 1 seed")
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="Dataset names (default: all 6)")
    parser.add_argument("--tokenizers", nargs="+", default=None,
                        help="Tokenizer names (default: all)")
    parser.add_argument("--vocab-sizes", nargs="+", type=int, default=None,
                        help="Vocabulary sizes")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Random seeds")
    parser.add_argument("--experiments", nargs="+", default=None,
                        help=f"Experiments to run (default: all). "
                             f"Options: {', '.join(ALL_EXPERIMENTS)}")
    parser.add_argument("--parallel", action="store_true",
                        help="O18: Run CPU tokenizers in parallel (3 workers)")
    parser.add_argument("--max-cpu-parallel", type=int, default=3,
                        help="Max parallel CPU tokenizer workers (default 3)")
    args = parser.parse_args()

    exps = set(args.experiments or ALL_EXPERIMENTS)

    # 1. Main tokenizer comparison (trains once, evaluates raw + log-transformed)
    if "main" in exps:
        if args.parallel:
            from .experiment import run_comparison_parallel
            run_comparison_parallel(
                datasets=args.datasets,
                tokenizer_names=args.tokenizers,
                vocab_sizes=args.vocab_sizes,
                seeds=args.seeds,
                quick=args.quick,
                max_cpu_parallel=args.max_cpu_parallel,
            )
        else:
            from .experiment import run_comparison
            run_comparison(
                datasets=args.datasets,
                tokenizer_names=args.tokenizers,
                vocab_sizes=args.vocab_sizes,
                seeds=args.seeds,
                quick=args.quick,
            )

    # 2. Token visualization
    if "token_vis" in exps:
        from .exp_token_vis import run_token_visualization
        run_token_visualization(
            datasets=args.datasets,
            tokenizer_names=args.tokenizers,
            quick=args.quick,
        )

    # 3. Mutual information analysis
    if "mi" in exps:
        from .exp_mutual_info import run_mutual_info_analysis
        run_mutual_info_analysis(
            datasets=args.datasets,
            tokenizer_names=args.tokenizers,
            quick=args.quick,
        )

    # 4. Cross-dataset transfer
    if "transfer" in exps:
        from .exp_transfer import run_transfer_experiment
        run_transfer_experiment(
            tokenizer_names=args.tokenizers,
            quick=args.quick,
        )

    # 5. Neural sequence classifiers
    if "neural" in exps:
        from .exp_neural_seq import run_neural_seq_experiment
        run_neural_seq_experiment(
            datasets=args.datasets,
            tokenizer_names=args.tokenizers,
            quick=args.quick,
        )

    # 6. Hybrid tokenizer
    if "hybrid" in exps:
        from .exp_hybrid import run_hybrid_experiment
        run_hybrid_experiment(
            datasets=args.datasets,
            tokenizer_names=args.tokenizers,
            quick=args.quick,
        )

    # 7. Statistical analysis (CD diagram, effect sizes)
    if "stats" in exps:
        from .statistics import run_full_statistical_analysis
        run_full_statistical_analysis()

    # TODO: Missing Analysis 4 — Quantization method sweep ablation.
    # Test adaptive vs uniform quantization on sleep_edf with BPE.
    # Implement as a separate ablation experiment (e.g., exp_quant_ablation.py)
    # when ready: sweep DEFAULT_QUANT_METHOD in {"adaptive", "uniform", "mu_law"}
    # and compare BPE histogram classification accuracy.

    # 8. Generate all figures
    if "figures" in exps:
        from .make_figures import make_all_figures
        make_all_figures()


if __name__ == "__main__":
    main()
