# Contributing to gradient-free-vs-learned

Thank you for your interest in contributing to this project.

## How to contribute

1. **Fork** the repository and create a feature branch from `main`.
2. **Install** the development environment (Python 3.11 / 3.12):
   ```bash
   pip install -e ".[all]"          # or: uv pip install -r requirements.txt
   ```
3. **Run** the quick smoke test to verify your setup (3 subjects, `V=256`, 1 seed):
   ```bash
   python -m eeg_tokenizers.run_all --quick
   ```
4. **Check** that the committed numbers still reproduce from the logs:
   ```bash
   python -m eeg_tokenizers.verify_claims_rjnd
   ```
5. **Make** your changes — keep commits focused and descriptive.
6. **Submit** a pull request with a clear description of what you changed and why.

## Reporting issues

Open a GitHub issue with:
- A clear title and description
- Steps to reproduce (if applicable)
- Expected vs. actual behaviour
- Your Python version, OS, and GPU (if relevant)

## Code style

- Follow existing code conventions in the repository.
- Use type hints where practical.
- Keep imports inside functions for heavy dependencies (torch, pandas) to avoid slow startup.

## Adding experiments

New experiments follow the pattern in `eeg_tokenizers/exp_*.py`
(`exp_hybrid.py`, `exp_mutual_info.py`, `exp_transfer.py`, `exp_token_vis.py`):

- Accept `datasets`, `vocab_sizes`, `seeds` parameters
- Save results to `results/logs/` as CSV
- Add a runner entry in `eeg_tokenizers/run_all.py`
- Preserve the resume behaviour (skip already-computed rows; see `eeg_tokenizers/experiment.py`)

## Adding tokenizers

- Subclass `BaseTokenizer` (`eeg_tokenizers/tokenizers/base.py`)
- Add the module under `eeg_tokenizers/tokenizers/`
- Register it in `TOKENIZER_REGISTRY` in `eeg_tokenizers/tokenizers/__init__.py`

## Adding datasets

- Document how to obtain the raw data in `data_download/` (raw EEG is **not** committed;
  it is expected under `datasets/raw/`, see `RAW_DATA_DIR` in `eeg_tokenizers/config.py`)
- Add a loader function in `eeg_tokenizers/data_loading.py`
- Register the dataset in `DATASET_PATHS` and `DATASET_INFO` in `eeg_tokenizers/config.py`

## Reproducibility

Every numeric claim in the paper is re-derived from the committed logs in `results/logs/`
by `eeg_tokenizers/verify_claims_rjnd.py`. If a change alters any reported number, the
verifier must still pass — update the logs, not the manuscript text.
