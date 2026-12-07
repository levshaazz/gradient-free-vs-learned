# Methods for the matched follow-up experiments

## BCI Competition IV-2a token histograms

`histogram_pair` takes one token sequence per signal, its fitted vocabulary's token widths in samples, the epoch length, window length, vocabulary size and number of samples covered by the tokenizer. It returns L1-normalized counts per signal and per signal/window. Each token enters the window containing the midpoint of its original span. Midpoints on a boundary go to the later window. Empty windows stay zero. [Pooling code](histograms.py) · [Paired classification results](../mi_windows/paired_summary.csv)

The motor imagery comparison used 1,001 samples at 250 Hz, 22 channels and 64-sample windows. The dictionary tokenizers covered all 1,001 samples. The VQ-VAE covered the first 960 and left the final 41-sample window empty. To prepare a readout, reshape the two outputs to one row per trial in channel–vocabulary or channel–window–vocabulary order. This function starts with the token streams from each fitted outer-fold tokenizer.

## Nakanishi 12-target SSVEP

`ssvep.py` reproduces the Compact-CNN arm using the PyTorch implementation of Waytowich et al.'s EEGNet_SSVEP architecture. The study inputs are 180 trials each from `s2.mat` through `s9.mat`. The loader moves the trial axis next to the target axis and reshapes to (trial, channel, sample). It then filters each trial at 9–30 Hz and takes four one-second segments starting at sample index 38 (zero-based). [Model and training code](ssvep.py) · [Architecture paper](https://doi.org/10.1088/1741-2552/aae5d8) · [Authors' Keras model](https://github.com/vlawhern/arl-eegmodels/blob/4a512e503198db2010848813ead9afbf8cd54c97/EEGModels.py#L160-L223)

Each of eight folds holds out one participant. For each of five seeds, `fit_cell` estimates channel means and standard deviations on five training participants. It runs 500 Adam updates, checks trial-level negative log-likelihood on two validation participants every 25 updates and keeps the best checkpoint. The model averages the four segment probability vectors to classify each held-out trial. The protocol records the exact participant assignments and seeds for all 40 fits. [Protocol and splits](ssvep_protocol.json) · [Matched results](../ssvep/summary.csv)

## Running the examples

From the repository root, install the package with PyTorch and run the CPU check on synthetic data.

```bash
python -m pip install -e ".[gpu]"
python -m revision.methods.smoke
```

For a study fit, download `s2.mat` through `s9.mat` from the authors' data directory and pass their parent directory to the command below. It prints the selected step and held-out accuracy for one fold and seed. The study used CUDA 12.8 with PyTorch 2.12.0.dev20260408, NumPy 1.26.4 and SciPy 1.11.4. The CPU option runs the same protocol and can produce different floating-point results. [Source MAT files](https://github.com/mnakanishi/12JFPM_SSVEP/tree/master/data)

```bash
python -m revision.methods.ssvep --data-dir /path/to/12JFPM_SSVEP/data --fold 0 --seed 42 --device cuda
```

The repository contains aggregate results, the SSVEP fitting procedure and the MI pooling step. Obtain raw EEG from the providers. Fitted model checkpoints and MI token streams are outside this release.

## Subject-disjoint tokenizer source

The [training-source snapshot](subject_disjoint/) contains the BPE and VQ-VAE implementations for the subject-disjoint experiment, their dependencies and verified SHA-256 values.
