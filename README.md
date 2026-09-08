<div align="center">

# Gradient-free vs learned tokenizers for EEG
### An amplitude–frequency dichotomy across six EEG datasets

<p>
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg">
  <img alt="Python" src="https://img.shields.io/badge/python-3.11%20%7C%203.12-blue">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c">
  <img alt="MNE-Python" src="https://img.shields.io/badge/MNE--Python-1.x-4e8fc4">
  <img alt="Status" src="https://img.shields.io/badge/paper-submitted-orange">
  <img alt="Reproducibility" src="https://img.shields.io/badge/reproducibility-code%20%2B%20logs%20%2B%20deterministic%20verifier-brightgreen">
</p>

<p><b>Nasybullin A. A., Kornaev A. V.</b> · Innopolis University · 2026</p>

<p><i>Russian Journal of Nonlinear Dynamics</i></p>

</div>

---

## TL;DR

An EEG is the scalar observable of a nonlinear dynamical system — the cortex. **Tokenization** — quantize the amplitude, then compress recurring subsequences into a vocabulary — is a data-driven *symbolic dynamics* of that signal. Across six public EEG datasets and five paradigms, one clean rule holds:

> **Amplitude tokenization is informative when discriminative information lives in the *waveform* (sleep, cognitive load).**
> **It collapses to near chance when the information lives in *spectral power* (motor imagery, SSVEP) — for _every_ tokenizer, learned or not.**

We compare four tokenizers (BPE, Unigram, WordPiece, VQ-VAE) against signal-processing baselines, and show the dichotomy has a **measurable nonlinear-dynamics signature**.

---

## Method at a glance

<div align="center">
  <img src="images/fig_pipeline.png" alt="EEG tokenization pipeline" width="86%"><br/>
  <sub><b>Figure 1.</b> Tokenization as a symbolic dynamics: <b>(1)</b> per-channel adaptive amplitude quantization (a generating partition, <i>B</i>=64) → <b>(2)</b> compress the symbol stream into a vocabulary (BPE / Unigram / WordPiece, or a learned VQ-VAE; <i>V</i>∈{256,512,1024}) → <b>(3)</b> per-channel token histogram → classify. The gradient-free path needs no GPU, pre-training, or backpropagation.</sub>
</div>

---

## The figure that tells the story

<div align="center">
  <img src="images/fig1_heatmap.png" alt="Paradigm dominates tokenizer choice" width="82%"><br/>
  <sub><b>Figure 2.</b> Cohen's κ across methods × datasets. The paradigm — not the tokenizer — decides success. Tokenizers clear κ&gt;0.1 only on the amplitude/mixed group (left); on the frequency-coded group (right) they sit near zero regardless of algorithm.</sub>
</div>

## Headline results

| Paradigm | Coding | Best tokenizer (κ) | Best baseline (κ) |
|---|---|---|---|
| **Sleep-EDF** | mixed | BPE **0.681** | PSD 0.770 |
| Mental Arithmetic | amplitude | BPE 0.204 | PSD 0.173 |
| EPFL P300 | amplitude | Unigram 0.048¹ | EEGNet 0.517 |
| BCI-IV-2a | frequency | Unigram 0.034 | EEGNet 0.272 |
| PhysioNet-MI | frequency | Unigram 0.056 | EEGNet 0.405 |
| SSVEP | frequency | WordPiece 0.004 | SSVEP-FFT 0.659 |

<sub>Best of LogReg / Random Forest, *V*=256, 5 seeds `[42,123,456,789,2024]`. ¹P300 is amplitude-coded but low-SNR / two-class, so tokenizers stay near chance there too. Raw numbers: `results/logs/tokenizer_comparison_results.csv`.</sub>

- **The amplitude–frequency dichotomy is universal.** All four tokenizers — including the learned VQ-VAE — collapse to κ<0.06 on the frequency-coded paradigms.
- **Gradient-free ≈ learned.** BPE/Unigram are competitive with a per-fold VQ-VAE (decisively better only on Sleep-EDF, κ gap +0.119) — with no GPU and no gradients.
- **No universally dominant method** (Friedman χ²=5.54, *p*=0.35, n.s.): the winner is paradigm-specific — PSD on sleep, EEGNet on motor imagery/P300, SSVEP-FFT on SSVEP.

---

## The nonlinear-dynamics signature

Why does amplitude tokenization work where it does? We characterize each paradigm by permutation entropy, sample entropy, Hjorth descriptors and **recurrence quantification analysis** of the delay-embedded attractor — with no classifier and no labels.

<div align="center">
  <table>
    <tr>
      <td width="52%"><img src="images/fig_nld_featurespace.png" alt="Dynamical feature space" width="100%"></td>
      <td width="48%"><img src="images/fig_nld_separation.png" alt="Coding-axis separation" width="100%"></td>
    </tr>
    <tr>
      <td><sub><b>Dynamical feature space.</b> Amplitude-coded paradigms (blue) occupy a low-complexity / high-determinism region; frequency-coded ones (red) a high-complexity / lower-determinism region; the mixed Sleep-EDF sits at the boundary.</sub></td>
      <td><sub><b>Coding-axis separation.</b> Group means: <b>six of seven</b> invariants separate amplitude- from frequency-coded paradigms (spectral entropy is the lone exception). The separation holds even without the mixed Sleep-EDF.</sub></td>
    </tr>
  </table>
</div>

The tokenizable paradigms are the ones whose reconstructed trajectories are **more regular, more recurrence-deterministic, and slower** — exactly the regime in which a compact, recurrent symbolic "word distribution" exists for BPE to capture.

---

## Interpretability

<div align="center">
  <img src="images/fig_before_after.png" alt="From raw EEG to interpretable BPE tokens" width="78%"><br/>
  <sub><b>Figure.</b> Slow delta waves of deep sleep (N3) before and after adaptive quantization + BPE. Merged tokens (colored spans) capture multi-sample amplitude motifs that correspond to recognizable sleep morphologies — interpretable features without any supervision.</sub>
</div>

---

## Reproducible &amp; verified

Every numeric claim in the paper traces to a committed log, checked by a **deterministic verifier** (not by eye):

```bash
python -m eeg_tokenizers.verify_claims_rjnd       # re-derives every number from results/logs/  → all PASS
```

---

## Repository layout

```
.
├── README.md · LICENSE · CITATION.cff · CONTRIBUTING.md
├── pyproject.toml · requirements.txt
├── eeg_tokenizers/            experiment + analysis code
│   ├── tokenizers/            BPE · Unigram · WordPiece · VQ-VAE · RandomMerge
│   ├── quantization.py        adaptive / uniform / μ-law quantizers
│   ├── data_loading.py        6 dataset loaders
│   ├── baselines.py           PSD · EEGNet · SSVEP-FFT · VQ · Chronos
│   ├── run_all.py             master benchmark runner
│   ├── statistics.py          Friedman, effect sizes
│   ├── nonlinear_dynamics.py  permutation/sample entropy, Hjorth, RQA
│   ├── make_paper_figures.py  figures 1–3, tokens
│   ├── make_proof_pdfs.py     nonlinear-dynamics figures (4)
│   ├── verify_claims_rjnd.py       deterministic numeric-claim verifier
│   └── verify_references_rjnd.py   deterministic Crossref/arXiv reference checker
├── results/logs/             committed result CSVs + JSONs
├── data_download/            dataset access instructions (raw data NOT bundled)
└── images/                   figures reused in this README
```

---

## Reproducing the experiments

### Install

```bash
# Python 3.11 / 3.12; uv recommended
uv venv && uv pip install -r requirements.txt   # or: pip install -e .
```

### Data

The six datasets are public (PhysioNet, MOABB); raw EEG is **not** bundled — see [`data_download/`](data_download/). MOABB sets auto-download on first use.

### Run

```bash
python -m eeg_tokenizers.run_all            # full benchmark  → results/logs/*.csv
python -m eeg_tokenizers.statistics         # Friedman + effect sizes
python -m eeg_tokenizers.make_paper_figures # figures 1–3 + tokens
python -m eeg_tokenizers.nonlinear_dynamics # dynamical invariants (Section 4)
python -m eeg_tokenizers.make_proof_pdfs    # figure 4 (dynamical feature space)
```

Experiments were run on a single **RTX 5070 Ti**; the full benchmark takes a few hours with pipeline parallelism.

---

## Datasets used (all public)

| Dataset | Paradigm | Subjects | Reference |
|---|---|---|---|
| BCI-IV-2a | Motor imagery | 9 | Brunner et al. 2008 (Graz TU) |
| PhysioNet-MI | Motor imagery | 20 of 109 | [10.1161/01.CIR.101.23.e215](https://doi.org/10.1161/01.CIR.101.23.e215) |
| Sleep-EDF | Sleep staging | 20 of 78 | [10.1109/10.867928](https://doi.org/10.1109/10.867928) |
| EPFL / BNCI P300 | P300 ERP | 10 | [10.1016/j.jneumeth.2007.03.005](https://doi.org/10.1016/j.jneumeth.2007.03.005) |
| Mental Arithmetic | Cognitive load | 20 of 36 | [10.3390/data4010014](https://doi.org/10.3390/data4010014) |
| SSVEP (Nakanishi) | Steady-state VEP | 8 of 10 | [10.1109/TBME.2017.2694818](https://doi.org/10.1109/TBME.2017.2694818) |

---

## Cite as

```bibtex
@article{nasybullin2026symbolic,
  title   = {Symbolic Dynamics of {EEG} Signals: An Amplitude--Frequency
             Dichotomy Across Six {EEG} Datasets},
  author  = {Nasybullin, Albert A. and Kornaev, Alexei V.},
  journal = {Russian Journal of Nonlinear Dynamics},
  year    = {2026}
}
```

See also [`CITATION.cff`](CITATION.cff).

---

## Contact

- Albert Nasybullin — `a.nasibullin@innopolis.university` — [ORCID 0009-0000-7265-4378](https://orcid.org/0009-0000-7265-4378)
- Alexei Kornaev — `a.kornaev@innopolis.ru` — [ORCID 0000-0001-5121-6045](https://orcid.org/0000-0001-5121-6045)

Innopolis University · Innopolis · Republic of Tatarstan · Russia

## License

MIT — see [LICENSE](LICENSE).
