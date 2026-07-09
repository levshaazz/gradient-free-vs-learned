# Dataset access

All six datasets are publicly available; raw EEG is **not** redistributed in this
repository. Fetch them into `datasets/raw/` (paths are set in
`eeg_tokenizers/config.py`).

| Dataset | Source | Access |
|---|---|---|
| Sleep-EDF (sleep staging) | PhysioNet `sleep-edfx` | https://physionet.org/content/sleep-edfx/ |
| PhysioNet MI (motor imagery) | PhysioNet `eegmmidb` | https://physionet.org/content/eegmmidb/ |
| Mental Arithmetic (cognitive load) | PhysioNet `eegmat` | https://physionet.org/content/eegmat/ |
| BCI-IV-2a (motor imagery) | MOABB `BNCI2014_001` | via `moabb` (auto-download) |
| EPFL P300 | MOABB `BNCI2014_009` | via `moabb` (auto-download) |
| SSVEP (Nakanishi) | MOABB `Nakanishi2015` | via `moabb` (auto-download) |

MOABB datasets download automatically on first use. For the PhysioNet sets, MNE's
`mne.datasets`/`fetch_data` helpers or a direct download to the paths in
`config.py` both work.
