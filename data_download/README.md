# Dataset access

Obtain raw EEG recordings from the providers below. The original benchmark loaders
use directories under `datasets/raw/`. The participant counts and sampling rates
in the table describe the retained analysis arrays checked for the revised manuscript.

| Dataset | Retained participants | Analysis rate | How the original loader accesses the data |
|---|---|---|---|
| BCI Competition IV, dataset 2a | 9, both sessions | 250 Hz | MOABB `BNCI2014_001` downloads to the configured cache. [BNCI 001-2014](https://bnci-horizon-2020.eu/database/data-sets) |
| PhysioNet Motor Movement/Imagery | 20, `S001`–`S020` | 160 Hz | MNE fetches imagery runs 4, 6, 8, 10, 12 and 14. [PhysioNet EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/) |
| Sleep-EDF Expanded | 20, first night, PSG records `SC4011E0`–`SC4201E0` | 100 Hz | MNE fetches the Sleep Cassette PSG and hypnogram pairs. [PhysioNet Sleep-EDF](https://physionet.org/content/sleep-edfx/1.0.0/) |
| Mental arithmetic | 20, `Subject01`–`Subject20` | 500 Hz | Place the paired EDF files (e.g. `Subject01_1.edf`, `Subject01_2.edf`) directly in `datasets/raw/mental_arithmetic/`. [PhysioNet EEGMAT](https://physionet.org/content/eegmat/1.0.0/) |
| BNCI2014-009, covert and overt ERP-based BCI (P300) | 10 | 256 Hz | MOABB `BNCI2014_009` downloads to the configured cache. The key `epfl_p300` in the archived code and logs refers to this dataset. [BNCI 009-2014](https://bnci-horizon-2020.eu/database/data-sets) |
| Nakanishi 12JFPM SSVEP | 8, `s2.mat`–`s9.mat` | 256 Hz | Place the authors' subject MAT files in `datasets/raw/ssvep_nakanishi/`. [Nakanishi 12JFPM release](https://github.com/mnakanishi/12JFPM_SSVEP) |

The SSVEP source study enrolled ten participants. The original loader picks
files by index after sorting their names, so the selected people depend on which
files are present. In the full ten-file release, `s10.mat` sorts before `s2.mat`.
To reproduce the eight-participant cohort, the [Compact-CNN loader](../revision/methods/ssvep.py)
selects `s2.mat` through `s9.mat` explicitly, with 180 trials per participant.
The archived loader moves the trial axis next to the
target axis, then reshapes the array into 180 trials of 8 channels and 1114
samples. This reproduces the retained input values when applied to those files.

See the [original loader](../eeg_tokenizers/data_loading.py) and
[path configuration](../eeg_tokenizers/config.py) for the cache locations and file handling.
