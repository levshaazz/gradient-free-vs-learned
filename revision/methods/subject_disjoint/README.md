# Tokenizers for the subject-disjoint experiment

The Python files in this directory match the recorded training-source hashes for the subject-disjoint results. The dictionary models and VQ-VAE used in that experiment are under `eeg_tokenizers/`. The accompanying manifest records SHA-256 for each training source file and the generation identifier.

The BPE trainer refreshes the priority of adjacent pairs when their counts decrease. The VQ-VAE entropy term uses mean soft code assignments. The earlier benchmark code and its aggregate scores are preserved in [commit f9123d5](https://github.com/levshaazz/gradient-free-vs-learned/tree/f9123d58d431e3b2bbe6e4dced7abe0b1c5049dd). The main comparison and the subject-disjoint results use different evaluation procedures.

To import this snapshot, start Python from this directory. With the project dependencies installed, the following check prints the two successive BPE merges:

```python
from eeg_tokenizers.bpe_engine import train_bpe

sequences = [[0, 0]] * 5 + [[1, 0, 0]] + [[1, 0]] * 3
model = train_bpe(sequences, vocab_size=66, base_vocab_size=64, verbose=False)
print(model.merges)  # [(0, 0), (1, 0)]
```
