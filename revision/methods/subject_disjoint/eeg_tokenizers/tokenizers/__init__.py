from .base import BaseTokenizer
from .bpe import BPETokenizer
from .unigram import UnigramTokenizer
from .wordpiece import WordPieceTokenizer
from .random_merge import RandomMergeTokenizer
from .vqvae import VQVAETokenizer

TOKENIZER_REGISTRY = {
    "BPE": BPETokenizer,
    "Unigram": UnigramTokenizer,
    "WordPiece": WordPieceTokenizer,
    "RandomMerge": RandomMergeTokenizer,
    "VQ-VAE": VQVAETokenizer,
    "PSD": None,       # handled directly in experiment.py
    "EEGNet": None,    # handled directly in experiment.py (raw-epoch classifier)
    "SSVEP_FFT": None, # handled directly in experiment.py (FFT → LogReg)
}
