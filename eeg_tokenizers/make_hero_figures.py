"""
Hero figures: Pipeline Infographic + Before/After EEG visualization.
Chartosaur-inspired: minimal ink, power titles, storytelling.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import sys
from pathlib import Path
from collections import defaultdict

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_DIR = RESULTS_DIR / "plots" / "paper"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 10,
    'figure.dpi': 300, 'savefig.dpi': 300,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.1,
})

# Colorblind-safe
C_BLUE = '#0072B2'
C_ORANGE = '#E69F00'
C_GREEN = '#009E73'
C_PINK = '#CC79A7'
C_VERMILLION = '#D55E00'
C_SKY = '#56B4E9'
C_GRAY = '#999999'


def fig_pipeline():
    """Pipeline infographic: Raw EEG → Quantize → Tokenize → Histogram → Classify"""
    fig, ax = plt.subplots(figsize=(13, 4.0))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(-2.2, 2.5)
    ax.axis('off')

    # --- Step boxes ---
    steps = [
        (1.2, 'Raw EEG\nSignal', '#E3F2FD', 'Continuous\namplitudes'),
        (3.3, 'Quantization\n(B = 64 bins)', '#FFF3E0', 'Adaptive\npercentile\nbinning'),
        (5.5, 'Tokenization', '#E8F5E9', 'BPE / Unigram\nWordPiece'),
        (7.7, 'Histogram\nFeatures', '#F3E5F5', 'L1-normalized\nC x V vector'),
        (9.9, 'Classifier\n(LR / RF)', '#FFEBEE', "Cohen's kappa"),
    ]

    box_w, box_h = 1.8, 1.4
    pad = 0.15  # FancyBboxPatch pad — expands visual box
    # Effective edges (with pad)
    eff_hw = box_w / 2 + pad   # effective half-width
    eff_hh = box_h / 2 + pad   # effective half-height

    for x, title, color, subtitle in steps:
        box = FancyBboxPatch((x - box_w/2, -box_h/2), box_w, box_h,
                              boxstyle=f"round,pad={pad}", facecolor=color,
                              edgecolor='#555', linewidth=1.2)
        ax.add_patch(box)
        ax.text(x, 0.15, title, ha='center', va='center',
                fontsize=9, fontweight='bold', color='#333')
        ax.text(x, -0.45, subtitle, ha='center', va='center',
                fontsize=7, color='#666', fontstyle='italic')

    # --- Arrows between steps: edge-to-edge ---
    arrow_style = dict(arrowstyle='->', color='#555', lw=1.8)
    for i in range(len(steps) - 1):
        x1 = steps[i][0] + eff_hw      # right edge of box i
        x2 = steps[i+1][0] - eff_hw    # left edge of box i+1
        ax.annotate('', xy=(x2, 0), xytext=(x1, 0),
                    arrowprops=arrow_style)

    # --- VQ-VAE branch (rectangular, edge-to-edge) ---
    vq_x, vq_y = 4.3, -1.5
    vq_pad = 0.12
    vq_hw, vq_hh = 1.0 + vq_pad, 0.3 + vq_pad
    vq_box = FancyBboxPatch((vq_x - 1.0, vq_y - 0.3), 2.0, 0.6,
                              boxstyle=f"round,pad={vq_pad}", facecolor='#FCE4EC',
                              edgecolor='#C62828', linewidth=1.5, linestyle='--')
    ax.add_patch(vq_box)
    ax.text(vq_x, vq_y, 'VQ-VAE (learned)', ha='center', va='center',
            fontsize=8, fontweight='bold', color='#C62828')

    raw_x = steps[0][0]
    hist_x = steps[3][0]
    box_bottom = -eff_hh         # actual bottom edge of main boxes (with pad)
    vq_top = vq_y + vq_hh       # actual top edge of VQ-VAE box
    vq_left = vq_x - vq_hw      # actual left edge
    vq_right = vq_x + vq_hw     # actual right edge

    # Left path: Raw bottom-center → down to VQ-VAE level → right to VQ-VAE left edge
    ax.plot([raw_x, raw_x], [box_bottom, vq_y], color='#C62828',
            lw=1.3, linestyle='--', clip_on=False)
    ax.annotate('', xy=(vq_left, vq_y),
                xytext=(raw_x, vq_y),
                arrowprops=dict(arrowstyle='->', color='#C62828', lw=1.3,
                                linestyle='--'))

    # Right path: VQ-VAE right edge → right to Histogram x → up to Histogram bottom edge
    ax.plot([vq_right, hist_x], [vq_y, vq_y], color='#C62828',
            lw=1.3, linestyle='--', clip_on=False)
    ax.annotate('', xy=(hist_x, box_bottom),
                xytext=(hist_x, vq_y),
                arrowprops=dict(arrowstyle='->', color='#C62828', lw=1.3,
                                linestyle='--'))

    # --- Labels ---
    ax.text(1.2, 1.6, 'GRADIENT-FREE PATH', fontsize=8.5,
            fontweight='bold', color=C_GREEN, ha='center')
    ax.annotate('', xy=(9.9, 1.3), xytext=(1.2, 1.3),
                arrowprops=dict(arrowstyle='->', color=C_GREEN, lw=2, alpha=0.4))

    ax.text(4.3, -1.85, 'LEARNED PATH (requires GPU)', fontsize=7,
            color='#C62828', fontstyle='italic', ha='center')

    # --- Top tagline ---
    ax.text(5.8, 2.2, 'Three gradient-free steps from raw EEG to classification',
            ha='center', fontsize=11.5, fontweight='bold', color='#222')
    ax.text(5.8, 1.85, 'No GPU  ·  No pre-training  ·  No backpropagation',
            ha='center', fontsize=8.5, color=C_GRAY)

    fig.savefig(OUT_DIR / "fig_pipeline.png")
    fig.savefig(OUT_DIR / "fig_pipeline.pdf")
    plt.close(fig)
    print("Pipeline infographic saved")


def fig_before_after():
    """Before/After: Raw EEG → Quantized+BPE tokens (2 panels only, wider)"""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from eeg_tokenizers.data_loading import load_dataset
    from eeg_tokenizers.quantization import quantize
    from eeg_tokenizers.tokenizers.bpe import BPETokenizer

    data = load_dataset('sleep_edf', subjects=[1])
    subj = list(data.values())[0]
    epochs = subj['epochs']
    labels = subj['labels']

    stage_names = ['Wake', 'N1', 'N2', 'N3', 'REM']

    # Find N3 epoch (strong delta waves — visually distinctive)
    n3_idx = np.where(labels == 3)[0]
    epoch_idx = n3_idx[len(n3_idx)//3] if len(n3_idx) > 0 else 0

    raw_signal = epochs[epoch_idx, 0, :]
    stage = int(labels[epoch_idx])
    n_time = len(raw_signal)
    sfreq = 100  # Sleep-EDF

    # Z-normalize for display (same as pipeline)
    raw_normed = (raw_signal - raw_signal.mean()) / (raw_signal.std() + 1e-8)

    # Quantize
    raw_2d = raw_signal.reshape(1, -1)
    codes, _ = quantize(raw_2d, 'adaptive', 64, normalize=True)
    codes_1d = codes[0]

    # Train BPE with larger vocab for more interesting merges
    flat = epochs[:, 0, :].reshape(-1, n_time)
    all_codes, _ = quantize(flat, 'adaptive', 64, normalize=True)
    seqs = all_codes.tolist()
    tok = BPETokenizer()
    tok.train(seqs[:1000], vocab_size=256, base_vocab_size=64)
    vocab = tok._vocab

    # Encode
    encoded = tok.encode([codes_1d.tolist()])[0]

    # Token boundaries
    token_boundaries = []
    pos = 0
    for token_id in encoded:
        length = len(vocab.decode_token(token_id))
        token_boundaries.append((pos, pos + length, token_id))
        pos += length

    # Show 3 seconds = 300 samples (compact, readable)
    show_n = min(300, n_time)
    t = np.arange(show_n) / sfreq

    # --- Figure: 2 panels ---
    fig, (ax_raw, ax_tok) = plt.subplots(2, 1, figsize=(12, 4.0),
                                          gridspec_kw={'height_ratios': [1.2, 1]},
                                          sharex=True)

    # Panel (a): Raw EEG
    ax_raw.plot(t, raw_normed[:show_n], color='#333', linewidth=0.8)
    ax_raw.set_ylabel('Z-scored\namplitude', fontsize=9)
    ax_raw.set_title(f'(a) Raw EEG — Sleep stage {stage_names[stage]} '
                     f'(Fpz-Cz, {show_n/sfreq:.0f} s)',
                     fontsize=10, fontweight='bold', loc='left')
    ax_raw.axhline(0, color='#CCC', linewidth=0.5)
    ax_raw.spines['top'].set_visible(False)
    ax_raw.spines['right'].set_visible(False)

    # Panel (b): Quantized + colored BPE tokens
    # Bright colors for merged tokens, transparent for base
    merge_colors = ['#0072B2', '#E69F00', '#009E73', '#CC79A7',
                    '#D55E00', '#56B4E9', '#F0E442', '#999']
    color_idx = 0
    n_labeled = 0
    for start, end, tid in token_boundaries:
        if start >= show_n:
            break
        e = min(end, show_n)
        length = len(vocab.decode_token(tid))
        if length == 1:
            ax_tok.axvspan(start/sfreq, e/sfreq, alpha=0.08,
                           color='#999', linewidth=0)
        else:
            c = merge_colors[color_idx % len(merge_colors)]
            ax_tok.axvspan(start/sfreq, e/sfreq, alpha=0.35,
                           color=c, linewidth=0)
            # Label first 4 merged tokens (staggered to avoid overlap)
            if n_labeled < 4 and length >= 3:
                mid_t = (start + e) / 2 / sfreq
                # Stagger: alternate top/bottom
                y_offset = 8 if n_labeled % 2 == 0 else -12
                mid_y = codes_1d[start] + y_offset
                ax_tok.annotate(f'T{tid} (len={length})',
                                xy=(mid_t, codes_1d[start]),
                                xytext=(mid_t, mid_y),
                                fontsize=6.5, ha='center', color=c,
                                fontweight='bold',
                                arrowprops=dict(arrowstyle='-',
                                                color=c, lw=0.5),
                                bbox=dict(boxstyle='round,pad=0.1',
                                          facecolor='white', alpha=0.9,
                                          edgecolor=c, linewidth=0.5))
                n_labeled += 1
            color_idx += 1

    ax_tok.step(t, codes_1d[:show_n], color='#333', linewidth=0.7, where='mid')
    ax_tok.set_ylabel('Quantization\nbin (0–63)', fontsize=9)
    ax_tok.set_xlabel('Time (seconds)', fontsize=10)
    ax_tok.set_title('(b) After quantization (B=64) + BPE tokenization (V=256)',
                     fontsize=10, fontweight='bold', loc='left')
    ax_tok.spines['top'].set_visible(False)
    ax_tok.spines['right'].set_visible(False)

    # Add legend
    from matplotlib.patches import Patch
    ax_tok.legend(handles=[
        Patch(facecolor='#0072B2', alpha=0.35, label='Merged BPE token'),
        Patch(facecolor='#999', alpha=0.08, label='Base symbol (unmerged)'),
    ], loc='upper right', fontsize=7, framealpha=0.9)

    fig.suptitle('From raw EEG to interpretable BPE tokens',
                 fontsize=11, fontweight='bold', y=1.01)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig_before_after.png")
    fig.savefig(OUT_DIR / "fig_before_after.pdf")
    plt.close(fig)
    print("Before/After figure saved")


if __name__ == "__main__":
    fig_pipeline()
    fig_before_after()
    print("\nHero figures generated.")
