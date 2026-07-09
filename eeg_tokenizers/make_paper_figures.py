"""
Publication-quality figures for paper_en.tex.
All text in English. DPI=300. Consistent style.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import csv
from pathlib import Path
from collections import defaultdict

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_DIR = RESULTS_DIR / "plots" / "paper"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Consistent style for ALL figures
STYLE = {
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'axes.spines.top': False,
    'axes.spines.right': False,
}
plt.rcParams.update(STYLE)

DS_ORDER = ['sleep_edf', 'mental_arithmetic', 'epfl_p300',
            'bci_iv_2a', 'physionet_mi', 'ssvep_nakanishi']
DS_LABEL = {
    'sleep_edf': 'Sleep-EDF', 'mental_arithmetic': 'Mental Arith.',
    'epfl_p300': 'EPFL P300', 'bci_iv_2a': 'BCI-IV-2a',
    'physionet_mi': 'PhysioNet MI', 'ssvep_nakanishi': 'SSVEP',
}
DS_TYPE = {
    'sleep_edf': 'mixed', 'mental_arithmetic': 'amp', 'epfl_p300': 'amp',
    'bci_iv_2a': 'freq', 'physionet_mi': 'freq', 'ssvep_nakanishi': 'freq',
}

TOK_ORDER = ['BPE', 'Unigram', 'WordPiece', 'VQ-VAE', 'PSD', 'EEGNet', 'SSVEP_FFT']
TOK_COLORS = {
    'BPE': '#1976D2', 'Unigram': '#388E3C', 'WordPiece': '#F57C00',
    'VQ-VAE': '#D32F2F', 'PSD': '#7B1FA2', 'EEGNet': '#5D4037',
    'SSVEP_FFT': '#455A64',
}
TOK_MARKERS = {
    'BPE': 'o', 'Unigram': 's', 'WordPiece': '^', 'VQ-VAE': 'D',
    'PSD': 'P', 'EEGNet': 'X', 'SSVEP_FFT': '*',
}


def _load_v256_raw():
    data = defaultdict(lambda: defaultdict(list))
    path = RESULTS_DIR / "logs" / "tokenizer_comparison_results.csv"
    with open(path) as f:
        for row in csv.DictReader(f):
            if row['log_transform'] != 'False':
                continue
            tok, ds = row['tokenizer'], row['dataset']
            v = int(row['vocab_size'])
            if tok not in ('PSD', 'EEGNet', 'SSVEP_FFT') and v != 256:
                continue
            data[(tok, ds)]['lr'].append(float(row.get('lr_kappa', 0)))
            data[(tok, ds)]['rf'].append(float(row.get('rf_kappa', 0)))
    return data


# =========================================================================
# FIG 1: HEATMAP  method × dataset
# =========================================================================
def fig1_heatmap():
    data = _load_v256_raw()
    toks = ['BPE', 'Unigram', 'WordPiece', 'VQ-VAE', 'PSD', 'EEGNet']
    n_tok, n_ds = len(toks), len(DS_ORDER)

    mat = np.zeros((n_tok, n_ds))
    for i, tok in enumerate(toks):
        for j, ds in enumerate(DS_ORDER):
            if (tok, ds) in data:
                lr = np.mean(data[(tok, ds)]['lr'])
                rf = np.mean(data[(tok, ds)]['rf'])
                mat[i, j] = max(lr, rf)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    im = ax.imshow(mat, cmap='YlOrRd', aspect='auto', vmin=0, vmax=0.8)

    ax.set_xticks(range(n_ds))
    ax.set_xticklabels([DS_LABEL[ds] for ds in DS_ORDER], rotation=30, ha='right')
    ax.set_yticks(range(n_tok))
    ax.set_yticklabels(toks)

    # Annotate each cell
    for i in range(n_tok):
        for j in range(n_ds):
            v = mat[i, j]
            color = 'white' if v > 0.4 else 'black'
            weight = 'bold' if v == mat[:, j].max() else 'normal'
            ax.text(j, i, f'{v:.3f}', ha='center', va='center',
                    fontsize=8, color=color, fontweight=weight)

    # Paradigm type markers on top
    for j, ds in enumerate(DS_ORDER):
        t = DS_TYPE[ds]
        marker = '▲' if t == 'amp' else '▼' if t == 'freq' else '◆'
        color = '#E65100' if t == 'amp' else '#1565C0' if t == 'freq' else '#6A1B9A'
        ax.text(j, -0.7, marker, ha='center', va='center',
                fontsize=10, color=color)

    # Legend for paradigm types
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='$▲$', color='w', markerfacecolor='#E65100',
               markersize=8, label='Amplitude-coded'),
        Line2D([0], [0], marker='$▼$', color='w', markerfacecolor='#1565C0',
               markersize=8, label='Frequency-coded'),
        Line2D([0], [0], marker='$◆$', color='w', markerfacecolor='#6A1B9A',
               markersize=8, label='Mixed'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=7,
              framealpha=0.9)

    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label("Cohen's κ", fontsize=9)

    ax.set_title("Tokenizer Performance Across Six EEG Paradigms", fontsize=11)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig1_heatmap.png")
    fig.savefig(OUT_DIR / "fig1_heatmap.pdf")
    plt.close(fig)
    print(f"Fig 1 saved: {OUT_DIR / 'fig1_heatmap.png'}")


# =========================================================================
# FIG 2: DOT PLOT (Cleveland-style)
# =========================================================================
def fig2_dotplot():
    data = _load_v256_raw()
    toks = ['BPE', 'Unigram', 'WordPiece', 'VQ-VAE', 'PSD', 'EEGNet']

    fig, axes = plt.subplots(1, 2, figsize=(10, 4),
                              gridspec_kw={'width_ratios': [1, 1]})

    # Split: amplitude (left) vs frequency (right)
    amp_ds = [ds for ds in DS_ORDER if DS_TYPE[ds] in ('amp', 'mixed')]
    freq_ds = [ds for ds in DS_ORDER if DS_TYPE[ds] == 'freq']

    for ax, ds_list, title in [
        (axes[0], amp_ds, '(a) Amplitude-coded paradigms'),
        (axes[1], freq_ds, '(b) Frequency-coded paradigms'),
    ]:
        y_positions = np.arange(len(ds_list))
        for tok in toks:
            x_vals = []
            x_stds = []
            for ds in ds_list:
                if (tok, ds) in data:
                    lr = np.array(data[(tok, ds)]['lr'])
                    rf = np.array(data[(tok, ds)]['rf'])
                    best = np.maximum(lr, rf)
                    x_vals.append(np.mean(best))
                    x_stds.append(np.std(best, ddof=1))
                else:
                    x_vals.append(np.nan)
                    x_stds.append(0)

            offset = (toks.index(tok) - len(toks)/2) * 0.12
            ax.errorbar(x_vals, y_positions + offset, xerr=x_stds,
                        fmt=TOK_MARKERS[tok], color=TOK_COLORS[tok],
                        markersize=6, capsize=2, linewidth=1,
                        label=tok if ds_list == amp_ds else None)

        ax.set_yticks(y_positions)
        ax.set_yticklabels([DS_LABEL[ds] for ds in ds_list])
        ax.set_xlabel("Cohen's κ")
        ax.set_title(title, fontsize=10)
        ax.axvline(x=0, color='gray', linewidth=0.5, linestyle='-')
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.3)

    axes[0].legend(loc='lower right', fontsize=7, ncol=2,
                    framealpha=0.9)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_dotplot.png")
    fig.savefig(OUT_DIR / "fig2_dotplot.pdf")
    plt.close(fig)
    print(f"Fig 2 saved: {OUT_DIR / 'fig2_dotplot.png'}")


# =========================================================================
# FIG 3: DIAGNOSTIC MAP (English version)
# =========================================================================
def fig3_diagnostic_en():
    fold_data = defaultdict(lambda: defaultdict(dict))
    path = RESULTS_DIR / "logs" / "per_fold_results.csv"
    with open(path) as f:
        for row in csv.DictReader(f):
            if row.get('dataset') != 'sleep_edf':
                continue
            if row.get('vocab_size') != '256' or row.get('seed') != '42':
                continue
            tok = row.get('tokenizer', '')
            fold = int(row.get('fold', 0))
            fold_data[tok][fold] = {
                'test': float(row.get('fold_kappa_rf', 0)),
                'gap': float(row.get('gen_gap_rf', 0)),
            }

    toks = ['BPE', 'Unigram', 'WordPiece', 'VQ-VAE', 'PSD', 'EEGNet']
    toks = [t for t in toks if t in fold_data]
    folds = sorted(set().union(*[fold_data[t].keys() for t in toks]))
    n_toks, n_folds = len(toks), len(folds)

    kappa_mat = np.zeros((n_toks, n_folds))
    gap_mat = np.zeros((n_toks, n_folds))
    for i, tok in enumerate(toks):
        for j, fold in enumerate(folds):
            if fold in fold_data[tok]:
                kappa_mat[i, j] = fold_data[tok][fold]['test']
                gap_mat[i, j] = fold_data[tok][fold]['gap']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8),
                                    gridspec_kw={'width_ratios': [1.3, 1]})

    # Left: Kappa heatmap
    im = ax1.imshow(kappa_mat, cmap='RdYlGn', aspect='auto', vmin=0, vmax=0.85)
    ax1.set_xticks(range(n_folds))
    ax1.set_xticklabels([f'Fold {f+1}' for f in folds])
    ax1.set_yticks(range(n_toks))
    ax1.set_yticklabels(toks)

    for i in range(n_toks):
        for j in range(n_folds):
            k = kappa_mat[i, j]
            g = gap_mat[i, j]
            color = 'white' if k > 0.5 else 'black'
            ax1.text(j, i, f'{k:.2f}', ha='center', va='center',
                     fontsize=8, color=color, fontweight='bold')
            if g > 0.1:
                ax1.plot(j, i, 'o', markersize=min(g * 25, 15),
                         markeredgecolor='red', markerfacecolor='none',
                         markeredgewidth=1.5)

    cb = fig.colorbar(im, ax=ax1, shrink=0.8, pad=0.02)
    cb.set_label("Cohen's κ (test)", fontsize=9)
    ax1.set_title('(a) Sleep-EDF: κ by method and fold\n'
                   '(red circle = gen. gap > 0.1)', fontsize=10)

    # Right: Gen gap across paradigms
    gap_by_ds = defaultdict(list)
    with open(RESULTS_DIR / "logs" / "per_fold_results.csv") as f:
        for row in csv.DictReader(f):
            if row.get('tokenizer') != 'BPE':
                continue
            if row.get('vocab_size') != '256' or row.get('seed') != '42':
                continue
            gap_by_ds[row.get('dataset', '')].append(
                float(row.get('gen_gap_rf', 0)))

    ds_list = [ds for ds in DS_ORDER if ds in gap_by_ds]
    means = [np.mean(gap_by_ds[ds]) for ds in ds_list]
    colors = ['#D32F2F' if m > 0.5 else '#F57C00' if m > 0.2 else '#388E3C'
              for m in means]

    ax2.barh(range(len(ds_list)), means, color=colors, edgecolor='white',
             height=0.6)
    ax2.set_yticks(range(len(ds_list)))
    ax2.set_yticklabels([DS_LABEL[ds] for ds in ds_list])
    ax2.set_xlabel('Gen. gap (train κ − test κ)')
    ax2.set_title('(b) BPE: generalization gap\n(red = overfitting)', fontsize=10)
    ax2.axvline(x=0.5, color='red', linestyle='--', alpha=0.4, linewidth=0.8)
    ax2.invert_yaxis()

    for i, m in enumerate(means):
        ax2.text(m + 0.02, i, f'{m:.2f}', va='center', fontsize=8)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig3_diagnostic.png")
    fig.savefig(OUT_DIR / "fig3_diagnostic.pdf")
    plt.close(fig)
    print(f"Fig 3 saved: {OUT_DIR / 'fig3_diagnostic.png'}")


# =========================================================================
# FIG 4: TOP-5 TOKENS with sleep-stage color annotation
# =========================================================================
def fig4_tokens():
    """Top-5 BPE tokens, large, with class frequency bars."""
    from eeg_tokenizers.data_loading import load_dataset
    from eeg_tokenizers.quantization import quantize
    from eeg_tokenizers.tokenizers.bpe import BPETokenizer

    # Load data + train BPE
    data = load_dataset('sleep_edf', subjects=[1, 2, 3])
    all_epochs, all_labels = [], []
    for subj_id, subj_data in sorted(data.items()):
        all_epochs.append(subj_data['epochs'])
        all_labels.append(subj_data['labels'])
    min_t = min(e.shape[2] for e in all_epochs)
    epochs = np.concatenate([e[:, :, :min_t] for e in all_epochs])
    labels = np.concatenate(all_labels)

    flat = epochs.reshape(-1, epochs.shape[2])
    codes, _ = quantize(flat, 'adaptive', 64, normalize=True)
    seqs = codes.tolist()

    tok = BPETokenizer()
    tok.train(seqs, vocab_size=256, base_vocab_size=64)

    # Encode and count tokens per class
    n_trials, n_ch = epochs.shape[0], epochs.shape[1]
    encoded = tok.encode(seqs)

    vocab = tok._vocab

    # Token frequency per sleep stage
    stage_names = ['Wake', 'N1', 'N2', 'N3', 'REM']
    stage_colors = ['#2196F3', '#FF9800', '#4CAF50', '#9C27B0', '#F44336']
    n_classes = len(stage_names)

    token_class_counts = defaultdict(lambda: np.zeros(n_classes))
    token_total = defaultdict(int)

    for trial_idx in range(n_trials):
        label = int(labels[trial_idx])
        if label >= n_classes:
            continue
        for ch in range(n_ch):
            seq_idx = trial_idx * n_ch + ch
            if seq_idx < len(encoded):
                for t in encoded[seq_idx]:
                    token_class_counts[t][label] += 1
                    token_total[t] += 1

    # Top 5 MERGED tokens (len >= 2) — base tokens are trivial
    # Try len>=4 first; fallback to len>=2 if not enough
    merged_tokens = {t: c for t, c in token_total.items()
                     if len(vocab.decode_token(t)) >= 4}
    if len(merged_tokens) < 5:
        merged_tokens = {t: c for t, c in token_total.items()
                         if len(vocab.decode_token(t)) >= 2}
    top5 = sorted(merged_tokens.keys(), key=lambda t: -merged_tokens[t])[:5]

    # Decode tokens to waveforms
    vocab = tok._vocab

    fig, axes = plt.subplots(2, 5, figsize=(12, 4),
                              gridspec_kw={'height_ratios': [2, 1]})

    for col, token_id in enumerate(top5):
        # Top row: waveform
        ax_wave = axes[0, col]
        decoded = vocab.decode_token(token_id)
        ax_wave.plot(decoded, color='#1565C0', linewidth=2)
        ax_wave.set_title(f'Token {token_id}\nlen={len(decoded)}',
                          fontsize=9)
        ax_wave.set_ylabel('Bin' if col == 0 else '')
        ax_wave.set_xlabel('Position')
        freq_pct = token_total[token_id] / max(sum(token_total.values()), 1) * 100
        ax_wave.text(0.95, 0.95, f'{freq_pct:.1f}%', transform=ax_wave.transAxes,
                     ha='right', va='top', fontsize=7,
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow', alpha=0.7))

        # Bottom row: class distribution bar
        ax_bar = axes[1, col]
        counts = token_class_counts[token_id]
        counts_norm = counts / (counts.sum() + 1e-10)
        ax_bar.bar(range(n_classes), counts_norm, color=stage_colors,
                   edgecolor='white', width=0.7)
        ax_bar.set_xticks(range(n_classes))
        ax_bar.set_xticklabels(stage_names, rotation=45, ha='right', fontsize=7)
        ax_bar.set_ylim(0, 1)
        if col == 0:
            ax_bar.set_ylabel('P(stage)')
        ax_bar.set_yticks([0, 0.5, 1.0])

    fig.suptitle('Top-5 BPE Tokens (Sleep-EDF): Waveform Morphology and Sleep-Stage Distribution',
                 fontsize=11, y=1.02)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig4_tokens.png")
    fig.savefig(OUT_DIR / "fig4_tokens.pdf")
    plt.close(fig)
    print(f"Fig 4 saved: {OUT_DIR / 'fig4_tokens.png'}")


if __name__ == "__main__":
    fig1_heatmap()
    fig2_dotplot()
    fig3_diagnostic_en()
    fig4_tokens()
    print("\nAll paper figures generated.")
