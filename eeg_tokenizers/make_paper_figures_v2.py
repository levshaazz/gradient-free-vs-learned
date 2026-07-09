"""
Publication figures v2 — Chartosaur-inspired.
Power titles (conclusion, not description), reference lines,
high data-to-ink ratio, colorblind-safe palette.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import csv
from pathlib import Path
from collections import defaultdict

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_DIR = RESULTS_DIR / "plots" / "paper"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Colorblind-safe palette (IBM Design / Wong 2011) ---
CB_COLORS = {
    'BPE':       '#0072B2',  # blue
    'Unigram':   '#009E73',  # green
    'WordPiece': '#E69F00',  # orange
    'VQ-VAE':    '#CC79A7',  # pink
    'PSD':       '#56B4E9',  # sky blue
    'EEGNet':    '#D55E00',  # vermillion
    'SSVEP_FFT': '#F0E442',  # yellow
}
CB_MARKERS = {
    'BPE': 'o', 'Unigram': 's', 'WordPiece': '^', 'VQ-VAE': 'D',
    'PSD': 'P', 'EEGNet': 'X', 'SSVEP_FFT': '*',
}

# Chance levels per dataset (1/n_classes)
CHANCE = {
    'sleep_edf': 1/5, 'mental_arithmetic': 1/2, 'epfl_p300': 1/2,
    'bci_iv_2a': 1/4, 'physionet_mi': 1/4, 'ssvep_nakanishi': 1/12,
}
# Chance kappa = 0 by definition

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

STYLE = {
    'font.family': 'sans-serif',
    'font.size': 10, 'axes.labelsize': 11, 'axes.titlesize': 11,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8,
    'figure.dpi': 300, 'savefig.dpi': 300,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.08,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': False,
}
plt.rcParams.update(STYLE)


def _load():
    data = defaultdict(lambda: defaultdict(list))
    path = RESULTS_DIR / "logs" / "tokenizer_comparison_results.csv"
    with open(path) as f:
        for row in csv.DictReader(f):
            if row['log_transform'] != 'False': continue
            tok, ds = row['tokenizer'], row['dataset']
            v = int(row['vocab_size'])
            if tok not in ('PSD','EEGNet','SSVEP_FFT') and v != 256: continue
            data[(tok,ds)]['lr'].append(float(row.get('lr_kappa',0)))
            data[(tok,ds)]['rf'].append(float(row.get('rf_kappa',0)))
    return data


def fig1_heatmap():
    """Power title: 'Paradigm type — not tokenizer — determines success'"""
    data = _load()
    toks = ['BPE','Unigram','WordPiece','VQ-VAE','PSD','EEGNet']
    n_tok, n_ds = len(toks), len(DS_ORDER)

    mat = np.zeros((n_tok, n_ds))
    for i, tok in enumerate(toks):
        for j, ds in enumerate(DS_ORDER):
            if (tok,ds) in data:
                mat[i,j] = max(np.mean(data[(tok,ds)]['lr']),
                               np.mean(data[(tok,ds)]['rf']))

    fig, ax = plt.subplots(figsize=(7.5, 3.2))

    im = ax.imshow(mat, cmap='YlOrRd', aspect='auto', vmin=0, vmax=0.8)

    ax.set_xticks(range(n_ds))
    ax.set_xticklabels([DS_LABEL[ds] for ds in DS_ORDER], rotation=25, ha='right')
    ax.set_yticks(range(n_tok))
    ax.set_yticklabels(toks)

    # Vertical separator between amp and freq paradigms
    ax.axvline(x=2.5, color='white', linewidth=3)

    # Annotate cells
    for i in range(n_tok):
        for j in range(n_ds):
            v = mat[i,j]
            color = 'white' if v > 0.35 else '#333'
            weight = 'bold' if v == mat[:,j].max() else 'normal'
            ax.text(j, i, f'{v:.3f}', ha='center', va='center',
                    fontsize=8.5, color=color, fontweight=weight)

    # Paradigm type: no text labels (moved to caption to avoid overlap)

    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label("Cohen's κ", fontsize=9)

    # Power title — the takeaway
    ax.set_title("Paradigm type — not tokenizer choice — determines classification success",
                 fontsize=10, fontweight='bold', pad=18)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig1_heatmap.png")
    fig.savefig(OUT_DIR / "fig1_heatmap.pdf")
    plt.close(fig)
    print(f"Fig 1 saved")


def fig2_dotplot():
    """Power title: split view showing the dichotomy"""
    data = _load()
    toks = ['BPE','Unigram','WordPiece','VQ-VAE','PSD','EEGNet']

    amp_ds = [ds for ds in DS_ORDER if DS_TYPE[ds] in ('amp','mixed')]
    freq_ds = [ds for ds in DS_ORDER if DS_TYPE[ds] == 'freq']

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8),
                              gridspec_kw={'width_ratios': [1, 1]})

    for ax, ds_list, title in [
        (axes[0], amp_ds, '(a) Amplitude-coded: tokenizers work'),
        (axes[1], freq_ds, '(b) Frequency-coded: only PSD/EEGNet help'),
    ]:
        y_positions = np.arange(len(ds_list))

        # Chance level line (κ=0)
        ax.axvline(x=0, color='#BDBDBD', linewidth=1, linestyle='-', zorder=0)

        # SOTA reference for Sleep-EDF
        if 'sleep_edf' in ds_list:
            ax.axvline(x=0.82, color='#BDBDBD', linewidth=1,
                        linestyle='--', zorder=0)
            ax.text(0.815, len(ds_list)/2 - 0.5, 'SOTA ≈ 0.82', fontsize=7,
                    color='#999', fontstyle='italic', va='center',
                    ha='right', rotation=90)

        for tok in toks:
            x_vals, x_stds = [], []
            for ds in ds_list:
                if (tok,ds) in data:
                    best = np.maximum(np.array(data[(tok,ds)]['lr']),
                                      np.array(data[(tok,ds)]['rf']))
                    x_vals.append(np.mean(best))
                    x_stds.append(np.std(best, ddof=1))
                else:
                    x_vals.append(np.nan)
                    x_stds.append(0)

            offset = (toks.index(tok) - len(toks)/2) * 0.11
            ax.errorbar(x_vals, y_positions + offset, xerr=x_stds,
                        fmt=CB_MARKERS[tok], color=CB_COLORS[tok],
                        markersize=6, capsize=2, linewidth=1,
                        label=tok if ds_list is amp_ds else None,
                        markeredgecolor='white', markeredgewidth=0.3)

        ax.set_yticks(y_positions)
        ax.set_yticklabels([DS_LABEL[ds] for ds in ds_list])
        ax.set_xlabel("Cohen's κ")
        ax.set_title(title, fontsize=9.5, fontweight='bold')
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.15, linewidth=0.5)

    axes[0].legend(loc='lower right', fontsize=7, ncol=2,
                    framealpha=0.9, edgecolor='none')

    fig.suptitle("Gradient-free tokenizers rival VQ-VAE on amplitude tasks but all fail on frequency tasks",
                 fontsize=9.5, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_dotplot.png")
    fig.savefig(OUT_DIR / "fig2_dotplot.pdf")
    plt.close(fig)
    print(f"Fig 2 saved")


def fig3_diagnostic():
    """Power title for diagnostic map"""
    fold_data = defaultdict(lambda: defaultdict(dict))
    with open(RESULTS_DIR / "logs" / "per_fold_results.csv") as f:
        for row in csv.DictReader(f):
            if row.get('dataset')!='sleep_edf': continue
            if row.get('vocab_size')!='256' or row.get('seed')!='42': continue
            tok = row.get('tokenizer','')
            fold = int(row.get('fold',0))
            fold_data[tok][fold] = {
                'test': float(row.get('fold_kappa_rf',0)),
                'gap': float(row.get('gen_gap_rf',0)),
            }

    toks = [t for t in ['BPE','Unigram','WordPiece','VQ-VAE','PSD','EEGNet']
            if t in fold_data]
    folds = sorted(set().union(*[fold_data[t].keys() for t in toks]))
    n_toks, n_folds = len(toks), len(folds)

    kappa_mat = np.zeros((n_toks, n_folds))
    gap_mat = np.zeros((n_toks, n_folds))
    for i, tok in enumerate(toks):
        for j, fold in enumerate(folds):
            if fold in fold_data[tok]:
                kappa_mat[i,j] = fold_data[tok][fold]['test']
                gap_mat[i,j] = fold_data[tok][fold]['gap']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.5),
                                    gridspec_kw={'width_ratios': [1.3, 1]})

    # Left: heatmap
    im = ax1.imshow(kappa_mat, cmap='RdYlGn', aspect='auto', vmin=0, vmax=0.85)
    ax1.set_xticks(range(n_folds))
    ax1.set_xticklabels([f'Fold {f+1}' for f in folds])
    ax1.set_yticks(range(n_toks))
    ax1.set_yticklabels(toks)

    for i in range(n_toks):
        for j in range(n_folds):
            k = kappa_mat[i,j]
            g = gap_mat[i,j]
            color = 'white' if k > 0.5 else '#333'
            ax1.text(j, i, f'{k:.2f}', ha='center', va='center',
                     fontsize=8, color=color, fontweight='bold')
            # Show gen gap as text annotation instead of cryptic circles
            if g > 0.3:
                ax1.text(j, i + 0.32, f'gap={g:.1f}', ha='center',
                         fontsize=5.5, color='#D32F2F', fontweight='bold')

    cb = fig.colorbar(im, ax=ax1, shrink=0.8, pad=0.02)
    cb.set_label("κ (test)", fontsize=9)
    ax1.set_title('(a) Subject difficulty varies more\nthan tokenizer choice',
                   fontsize=9.5, fontweight='bold')
    # Note: gen gap shown as red text where gap > 0.3

    # Right: gen gap
    gap_by_ds = defaultdict(list)
    with open(RESULTS_DIR / "logs" / "per_fold_results.csv") as f:
        for row in csv.DictReader(f):
            if row.get('tokenizer')!='BPE': continue
            if row.get('vocab_size')!='256' or row.get('seed')!='42': continue
            gap_by_ds[row.get('dataset','')].append(float(row.get('gen_gap_rf',0)))

    ds_list = [ds for ds in DS_ORDER if ds in gap_by_ds]
    means = [np.mean(gap_by_ds[ds]) for ds in ds_list]
    colors = ['#D32F2F' if m > 0.5 else '#F57C00' if m > 0.2 else '#388E3C'
              for m in means]

    ax2.barh(range(len(ds_list)), means, color=colors, edgecolor='white', height=0.55)
    ax2.set_yticks(range(len(ds_list)))
    ax2.set_yticklabels([DS_LABEL[ds] for ds in ds_list])
    ax2.set_xlabel('Train κ − Test κ')
    ax2.set_title('(b) MI tasks: models memorize,\nnot generalize',
                   fontsize=9.5, fontweight='bold')
    ax2.axvline(x=0.5, color='#D32F2F', linestyle='--', alpha=0.3, linewidth=0.8)
    ax2.invert_yaxis()
    for i, m in enumerate(means):
        ax2.text(m + 0.02, i, f'{m:.2f}', va='center', fontsize=8)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig3_diagnostic.png")
    fig.savefig(OUT_DIR / "fig3_diagnostic.pdf")
    plt.close(fig)
    print(f"Fig 3 saved")


def fig4_tokens():
    """Top-5 merged tokens with sleep-stage distributions"""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from eeg_tokenizers.data_loading import load_dataset
    from eeg_tokenizers.quantization import quantize
    from eeg_tokenizers.tokenizers.bpe import BPETokenizer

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
    vocab = tok._vocab
    encoded = tok.encode(seqs)

    n_trials, n_ch = epochs.shape[0], epochs.shape[1]
    stage_names = ['Wake', 'N1', 'N2', 'N3', 'REM']
    stage_colors = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#D55E00']
    n_classes = len(stage_names)

    token_class_counts = defaultdict(lambda: np.zeros(n_classes))
    token_total = defaultdict(int)

    for trial_idx in range(n_trials):
        label = int(labels[trial_idx])
        if label >= n_classes: continue
        for ch in range(n_ch):
            seq_idx = trial_idx * n_ch + ch
            if seq_idx < len(encoded):
                for t in encoded[seq_idx]:
                    token_class_counts[t][label] += 1
                    token_total[t] += 1

    merged = {t: c for t, c in token_total.items() if len(vocab.decode_token(t)) >= 4}
    if len(merged) < 5:
        merged = {t: c for t, c in token_total.items() if len(vocab.decode_token(t)) >= 2}
    top5 = sorted(merged.keys(), key=lambda t: -merged[t])[:5]

    fig, axes = plt.subplots(2, 5, figsize=(12, 3.5),
                              gridspec_kw={'height_ratios': [2, 1]})

    for col, token_id in enumerate(top5):
        ax_wave = axes[0, col]
        decoded = vocab.decode_token(token_id)
        ax_wave.plot(decoded, color='#0072B2', linewidth=2.5, marker='o',
                     markersize=3, markerfacecolor='white', markeredgecolor='#0072B2')
        ax_wave.set_title(f'Token {token_id} (len={len(decoded)})',
                          fontsize=8.5, fontweight='bold')
        if col == 0: ax_wave.set_ylabel('Bin index', fontsize=8)
        ax_wave.tick_params(labelsize=7)
        freq_pct = token_total[token_id] / max(sum(token_total.values()),1) * 100
        ax_wave.text(0.95, 0.92, f'{freq_pct:.1f}%', transform=ax_wave.transAxes,
                     ha='right', va='top', fontsize=7, fontweight='bold',
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='#FFF9C4',
                               edgecolor='#F9A825', alpha=0.9))

        ax_bar = axes[1, col]
        counts = token_class_counts[token_id]
        counts_norm = counts / (counts.sum() + 1e-10)
        bars = ax_bar.bar(range(n_classes), counts_norm, color=stage_colors,
                          edgecolor='white', width=0.7)
        # Highlight dominant stage
        dominant = np.argmax(counts_norm)
        bars[dominant].set_edgecolor('#333')
        bars[dominant].set_linewidth(1.5)

        ax_bar.set_xticks(range(n_classes))
        ax_bar.set_xticklabels(stage_names, rotation=40, ha='right', fontsize=6.5)
        ax_bar.set_ylim(0, 1)
        if col == 0: ax_bar.set_ylabel('P(stage)', fontsize=8)
        ax_bar.set_yticks([0, 0.5, 1.0])
        ax_bar.tick_params(labelsize=7)

    fig.suptitle('BPE tokens learn sleep-stage morphologies without supervision',
                 fontsize=10.5, fontweight='bold', y=1.03)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig4_tokens.png")
    fig.savefig(OUT_DIR / "fig4_tokens.pdf")
    plt.close(fig)
    print(f"Fig 4 saved")


if __name__ == "__main__":
    fig1_heatmap()
    fig2_dotplot()
    fig3_diagnostic()
    fig4_tokens()
    print("\nAll Chartosaur-inspired figures generated.")
