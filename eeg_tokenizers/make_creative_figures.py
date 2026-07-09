"""
Creative multi-layer figures for paper_ru_v2.
Each figure tells ONE story with multiple information layers.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import csv
from pathlib import Path
from collections import defaultdict
from matplotlib.patches import FancyArrowPatch

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
PLOTS_DIR = RESULTS_DIR / "plots" / "combined"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 13,
    'figure.dpi': 200, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
})

DS_SHORT = {
    'sleep_edf': 'Sleep', 'bci_iv_2a': 'BCI-IV', 'physionet_mi': 'PhysNet',
    'mental_arithmetic': 'MentAr', 'epfl_p300': 'P300', 'ssvep_nakanishi': 'SSVEP',
}
DS_ORDER = ['sleep_edf', 'bci_iv_2a', 'physionet_mi',
            'mental_arithmetic', 'epfl_p300', 'ssvep_nakanishi']
DS_TYPE = {
    'sleep_edf': 'mixed', 'bci_iv_2a': 'freq', 'physionet_mi': 'freq',
    'mental_arithmetic': 'amp', 'epfl_p300': 'amp', 'ssvep_nakanishi': 'freq',
}
TOK_COLORS = {
    'BPE': '#2196F3', 'Unigram': '#4CAF50', 'WordPiece': '#FF9800',
    'VQ-VAE': '#E91E63', 'PSD': '#9C27B0', 'EEGNet': '#795548',
    'SSVEP_FFT': '#607D8B', 'RandomMerge': '#BDBDBD',
}


def _load_v256_raw():
    """Load V=256, raw, per seed."""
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


def fig2_radar():
    """
    Fig 2: 'Method Landscape' — radar chart.
    Each method is a polygon on 6 axes (datasets).
    Instantly shows each tokenizer's 'shape'.
    """
    data = _load_v256_raw()
    toks = ['BPE', 'Unigram', 'WordPiece', 'VQ-VAE', 'PSD', 'EEGNet']
    labels = [DS_SHORT[ds] for ds in DS_ORDER]
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]  # close polygon

    fig, (ax_radar, ax_bar) = plt.subplots(
        1, 2, figsize=(14, 6),
        subplot_kw={'polar': True} if False else {},
        gridspec_kw={'width_ratios': [1.2, 1]})

    # Left: Radar chart
    ax_radar = fig.add_subplot(121, polar=True)
    ax_radar.set_theta_offset(np.pi / 2)
    ax_radar.set_theta_direction(-1)
    ax_radar.set_thetagrids(np.degrees(angles[:-1]), labels, fontsize=10)

    for tok in toks:
        vals = []
        for ds in DS_ORDER:
            if (tok, ds) in data:
                lr = np.mean(data[(tok, ds)]['lr'])
                rf = np.mean(data[(tok, ds)]['rf'])
                vals.append(max(lr, rf))
            else:
                vals.append(0)
        vals += vals[:1]
        ax_radar.plot(angles, vals, 'o-', linewidth=2, label=tok,
                      color=TOK_COLORS[tok], markersize=4)
        ax_radar.fill(angles, vals, alpha=0.08, color=TOK_COLORS[tok])

    ax_radar.set_ylim(0, 0.85)
    ax_radar.set_title('(a) Профиль методов по парадигмам', pad=20, fontsize=12)
    ax_radar.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=9)

    # Right: Horizontal bar — best kappa per dataset with method labels
    ax_bar.clear()
    ax_bar = fig.add_subplot(122)
    y_pos = np.arange(len(DS_ORDER))
    bar_data = []
    for ds in DS_ORDER:
        best_k, best_tok = -1, ''
        for tok in toks + ['SSVEP_FFT']:
            if (tok, ds) not in data:
                continue
            lr = np.mean(data[(tok, ds)]['lr'])
            rf = np.mean(data[(tok, ds)]['rf'])
            k = max(lr, rf)
            if k > best_k:
                best_k, best_tok = k, tok
        bar_data.append((best_k, best_tok))

    bars = ax_bar.barh(y_pos, [d[0] for d in bar_data],
                       color=[TOK_COLORS[d[1]] for d in bar_data],
                       edgecolor='white', height=0.6)
    for i, (k, tok) in enumerate(bar_data):
        ax_bar.text(k + 0.01, i, f'{tok} κ={k:.3f}', va='center', fontsize=9)

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([DS_SHORT[ds] for ds in DS_ORDER])
    ax_bar.set_xlabel("Cohen's κ")
    ax_bar.set_xlim(0, 0.95)
    ax_bar.set_title('(b) Лучший метод на каждом датасете', fontsize=12)
    ax_bar.invert_yaxis()

    # Background shading for paradigm type
    for i, ds in enumerate(DS_ORDER):
        t = DS_TYPE[ds]
        color = '#E3F2FD' if t == 'freq' else '#FFF3E0' if t == 'amp' else '#F3E5F5'
        ax_bar.axhspan(i - 0.4, i + 0.4, color=color, alpha=0.3, zorder=0)

    plt.tight_layout()
    out = PLOTS_DIR / "fig2_method_landscape.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def fig3_diagnostic():
    """
    Fig 3: 'Diagnostic Map' — heatmap (method × fold) with gen gap overlay.
    """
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

    # Build matrices
    kappa_mat = np.zeros((n_toks, n_folds))
    gap_mat = np.zeros((n_toks, n_folds))
    for i, tok in enumerate(toks):
        for j, fold in enumerate(folds):
            if fold in fold_data[tok]:
                kappa_mat[i, j] = fold_data[tok][fold]['test']
                gap_mat[i, j] = fold_data[tok][fold]['gap']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5),
                                    gridspec_kw={'width_ratios': [1.3, 1]})

    # Left: Kappa heatmap with gap annotations
    im = ax1.imshow(kappa_mat, cmap='RdYlGn', aspect='auto', vmin=0, vmax=0.85)
    ax1.set_xticks(range(n_folds))
    ax1.set_xticklabels([f'Fold {f+1}' for f in folds])
    ax1.set_yticks(range(n_toks))
    ax1.set_yticklabels(toks)

    # Annotate with kappa values and gen gap markers
    for i in range(n_toks):
        for j in range(n_folds):
            k = kappa_mat[i, j]
            g = gap_mat[i, j]
            color = 'white' if k > 0.5 else 'black'
            ax1.text(j, i, f'{k:.2f}', ha='center', va='center',
                     fontsize=8, color=color, fontweight='bold')
            # Gap marker: circle size proportional to gap
            if g > 0.1:
                ax1.plot(j, i, 'o', markersize=min(g * 25, 15),
                         markeredgecolor='red', markerfacecolor='none',
                         markeredgewidth=1.5)

    cb = fig.colorbar(im, ax=ax1, shrink=0.8)
    cb.set_label("Cohen's κ (test)")
    ax1.set_title('(a) Sleep-EDF: κ по фолдам\n(красный кружок = gen gap > 0.1)',
                   fontsize=11)

    # Right: Gen gap comparison across paradigms
    gap_by_ds = defaultdict(list)
    with open(RESULTS_DIR / "logs" / "per_fold_results.csv") as f:
        for row in csv.DictReader(f):
            if row.get('tokenizer') != 'BPE':
                continue
            if row.get('vocab_size') != '256' or row.get('seed') != '42':
                continue
            ds = row.get('dataset', '')
            gap_by_ds[ds].append(float(row.get('gen_gap_rf', 0)))

    ds_list = [ds for ds in DS_ORDER if ds in gap_by_ds]
    means = [np.mean(gap_by_ds[ds]) for ds in ds_list]
    colors = ['#E91E63' if m > 0.5 else '#FF9800' if m > 0.2 else '#4CAF50'
              for m in means]

    bars = ax2.barh(range(len(ds_list)), means, color=colors, edgecolor='white')
    ax2.set_yticks(range(len(ds_list)))
    ax2.set_yticklabels([DS_SHORT[ds] for ds in ds_list])
    ax2.set_xlabel('Gen gap (train κ − test κ)')
    ax2.set_title('(b) BPE: разрыв обобщения\n(красный = переобучение)', fontsize=11)
    ax2.axvline(x=0.5, color='red', linestyle='--', alpha=0.5)
    ax2.invert_yaxis()

    for i, m in enumerate(means):
        ax2.text(m + 0.02, i, f'{m:.2f}', va='center', fontsize=9)

    plt.tight_layout()
    out = PLOTS_DIR / "fig3_diagnostic_map.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def fig5_transfer_graph():
    """
    Fig 5: 'Transfer Graph' — directed graph with nodes=datasets,
    edges=Δκ, thickness=magnitude, color=positive/negative.
    """
    transfers = defaultdict(dict)
    path = RESULTS_DIR / "logs" / "exp_transfer_results.csv"
    with open(path) as f:
        for row in csv.DictReader(f):
            if row.get('tokenizer') != 'BPE':
                continue
            src = row.get('source', '')
            tgt = row.get('target', '')
            if src == tgt:
                continue
            delta = float(row.get('delta', 0))
            transfers[src][tgt] = delta

    fig, ax = plt.subplots(1, 1, figsize=(8, 7))
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('BPE: граф кросс-датасетного переноса\n'
                  '(зелёный = положительный Δκ, красный = отрицательный)',
                  fontsize=12)

    # Layout nodes in a circle
    nodes = [ds for ds in DS_ORDER if ds in transfers]
    n = len(nodes)
    node_angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    positions = {ds: (np.cos(a), np.sin(a)) for ds, a in zip(nodes, node_angles)}

    # Draw edges
    for src in nodes:
        for tgt in nodes:
            if src == tgt or tgt not in transfers.get(src, {}):
                continue
            delta = transfers[src][tgt]
            if abs(delta) < 0.005:
                continue
            x1, y1 = positions[src]
            x2, y2 = positions[tgt]
            # Offset for bidirectional edges
            dx, dy = x2 - x1, y2 - y1
            norm = np.sqrt(dx**2 + dy**2)
            ox, oy = -dy / norm * 0.05, dx / norm * 0.05

            color = '#4CAF50' if delta > 0 else '#E91E63'
            alpha = min(abs(delta) * 5, 0.8)
            width = min(abs(delta) * 15, 3)

            ax.annotate('', xy=(x2 + ox, y2 + oy), xytext=(x1 + ox, y1 + oy),
                        arrowprops=dict(arrowstyle='->', color=color,
                                        lw=width, alpha=alpha,
                                        connectionstyle='arc3,rad=0.1'))

    # Draw nodes
    for ds in nodes:
        x, y = positions[ds]
        t = DS_TYPE.get(ds, 'amp')
        node_color = '#E3F2FD' if t == 'freq' else '#FFF3E0' if t == 'amp' else '#F3E5F5'
        circle = plt.Circle((x, y), 0.18, facecolor=node_color,
                             edgecolor='#333', linewidth=2, zorder=5)
        ax.add_patch(circle)
        ax.text(x, y, DS_SHORT[ds], ha='center', va='center',
                fontsize=10, fontweight='bold', zorder=6)

    # Legend
    ax.text(-1.4, -1.3, 'Синий фон = частотная парадигма\n'
            'Оранжевый фон = амплитудная\nФиолетовый = смешанная',
            fontsize=8, va='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Annotate key transfer
    if 'epfl_p300' in positions and 'sleep_edf' in positions:
        x1, y1 = positions['epfl_p300']
        x2, y2 = positions['sleep_edf']
        mx, my = (x1 + x2) / 2 + 0.2, (y1 + y2) / 2 + 0.15
        ax.annotate('Δκ = +0.105', xy=(mx, my), fontsize=10,
                     color='#2E7D32', fontweight='bold',
                     bbox=dict(boxstyle='round', facecolor='#E8F5E9'))

    plt.tight_layout()
    out = PLOTS_DIR / "fig5_transfer_graph.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    fig2_radar()
    fig3_diagnostic()
    fig5_transfer_graph()
    print("\nAll creative figures generated.")
