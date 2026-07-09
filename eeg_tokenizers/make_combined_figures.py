"""
Generate combined multi-panel figures for paper_ru_v2.
Reduces 16 single figures to 4 combined + 4 standalone = 8 total.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import csv
import json
from pathlib import Path
from collections import defaultdict
from PIL import Image

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
COMBINED_DIR = PLOTS_DIR / "combined"
COMBINED_DIR.mkdir(parents=True, exist_ok=True)

# Style
plt.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'figure.dpi': 200,
    'savefig.dpi': 200,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})


def _load_main_results():
    """Load V=256 raw results."""
    data = defaultdict(lambda: defaultdict(list))
    csv_path = RESULTS_DIR / "logs" / "tokenizer_comparison_results.csv"
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if row['log_transform'] != 'False':
                continue
            tok = row['tokenizer']
            ds = row['dataset']
            v = int(row['vocab_size'])
            if tok not in ('PSD', 'EEGNet', 'SSVEP_FFT') and v != 256:
                continue
            data[(tok, ds)]['lr_kappa'].append(float(row.get('lr_kappa', 0)))
            data[(tok, ds)]['rf_kappa'].append(float(row.get('rf_kappa', 0)))
    return data


def fig2_main_results():
    """Fig 2: heatmap (a) + GF vs VQ-VAE scatter (b) + CD diagram (c)."""
    # Load existing images and compose
    heatmap = Image.open(PLOTS_DIR / "fig4_heatmap.png")
    scatter = Image.open(PLOTS_DIR / "fig2_gf_vs_learned.png")
    cd = Image.open(PLOTS_DIR / "fig6_critical_difference.png")

    # Calculate layout: heatmap on top (full width), scatter+CD side by side
    w_target = 4000
    # Scale heatmap to full width
    hm_w, hm_h = heatmap.size
    hm_scale = w_target / hm_w
    hm_new = heatmap.resize((w_target, int(hm_h * hm_scale)), Image.LANCZOS)

    # scatter and CD side by side, each half width
    half_w = w_target // 2

    sc_w, sc_h = scatter.size
    sc_scale = half_w / sc_w
    sc_new = scatter.resize((half_w, int(sc_h * sc_scale)), Image.LANCZOS)

    cd_w, cd_h = cd.size
    cd_scale = half_w / cd_w
    cd_new = cd.resize((half_w, int(cd_h * cd_scale)), Image.LANCZOS)

    # Make bottom row same height
    bottom_h = max(sc_new.height, cd_new.height)
    total_h = hm_new.height + bottom_h + 40  # 40px gap

    combined = Image.new('RGB', (w_target, total_h), 'white')
    combined.paste(hm_new, (0, 0))
    combined.paste(sc_new, (0, hm_new.height + 40))
    combined.paste(cd_new, (half_w, hm_new.height + 40))

    # Add panel labels
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(combined)
    try:
        font = ImageFont.truetype("arial.ttf", 48)
    except OSError:
        font = ImageFont.load_default()
    draw.text((20, 10), "(a)", fill='black', font=font)
    draw.text((20, hm_new.height + 50), "(b)", fill='black', font=font)
    draw.text((half_w + 20, hm_new.height + 50), "(c)", fill='black', font=font)

    out_path = COMBINED_DIR / "fig2_main_results.png"
    combined.save(out_path, quality=95)
    print(f"Saved {out_path} ({combined.size[0]}x{combined.size[1]})")
    return out_path


def fig3_perfold():
    """Fig 3: per-fold boxplots (a) + generalization gap (b)."""
    boxplot = Image.open(PLOTS_DIR / "extra" / "fig_per_subject_boxplot.png")
    gengap = Image.open(PLOTS_DIR / "extra" / "fig_generalization_gap.png")

    w_target = 4000
    # Stack vertically
    bx_scale = w_target / boxplot.width
    bx_new = boxplot.resize((w_target, int(boxplot.height * bx_scale)), Image.LANCZOS)

    gg_scale = w_target / gengap.width
    gg_new = gengap.resize((w_target, int(gengap.height * gg_scale)), Image.LANCZOS)

    total_h = bx_new.height + gg_new.height + 30
    combined = Image.new('RGB', (w_target, total_h), 'white')
    combined.paste(bx_new, (0, 0))
    combined.paste(gg_new, (0, bx_new.height + 30))

    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(combined)
    try:
        font = ImageFont.truetype("arial.ttf", 48)
    except OSError:
        font = ImageFont.load_default()
    draw.text((20, 10), "(a)", fill='black', font=font)
    draw.text((20, bx_new.height + 40), "(b)", fill='black', font=font)

    out_path = COMBINED_DIR / "fig3_perfold_analysis.png"
    combined.save(out_path, quality=95)
    print(f"Saved {out_path} ({combined.size[0]}x{combined.size[1]})")
    return out_path


def fig5_tokens():
    """Fig 5: top tokens (a) + class-discriminative tokens (b)."""
    top_tok = Image.open(PLOTS_DIR / "token_vis" / "top_tokens_BPE_sleep_edf.png")
    cls_tok = Image.open(PLOTS_DIR / "token_vis" / "class_tokens_BPE_sleep_edf.png")

    w_target = 4000
    tt_scale = w_target / top_tok.width
    tt_new = top_tok.resize((w_target, int(top_tok.height * tt_scale)), Image.LANCZOS)

    ct_scale = w_target / cls_tok.width
    ct_new = cls_tok.resize((w_target, int(cls_tok.height * ct_scale)), Image.LANCZOS)

    total_h = tt_new.height + ct_new.height + 30
    combined = Image.new('RGB', (w_target, total_h), 'white')
    combined.paste(tt_new, (0, 0))
    combined.paste(ct_new, (0, tt_new.height + 30))

    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(combined)
    try:
        font = ImageFont.truetype("arial.ttf", 48)
    except OSError:
        font = ImageFont.load_default()
    draw.text((20, 10), "(a)", fill='black', font=font)
    draw.text((20, tt_new.height + 40), "(b)", fill='black', font=font)

    out_path = COMBINED_DIR / "fig5_token_analysis.png"
    combined.save(out_path, quality=95)
    print(f"Saved {out_path} ({combined.size[0]}x{combined.size[1]})")
    return out_path


def fig7_transfer():
    """Fig 7: transfer heatmap (a) + delta bars (b)."""
    heatmap = Image.open(PLOTS_DIR / "fig12_transfer_heatmap.png")
    deltas = Image.open(PLOTS_DIR / "extra" / "fig_transfer_detail.png")

    w_target = 4000
    # Side by side
    half_w = w_target // 2

    hm_scale = half_w / heatmap.width
    hm_new = heatmap.resize((half_w, int(heatmap.height * hm_scale)), Image.LANCZOS)

    dt_scale = half_w / deltas.width
    dt_new = deltas.resize((half_w, int(deltas.height * dt_scale)), Image.LANCZOS)

    max_h = max(hm_new.height, dt_new.height)
    combined = Image.new('RGB', (w_target, max_h), 'white')
    # Center vertically
    combined.paste(hm_new, (0, (max_h - hm_new.height) // 2))
    combined.paste(dt_new, (half_w, (max_h - dt_new.height) // 2))

    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(combined)
    try:
        font = ImageFont.truetype("arial.ttf", 48)
    except OSError:
        font = ImageFont.load_default()
    draw.text((20, 10), "(a)", fill='black', font=font)
    draw.text((half_w + 20, 10), "(b)", fill='black', font=font)

    out_path = COMBINED_DIR / "fig7_transfer.png"
    combined.save(out_path, quality=95)
    print(f"Saved {out_path} ({combined.size[0]}x{combined.size[1]})")
    return out_path


if __name__ == "__main__":
    fig2_main_results()
    fig3_perfold()
    fig5_tokens()
    fig7_transfer()
    print("\nAll combined figures generated.")
